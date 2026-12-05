# -*- coding: utf-8 -*-
"""Phase 5 Step 1: 既存 w2v (vectors.tsv U, vectors_out.tsv V) の厳密対称低ランク圧縮 (w2v_sym1).

数式:
  M_tilde = 0.5 * (U V^T + V U^T)
  1. [U, V] = Q [R_U, R_V]  (float64 TSQR + Cholesky-QR2 直交精錬, ||Q^T Q - I||_F < 1e-10)
  2. K = 0.5 * (R_U R_V^T + R_V R_U^T) in R^{512x512}
  3. K = P Lambda P^T (|lambda_k| 降順ソート)
  4. 上位 256 次元:
     E = Q P_{:,:256} |Lambda_{:256}|^{1/2} = [U, V] (R^{-1} P_{:,:256} |Lambda_{:256}|^{1/2})
     s = sign(Lambda_{:256}) in {+1, -1}^{256}

出力:
  - --out-dir: {w2v_sym1_emb_256.f32, w2v_sym1_sign.npy, w2v_sym1_meta.json}
  - fast_cache (任意): {w2v_sym1_minicache.bin, w2v_sym1_sign.f32}
"""
import argparse
import json
import math
import os
import struct
import subprocess
import sys
import time

import numpy as np

EXCLUDED_PCI_SUFFIX = ":04:00.0"

# pack.go / quant.go / JasmineConversionTables.kt とビット完全一致の NF4 コードブック
NF4_LEVELS = np.array([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
], dtype=np.float32)
NF4_MIDS = 0.5 * (NF4_LEVELS[:-1] + NF4_LEVELS[1:])


def setup_gpu_env(gpu_idx: int) -> str:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
        text=True,
    )
    pci_map = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            pci_map[int(parts[0])] = parts[1]
    if gpu_idx not in pci_map:
        raise RuntimeError(f"GPU {gpu_idx} not found in nvidia-smi: {pci_map}")
    pci_id = pci_map[gpu_idx]
    if pci_id.endswith(EXCLUDED_PCI_SUFFIX):
        raise RuntimeError(f"GPU {gpu_idx} ({pci_id}) matches excluded faulty PCI slot {EXCLUDED_PCI_SUFFIX}")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    return pci_id


def count_lines(path: str) -> int:
    n = 0
    with open(path, "rb") as f:
        while True:
            buf = f.read(16 * 1024 * 1024)
            if not buf:
                break
            n += buf.count(b"\n")
    return n


def load_paired_tsv(in_path: str, out_path: str, dim: int = 256):
    t0 = time.time()
    n_in = count_lines(in_path)
    n_out = count_lines(out_path)
    assert n_in == n_out and n_in > 0, f"line count mismatch: in={n_in} out={n_out}"
    print(f"[load] lines={n_in:,} dim={dim} (counted in {time.time() - t0:.1f}s)", flush=True)

    U = np.empty((n_in, dim), dtype=np.float32)
    V = np.empty((n_in, dim), dtype=np.float32)
    words = []
    t1 = time.time()
    with open(in_path, "r", encoding="utf-8", buffering=8 * 1024 * 1024) as fi, \
         open(out_path, "r", encoding="utf-8", buffering=8 * 1024 * 1024) as fo:
        for i, (li, lo) in enumerate(zip(fi, fo)):
            ti = li.find("\t")
            to = lo.find("\t")
            assert ti > 0 and to > 0, f"missing tab at row {i}"
            wi = li[:ti]
            wo = lo[:to]
            assert wi == wo, f"word mismatch at row {i}: {wi!r} != {wo!r}"
            words.append(wi)
            ui = np.fromstring(li[ti + 1:], dtype=np.float32, sep=" ")
            vi = np.fromstring(lo[to + 1:], dtype=np.float32, sep=" ")
            assert ui.shape[0] == dim and vi.shape[0] == dim, f"dim mismatch at row {i}: {ui.shape}, {vi.shape}"
            U[i] = ui
            V[i] = vi
            if (i + 1) % 300000 == 0:
                print(f"  loaded {i + 1:,}/{n_in:,} ({time.time() - t1:.1f}s)", flush=True)
    assert len(words) == n_in
    assert np.all(np.isfinite(U)) and np.all(np.isfinite(V)), "non-finite input in vectors*.tsv"
    print(f"[load] DONE {n_in:,} rows in {time.time() - t1:.1f}s", flush=True)
    return words, U, V


def quantize_nf4_np(mat: np.ndarray) -> np.ndarray:
    amax = np.max(np.abs(mat), axis=1, keepdims=True)
    safe = np.where(amax > 0.0, amax, 1.0)
    norm = mat / safe
    idx = np.searchsorted(NF4_MIDS, norm)
    q = NF4_LEVELS[idx] * amax
    return q.astype(np.float32)


def quantize_int8_np(mat: np.ndarray) -> np.ndarray:
    amax = np.max(np.abs(mat), axis=1, keepdims=True)
    safe = np.where(amax > 0.0, amax, 1.0)
    q = np.clip(np.round(mat / safe * 127.0), -127, 127)
    return (q * (amax / 127.0)).astype(np.float32)


def make_svdp5_nf4_quantizer(weight: np.ndarray):
    w = weight.astype(np.float32).reshape(1, -1)

    def _q(mat: np.ndarray) -> np.ndarray:
        z = mat / w
        amax = np.max(np.abs(z), axis=1, keepdims=True)
        safe = np.where(amax > 0.0, amax, 1.0)
        norm = z / safe
        idx = np.searchsorted(NF4_MIDS, norm)
        return ((NF4_LEVELS[idx] * amax) * w).astype(np.float32)

    return _q


def pair_eval_stats(U, V, E, sign, idx_a, idx_b, label: str, quant_fn=None):
    ua, va = U[idx_a].astype(np.float64), V[idx_a].astype(np.float64)
    ub, vb = U[idx_b].astype(np.float64), V[idx_b].astype(np.float64)
    ea_raw, eb_raw = E[idx_a], E[idx_b]
    if quant_fn is not None:
        ea_raw = quant_fn(ea_raw)
        eb_raw = quant_fn(eb_raw)
    ea, eb = ea_raw.astype(np.float64), eb_raw.astype(np.float64)
    s = sign.astype(np.float64)

    dot_sym_true = 0.5 * (np.sum(ua * vb, axis=1) + np.sum(va * ub, axis=1))
    dot_raw_true = np.sum(ua * vb, axis=1)
    dot_pred = np.sum((ea * s) * eb, axis=1)

    def corr(x, y):
        return float(np.corrcoef(x, y)[0, 1])

    def rmse(x, y):
        return float(np.sqrt(np.mean((x - y) ** 2)))

    ua_u = ua / np.maximum(np.linalg.norm(ua, axis=1, keepdims=True), 1e-12)
    ub_u = ub / np.maximum(np.linalg.norm(ub, axis=1, keepdims=True), 1e-12)
    ea_u = ea / np.maximum(np.linalg.norm(ea, axis=1, keepdims=True), 1e-12)
    eb_u = eb / np.maximum(np.linalg.norm(eb, axis=1, keepdims=True), 1e-12)
    cos_u_true = np.sum(ua_u * ub_u, axis=1)
    cos_e_pred = np.sum(ea_u * eb_u, axis=1)

    res = {
        "corr_sym_dot": round(corr(dot_sym_true, dot_pred), 6),
        "rmse_sym_dot": round(rmse(dot_sym_true, dot_pred), 6),
        "corr_raw_uv": round(corr(dot_raw_true, dot_pred), 6),
        "rmse_raw_uv": round(rmse(dot_raw_true, dot_pred), 6),
        "corr_in_cos": round(corr(cos_u_true, cos_e_pred), 6),
        "rmse_in_cos": round(rmse(cos_u_true, cos_e_pred), 6),
    }
    print(f"  [eval {label:16s}] sym_dot r={res['corr_sym_dot']:.5f} (rmse={res['rmse_sym_dot']:.4f}) | "
          f"raw_uv r={res['corr_raw_uv']:.5f} | in_cos r={res['corr_in_cos']:.5f}", flush=True)
    return res


def read_w2v_minicache_words(path: str):
    """既存 w2v_minicache.bin のブロック 1 から (words, origRows, dim) を読み出す."""
    with open(path, "rb") as f:
        magic = f.read(8)
        assert magic == b"W2VC0001", f"unexpected magic: {magic!r}"
        n, dim = struct.unpack("<II", f.read(8))
        words = []
        orig_rows = np.empty(n, dtype=np.int32)
        for i in range(n):
            wl, = struct.unpack("<I", f.read(4))
            w = f.read(wl).decode("utf-8")
            orig, = struct.unpack("<i", f.read(4))
            words.append(w)
            orig_rows[i] = orig
    return words, orig_rows, dim


def write_w2v_minicache(path: str, words, orig_rows: np.ndarray, E_sub: np.ndarray, sign: np.ndarray):
    """W2VC0001 形式で書き出す (block1=E, block2=E*sign; kkcgo -w2v-sym-sign 併用時は block1 量子化後に sign 適用)."""
    n, dim = E_sub.shape
    assert len(words) == n and len(orig_rows) == n
    E_in = np.ascontiguousarray(E_sub, dtype=np.float32)
    E_out = np.ascontiguousarray(E_sub * sign.reshape(1, dim), dtype=np.float32)

    def write_block(f, mat):
        f.write(struct.pack("<II", n, dim))
        for i, w in enumerate(words):
            wb = w.encode("utf-8")
            f.write(struct.pack("<I", len(wb)))
            f.write(wb)
            f.write(struct.pack("<i", int(orig_rows[i])))
        f.write(mat.tobytes())

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb", buffering=8 * 1024 * 1024) as f:
        f.write(b"W2VC0001")
        write_block(f, E_in)
        write_block(f, E_out)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main():
    work_root = os.environ.get("KKC_WORK_ROOT", os.path.join(".", "work_kkc"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-tsv", required=True, help="Path to input vectors.tsv")
    ap.add_argument("--out-tsv", required=True, help="Path to output context vectors_out.tsv")
    ap.add_argument("--out-dir", required=True, help="Output directory for symmetric w2v files")
    ap.add_argument("--ref-minicache", default=os.path.join(work_root, "fast_cache", "w2v_minicache.bin"))
    ap.add_argument("--out-minicache", default=os.path.join(work_root, "fast_cache", "w2v_sym1_minicache.bin"))
    ap.add_argument("--out-sign-f32", default=os.path.join(work_root, "fast_cache", "w2v_sym1_sign.f32"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--chunk-rows", type=int, default=65536)
    args = ap.parse_args()

    pci_id = setup_gpu_env(args.gpu)
    import torch

    device = torch.device("cuda:0")
    t0 = time.time()
    print(f"================ BUILD w2v_sym1 (GPU {args.gpu} / {pci_id}, dim={args.dim}) ================", flush=True)

    words, U, V = load_paired_tsv(args.in_tsv, args.out_tsv, dim=args.dim)
    N = U.shape[0]
    D = args.dim
    D2 = 2 * D

    # Pass 1: float64 TSQR ([U, V] = Q [R_U, R_V])
    t_qr = time.time()
    r_blocks = []
    for lo in range(0, N, args.chunk_rows):
        hi = min(N, lo + args.chunk_rows)
        a_np = np.concatenate([U[lo:hi], V[lo:hi]], axis=1)
        a_t = torch.from_numpy(a_np).to(device=device, dtype=torch.float64)
        r_i = torch.linalg.qr(a_t, mode="r").R
        r_blocks.append(r_i)
        del a_t
    r_stack = torch.cat(r_blocks, dim=0)
    R = torch.linalg.qr(r_stack, mode="r").R  # (512, 512) float64
    del r_blocks, r_stack

    # Check orthogonality ||Q^T Q - I||_F and refine once via Cholesky-QR2 if needed
    def check_orth(R_mat):
        G = torch.zeros((D2, D2), device=device, dtype=torch.float64)
        for lo in range(0, N, args.chunk_rows):
            hi = min(N, lo + args.chunk_rows)
            a_np = np.concatenate([U[lo:hi], V[lo:hi]], axis=1)
            a_t = torch.from_numpy(a_np).to(device=device, dtype=torch.float64)
            q_i = torch.linalg.solve_triangular(R_mat.T, a_t.T, upper=False).T
            G += q_i.T @ q_i
            del a_t, q_i
        eye = torch.eye(D2, device=device, dtype=torch.float64)
        err = float(torch.linalg.norm(G - eye, ord="fro").item())
        return G, err

    G, orth_err = check_orth(R)
    print(f"[TSQR] pass1 orth_err=||Q^T Q - I||_F = {orth_err:.3e} ({time.time() - t_qr:.1f}s)", flush=True)
    if orth_err > 1e-10:
        L_chol = torch.linalg.cholesky(G)
        R = L_chol.T @ R
        G, orth_err = check_orth(R)
        print(f"[TSQR] after Cholesky-QR2 orth_err = {orth_err:.3e}", flush=True)
    assert orth_err < 1e-8, f"TSQR orthogonality error too large: {orth_err}"

    # K = 0.5 * (R_U R_V^T + R_V R_U^T)
    R_U = R[:, :D]
    R_V = R[:, D:]
    K = 0.5 * (R_U @ R_V.T + R_V @ R_U.T)
    K = 0.5 * (K + K.T)
    evals, P = torch.linalg.eigh(K)  # ascending

    abs_order = torch.argsort(evals.abs(), descending=True)
    evals_sorted = evals[abs_order]
    P_sorted = P[:, abs_order]

    tot_energy = float((evals_sorted ** 2).sum().item())
    top_energy = float((evals_sorted[:D] ** 2).sum().item())
    energy_ratio = top_energy / tot_energy
    prefix_energy = {}
    for k in (128, 256, 384, 512):
        if k <= D:
            prefix_energy[str(k)] = round(float((evals_sorted[:k] ** 2).sum().item()) / tot_energy * 100.0, 5)
    lam_top = evals_sorted[:D]
    P_top = P_sorted[:, :D]
    sign_t = torch.where(lam_top >= 0, torch.ones_like(lam_top), -torch.ones_like(lam_top))
    n_pos = int((lam_top >= 0).sum().item())
    n_neg = int((lam_top < 0).sum().item())
    print(
        f"[EVD] energy_retained={energy_ratio * 100:.4f}% (top{D}/{D2}, prefix={prefix_energy}) | "
        f"pos={n_pos} neg={n_neg} | |lam_0|={float(lam_top[0].abs()):.4f} "
        f"|lam_{D - 1}|={float(lam_top[-1].abs()):.4f} |lam_{D}|={float(evals_sorted[D].abs()):.4f}",
        flush=True,
    )

    # T = R^{-1} P_{:,:D} |Lambda_{:D}|^{1/2}  -> E = [U, V] T
    rhs = P_top * torch.sqrt(lam_top.abs()).unsqueeze(0)  # (2D, D)
    T = torch.linalg.solve_triangular(R, rhs, upper=True)  # (2D, D)

    E = np.empty((N, D), dtype=np.float32)
    t_proj = time.time()
    for lo in range(0, N, args.chunk_rows):
        hi = min(N, lo + args.chunk_rows)
        a_np = np.concatenate([U[lo:hi], V[lo:hi]], axis=1)
        a_t = torch.from_numpy(a_np).to(device=device, dtype=torch.float64)
        e_t = (a_t @ T).to(dtype=torch.float32)
        E[lo:hi] = e_t.cpu().numpy()
        del a_t, e_t
    assert np.all(np.isfinite(E)), "non-finite values in compressed E"
    sign_np = sign_t.cpu().numpy().astype(np.float32)
    # 全語彙 float64 累積による各次元 RMS & svdp5 weight (rms^0.5)
    sum_sq = np.zeros(D, dtype=np.float64)
    for lo in range(0, N, args.chunk_rows):
        hi = min(N, lo + args.chunk_rows)
        blk = E[lo:hi].astype(np.float64)
        sum_sq += np.sum(blk * blk, axis=0)
    rms_np = np.sqrt(sum_sq / float(N))
    svdp5_w_np = np.maximum(np.sqrt(rms_np), 1e-8).astype(np.float32)
    print(f"[proj] E shape={E.shape} computed in {time.time() - t_proj:.1f}s (norm_mean={float(np.linalg.norm(E, axis=1).mean()):.4f})", flush=True)

    # Verification on 100,000 random pairs (uniform & top-50K)
    rng = np.random.default_rng(42)
    idx_u_a = rng.integers(0, N, size=100000)
    idx_u_b = rng.integers(0, N, size=100000)
    top_n = min(50000, N)
    idx_f_a = rng.integers(0, top_n, size=100000)
    idx_f_b = rng.integers(0, top_n, size=100000)

    eval_res = {}
    eval_res["uniform_f32"] = pair_eval_stats(U, V, E, sign_np, idx_u_a, idx_u_b, "uniform_f32")
    eval_res["top50k_f32"] = pair_eval_stats(U, V, E, sign_np, idx_f_a, idx_f_b, "top50k_f32")
    eval_res["uniform_int8"] = pair_eval_stats(U, V, E, sign_np, idx_u_a, idx_u_b, "uniform_int8", quant_fn=quantize_int8_np)
    eval_res["top50k_int8"] = pair_eval_stats(U, V, E, sign_np, idx_f_a, idx_f_b, "top50k_int8", quant_fn=quantize_int8_np)
    eval_res["uniform_nf4"] = pair_eval_stats(U, V, E, sign_np, idx_u_a, idx_u_b, "uniform_nf4", quant_fn=quantize_nf4_np)
    eval_res["top50k_nf4"] = pair_eval_stats(U, V, E, sign_np, idx_f_a, idx_f_b, "top50k_nf4", quant_fn=quantize_nf4_np)
    q_svdp5 = make_svdp5_nf4_quantizer(svdp5_w_np)
    eval_res["uniform_svdp5_nf4"] = pair_eval_stats(U, V, E, sign_np, idx_u_a, idx_u_b, "uniform_svdp5", quant_fn=q_svdp5)
    eval_res["top50k_svdp5_nf4"] = pair_eval_stats(U, V, E, sign_np, idx_f_a, idx_f_b, "top50k_svdp5", quant_fn=q_svdp5)
    for k in (256, 384):
        if k < D:
            eval_res[f"top50k_prefix{k}_f32"] = pair_eval_stats(U, V, E[:, :k], sign_np[:k], idx_f_a, idx_f_b, f"top50k_p{k}_f32")
            eval_res[f"top50k_prefix{k}_int8"] = pair_eval_stats(U, V, E[:, :k], sign_np[:k], idx_f_a, idx_f_b, f"top50k_p{k}_i8", quant_fn=quantize_int8_np)
            eval_res[f"top50k_prefix{k}_svdp5"] = pair_eval_stats(U, V, E[:, :k], sign_np[:k], idx_f_a, idx_f_b, f"top50k_p{k}_sp5", quant_fn=make_svdp5_nf4_quantizer(svdp5_w_np[:k]))

    # Save full outputs
    os.makedirs(args.out_dir, exist_ok=True)
    emb_path = os.path.join(args.out_dir, f"w2v_sym1_emb_{D}.f32")
    tmp_emb = emb_path + ".tmp"
    E.tofile(tmp_emb)
    os.replace(tmp_emb, emb_path)
    np.save(os.path.join(args.out_dir, "w2v_sym1_sign.npy"), sign_np)
    np.save(os.path.join(args.out_dir, "w2v_sym1_rms.npy"), rms_np)
    svdp5_w_np.tofile(os.path.join(args.out_dir, "w2v_sym1_svdp5_weight.f32"))

    # Save GPU worker minicache + sign.f32 (exact same word list & origRows as w2v_minicache.bin)
    mc_words, mc_orig, mc_dim = read_w2v_minicache_words(args.ref_minicache)
    print(f"[minicache] ref={args.ref_minicache} words={len(mc_words):,} ref_dim={mc_dim} -> out_dim={D}", flush=True)
    for i in range(min(1000, len(mc_words))):
        assert words[mc_orig[i]] == mc_words[i], f"minicache word mismatch at {i}: {words[mc_orig[i]]!r} != {mc_words[i]!r}"
    # Verify all words match orig_row
    bad_w = sum(1 for i, w in enumerate(mc_words) if words[mc_orig[i]] != w)
    assert bad_w == 0, f"minicache word mismatches: {bad_w}"
    E_sub = E[mc_orig]
    write_w2v_minicache(args.out_minicache, mc_words, mc_orig, E_sub, sign_np)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_sign_f32)), exist_ok=True)
    sign_np.tofile(args.out_sign_f32)
    print(f"[minicache] wrote {len(mc_words):,} words -> {args.out_minicache} + {args.out_sign_f32}", flush=True)

    meta = {
        "n_words": N,
        "dim": D,
        "gpu_pci_id": pci_id,
        "orth_err_fro": orth_err,
        "energy_retained": energy_ratio,
        "energy_retained_pct": round(energy_ratio * 100.0, 5),
        "prefix_energy_pct": prefix_energy,
        "n_pos_evals": n_pos,
        "n_neg_evals": n_neg,
        "top_abs_eval_0": float(lam_top[0].abs().item()),
        f"top_abs_eval_{D - 1}": float(lam_top[-1].abs().item()),
        f"dropped_abs_eval_{D}": float(evals_sorted[D].abs().item()),
        "minicache_words": len(mc_words),
        "eval": eval_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path = os.path.join(args.out_dir, "w2v_sym1_meta.json")
    with open(meta_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    os.replace(meta_path + ".tmp", meta_path)
    print(f"[DONE] w2v_sym1 saved -> {args.out_dir} ({meta['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
