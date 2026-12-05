# -*- coding: utf-8 -*-
"""Phase 5 改訂 Step 2: 確定 3 容量 (1GB / 5GB / 10GB) の実 prune-apply -> 新 1 本圧縮 w2v 生成
-> 実 pack -verify=true -> 243 列フル候補プール raw 特徴量抽出 (ローカル完結)。
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(EXP_DIR, "..", ".."))
WORK_ROOT = os.environ.get("KKC_DATA_DIR", os.path.join(ROOT_DIR, ".tmp", "work"))
STORAGE_ROOT = os.environ.get("KKC_STORAGE_DIR", WORK_ROOT)

KKCGO_BIN = os.environ.get("JASMINE_BIN", os.path.join(ROOT_DIR, "jasmine-conversion"))
FULL_CORPUS = os.environ.get("FULL_CORPUS_DIR", os.path.join(WORK_ROOT, "corpus_fw2_full"))
CHAR_REV_DIR = os.environ.get("CHAR_REV_DIR", os.path.join(STORAGE_ROOT, "parent_tables", "tables"))
CWN_ID_DIR = os.environ.get("CWN_ID_DIR", os.path.join(FULL_CORPUS, "tables_cword_id"))
REV_DICT_BIN = os.environ.get("REV_DICT_BIN", os.path.join(WORK_ROOT, "clean_dict", "rev_dict.bin"))
PRUNED_OPT_BASE = os.environ.get("PRUNED_OPT_BASE", os.path.join(WORK_ROOT, "exp_fw2_pruned_opt"))
PACKED_BASE = os.environ.get("PACKED_BASE", os.path.join(WORK_ROOT, "exp_fw2_packed"))
SAMPLES_YOMI4B = os.environ.get("SAMPLES_YOMI4B_DIR", os.path.join(ROOT_DIR, ".tmp", "kkc", "samples_yomi4b"))
META_MODELS_DIR = os.environ.get("META_MODELS_DIR", os.path.join(ROOT_DIR, ".tmp", "exp_fw2_full", "meta_v2", "models_winner"))
SCORE_CACHE_DIR = os.environ.get("SCORE_CACHE_DIR", os.path.join(STORAGE_ROOT, "score_cache_meta_v2"))
W2V_SYM_EMB_F32 = os.environ.get("W2V_SYM_EMB_F32", os.path.join(STORAGE_ROOT, "w2v_sym1", "w2v_sym1_emb_256.f32"))
W2V_SYM_SIGN_NPY = os.environ.get("W2V_SYM_SIGN_NPY", os.path.join(STORAGE_ROOT, "w2v_sym1", "w2v_sym1_sign.npy"))
W2V_EFF_NPY = os.environ.get("W2V_EFF_NPY", os.path.join(WORK_ROOT, "exp_fw2_step6_curves_meta_v2_winner", "w2v_eff.npy"))
FULL_VECTORS_TSV = os.environ.get("FULL_VECTORS_TSV", os.path.join(FULL_CORPUS, "stats", "vectors.tsv"))
SAMPLES_BIN = os.environ.get("SAMPLES_BIN", os.path.join(WORK_ROOT, "exp_fw2_fast_cache", "samples_yomi4b.bin"))
FULL_COLS_JSON = os.path.join(EXP_DIR, "cols_phase5_243_nopmi_w2vsym_full.json")

OUT_PREFIX = "p5_4tbl"
RAW_FEAT_BASE = os.environ.get("RAW_FEAT_BASE", os.path.join(WORK_ROOT, "exp_fw2_p5_raw"))
SCRATCH_DIR = os.environ.get("SCRATCH_DIR", os.path.join(WORK_ROOT, "fw2_scratch", "p5_4tbl_prune"))

BUDGET_LIMIT_BYTES = {
    "1GB": 1_000_000_000,
    "5GB": 5_000_000_000,
    "10GB": 10_000_000_000,
}


def run_cmd(args, corpus_name="corpus_fw2_full", extra_env=None):
    env = dict(os.environ)
    env["KKC_CORPUS"] = corpus_name
    if extra_env:
        env.update(extra_env)
    print(f"[CMD] KKC_CORPUS={corpus_name} {' '.join(args)}", flush=True)
    subprocess.run(args, cwd=ROOT_DIR, env=env, check=True)


def ensure_junction(link_path, target_path):
    if os.path.exists(link_path):
        subprocess.run(["cmd", "/c", "rmdir", link_path], check=True)
    subprocess.run(["cmd", "/c", "mklink", "/J", link_path, target_path], check=True)


def remove_junction(link_path):
    if os.path.exists(link_path):
        subprocess.run(["cmd", "/c", "rmdir", link_path], check=True)


def save_json_atomic(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def build_raw_thresh_from_go_thresh(th_go: dict) -> dict:
    wng = float(th_go["wng"])
    cwn = float(th_go["cwn"])
    ch = float(th_go["chr"])
    w2v = float(th_go["w2v"])
    return {
        "w2": wng,
        "w3": wng / 2.0,
        "cw2": cwn,
        "cw3": cwn / 2.0,
        "pair": 1e30,
        "c2": ch,
        "c3": ch,
        "c4": ch / 2.0,
        "w2v": w2v,
    }


def materialize_sym_w2v(out_stats_dir: str, thresh_w2v: float, w2v_dim: int,
                        words_order: list[str], emb_mm: np.memmap, eff: np.ndarray, sign_full: np.ndarray) -> int:
    """対称 1 本圧縮 w2v を (w2v_eff >= thresh_w2v, 先頭 w2v_dim 次元) で vectors.tsv + w2v_sym_sign.f32 へ書き出す."""
    t0 = time.time()
    os.makedirs(out_stats_dir, exist_ok=True)
    vec_out_tsv = os.path.join(out_stats_dir, "vectors_out.tsv")
    if os.path.isfile(vec_out_tsv):
        os.remove(vec_out_tsv)

    sign_slice = np.ascontiguousarray(sign_full[:w2v_dim], dtype=np.float32)
    if sign_slice.shape != (w2v_dim,) or not np.all((sign_slice == 1.0) | (sign_slice == -1.0)):
        raise RuntimeError(f"Invalid sign slice shape={sign_slice.shape}")
    sign_path = os.path.join(out_stats_dir, "w2v_sym_sign.f32")
    sign_slice.tofile(sign_path)

    vec_path = os.path.join(out_stats_dir, "vectors.tsv")
    if thresh_w2v >= 1e29:
        if os.path.isfile(vec_path):
            os.remove(vec_path)
        print(f"  [w2v-sym] thresh={thresh_w2v:.2e} -> 0 words (skipped vectors.tsv)", flush=True)
        return 0

    keep_mask = np.ones(len(words_order), dtype=bool) if thresh_w2v <= 0.0 else (eff.astype(np.float64) >= float(thresh_w2v))
    keep_idx = np.flatnonzero(keep_mask)
    n_keep = int(len(keep_idx))
    tmp_path = vec_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8", buffering=8 * 1024 * 1024) as f:
        chunk = 16384
        for lo in range(0, n_keep, chunk):
            hi = min(n_keep, lo + chunk)
            idxs = keep_idx[lo:hi]
            sub = np.asarray(emb_mm[idxs, :w2v_dim], dtype=np.float32)
            lines = []
            for r_i, g_idx in enumerate(idxs):
                vals = " ".join(f"{x:.9g}" for x in sub[r_i].tolist())
                lines.append(f"{words_order[g_idx]}\t{vals}\n")
            f.writelines(lines)
    os.replace(tmp_path, vec_path)
    print(f"  [w2v-sym] wrote {n_keep:,}/{len(words_order):,} words (dim={w2v_dim}, th={thresh_w2v:.4f}) in {time.time()-t0:.1f}s -> {vec_path}", flush=True)
    return n_keep


def verify_pack_sym_strict(bname: str, pack_out: str, pack_rep: dict, w2v_dim: int, expect_w2v: bool, expected_vecs: int | None = None):
    if not pack_rep.get("verified"):
        raise RuntimeError(f"pack -verify=true failed for {bname}: {pack_rep}")
    tot_b = int(pack_rep["total_bytes"])
    lim_b = BUDGET_LIMIT_BYTES[bname]
    if tot_b > lim_b:
        raise RuntimeError(f"pack size exceeded for {bname}: {tot_b} > {lim_b} ({tot_b/1e9:.6f} GB)")
    counts = pack_rep.get("counts") or {}
    if expect_w2v:
        if pack_rep.get("w2v_which") != "sym":
            raise RuntimeError(f"pack w2v_which != 'sym' for {bname}: {pack_rep.get('w2v_which')}")
        if int(counts.get("dim", -1)) != int(w2v_dim):
            raise RuntimeError(f"pack counts.dim mismatch for {bname}: got {counts.get('dim')} expected {w2v_dim}")
        n_vecs = int(counts.get("vecs", 0))
        if n_vecs <= 0:
            raise RuntimeError(f"pack counts.vecs <= 0 for {bname}: {counts}")
        if expected_vecs is not None and n_vecs != int(expected_vecs):
            raise RuntimeError(f"pack counts.vecs ({n_vecs}) != materialized ({expected_vecs}) for {bname}")
        in_files = glob.glob(os.path.join(pack_out, "vec_in.*"))
        out_files = glob.glob(os.path.join(pack_out, "vec_out.*"))
        sign_f = os.path.join(pack_out, "vec_sym.sign")
        if not in_files or out_files:
            raise RuntimeError(f"w2v sym pack files invalid for {bname}: in={in_files} out={out_files}")
        if not os.path.isfile(sign_f) or os.path.getsize(sign_f) != w2v_dim * 4:
            raise RuntimeError(f"vec_sym.sign missing or wrong size for {bname}: {sign_f}")
        if any(os.path.getsize(f) == 0 for f in in_files):
            raise RuntimeError(f"empty vec_in file for {bname}: {in_files}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allocs", default=os.path.join(PRUNED_OPT_BASE, "phase5_4tbl_optuna", "phase5_step1_final_allocs.json"))
    ap.add_argument("--budgets", default="10GB,5GB,1GB")
    ap.add_argument("--skip-prune", action="store_true")
    ap.add_argument("--skip-w2v", action="store_true")
    ap.add_argument("--skip-pack", action="store_true")
    ap.add_argument("--skip-features", action="store_true")
    ap.add_argument("--skip-scp", action="store_true", help="deprecated no-op (remote transfer has been removed)")
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    target_budgets = [b.strip() for b in args.budgets.split(",") if b.strip()]
    doc = json.load(open(args.allocs, encoding="utf-8"))
    winners = doc["winners"]
    for b in target_budgets:
        if b not in winners:
            raise KeyError(f"Budget {b} missing in winners of {args.allocs}")

    work_dir = os.path.join(ROOT_DIR, ".tmp", "exp_fw2_full", "p5_4tbl_step2")
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(SCRATCH_DIR, exist_ok=True)
    os.makedirs(RAW_FEAT_BASE, exist_ok=True)
    os.makedirs(PRUNED_OPT_BASE, exist_ok=True)
    os.makedirs(PACKED_BASE, exist_ok=True)

    # 1) 実 prune-apply (wng / cwn / chr のみ score_cache_meta_v2 活用で 1 パス同時実体化)
    raw_thresh_map = {b: build_raw_thresh_from_go_thresh(winners[b]["thresh_go"]) for b in target_budgets}
    thresh_json_path = os.path.join(work_dir, f"p5_raw_thresh_{'_'.join(target_budgets)}.json")
    save_json_atomic(thresh_json_path, raw_thresh_map)

    if not args.skip_prune:
        for b in target_budgets:
            cdir_old = os.path.join(PRUNED_OPT_BASE, f"{OUT_PREFIX}_{b}")
            if os.path.isdir(cdir_old):
                print(f"  [clean] removing existing pruned dir before prune-apply: {cdir_old}", flush=True)
                shutil.rmtree(cdir_old)
        w2v_modes_arg = ",".join(f"{b}:{winners[b]['w2v_mode']}" for b in target_budgets)
        print(f"\n================ [Step 2.1] prune-apply (wng/cwn/chr, score_cache={SCORE_CACHE_DIR}) ================", flush=True)
        cmd = [
            KKCGO_BIN, "prune-apply",
            "-corpus", FULL_CORPUS,
            "-char-rev-dir", CHAR_REV_DIR,
            "-cwn-id-dir", CWN_ID_DIR,
            "-rev-dict", REV_DICT_BIN,
            "-method", "meta",
            "-meta-models", META_MODELS_DIR,
            "-surviving", "chr,wng,cwn",
            "-skip-parts", "pmi,w2v",
            "-score-cache", SCORE_CACHE_DIR,
            "-count-mode", "log11",
            "-budgets", ",".join(target_budgets),
            "-w2v-modes", w2v_modes_arg,
            "-raw-thresh-file", thresh_json_path,
            "-out-prefix", OUT_PREFIX,
            "-out-base", PRUNED_OPT_BASE,
            "-scratch", SCRATCH_DIR,
            "-threads", "16",
        ]
        run_cmd(cmd)

    # 2) 新 1 本圧縮 w2v 実体化 (全語彙順 + w2v_sym1_emb_256.f32 + w2v_eff.npy)
    w2v_kept_counts = {}
    if not args.skip_w2v:
        print("\n================ [Step 2.2] materialize symmetric single-table w2v ================", flush=True)
        eff = np.load(W2V_EFF_NPY).astype(np.float32)
        sign_full = np.load(W2V_SYM_SIGN_NPY).astype(np.float32)
        words_order = []
        with open(FULL_VECTORS_TSV, encoding="utf-8") as f:
            for ln in f:
                tab = ln.find("\t")
                words_order.append(ln[:tab] if tab >= 0 else ln.strip())
        if len(words_order) != len(eff):
            raise RuntimeError(f"vectors.tsv words ({len(words_order)}) != w2v_eff ({len(eff)})")
        emb_mm = np.memmap(W2V_SYM_EMB_F32, dtype=np.float32, mode="r", shape=(len(words_order), 256))
        for b in target_budgets:
            w = winners[b]
            cdir = os.path.join(PRUNED_OPT_BASE, f"{OUT_PREFIX}_{b}")
            n_k = materialize_sym_w2v(
                os.path.join(cdir, "stats"),
                float(w["thresh_go"]["w2v"]),
                int(w["w2v_dim"]),
                words_order,
                emb_mm,
                eff,
                sign_full,
            )
            w2v_kept_counts[b] = n_k
        del emb_mm

    # 3) 各予算で pack -verify=true -> pack専用ファイル掃除 -> 243列 raw 特徴抽出
    summary = {"phase": "phase5_step2_materialize", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "budgets": {}}
    process_order = sorted(target_budgets, key=lambda b: BUDGET_LIMIT_BYTES[b], reverse=True)
    for b in process_order:
        bt0 = time.time()
        w = winners[b]
        wdim = int(w["w2v_dim"])
        wmode = str(w["w2v_mode"])
        expect_w2v = float(w["thresh_go"]["w2v"]) < 1e29
        cdir = os.path.join(PRUNED_OPT_BASE, f"{OUT_PREFIX}_{b}")
        pack_out = os.path.join(PACKED_BASE, f"{b}_{OUT_PREFIX}")
        pack_rep_path = os.path.join(pack_out, "pack_report.json")
        raw_dir = os.path.join(RAW_FEAT_BASE, f"{OUT_PREFIX}_{b}")

        if not args.skip_pack:
            print(f"\n================ [Step 2.3] pack -verify=true ({b}, sym {wdim}d {wmode}) ================", flush=True)
            if os.path.isdir(pack_out):
                shutil.rmtree(pack_out)
            pack_cmd = [
                KKCGO_BIN, "pack",
                "-tables", os.path.join(cdir, "tables"),
                "-cwn-id-dir", os.path.join(cdir, "tables_cword_id"),
                "-stats", os.path.join(cdir, "stats"),
                "-char-rev-dir", os.path.join(cdir, "tables"),
                "-out", pack_out,
                "-count-mode", "log11",
                "-w2v-mode", wmode,
                "-w2v-which", ("sym" if expect_w2v else "none"),
                "-skip-tables", "pair",
                "-verify=true",
            ]
            run_cmd(pack_cmd)

        pack_rep = json.load(open(pack_rep_path, encoding="utf-8"))
        verify_pack_sym_strict(b, pack_out, pack_rep, wdim, expect_w2v, expected_vecs=w2v_kept_counts.get(b))
        counts = pack_rep.get("counts") or {}
        print(
            f"  [pack {b}] real={pack_rep['total_gb']:.4f}GB (pred={w['pred_pack_gb']:.4f}GB, "
            f"verified={pack_rep['verified']}, vecs={counts.get('vecs')}, dim={counts.get('dim')})",
            flush=True,
        )

        # pack 専用ファイルを掃除して一時ディスク余白を確保
        for rel_p in (
            os.path.join("tables", "trigram_keys.npy"),
            os.path.join("tables", "trigram_counts.npy"),
            os.path.join("tables", "char_rev_keys.npy"),
            os.path.join("tables", "char_rev_counts.npy"),
        ):
            fp = os.path.join(cdir, rel_p)
            if os.path.isfile(fp):
                os.remove(fp)
        shutil.rmtree(os.path.join(cdir, "tables_cword_id"), ignore_errors=True)

        # フル候補プールの raw 特徴量抽出 (w2v > 0 なら 243 列固定、0 語時は w2v 系 81 列を厳密除外)
        if expect_w2v:
            cols_json_use = FULL_COLS_JSON
            expected_ncols = 243
        else:
            raw_doc = json.load(open(FULL_COLS_JSON, encoding="utf-8"))
            base_cols = list(raw_doc["cols"]) if isinstance(raw_doc, dict) else list(raw_doc)
            now2v_cols = [
                c for c in base_cols
                if not (
                    c.startswith(("vec_w2v.", "vec_w2vio.", "vec_w2vid."))
                    or any(k in c for k in (".cos", ".d_cos", ".dotio", ".d_dotio"))
                )
            ]
            if len(now2v_cols) != 162:
                raise RuntimeError(f"Expected 162 non-w2v cols, got {len(now2v_cols)}")
            cols_json_use = os.path.join(work_dir, f"cols_phase5_now2v_{b}.json")
            save_json_atomic(cols_json_use, {"cols": now2v_cols, "n_cols": len(now2v_cols)})
            expected_ncols = len(now2v_cols)

        junc_name = f"corpus_{OUT_PREFIX}_{b}"
        junc_path = os.path.join(ROOT_DIR, ".tmp", "kkc", junc_name)
        ensure_junction(junc_path, cdir)
        try:
            if not args.skip_features:
                print(f"\n================ [Step 2.4] features -prefetch -out-raw ({b}, {expected_ncols} cols) ================", flush=True)
                if os.path.isdir(raw_dir):
                    shutil.rmtree(raw_dir)
                os.makedirs(raw_dir, exist_ok=True)
                feat_cmd = [
                    KKCGO_BIN, "features", "-prefetch",
                    "-samples", SAMPLES_YOMI4B,
                    "-samples-bin", SAMPLES_BIN,
                    "-cols-file", cols_json_use,
                    "-out-raw",
                    "-out", raw_dir,
                    "-threads", str(args.threads),
                    "-quant-counts", "log11",
                    "-quant-w2v", wmode,
                ]
                if expect_w2v:
                    feat_cmd += ["-w2v-sym-sign", os.path.join(cdir, "stats", "w2v_sym_sign.f32")]
                feat_cmd += ["train", "valid"]
                run_cmd(feat_cmd, corpus_name=junc_name)
        finally:
            remove_junction(junc_path)

        raw_meta = json.load(open(os.path.join(raw_dir, "meta.json"), encoding="utf-8"))
        if len(raw_meta["cols"]) != expected_ncols:
            raise RuntimeError(f"Expected {expected_ncols} raw cols for {b}, got {len(raw_meta['cols'])}")

        # リモート GPU サーバーへ転送する場合は、必要に応じて別途 rsync / scp 等で raw_dir を転送してください。

        summary["budgets"][b] = {
            "w2v_dim": wdim,
            "w2v_mode": wmode,
            "w2v_kept_words": w2v_kept_counts.get(b),
            "pred_pack_gb": w["pred_pack_gb"],
            "real_pack_gb": pack_rep["total_gb"],
            "real_pack_bytes": pack_rep["total_bytes"],
            "verified": pack_rep["verified"],
            "pack_dir": pack_out,
            "corpus_dir": cdir,
            "raw_dir": raw_dir,
            "n_raw_cols": len(raw_meta["cols"]),
            "elapsed_sec": round(time.time() - bt0, 1),
        }
        save_json_atomic(os.path.join(work_dir, "step2_materialize_summary.json"), summary)

    summary["total_elapsed_sec"] = round(time.time() - t0, 1)
    save_json_atomic(os.path.join(work_dir, "step2_materialize_summary.json"), summary)
    print(f"\n=== PHASE 5 STEP 2 ALL DONE ({summary['total_elapsed_sec']}s) ===", flush=True)


if __name__ == "__main__":
    main()
