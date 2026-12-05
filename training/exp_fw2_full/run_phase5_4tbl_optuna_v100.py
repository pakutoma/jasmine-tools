# -*- coding: utf-8 -*-
"""Phase 5 改訂 Step 1: 4 テーブル (wng / chr / cwn / w2v) 3 次元連続 Optuna (6 Study × 30 試行)
＋ 各容量帯上位候補の 5-seed CUDA 直接比較による最終配分・w2v 仕様自動確定 (V100 2-GPU 並列)。

仕様:
  - cwn ベクトル化は不採用確定。pmi = 0 固定、count_mode = log11。
  - w2v は対称 1 本圧縮版 (E + sign)。1GB では 128d / 192d / 256d 先頭スライス後に
    スライス後次元単位で nf4 再量子化して比較。
  - 全 6 Study で 188 列 (pmi / out·out 27 列 / cwn 埋め込み除外) を厳密統一。
  - 3 次元連続 beta_uniform stick-breaking + GPSampler(n_startup_trials=8) + Constant Liar 2-GPU 並列。
  - LightGBM 学習は V100 CUDA のみ (CPU 学習一切なし)。
"""
import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import optuna

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import lgb_lib as L  # noqa: E402
import v100_gpu_worker as W  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)

EXCLUDED_PCI_SUFFIX = ":04:00.0"

FIXED_OVERHEAD = 133_520_000
BUDGET_LIMIT_BYTES = {
    "1GB": 1_000_000_000,
    "5GB": 5_000_000_000,
    "10GB": 10_000_000_000,
}
DYN_BUDGET_BYTES = {
    "1GB": 858_480_000,
    "5GB": 4_841_480_000,
    "10GB": 9_821_480_000,
}

# 対称 1 本 w2v のバイト単価 (vec.row 4B/語は FIXED_OVERHEAD に計上済み) + 符号ベクトル (fp32 * dim)
W2V_BPE = {
    (64, "nf4"): 36,    # 64/2 + 4
    (96, "nf4"): 52,    # 96/2 + 4
    (128, "nf4"): 68,   # 128/2 + 4
    (128, "int8"): 132, # 128 + 4
    (192, "nf4"): 100,  # 192/2 + 4
    (256, "nf4"): 132,  # 256/2 + 4
    (256, "int8"): 260, # 256 + 4
}

STUDIES = [
    {"name": "1GB_w2v_128d_nf4",  "budget": "1GB",  "w2v_dim": 128, "w2v_mode": "nf4"},
    {"name": "1GB_w2v_192d_nf4",  "budget": "1GB",  "w2v_dim": 192, "w2v_mode": "nf4"},
    {"name": "1GB_w2v_256d_nf4",  "budget": "1GB",  "w2v_dim": 256, "w2v_mode": "nf4"},
    {"name": "5GB_w2v_256d_nf4",  "budget": "5GB",  "w2v_dim": 256, "w2v_mode": "nf4"},
    {"name": "5GB_w2v_256d_int8", "budget": "5GB",  "w2v_dim": 256, "w2v_mode": "int8"},
    {"name": "10GB_w2v_256d_int8","budget": "10GB", "w2v_dim": 256, "w2v_mode": "int8"},
]

# Pass 2 採用点の参考配分 (seed0 構築用)
PASS2_REF_MB = {
    "1GB":  {"wng": 277.90, "chr": 274.62, "cwn": 125.09, "w2v_frac": 0.464},
    "5GB":  {"wng": 2565.13, "chr": 751.28, "cwn": 1110.75, "w2v_frac": 1.000},
    "10GB": {"wng": 3539.39, "chr": 2160.39, "cwn": 3498.30, "w2v_frac": 0.788},
}


def save_json_atomic(path: str, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_jsonl(path: str, rec: dict):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def compute_score(v_ll_min: float, net0_smooth: float) -> float:
    return (-float(v_ll_min) / 0.001) + 0.5 * (float(net0_smooth) / 10.0)


def query_gpu_pci_map() -> dict[int, str]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
        text=True,
    )
    res = {}
    for ln in out.strip().splitlines():
        if not ln.strip():
            continue
        idx_s, pci = [x.strip() for x in ln.split(",", 1)]
        res[int(idx_s)] = pci
    return res


def build_unified_188_cols(src_nopmi_path: str, out_cols_path: str) -> list[str]:
    """全 6 Study 統一の 188 列 (pmi / out·out 系 / cwn_emb 除外 + w2v_iodot 追加) を構築・検証する."""
    raw = json.load(open(src_nopmi_path, encoding="utf-8"))
    base = list(raw["cols"]) if isinstance(raw, dict) and "cols" in raw else list(raw)
    w2v_out_prefixes = ("vec_w2vo.", "ralt.coso_", "ralt.d_coso_", "lr.coso_", "lr.d_coso_")
    cleaned = [
        c for c in base
        if (not c.startswith(w2v_out_prefixes))
        and (not c.startswith("cwv."))
        and (not c.startswith("cwv3."))
        and ("fpmi" not in c)
    ]
    for c in L.W2V_IODOT_COLS:
        if c not in cleaned:
            cleaned.append(c)
    if len(cleaned) != 188:
        raise RuntimeError(f"Expected exactly 188 unified cols, got {len(cleaned)} from {src_nopmi_path}")
    # pair テーブル由来の pmi / sppmi / out·out が一切含まれないことを厳密検証
    for c in cleaned:
        if ("pmi" in c) and (not c.startswith(("cbnd.", "cwn."))):
            raise RuntimeError(f"Unexpected pair-table pmi col in 188 cols: {c}")
        if c.startswith(w2v_out_prefixes):
            raise RuntimeError(f"Unexpected w2v_out col in 188 cols: {c}")
    save_json_atomic(out_cols_path, {"cols": cleaned, "n_cols": len(cleaned)})
    return cleaned


class CurveMeta4Tbl:
    """curves_meta.json による 4 テーブル (wng, chr, cwn, w2v) 容量 <-> しきい値厳密変換."""

    def __init__(self, curves_meta_path: str):
        d = json.load(open(curves_meta_path, encoding="utf-8"))
        self.bins = int(d["hist_bins"])
        self.hmin = float(d["hist_min"])
        self.hmax = float(d["hist_max"])
        self.step = (self.hmax - self.hmin) / self.bins
        self.hists = {}
        for k, h in d["hists"].items():
            cnt = np.asarray(h["cnt"], dtype=np.int64)
            byt = np.asarray(h["bytes"], dtype=np.int64)
            cum_cnt = np.cumsum(cnt[::-1])[::-1]
            cum_byt = np.cumsum(byt[::-1])[::-1]
            self.hists[k] = {
                "cum_cnt": cum_cnt,
                "cum_byt": cum_byt,
                "tot_cnt": int(cum_cnt[0]),
                "tot_byt": int(cum_byt[0]),
            }
        if self.hists["w2v"]["tot_cnt"] <= 0:
            raise RuntimeError("empty w2v histogram in curves_meta.json")

    def bin_lo_val(self, b: int) -> float:
        return math.exp(self.hmin + b * self.step)

    def max_bytes(self, table: str, w2v_dim: int, w2v_mode: str) -> int:
        if table == "w2v":
            bpe = W2V_BPE[(w2v_dim, w2v_mode)]
            return int(self.hists["w2v"]["tot_cnt"]) * bpe + w2v_dim * 4
        return int(self.hists[table]["tot_byt"])

    def max_mb_map(self, w2v_dim: int, w2v_mode: str) -> dict[str, float]:
        return {
            t: self.max_bytes(t, w2v_dim, w2v_mode) / 1e6
            for t in ("wng", "chr", "cwn", "w2v")
        }

    def thresh_for_bytes(self, table: str, target_bytes: float, w2v_dim: int, w2v_mode: str) -> tuple[float, int]:
        if target_bytes <= 0.0:
            return 1e30, 0
        if table == "w2v":
            bpe = W2V_BPE[(w2v_dim, w2v_mode)]
            sign_b = w2v_dim * 4
            if target_bytes < bpe + sign_b:
                return 1e30, 0
            cum_cnt = self.hists["w2v"]["cum_cnt"]
            tot_b = int(cum_cnt[0]) * bpe + sign_b
            if target_bytes >= tot_b:
                return 0.0, tot_b
            max_cnt = int((target_bytes - sign_b) // bpe)
            # cum_cnt は降順。cum_cnt[b] <= max_cnt となる最小 bin b を探す
            idx = int(np.searchsorted(-cum_cnt, -max_cnt, side="left"))
            if idx >= self.bins or cum_cnt[idx] <= 0:
                return 1e30, 0
            act_b = int(cum_cnt[idx]) * bpe + sign_b
            return self.bin_lo_val(idx), act_b

        cum_byt = self.hists[table]["cum_byt"]
        tot_b = int(cum_byt[0])
        if target_bytes >= tot_b:
            return 0.0, tot_b
        idx = int(np.searchsorted(-cum_byt, -int(target_bytes), side="left"))
        if idx >= self.bins or cum_byt[idx] <= 0:
            return 1e30, 0
        return self.bin_lo_val(idx), int(cum_byt[idx])


def params_to_alloc_mb(params: dict, dyn_mb: float, max_mb: dict[str, float]) -> dict[str, float]:
    """3 次元連続 beta_uniform stick-breaking -> 4 テーブル配分 (MB)。余剰上限キャップ再配分込み."""
    w2v_frac = float(np.clip(params["w2v_frac"], 0.0, 1.0))
    z_wng = float(np.clip(params["z_wng"], 0.0, 1.0))
    z_chr = float(np.clip(params["z_chr"], 0.0, 1.0))

    w2v_mb = w2v_frac * min(max_mb["w2v"], dyn_mb)
    rem = max(0.0, dyn_mb - w2v_mb)

    # K=3 単体上の一様サンプリング: Beta(1, 2) 逆 CDF = 1 - sqrt(1 - z_wng)
    p_wng = 1.0 - math.sqrt(max(0.0, 1.0 - z_wng))
    p_chr = (1.0 - p_wng) * z_chr
    p_cwn = max(0.0, 1.0 - p_wng - p_chr)

    alloc = {
        "wng": rem * p_wng,
        "chr": rem * p_chr,
        "cwn": rem * p_cwn,
    }
    # テーブル上限超過分を未飽和テーブルへ反復再配分 (予算の無駄遣い防止)
    for _ in range(4):
        excess = 0.0
        free_keys = []
        for k in ("wng", "chr", "cwn"):
            if alloc[k] > max_mb[k] + 1e-9:
                excess += alloc[k] - max_mb[k]
                alloc[k] = max_mb[k]
            elif alloc[k] < max_mb[k] - 1e-9:
                free_keys.append(k)
        if excess <= 1e-6 or not free_keys:
            break
        free_sum = sum(alloc[k] for k in free_keys)
        if free_sum > 1e-9:
            for k in free_keys:
                alloc[k] += excess * (alloc[k] / free_sum)
        else:
            for k in free_keys:
                alloc[k] += excess / len(free_keys)

    alloc["w2v"] = w2v_mb
    return alloc


def shares_to_beta_params(wng_share: float, chr_share: float, cwn_share: float) -> tuple[float, float]:
    s = max(wng_share + chr_share + cwn_share, 1e-12)
    pw = float(np.clip(wng_share / s, 0.0, 1.0))
    pc = float(np.clip(chr_share / s, 0.0, 1.0))
    # p_wng = 1 - sqrt(1 - z_wng) => z_wng = 1 - (1 - p_wng)^2
    z_wng = float(np.clip(1.0 - (1.0 - pw) ** 2, 0.0, 1.0))
    rem = max(1.0 - pw, 1e-12)
    z_chr = float(np.clip(pc / rem, 0.0, 1.0))
    return z_wng, z_chr


def build_initial_seeds(budget: str) -> list[tuple[str, dict]]:
    ref = PASS2_REF_MB[budget]
    zw_p2, zc_p2 = shares_to_beta_params(ref["wng"], ref["chr"], ref["cwn"])
    # バランス別点 (seed1: w2v full かつ Pass 2 と明確に異なる比率, seed2: 中間 w2v_frac で全予算 L1 >= 0.25)
    if budget == "1GB":
        zw_alt, zc_alt = shares_to_beta_params(0.35, 0.35, 0.30)
        zw_s2, zc_s2 = shares_to_beta_params(0.45, 0.35, 0.20)
        s2_w2v = 0.75
    elif budget == "5GB":
        zw_alt, zc_alt = shares_to_beta_params(0.48, 0.22, 0.30)
        zw_s2, zc_s2 = zw_p2, zc_p2
        s2_w2v = 0.50
    else:
        zw_alt, zc_alt = shares_to_beta_params(0.30, 0.20, 0.50)
        zw_s2, zc_s2 = zw_p2, zc_p2
        s2_w2v = 0.40

    seeds = [
        ("seed0_pass2_ratio", {"w2v_frac": float(ref["w2v_frac"]), "z_wng": zw_p2, "z_chr": zc_p2}),
        ("seed1_w2v_full_alt", {"w2v_frac": 1.0, "z_wng": zw_alt, "z_chr": zc_alt}),
        ("seed2_w2v_mid", {"w2v_frac": s2_w2v, "z_wng": zw_s2, "z_chr": zc_s2}),
        ("seed3_w2v_zero", {"w2v_frac": 0.0, "z_wng": zw_p2, "z_chr": zc_p2}),
    ]
    # 全シードペアが L1 距離 >= 0.08 以上離れていることを検証
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            l1 = sum(abs(seeds[i][1][k] - seeds[j][1][k]) for k in ("w2v_frac", "z_wng", "z_chr"))
            if l1 < 0.08:
                raise RuntimeError(f"Duplicate/near-duplicate seeds for {budget}: {seeds[i][0]} vs {seeds[j][0]} (L1={l1:.4f})")
    return seeds


def evaluate_alloc_spec(cm: CurveMeta4Tbl, budget: str, alloc_mb: dict[str, float], w2v_dim: int, w2v_mode: str):
    th_wng, act_wng = cm.thresh_for_bytes("wng", alloc_mb["wng"] * 1e6, w2v_dim, w2v_mode)
    th_chr, act_chr = cm.thresh_for_bytes("chr", alloc_mb["chr"] * 1e6, w2v_dim, w2v_mode)
    th_cwn, act_cwn = cm.thresh_for_bytes("cwn", alloc_mb["cwn"] * 1e6, w2v_dim, w2v_mode)
    th_w2v, act_w2v = cm.thresh_for_bytes("w2v", alloc_mb["w2v"] * 1e6, w2v_dim, w2v_mode)

    pred_tot = FIXED_OVERHEAD + act_wng + act_chr + act_cwn + act_w2v
    limit_b = BUDGET_LIMIT_BYTES[budget]
    if pred_tot > limit_b:
        raise RuntimeError(f"Budget overflow for {budget}: pred={pred_tot} > limit={limit_b}")

    thresh_go = {
        "wng": th_wng,
        "chr": th_chr,
        "cwn": th_cwn,
        "pmi": 1e30,
        "w2v": th_w2v,
    }
    actual_mb = {
        "wng": round(act_wng / 1e6, 2),
        "chr": round(act_chr / 1e6, 2),
        "cwn": round(act_cwn / 1e6, 2),
        "w2v": round(act_w2v / 1e6, 2),
    }
    return thresh_go, actual_mb, round(pred_tot / 1e9, 5)


class PersistentGoExtractor:
    """常駐 kkcgo_fw2_linux -batch-stdin プロセス (w2v_dim + quant_w2v をリクエスト単位切替)."""

    def __init__(self, kkcgo_bin: str, work_root: str, load_cache: str, samples_bin: str,
                 w2v_cache: str, w2v_sym_sign: str, cols_file: str, filter_scores: str, threads: int = 12):
        cmd = [
            kkcgo_bin, "features",
            "-load-cache", load_cache,
            "-samples-bin", samples_bin,
            "-w2v-cache", w2v_cache,
            "-w2v-sym-sign", w2v_sym_sign,
            "-cols-file", cols_file,
            "-filter-scores", filter_scores,
            "-batch-stdin",
            "-threads", str(threads),
            "train", "valid",
        ]
        env = os.environ.copy()
        env["KKC_CORPUS"] = "corpus_fw2_full"
        self.proc = subprocess.Popen(
            cmd,
            cwd=work_root,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        ready = False
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.wait()
                raise RuntimeError(f"kkcgo batch exited before ready rc={rc}")
            s = line.strip()
            print(f"  [go] {s}", flush=True)
            if "[batch:ready]" in s:
                ready = True
                break
        if not ready:
            raise RuntimeError("kkcgo batch did not reach ready")

    def extract(self, out_dir: str, thresh_go: dict, quant_counts: str, quant_w2v: str, w2v_dim: int) -> dict:
        req = {
            "out": out_dir,
            "thresh": thresh_go,
            "quant_counts": quant_counts,
            "quant_w2v": quant_w2v,
            "w2v_dim": int(w2v_dim),
            "names": ["train", "valid"],
            "write_labels": True,
        }
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.wait()
                raise RuntimeError(f"kkcgo batch died mid-extract rc={rc}")
            s = line.strip()
            if s.startswith("BATCH_RESULT "):
                res = json.loads(s[len("BATCH_RESULT "):])
                if not res.get("ok"):
                    raise RuntimeError(f"kkcgo batch failed: {res}")
                return res

    def close(self):
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait(timeout=15)
        except Exception:
            self.proc.kill()


def _gpu_worker(args):
    (raw_dir, tag, seeds, gpu_id, num_threads, result_path) = args
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(int(gpu_id))
    payload = None
    try:
        d = L.load_raw_feat_dir(raw_dir)
        cols = list(d["cols"])
        if len(cols) != 188:
            raise RuntimeError(f"Expected 188 cols in raw_dir {raw_dir}, got {len(cols)}")
        Xtr = np.ascontiguousarray(d["train"]["X"], dtype=np.float32)
        Xva = np.ascontiguousarray(d["valid"]["X"], dtype=np.float32)
        va_sub = dict(d["valid"])
        va_sub["X"] = Xva
        va_sub["names"] = cols
        y_tr = d["train"]["y"]
        groups_tr = d["train"]["groups"]
        del d
        gc.collect()

        res = L.train_multiseed_shared_dataset(
            tag=tag,
            cols=cols,
            Xtr=Xtr,
            y_tr=y_tr,
            groups_tr=groups_tr,
            va_sub=va_sub,
            seeds=tuple(seeds),
            models_dir=None,
            save_models=False,
            fast_search=True,
            device="cuda",
            gpu_device_id=0,
            num_threads=num_threads,
            deterministic=False,
        )
        res["gpu_id"] = int(gpu_id)
        del Xtr, Xva, va_sub
        gc.collect()
        payload = {"ok": True, "result": res}
    except Exception as e:
        import traceback
        payload = {"ok": False, "error": repr(e), "traceback": traceback.format_exc()}
    finally:
        if payload is not None:
            tmp = result_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, result_path)


class DualGpuPool:
    """2-GPU (GPU 0, GPU 1) 並列パイプライン (除外 GPU ガード + 温度 < 80C 厳格監視)."""

    def __init__(self, extractor: PersistentGoExtractor, gpus=(0, 1), threads_per_gpu=6,
                 shm_root="/dev/shm/kkc_p5_4tbl", max_temp_c=80.0):
        self.pci_map = query_gpu_pci_map()
        for g in gpus:
            if g not in self.pci_map or self.pci_map[g].lower().endswith(EXCLUDED_PCI_SUFFIX):
                raise RuntimeError(f"Invalid or excluded GPU {g}: {self.pci_map}")
        self.extractor = extractor
        self.gpus = list(gpus)
        self.threads_per_gpu = int(threads_per_gpu)
        self.shm_root = shm_root
        self.max_temp_c = float(max_temp_c)
        self.slots = {g: None for g in self.gpus}
        self.ctx = mp.get_context("spawn")
        shutil.rmtree(self.shm_root, ignore_errors=True)
        os.makedirs(self.shm_root, exist_ok=True)

    def free_gpus(self) -> list[int]:
        return [g for g in self.gpus if self.slots[g] is None]

    def busy_count(self) -> int:
        return sum(1 for g in self.gpus if self.slots[g] is not None)

    def check_temps(self) -> list[dict]:
        temps = W.query_gpu_temps(strict=True)
        active_t = [t for t in temps if t["gpu"] in self.gpus]
        if len(active_t) != len(self.gpus):
            raise RuntimeError(f"Missing GPU telemetry for gpus={self.gpus}: got {temps}")
        for t in active_t:
            if t["temp_c"] is None or (not np.isfinite(t["temp_c"])) or float(t["temp_c"]) >= self.max_temp_c:
                raise RuntimeError(f"GPU thermal stop (>= {self.max_temp_c}C): {temps}")
        return temps

    def submit(self, gpu_id: int, tag: str, thresh_go: dict, w2v_dim: int, w2v_mode: str, seeds: tuple[int, ...], meta: dict):
        if self.slots[gpu_id] is not None:
            raise RuntimeError(f"GPU {gpu_id} already busy")
        self.check_temps()
        raw_dir = os.path.join(self.shm_root, f"{tag}_g{gpu_id}_{int(time.time()*1000)%100000}")
        shutil.rmtree(raw_dir, ignore_errors=True)
        os.makedirs(raw_dir, exist_ok=True)
        t_sub = time.time()
        go_res = self.extractor.extract(raw_dir, thresh_go, quant_counts="log11", quant_w2v=w2v_mode, w2v_dim=w2v_dim)
        result_path = os.path.join(raw_dir, "worker_result.json")
        proc = self.ctx.Process(
            target=_gpu_worker,
            args=((raw_dir, tag, seeds, gpu_id, self.threads_per_gpu, result_path),),
        )
        proc.start()
        self.slots[gpu_id] = {
            "proc": proc,
            "tag": tag,
            "raw_dir": raw_dir,
            "result_path": result_path,
            "go_sec": float(go_res["elapsed_s"]),
            "t_submit": t_sub,
            "meta": meta,
        }

    def _collect(self, gid: int) -> dict:
        slot = self.slots[gid]
        proc = slot["proc"]
        raw_dir = slot["raw_dir"]
        result_path = slot["result_path"]
        tag = slot["tag"]
        try:
            proc.join()
            payload = None
            if os.path.isfile(result_path):
                with open(result_path, encoding="utf-8") as rf:
                    payload = json.load(rf)
            if proc.exitcode != 0 or payload is None or not payload.get("ok"):
                raise RuntimeError(f"GPU {gid} worker failed for {tag}: rc={proc.exitcode} payload={payload}")
            res = payload["result"]
            v_ll = float(res["mean_v_ll_min"])
            sm = float(res["mean_net0_smooth_star"])
            if not (np.isfinite(v_ll) and np.isfinite(sm)):
                raise RuntimeError(f"Non-finite metric for {tag}: v_ll={v_ll} sm={sm}")
            for ps in res["per_seed"]:
                if int(ps["n_trees"]) <= 0 or (not np.isfinite(ps["v_ll_min"])) or (not np.isfinite(ps["net0_smooth_star"])):
                    raise RuntimeError(f"Invalid per-seed result for {tag}: {ps}")
            temps = self.check_temps()
            return {
                "tag": tag,
                "gpu_id": gid,
                "gpu_pci_id": self.pci_map[gid],
                "go_sec": slot["go_sec"],
                "train_sec": res["total_sec"],
                "wall_sec": round(time.time() - slot["t_submit"], 2),
                "train_result": res,
                "temps": temps,
                "meta": slot["meta"],
            }
        finally:
            self.slots[gid] = None
            shutil.rmtree(raw_dir, ignore_errors=True)

    def poll_completed(self) -> list[dict]:
        done = []
        for g in self.gpus:
            if self.slots[g] is not None and not self.slots[g]["proc"].is_alive():
                done.append(self._collect(g))
        return done

    def wait_any(self, poll_sec: float = 1.0) -> list[dict]:
        while True:
            done = self.poll_completed()
            if done:
                return done
            time.sleep(poll_sec)

    def wait_all(self) -> list[dict]:
        out = []
        while self.busy_count() > 0:
            out.extend(self.wait_any())
        return out

    def abort_all(self):
        for g in self.gpus:
            sl = self.slots.get(g)
            if sl is not None:
                if sl["proc"].is_alive():
                    sl["proc"].terminate()
                    sl["proc"].join(timeout=5)
                shutil.rmtree(sl["raw_dir"], ignore_errors=True)
                self.slots[g] = None
        shutil.rmtree(self.shm_root, ignore_errors=True)


def propose_with_constant_liar(study: optuna.Study, running_params: list[dict], n_startup_trials: int = 8, seed: int = 42):
    """2-GPU 並列 GPSampler + Constant Liar 提案 (3 次元連続空間)."""
    dists = {
        "w2v_frac": optuna.distributions.FloatDistribution(0.0, 1.0),
        "z_wng": optuna.distributions.FloatDistribution(0.0, 1.0),
        "z_chr": optuna.distributions.FloatDistribution(0.0, 1.0),
    }
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    queued = [t for t in study.trials if t.state == optuna.trial.TrialState.WAITING]
    if queued or len(complete) < n_startup_trials or not running_params:
        trial = study.ask(dists)
        return trial, {k: float(trial.params[k]) for k in dists}

    liar_val = float(np.median([t.value for t in complete]))
    tmp_study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.GPSampler(
            seed=seed + len(complete) * 17 + len(running_params),
            n_startup_trials=n_startup_trials,
            deterministic_objective=False,
        ),
    )
    for t in complete:
        tmp_study.add_trial(optuna.trial.create_trial(params=t.params, distributions=dists, value=t.value))
    for rp in running_params:
        tmp_study.add_trial(optuna.trial.create_trial(params=rp, distributions=dists, value=liar_val))
    sug = tmp_study.ask(dists)
    params = {k: float(sug.params[k]) for k in dists}
    study.enqueue_trial(params)
    trial = study.ask(dists)
    return trial, params


def run_study(spec: dict, n_trials: int, out_dir: str, cm: CurveMeta4Tbl, pool: DualGpuPool) -> dict:
    study_name = f"p5_4tbl_{spec['name']}"
    budget = spec["budget"]
    w2v_dim = int(spec["w2v_dim"])
    w2v_mode = str(spec["w2v_mode"])
    dyn_mb = DYN_BUDGET_BYTES[budget] / 1e6
    max_mb = cm.max_mb_map(w2v_dim, w2v_mode)

    db_path = os.path.join(out_dir, f"optuna_{study_name}.db")
    jsonl_path = os.path.join(out_dir, f"trials_{study_name}.jsonl")
    summary_path = os.path.join(out_dir, f"summary_{study_name}.json")

    storage = f"sqlite:///{db_path}"
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.GPSampler(seed=42, n_startup_trials=8, deterministic_objective=False),
    )
    # 異常中断で残存した RUNNING trial を掃除
    for t in study.trials:
        if t.state == optuna.trial.TrialState.RUNNING:
            study.tell(t.number, state=optuna.trial.TrialState.FAIL)

    existing_complete = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
    if existing_complete >= n_trials and os.path.isfile(summary_path):
        print(f"[{study_name}] already complete ({existing_complete}/{n_trials}), skipping.", flush=True)
        return json.load(open(summary_path, encoding="utf-8"))

    if len(study.trials) == 0:
        init_seeds = build_initial_seeds(budget)
        for sname, sp in init_seeds:
            study.enqueue_trial(sp, user_attrs={"seed_name": sname})
        print(f"[{study_name}] enqueued {len(init_seeds)} initial seeds: {[x[0] for x in init_seeds]}", flush=True)

    running_trials = {}  # gid -> (trial, params)

    def record_done(done_obj: dict):
        gid = done_obj["gpu_id"]
        trial, params = running_trials.pop(gid)
        tr = done_obj["train_result"]
        score = compute_score(tr["mean_v_ll_min"], tr["mean_net0_smooth_star"])
        study.tell(trial, score)

        m = done_obj["meta"]
        rec = {
            "trial": int(trial.number),
            "study": study_name,
            "budget": budget,
            "w2v_dim": w2v_dim,
            "w2v_mode": w2v_mode,
            "gpu_id": gid,
            "gpu_pci_id": done_obj["gpu_pci_id"],
            "seed_name": trial.user_attrs.get("seed_name", ""),
            "params": params,
            "alloc_mb": m["alloc_mb"],
            "actual_mb": m["actual_mb"],
            "pred_pack_gb": m["pred_pack_gb"],
            "thresh_go": m["thresh_go"],
            "score": round(score, 6),
            "mean_v_ll_min": tr["mean_v_ll_min"],
            "std_v_ll_min": tr["std_v_ll_min"],
            "mean_net0_smooth_star": tr["mean_net0_smooth_star"],
            "std_net0_smooth_star": tr["std_net0_smooth_star"],
            "mean_valid_ndcg1": tr["mean_valid_ndcg1"],
            "go_sec": done_obj["go_sec"],
            "train_sec": done_obj["train_sec"],
            "wall_sec": done_obj["wall_sec"],
            "temps": done_obj["temps"],
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        append_jsonl(jsonl_path, rec)

        comp = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        best = study.best_trial
        all_recs = [json.loads(ln) for ln in open(jsonl_path, encoding="utf-8") if ln.strip()]
        best_rec = max(all_recs, key=lambda r: float(r["score"]))
        save_json_atomic(summary_path, {
            "study": study_name,
            "budget": budget,
            "w2v_dim": w2v_dim,
            "w2v_mode": w2v_mode,
            "n_complete": len(comp),
            "n_target": n_trials,
            "active_gpus": list(pool.gpus),
            "best_trial": int(best.number),
            "best_score": round(float(best.value), 6),
            "best_record": best_rec,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })
        t_str = " ".join(f"G{x['gpu']}:{int(x['temp_c'])}C" for x in done_obj["temps"])
        a = m["actual_mb"]
        print(
            f"[{study_name} {len(comp):02d}/{n_trials}] t={trial.number:02d} G{gid} score={score:7.3f} "
            f"vll={tr['mean_v_ll_min']:.6f}±{tr['std_v_ll_min']:.6f} sm={tr['mean_net0_smooth_star']:.1f}±{tr['std_net0_smooth_star']:.1f} "
            f"| wng={a['wng']:.0f} chr={a['chr']:.0f} cwn={a['cwn']:.0f} w2v={a['w2v']:.0f}M "
            f"({done_obj['wall_sec']:.0f}s {t_str}) | BEST=t{best.number:02d}({best.value:.3f})",
            flush=True,
        )

    while True:
        for done_obj in pool.poll_completed():
            record_done(done_obj)
        comp_now = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
        if comp_now >= n_trials and len(running_trials) == 0:
            break
        free = pool.free_gpus()
        while free and (comp_now + len(running_trials) < n_trials):
            gid = free.pop(0)
            running_p = [p for (_, p) in running_trials.values()]
            trial, params = propose_with_constant_liar(study, running_p, n_startup_trials=8, seed=42)
            alloc_mb = params_to_alloc_mb(params, dyn_mb, max_mb)
            thresh_go, actual_mb, pred_gb = evaluate_alloc_spec(cm, budget, alloc_mb, w2v_dim, w2v_mode)
            running_trials[gid] = (trial, params)
            meta = {
                "alloc_mb": {k: round(v, 2) for k, v in alloc_mb.items()},
                "actual_mb": actual_mb,
                "pred_pack_gb": pred_gb,
                "thresh_go": thresh_go,
            }
            pool.submit(gid, f"{study_name}_t{trial.number:02d}", thresh_go, w2v_dim, w2v_mode, (1, 2, 3), meta)
        if pool.busy_count() > 0:
            for done_obj in pool.wait_any(poll_sec=1.0):
                record_done(done_obj)

    return json.load(open(summary_path, encoding="utf-8"))


def run_5seed_final_selection(out_dir: str, study_summaries: dict[str, dict], pool: DualGpuPool) -> dict:
    """各容量帯の上位候補を 5-seed CUDA 直接比較し、valid 基準で 1GB/5GB/10GB の最終配分を確定."""
    print("\n================ STEP 1-B: 5-SEED CUDA DIRECT COMPARISON ================", flush=True)
    candidates = []

    # 1GB: 128d / 192d / 256d の各 1 位 (3 点)
    for nm in ("1GB_w2v_128d_nf4", "1GB_w2v_192d_nf4", "1GB_w2v_256d_nf4"):
        br = study_summaries[nm]["best_record"]
        candidates.append({"cand_id": f"{nm}_t{br['trial']:02d}", "budget": "1GB", "study": nm, "record": br})

    # 5GB: nf4 / int8 の各 1 位 (2 点)
    for nm in ("5GB_w2v_256d_nf4", "5GB_w2v_256d_int8"):
        br = study_summaries[nm]["best_record"]
        candidates.append({"cand_id": f"{nm}_t{br['trial']:02d}", "budget": "5GB", "study": nm, "record": br})

    # 10GB: 10GB_w2v_256d_int8 の上位 2 点 (2 点)
    p10 = os.path.join(out_dir, "trials_p5_4tbl_10GB_w2v_256d_int8.jsonl")
    recs10 = sorted([json.loads(ln) for ln in open(p10, encoding="utf-8") if ln.strip()], key=lambda r: float(r["score"]), reverse=True)
    for rank_i, r in enumerate(recs10[:2], 1):
        candidates.append({"cand_id": f"10GB_w2v_256d_int8_r{rank_i}_t{r['trial']:02d}", "budget": "10GB", "study": "10GB_w2v_256d_int8", "record": r})

    q = list(candidates)
    results = []
    while q or pool.busy_count() > 0:
        for done_obj in pool.poll_completed():
            tr = done_obj["train_result"]
            c = done_obj["meta"]
            r = c["record"]
            sc5 = compute_score(tr["mean_v_ll_min"], tr["mean_net0_smooth_star"])
            ent = {
                "cand_id": c["cand_id"],
                "budget": c["budget"],
                "study": c["study"],
                "optuna_trial": r["trial"],
                "w2v_dim": r["w2v_dim"],
                "w2v_mode": r["w2v_mode"],
                "actual_mb": r["actual_mb"],
                "pred_pack_gb": r["pred_pack_gb"],
                "thresh_go": r["thresh_go"],
                "params": r["params"],
                "optuna_3seed_score": r["score"],
                "score_5seed": round(sc5, 6),
                "mean_v_ll_min_5seed": tr["mean_v_ll_min"],
                "std_v_ll_min_5seed": tr["std_v_ll_min"],
                "mean_net0_smooth_5seed": tr["mean_net0_smooth_star"],
                "std_net0_smooth_5seed": tr["std_net0_smooth_star"],
                "mean_valid_ndcg1_5seed": tr["mean_valid_ndcg1"],
                "per_seed": tr["per_seed"],
                "gpu_id": done_obj["gpu_id"],
                "gpu_pci_id": done_obj["gpu_pci_id"],
                "wall_sec": done_obj["wall_sec"],
            }
            results.append(ent)
            print(
                f"  [5-SEED DONE {len(results)}/{len(candidates)}] {ent['cand_id']:30s} "
                f"score5={sc5:.4f} (opt3={r['score']:.4f}) vll={tr['mean_v_ll_min']:.6f}±{tr['std_v_ll_min']:.6f} "
                f"sm={tr['mean_net0_smooth_star']:.2f}±{tr['std_net0_smooth_star']:.2f} ({done_obj['wall_sec']:.0f}s)",
                flush=True,
            )
        for gid in pool.free_gpus():
            if not q:
                break
            c = q.pop(0)
            r = c["record"]
            pool.submit(
                gid, f"s5_{c['cand_id']}", r["thresh_go"],
                int(r["w2v_dim"]), str(r["w2v_mode"]),
                (1, 2, 3, 4, 5), c,
            )
        if pool.busy_count() > 0:
            time.sleep(1.0)

    winners = {}
    for b in ("1GB", "5GB", "10GB"):
        sub = [x for x in results if x["budget"] == b]
        w = max(sub, key=lambda x: float(x["score_5seed"]))
        winners[b] = w
        print(
            f"  [FINAL WINNER {b}] {w['cand_id']} (w2v={w['w2v_dim']}d {w['w2v_mode']}, "
            f"score5={w['score_5seed']:.4f}, vll={w['mean_v_ll_min_5seed']:.6f}, sm={w['mean_net0_smooth_5seed']:.2f}, "
            f"actual_mb={w['actual_mb']}, pred_gb={w['pred_pack_gb']})",
            flush=True,
        )

    final_obj = {
        "phase": "phase5_step1_final_allocs",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "candidates_5seed": results,
        "winners": winners,
    }
    save_json_atomic(os.path.join(out_dir, "phase5_step1_final_allocs.json"), final_obj)
    return final_obj


def main():
    default_work_root = os.environ.get("KKC_WORK_ROOT", os.path.join(".", "work_kkc"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default=default_work_root)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--kkcgo", default=os.environ.get("JASMINE_BIN", ""))
    ap.add_argument("--n-trials", type=int, default=30)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--threads-go", type=int, default=12)
    ap.add_argument("--threads-gpu", type=int, default=6)
    ap.add_argument("--studies", default="", help="カンマ区切り部分実行用 (空なら全 6 Study + 5-seed 比較)")
    args = ap.parse_args()
    if not args.out_dir:
        args.out_dir = os.path.join(args.work_root, "phase5_4tbl_optuna")
    kkcgo_bin = args.kkcgo or os.path.join(args.work_root, "bin", "jasmine-conversion")

    os.makedirs(args.out_dir, exist_ok=True)
    scripts_dir = os.path.join(args.work_root, "scripts")
    cm = CurveMeta4Tbl(os.path.join(args.work_root, "curves_meta_v2_winner", "curves_meta.json"))
    cols_path = os.path.join(args.out_dir, "cols_phase5_4tbl_188.json")
    cols = build_unified_188_cols(os.path.join(scripts_dir, "cols_nopmi_w2vio.json"), cols_path)
    print(f"[Phase 5 Step 1] unified cols={len(cols)} (188-col, no pmi, no out*out, no cwn_emb)", flush=True)

    ext = PersistentGoExtractor(
        kkcgo_bin=kkcgo_bin,
        work_root=args.work_root,
        load_cache=os.path.join(args.work_root, "cache_yomi4b"),
        samples_bin=os.path.join(args.work_root, "fast_cache", "samples_yomi4b.bin"),
        w2v_cache=os.path.join(args.work_root, "fast_cache", "w2v_sym1_minicache.bin"),
        w2v_sym_sign=os.path.join(args.work_root, "fast_cache", "w2v_sym1_sign.f32"),
        cols_file=cols_path,
        filter_scores=os.path.join(args.work_root, "curves_meta_v2_winner"),
        threads=args.threads_go,
    )
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    pool = DualGpuPool(extractor=ext, gpus=gpus, threads_per_gpu=args.threads_gpu)

    target_names = [s.strip() for s in args.studies.split(",") if s.strip()]
    run_list = [s for s in STUDIES if (not target_names) or (s["name"] in target_names)]

    t_all = time.time()
    try:
        study_summaries = {}
        for spec in run_list:
            print(
                f"\n================ STEP 1 OPTUNA: {spec['name']} "
                f"(budget={spec['budget']}, w2v={spec['w2v_dim']}d {spec['w2v_mode']}, n_trials={args.n_trials}) ================",
                flush=True,
            )
            study_summaries[spec["name"]] = run_study(spec, args.n_trials, args.out_dir, cm, pool)

        if not target_names:
            run_5seed_final_selection(args.out_dir, study_summaries, pool)
        print(f"\n=== PHASE 5 STEP 1 COMPLETE ({round(time.time()-t_all, 1)}s) ===", flush=True)
    finally:
        pool.abort_all()
        ext.close()


if __name__ == "__main__":
    main()
