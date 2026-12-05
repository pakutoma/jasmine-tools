# -*- coding: utf-8 -*-
"""Pack v2 詰め直し版 (5GB / 10GB) 用:
確定 RFE 特徴量集合 (c_opt) + HPO 上位 3 ハイパラ候補 (+ default) を V100 CUDA 3-seed で再学習し、
最良ハイパラの最終モデル (s1, s2, s3) と default (s1) を 1e-11 一致検証付きで保存する (CPU 再学習ゼロ)。
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time

import numpy as np

EXCLUDED_PCI_SUFFIX = ":04:00.0"


def _preparse_gpu() -> int:
    for i, a in enumerate(sys.argv):
        if a == "--gpu" and i + 1 < len(sys.argv):
            return int(sys.argv[i + 1])
        if a.startswith("--gpu="):
            return int(a.split("=", 1)[1])
    return 0


def _query_gpu_pci_map() -> dict[int, str]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
        text=True,
    )
    m = {}
    for ln in out.strip().splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 2:
            m[int(parts[0])] = parts[1].lower()
    return m


_GPU_ID = _preparse_gpu()
_GPU_PCI_MAP = _query_gpu_pci_map()
if _GPU_ID not in _GPU_PCI_MAP or _GPU_PCI_MAP[_GPU_ID].endswith(EXCLUDED_PCI_SUFFIX):
    raise RuntimeError(f"Invalid or excluded GPU {_GPU_ID}: {_GPU_PCI_MAP}")
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = str(_GPU_ID)

import lightgbm as lgb  # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import lgb_lib as L  # noqa: E402
import run_phase5_step4_hpo_v100 as HPO  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", required=True, choices=("5GB", "10GB"))
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--rfe-summary", required=True)
    ap.add_argument("--hpo-trials-jsonl", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--t-max", type=int, default=700)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--max-temp-c", type=float, default=80.0)
    args = ap.parse_args()

    if args.t_max > 700:
        raise RuntimeError(f"--t-max must be <= 700, got {args.t_max}")

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    models_dir = os.path.join(args.out_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    rfe_sum = json.load(open(args.rfe_summary, encoding="utf-8"))
    c_opt_cols = list(rfe_sum["selected"]["c_opt"]["cols"])

    trials = [json.loads(ln) for ln in open(args.hpo_trials_jsonl, encoding="utf-8") if ln.strip()]
    trials.sort(key=lambda r: float(r["score"]), reverse=True)
    cands = []
    seen = set()
    for tr in trials:
        hp = tr["hp"]
        sig = tuple(sorted((k, round(float(v), 6)) for k, v in hp.items()))
        if sig in seen:
            continue
        seen.add(sig)
        cands.append({"cand_tag": f"top{len(cands)+1}_t{int(tr['trial']):02d}", "orig_trial": int(tr["trial"]), "orig_score": float(tr["score"]), "hp": hp})
        if len(cands) >= args.top_k:
            break

    print(
        f"================ TOP-{len(cands)} RETRAIN ({args.budget}, GPU {_GPU_ID}/{_GPU_PCI_MAP[_GPU_ID]}, c_opt k={len(c_opt_cols)}, T_MAX={args.t_max}) ================",
        flush=True,
    )

    raw = L.load_raw_feat_dir(args.raw_dir)
    tr, va = raw["train"], raw["valid"]
    col_to_i = {str(n): i for i, n in enumerate(raw["cols"])}
    cidx = [col_to_i[c] for c in c_opt_cols]
    Xtr = np.ascontiguousarray(tr["X"][:, cidx], dtype=np.float32)
    Xva = np.ascontiguousarray(va["X"][:, cidx], dtype=np.float32)
    ds_params = L.make_lgb_params(seed=1, num_threads=args.threads, device="cuda", gpu_device_id=0)
    ds_params["feature_pre_filter"] = False
    dtr = lgb.Dataset(Xtr, tr["y"], group=tr["groups"], feature_name=c_opt_cols, params=ds_params, free_raw_data=True)
    dtr.construct()
    del Xtr
    gc.collect()

    results = []
    for ci, cand in enumerate(cands, 1):
        t_c = time.time()
        res = HPO.eval_hp_3seed_shared(
            dtr, Xva, va, cand["hp"], t_max=args.t_max, t_min=50,
            seeds=(1, 2, 3), num_threads=args.threads, max_temp_c=args.max_temp_c,
        )
        g_info = HPO.check_gpu_temp(_GPU_ID, args.max_temp_c)
        rec = {
            **cand,
            **res,
            "gpu_id": _GPU_ID,
            "gpu_pci_id": _GPU_PCI_MAP[_GPU_ID],
            "temp_c": g_info["temp_c"],
            "wall_sec": round(time.time() - t_c, 1),
        }
        results.append(rec)
        nt_avg = float(np.mean([p["n_trees"] for p in res["per_seed"]]))
        print(
            f"[RETRAIN {args.budget} {ci}/{len(cands)}] {cand['cand_tag']} score={res['score']:.4f} "
            f"vll={res['mean_v_ll_min']:.6f}±{res['std_v_ll_min']:.6f} sm={res['mean_net0_smooth_star']:.1f}±{res['std_net0_smooth_star']:.1f} "
            f"nt={nt_avg:.0f} (G{_GPU_ID}:{int(g_info['temp_c'])}C)",
            flush=True,
        )

    best_rec = max(results, key=lambda r: float(r["score"]))
    print(f"\n[SAVE {args.budget}] Saving winner {best_rec['cand_tag']} (3-seed) & default (s1) with verify_save=True ...", flush=True)

    tag_tuned = f"P5_FINAL-{args.budget}-c_opt_k{len(c_opt_cols)}_tuned"
    rep_tuned = HPO.eval_hp_3seed_shared(
        dtr, Xva, va, best_rec["hp"], t_max=args.t_max, t_min=50, seeds=(1, 2, 3),
        num_threads=args.threads, save_dir=models_dir, save_tag=tag_tuned, verify_save=True, max_temp_c=args.max_temp_c,
    )

    tag_def = f"P5_FINAL-{args.budget}-c_opt_k{len(c_opt_cols)}_default"
    rep_def = HPO.eval_hp_3seed_shared(
        dtr, Xva, va, HPO.DEFAULT_HP, t_max=500, t_min=150, seeds=(1,),
        num_threads=args.threads, save_dir=models_dir, save_tag=tag_def, verify_save=True, max_temp_c=args.max_temp_c,
    )

    summary = {
        "phase": "pack_v2_pack99_top3_retrain",
        "budget": args.budget,
        "device": "cuda",
        "gpu_id": _GPU_ID,
        "gpu_pci_id": _GPU_PCI_MAP[_GPU_ID],
        "t_max": args.t_max,
        "n_cols": len(c_opt_cols),
        "cols": c_opt_cols,
        "candidates": results,
        "best_candidate": best_rec,
        "saved_models": {
            tag_tuned: {"role": "c_opt_tuned", "n_cols": len(c_opt_cols), "hp": best_rec["hp"], "t_max": args.t_max, "cols": c_opt_cols, **rep_tuned},
            tag_def: {"role": "c_opt_default", "n_cols": len(c_opt_cols), "hp": HPO.DEFAULT_HP, "t_max": 500, "cols": c_opt_cols, **rep_def},
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = os.path.join(args.out_dir, f"retrain_{args.budget}_summary.json")
    HPO.save_json_atomic(out_path, summary)
    print(f"\n=== TOP-3 RETRAIN COMPLETE ({args.budget}, {summary['elapsed_sec']}s) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
