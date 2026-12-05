# -*- coding: utf-8 -*-
"""Phase 5 改訂 Step 1 (13 点 5-seed 直接比較):
Pass 2 採用点 (1GB: t17, 5GB: t01, 10GB: t49) の wng:chr:cwn 比率固定のまま、
全 13 点の w2v 次元・量子化・語彙率を統一 188 列・5-seed CUDA (V100 2-GPU 並列) で直接比較し、
各容量帯の最良仕様を phase5_step1_final_allocs.json に確定する。
"""
import argparse
import json
import os
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import run_phase5_4tbl_optuna_v100 as M  # noqa: E402

CANDIDATES_13 = [
    # 1GB (wng:chr:cwn = Pass 2 t17 比率, nf4)
    {"cand_id": "1GB_64d_nf4_f0464",   "budget": "1GB",  "w2v_dim": 64,  "w2v_mode": "nf4",  "w2v_frac": 0.464},
    {"cand_id": "1GB_96d_nf4_f0464",   "budget": "1GB",  "w2v_dim": 96,  "w2v_mode": "nf4",  "w2v_frac": 0.464},
    {"cand_id": "1GB_128d_nf4_f0464",  "budget": "1GB",  "w2v_dim": 128, "w2v_mode": "nf4",  "w2v_frac": 0.464},
    {"cand_id": "1GB_128d_nf4_f1000",  "budget": "1GB",  "w2v_dim": 128, "w2v_mode": "nf4",  "w2v_frac": 1.000},
    {"cand_id": "1GB_192d_nf4_f0464",  "budget": "1GB",  "w2v_dim": 192, "w2v_mode": "nf4",  "w2v_frac": 0.464},
    {"cand_id": "1GB_256d_nf4_f0464",  "budget": "1GB",  "w2v_dim": 256, "w2v_mode": "nf4",  "w2v_frac": 0.464},
    # 5GB (wng:chr:cwn = Pass 2 t01 比率, w2v_frac=1.000 全語彙)
    {"cand_id": "5GB_128d_nf4_f1000",  "budget": "5GB",  "w2v_dim": 128, "w2v_mode": "nf4",  "w2v_frac": 1.000},
    {"cand_id": "5GB_128d_int8_f1000", "budget": "5GB",  "w2v_dim": 128, "w2v_mode": "int8", "w2v_frac": 1.000},
    {"cand_id": "5GB_256d_nf4_f1000",  "budget": "5GB",  "w2v_dim": 256, "w2v_mode": "nf4",  "w2v_frac": 1.000},
    {"cand_id": "5GB_256d_int8_f1000", "budget": "5GB",  "w2v_dim": 256, "w2v_mode": "int8", "w2v_frac": 1.000},
    # 10GB (wng:chr:cwn = Pass 2 t49 比率, int8)
    {"cand_id": "10GB_128d_int8_f1000", "budget": "10GB", "w2v_dim": 128, "w2v_mode": "int8", "w2v_frac": 1.000},
    {"cand_id": "10GB_256d_int8_f0788", "budget": "10GB", "w2v_dim": 256, "w2v_mode": "int8", "w2v_frac": 0.788},
    {"cand_id": "10GB_256d_int8_f1000", "budget": "10GB", "w2v_dim": 256, "w2v_mode": "int8", "w2v_frac": 1.000},
]


def build_cand_job(spec: dict, cm: M.CurveMeta4Tbl) -> dict:
    budget = spec["budget"]
    w2v_dim = int(spec["w2v_dim"])
    w2v_mode = str(spec["w2v_mode"])
    w2v_frac = float(spec["w2v_frac"])
    ref = M.PASS2_REF_MB[budget]
    z_wng, z_chr = M.shares_to_beta_params(ref["wng"], ref["chr"], ref["cwn"])
    params = {"w2v_frac": w2v_frac, "z_wng": z_wng, "z_chr": z_chr}
    dyn_mb = M.DYN_BUDGET_BYTES[budget] / 1e6
    max_mb = cm.max_mb_map(w2v_dim, w2v_mode)
    alloc_mb = M.params_to_alloc_mb(params, dyn_mb, max_mb)
    thresh_go, actual_mb, pred_gb = M.evaluate_alloc_spec(cm, budget, alloc_mb, w2v_dim, w2v_mode)
    if pred_gb * 1e9 > M.BUDGET_LIMIT_BYTES[budget]:
        raise RuntimeError(f"Budget exceeded for {spec['cand_id']}: {pred_gb:.6f} GB")
    return {
        **spec,
        "params": params,
        "alloc_mb": {k: round(v, 2) for k, v in alloc_mb.items()},
        "actual_mb": actual_mb,
        "pred_pack_gb": pred_gb,
        "thresh_go": thresh_go,
    }


def main():
    default_work_root = os.environ.get("KKC_WORK_ROOT", os.path.join(".", "work_kkc"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default=default_work_root)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--kkcgo", default=os.environ.get("JASMINE_BIN", ""))
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--threads-go", type=int, default=12)
    ap.add_argument("--threads-gpu", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not args.out_dir:
        args.out_dir = os.path.join(args.work_root, "phase5_4tbl_optuna")
    kkcgo_bin = args.kkcgo or os.path.join(args.work_root, "bin", "jasmine-conversion")

    os.makedirs(args.out_dir, exist_ok=True)
    scripts_dir = os.path.join(args.work_root, "scripts")
    cm = M.CurveMeta4Tbl(os.path.join(args.work_root, "curves_meta_v2_winner", "curves_meta.json"))
    jobs = [build_cand_job(s, cm) for s in CANDIDATES_13]

    print(f"================ PHASE 5 REVISED STEP 1: 13-POINT 5-SEED DIRECT COMPARISON ================", flush=True)
    for i, j in enumerate(jobs, 1):
        a = j["actual_mb"]
        print(
            f"  [{i:02d}/13] {j['cand_id']:22s} | w2v={j['w2v_dim']:3d}d {j['w2v_mode']:4s} f={j['w2v_frac']:.3f} "
            f"| wng={a['wng']:6.1f} chr={a['chr']:6.1f} cwn={a['cwn']:6.1f} w2v={a['w2v']:5.1f}M "
            f"| pred={j['pred_pack_gb']:.4f}GB",
            flush=True,
        )
    if args.dry_run:
        return

    cols_path = os.path.join(args.out_dir, "cols_phase5_4tbl_188.json")
    cols = M.build_unified_188_cols(os.path.join(scripts_dir, "cols_nopmi_w2vio.json"), cols_path)
    print(f"[Phase 5 Step 1 13pt] unified cols={len(cols)} (188-col, no pmi, no out*out, no cwn_emb)", flush=True)

    jsonl_path = os.path.join(args.out_dir, "trials_step1_13pt_5seed.jsonl")
    prog_path = os.path.join(args.out_dir, "phase5_step1_13pt_progress.json")
    final_path = os.path.join(args.out_dir, "phase5_step1_final_allocs.json")

    done_map = {}
    if os.path.isfile(jsonl_path):
        for ln in open(jsonl_path, encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                done_map[r["cand_id"]] = r
        print(f"[resume] loaded {len(done_map)} completed candidates from {jsonl_path}", flush=True)

    pending = [j for j in jobs if j["cand_id"] not in done_map]
    results = list(done_map.values())

    ext = M.PersistentGoExtractor(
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
    pool = M.DualGpuPool(extractor=ext, gpus=gpus, threads_per_gpu=args.threads_gpu)

    t0 = time.time()
    try:
        while pending or pool.busy_count() > 0:
            for done_obj in pool.poll_completed():
                tr = done_obj["train_result"]
                j = done_obj["meta"]
                sc5 = M.compute_score(tr["mean_v_ll_min"], tr["mean_net0_smooth_star"])
                ent = {
                    "cand_id": j["cand_id"],
                    "budget": j["budget"],
                    "study": f"pass2_ratio_{j['budget']}",
                    "w2v_dim": int(j["w2v_dim"]),
                    "w2v_mode": str(j["w2v_mode"]),
                    "w2v_frac": float(j["w2v_frac"]),
                    "alloc_mb": j["alloc_mb"],
                    "actual_mb": j["actual_mb"],
                    "pred_pack_gb": j["pred_pack_gb"],
                    "thresh_go": j["thresh_go"],
                    "params": j["params"],
                    "score_5seed": round(sc5, 6),
                    "mean_v_ll_min_5seed": tr["mean_v_ll_min"],
                    "std_v_ll_min_5seed": tr["std_v_ll_min"],
                    "mean_net0_smooth_5seed": tr["mean_net0_smooth_star"],
                    "std_net0_smooth_5seed": tr["std_net0_smooth_star"],
                    "mean_valid_ndcg1_5seed": tr["mean_valid_ndcg1"],
                    "per_seed": tr["per_seed"],
                    "gpu_id": done_obj["gpu_id"],
                    "gpu_pci_id": done_obj["gpu_pci_id"],
                    "go_sec": done_obj["go_sec"],
                    "train_sec": done_obj["train_sec"],
                    "wall_sec": done_obj["wall_sec"],
                    "temps": done_obj["temps"],
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                M.append_jsonl(jsonl_path, ent)
                done_map[ent["cand_id"]] = ent
                results = [done_map[c["cand_id"]] for c in CANDIDATES_13 if c["cand_id"] in done_map]
                M.save_json_atomic(prog_path, {
                    "n_complete": len(results),
                    "n_target": len(CANDIDATES_13),
                    "results": results,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                })
                t_str = " ".join(f"G{x['gpu']}:{int(x['temp_c'])}C" for x in done_obj["temps"])
                a = j["actual_mb"]
                print(
                    f"[13PT-5SEED {len(results):02d}/13] {ent['cand_id']:22s} G{done_obj['gpu_id']} "
                    f"score5={sc5:7.3f} vll={tr['mean_v_ll_min']:.6f}±{tr['std_v_ll_min']:.6f} "
                    f"sm={tr['mean_net0_smooth_star']:.2f}±{tr['std_net0_smooth_star']:.2f} "
                    f"| wng={a['wng']:.0f} chr={a['chr']:.0f} cwn={a['cwn']:.0f} w2v={a['w2v']:.0f}M "
                    f"({done_obj['wall_sec']:.0f}s {t_str})",
                    flush=True,
                )
            for gid in pool.free_gpus():
                if not pending:
                    break
                j = pending.pop(0)
                pool.submit(
                    gid, f"s5_{j['cand_id']}", j["thresh_go"],
                    int(j["w2v_dim"]), str(j["w2v_mode"]),
                    (1, 2, 3, 4, 5), j,
                )
            if pool.busy_count() > 0:
                time.sleep(1.0)

        # 順序を CANDIDATES_13 に揃えて最終勝者を確定
        ordered = [done_map[c["cand_id"]] for c in CANDIDATES_13]
        winners = {}
        print("\n================ FINAL 5-SEED COMPARISON SUMMARY ================", flush=True)
        for b in ("1GB", "5GB", "10GB"):
            sub = [x for x in ordered if x["budget"] == b]
            sub_sorted = sorted(sub, key=lambda x: float(x["score_5seed"]), reverse=True)
            print(f"--- {b} ---", flush=True)
            for r_i, x in enumerate(sub_sorted, 1):
                mark = " <= WINNER" if r_i == 1 else ""
                print(
                    f"  #{r_i} {x['cand_id']:22s} score5={x['score_5seed']:.4f} "
                    f"vll={x['mean_v_ll_min_5seed']:.6f}±{x['std_v_ll_min_5seed']:.6f} "
                    f"sm={x['mean_net0_smooth_5seed']:.2f}±{x['std_net0_smooth_5seed']:.2f} "
                    f"pred={x['pred_pack_gb']:.4f}GB{mark}",
                    flush=True,
                )
            winners[b] = sub_sorted[0]

        final_obj = {
            "phase": "phase5_step1_final_allocs",
            "mode": "pass2_ratio_13pt_5seed_direct",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "elapsed_sec": round(time.time() - t0, 1),
            "candidates_5seed": ordered,
            "winners": winners,
        }
        M.save_json_atomic(final_path, final_obj)
        print(f"\n=== PHASE 5 REVISED STEP 1 (13PT 5-SEED) COMPLETE ({final_obj['elapsed_sec']}s) -> {final_path} ===", flush=True)
    finally:
        pool.abort_all()
        ext.close()


if __name__ == "__main__":
    main()
