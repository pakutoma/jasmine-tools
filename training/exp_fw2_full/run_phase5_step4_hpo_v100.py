# -*- coding: utf-8 -*-
"""Phase 5 改訂 Step 4: RFE 確定列 (c_opt) に対する LightGBM ハイパーパラメータ微調整
(V100 CUDA・3-seed・25 試行・T_MAX <= 700) ＋ デフォルト版・調整後版の最終モデル一括保存。

重要ルール:
  - LightGBM 学習はすべて V100 CUDA のみ (CPU 再学習なし)。
  - Android 実機推論コスト膨張防止のため木の本数上限 T_MAX = 700 に厳格制限。
  - valid 過学習検証のため、デフォルトハイパラ版 (代表 RFE 列: c_opt / c_vll_best / c_elbow / full) と
    調整後ハイパラ版 (c_opt) の両方の V100 学習モデル .txt を保存して Step 5 evalset へ渡す。
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time

import numpy as np
import optuna

EXCLUDED_PCI_SUFFIX = ":04:00.0"
optuna.logging.set_verbosity(optuna.logging.WARNING)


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
import v100_gpu_worker as W  # noqa: E402

DEFAULT_HP = {
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 50,
    "lambda_l2": 0.0,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
}


def save_json_atomic(path: str, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def compute_score(v_ll_min: float, net0_smooth: float) -> float:
    return (-float(v_ll_min) / 0.001) + 0.5 * (float(net0_smooth) / 10.0)


def check_gpu_temp(gpu_id: int, max_temp_c: float = 80.0) -> dict:
    temps = W.query_gpu_temps(strict=True)
    for t in temps:
        pci = _GPU_PCI_MAP.get(int(t["gpu"]), "")
        if pci.endswith(EXCLUDED_PCI_SUFFIX):
            mem = t.get("mem_mib")
            if mem is not None and float(mem) > 10.0:
                raise RuntimeError(f"Excluded GPU {t['gpu']} ({pci}) has active memory usage: {t}")
    act = [t for t in temps if t["gpu"] == gpu_id]
    if not act:
        raise RuntimeError(f"Missing GPU telemetry for GPU {gpu_id}: {temps}")
    if act[0]["temp_c"] is None or (not np.isfinite(act[0]["temp_c"])) or float(act[0]["temp_c"]) >= max_temp_c:
        raise RuntimeError(f"GPU thermal stop (>= {max_temp_c}C) on GPU {gpu_id}: {temps}")
    return act[0]


def eval_booster_custom_tmax(m, Xva: np.ndarray, va_sub: dict, t_max: int = 700, t_min: int = 50, num_threads: int = 6, verify_inc: bool = False):
    """lgb_lib._eval_booster_plan_a と同一ロジックで t_min..t_max (10 本刻み) を評価する."""
    t_grid = list(range(int(t_min), int(t_max) + 1, 10))
    groups_va = va_sub["groups"]
    N = int(Xva.shape[0])
    off = np.r_[0, np.cumsum(groups_va)]
    row_idx = np.arange(N, dtype=np.int64)
    d0_row = off[:-1] + va_sub["d0"]
    gold_row = off[:-1] + va_sub["gold"]
    d0_is_gold = (va_sub["d0"] == va_sub["gold"])

    grid_pts = []
    scs = []
    sc = m.predict(Xva, start_iteration=0, num_iteration=t_grid[0], num_threads=num_threads)
    scs.append(sc.copy())
    r0 = L.eval_grid_point(sc, off, groups_va, row_idx, d0_row, gold_row, d0_is_gold, N)
    r0["t"] = t_grid[0]
    grid_pts.append(r0)

    for pt, t in zip(t_grid[:-1], t_grid[1:]):
        sc = sc + m.predict(Xva, start_iteration=pt, num_iteration=(t - pt), num_threads=num_threads)
        scs.append(sc.copy())
        r = L.eval_grid_point(sc, off, groups_va, row_idx, d0_row, gold_row, d0_is_gold, N)
        r["t"] = t
        grid_pts.append(r)

    inc_diff = 0.0
    if verify_inc:
        sc_ref = m.predict(Xva, num_iteration=int(t_max), num_threads=num_threads)
        inc_diff = float(np.max(np.abs(sc - sc_ref)))
        if inc_diff >= 1e-9:
            raise RuntimeError(f"Incremental prediction mismatch at t_max={t_max}: {inc_diff}")

    n_g = len(t_grid)
    net0s = [p["net0"] for p in grid_pts]
    v_lls = [p["v_ll"] for p in grid_pts]
    net0_smooth = []
    for i in range(n_g):
        if i == 0:
            sm = 0.67 * net0s[0] + 0.33 * net0s[1]
        elif i == n_g - 1:
            sm = 0.33 * net0s[-2] + 0.67 * net0s[-1]
        else:
            sm = 0.25 * net0s[i - 1] + 0.50 * net0s[i] + 0.25 * net0s[i + 1]
        net0_smooth.append(float(sm))
        grid_pts[i]["net0_smooth"] = float(sm)

    v_ll_min = min(v_lls)
    eligible = [i for i in range(n_g) if v_lls[i] <= v_ll_min + 0.0005]
    if not eligible:
        eligible = [min(range(n_g), key=lambda i: v_lls[i])]
    i_star = max(eligible, key=lambda i: (round(net0_smooth[i], 6), net0s[i], -v_lls[i]))
    t_star = int(t_grid[i_star])
    sc_at_t_star = scs[i_star]

    starts = off[:-1]
    sc64 = np.asarray(sc_at_t_star, dtype=np.float64)
    g_max = np.maximum.reduceat(sc64, starts)
    is_best = (sc64 == np.repeat(g_max, groups_va))
    best_row = np.minimum.reduceat(np.where(is_best, row_idx, N), starts)
    valid_ndcg1 = float(np.mean(best_row == gold_row))

    return {
        "n_trees": t_star,
        "t_max": int(t_max),
        "v_ll_min": float(v_ll_min),
        "v_ll_star": float(grid_pts[i_star]["v_ll"]),
        "net0_star": int(grid_pts[i_star]["net0"]),
        "net0_smooth_star": float(grid_pts[i_star]["net0_smooth"]),
        "valid_ndcg1": valid_ndcg1,
        "inc_diff": inc_diff,
        "sc_at_t_star": sc_at_t_star,
    }


def eval_hp_3seed_shared(dtr, Xva, va_sub, hp: dict, t_max: int, t_min: int = 50, seeds=(1, 2, 3), num_threads: int = 6,
                         save_dir: str = "", save_tag: str = "", verify_save: bool = False, max_temp_c: float = 80.0):
    per_seed = []
    for sd in seeds:
        check_gpu_temp(_GPU_ID, max_temp_c)
        t_s = time.time()
        params = L.make_lgb_params(seed=sd, num_threads=num_threads, device="cuda", gpu_device_id=0)
        params.update({
            "feature_pre_filter": False,
            "learning_rate": float(hp["learning_rate"]),
            "num_leaves": int(hp["num_leaves"]),
            "min_data_in_leaf": int(hp["min_data_in_leaf"]),
            "lambda_l2": float(hp["lambda_l2"]),
            "feature_fraction": float(hp["feature_fraction"]),
            "bagging_fraction": float(hp["bagging_fraction"]),
        })
        m = lgb.train(params, dtr, num_boost_round=int(t_max), valid_sets=[])
        tr_sec = time.time() - t_s
        ev = eval_booster_custom_tmax(m, Xva, va_sub, t_max=t_max, t_min=t_min, num_threads=num_threads, verify_inc=verify_save)
        if int(ev["n_trees"]) <= 0 or int(ev["n_trees"]) > int(t_max):
            raise RuntimeError(f"Invalid n_trees={ev['n_trees']} (t_max={t_max})")
        if not (np.isfinite(ev["v_ll_min"]) and np.isfinite(ev["net0_smooth_star"])):
            raise RuntimeError(f"Non-finite HPO metric: {ev}")

        if save_dir and save_tag:
            os.makedirs(save_dir, exist_ok=True)
            mp = os.path.join(save_dir, f"{save_tag}_s{sd}.txt")
            m.save_model(mp, num_iteration=ev["n_trees"])
            if verify_save:
                chk = lgb.Booster(model_file=mp)
                if chk.num_trees() != int(ev["n_trees"]):
                    raise RuntimeError(f"Saved model num_trees mismatch ({mp}): {chk.num_trees()} != {ev['n_trees']}")
                if list(chk.feature_name()) != list(dtr.feature_name):
                    raise RuntimeError(f"Saved model feature_name mismatch ({mp})")
                sdiff = float(np.max(np.abs(chk.predict(Xva, num_threads=num_threads) - ev["sc_at_t_star"])))
                if sdiff >= 1e-11:
                    raise RuntimeError(f"Saved model score mismatch ({mp}): {sdiff}")
        ev.pop("sc_at_t_star", None)
        ev["seed"] = int(sd)
        ev["train_sec"] = round(tr_sec, 2)
        per_seed.append(ev)
        del m
        gc.collect()

    vmins = [r["v_ll_min"] for r in per_seed]
    sms = [r["net0_smooth_star"] for r in per_seed]
    ndcgs = [r["valid_ndcg1"] for r in per_seed]
    mean_vll = float(np.mean(vmins))
    mean_sm = float(np.mean(sms))
    return {
        "score": round(compute_score(mean_vll, mean_sm), 6),
        "mean_v_ll_min": mean_vll,
        "std_v_ll_min": float(np.std(vmins)),
        "mean_net0_smooth_star": mean_sm,
        "std_net0_smooth_star": float(np.std(sms)),
        "mean_valid_ndcg1": float(np.mean(ndcgs)),
        "per_seed": per_seed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", required=True, choices=("1GB", "5GB", "10GB"))
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--rfe-summary", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--n-trials", type=int, default=25)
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
    sel = rfe_sum["selected"]
    c_opt_cols = list(sel["c_opt"]["cols"])
    print(f"================ STEP 4 HPO ({args.budget}, GPU {_GPU_ID}/{_GPU_PCI_MAP[_GPU_ID]}, c_opt k={len(c_opt_cols)}, n_trials={args.n_trials}, T_MAX={args.t_max}) ================", flush=True)

    raw = L.load_raw_feat_dir(args.raw_dir)
    tr, va = raw["train"], raw["valid"]
    raw_cols = list(raw["cols"])
    col_to_i = {str(n): i for i, n in enumerate(raw_cols)}

    # 1) c_opt 列の Dataset を 1 回だけ構築し、25 試行全使い回しでハイパラ微調整
    cidx = [col_to_i[c] for c in c_opt_cols]
    Xtr_opt = np.ascontiguousarray(tr["X"][:, cidx], dtype=np.float32)
    Xva_opt = np.ascontiguousarray(va["X"][:, cidx], dtype=np.float32)
    ds_params = L.make_lgb_params(seed=1, num_threads=args.threads, device="cuda", gpu_device_id=0)
    ds_params["feature_pre_filter"] = False
    dtr_opt = lgb.Dataset(Xtr_opt, tr["y"], group=tr["groups"], feature_name=c_opt_cols, params=ds_params, free_raw_data=True)
    dtr_opt.construct()
    del Xtr_opt
    gc.collect()

    study_name = f"p5_step4_hpo_{args.budget}"
    db_path = os.path.join(args.out_dir, f"optuna_{study_name}.db")
    jsonl_path = os.path.join(args.out_dir, f"trials_{study_name}.jsonl")
    study = optuna.create_study(
        study_name=study_name,
        storage=f"sqlite:///{db_path}",
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=8),
    )
    for t in study.trials:
        if t.state == optuna.trial.TrialState.RUNNING:
            study.tell(t.number, state=optuna.trial.TrialState.FAIL)

    if len(study.trials) == 0:
        # Trial 0: 厳密デフォルト (比較基準)
        study.enqueue_trial(DEFAULT_HP, user_attrs={"tag": "default"})
        # Trial 1: やや正則化・低学習率
        study.enqueue_trial({"learning_rate": 0.035, "num_leaves": 63, "min_data_in_leaf": 80, "lambda_l2": 5.0, "feature_fraction": 0.75, "bagging_fraction": 0.8}, user_attrs={"tag": "reg_lr035"})
        # Trial 2: 葉数増＋正則化
        study.enqueue_trial({"learning_rate": 0.04, "num_leaves": 95, "min_data_in_leaf": 100, "lambda_l2": 10.0, "feature_fraction": 0.7, "bagging_fraction": 0.8}, user_attrs={"tag": "leaves95_reg"})

    done_n = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
    while done_n < args.n_trials:
        check_gpu_temp(_GPU_ID, args.max_temp_c)
        trial = study.ask()
        hp = {
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 127),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 200, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 0.0, 20.0),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.55, 0.95),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.65, 0.95),
        }
        t_tr = time.time()
        res = eval_hp_3seed_shared(
            dtr_opt, Xva_opt, va, hp, t_max=args.t_max, t_min=50,
            seeds=(1, 2, 3), num_threads=args.threads, max_temp_c=args.max_temp_c,
        )
        g_info = check_gpu_temp(_GPU_ID, args.max_temp_c)
        study.tell(trial, res["score"])
        done_n += 1

        rec = {
            "trial": int(trial.number),
            "tag": trial.user_attrs.get("tag", ""),
            "hp": hp,
            **res,
            "gpu_id": _GPU_ID,
            "gpu_pci_id": _GPU_PCI_MAP[_GPU_ID],
            "temp_c": g_info["temp_c"],
            "wall_sec": round(time.time() - t_tr, 1),
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        with open(jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        best = study.best_trial
        nt_avg = float(np.mean([p["n_trees"] for p in res["per_seed"]]))
        print(
            f"[HPO {args.budget} {done_n:02d}/{args.n_trials}] t={trial.number:02d} score={res['score']:.4f} "
            f"vll={res['mean_v_ll_min']:.6f}±{res['std_v_ll_min']:.6f} sm={res['mean_net0_smooth_star']:.1f}±{res['std_net0_smooth_star']:.1f} "
            f"nt={nt_avg:.0f} (lr={hp['learning_rate']:.3f} lv={hp['num_leaves']} md={hp['min_data_in_leaf']} l2={hp['lambda_l2']:.1f} ff={hp['feature_fraction']:.2f}) "
            f"| BEST=t{best.number:02d}({best.value:.4f})",
            flush=True,
        )

    all_recs = [json.loads(ln) for ln in open(jsonl_path, encoding="utf-8") if ln.strip()]
    best_hpo_rec = max(all_recs, key=lambda r: float(r["score"]))
    default_hpo_rec = next((r for r in all_recs if r["trial"] == 0), all_recs[0])

    # 2) 最終モデル一括保存 (すべて V100 CUDA のみ・保存後 1e-11 スコア一致検証付き)
    #   - c_opt 調整後ベストハイパラ (seed 1, 2, 3)
    #   - c_opt デフォルトハイパラ (T_MAX=500 標準設定, seed 1, 2, 3)
    #   - 他代表列 (c_vll_best, c_elbow, c100, c60, c50, full の重複排除済み, デフォルトハイパラ seed 1)
    saved_models = {}
    bench_models = []

    print(f"\n[STEP 4 SAVE] Saving tuned c_opt (t{best_hpo_rec['trial']:02d}) & default c_opt (3-seed each) ...", flush=True)
    tag_tuned = f"P5_FINAL-{args.budget}-c_opt_k{len(c_opt_cols)}_tuned"
    rep_tuned = eval_hp_3seed_shared(
        dtr_opt, Xva_opt, va, best_hpo_rec["hp"], t_max=args.t_max, t_min=50, seeds=(1, 2, 3),
        num_threads=args.threads, save_dir=models_dir, save_tag=tag_tuned, verify_save=True, max_temp_c=args.max_temp_c,
    )
    saved_models[tag_tuned] = {"role": "c_opt_tuned", "n_cols": len(c_opt_cols), "hp": best_hpo_rec["hp"], "t_max": args.t_max, "cols": c_opt_cols, **rep_tuned}
    bench_models.extend([f"{tag_tuned}_s{s}" for s in (1, 2, 3)])

    tag_def_opt = f"P5_FINAL-{args.budget}-c_opt_k{len(c_opt_cols)}_default"
    rep_def_opt = eval_hp_3seed_shared(
        dtr_opt, Xva_opt, va, DEFAULT_HP, t_max=500, t_min=150, seeds=(1, 2, 3),
        num_threads=args.threads, save_dir=models_dir, save_tag=tag_def_opt, verify_save=True, max_temp_c=args.max_temp_c,
    )
    saved_models[tag_def_opt] = {"role": "c_opt_default", "n_cols": len(c_opt_cols), "hp": DEFAULT_HP, "t_max": 500, "cols": c_opt_cols, **rep_def_opt}
    bench_models.extend([f"{tag_def_opt}_s{s}" for s in (1, 2, 3)])

    del dtr_opt, Xva_opt
    gc.collect()

    # 他代表列集合 (デフォルトハイパラ, seed 1)
    seen_sigs = {tuple(c_opt_cols): tag_def_opt}
    aliases = {"c_opt": tag_def_opt, "c_opt_tuned": tag_tuned}
    for role in ("c_vll_best", "c_elbow", "c100", "c60", "c50", "full"):
        ent = sel.get(role)
        if not ent:
            continue
        cols_r = list(ent["cols"])
        sig = tuple(cols_r)
        if sig in seen_sigs:
            aliases[role] = seen_sigs[sig]
            continue
        tag_r = f"P5_FINAL-{args.budget}-{role}_k{len(cols_r)}_default"
        seen_sigs[sig] = tag_r
        aliases[role] = tag_r
        ridx = [col_to_i[c] for c in cols_r]
        Xtr_r = np.ascontiguousarray(tr["X"][:, ridx], dtype=np.float32)
        Xva_r = np.ascontiguousarray(va["X"][:, ridx], dtype=np.float32)
        dtr_r = lgb.Dataset(Xtr_r, tr["y"], group=tr["groups"], feature_name=cols_r, params=ds_params, free_raw_data=True)
        dtr_r.construct()
        del Xtr_r
        gc.collect()
        rep_r = eval_hp_3seed_shared(
            dtr_r, Xva_r, va, DEFAULT_HP, t_max=500, t_min=150, seeds=(1,),
            num_threads=args.threads, save_dir=models_dir, save_tag=tag_r, verify_save=True, max_temp_c=args.max_temp_c,
        )
        saved_models[tag_r] = {"role": role, "n_cols": len(cols_r), "hp": DEFAULT_HP, "t_max": 500, "cols": cols_r, **rep_r}
        bench_models.append(f"{tag_r}_s1")
        del dtr_r, Xva_r
        gc.collect()

    out_summary = {
        "phase": "phase5_step4_hpo",
        "budget": args.budget,
        "device": "cuda",
        "gpu_id": _GPU_ID,
        "gpu_pci_id": _GPU_PCI_MAP[_GPU_ID],
        "t_max": args.t_max,
        "n_trials": len(all_recs),
        "default_hpo_record": default_hpo_rec,
        "best_hpo_record": best_hpo_rec,
        "delta_tuned_minus_default_hpo": round(float(best_hpo_rec["score"]) - float(default_hpo_rec["score"]), 6),
        "aliases": aliases,
        "bench_models": bench_models,
        "saved_models": saved_models,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    sum_path = os.path.join(args.out_dir, f"step4_hpo_{args.budget}_summary.json")
    save_json_atomic(sum_path, out_summary)
    print(f"\n=== STEP 4 HPO + MODEL SAVE COMPLETE ({args.budget}, {out_summary['elapsed_sec']}s) -> {sum_path} ===", flush=True)


if __name__ == "__main__":
    main()
