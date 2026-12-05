# -*- coding: utf-8 -*-
"""Phase 4 Pass 2 Step 5: V100 CUDA (3-seed) による確定実テーブル上の 2 段階丁寧 RFE。

構成 (ユーザー指示による 2 段階 RFE):
  - Stage 1 (一様 5 本刻みスキャン):
      init_k (例 274 列) -> 50 列まで一律 5 本刻み (274 -> 270 -> 265 -> ... -> 50、50 未満は不要)。
      毎ステップで残存列・全列 PI・valid 収穫逓減カーブ (score / v_ll_min / net0_smooth_star) を即時保存。
  - Stage 2 (ピーク・変曲点周辺の 1 本刻み精密詰め):
      Stage 1 の valid カーブのみからピーク〜収穫逓減変曲点の少し手前のチェックポイント (start_k) を特定し、
      そこから end_k (>= 50) まで 1 本刻み (k -> k - 1) で精密探索して最終採用列を確定する。
      (evalset リーク厳禁: 全判定は valid のみ)

安全・運用設計:
  - GPU 1 は完全除外 (CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES で物理隔離)
  - グループ間シャッフル対応 PI (lgb_lib.compute_group_permutation_importance) でクエリ共通列を保護
  - 全ステップ 3-seed (seeds=1,2,3)・V100 CUDA 統一比較、毎ステップ即時アトミック JSON 保存 (完全再開可能)
  - 毎ステップ GPU 温度監視 (< 80°C、対象 GPU テレメトリ欠損時は即停止) および NaN/Inf 検証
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


def _preparse_gpu():
    for i, a in enumerate(sys.argv):
        if a == "--gpu" and i + 1 < len(sys.argv):
            return int(sys.argv[i + 1])
        if a.startswith("--gpu="):
            return int(a.split("=", 1)[1])
    return 0


def _query_gpu_pci_map():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
        text=True,
    )
    m = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            m[int(parts[0])] = parts[1].lower()
    return m


_GPU_ID = _preparse_gpu()
_GPU_PCI_MAP = _query_gpu_pci_map()
if _GPU_ID not in _GPU_PCI_MAP:
    raise RuntimeError(f"Requested --gpu {_GPU_ID} not found in nvidia-smi: {_GPU_PCI_MAP}")
if _GPU_PCI_MAP[_GPU_ID].endswith(EXCLUDED_PCI_SUFFIX):
    raise RuntimeError(
        f"Faulty GPU ({_GPU_PCI_MAP[_GPU_ID]}, index={_GPU_ID}) is strictly excluded!"
    )
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = str(_GPU_ID)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import lgb_lib as L  # noqa: E402
import cuda_tree_pi as CTP  # noqa: E402
import v100_gpu_worker as W  # noqa: E402


def save_json_atomic(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def compute_score(mean_v_ll_min, mean_net0_smooth_star):
    return (-float(mean_v_ll_min) / 0.001) + 0.5 * (float(mean_net0_smooth_star) / 10.0)


def next_target_k_stage1(k, min_k=50):
    """Stage 1: min_k (既定 50) まで一律 5 本刻み (274 -> 270 -> 265 -> ... -> 50)."""
    if k <= min_k:
        return None
    nxt = ((k - 1) // 5) * 5
    return max(min_k, nxt)


def build_stage1_schedule(k0, min_k=50):
    sched = [k0]
    k = k0
    while True:
        nxt = next_target_k_stage1(k, min_k=min_k)
        if nxt is None:
            break
        sched.append(nxt)
        k = nxt
    return sched


def select_stage2_window(stage1_steps, min_k=50, max_span=55, radius=0):
    """Stage 1 の valid カーブのみから Stage 2 (1 本刻み) の開始点・終了点を自動決定する.

    - radius > 0 の場合: Stage 1 score ピーク k_score の ±radius 周辺のみ 1 本刻みで探索
      (開始点は k_score + radius 以上の最小 Stage 1 チェックポイント、終了点は max(min_k, k_score - radius))。
    - radius == 0 の場合 (従来): ピーク〜変曲点 (elbow) を含む広めの区間を探索。
    """
    ks_avail = sorted({s["n_cols"] for s in stage1_steps})
    init_k = max(ks_avail)
    best_sc = max(stage1_steps, key=lambda s: (s["score"], -s["mean_v_ll_min"]))
    best_vll = min(stage1_steps, key=lambda s: (s["mean_v_ll_min"], -s["score"]))
    k_score = best_sc["n_cols"]
    k_vll = best_vll["n_cols"]
    near_peak = [s for s in stage1_steps if s["score"] >= best_sc["score"] - 0.5]
    k_elbow = min(s["n_cols"] for s in near_peak) if near_peak else k_score

    def _ceil_ckpt(target):
        cands = [k for k in ks_avail if k >= target]
        return cands[0] if cands else init_k

    if radius > 0:
        start_k = _ceil_ckpt(min(init_k, k_score + radius))
        end_k = max(min_k, k_score - radius)
        if start_k <= end_k:
            start_k = _ceil_ckpt(min(init_k, end_k + radius))
        return {
            "start_k": int(start_k),
            "end_k": int(end_k),
            "radius": int(radius),
            "k_score_stage1": int(k_score),
            "k_vll_stage1": int(k_vll),
            "k_elbow_stage1": int(k_elbow),
            "best_score_stage1": float(best_sc["score"]),
            "best_vll_stage1": float(best_vll["mean_v_ll_min"]),
        }

    k_hi = max(k_score, k_vll)
    k_lo = min(k_score, k_vll, k_elbow)
    start_k = _ceil_ckpt(min(init_k, k_hi + 10))
    end_k = max(min_k, k_lo - 5)

    # 幅が広すぎる場合は score ピーク〜elbow 中心に絞る (過大な時間消費を防止)
    if start_k - end_k > max_span:
        start_k = _ceil_ckpt(min(init_k, k_score + 10))
        end_k = max(min_k, min(k_score, k_elbow) - 5)
    if start_k - end_k > max_span:
        end_k = max(min_k, start_k - max_span)
    # 最低 15 ステップ (下限 min_k 制約下) は 1 本刻みで丁寧に掘る
    if start_k - end_k < 15:
        end_k = max(min_k, start_k - 15)
    if start_k <= end_k:
        start_k = _ceil_ckpt(min(init_k, end_k + 15))

    return {
        "start_k": int(start_k),
        "end_k": int(end_k),
        "k_score_stage1": int(k_score),
        "k_vll_stage1": int(k_vll),
        "k_elbow_stage1": int(k_elbow),
        "best_score_stage1": float(best_sc["score"]),
        "best_vll_stage1": float(best_vll["mean_v_ll_min"]),
    }


def _check_gpu_temp_strict(gpu_id, max_temp_c):
    temps = W.query_gpu_temps(strict=True)
    matched = [ti for ti in temps if ti["gpu"] == gpu_id]
    if not matched:
        raise RuntimeError(f"GPU {gpu_id} missing from telemetry: {temps}")
    g_info = matched[0]
    if g_info["temp_c"] >= max_temp_c:
        raise RuntimeError(f"GPU {gpu_id} overtemp: {g_info['temp_c']}C >= {max_temp_c}C")
    # 不調カード (PCI 04:00.0) が接続されている場合の除外安全確認
    for idx, pci in _GPU_PCI_MAP.items():
        if pci.endswith(EXCLUDED_PCI_SUFFIX):
            bad = [ti for ti in temps if ti["gpu"] == idx]
            if bad and (bad[0].get("mem_mib") or 0.0) > 10.0:
                raise RuntimeError(f"Excluded faulty GPU {idx} ({pci}) unexpectedly active: {bad[0]}")
    return temps, g_info


def _eval_and_pi_step(
    *,
    budget,
    stage_name,
    step_idx,
    total_steps,
    cur_cols,
    drop_n,
    tr,
    va,
    all_names,
    tr_idx_map,
    models_dir,
    gpu_id,
    seeds,
    threads,
    pi_repeats,
    max_temp_c,
):
    k = len(cur_cols)
    temps, g_info = _check_gpu_temp_strict(gpu_id, max_temp_c)

    st0 = time.time()
    cidx = [tr_idx_map[c] for c in cur_cols]
    if cidx == list(range(len(all_names))) and tr["X"].shape[1] == k:
        Xtr_sub = np.asarray(tr["X"], dtype=np.float32)
    else:
        Xtr_sub = np.ascontiguousarray(tr["X"][:, cidx], dtype=np.float32)

    tag = f"RFE_{budget}_{stage_name}_k{k:03d}"
    rep = L.train_multiseed_shared_dataset(
        tag=tag,
        cols=cur_cols,
        Xtr=Xtr_sub,
        y_tr=tr["y"],
        groups_tr=tr["groups"],
        va_sub=va,
        seeds=seeds,
        models_dir=models_dir,
        save_models=True,
        fast_search=True,
        device="cuda",
        gpu_device_id=0,  # CUDA_VISIBLE_DEVICES で物理隔離済み
        num_threads=threads,
    )
    del Xtr_sub
    gc.collect()

    mean_vll = float(rep["mean_v_ll_min"])
    std_vll = float(rep["std_v_ll_min"])
    mean_sm = float(rep["mean_net0_smooth_star"])
    std_sm = float(rep["std_net0_smooth_star"])
    mean_ndcg = float(rep["mean_valid_ndcg1"])
    score = compute_score(mean_vll, mean_sm)
    if not np.isfinite(score) or not np.isfinite(mean_vll):
        raise RuntimeError(f"Non-finite RFE metric at {budget} {stage_name} k={k}: score={score} vll={mean_vll}")

    s1_path = os.path.join(models_dir, f"{tag}_s{seeds[0]}.txt")
    dropped_cols = []
    pi_all = []
    pi_bottom = []
    next_cols = None
    pi_sec = 0.0
    n_between = 0
    if drop_n > 0:
        t_pi = time.time()
        _, pi_rows = CTP.compute_group_permutation_importance_cuda(
            s1_path, va, seed=42 + step_idx, repeats=pi_repeats, num_threads=threads, verify_base_parity=True,
        )
        pi_sec = time.time() - t_pi
        n_between = sum(1 for r in pi_rows if r["perm_mode"] == "between_group")
        pi_all = pi_rows
        weak = pi_rows[-drop_n:]
        dropped_cols = [r["col"] for r in weak]
        pi_bottom = pi_rows[-min(10, len(pi_rows)):]
        drop_set = set(dropped_cols)
        next_cols = [c for c in cur_cols if c not in drop_set]
        assert len(next_cols) == k - drop_n

    # s2/s3 一時モデルは即削除 (s1 モデルはモデル容量軽量なので保持)
    for sd in seeds[1:]:
        p_rm = os.path.join(models_dir, f"{tag}_s{sd}.txt")
        if os.path.isfile(p_rm):
            os.remove(p_rm)

    rec = {
        "stage": stage_name,
        "step": step_idx,
        "n_cols": k,
        "score": round(score, 6),
        "mean_v_ll_min": mean_vll,
        "std_v_ll_min": std_vll,
        "mean_v_ll_star": float(rep["mean_v_ll_star"]),
        "mean_net0_smooth_star": mean_sm,
        "std_net0_smooth_star": std_sm,
        "mean_valid_ndcg1": mean_ndcg,
        "train_sec": round(rep["total_sec"], 2),
        "pi_sec": round(pi_sec, 2),
        "wall_sec": round(time.time() - st0, 2),
        "n_between_group_cols": n_between,
        "iodot_remaining": sum(1 for c in cur_cols if c in L.W2V_IODOT_COLS),
        "fpmi_remaining": sum(1 for c in cur_cols if "fpmi" in c),
        "cols": cur_cols,
        "dropped_cols": dropped_cols,
        "next_cols": next_cols,
        "pi_bottom10": pi_bottom,
        "pi_order": [r["col"] for r in pi_all],  # 重要度降順の全列名 (Stage 2 再開時の 1 本落とし用)
        "per_seed": rep["per_seed"],
        "temps": temps,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    return rec, g_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", required=True, choices=("1GB", "5GB", "10GB"))
    ap.add_argument("--raw-dir", required=True, help="実コーパス raw 特徴量ディレクトリ")
    ap.add_argument("--out-dir", required=True, help="RFE 結果・チェックポイント出力先")
    ap.add_argument("--gpu", type=int, required=True, choices=(0, 1, 2))
    ap.add_argument("--stage", choices=("1", "2", "auto"), default="auto")
    ap.add_argument("--min-k", type=int, default=50, help="Stage 1 下限列数 (既定 50)")
    ap.add_argument("--init-cols-file", default="", help="任意: 初期列リスト JSON (cols 配列または配列直書き)")
    ap.add_argument("--stage2-radius", type=int, default=0, help=">0 の場合 Stage 1 ピークの ±radius 本のみ Stage 2 実行")
    ap.add_argument("--start-k", type=int, default=0, help="Stage 2 開始列数 (0=valid カーブから自動特定)")
    ap.add_argument("--end-k", type=int, default=0, help="Stage 2 終了列数 (0=valid カーブから自動特定)")
    ap.add_argument("--max-stage2-span", type=int, default=55)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--pi-repeats", type=int, default=1)
    ap.add_argument("--max-temp-c", type=float, default=80.0)
    args = ap.parse_args()

    seeds = tuple(int(x) for x in args.seeds.split(",") if x.strip())
    os.makedirs(args.out_dir, exist_ok=True)
    models_dir = os.path.join(args.out_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    s1_state_path = os.path.join(args.out_dir, f"rfe_{args.budget}_stage1_state.json")
    s2_state_path = os.path.join(args.out_dir, f"rfe_{args.budget}_stage2_state.json")
    summary_path = os.path.join(args.out_dir, f"rfe_{args.budget}_summary.json")

    t0 = time.time()
    print(
        f"================ 2-STAGE RFE {args.budget} (stage={args.stage}, phys_gpu={args.gpu}, seeds={seeds}, min_k={args.min_k}, radius={args.stage2_radius}) ================",
        flush=True,
    )
    raw = L.load_raw_feat_dir(args.raw_dir)
    tr, va = raw["train"], raw["valid"]
    all_names = list(raw["cols"])
    tr_idx_map = {str(n): i for i, n in enumerate(all_names)}
    if args.init_cols_file:
        j_init = json.load(open(args.init_cols_file, encoding="utf-8"))
        init_cols = list(j_init["cols"]) if isinstance(j_init, dict) else list(j_init)
        missing = [c for c in init_cols if c not in tr_idx_map]
        if missing:
            raise RuntimeError(f"init_cols_file contains unknown columns: {missing[:10]}")
        print(f"[RFE {args.budget}] using init_cols_file={args.init_cols_file} ({len(init_cols)}/{len(all_names)} cols)", flush=True)
    else:
        init_cols = list(all_names)
    sched1 = build_stage1_schedule(len(init_cols), min_k=args.min_k)

    # ---------------- Stage 1: 一様 5 本刻みスキャン (init_k -> min_k) ----------------
    if os.path.isfile(s1_state_path):
        s1_state = json.load(open(s1_state_path, encoding="utf-8"))
        s1_steps = s1_state["steps"]
        done_k1 = {s["n_cols"] for s in s1_steps}
        cur_cols = list(s1_steps[-1]["next_cols"]) if (s1_steps and s1_steps[-1].get("next_cols")) else (
            None if (s1_steps and s1_steps[-1]["n_cols"] <= args.min_k) else list(init_cols)
        )
        print(f"[RFE {args.budget} S1] RESUMING ({len(s1_steps)}/{len(sched1)} done)", flush=True)
    else:
        s1_state = {
            "budget": args.budget,
            "stage": "stage1_step5",
            "gpu_id": args.gpu,
            "seeds": list(seeds),
            "raw_dir": args.raw_dir,
            "init_cols_file": args.init_cols_file,
            "init_cols": init_cols,
            "min_k": args.min_k,
            "stage2_radius": args.stage2_radius,
            "schedule": sched1,
            "steps": [],
        }
        s1_steps = s1_state["steps"]
        done_k1 = set()
        cur_cols = list(init_cols)

    if args.stage in ("1", "auto"):
        print(f"[RFE {args.budget} S1] init_cols={len(init_cols)} steps={len(sched1)} ({sched1[0]}->{sched1[1]}->...->{sched1[-1]})", flush=True)
        while cur_cols is not None:
            k = len(cur_cols)
            if k in done_k1:
                last_s = [s for s in s1_steps if s["n_cols"] == k][-1]
                cur_cols = list(last_s["next_cols"]) if last_s.get("next_cols") else None
                continue
            nxt_k = next_target_k_stage1(k, min_k=args.min_k)
            drop_n = (k - nxt_k) if nxt_k is not None else 0
            rec, g_info = _eval_and_pi_step(
                budget=args.budget, stage_name="s1", step_idx=len(s1_steps), total_steps=len(sched1),
                cur_cols=cur_cols, drop_n=drop_n, tr=tr, va=va, all_names=all_names, tr_idx_map=tr_idx_map,
                models_dir=models_dir, gpu_id=args.gpu, seeds=seeds, threads=args.threads,
                pi_repeats=args.pi_repeats, max_temp_c=args.max_temp_c,
            )
            s1_steps.append(rec)
            done_k1.add(k)
            save_json_atomic(s1_state_path, s1_state)

            best_s = max(s1_steps, key=lambda x: (x["score"], -x["mean_v_ll_min"]))
            print(
                f"[RFE {args.budget} S1 {len(s1_steps):02d}/{len(sched1)}] k={k:03d} (id={rec['iodot_remaining']:02d} fp={rec['fpmi_remaining']}) "
                f"score={rec['score']:.4f} vll={rec['mean_v_ll_min']:.6f}±{rec['std_v_ll_min']:.6f} "
                f"sm={rec['mean_net0_smooth_star']:.2f}±{rec['std_net0_smooth_star']:.2f} "
                f"(tr={rec['train_sec']:.1f}s pi={rec['pi_sec']:.1f}s G{args.gpu}:{int(g_info['temp_c'])}C/{int(g_info.get('mem_mib') or 0)}M) "
                f"drop={rec['dropped_cols'][:3]}{'...' if len(rec['dropped_cols'])>3 else ''} "
                f"| BEST=k{best_s['n_cols']:03d}({best_s['score']:.4f})",
                flush=True,
            )
            cur_cols = rec["next_cols"]

        win = select_stage2_window(s1_steps, min_k=args.min_k, max_span=args.max_stage2_span, radius=args.stage2_radius)
        s1_state["recommended_stage2_window"] = win
        save_json_atomic(s1_state_path, s1_state)
        print(f"\n=== [RFE {args.budget} S1 COMPLETE] recommended Stage 2 window: {win} ===\n", flush=True)

    # ---------------- Stage 2: ピーク・変曲点周辺の 1 本刻み精密詰め ----------------
    s2_steps = []
    win_used = None
    if args.stage in ("2", "auto"):
        if not s1_steps:
            raise RuntimeError(f"Stage 1 state missing or empty: {s1_state_path}")
        auto_win = select_stage2_window(s1_steps, min_k=args.min_k, max_span=args.max_stage2_span, radius=args.stage2_radius)
        s1_by_k = {s["n_cols"]: s for s in s1_steps}

        if os.path.isfile(s2_state_path):
            s2_state = json.load(open(s2_state_path, encoding="utf-8"))
            s2_steps = s2_state["steps"]
            win_used = s2_state["window"]
            start_k = win_used["start_k"]
            end_k = win_used["end_k"]
            done_k2 = {s["n_cols"] for s in s2_steps}
            if s2_steps:
                cur_cols2 = list(s2_steps[-1]["next_cols"]) if s2_steps[-1].get("next_cols") else None
            else:
                # 開始チェックポイントから最弱 1 本を落としてスタート
                st_rec = s1_by_k[start_k]
                weak1 = st_rec["pi_order"][-1]
                cur_cols2 = [c for c in st_rec["cols"] if c != weak1]
            print(f"[RFE {args.budget} S2] RESUMING ({len(s2_steps)} done, window={start_k}->{end_k})", flush=True)
        else:
            start_k = args.start_k if args.start_k > 0 else auto_win["start_k"]
            end_k = args.end_k if args.end_k > 0 else auto_win["end_k"]
            if start_k not in s1_by_k:
                raise ValueError(f"start_k={start_k} not in Stage 1 checkpoints: {sorted(s1_by_k.keys())}")
            if end_k >= start_k or end_k < args.min_k:
                raise ValueError(f"Invalid Stage 2 range: start_k={start_k}, end_k={end_k}, min_k={args.min_k}")
            win_used = {**auto_win, "start_k": int(start_k), "end_k": int(end_k)}
            st_rec = s1_by_k[start_k]
            if not st_rec.get("pi_order"):
                raise RuntimeError(f"Stage 1 checkpoint k={start_k} has no pi_order")
            weak1 = st_rec["pi_order"][-1]
            cur_cols2 = [c for c in st_rec["cols"] if c != weak1]
            assert len(cur_cols2) == start_k - 1
            s2_state = {
                "budget": args.budget,
                "stage": "stage2_step1",
                "gpu_id": args.gpu,
                "seeds": list(seeds),
                "raw_dir": args.raw_dir,
                "window": win_used,
                "seed_checkpoint_k": start_k,
                "first_dropped_from_ckpt": weak1,
                "steps": [],
            }
            s2_steps = s2_state["steps"]
            done_k2 = set()
            save_json_atomic(s2_state_path, s2_state)

        total_s2 = start_k - end_k
        print(f"[RFE {args.budget} S2] 1-by-1 fine RFE: {start_k} -> {start_k-1} -> ... -> {end_k} ({total_s2} steps)", flush=True)
        while cur_cols2 is not None:
            k = len(cur_cols2)
            if k < end_k:
                break
            if k in done_k2:
                last_s = [s for s in s2_steps if s["n_cols"] == k][-1]
                cur_cols2 = list(last_s["next_cols"]) if last_s.get("next_cols") else None
                continue
            drop_n = 1 if k > end_k else 0
            rec, g_info = _eval_and_pi_step(
                budget=args.budget, stage_name="s2", step_idx=len(s2_steps), total_steps=total_s2,
                cur_cols=cur_cols2, drop_n=drop_n, tr=tr, va=va, all_names=all_names, tr_idx_map=tr_idx_map,
                models_dir=models_dir, gpu_id=args.gpu, seeds=seeds, threads=args.threads,
                pi_repeats=args.pi_repeats, max_temp_c=args.max_temp_c,
            )
            s2_steps.append(rec)
            done_k2.add(k)
            save_json_atomic(s2_state_path, s2_state)

            all_so_far = s1_steps + s2_steps
            best_all = max(all_so_far, key=lambda x: (x["score"], -x["mean_v_ll_min"]))
            print(
                f"[RFE {args.budget} S2 {len(s2_steps):02d}/{total_s2}] k={k:03d} (id={rec['iodot_remaining']:02d} fp={rec['fpmi_remaining']}) "
                f"score={rec['score']:.4f} vll={rec['mean_v_ll_min']:.6f}±{rec['std_v_ll_min']:.6f} "
                f"sm={rec['mean_net0_smooth_star']:.2f}±{rec['std_net0_smooth_star']:.2f} "
                f"(tr={rec['train_sec']:.1f}s pi={rec['pi_sec']:.1f}s G{args.gpu}:{int(g_info['temp_c'])}C/{int(g_info.get('mem_mib') or 0)}M) "
                f"drop={rec['dropped_cols']} | BEST={best_all['stage']}:k{best_all['n_cols']:03d}({best_all['score']:.4f})",
                flush=True,
            )
            cur_cols2 = rec["next_cols"]

    # ---------------- 最終統合サマリー (valid のみ基準!) ----------------
    all_steps = s1_steps + s2_steps
    best_score_step = max(all_steps, key=lambda s: (s["score"], -s["mean_v_ll_min"]))
    best_vll_step = min(all_steps, key=lambda s: (s["mean_v_ll_min"], -s["score"]))
    near_opt = [s for s in all_steps if s["score"] >= best_score_step["score"] - 0.5]
    elbow_step = min(near_opt, key=lambda s: (s["n_cols"], -s["score"]))
    init_step = s1_steps[0]

    def _pick_k(target_k):
        cands = [s for s in all_steps if s["n_cols"] == target_k]
        if not cands:
            return None
        return max(cands, key=lambda s: (s["score"], -s["mean_v_ll_min"]))

    def _pack_sel(s):
        if s is None:
            return None
        return {
            "stage": s["stage"],
            "n_cols": s["n_cols"],
            "score": s["score"],
            "mean_v_ll_min": s["mean_v_ll_min"],
            "std_v_ll_min": s["std_v_ll_min"],
            "mean_net0_smooth_star": s["mean_net0_smooth_star"],
            "std_net0_smooth_star": s["std_net0_smooth_star"],
            "mean_valid_ndcg1": s["mean_valid_ndcg1"],
            "iodot_remaining": s["iodot_remaining"],
            "fpmi_remaining": s["fpmi_remaining"],
            "cols": s["cols"],
        }

    selected = {
        "full": _pack_sel(init_step),
        "c_opt": _pack_sel(best_score_step),
        "c_vll_best": _pack_sel(best_vll_step),
        "c_elbow": _pack_sel(elbow_step),
        "c100": _pack_sel(_pick_k(100)),
        "c60": _pack_sel(_pick_k(60)),
        "c50": _pack_sel(_pick_k(50)),
    }

    summary = {
        "budget": args.budget,
        "gpu_id": args.gpu,
        "seeds": list(seeds),
        "stage_mode": args.stage,
        "n_steps_stage1": len(s1_steps),
        "n_steps_stage2": len(s2_steps),
        "stage2_window": win_used,
        "total_elapsed_s": round(time.time() - t0, 1),
        "selected": selected,
        "curve_stage1": [
            {
                "n_cols": s["n_cols"],
                "score": s["score"],
                "mean_v_ll_min": s["mean_v_ll_min"],
                "std_v_ll_min": s["std_v_ll_min"],
                "mean_net0_smooth_star": s["mean_net0_smooth_star"],
                "std_net0_smooth_star": s["std_net0_smooth_star"],
                "mean_valid_ndcg1": s["mean_valid_ndcg1"],
                "iodot_remaining": s["iodot_remaining"],
                "fpmi_remaining": s["fpmi_remaining"],
            }
            for s in s1_steps
        ],
        "curve_stage2": [
            {
                "n_cols": s["n_cols"],
                "score": s["score"],
                "mean_v_ll_min": s["mean_v_ll_min"],
                "std_v_ll_min": s["std_v_ll_min"],
                "mean_net0_smooth_star": s["mean_net0_smooth_star"],
                "std_net0_smooth_star": s["std_net0_smooth_star"],
                "mean_valid_ndcg1": s["mean_valid_ndcg1"],
                "iodot_remaining": s["iodot_remaining"],
                "fpmi_remaining": s["fpmi_remaining"],
            }
            for s in s2_steps
        ],
    }
    save_json_atomic(summary_path, summary)
    del raw, tr, va
    gc.collect()
    print(
        f"\n=== 2-STAGE RFE COMPLETE: {args.budget} elapsed={summary['total_elapsed_s']}s "
        f"c_opt={best_score_step['stage']}:k{best_score_step['n_cols']}({best_score_step['score']:.4f}) "
        f"c_vll={best_vll_step['stage']}:k{best_vll_step['n_cols']}(vll={best_vll_step['mean_v_ll_min']:.6f}) "
        f"c_elbow={elbow_step['stage']}:k{elbow_step['n_cols']}({elbow_step['score']:.4f}) ===\n",
        flush=True,
    )


if __name__ == "__main__":
    main()
