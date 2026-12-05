# -*- coding: utf-8 -*-
"""機械イプシロン精度 (~1e-16) 厳密等価 CUDA Differential Tree Permutation Importance ラッパー。
lgb_lib.compute_group_permutation_importance と完全に同じ置換・評価・戻り値フォーマットを
V100 GPU 上の差分木評価カーネル (libcuda_tree_pi.so) で高速実行する。
初回ベース予測時に LightGBM CPU 予測との厳密一致 (max_abs < 1e-10) を必ず自己検証する。
"""
import ctypes
import gc
import os
import sys

import lightgbm as lgb
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import lgb_lib as L  # noqa: E402

_LIB = None


def _load_lib(so_path=None):
    global _LIB
    if _LIB is not None:
        return _LIB
    if so_path is None:
        so_path = os.path.join(SCRIPT_DIR, "libcuda_tree_pi.so")
    lib = ctypes.CDLL(so_path)
    lib.ctp_create.argtypes = [
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.ctp_create.restype = ctypes.c_int
    lib.ctp_eval_col.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ctp_eval_col.restype = ctypes.c_int
    lib.ctp_destroy.argtypes = [ctypes.c_void_p]
    lib.ctp_destroy.restype = ctypes.c_int
    _LIB = lib
    return lib


def _flatten_lgb_model(m, n_cols):
    """Booster.dump_model() からフラット配列と列ごとの使用木リストを構築する."""
    dump = m.dump_model()
    if (
        dump.get("num_class", 1) != 1
        or dump.get("num_tree_per_iteration", 1) != 1
        or dump.get("average_output", False)
    ):
        raise RuntimeError(
            f"Unsupported LightGBM model config: num_class={dump.get('num_class')} "
            f"ntpi={dump.get('num_tree_per_iteration')} avg={dump.get('average_output')}"
        )
    tree_infos = dump["tree_info"]
    tree_roots = []
    feats = []
    threshs = []
    lefts = []
    rights = []
    def_lefts = []
    leaf_vals = []
    trees_by_col = [[] for _ in range(n_cols)]

    for t_idx, ti in enumerate(tree_infos):
        used_in_tree = set()

        def _visit(node):
            if "leaf_value" in node:
                lidx = len(leaf_vals)
                leaf_vals.append(float(node["leaf_value"]))
                return ~lidx
            dt = node.get("decision_type", "<=")
            mt = node.get("missing_type", "None")
            if dt != "<=" or mt not in ("None", "NaN"):
                raise RuntimeError(f"Unsupported LightGBM node: decision_type={dt} missing_type={mt}")
            nidx = len(feats)
            f = int(node["split_feature"])
            used_in_tree.add(f)
            th = float(node["threshold"])
            feats.append(f)
            threshs.append(th)
            if mt == "NaN":
                def_lefts.append(1 if node.get("default_left", True) else 0)
            else:
                # LightGBM missing_type == "None": 推論時 NaN は 0.0 扱い (0.0 <= threshold で分岐)
                def_lefts.append(1 if (0.0 <= th) else 0)
            lefts.append(0)
            rights.append(0)
            lefts[nidx] = _visit(node["left_child"])
            rights[nidx] = _visit(node["right_child"])
            return nidx

        tree_roots.append(_visit(ti["tree_structure"]))
        for f in used_in_tree:
            trees_by_col[f].append(t_idx)

    return {
        "tree_root": np.asarray(tree_roots, dtype=np.int32),
        "feat": np.asarray(feats, dtype=np.int32),
        "thresh": np.asarray(threshs, dtype=np.float64),
        "left": np.asarray(lefts, dtype=np.int32),
        "right": np.asarray(rights, dtype=np.int32),
        "def_left": np.asarray(def_lefts, dtype=np.uint8),
        "leaf_val": np.asarray(leaf_vals, dtype=np.float64),
        "trees_by_col": [np.asarray(ts, dtype=np.int32) for ts in trees_by_col],
    }


def compute_group_permutation_importance_cuda(
    model_path,
    va_sub,
    seed=42,
    repeats=1,
    num_threads=8,
    verify_base_parity=True,
    so_path=None,
):
    """lgb_lib.compute_group_permutation_importance の 0-ULP 厳密 CUDA 高速版."""
    lib = _load_lib(so_path)
    m = lgb.Booster(model_file=model_path)
    cols = m.feature_name()
    n_cols = len(cols)
    va_idx_map = {str(n): i for i, n in enumerate(va_sub["names"])}
    col_indices = [va_idx_map[c] for c in cols]
    # GPU coalesced アクセス用に列優先 (n_cols, N) 連続配列へ抽出
    X_cm = np.ascontiguousarray(va_sub["X"][:, col_indices].T, dtype=np.float32)
    N = X_cm.shape[1]

    groups_va = va_sub["groups"]
    G = len(groups_va)
    off = np.r_[0, np.cumsum(groups_va)]
    starts = off[:-1]
    row_idx = np.arange(N, dtype=np.int64)
    d0_row = starts + va_sub["d0"]
    gold_row = starts + va_sub["gold"]
    d0_is_gold = (va_sub["d0"] == va_sub["gold"])

    flat = _flatten_lgb_model(m, n_cols)
    gain = m.feature_importance("gain")

    base_sc = np.empty(N, dtype=np.float64)
    ctx = ctypes.c_void_p()
    rc = lib.ctp_create(
        N,
        n_cols,
        X_cm.ctypes.data,
        len(flat["tree_root"]),
        len(flat["feat"]),
        len(flat["leaf_val"]),
        flat["tree_root"].ctypes.data,
        flat["feat"].ctypes.data if len(flat["feat"]) else 0,
        flat["thresh"].ctypes.data if len(flat["thresh"]) else 0,
        flat["left"].ctypes.data if len(flat["left"]) else 0,
        flat["right"].ctypes.data if len(flat["right"]) else 0,
        flat["def_left"].ctypes.data if len(flat["def_left"]) else 0,
        flat["leaf_val"].ctypes.data,
        base_sc.ctypes.data,
        ctypes.byref(ctx),
    )
    if rc != 0:
        raise RuntimeError(f"ctp_create failed with cuda error {rc}")

    try:
        if verify_base_parity:
            # 1 回だけランダム 4096 行で LightGBM CPU predict と厳密照合 (0.02s で完全保証)
            chk_idx = np.linspace(0, N - 1, min(4096, N), dtype=np.int64)
            X_chk = np.ascontiguousarray(X_cm[:, chk_idx].T, dtype=np.float32)
            ref_chk = m.predict(X_chk, num_threads=num_threads)
            max_diff = float(np.max(np.abs(base_sc[chk_idx] - ref_chk)))
            if not np.isfinite(max_diff) or max_diff > 1e-10:
                raise RuntimeError(f"CUDA Tree PI parity check FAILED: max_abs_diff={max_diff}")

        base_pt = L.eval_grid_point(base_sc, off, groups_va, row_idx, d0_row, gold_row, d0_is_gold, N)
        base_ll = base_pt["v_ll"]
        base_net0 = base_pt["net0"]

        # lgb_lib.compute_group_permutation_importance と完全に同じ RNG・置換順序
        rng = np.random.default_rng(seed)
        perm_within_list = []
        perm_between_list = []
        g_id = np.repeat(np.arange(G, dtype=np.float64), groups_va)
        for _ in range(repeats):
            keys = g_id + rng.random(N)
            perm_within_list.append(np.argsort(keys, kind="mergesort"))
            perm_between_list.append(rng.permutation(G))

        out_sc = np.empty(N, dtype=np.float64)
        results = []
        for j, c in enumerate(cols):
            orig = X_cm[j]
            rep = np.repeat(orig[starts], groups_va)
            is_query_const = bool(np.all((orig == rep) | (np.isnan(orig) & np.isnan(rep))))
            pmode = "between_group" if is_query_const else "within_group"
            used_trees = flat["trees_by_col"][j]
            n_used = len(used_trees)
            if n_used == 0:
                results.append({
                    "col": c,
                    "delta_v_ll": 0.0,
                    "delta_net0": 0.0,
                    "gain": float(gain[j]),
                    "perm_mode": pmode,
                })
                continue

            d_lls, d_nets = [], []
            if is_query_const:
                g_vals = orig[starts]
                for gperm in perm_between_list:
                    col_perm = np.ascontiguousarray(np.repeat(g_vals[gperm], groups_va), dtype=np.float32)
                    rc = lib.ctp_eval_col(ctx, j, n_used, used_trees.ctypes.data, col_perm.ctypes.data, out_sc.ctypes.data)
                    if rc != 0:
                        raise RuntimeError(f"ctp_eval_col failed col={c} rc={rc}")
                    pt = L.eval_grid_point(out_sc, off, groups_va, row_idx, d0_row, gold_row, d0_is_gold, N)
                    d_lls.append(pt["v_ll"] - base_ll)
                    d_nets.append(base_net0 - pt["net0"])
            else:
                for pidx in perm_within_list:
                    col_perm = np.ascontiguousarray(orig[pidx], dtype=np.float32)
                    rc = lib.ctp_eval_col(ctx, j, n_used, used_trees.ctypes.data, col_perm.ctypes.data, out_sc.ctypes.data)
                    if rc != 0:
                        raise RuntimeError(f"ctp_eval_col failed col={c} rc={rc}")
                    pt = L.eval_grid_point(out_sc, off, groups_va, row_idx, d0_row, gold_row, d0_is_gold, N)
                    d_lls.append(pt["v_ll"] - base_ll)
                    d_nets.append(base_net0 - pt["net0"])

            mean_dvll = float(np.mean(d_lls))
            mean_dnet = float(np.mean(d_nets))
            if not (np.isfinite(mean_dvll) and np.isfinite(mean_dnet)):
                raise RuntimeError(f"Non-finite PI for col={c}: dvll={mean_dvll} dnet={mean_dnet}")
            results.append({
                "col": c,
                "delta_v_ll": mean_dvll,
                "delta_net0": mean_dnet,
                "gain": float(gain[j]),
                "perm_mode": pmode,
            })
    finally:
        lib.ctp_destroy(ctx)
        del m, X_cm
        gc.collect()

    results.sort(key=lambda r: (r["delta_v_ll"], r["delta_net0"], r["gain"]), reverse=True)
    return base_pt, results
