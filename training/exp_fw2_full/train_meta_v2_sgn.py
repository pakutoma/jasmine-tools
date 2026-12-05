# -*- coding: utf-8 -*-
"""Meta-v2 無偏 sgn 分解モデル学習＆事前監査スクリプト。
恒等式 E[sgn|x] = E[abs|x] * (2 * p_+(x) - 1) に基づき:
- 因子 1: 既存の完全無偏・高安定 abs__all_mono (meta_v2/models/meta_<tbl>.txt) を無変更コピー
- 因子 2: abs_tr > 0 上でソフト確率ラベル y = pos_tr / abs_tr ∈ [0, 1]・正規化重み sw*abs_tr・
          objective='cross_entropy' (真の連続クロスエントロピー) の純符号率モデル
          meta_<tbl>_purity.txt を学習・保存
- 結合スコア: sc_sgn(x) = sc_abs(x) * max(2 * sigmoid(z_purity(x)) - 1, eps=0.05)
  ※ 80:20 分割比 0.25 が分子分母で完全相殺されるため、max(sgn,0) 0クリップ由来の
    偽正期待値バイアスおよびランダムウォーク非対称打ち消しバイアスが原理的にゼロ。
- 引数 --tables で生成対象テーブルを明示指定 (デフォルト all、暗黙スキップなし)。
"""
import argparse
import gc
import json
import os
import shutil
import time

import lightgbm as lgb
import numpy as np

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
DS_DIR = os.environ.get("META_V2_DS_DIR", os.path.join(EXP_DIR, "meta_v2_ds"))
WORK_DIR = os.path.join(EXP_DIR, "meta_v2")
ABS_MODELS_DIR = os.path.join(WORK_DIR, "models")
SGN_MODELS_DIR = os.path.join(WORK_DIR, "models_sgn")
AUDIT_PATH = os.path.join(WORK_DIR, "sgn_audit_report.json")

ALL_TABLES = ("bigram", "trigram", "cwn2", "cwn3", "pair", "char", "w2v")
PURITY_EPS = 0.05


def weighted_top_recall(scores, true_val, sw, frac):
    order = np.argsort(-scores, kind="mergesort")
    sw_s = sw[order]
    tv_s = true_val[order]
    tot_w = float(np.sum(sw_s))
    tot_v = float(np.sum(tv_s))
    if tot_v == 0.0 or tot_w <= 0.0:
        return 0.0
    cum_w = np.cumsum(sw_s)
    cut = int(np.searchsorted(cum_w, tot_w * frac))
    cut = max(1, min(cut + 1, len(tv_s)))
    return float(np.sum(tv_s[:cut]) / tot_v)


def eval_scores(sc, pos_va, sgn_va, sw, raw_cnt, info_sc, target_va_scaled):
    c99 = float(np.percentile(raw_cnt, 99))
    i99 = float(np.percentile(info_sc, 99))
    p50_sc = float(np.median(sc))
    bins = [(2, 5), (5, 20), (20, 100), (100, 1000), (1000, 10000), (10000, 1e18)]
    cal_by_cnt = {}
    for lo, hi in bins:
        m = (raw_cnt >= lo) & (raw_cnt < hi)
        if not np.any(m):
            continue
        num = float(np.sum(sw[m] * sc[m]))
        den_va = float(np.sum(sw[m] * target_va_scaled[m]))
        lbl = f"[{int(lo)},{'inf' if hi > 1e15 else int(hi)})"
        cal_by_cnt[lbl] = round(num / den_va, 4) if den_va > 0 else None
    return {
        "pos_rec05": round(weighted_top_recall(sc, pos_va, sw, 0.05), 5),
        "pos_rec10": round(weighted_top_recall(sc, pos_va, sw, 0.10), 5),
        "pos_rec25": round(weighted_top_recall(sc, pos_va, sw, 0.25), 5),
        "sgn_rec05": round(weighted_top_recall(sc, sgn_va, sw, 0.05), 5),
        "sgn_rec10": round(weighted_top_recall(sc, sgn_va, sw, 0.10), 5),
        "sgn_rec25": round(weighted_top_recall(sc, sgn_va, sw, 0.25), 5),
        "low_c99": round(float(np.mean(sc[raw_cnt >= c99] <= p50_sc)), 5),
        "low_i99": round(float(np.mean(sc[info_sc >= i99] <= p50_sc)), 5),
        "min_i99": round(float(np.min(sc[info_sc >= i99])), 3),
        "cal_all_vs_va": round(float(np.sum(sw * sc) / max(float(np.sum(sw * target_va_scaled)), 1e-12)), 4),
        "cal_by_cnt_vs_va": cal_by_cnt,
    }


def cwn3_eos_share(sc, X, names, sw, budgets_mb=(315.0, 965.0)):
    idx_bos = names.index("is_bos")
    idx_eos = names.index("is_eos")
    is_bos = X[:, idx_bos] > 0.5
    is_eos = X[:, idx_eos] > 0.5
    is_norm = (~is_bos) & (~is_eos)
    order = np.argsort(-sc, kind="mergesort")
    bytes_s = sw[order] * 4.0
    cum_b = np.cumsum(bytes_s)
    out = {}
    for bmb in budgets_mb:
        cut = int(np.searchsorted(cum_b, bmb * 1e6))
        cut = max(1, min(cut + 1, len(order)))
        sel = order[:cut]
        b_tot = float(np.sum(sw[sel] * 4.0))
        b_eos = float(np.sum(sw[sel][is_eos[sel]] * 4.0))
        b_bos = float(np.sum(sw[sel][is_bos[sel]] * 4.0))
        b_nor = float(np.sum(sw[sel][is_norm[sel]] * 4.0))
        out[f"{int(bmb)}MB"] = {
            "eos_pct": round(100.0 * b_eos / max(b_tot, 1.0), 2),
            "bos_pct": round(100.0 * b_bos / max(b_tot, 1.0), 2),
            "normal_pct": round(100.0 * b_nor / max(b_tot, 1.0), 2),
            "eos_mb": round(b_eos / 1e6, 2),
            "normal_mb": round(b_nor / 1e6, 2),
        }
    return out


def eval_joint_pair(sc2, sc3, d2, d3, budgets_mb):
    sc = np.concatenate([sc2, 2.0 * sc3])
    b = np.concatenate([d2["weight"].astype(np.float64) * 8.0, d3["weight"].astype(np.float64) * 4.0])
    sv = np.concatenate([d2["sgn_va"].astype(np.float64), d3["sgn_va"].astype(np.float64)])
    pv = np.concatenate([np.maximum(d2["pos_va"].astype(np.float64), 0.0), np.maximum(d3["pos_va"].astype(np.float64), 0.0)])
    is3 = np.concatenate([np.zeros(len(sc2), dtype=bool), np.ones(len(sc3), dtype=bool)])
    order = np.argsort(-sc, kind="mergesort")
    cb = np.cumsum(b[order])
    out = {}
    for bmb in budgets_mb:
        cut = max(1, min(int(np.searchsorted(cb, bmb * 1e6)) + 1, len(order)))
        sel = order[:cut]
        out[f"{int(round(bmb))}MB"] = {
            "sgn_rec": round(float(sv[sel].sum() / sv.sum()), 5),
            "pos_rec": round(float(pv[sel].sum() / pv.sum()), 5),
            "order3_byte_pct": round(100.0 * float(b[sel][is3[sel]].sum() / b[sel].sum()), 2),
        }
    return out


def train_purity_one(X, names, pos_tr, abs_tr, pos_va, abs_va, sw):
    mtr = abs_tr > 1e-12
    mva = abs_va > 1e-12
    y_tr = np.clip(pos_tr[mtr] / abs_tr[mtr], 0.0, 1.0).astype(np.float32)
    y_va = np.clip(pos_va[mva] / abs_va[mva], 0.0, 1.0).astype(np.float32)
    w_tr_raw = sw[mtr] * abs_tr[mtr]
    w_va_raw = sw[mva] * abs_va[mva]
    w_tr = (w_tr_raw / float(w_tr_raw.mean())).astype(np.float32)
    w_va = (w_va_raw / float(w_va_raw.mean())).astype(np.float32)

    params = dict(
        objective="cross_entropy",
        metric="xentropy",
        learning_rate=0.05,
        num_leaves=15,
        min_data_in_leaf=200,
        min_sum_hessian_in_leaf=10.0,
        feature_fraction=0.85,
        bagging_fraction=0.85,
        bagging_freq=1,
        lambda_l2=20.0,
        seed=42,
        deterministic=True,
        num_threads=12,
        verbose=-1,
    )
    dtr = lgb.Dataset(X[mtr], label=y_tr, weight=w_tr, feature_name=names, free_raw_data=False)
    dva = lgb.Dataset(X[mva], label=y_va, weight=w_va, feature_name=names, reference=dtr, free_raw_data=False)
    mp = lgb.train(
        params, dtr, num_boost_round=300, valid_sets=[dva],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    return mp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default="all", help="対象テーブルをカンマ区切りで明示指定 (all または bigram,trigram,cwn2,cwn3,pair,char,w2v)")
    args = ap.parse_args()

    if args.tables.strip().lower() in ("", "all"):
        target_tables = list(ALL_TABLES)
    else:
        target_tables = [t.strip() for t in args.tables.split(",") if t.strip()]
        for t in target_tables:
            if t not in ALL_TABLES:
                raise ValueError(f"Unknown table: {t}")

    os.makedirs(SGN_MODELS_DIR, exist_ok=True)
    with open(os.path.join(SGN_MODELS_DIR, "purity_config.json"), "w", encoding="utf-8") as f:
        json.dump({"eps": PURITY_EPS, "formula": "abs * max(2*sigmoid(purity_margin)-1, eps)"}, f, indent=2)

    report = json.load(open(AUDIT_PATH, encoding="utf-8")) if os.path.isfile(AUDIT_PATH) else {"tables": {}}
    report["config"] = {
        "method": "unbiased_decomposed_sgn",
        "factor1": "abs__all_mono (tweedie p=1.5, uncapped_sw, ratio=0.25)",
        "factor2": "cross_entropy purity p_+(x)=E[pos|x]/E[abs|x] (normalized weight sw*abs, leaves=15, l2=20)",
        "eps": PURITY_EPS,
    }

    joint_cache = {}
    for tbl in target_tables:
        t0 = time.time()
        npz_path = os.path.join(DS_DIR, f"meta_v2_ds_{tbl}.npz")
        d = np.load(npz_path, allow_pickle=False)
        X = np.ascontiguousarray(d["X"], dtype=np.float32)
        names = [str(n) for n in d["names"]]
        sw = d["weight"].astype(np.float64)
        raw_cnt = d["raw_count"].astype(np.float64)
        info_sc = d["info_score"].astype(np.float64)
        pos_tr = np.maximum(d["pos_tr"].astype(np.float64), 0.0)
        abs_tr = np.maximum(d["abs_tr"].astype(np.float64), 0.0)
        pos_va = np.maximum(d["pos_va"].astype(np.float64), 0.0)
        abs_va = np.maximum(d["abs_va"].astype(np.float64), 0.0)
        sgn_va = d["sgn_va"].astype(np.float64)

        # 因子 1 (abs__all_mono) を models_sgn へ無変更コピー + 予測
        abs_src = os.path.join(ABS_MODELS_DIR, f"meta_{tbl}.txt")
        abs_dst = os.path.join(SGN_MODELS_DIR, f"meta_{tbl}.txt")
        shutil.copy2(abs_src, abs_dst)
        m_abs = lgb.Booster(model_file=abs_src)
        sc_abs = np.exp(np.clip(m_abs.predict(X, raw_score=True, num_threads=12), -23.0, 34.0))

        # 因子 2 (cross_entropy 純符号率モデル) 新規学習・保存 (暗黙スキップなし)
        mp = train_purity_one(X, names, pos_tr, abs_tr, pos_va, abs_va, sw)
        pur_dst = os.path.join(SGN_MODELS_DIR, f"meta_{tbl}_purity.txt")
        mp.save_model(pur_dst, num_iteration=mp.best_iteration)

        z_pur = mp.predict(X, num_iteration=mp.best_iteration, raw_score=True, num_threads=12)
        p_hat = 1.0 / (1.0 + np.exp(-z_pur))
        mult = np.maximum(2.0 * p_hat - 1.0, PURITY_EPS)
        sc_sgn = sc_abs * mult

        ev_abs = eval_scores(sc_abs, pos_va, sgn_va, sw, raw_cnt, info_sc, 1e6 * abs_va)
        ev_abs["trees"] = int(m_abs.num_trees())
        ev_sgn = eval_scores(sc_sgn, pos_va, sgn_va, sw, raw_cnt, info_sc, 1e6 * np.maximum(sgn_va, 0.0))
        ev_sgn["abs_trees"] = int(m_abs.num_trees())
        ev_sgn["purity_trees"] = int(mp.best_iteration)
        ev_sgn["p_hat_q05_50_95"] = [round(float(x), 4) for x in np.percentile(p_hat, [5, 50, 95])]

        tbl_entry = {
            "abs__all_mono": ev_abs,
            "sgn_decomposed": ev_sgn,
            "elapsed_s": round(time.time() - t0, 1),
        }
        if tbl == "cwn3":
            tbl_entry["cwn3_eos_share"] = {
                "info": cwn3_eos_share(info_sc, X, names, sw),
                "abs__all_mono": cwn3_eos_share(sc_abs, X, names, sw),
                "sgn_decomposed": cwn3_eos_share(sc_sgn, X, names, sw),
            }

        report["tables"][tbl] = tbl_entry
        if tbl in ("bigram", "trigram", "cwn2", "cwn3"):
            joint_cache[tbl] = (sc_abs, sc_sgn, {"weight": sw, "sgn_va": sgn_va, "pos_va": pos_va})

        tmp = AUDIT_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        os.replace(tmp, AUDIT_PATH)

        print(
            f"[{tbl:7s}] xent(it={ev_sgn['purity_trees']:3d}, p50={ev_sgn['p_hat_q05_50_95'][1]:.3f}) "
            f"sgn={ev_sgn['sgn_rec05']:.4f}/{ev_sgn['sgn_rec10']:.4f}/{ev_sgn['sgn_rec25']:.4f} "
            f"| abs sgn={ev_abs['sgn_rec05']:.4f}/{ev_abs['sgn_rec10']:.4f}/{ev_abs['sgn_rec25']:.4f} "
            f"low_i99={ev_sgn['low_i99']:.4f} ({tbl_entry['elapsed_s']}s)",
            flush=True,
        )
        if tbl == "cwn3":
            print(f"  [cwn3 is_eos=1 share] {json.dumps(tbl_entry['cwn3_eos_share'], ensure_ascii=False)}", flush=True)

        del mp, m_abs, d, X
        gc.collect()

    # 統合 wng / cwn の事前監査
    joint_rep = {}
    if "bigram" in joint_cache and "trigram" in joint_cache:
        joint_rep["wng"] = {
            "abs__all_mono": eval_joint_pair(joint_cache["bigram"][0], joint_cache["trigram"][0], joint_cache["bigram"][2], joint_cache["trigram"][2], (616.54, 1501.40, 3053.54, 4413.19)),
            "sgn_decomposed": eval_joint_pair(joint_cache["bigram"][1], joint_cache["trigram"][1], joint_cache["bigram"][2], joint_cache["trigram"][2], (616.54, 1501.40, 3053.54, 4413.19)),
        }
    if "cwn2" in joint_cache and "cwn3" in joint_cache:
        joint_rep["cwn"] = {
            "abs__all_mono": eval_joint_pair(joint_cache["cwn2"][0], joint_cache["cwn3"][0], joint_cache["cwn2"][2], joint_cache["cwn3"][2], (751.90, 1906.66, 2065.10)),
            "sgn_decomposed": eval_joint_pair(joint_cache["cwn2"][1], joint_cache["cwn3"][1], joint_cache["cwn2"][2], joint_cache["cwn3"][2], (751.90, 1906.66, 2065.10)),
        }
    if joint_rep:
        report["joint_audit"] = joint_rep
        tmp = AUDIT_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        os.replace(tmp, AUDIT_PATH)
        print(f"[joint_audit] {json.dumps(joint_rep, ensure_ascii=False)}", flush=True)

    print(f"[train_meta_v2_sgn] ALL DONE -> {SGN_MODELS_DIR} / {AUDIT_PATH}", flush=True)


if __name__ == "__main__":
    main()
