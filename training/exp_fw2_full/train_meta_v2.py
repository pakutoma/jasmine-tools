# -*- coding: utf-8 -*-
"""Meta-v2 Step D (Tweedie 対数リンク版): 真の変換損失寄与 ΔL_e (meta_v2_ds_*.npz) を用いた
ターゲット (pos / sgn / abs) × 特徴量 (all / clean) × 単調制約 (free / mono) の系統的アブレーションと
高頻度・高情報量キー誤削除ゼロ監査、勝者 7 モデルの保存。

設計根拠:
- 80:20 分割のスパース非ゼロ率差 (tr:va ≈ 3.3〜4.1:1) に凹関数 log1p を適用すると、
  Jensen の不等式により E[y_tr] が E[y_va] の 2.1〜2.4 倍となり木が 10〜18 本で早期停止する。
- Compound Poisson-Gamma (objective='tweedie', p=1.5, 対数リンク) は線形空間の条件付き期待値
  E[ΔL_e | x] を直接一致させるため 80:20 スケール不一致が厳密にゼロとなり、200〜400 本まで安定成長する。
"""
import gc
import json
import os
import time

import lightgbm as lgb
import numpy as np

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
DS_DIR = os.environ.get("META_V2_DS_DIR", os.path.join(EXP_DIR, "meta_v2_ds"))
WORK_DIR = os.path.join(EXP_DIR, "meta_v2")
MODELS_DIR = os.path.join(WORK_DIR, "models")
REPORT_PATH = os.path.join(WORK_DIR, "ablation_report.json")

TABLES = ("bigram", "trigram", "cwn2", "cwn3", "pair", "char", "w2v")

# クエリ回数だけを膨らませていた辞書由来特徴量群 (all vs clean で寄与を厳密アブレーション)
DROP_INFLATE_FEATS = {
    "log_homo", "log_homo_a", "log_homo_b", "log_homo_w",
    "cost_a", "cost_b", "min_cost", "log_nread",
}

# 単調非減少 (+1) 制約候補: 高頻度・高情報量コアキーの誤削除を構造的に防止
MONO_POS_FEATS = {
    "log_c", "bo_div", "bo_div_tri", "bo_div_char", "c_abs_pmi", "log_u",
}

SCALE = 1e6  # 単位: マイクロ損失 (1e-6 ΔL)。exp(margin) が effHist レンジ [-25, 35] 中央に収まる。
TWEEDIE_P = 1.5


def weighted_top_recall(scores, true_val, sw, frac):
    """コーパス全体重み sw の上位 frac (例 0.10 = 10%) を残したとき、true_val 合計の何%を回収できるか。"""
    order = np.argsort(-scores, kind="mergesort")
    sw_s = sw[order]
    tv_s = true_val[order]
    tot_w = float(np.sum(sw_s))
    tot_v = float(np.sum(tv_s))
    if tot_v <= 0 or tot_w <= 0:
        return 0.0
    cum_w = np.cumsum(sw_s)
    cut = int(np.searchsorted(cum_w, tot_w * frac))
    cut = max(1, min(cut + 1, len(tv_s)))
    return float(np.sum(tv_s[:cut]) / tot_v)


def train_and_eval_one(X, names, raw_tr, raw_va, true_pos_va, sw, raw_cnt, info_sc, feat_mode, mono_mode):
    t0 = time.time()
    if feat_mode == "clean":
        keep_idx = [i for i, n in enumerate(names) if n not in DROP_INFLATE_FEATS]
    else:
        keep_idx = list(range(len(names)))
    sub_names = [names[i] for i in keep_idx]
    Xs = np.ascontiguousarray(X[:, keep_idx], dtype=np.float32)

    # 80:20 文書分割の厳密理論比 (0.20 / 0.80 = 0.25) で全テーブル共通にスケーリング。
    # (テーブル別 sum_va/sum_tr を使うと bi/tri・cwn2/cwn3 間でランダムな 10% スケールズレが生じるため禁止)
    # また、負例逆確率重み sw はキャップせず生値を使用する (w_cap=2000 だと低〜中頻度帯が 3.3〜6.5 倍インフレし
    # trigram/cwn3 が bigram/cwn2 の容量を食い潰すことが監査で実証されたため完全撤廃)。
    pos_tr = np.maximum(raw_tr, 0.0)
    pos_va = np.maximum(raw_va, 0.0)
    ratio = 0.25

    y_tr = (SCALE * pos_tr * ratio).astype(np.float32)
    y_va = (SCALE * pos_va).astype(np.float32)
    w_use = sw.astype(np.float32)

    params = dict(
        objective="tweedie",
        tweedie_variance_power=TWEEDIE_P,
        metric="tweedie",
        learning_rate=0.05,
        num_leaves=31,
        min_data_in_leaf=100,
        feature_fraction=0.85,
        bagging_fraction=0.85,
        bagging_freq=1,
        lambda_l2=5.0,
        seed=42,
        deterministic=True,
        num_threads=12,
        verbose=-1,
    )
    if mono_mode == "mono":
        params["monotone_constraints"] = [1 if n in MONO_POS_FEATS else 0 for n in sub_names]

    dtr = lgb.Dataset(Xs, label=y_tr, weight=w_use, feature_name=sub_names, free_raw_data=False)
    dva = lgb.Dataset(Xs, label=y_va, weight=w_use, feature_name=sub_names, reference=dtr, free_raw_data=False)
    m = lgb.train(
        params,
        dtr,
        num_boost_round=500,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    # Go 側 metaScorePredict(exp(clamp(margin, -23, 34))) と完全一致する予測値
    raw_margin = m.predict(Xs, num_iteration=m.best_iteration, raw_score=True, num_threads=12)
    sc = np.exp(np.clip(raw_margin, -23.0, 34.0))

    # 真の変換損失回収率 (meta_val の正側 ΔL_pos_va に対する上位 5% / 10% / 25% 回収率)
    rec05 = weighted_top_recall(sc, true_pos_va, sw, 0.05)
    rec10 = weighted_top_recall(sc, true_pos_va, sw, 0.10)
    rec25 = weighted_top_recall(sc, true_pos_va, sw, 0.25)

    # 高頻度・高情報量キー誤削除監査 (上位 1% のうち中央値以下 / 下位 90% 以下に落ちた割合と最小スコア)
    c99 = float(np.percentile(raw_cnt, 99))
    i99 = float(np.percentile(info_sc, 99))
    mask_c99 = raw_cnt >= c99
    mask_i99 = info_sc >= i99
    p50_sc = float(np.median(sc))
    p90_sc = float(np.percentile(sc, 90))
    low_c99 = float(np.mean(sc[mask_c99] <= p50_sc))
    low_i99 = float(np.mean(sc[mask_i99] <= p50_sc))
    b90_i99 = float(np.mean(sc[mask_i99] < p90_sc))
    min_c99 = float(np.min(sc[mask_c99]))
    min_i99 = float(np.min(sc[mask_i99]))
    cal_ratio = float(np.sum(sw * sc) / max(float(np.sum(sw * y_va)), 1e-12))

    val_tw = float(m.best_score["valid_0"]["tweedie"])
    res = {
        "best_iter": int(m.best_iteration),
        "val_tweedie": round(val_tw, 6),
        "rec05": round(rec05, 5),
        "rec10": round(rec10, 5),
        "rec25": round(rec25, 5),
        "cal_ratio": round(cal_ratio, 4),
        "low_c99": round(low_c99, 5),
        "low_i99": round(low_i99, 5),
        "below90_i99": round(b90_i99, 5),
        "min_c99": round(min_c99, 3),
        "min_i99": round(min_i99, 3),
        "n_feats": len(sub_names),
        "sec": round(time.time() - t0, 1),
    }
    return m, res


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    targets = ("pos", "sgn", "abs")
    configs = [
        ("all_free", "all", "free"),
        ("clean_free", "clean", "free"),
        ("clean_mono", "clean", "mono"),
        ("all_mono", "all", "mono"),
    ]

    report = {"objective": f"tweedie(p={TWEEDIE_P}, scale={SCALE:g}, uncapped_sw, ratio=0.25)", "tables": {}, "summary": {}}
    agg_scores = {}

    for tbl in TABLES:
        npz_path = os.path.join(DS_DIR, f"meta_v2_ds_{tbl}.npz")
        print(f"\n================ Table: {tbl} (Tweedie p={TWEEDIE_P}) ================", flush=True)
        d = np.load(npz_path, allow_pickle=False)
        X = d["X"]
        names = [str(n) for n in d["names"]]
        sw = d["weight"].astype(np.float64)
        raw_cnt = d["raw_count"].astype(np.float64)
        info_sc = d["info_score"].astype(np.float64)
        true_pos_va = np.maximum(d["pos_va"].astype(np.float64), 0.0)

        b_info = {
            "rec05": round(weighted_top_recall(info_sc, true_pos_va, sw, 0.05), 5),
            "rec10": round(weighted_top_recall(info_sc, true_pos_va, sw, 0.10), 5),
            "rec25": round(weighted_top_recall(info_sc, true_pos_va, sw, 0.25), 5),
        }
        b_cnt = {
            "rec05": round(weighted_top_recall(raw_cnt, true_pos_va, sw, 0.05), 5),
            "rec10": round(weighted_top_recall(raw_cnt, true_pos_va, sw, 0.10), 5),
            "rec25": round(weighted_top_recall(raw_cnt, true_pos_va, sw, 0.25), 5),
        }
        print(
            f"  [BASE info ] rec05={b_info['rec05']:.4f} rec10={b_info['rec10']:.4f} rec25={b_info['rec25']:.4f}\n"
            f"  [BASE count] rec05={b_cnt['rec05']:.4f} rec10={b_cnt['rec10']:.4f} rec25={b_cnt['rec25']:.4f}",
            flush=True,
        )

        tbl_rep = {
            "rows": int(len(sw)),
            "pos_va_nonzero": int(np.sum(true_pos_va > 1e-9)),
            "sum_pos_va": float(np.sum(true_pos_va)),
            "base_info": b_info,
            "base_count": b_cnt,
            "variants": {},
        }

        for tgt in targets:
            raw_tr = d[f"{tgt}_tr"].astype(np.float64)
            raw_va = d[f"{tgt}_va"].astype(np.float64)
            for cfg_name, fmode, mmode in configs:
                key = f"{tgt}__{cfg_name}"
                m, res = train_and_eval_one(X, names, raw_tr, raw_va, true_pos_va, sw, raw_cnt, info_sc, fmode, mmode)
                tbl_rep["variants"][key] = res
                agg_scores.setdefault(key, []).append(res)
                print(
                    f"  [{key:18s}] it={res['best_iter']:3d} rec05={res['rec05']:.4f} rec10={res['rec10']:.4f} rec25={res['rec25']:.4f} "
                    f"cal={res['cal_ratio']:.2f}x low_c99={res['low_c99']:.4f} low_i99={res['low_i99']:.4f} min_i99={res['min_i99']:.1f} ({res['sec']}s)",
                    flush=True,
                )
                del m
        report["tables"][tbl] = tbl_rep
        del d, X
        gc.collect()

    print("\n================ Meta-v2 (Tweedie) Global Ablation Summary ================", flush=True)
    info_m05 = float(np.mean([report["tables"][t]["base_info"]["rec05"] for t in TABLES]))
    info_m10 = float(np.mean([report["tables"][t]["base_info"]["rec10"] for t in TABLES]))
    info_m25 = float(np.mean([report["tables"][t]["base_info"]["rec25"] for t in TABLES]))
    cnt_m05 = float(np.mean([report["tables"][t]["base_count"]["rec05"] for t in TABLES]))
    cnt_m10 = float(np.mean([report["tables"][t]["base_count"]["rec10"] for t in TABLES]))
    cnt_m25 = float(np.mean([report["tables"][t]["base_count"]["rec25"] for t in TABLES]))
    info_comb = 0.4 * info_m05 + 0.4 * info_m10 + 0.2 * info_m25
    cnt_comb = 0.4 * cnt_m05 + 0.4 * cnt_m10 + 0.2 * cnt_m25
    print(f"  BASE info : mean rec05={info_m05:.4f} rec10={info_m10:.4f} rec25={info_m25:.4f} comb={info_comb:.5f}", flush=True)
    print(f"  BASE count: mean rec05={cnt_m05:.4f} rec10={cnt_m10:.4f} rec25={cnt_m25:.4f} comb={cnt_comb:.5f}", flush=True)

    cand_list = []
    for key, rlist in agg_scores.items():
        m05 = float(np.mean([r["rec05"] for r in rlist]))
        m10 = float(np.mean([r["rec10"] for r in rlist]))
        m25 = float(np.mean([r["rec25"] for r in rlist]))
        max_li = float(max(r["low_i99"] for r in rlist))
        max_lc = float(max(r["low_c99"] for r in rlist))
        min_it = int(min(r["best_iter"] for r in rlist))
        safe = (max_li <= 0.001 and max_lc <= 0.001)
        score = 0.4 * m05 + 0.4 * m10 + 0.2 * m25
        rec = {
            "key": key,
            "mean_rec05": round(m05, 5),
            "mean_rec10": round(m10, 5),
            "mean_rec25": round(m25, 5),
            "min_best_iter": min_it,
            "max_low_i99": round(max_li, 5),
            "max_low_c99": round(max_lc, 5),
            "safe": safe,
            "comb_score": round(score, 5),
        }
        cand_list.append(rec)
        print(
            f"  {key:18s}: rec05={m05:.4f} rec10={m10:.4f} rec25={m25:.4f} min_it={min_it:3d} "
            f"max_low_i99={max_li:.4f} max_low_c99={max_lc:.4f} safe={safe} comb={score:.5f}",
            flush=True,
        )

    safe_cands = [c for c in cand_list if c["safe"]]
    pool = safe_cands if safe_cands else cand_list
    best = max(pool, key=lambda c: c["comb_score"])
    best_tgt, best_cfg = best["key"].split("__", 1)
    best_fmode, best_mmode = best_cfg.split("_", 1)
    print(f"\n>>> SELECTED META_V2 WINNER: {best['key']} (safe={best['safe']} comb={best['comb_score']:.5f} vs info={info_comb:.5f}) <<<", flush=True)

    # 勝者設定で全 7 モデルを最終学習・保存 (meta_<tbl>.txt)
    for tbl in TABLES:
        npz_path = os.path.join(DS_DIR, f"meta_v2_ds_{tbl}.npz")
        d = np.load(npz_path, allow_pickle=False)
        X = d["X"]
        names = [str(n) for n in d["names"]]
        sw = d["weight"].astype(np.float64)
        raw_cnt = d["raw_count"].astype(np.float64)
        info_sc = d["info_score"].astype(np.float64)
        true_pos_va = np.maximum(d["pos_va"].astype(np.float64), 0.0)
        raw_tr = d[f"{best_tgt}_tr"].astype(np.float64)
        raw_va = d[f"{best_tgt}_va"].astype(np.float64)
        m, res = train_and_eval_one(X, names, raw_tr, raw_va, true_pos_va, sw, raw_cnt, info_sc, best_fmode, best_mmode)
        out_m = os.path.join(MODELS_DIR, f"meta_{tbl}.txt")
        m.save_model(out_m, num_iteration=m.best_iteration)
        print(f"  Saved {out_m} (trees={m.best_iteration}, feats={res['n_feats']}, rec05={res['rec05']:.4f}, rec10={res['rec10']:.4f})", flush=True)
        del m, d, X
        gc.collect()

    report["summary"] = {
        "base_info": {"mean_rec05": round(info_m05, 5), "mean_rec10": round(info_m10, 5), "mean_rec25": round(info_m25, 5), "comb_score": round(info_comb, 5)},
        "base_count": {"mean_rec05": round(cnt_m05, 5), "mean_rec10": round(cnt_m10, 5), "mean_rec25": round(cnt_m25, 5), "comb_score": round(cnt_comb, 5)},
        "candidates": cand_list,
        "selected": best,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[train_meta_v2] DONE -> {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
