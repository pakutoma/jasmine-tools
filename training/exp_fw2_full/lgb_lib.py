# -*- coding: utf-8 -*-
"""Phase 4 自己完結型 LightGBM 学習・評価・群別 Permutation Importance ライブラリ。
- 固定行数 assert なし（yomi-4b 再読み後の件数変動に完全対応）
- 適応的 t* 自動選択・eval_grid_point は旧 run_table_rfe.py / abl6 と小数第 9 位以上完全一致
- 317 列 (旧 236 列 + 2-vector W2V 81 列) のテーブルグループ定義を内包
"""
import gc
import json
import os
import time
import zipfile
import numpy as np
import lightgbm as lgb

DEFAULT_THREADS = min(12, os.cpu_count() or 8)
T_MAX = 500
T_GRID = list(range(150, T_MAX + 1, 10))
SNAPSHOT_TS = [200, 250, 300, 350, 400, 450, 500]

FULL_236_COLS = [
    "mozc.la_gap", "mozc.read_len", "mozc.surf_len", "mozc.same_span", "mozc.region_start",
    "mozc.n_cands", "mozc.n_left", "mozc.kanji", "mozc.kata", "mozc.hira", "mozc.cand_end", "mozc.d_cand_end",
    "local.log_uni", "local.log_df", "local.bi_prev", "local.bi_next",
    "local.d_log_uni", "local.d_log_df", "local.d_bi_prev", "local.d_bi_next",
    "cooc.pmi_mean", "cooc.pmi_max_n2", "cooc.sppmi_max", "cooc.d_sppmi_max",
    "cooc.sppmi_mean", "cooc.d_sppmi_mean", "cooc.sppmi_decay_sum", "cooc.d_sppmi_decay_sum",
    "cooc.n_pairs", "cooc.log_n_max", "cooc.d_n_pairs", "cooc.d_log_n_max",
    "lnear.sppmi_max", "lnear.n_pairs", "lnear.d_sppmi_max", "lnear.d_n_pairs",
    "right.sppmi_max", "right.n_pairs", "right.d_sppmi_max", "right.d_n_pairs",
    "rfar.sppmi_max", "rfar.d_sppmi_max", "rfar.sppmi_mean", "rfar.d_sppmi_mean",
    "rfar.sppmi_decay_sum", "rfar.d_sppmi_decay_sum", "rfar.n_pairs", "rfar.log_n_max",
    "rfar.n_words", "rfar.d_n_pairs", "rfar.d_log_n_max",
    "ralt.clp_max_full", "ralt.d_clp_max_full", "ralt.clp_gain_z",
    "ralt.wlp_max", "ralt.d_wlp_max", "ralt.lp_gain",
    "ralt.sppmi_max", "ralt.d_sppmi_max", "ralt.sppmi_gain",
    "ralt.cos_max", "ralt.d_cos_max", "ralt.cos_gain_z",
    "ngram.lp_c", "ngram.lp_n1", "ngram.lp_n2", "ngram.lp_mean",
    "ngram.d_lp_mean", "ngram.lp_c_minus_d0", "ngram.d_lp_n1", "ngram.d_lp_n2",
    "ngram.log_tri_c", "ngram.log_tri_n1_eos", "ngram.log_tri_n2",
    "ngram.d_log_tri_c", "ngram.d_log_tri_n1_eos", "ngram.d_log_tri_n2", "ngram.n_terms",
    "cngram.lp_first", "cngram.lp_word_mean", "cngram.lp_next_first_eos", "cngram.lp_next_mean_eos",
    "cngram.lp_window_mean", "cngram.lp_window_sum",
    "cngram.d_lp_first", "cngram.d_lp_word_mean", "cngram.d_lp_next_first_eos", "cngram.d_lp_next_mean_eos",
    "cngram.d_lp_window_mean", "cngram.d_lp_window_sum",
    "vec_w2v.cos_mean", "vec_w2v.cos_max", "vec_w2v.rcos_mean", "vec_w2v.rcos_max",
    "vec_w2v.cos_prev", "vec_w2v.cos_next",
    "vec_w2v.d_cos_mean", "vec_w2v.d_cos_max", "vec_w2v.d_rcos_mean", "vec_w2v.d_rcos_max",
    "vec_w2v.d_cos_prev", "vec_w2v.d_cos_next",
    "lr.n_words", "lr.sppmi_max", "lr.d_sppmi_max", "lr.sppmi_top2_sum", "lr.d_sppmi_top2_sum",
    "lr.sppmi_pos_sum", "lr.d_sppmi_pos_sum", "lr.sppmi_mean", "lr.d_sppmi_mean",
    "lr.sppmi_decay_sum", "lr.d_sppmi_decay_sum", "lr.fpmi_mean", "lr.d_fpmi_mean",
    "lr.fpmi_min", "lr.d_fpmi_min",
    "lr.cos_max", "lr.d_cos_max", "lr.cos_top2_sum", "lr.d_cos_top2_sum",
    "lr.cos_pos_sum", "lr.d_cos_pos_sum", "lr.cos_mean", "lr.d_cos_mean",
    "lr.cos_decay_mean", "lr.d_cos_decay_mean", "lr.cos_near", "lr.d_cos_near",
    "cbnd.left_lp", "cbnd.d_left_lp", "cbnd.left_rev_lp", "cbnd.d_left_rev_lp",
    "cbnd.left_pmi", "cbnd.d_left_pmi", "cbnd.left_pmi_zero", "cbnd.d_left_pmi_zero",
    "cbnd.right_lp", "cbnd.d_right_lp", "cbnd.right_rev_lp", "cbnd.d_right_rev_lp",
    "cbnd.right_pmi", "cbnd.d_right_pmi", "cbnd.right_pmi_zero", "cbnd.d_right_pmi_zero",
    "cbnd.right_sppmi", "cbnd.d_right_sppmi",
    "cbnd.both_lp_sum", "cbnd.d_both_lp_sum", "cbnd.both_pmi_sum", "cbnd.d_both_pmi_sum",
    "cwn.is_cw", "cwn.d_is_cw", "cwn.lp_c", "cwn.d_lp_c", "cwn.l_gain", "cwn.d_l_gain",
    "cwn.l_sppmi2", "cwn.d_l_sppmi2", "cwn.l_sppmi3", "cwn.d_l_sppmi3",
    "cwn.log_bi_lc", "cwn.d_log_bi_lc", "cwn.log_tri_lc", "cwn.d_log_tri_lc",
    "cwn.lp_r1_eos", "cwn.d_lp_r1_eos", "cwn.r_gain_eos", "cwn.d_r_gain_eos",
    "cwn.r_sppmi2_eos", "cwn.d_r_sppmi2_eos", "cwn.r_sppmi_real", "cwn.d_r_sppmi_real",
    "cwn.bridge_sppmi3", "cwn.d_bridge_sppmi3", "cwn.log_bi_cr1", "cwn.d_log_bi_cr1",
    "cwn.chain_lp_mean", "cwn.d_chain_lp_mean", "cwn.ctx_pll", "cwn.d_ctx_pll",
    "cwn.both_sppmi_sum", "cwn.d_both_sppmi_sum", "cwn.lr_dir_sppmi_decay", "cwn.d_lr_dir_sppmi_decay",
    "cwn.ralt_lp_max", "cwn.d_ralt_lp_max", "cwn.ralt_lp_gain",
    "cwn.ralt_sppmi_max", "cwn.d_ralt_sppmi_max", "cwn.ralt_sppmi_gain",
    "ctype.d_kanji", "ctype.d_kata", "ctype.d_hira", "ctype.all_kanji", "ctype.d_all_kanji",
    "ctype.kanji_hira", "ctype.d_kanji_hira", "ctype.has_kata", "ctype.d_has_kata",
    "ctype.has_latin", "ctype.d_has_latin", "ctype.has_digit", "ctype.d_has_digit",
    "ctype.has_sym", "ctype.d_has_sym", "ctype.kanji_ratio", "ctype.d_kanji_ratio",
    "ctype.hira_ratio", "ctype.d_hira_ratio", "ctype.kata_ratio", "ctype.d_kata_ratio",
    "ctype.n_scripts", "ctype.d_n_scripts", "ctype.l_same_script", "ctype.d_l_same_script",
    "ctype.l_kanji_kanji", "ctype.d_l_kanji_kanji", "ctype.l_hira_hira", "ctype.d_l_hira_hira",
    "ctype.l_kata_kata", "ctype.d_l_kata_kata", "ctype.l_hira_kanji", "ctype.d_l_hira_kanji",
    "ctype.r_same_script", "ctype.d_r_same_script", "ctype.r_kanji_kanji", "ctype.d_r_kanji_kanji",
    "ctype.r_hira_hira", "ctype.d_r_hira_hira", "ctype.r_kata_kata", "ctype.d_r_kata_kata",
    "ctype.r_kanji_hira", "ctype.d_r_kanji_hira", "ctype.alnum_split", "ctype.d_alnum_split",
]

W2V_OUT_COLS = [
    "vec_w2vo.cos_mean", "vec_w2vo.cos_max", "vec_w2vo.rcos_mean", "vec_w2vo.rcos_max", "vec_w2vo.cos_prev", "vec_w2vo.cos_next",
    "vec_w2vo.d_cos_mean", "vec_w2vo.d_cos_max", "vec_w2vo.d_rcos_mean", "vec_w2vo.d_rcos_max", "vec_w2vo.d_cos_prev", "vec_w2vo.d_cos_next",
    "ralt.coso_max", "ralt.d_coso_max", "ralt.coso_gain_z",
    "lr.coso_max", "lr.d_coso_max", "lr.coso_top2_sum", "lr.d_coso_top2_sum", "lr.coso_pos_sum", "lr.d_coso_pos_sum",
    "lr.coso_mean", "lr.d_coso_mean", "lr.coso_decay_mean", "lr.d_coso_decay_mean", "lr.coso_near", "lr.d_coso_near",
]

W2V_IO_COLS = [
    "vec_w2vio.cos_mean", "vec_w2vio.cos_max", "vec_w2vio.rcos_mean", "vec_w2vio.rcos_max", "vec_w2vio.cos_prev", "vec_w2vio.cos_next",
    "vec_w2vio.d_cos_mean", "vec_w2vio.d_cos_max", "vec_w2vio.d_rcos_mean", "vec_w2vio.d_rcos_max", "vec_w2vio.d_cos_prev", "vec_w2vio.d_cos_next",
    "ralt.cosio_max", "ralt.d_cosio_max", "ralt.cosio_gain_z",
    "lr.cosio_max", "lr.d_cosio_max", "lr.cosio_top2_sum", "lr.d_cosio_top2_sum", "lr.cosio_pos_sum", "lr.d_cosio_pos_sum",
    "lr.cosio_mean", "lr.d_cosio_mean", "lr.cosio_decay_mean", "lr.d_cosio_decay_mean", "lr.cosio_near", "lr.d_cosio_near",
]

W2V_IODOT_COLS = [
    "vec_w2vid.dot_mean", "vec_w2vid.dot_max", "vec_w2vid.rdot_mean", "vec_w2vid.rdot_max", "vec_w2vid.dot_prev", "vec_w2vid.dot_next",
    "vec_w2vid.d_dot_mean", "vec_w2vid.d_dot_max", "vec_w2vid.d_rdot_mean", "vec_w2vid.d_rdot_max", "vec_w2vid.d_dot_prev", "vec_w2vid.d_dot_next",
    "ralt.dotio_max", "ralt.d_dotio_max", "ralt.dotio_gain_z",
    "lr.dotio_max", "lr.d_dotio_max", "lr.dotio_top2_sum", "lr.d_dotio_top2_sum", "lr.dotio_pos_sum", "lr.d_dotio_pos_sum",
    "lr.dotio_mean", "lr.d_dotio_mean", "lr.dotio_decay_mean", "lr.d_dotio_decay_mean", "lr.dotio_near", "lr.d_dotio_near",
]

FULL_317_COLS = FULL_236_COLS + W2V_OUT_COLS + W2V_IO_COLS + W2V_IODOT_COLS
assert len(FULL_236_COLS) == 236 and len(FULL_317_COLS) == 317 and len(set(FULL_317_COLS)) == 317

TABLES_6 = ["chr", "wng", "cwn", "pmi", "w2v_in", "w2v_out"]


def _build_table_groups_317():
    groups = {t: [] for t in [
        "chr", "wng", "cwn", "pmi", "w2v_in", "w2v_out", "w2v_io", "w2v_iodot", "udf", "base"
    ]}
    w2v_out_set = set(W2V_OUT_COLS)
    w2v_io_set = set(W2V_IO_COLS)
    w2v_iodot_set = set(W2V_IODOT_COLS)
    for c in FULL_317_COLS:
        if c in w2v_out_set:
            groups["w2v_out"].append(c)
        elif c in w2v_io_set:
            groups["w2v_io"].append(c)
        elif c in w2v_iodot_set:
            groups["w2v_iodot"].append(c)
        elif c.startswith("ctype."):
            groups["base"].append(c)
        elif c.startswith("cwn."):
            groups["cwn"].append(c)
        elif c.startswith("cngram.") or c.startswith("cbnd.") or c in (
            "ralt.clp_max_full", "ralt.d_clp_max_full", "ralt.clp_gain_z"
        ):
            groups["chr"].append(c)
        elif c.startswith("ngram.") or c in (
            "ralt.wlp_max", "ralt.d_wlp_max", "ralt.lp_gain",
            "local.bi_prev", "local.d_bi_prev", "local.bi_next", "local.d_bi_next",
        ):
            groups["wng"].append(c)
        elif (
            c.startswith("cooc.")
            or c.startswith("lnear.")
            or c.startswith("right.")
            or (c.startswith("rfar.") and c != "rfar.n_words")
            or c in ("ralt.sppmi_max", "ralt.d_sppmi_max", "ralt.sppmi_gain")
            or (c.startswith("lr.") and "cos" not in c and "dot" not in c and c != "lr.n_words")
        ):
            groups["pmi"].append(c)
        elif (
            c.startswith("vec_w2v.")
            or c in ("ralt.cos_max", "ralt.d_cos_max", "ralt.cos_gain_z")
            or (c.startswith("lr.") and "cos" in c)
        ):
            groups["w2v_in"].append(c)
        elif c in (
            "local.log_uni", "local.d_log_uni", "local.log_df", "local.d_log_df",
            "mozc.n_left", "rfar.n_words", "lr.n_words",
        ):
            groups["udf"].append(c)
        elif c.startswith("mozc."):
            groups["base"].append(c)
        else:
            raise AssertionError(f"Unassigned column: {c}")

    expected = {
        "chr": 37, "wng": 22, "cwn": 40, "pmi": 47,
        "w2v_in": 27, "w2v_out": 27, "w2v_io": 27, "w2v_iodot": 27,
        "udf": 7, "base": 56,
    }
    seen = set()
    for k, exp in expected.items():
        assert len(groups[k]) == exp, f"{k}: got {len(groups[k])}, want {exp}"
        s = set(groups[k])
        assert seen.isdisjoint(s)
        seen |= s
    assert seen == set(FULL_317_COLS)
    return groups


TABLE_GROUPS_317 = _build_table_groups_317()


def cols_for_active_tables(active_tables, include_udf=True, drop_extra=None):
    """active_tables (TABLES_6 の部分集合) から有効列リストを返す。
    w2v_io と w2v_iodot は w2v_in と w2v_out の両方が active なときのみ自動有効化される。
    """
    drop_extra = set(drop_extra or [])
    allowed = set(TABLE_GROUPS_317["base"])
    if include_udf:
        allowed |= set(TABLE_GROUPS_317["udf"])
    act = set(active_tables)
    for t in act:
        allowed |= set(TABLE_GROUPS_317[t])
    if "w2v_in" in act and "w2v_out" in act:
        if "w2v_io" not in drop_extra:
            allowed |= set(TABLE_GROUPS_317["w2v_io"])
        if "w2v_iodot" not in drop_extra:
            allowed |= set(TABLE_GROUPS_317["w2v_iodot"])
    return [c for c in FULL_317_COLS if c in allowed]


def load_feat_split(feat_dir, name, cols):
    """feat_<name>_*.npz を読み、指定 cols だけ切り出して contiguous float32 辞書で返す。"""
    Xs, ys, gs, d0s, golds = [], [], [], [], []
    k = 0
    while True:
        p = os.path.join(feat_dir, f"feat_{name}_{k}.npz")
        if not os.path.isfile(p):
            break
        with zipfile.ZipFile(p, "r") as zf:
            with zf.open("names.npy") as fn:
                names = [str(n) for n in np.lib.format.read_array(fn)]
            idx_map = {n: i for i, n in enumerate(names)}
            sub_idx = np.array([idx_map[c] for c in cols], dtype=np.int64)
            with zf.open("X.npy") as fx:
                X = np.lib.format.read_array(fx)
            Xs.append(np.ascontiguousarray(X[:, sub_idx], dtype=np.float32))
            del X
            with zf.open("y.npy") as fy:
                ys.append(np.lib.format.read_array(fy))
            with zf.open("groups.npy") as fg:
                gs.append(np.lib.format.read_array(fg))
            with zf.open("d0.npy") as fd:
                d0s.append(np.lib.format.read_array(fd))
            with zf.open("gold.npy") as fgo:
                golds.append(np.lib.format.read_array(fgo))
        k += 1
    assert k > 0, f"No feat_{name}_0.npz in {feat_dir}"
    return {
        "X": np.ascontiguousarray(np.concatenate(Xs, axis=0), dtype=np.float32),
        "y": np.concatenate(ys),
        "groups": np.concatenate(gs),
        "d0": np.concatenate(d0s),
        "gold": np.concatenate(golds),
        "names": np.array(cols),
    }


def prepare_train_memmap(feat_dir, cols, dat_path, meta_path, chunk_rows=200_000):
    """feat_train_*.npz をチャンク読みで cols の float32 memmap に変換・キャッシュする。"""
    os.makedirs(os.path.dirname(dat_path), exist_ok=True)
    if os.path.isfile(dat_path) and os.path.isfile(meta_path):
        meta = np.load(meta_path)
        tr_rows = int(meta["n_rows"])
        if list(meta["cols"]) == list(cols) and os.path.getsize(dat_path) == tr_rows * len(cols) * 4:
            print(f"[CACHE] Using existing {dat_path} ({tr_rows:,} rows x {len(cols)} cols)", flush=True)
            return tr_rows, meta["y"].copy(), meta["groups"].copy()

    t0 = time.time()
    parts_meta = []
    tot_rows = 0
    tr_names = None
    k = 0
    while True:
        p = os.path.join(feat_dir, f"feat_train_{k}.npz")
        if not os.path.isfile(p):
            break
        with zipfile.ZipFile(p, "r") as zf:
            with zf.open("names.npy") as fn:
                names = [str(n) for n in np.lib.format.read_array(fn)]
            if tr_names is None:
                tr_names = names
            else:
                assert names == tr_names
            with zf.open("X.npy") as fx:
                ver = np.lib.format.read_magic(fx)
                shape, fortran, dtype = np.lib.format._read_array_header(fx, ver)
                assert not fortran and dtype == np.dtype("<f4")
                n_rows, n_cols = shape
            with zf.open("y.npy") as fy:
                y = np.lib.format.read_array(fy)
            with zf.open("groups.npy") as fg:
                groups = np.lib.format.read_array(fg)
        parts_meta.append((p, n_rows, n_cols, y, groups))
        tot_rows += n_rows
        k += 1
    assert k > 0, f"No feat_train_0.npz in {feat_dir}"

    idx_map = {n: i for i, n in enumerate(tr_names)}
    sub_idx = np.array([idx_map[n] for n in cols], dtype=np.int64)
    mm = np.memmap(dat_path, dtype=np.float32, mode="w+", shape=(tot_rows, len(cols)))
    row_off = 0
    for p, n_rows, n_cols, *_ in parts_meta:
        with zipfile.ZipFile(p, "r") as zf:
            with zf.open("X.npy") as fx:
                ver = np.lib.format.read_magic(fx)
                np.lib.format._read_array_header(fx, ver)
                rem = n_rows
                while rem > 0:
                    take = min(chunk_rows, rem)
                    buf = np.frombuffer(fx.read(take * n_cols * 4), dtype="<f4").reshape(take, n_cols)
                    mm[row_off:row_off + take, :] = buf[:, sub_idx]
                    row_off += take
                    rem -= take
    mm.flush()
    del mm
    y_tr = np.concatenate([m[3] for m in parts_meta])
    groups_tr = np.concatenate([m[4] for m in parts_meta])
    np.savez(
        meta_path,
        n_rows=np.int64(tot_rows),
        cols=np.array(cols),
        y=y_tr,
        groups=groups_tr,
    )
    print(f"Prepared {dat_path} shape=({tot_rows:,}, {len(cols)}) decs={len(groups_tr):,} in {time.time() - t0:.1f}s", flush=True)
    return tot_rows, y_tr, groups_tr


def eval_grid_point(sc, off, groups_va, row_idx, d0_row, gold_row, d0_is_gold, N):
    """valid 決定点での fix0 / brk0 / net0 / net25 / gap / group-softmax v_ll を計算する。
    旧 rp6.eval_grid_point と完全同一の数式 (tie は先頭行優先)。
    """
    sc64 = np.asarray(sc, dtype=np.float64)
    starts = off[:-1]
    g_max = np.maximum.reduceat(sc64, starts)
    g_max_exp = np.repeat(g_max, groups_va)

    # tie は先頭行 (最小インデックス) を採用
    is_best = (sc64 == g_max_exp)
    cand_row = np.where(is_best, row_idx, N)
    best_row = np.minimum.reduceat(cand_row, starts)

    best_s = sc64[best_row]
    d0_s = sc64[d0_row]
    diff = best_s - d0_s
    not_d0 = (best_row != d0_row)
    best_is_gold = (best_row == gold_row)

    ch0 = not_d0 & (diff > 0.0)
    fix0 = int(np.sum(ch0 & best_is_gold))
    brk0 = int(np.sum(ch0 & d0_is_gold))
    net0 = fix0 - brk0

    ch25 = not_d0 & (diff > 0.25)
    fix25 = int(np.sum(ch25 & best_is_gold))
    brk25 = int(np.sum(ch25 & d0_is_gold))
    net25 = fix25 - brk25

    exp_s = np.exp(sc64 - g_max_exp)
    sum_exp = np.add.reduceat(exp_s, starts)
    lse = g_max + np.log(sum_exp)
    v_ll = float(np.mean(lse - sc64[gold_row]))

    return {
        "fix0": fix0,
        "brk0": brk0,
        "net0": net0,
        "net25": net25,
        "gap": net0 - net25,
        "v_ll": v_ll,
    }


def enrich_metrics(rep):
    t_star = rep["n_trees"]
    sn = rep["snapshots"][str(t_star)]
    rep["v_ll_min"] = float(min(p["v_ll"] for p in rep["curve"]))
    rep["v_ll_star"] = float(sn["v_ll"])
    rep["net0_star"] = int(sn["net0"])
    rep["net0_smooth_star"] = float(sn["net0_smooth"])
    return rep


def train_adaptive_t500_memmap(
    vname,
    cols,
    mm_tr_path,
    all_mm_cols,
    tr_rows,
    y_tr,
    groups_tr,
    va_sub,
    models_dir,
    cur_dat_path,
    seed=1,
    num_threads=DEFAULT_THREADS,
):
    """run_table_rfe.py と完全同一ハイパーパラメータ＆適応的 t* 自動選択で学習しモデルを保存する。"""
    os.makedirs(models_dir, exist_ok=True)
    idx_map = {n: i for i, n in enumerate(all_mm_cols)}
    sub_idx = [idx_map[n] for n in cols]
    sub_idx_arr = np.array(sub_idx, dtype=np.int64)

    va_idx_map = {str(n): i for i, n in enumerate(va_sub["names"])}
    va_sub_idx = [va_idx_map[n] for n in cols]

    if len(cols) == len(all_mm_cols) and list(cols) == list(all_mm_cols):
        use_dat_path = mm_tr_path
        delete_cur = False
    else:
        mm_src = np.memmap(mm_tr_path, dtype=np.float32, mode="r", shape=(tr_rows, len(all_mm_cols)))
        if os.path.exists(cur_dat_path):
            os.remove(cur_dat_path)
        mm_w = np.memmap(cur_dat_path, dtype=np.float32, mode="w+", shape=(tr_rows, len(cols)))
        for s in range(0, tr_rows, 200_000):
            e = min(tr_rows, s + 200_000)
            mm_w[s:e, :] = mm_src[s:e, :][:, sub_idx_arr]
        mm_w.flush()
        del mm_w, mm_src
        use_dat_path = cur_dat_path
        delete_cur = True

    Xtr_mm = np.memmap(use_dat_path, dtype=np.float32, mode="r", shape=(tr_rows, len(cols)))
    Xva = np.ascontiguousarray(va_sub["X"][:, va_sub_idx], dtype=np.float32)
    groups_va = va_sub["groups"]
    y_va = va_sub["y"]

    params = dict(
        objective="lambdarank",
        metric="ndcg",
        eval_at=[1],
        learning_rate=0.05,
        num_leaves=63,
        min_data_in_leaf=50,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambdarank_truncation_level=20,
        verbose=-1,
        num_threads=num_threads,
        seed=seed,
    )
    dtr = lgb.Dataset(Xtr_mm, y_tr, group=groups_tr, feature_name=cols, free_raw_data=True)
    dva = lgb.Dataset(Xva, y_va, group=groups_va, reference=dtr, free_raw_data=True)
    evals_result = {}
    t0 = time.time()
    m = lgb.train(
        params,
        dtr,
        num_boost_round=T_MAX,
        valid_sets=[dva],
        callbacks=[lgb.record_evaluation(evals_result)],
    )
    del dtr, dva, Xtr_mm
    gc.collect()
    if delete_cur and os.path.exists(cur_dat_path):
        os.remove(cur_dat_path)

    N = Xva.shape[0]
    off = np.r_[0, np.cumsum(groups_va)]
    row_idx = np.arange(N, dtype=np.int64)
    d0_row = off[:-1] + va_sub["d0"]
    gold_row = off[:-1] + va_sub["gold"]
    d0_is_gold = (va_sub["d0"] == va_sub["gold"])

    grid_pts = []
    scs = []
    sc = m.predict(Xva, start_iteration=0, num_iteration=T_GRID[0], num_threads=num_threads)
    scs.append(sc.copy())
    rec0 = eval_grid_point(sc, off, groups_va, row_idx, d0_row, gold_row, d0_is_gold, N)
    rec0["t"] = T_GRID[0]
    grid_pts.append(rec0)

    for prev_t, t in zip(T_GRID[:-1], T_GRID[1:]):
        sc = sc + m.predict(Xva, start_iteration=prev_t, num_iteration=(t - prev_t), num_threads=num_threads)
        scs.append(sc.copy())
        rec = eval_grid_point(sc, off, groups_va, row_idx, d0_row, gold_row, d0_is_gold, N)
        rec["t"] = t
        grid_pts.append(rec)

    sc_ref500 = m.predict(Xva, num_iteration=T_MAX, num_threads=num_threads)
    inc_diff = float(np.max(np.abs(sc - sc_ref500)))
    assert inc_diff < 1e-9, f"{vname}: incremental prediction mismatch at T_MAX={T_MAX}: {inc_diff}"

    n_g = len(T_GRID)
    net0s = [p["net0"] for p in grid_pts]
    gaps = [p["gap"] for p in grid_pts]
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

    # 案 A (v_ll 収束バンド方式):
    # v_ll(t) <= v_ll_min + 0.0005 の収束領域のみを候補とし、その中で net0_smooth 最大を選ぶ。
    # t_inflate (gap <= 0 が 2 連続) はハード打ち切りを廃止し、診断用ソフト指標としてのみ記録する。
    t_inflate = T_MAX + 1
    for i in range(7, n_g - 1):
        if gaps[i] <= 0 and gaps[i + 1] <= 0:
            t_inflate = T_GRID[i]
            break

    v_ll_min = min(v_lls)
    v_ll_band = 0.0005
    eligible = [i for i in range(n_g) if v_lls[i] <= v_ll_min + v_ll_band]
    if not eligible:
        eligible = [min(range(n_g), key=lambda i: v_lls[i])]
    selection_tier = "vll_band_0.0005"
    i_star = max(eligible, key=lambda i: (round(net0_smooth[i], 6), net0s[i], -v_lls[i]))

    t_star = T_GRID[i_star]
    sc_at_t_star = scs[i_star]
    del scs

    i_raw_max = max(range(n_g), key=lambda i: (net0s[i], -v_lls[i]))
    t_raw_max = T_GRID[i_raw_max]

    model_path = os.path.join(models_dir, f"{vname}.txt")
    m.save_model(model_path, num_iteration=t_star)
    chk = lgb.Booster(model_file=model_path)
    assert chk.num_trees() == t_star, f"{vname}: expected {t_star} trees, got {chk.num_trees()}"
    assert chk.feature_name() == cols, f"{vname}: feature_name mismatch after save"
    save_diff = float(np.max(np.abs(chk.predict(Xva, num_threads=num_threads) - sc_at_t_star)))
    assert save_diff < 1e-11, f"{vname}: saved model score mismatch at t*={t_star}: {save_diff}"

    scores = evals_result["valid_0"]["ndcg@1"]
    assert len(scores) == T_MAX, len(scores)
    peak_iter = int(np.argmax(scores) + 1)
    peak_ndcg1 = float(scores[peak_iter - 1])
    valid_ndcg1 = float(scores[t_star - 1])
    valid_ndcg1_t500 = float(scores[-1])
    gain = dict(zip(chk.feature_name(), chk.feature_importance("gain").tolist()))
    top = sorted(gain.items(), key=lambda x: -x[1])[:12]

    snapshots = {}
    grid_by_t = {p["t"]: p for p in grid_pts}
    for ts in sorted(set(SNAPSHOT_TS) | {t_star}):
        p = grid_by_t[ts]
        snapshots[str(ts)] = {
            "t": ts,
            "fix0": p["fix0"],
            "brk0": p["brk0"],
            "net0": p["net0"],
            "net25": p["net25"],
            "gap": p["gap"],
            "net0_smooth": round(p["net0_smooth"], 2),
            "v_ll": p["v_ll"],
            "ndcg1": float(scores[ts - 1]),
        }

    secs = round(time.time() - t0)
    del Xva, m, chk, sc_at_t_star, sc_ref500
    gc.collect()
    return enrich_metrics({
        "n_trees": t_star,
        "t_max": T_MAX,
        "best_iteration": t_star,
        "t_inflate": t_inflate,
        "selection_tier": selection_tier,
        "t_raw_max": t_raw_max,
        "valid_ndcg1": valid_ndcg1,
        "valid_ndcg1_t500": valid_ndcg1_t500,
        "peak_ndcg1": peak_ndcg1,
        "peak_iter": peak_iter,
        "inc_diff_t500": inc_diff,
        "save_diff_tstar": save_diff,
        "seconds": secs,
        "n_cols": len(cols),
        "top_gain": top,
        "snapshots": snapshots,
        "curve": [
            {
                "t": p["t"],
                "net0": p["net0"],
                "net25": p["net25"],
                "gap": p["gap"],
                "net0_smooth": round(p["net0_smooth"], 2),
                "v_ll": round(p["v_ll"], 7),
            }
            for p in grid_pts
        ],
    })


def rank_candidates_to_drop(cand_records):
    """valid 基準 (0.70*rank_ll + 0.30*rank_net) で抜いても最も劣化が小さい表を選ぶ。"""
    n = len(cand_records)
    order_ll = sorted(
        range(n),
        key=lambda i: (
            cand_records[i]["v_ll_min"],
            cand_records[i]["v_ll_star"],
            -cand_records[i]["net0_smooth_star"],
        ),
    )
    order_net = sorted(
        range(n),
        key=lambda i: (
            -cand_records[i]["net0_smooth_star"],
            -cand_records[i]["net0_star"],
            cand_records[i]["v_ll_min"],
        ),
    )
    rank_ll = [0] * n
    rank_net = [0] * n
    for rk, i in enumerate(order_ll):
        rank_ll[i] = rk
    for rk, i in enumerate(order_net):
        rank_net[i] = rk
    for i, rec in enumerate(cand_records):
        rec["rank_ll"] = rank_ll[i]
        rec["rank_net"] = rank_net[i]
        rec["comb_rank"] = round(0.70 * rank_ll[i] + 0.30 * rank_net[i], 4)

    best_i = min(
        range(n),
        key=lambda i: (
            cand_records[i]["comb_rank"],
            cand_records[i]["v_ll_min"],
            -cand_records[i]["net0_smooth_star"],
        ),
    )
    return cand_records[best_i]["dropped_table"], cand_records


def compute_group_permutation_importance(
    model_path, va_sub, seed=42, repeats=1, num_threads=DEFAULT_THREADS
):
    """valid 上で各列をシャッフルしたときの Δv_ll (大きいほど重要) と Δnet0 を返す。
    - 候補間で値が変化する列: グループ内シャッフル (within_group)
    - クエリ共通列 (グループ内で定数、例: mozc.n_cands / lr.n_words / mozc.region_start / mozc.n_left):
      グループ内シャッフルだと恒等変換 (= 常に 0) になるため、自動的にグループ間シャッフル (between_group) を適用する。
    """
    m = lgb.Booster(model_file=model_path)
    cols = m.feature_name()
    va_idx_map = {str(n): i for i, n in enumerate(va_sub["names"])}
    Xva = np.ascontiguousarray(va_sub["X"][:, [va_idx_map[c] for c in cols]], dtype=np.float32)
    groups_va = va_sub["groups"]
    N = Xva.shape[0]
    G = len(groups_va)
    off = np.r_[0, np.cumsum(groups_va)]
    starts = off[:-1]
    row_idx = np.arange(N, dtype=np.int64)
    d0_row = starts + va_sub["d0"]
    gold_row = starts + va_sub["gold"]
    d0_is_gold = (va_sub["d0"] == va_sub["gold"])

    base_sc = m.predict(Xva, num_threads=num_threads)
    base_pt = eval_grid_point(base_sc, off, groups_va, row_idx, d0_row, gold_row, d0_is_gold, N)
    base_ll = base_pt["v_ll"]
    base_net0 = base_pt["net0"]

    # グループ内シャッフル用 & クエリ共通列向けグループ間シャッフル用の固定ランダム置換インデックスを作成
    rng = np.random.default_rng(seed)
    perm_within_list = []
    perm_between_list = []
    g_id = np.repeat(np.arange(G, dtype=np.float64), groups_va)
    for _ in range(repeats):
        keys = g_id + rng.random(N)
        perm_within_list.append(np.argsort(keys, kind="mergesort"))
        perm_between_list.append(rng.permutation(G))

    gain = m.feature_importance("gain")
    results = []
    for j, c in enumerate(cols):
        orig = Xva[:, j].copy()
        rep = np.repeat(orig[starts], groups_va)
        is_query_const = bool(np.all((orig == rep) | (np.isnan(orig) & np.isnan(rep))))
        d_lls, d_nets = [], []
        if is_query_const:
            g_vals = orig[starts]
            for gperm in perm_between_list:
                Xva[:, j] = np.repeat(g_vals[gperm], groups_va)
                sc = m.predict(Xva, num_threads=num_threads)
                pt = eval_grid_point(sc, off, groups_va, row_idx, d0_row, gold_row, d0_is_gold, N)
                d_lls.append(pt["v_ll"] - base_ll)
                d_nets.append(base_net0 - pt["net0"])
            pmode = "between_group"
        else:
            for pidx in perm_within_list:
                Xva[:, j] = orig[pidx]
                sc = m.predict(Xva, num_threads=num_threads)
                pt = eval_grid_point(sc, off, groups_va, row_idx, d0_row, gold_row, d0_is_gold, N)
                d_lls.append(pt["v_ll"] - base_ll)
                d_nets.append(base_net0 - pt["net0"])
            pmode = "within_group"
        Xva[:, j] = orig
        results.append({
            "col": c,
            "delta_v_ll": float(np.mean(d_lls)),
            "delta_net0": float(np.mean(d_nets)),
            "gain": float(gain[j]),
            "perm_mode": pmode,
        })
    del m, Xva
    gc.collect()
    results.sort(key=lambda r: (r["delta_v_ll"], r["delta_net0"], r["gain"]), reverse=True)
    return base_pt, results


# =============================================================================
# 高速化パス: -out-raw ゼロコピー読込 + 3-seed Dataset 共有 + CUDA/マルチGPU対応
# =============================================================================

def load_raw_feat_dir(raw_dir):
    """kkcgo features -out-raw が出力したフラット float32 とメタ情報をゼロコピー memmap で返す。"""
    meta = json.load(open(os.path.join(raw_dir, "meta.json"), encoding="utf-8"))
    cols = list(meta["cols"])
    n_cols = len(cols)

    def _load_split(name):
        if name not in meta.get("splits", {}):
            return None
        sp = meta["splits"][name]
        n_rows = int(sp["n_rows"])
        x_path = os.path.join(raw_dir, f"X_{name}.f32")
        assert os.path.getsize(x_path) == n_rows * n_cols * 4, f"size mismatch: {x_path}"
        X = np.memmap(x_path, dtype=np.float32, mode="r", shape=(n_rows, n_cols))
        return {
            "X": X,
            "x_path": x_path,
            "n_rows": n_rows,
            "n_cols": n_cols,
            "y": np.load(os.path.join(raw_dir, f"{name}_y.npy")),
            "groups": np.load(os.path.join(raw_dir, f"{name}_groups.npy")),
            "d0": np.load(os.path.join(raw_dir, f"{name}_d0.npy")),
            "gold": np.load(os.path.join(raw_dir, f"{name}_gold.npy")),
            "names": np.array(cols),
        }

    return {
        "cols": cols,
        "meta": meta,
        "train": _load_split("train"),
        "valid": _load_split("valid"),
    }


def _eval_booster_plan_a(m, Xva, va_sub, num_threads=DEFAULT_THREADS, verify_inc=False):
    """学習済み Booster に対して T_GRID インクリメンタル評価＋案 A t* 選択を行う。"""
    groups_va = va_sub["groups"]
    N = Xva.shape[0]
    off = np.r_[0, np.cumsum(groups_va)]
    row_idx = np.arange(N, dtype=np.int64)
    d0_row = off[:-1] + va_sub["d0"]
    gold_row = off[:-1] + va_sub["gold"]
    d0_is_gold = (va_sub["d0"] == va_sub["gold"])

    grid_pts = []
    scs = []
    sc = m.predict(Xva, start_iteration=0, num_iteration=T_GRID[0], num_threads=num_threads)
    scs.append(sc.copy())
    rec0 = eval_grid_point(sc, off, groups_va, row_idx, d0_row, gold_row, d0_is_gold, N)
    rec0["t"] = T_GRID[0]
    grid_pts.append(rec0)

    for prev_t, t in zip(T_GRID[:-1], T_GRID[1:]):
        sc = sc + m.predict(Xva, start_iteration=prev_t, num_iteration=(t - prev_t), num_threads=num_threads)
        scs.append(sc.copy())
        rec = eval_grid_point(sc, off, groups_va, row_idx, d0_row, gold_row, d0_is_gold, N)
        rec["t"] = t
        grid_pts.append(rec)

    inc_diff = 0.0
    if verify_inc:
        sc_ref500 = m.predict(Xva, num_iteration=T_MAX, num_threads=num_threads)
        inc_diff = float(np.max(np.abs(sc - sc_ref500)))
        assert inc_diff < 1e-9, f"incremental prediction mismatch at T_MAX={T_MAX}: {inc_diff}"

    n_g = len(T_GRID)
    net0s = [p["net0"] for p in grid_pts]
    gaps = [p["gap"] for p in grid_pts]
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

    t_inflate = T_MAX + 1
    for i in range(7, n_g - 1):
        if gaps[i] <= 0 and gaps[i + 1] <= 0:
            t_inflate = T_GRID[i]
            break

    v_ll_min = min(v_lls)
    v_ll_band = 0.0005
    eligible = [i for i in range(n_g) if v_lls[i] <= v_ll_min + v_ll_band]
    if not eligible:
        eligible = [min(range(n_g), key=lambda i: v_lls[i])]
    i_star = max(eligible, key=lambda i: (round(net0_smooth[i], 6), net0s[i], -v_lls[i]))
    t_star = T_GRID[i_star]
    sc_at_t_star = scs[i_star]

    # NDCG@1 を valid 決定点で厳密計算 (binary gold 1件なので top1==gold の平均と完全一致)
    starts = off[:-1]
    sc64 = np.asarray(sc_at_t_star, dtype=np.float64)
    g_max = np.maximum.reduceat(sc64, starts)
    is_best = (sc64 == np.repeat(g_max, groups_va))
    best_row = np.minimum.reduceat(np.where(is_best, row_idx, N), starts)
    valid_ndcg1 = float(np.mean(best_row == gold_row))

    grid_by_t = {p["t"]: p for p in grid_pts}
    snapshots = {}
    for ts in sorted(set(SNAPSHOT_TS) | {t_star}):
        p = grid_by_t[ts]
        snapshots[str(ts)] = {
            "t": ts,
            "fix0": p["fix0"],
            "brk0": p["brk0"],
            "net0": p["net0"],
            "net25": p["net25"],
            "gap": p["gap"],
            "net0_smooth": round(p["net0_smooth"], 2),
            "v_ll": p["v_ll"],
        }

    return {
        "n_trees": t_star,
        "t_max": T_MAX,
        "best_iteration": t_star,
        "t_inflate": t_inflate,
        "selection_tier": "vll_band_0.0005",
        "valid_ndcg1": valid_ndcg1,
        "v_ll_min": float(v_ll_min),
        "v_ll_star": float(grid_by_t[t_star]["v_ll"]),
        "net0_star": int(grid_by_t[t_star]["net0"]),
        "net0_smooth_star": float(grid_by_t[t_star]["net0_smooth"]),
        "inc_diff_t500": inc_diff,
        "snapshots": snapshots,
        "sc_at_t_star": sc_at_t_star,
    }


def make_lgb_params(
    seed=1,
    num_threads=DEFAULT_THREADS,
    device="cpu",
    gpu_device_id=0,
    deterministic=False,
    force_col_wise=False,
    max_bin=255,
):
    params = dict(
        objective="lambdarank",
        metric="ndcg",
        eval_at=[1],
        learning_rate=0.05,
        num_leaves=63,
        min_data_in_leaf=50,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambdarank_truncation_level=20,
        max_bin=max_bin,
        data_random_seed=1,
        verbose=-1,
        num_threads=num_threads,
        seed=seed,
    )
    if device == "cuda":
        params["device"] = "cuda"
        params["gpu_device_id"] = int(gpu_device_id)
    elif device == "gpu":
        params["device"] = "gpu"
        params["gpu_device_id"] = int(gpu_device_id)
    else:
        if deterministic:
            params["deterministic"] = True
            params["force_col_wise"] = True
        elif force_col_wise:
            params["force_col_wise"] = True
    return params


def train_multiseed_shared_dataset(
    tag,
    cols,
    Xtr,
    y_tr,
    groups_tr,
    va_sub,
    seeds=(1, 2, 3),
    models_dir=None,
    save_models=False,
    fast_search=True,
    device="cpu",
    gpu_device_id=0,
    num_threads=DEFAULT_THREADS,
    deterministic=False,
):
    """lgb.Dataset.construct() を 1 回だけ構築して複数 seed で使い回す高速学習パス。"""
    t_all = time.time()
    cols = list(cols)
    va_idx_map = {str(n): i for i, n in enumerate(va_sub["names"])}
    va_sub_idx = [va_idx_map[n] for n in cols]
    if va_sub_idx == list(range(len(cols))) and va_sub["X"].shape[1] == len(cols) and va_sub["X"].flags["C_CONTIGUOUS"]:
        Xva = np.asarray(va_sub["X"], dtype=np.float32)
    else:
        Xva = np.ascontiguousarray(va_sub["X"][:, va_sub_idx], dtype=np.float32)

    ds_params = make_lgb_params(
        seed=seeds[0],
        num_threads=num_threads,
        device=device,
        gpu_device_id=gpu_device_id,
        deterministic=deterministic,
    )
    t_ds = time.time()
    dtr = lgb.Dataset(
        Xtr, y_tr, group=groups_tr, feature_name=cols,
        params=ds_params, free_raw_data=True,
    )
    dtr.construct()
    ds_sec = time.time() - t_ds

    per_seed = []
    for sd in seeds:
        t_s = time.time()
        params = make_lgb_params(
            seed=sd,
            num_threads=num_threads,
            device=device,
            gpu_device_id=gpu_device_id,
            deterministic=deterministic,
        )
        m = lgb.train(
            params,
            dtr,
            num_boost_round=T_MAX,
            valid_sets=[],
        )
        train_sec = time.time() - t_s
        t_ev = time.time()
        ev = _eval_booster_plan_a(m, Xva, va_sub, num_threads=num_threads, verify_inc=(not fast_search))
        eval_sec = time.time() - t_ev

        if save_models and models_dir:
            os.makedirs(models_dir, exist_ok=True)
            model_path = os.path.join(models_dir, f"{tag}_s{sd}.txt")
            m.save_model(model_path, num_iteration=ev["n_trees"])
            if not fast_search:
                chk = lgb.Booster(model_file=model_path)
                save_diff = float(np.max(np.abs(chk.predict(Xva, num_threads=num_threads) - ev["sc_at_t_star"])))
                assert save_diff < 1e-11, f"saved model score mismatch: {save_diff}"

        ev.pop("sc_at_t_star", None)
        ev["seed"] = int(sd)
        ev["train_sec"] = round(train_sec, 2)
        ev["eval_sec"] = round(eval_sec, 2)
        per_seed.append(ev)
        del m
        gc.collect()

    del dtr
    gc.collect()

    vmins = [r["v_ll_min"] for r in per_seed]
    vstars = [r["v_ll_star"] for r in per_seed]
    sms = [r["net0_smooth_star"] for r in per_seed]
    ndcgs = [r["valid_ndcg1"] for r in per_seed]
    return {
        "tag": tag,
        "device": device,
        "n_cols": len(cols),
        "seeds": [int(s) for s in seeds],
        "construct_sec": round(ds_sec, 2),
        "total_sec": round(time.time() - t_all, 2),
        "per_seed": per_seed,
        "mean_v_ll_min": float(np.mean(vmins)),
        "std_v_ll_min": float(np.std(vmins)),
        "mean_v_ll_star": float(np.mean(vstars)),
        "mean_net0_smooth_star": float(np.mean(sms)),
        "std_net0_smooth_star": float(np.std(sms)),
        "mean_valid_ndcg1": float(np.mean(ndcgs)),
    }
