# -*- coding: utf-8 -*-
"""Meta-v2 Step A: train 限定 (valid ゼロ接触)・100% Out-of-Fold の 155 列リランカー 3 本を学習する。
- reranker_for_mval.txt : meta_train (80%) で学習 -> meta_val (20%) を OOF 評価
- reranker_for_h0.txt   : meta_train の後半 H1 (40%) で学習 -> 前半 H0 (40%) を OOF 評価
- reranker_for_h1.txt   : meta_train の前半 H0 (40%) で学習 -> 後半 H1 (40%) を OOF 評価
これにより meta_train / meta_val の全決定点が 100% Out-of-Fold かつ valid ゼロ接触かつ
meta_val -> meta_train リークゼロで ΔL_q(e) を厳密計測できる。
"""
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import lightgbm as lgb
import numpy as np

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(EXP_DIR, "..", ".."))
sys.path.insert(0, EXP_DIR)
import lgb_lib as L

KKCGO = os.environ.get("JASMINE_BIN", os.path.join(ROOT_DIR, "jasmine-conversion"))
CACHE_YOMI4B = os.environ.get("CACHE_YOMI4B_DIR", os.path.join(ROOT_DIR, ".tmp", "kkc", "exp_fw2_cache_yomi4b"))
SAMPLES_YOMI4B = os.path.join(ROOT_DIR, ".tmp", "kkc", "samples_yomi4b")
WORK_DIR = os.path.join(EXP_DIR, "meta_v2")
MODELS_DIR = os.path.join(WORK_DIR, "rerankers")
TMP_DIR = os.path.join(WORK_DIR, "tmp_rerank")


def is_valid_id(sid: str) -> bool:
    # Go common.go isValid と同一 (md5 % 10 == 0)
    h = hashlib.md5(sid.encode("utf-8")).digest()
    r = 0
    for b in h:
        r = (r * 256 + b) % 10
    return r == 0


def is_meta_val_id(sid: str) -> bool:
    # Go prefetch.go isMetaVal と同一 (md5(sid + "#meta") % 5 == 0)
    h = hashlib.md5((sid + "#meta").encode("utf-8")).digest()
    r = 0
    for b in h:
        r = (r * 256 + b) % 5
    return r == 0


def is_half0_id(sid: str) -> bool:
    # meta_train 内を 2 分割 (md5(sid + "#mhalf") % 2 == 0)
    h = hashlib.md5((sid + "#mhalf").encode("utf-8")).digest()
    return (h[-1] & 1) == 0


def load_train_decision_sids():
    """samples_yomi4b/train_{regions,decisions}.jsonl から train 決定点順の sentence ID リストを取得。"""
    regions = {}
    with open(os.path.join(SAMPLES_YOMI4B, "train_regions.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            regions[r["region"]] = r["id"]
    sids = []
    with open(os.path.join(SAMPLES_YOMI4B, "train_decisions.jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            sid = regions[d["region"]]
            if is_valid_id(sid):
                continue
            if len(d["cands"]) < 2:
                continue
            sids.append(sid)
    return sids


def train_subset(name, X_mm, tr_rows, n_cols, y_all, g_all, dec_mask, cols, out_path):
    t0 = time.time()
    off = np.r_[0, np.cumsum(g_all)]
    sel_decs = np.where(dec_mask)[0]
    g_sub = g_all[sel_decs]
    tot_r = int(np.sum(g_sub))
    X_sub = np.empty((tot_r, n_cols), dtype=np.float32)
    y_sub = np.empty(tot_r, dtype=y_all.dtype)
    pos = 0
    for di in sel_decs:
        s, e = int(off[di]), int(off[di + 1])
        ln = e - s
        X_sub[pos:pos + ln] = X_mm[s:e]
        y_sub[pos:pos + ln] = y_all[s:e]
        pos += ln
    assert pos == tot_r

    ds = lgb.Dataset(X_sub, label=y_sub, group=g_sub, feature_name=cols, free_raw_data=True)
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
        seed=1,
        deterministic=True,
        force_col_wise=True,
        num_threads=12,
        verbose=-1,
    )
    m = lgb.train(params, ds, num_boost_round=420)
    m.save_model(out_path)
    del X_sub, y_sub, ds, m
    gc.collect()
    print(f"[{name}] decs={len(sel_decs):,} rows={tot_r:,} saved={out_path} ({time.time()-t0:.1f}s)", flush=True)


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(TMP_DIR, exist_ok=True)

    cols = json.load(open(os.path.join(EXP_DIR, "step6_optuna", "denoised_cols_155.json"), encoding="utf-8"))["cols"]
    assert len(cols) == 155

    m_mval = os.path.join(MODELS_DIR, "reranker_for_mval.txt")
    m_h0 = os.path.join(MODELS_DIR, "reranker_for_h0.txt")
    m_h1 = os.path.join(MODELS_DIR, "reranker_for_h1.txt")
    if all(os.path.isfile(p) for p in (m_mval, m_h0, m_h1)):
        print("[Meta-v2 Step A] All 3 OOF rerankers already exist.", flush=True)
        return

    # 1) フルコーパスミニキャッシュ (log11 + int8, train のみ、valid ゼロ接触) から特徴抽出
    feat_dir = os.path.join(TMP_DIR, "feat_train_full")
    if os.path.isdir(feat_dir):
        shutil.rmtree(feat_dir)
    os.makedirs(feat_dir, exist_ok=True)

    env = dict(os.environ)
    env["KKC_CORPUS"] = "corpus_fw2_full"
    env["KKC_NO_W2V_OUT"] = "1"
    cmd = [
        KKCGO, "features",
        "-load-cache", CACHE_YOMI4B,
        "-quant-counts", "log11",
        "-quant-w2v", "int8",
        "-per-file", "50000",
        "-samples", SAMPLES_YOMI4B,
        "-out", feat_dir,
        "-threads", "12",
        "train",
    ]
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT_DIR, env=env, check=True)

    tr_dat = os.path.join(TMP_DIR, "Xtr_155.dat")
    tr_meta = os.path.join(TMP_DIR, "tr_155_meta.npz")
    tr_rows, y_tr, g_tr = L.prepare_train_memmap(feat_dir, cols, tr_dat, tr_meta)

    sids = load_train_decision_sids()
    assert len(sids) == len(g_tr), f"sid count mismatch: {len(sids)} vs {len(g_tr)}"

    mv_mask = np.array([is_meta_val_id(s) for s in sids], dtype=bool)
    mt_mask = ~mv_mask
    h0_mask = mt_mask & np.array([is_half0_id(s) for s in sids], dtype=bool)
    h1_mask = mt_mask & (~h0_mask)
    print(f"[splits] total={len(sids):,} meta_train={mt_mask.sum():,} (H0={h0_mask.sum():,}, H1={h1_mask.sum():,}) meta_val={mv_mask.sum():,}", flush=True)

    X_mm = np.memmap(tr_dat, dtype=np.float32, mode="r", shape=(tr_rows, len(cols)))
    train_subset("reranker_for_mval", X_mm, tr_rows, len(cols), y_tr, g_tr, mt_mask, cols, m_mval)
    train_subset("reranker_for_h0", X_mm, tr_rows, len(cols), y_tr, g_tr, h1_mask, cols, m_h0)
    train_subset("reranker_for_h1", X_mm, tr_rows, len(cols), y_tr, g_tr, h0_mask, cols, m_h1)
    del X_mm
    gc.collect()

    shutil.rmtree(TMP_DIR, ignore_errors=True)
    print("[Meta-v2 Step A] ALL 3 OOF RERANKERS DONE", flush=True)


if __name__ == "__main__":
    main()
