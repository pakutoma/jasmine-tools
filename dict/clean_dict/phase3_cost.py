# -*- coding: utf-8 -*-
"""Phase 3 (Pass 1 & Pass 2): POS-group robust linear regression & cost calculation.

Inputs (under --work-dir / $CLEAN_DICT_DIR unless overridden):
  - mozc_system.tsv
  - clean_candidates.tsv
  - ac_counts.tsv
  - unigram.tsv (--unigram or $UNIGRAM_TSV)
  - Optional: --viterbi <viterbi_counts.tsv> for Pass-2 recalibration

Outputs:
  - clean_scored_pass2.tsv
  - clean_selected.tsv (filtered final entries)
  - phase3_report.json
"""
import argparse
import collections
import json
import math
import os
import re
import statistics
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pos_map import pos_group_of
from prepare_ac_patterns import char_class

OUT_DIR = os.environ.get("CLEAN_DICT_DIR", os.path.join(".tmp", "clean_dict"))
MOZC_SYSTEM_TSV = os.path.join(OUT_DIR, "mozc_system.tsv")
CAND_TSV = os.path.join(OUT_DIR, "clean_candidates.tsv")
AC_COUNTS_TSV = os.path.join(OUT_DIR, "ac_counts.tsv")
UNIGRAM_TSV = os.environ.get("UNIGRAM_TSV", os.path.join(".tmp", "corpus_natfull", "stats", "unigram.tsv"))
N_NATFULL = 1468965488.0

OTHER_FIT_IDS = {2591, 2593, 2659, 1899, 2600}
DIGIT_COUNTER_RE = re.compile(r"^[0-9０-９.]+(?:[年月日時間分秒回人円個枚本台件名歳才階番号週倍]|人目)$")
GREETING_KANJI_TRAPS = {("今日は", "こんにちは"), ("今晩は", "こんばんは")}


def has_digit(s: str) -> bool:
    return any(("0" <= c <= "9") or ("０" <= c <= "９") for c in s)


def is_rev_skipped_start(s: str) -> bool:
    """Returns True if rev_dict Viterbi treats the start as <X> or digit run."""
    c = s[0]
    if ("0" <= c <= "9") or ("０" <= c <= "９"):
        return True
    if ("A" <= c <= "Z") or ("a" <= c <= "z") or ("Ａ" <= c <= "Ｚ") or ("ａ" <= c <= "ｚ"):
        return True
    return False


def is_noisy_extension_surface(src: str, surf: str, yomi: str) -> bool:
    if (surf, yomi) in GREETING_KANJI_TRAPS:
        return True
    if surf.isascii() and surf.islower() and len(surf) <= 5:
        return True
    if src == "neologd" and DIGIT_COUNTER_RE.match(surf):
        return True
    if surf.lower() == "www":
        return True
    return False


def huber_fit(x: np.ndarray, y: np.ndarray, delta: float = 1000.0, iters: int = 20) -> tuple[float, float]:
    w = np.ones_like(x)
    X = np.column_stack([x, np.ones_like(x)])
    beta = np.zeros(2)
    for _ in range(iters):
        sw = np.sqrt(w)
        beta = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
        res = np.abs(y - X @ beta)
        w = np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-9))
    return float(beta[0]), float(beta[1])


def fit_system_regressions():
    unigram = {}
    with open(UNIGRAM_TSV, encoding="utf-8") as f:
        for line in f:
            w, c = line.rstrip("\n").split("\t")
            unigram[w] = int(c)

    groups_pts = collections.defaultdict(list)
    all_costs = collections.defaultdict(list)
    sys_surfs = set()

    with open(MOZC_SYSTEM_TSV, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            if len(p) != 5:
                continue
            yomi, surf, lid_s, rid_s, cost_s = p
            sys_surfs.add(surf)
            lid = int(lid_s)
            cost = int(cost_s)
            pg = pos_group_of(lid)
            if pg == "OTHER" and lid not in OTHER_FIT_IDS:
                continue
            all_costs[pg].append(cost)
            cnt = unigram.get(surf, 0)
            if cnt >= 2 and len(surf) >= 2:
                nlp = -math.log(cnt / N_NATFULL)
                groups_pts[pg].append((nlp, cost))

    models = {}
    for pg in ["NOUN_GENERAL", "PROPER_GENERAL", "PROPER_PERSON", "PROPER_PLACE", "PROPER_ORG", "VERB", "ADJ", "ADV", "OTHER"]:
        arr_all = np.array(all_costs[pg], dtype=np.float64)
        p15 = float(np.percentile(arr_all, 15))
        p20 = float(np.percentile(arr_all, 20))
        p25 = float(np.percentile(arr_all, 25))
        p50 = float(np.percentile(arr_all, 50))
        p90 = float(np.percentile(arr_all, 90))
        p95 = float(np.percentile(arr_all, 95))

        pts = groups_pts[pg]
        if len(pts) >= 30:
            xs = np.array([t[0] for t in pts], dtype=np.float64)
            ys = np.array([t[1] for t in pts], dtype=np.float64)
            a, b = huber_fit(xs, ys)
            pred = a * xs + b
            r = float(np.corrcoef(xs, ys)[0, 1])
            mae = float(np.mean(np.abs(ys - pred)))
        else:
            a, b, r, mae = models["NOUN_GENERAL"]["a"], models["NOUN_GENERAL"]["b"], 0.0, 0.0

        base_floor = 6000.0 if pg in ("VERB", "ADJ") else (7200.0 if pg == "OTHER" else 5800.0)
        c_min = int(round(max(p20, base_floor)))
        c_max = int(round(min(max(p95, 8500.0), 11500.0)))
        c_unseen = int(round(min(c_max, max(8500.0, p90))))
        if pg in ("VERB", "ADJ"):
            c_unseen = int(round(min(11000.0, max(9200.0, p90))))

        models[pg] = {
            "a": a,
            "b": b,
            "r": r,
            "mae": mae,
            "fit_n": len(pts),
            "sys_n": len(arr_all),
            "p15": p15,
            "p20": p20,
            "p25": p25,
            "p50": p50,
            "p90": p90,
            "p95": p95,
            "c_min": c_min,
            "c_max": c_max,
            "c_unseen": c_unseen,
        }
    return unigram, models, sys_surfs


def load_ac_calibration(ac_path: str):
    ac_counts = {}
    ref_long_ratios = []
    ref_buckets = collections.defaultdict(list)
    ref_len_buckets = collections.defaultdict(list)

    with open(ac_path, encoding="utf-8") as f:
        for line in f:
            s, tf_s, df_s, is_ref_s, ucnt_s = line.rstrip("\n").split("\t")
            tf, df, is_ref, ucnt = int(tf_s), int(df_s), int(is_ref_s), int(ucnt_s)
            if is_ref:
                if tf >= 5 and ucnt >= 5:
                    ratio = tf / ucnt
                    if len(s) >= 6:
                        ref_long_ratios.append(ratio)
                    ref_buckets[(min(len(s), 6), char_class(s))].append((tf, ucnt))
                    ref_len_buckets[min(len(s), 6)].append((tf, ucnt))
            else:
                if tf > 0:
                    ac_counts[s] = (tf, df)

    scale_R = statistics.median(ref_long_ratios) if ref_long_ratios else 1.0
    shrink_len = {}
    for lb, pairs in ref_len_buckets.items():
        vals = [min(1.0, ucnt / (tf / scale_R)) for tf, ucnt in pairs]
        shrink_len[lb] = statistics.median(vals)

    shrink_cls = {}
    for key, pairs in ref_buckets.items():
        if len(pairs) >= 20:
            vals = [min(1.0, ucnt / (tf / scale_R)) for tf, ucnt in pairs]
            shrink_cls[key] = statistics.median(vals)

    return ac_counts, scale_R, shrink_len, shrink_cls


def load_viterbi_counts(path: str):
    vit = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3:
                vit[p[0]] = (int(p[1]), int(p[2]))
    return vit


def main():
    global OUT_DIR, MOZC_SYSTEM_TSV, CAND_TSV, AC_COUNTS_TSV, UNIGRAM_TSV
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=OUT_DIR)
    ap.add_argument("--unigram", default=UNIGRAM_TSV)
    ap.add_argument("--ac", default=None)
    ap.add_argument("--viterbi", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--selected", default=None)
    ap.add_argument("--report", default=None)
    ap.add_argument("--small-df-min", type=int, default=3)
    ap.add_argument("--core-df-min", type=int, default=5)
    ap.add_argument("--notcore-df-min", type=int, default=8)
    ap.add_argument("--neologd-df-min", type=int, default=8)
    args = ap.parse_args()

    OUT_DIR = args.work_dir
    MOZC_SYSTEM_TSV = os.path.join(OUT_DIR, "mozc_system.tsv")
    CAND_TSV = os.path.join(OUT_DIR, "clean_candidates.tsv")
    AC_COUNTS_TSV = args.ac or os.path.join(OUT_DIR, "ac_counts.tsv")
    UNIGRAM_TSV = args.unigram
    args.ac = AC_COUNTS_TSV
    args.out = args.out or os.path.join(OUT_DIR, "clean_scored_pass2.tsv")
    args.selected = args.selected or os.path.join(OUT_DIR, "clean_selected.tsv")
    args.report = args.report or os.path.join(OUT_DIR, "phase3_report.json")

    unigram, models, sys_surfs = fit_system_regressions()
    ac_counts, scale_R, shrink_len, shrink_cls = load_ac_calibration(args.ac)
    vit_counts = load_viterbi_counts(args.viterbi) if args.viterbi else None

    vit_scale = 1.0
    if vit_counts is not None:
        ratios = []
        for s, (vtf, _) in vit_counts.items():
            uc = unigram.get(s, 0)
            if uc >= 100 and vtf >= 100 and not is_rev_skipped_start(s):
                ratios.append(vtf / uc)
        vit_scale = statistics.median(ratios) if ratios else 1.0
        print(f"Viterbi scale (vit_tf / uni_cnt): {vit_scale:.4f} (n={len(ratios)})", flush=True)

    df_mins = {
        "sudachi_small": args.small_df_min,
        "sudachi_core": args.core_df_min,
        "sudachi_notcore": args.notcore_df_min,
        "neologd": args.neologd_df_min,
    }

    summary_by_src = collections.defaultdict(collections.Counter)
    sel_by_src = collections.Counter()

    with open(CAND_TSV, encoding="utf-8") as in_f, \
         open(args.out, "w", encoding="utf-8", newline="\n") as out_f, \
         open(args.selected, "w", encoding="utf-8", newline="\n") as sel_f:

        for line in in_f:
            src, yomi, surf, lid_s, rid_s, pg = line.rstrip("\n").split("\t")
            if is_noisy_extension_surface(src, surf, yomi):
                summary_by_src[src]["drop_noisy"] += 1
                continue
            if pg in ("VERB", "ADJ") and 0x4E00 <= ord(surf[-1]) <= 0x9FFF:
                summary_by_src[src]["drop_okurigana_omitted"] += 1
                continue

            m = models[pg]
            uc = unigram.get(surf, 0)
            ac_tf, ac_df = ac_counts.get(surf, (0, 0))
            vtf, vdf = vit_counts.get(surf, (0, 0)) if vit_counts is not None else (0, 0)

            rescued = False
            if uc > 0:
                freq_src = "uni"
                eq_cnt = float(uc)
                df_val = uc
                keep = True
            elif vit_counts is not None and not is_rev_skipped_start(surf):
                if vtf > 0:
                    freq_src = "vit"
                    eq_cnt = max(0.5, vtf / vit_scale)
                    df_val = ac_df if ac_df > 0 else vdf
                    keep = (ac_df >= df_mins[src] and vdf >= 2) or (vdf >= 5)
                    if not keep and pg.startswith("PROPER_"):
                        keep = True
                        rescued = True
                elif ac_tf > 0:
                    freq_src = "ac_vit0"
                    eq_cnt = 0.0
                    df_val = ac_df
                    keep = False
                else:
                    freq_src = "zero"
                    eq_cnt = 0.0
                    df_val = 0
                    keep = False
            elif ac_tf > 0:
                freq_src = "ac"
                tf_eff = ac_tf
                if ac_df <= 1:
                    tf_eff = min(ac_tf, 3)
                elif ac_tf > ac_df * 5:
                    tf_eff = ac_df * 5
                lb = min(len(surf), 6)
                cc = char_class(surf)
                s_factor = shrink_cls.get((lb, cc), shrink_len.get(lb, 0.7))
                eq_cnt = max(0.5, (tf_eff / scale_R) * s_factor)
                df_val = ac_df
                keep = ac_df >= df_mins[src]
                if not keep and pg.startswith("PROPER_") and not has_digit(surf):
                    keep = True
                    rescued = True
            else:
                freq_src = "zero"
                eq_cnt = 0.0
                df_val = 0
                keep = False

            if eq_cnt > 0.0:
                nlp = -math.log(eq_cnt / N_NATFULL)
                raw_cost = m["a"] * nlp + m["b"]
                cost = int(round(max(m["c_min"], min(m["c_max"], raw_cost))))
            else:
                cost = m["c_unseen"]

            if rescued:
                cost = max(cost, m["c_unseen"], 8500)

            # If surface already exists in Mozc system under a different reading,
            # corpus frequency belongs to the primary Mozc reading, not this alternate reading.
            # Drop 1-char alternate readings (SingleKanji handles single kanji at cost=8000),
            # and keep multi-char alternate readings only at conservative unseen cost.
            if surf in sys_surfs:
                if len(surf) == 1:
                    summary_by_src[src]["drop_sys_1ch_alt_yomi"] += 1
                    continue
                cost = max(cost, m["c_unseen"], 8500)

            src_bonus = {"sudachi_small": 0, "sudachi_core": 5, "sudachi_notcore": 10, "neologd": 15}[src]
            cost = min(32767, cost + src_bonus)

            summary_by_src[src]["total"] += 1
            summary_by_src[src][f"freq_{freq_src}"] += 1
            rec = f"{src}\t{yomi}\t{surf}\t{lid_s}\t{rid_s}\t{cost}\t{pg}\t{freq_src}\t{eq_cnt:.2f}\t{df_val}\n"
            out_f.write(rec)
            if keep:
                sel_by_src[src] += 1
                sel_f.write(rec)

    print("\n=== Pass-2 Summary by Source ===")
    for src, cnts in summary_by_src.items():
        print(f"  {src:16s}: selected={sel_by_src[src]:7d} | {dict(cnts)}")
    print("Total selected:", sum(sel_by_src.values()))

    report = {
        "models": models,
        "scale_R": scale_R,
        "vit_scale": vit_scale,
        "df_mins": df_mins,
        "selected_by_src": dict(sel_by_src),
        "selected_total": sum(sel_by_src.values()),
        "summary_by_src": {k: dict(v) for k, v in summary_by_src.items()},
    }
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
