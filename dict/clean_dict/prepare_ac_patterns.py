# -*- coding: utf-8 -*-
"""Prepare sorted pattern list (new surfaces + unigram reference surfaces) for Go AC counter."""
import argparse
import collections
import os
import random

OUT_DIR = os.environ.get("CLEAN_DICT_DIR", os.path.join(".tmp", "clean_dict"))
CAND_TSV = os.path.join(OUT_DIR, "clean_candidates.tsv")
UNIGRAM_TSV = os.environ.get("UNIGRAM_TSV", os.path.join(".tmp", "corpus_natfull", "stats", "unigram.tsv"))
OUT_PATTERNS = os.path.join(OUT_DIR, "ac_patterns.tsv")

ELIGIBLE_REF_MAX_PER_BUCKET = 6000


def char_class(s: str) -> str:
    has_kata = any("\u30A0" <= c <= "\u30FF" for c in s)
    has_kanji = any("\u4E00" <= c <= "\u9FFF" or "\u3400" <= c <= "\u4DBF" for c in s)
    has_ascii = any(c.isascii() and c.isalnum() for c in s)
    has_hira = any("\u3040" <= c <= "\u309F" for c in s)
    if has_kata and not (has_kanji or has_ascii or has_hira):
        return "KATA"
    if has_kanji and not (has_kata or has_ascii or has_hira):
        return "KANJI"
    if has_ascii and not (has_kanji or has_kata or has_hira):
        return "ASCII"
    return "MIXED"


def main():
    ap = argparse.ArgumentParser(description="Prepare sorted AC pattern list.")
    ap.add_argument("--work-dir", default=OUT_DIR, help="Working directory containing clean_candidates.tsv")
    ap.add_argument("--candidates", default=None, help="Path to clean_candidates.tsv")
    ap.add_argument("--unigram", default=UNIGRAM_TSV, help="Path to unigram.tsv")
    ap.add_argument("--out", default=None, help="Output ac_patterns.tsv path")
    args = ap.parse_args()

    cand_tsv = args.candidates or os.path.join(args.work_dir, "clean_candidates.tsv")
    out_patterns = args.out or os.path.join(args.work_dir, "ac_patterns.tsv")

    unigram = {}
    with open(args.unigram, encoding="utf-8") as f:
        for line in f:
            w, c = line.rstrip("\n").split("\t")
            unigram[w] = int(c)

    cand_surfs = set()
    with open(cand_tsv, encoding="utf-8") as f:
        for line in f:
            surf = line.rstrip("\n").split("\t")[2]
            cand_surfs.add(surf)

    need_ac = cand_surfs - unigram.keys()

    # Sample reference words from unigram.tsv across (length_bucket, char_class)
    # Only include clean words without control chars/tabs
    buckets = collections.defaultdict(list)
    for w, cnt in unigram.items():
        if not w or len(w) > 24 or "\t" in w or "\n" in w or "\r" in w:
            continue
        if cnt < 5:
            continue
        lb = min(len(w), 8)
        cc = char_class(w)
        buckets[(lb, cc)].append((w, cnt))

    rng = random.Random(42)
    ref_map = {}
    for key, items in sorted(buckets.items()):
        if len(items) > ELIGIBLE_REF_MAX_PER_BUCKET:
            # Stratified-ish sample by sorting and taking uniform stride + random
            items.sort(key=lambda x: x[1], reverse=True)
            top_half = items[: ELIGIBLE_REF_MAX_PER_BUCKET // 2]
            rest = rng.sample(items[ELIGIBLE_REF_MAX_PER_BUCKET // 2 :], ELIGIBLE_REF_MAX_PER_BUCKET - len(top_half))
            chosen = top_half + rest
        else:
            chosen = items
        for w, cnt in chosen:
            if w not in need_ac:
                ref_map[w] = cnt

    all_rows = []
    for s in need_ac:
        all_rows.append((s, 0, 0))
    for s, cnt in ref_map.items():
        all_rows.append((s, 1, cnt))

    # Sort lexicographically by UTF-8 / codepoint order for stack-based trie construction
    all_rows.sort(key=lambda x: x[0])

    with open(out_patterns, "w", encoding="utf-8", newline="\n") as f:
        for s, is_ref, ucnt in all_rows:
            f.write(f"{s}\t{is_ref}\t{ucnt}\n")

    print(f"Wrote {OUT_PATTERNS}: total={len(all_rows)} (new={len(need_ac)}, ref={len(ref_map)})")


if __name__ == "__main__":
    main()
