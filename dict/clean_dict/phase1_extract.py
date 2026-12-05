# -*- coding: utf-8 -*-
"""Phase 1: Clean extraction, POS mapping, reading normalization, and priority dedup.

Priority:
  Mozc system > Sudachi(small) > Sudachi(core) > Sudachi(notcore) > NEologd

Outputs to --out-dir (or $CLEAN_DICT_DIR):
  - clean_candidates.tsv: source \t yomi \t surface \t lid \t rid \t pos_group
  - phase1_stats.json
"""
import argparse
import collections
import csv
import json
import lzma
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pos_map import map_neologd_pos, map_sudachi_pos, pos_group_of

OUT_DIR = os.environ.get("CLEAN_DICT_DIR", os.path.join(".tmp", "clean_dict"))
MOZC_SYSTEM_TSV = os.path.join(OUT_DIR, "mozc_system.tsv")
POS_TABLE_TSV = os.path.join(OUT_DIR, "pos_table.tsv")
SUDACHI_DIR = os.environ.get("SUDACHI_DIR", "")
NEOLOGD_XZ = os.environ.get("NEOLOGD_XZ", "")

MAX_SURF_LEN = 24
MAX_YOMI_LEN = 32
MAX_SPLIT_PARTS = 8

UESC_RE = re.compile(r"\\u([0-9a-fA-F]{4})")
ELONGATED_RE = re.compile(r"ー{3,}")
SMALL_HIRA_HEAD = set("ぁぃぅぇぉゃゅょっゎー")


def unesc(s: str) -> str:
    if "\\" not in s:
        return s
    return UESC_RE.sub(lambda m: chr(int(m.group(1), 16)), s)


def normalize_yomi(raw_reading: str) -> str | None:
    """Normalize Katakana reading to Mozc hiragana reading, or return None if invalid."""
    if not raw_reading:
        return None
    s = unesc(raw_reading).replace("・", "")
    if not s or len(s) > MAX_YOMI_LEN:
        return None
    if s[0] in SMALL_HIRA_HEAD or s[0] in "ァィゥェォャュョッヮ":
        return None
    if ELONGATED_RE.search(s):
        return None
    out = []
    for ch in s:
        o = ord(ch)
        if 0x30A1 <= o <= 0x30F4:  # ァ..ヴ -> ぁ..ゔ
            out.append(chr(o - 0x60))
        elif ch == "ー":
            out.append(ch)
        else:
            return None
    return "".join(out)


def is_pure_hiragana(s: str) -> bool:
    return all(0x3041 <= ord(c) <= 0x3096 or c == "ー" for c in s)


def is_valid_surface(surf: str) -> bool:
    if not surf or len(surf) > MAX_SURF_LEN:
        return False
    if surf != surf.strip():
        return False
    if is_pure_hiragana(surf):
        return False
    if surf.startswith("#") or surf.startswith(".") or "://" in surf or surf.startswith("http") or surf.startswith("www."):
        return False
    if ELONGATED_RE.search(surf):
        return False
    has_non_punct = False
    for ch in surf:
        o = ord(ch)
        if o < 0x20 or (0x7F <= o <= 0x9F) or o == 0xFFFD:
            return False
        if 0x3033 <= o <= 0x3035:  # 〳〴〵
            return False
        if 0xE000 <= o <= 0xF8FF:  # PUA
            return False
        if ch.isalnum() or o >= 0x3040:
            has_non_punct = True
    if not has_non_punct:
        return False
    # Reject pure ASCII digits/punctuation
    if all(ord(c) < 0x80 and not c.isalpha() for c in surf):
        return False
    return True


def load_pos_table() -> set[tuple[int, int]]:
    pairs = set()
    with open(POS_TABLE_TSV, encoding="utf-8") as f:
        for line in f:
            _, l, r = line.rstrip("\n").split("\t")
            pairs.add((int(l), int(r)))
    return pairs


def load_mozc_system() -> set[tuple[str, str]]:
    sys_pairs = set()
    with open(MOZC_SYSTEM_TSV, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            if len(p) >= 5:
                # (surface, yomi)
                sys_pairs.add((p[1], p[0]))
    return sys_pairs


def main():
    global OUT_DIR, MOZC_SYSTEM_TSV, POS_TABLE_TSV, SUDACHI_DIR, NEOLOGD_XZ
    ap = argparse.ArgumentParser(description="Extract and deduplicate extended dictionary candidates.")
    ap.add_argument("--out-dir", default=OUT_DIR, help="Directory with mozc_system.tsv/pos_table.tsv and outputs")
    ap.add_argument("--sudachi-dir", default=SUDACHI_DIR, help="Directory containing SudachiDict small/core/notcore CSVs")
    ap.add_argument("--neologd-xz", default=None, help="Path to mecab-user-dict-seed.*.csv.xz (default: $NEOLOGD_XZ or <out-dir>/neologd/...)")
    args = ap.parse_args()

    OUT_DIR = args.out_dir
    MOZC_SYSTEM_TSV = os.path.join(OUT_DIR, "mozc_system.tsv")
    POS_TABLE_TSV = os.path.join(OUT_DIR, "pos_table.tsv")
    SUDACHI_DIR = args.sudachi_dir
    NEOLOGD_XZ = args.neologd_xz or os.environ.get("NEOLOGD_XZ") or os.path.join(OUT_DIR, "neologd", "mecab-user-dict-seed.20200910.csv.xz")
    if not SUDACHI_DIR:
        ap.error("--sudachi-dir (or SUDACHI_DIR env var) is required")

    valid_pos = load_pos_table()
    sys_pairs = load_mozc_system()
    print(f"Loaded mozc_system (surf, yomi) pairs: {len(sys_pairs)}", flush=True)

    # seen_sy tracks (surface, yomi) already claimed by higher-priority source
    seen_sy: set[tuple[str, str]] = set(sys_pairs)
    stats = collections.OrderedDict()

    out_path = os.path.join(OUT_DIR, "clean_candidates.tsv")
    with open(out_path, "w", encoding="utf-8", newline="\n") as out_f:
        def process_sudachi(source_name: str, filename: str):
            path = os.path.join(SUDACHI_DIR, filename)
            c = collections.Counter()
            kept_rows = []
            seen_in_source = set()  # (surf, yomi, pid)
            claimed_sy = set()

            with open(path, encoding="utf-8", newline="") as f:
                r = csv.reader(f)
                next(r)  # header
                for row in r:
                    c["total"] += 1
                    if row[1] == "-1" or row[2] == "-1":
                        c["drop_neg_id"] += 1
                        continue
                    sa = row[14]
                    if sa and sa != "*" and sa.count("/") + 1 > MAX_SPLIT_PARTS:
                        c["drop_split_too_long"] += 1
                        continue
                    surf = unesc(row[4] if row[4] else row[0])
                    if not is_valid_surface(surf):
                        c["drop_bad_surface"] += 1
                        continue
                    yomi = normalize_yomi(row[11])
                    if yomi is None:
                        c["drop_bad_yomi"] += 1
                        continue
                    pid = map_sudachi_pos(row[5], row[6], row[7], row[8], row[9], row[10], surf)
                    if pid is None:
                        c["drop_excluded_pos"] += 1
                        continue
                    # Drop okurigana-omitted verbs/adjectives (e.g. 申し込, 受, 含, 試, あお白)
                    if (577 <= pid <= 856 or 2391 <= pid <= 2472) and 0x4E00 <= ord(surf[-1]) <= 0x9FFF:
                        c["drop_okurigana_omitted"] += 1
                        continue
                    assert (pid, pid) in valid_pos, f"Missing ({pid}, {pid}) in pos_table.dat"
                    sy = (surf, yomi)
                    if sy in seen_sy:
                        c["drop_higher_priority_dup"] += 1
                        continue
                    key3 = (surf, yomi, pid)
                    if key3 in seen_in_source:
                        c["drop_self_dup"] += 1
                        continue
                    seen_in_source.add(key3)
                    claimed_sy.add(sy)
                    pg = pos_group_of(pid)
                    c[f"kept_{pg}"] += 1
                    kept_rows.append(f"{source_name}\t{yomi}\t{surf}\t{pid}\t{pid}\t{pg}\n")

            seen_sy.update(claimed_sy)
            for line in kept_rows:
                out_f.write(line)
            c["kept_total"] = len(kept_rows)
            stats[source_name] = dict(c)
            print(f"[{source_name}] total={c['total']} kept={c['kept_total']} drop_dup={c['drop_higher_priority_dup']} drop_pos={c['drop_excluded_pos']} drop_yomi={c['drop_bad_yomi']} drop_surf={c['drop_bad_surface']}", flush=True)

        process_sudachi("sudachi_small", "small_lex.csv")
        process_sudachi("sudachi_core", "core_lex.csv")
        process_sudachi("sudachi_notcore", "notcore_lex.csv")

        # Process NEologd
        c = collections.Counter()
        seen_in_source = set()
        kept_cnt = 0
        with lzma.open(NEOLOGD_XZ, "rt", encoding="utf-8", newline="") as f:
            r = csv.reader(f)
            for row in r:
                c["total"] += 1
                if row[11] == "カオモジ" or row[4] == "記号":
                    c["drop_excluded_pos"] += 1
                    continue
                surf = row[0]
                if not is_valid_surface(surf):
                    c["drop_bad_surface"] += 1
                    continue
                yomi = normalize_yomi(row[11])
                if yomi is None:
                    c["drop_bad_yomi"] += 1
                    continue
                pid = map_neologd_pos(row[4], row[5], row[6], row[7])
                if pid is None:
                    c["drop_excluded_pos"] += 1
                    continue
                assert (pid, pid) in valid_pos, f"Missing ({pid}, {pid}) in pos_table.dat"
                sy = (surf, yomi)
                if sy in seen_sy:
                    c["drop_higher_priority_dup"] += 1
                    continue
                key3 = (surf, yomi, pid)
                if key3 in seen_in_source:
                    c["drop_self_dup"] += 1
                    continue
                seen_in_source.add(key3)
                pg = pos_group_of(pid)
                c[f"kept_{pg}"] += 1
                kept_cnt += 1
                out_f.write(f"neologd\t{yomi}\t{surf}\t{pid}\t{pid}\t{pg}\n")
        c["kept_total"] = kept_cnt
        stats["neologd"] = dict(c)
        print(f"[neologd] total={c['total']} kept={c['kept_total']} drop_dup={c['drop_higher_priority_dup']} drop_pos={c['drop_excluded_pos']} drop_yomi={c['drop_bad_yomi']} drop_surf={c['drop_bad_surface']}", flush=True)

    stats_path = os.path.join(OUT_DIR, "phase1_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print("Wrote", out_path, "and", stats_path, flush=True)


if __name__ == "__main__":
    main()
