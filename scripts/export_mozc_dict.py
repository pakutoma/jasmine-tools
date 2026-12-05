#!/usr/bin/env python3
"""google/mozc の OSS 辞書テキスト群から、本リポジトリの学習・辞書拡張・評価で使用する
中間ファイルを生成する変換スクリプト。

入力 (google/mozc の `src/data/dictionary_oss/`):
  - dictionary00.txt .. dictionary09.txt  (yomi \t lid \t rid \t cost \t surface)
  - id.def                                (id pos_description)
  - connection_single_column.txt          (1 行目: size N, 2 行目以降: rid*N+lid 順のコスト)

出力 (--out ディレクトリ配下):
  - mozc_system.tsv   (yomi \t surface \t lid \t rid \t cost)
  - pos_table.tsv     (pos_description \t lid \t rid)
  - connection.bin    (int32 リトルエンディアン、N*N 要素)
  - connection.json   ({"size": N})

使い方:
  python scripts/export_mozc_dict.py \
    --mozc-dict-dir /path/to/mozc/src/data/dictionary_oss \
    --out /path/to/work/clean_dict
"""

from __future__ import annotations

import argparse
import array
import glob
import json
import os
import pathlib
import sys


def export_mozc_system(mozc_dir: pathlib.Path, out_path: pathlib.Path) -> int:
    dict_files = sorted(glob.glob(str(mozc_dir / "dictionary[0-9][0-9].txt")))
    if not dict_files:
        raise FileNotFoundError(f"dictionary[0-9][0-9].txt not found in {mozc_dir}")
    count = 0
    with out_path.open("w", encoding="utf-8", newline="\n") as out_f:
        for fn in dict_files:
            with open(fn, encoding="utf-8") as in_f:
                for line in in_f:
                    line = line.rstrip("\r\n")
                    if not line or line.startswith("#"):
                        continue
                    cols = line.split("\t")
                    if len(cols) < 5:
                        continue
                    yomi, lid, rid, cost, surf = cols[0], cols[1], cols[2], cols[3], cols[4]
                    out_f.write(f"{yomi}\t{surf}\t{lid}\t{rid}\t{cost}\n")
                    count += 1
    return count


def export_pos_table(mozc_dir: pathlib.Path, out_path: pathlib.Path) -> int:
    id_def = mozc_dir / "id.def"
    if not id_def.is_file():
        raise FileNotFoundError(f"id.def not found in {mozc_dir}")
    count = 0
    with id_def.open(encoding="utf-8") as in_f, out_path.open("w", encoding="utf-8", newline="\n") as out_f:
        for line in in_f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                continue
            pid, desc = int(parts[0]), parts[1]
            out_f.write(f"{desc}\t{pid}\t{pid}\n")
            count += 1
    return count


def export_connection(mozc_dir: pathlib.Path, bin_path: pathlib.Path, json_path: pathlib.Path) -> int:
    conn_txt = mozc_dir / "connection_single_column.txt"
    if not conn_txt.is_file():
        raise FileNotFoundError(f"connection_single_column.txt not found in {mozc_dir}")
    with conn_txt.open(encoding="utf-8") as f:
        header = f.readline().strip()
        size = int(header)
        vals = array.array("i")
        for line in f:
            s = line.strip()
            if not s:
                continue
            vals.append(int(s))
    expected = size * size
    if len(vals) != expected:
        raise ValueError(f"connection cost count mismatch: got {len(vals)}, expected {expected} ({size}x{size})")
    if sys.byteorder != "little":
        vals.byteswap()
    with bin_path.open("wb") as bf:
        vals.tofile(bf)
    json_path.write_text(json.dumps({"size": size}, indent=2) + "\n", encoding="utf-8")
    return size


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Mozc OSS dictionary assets for Jasmine Conversion.")
    ap.add_argument("--mozc-dict-dir", required=True, help="google/mozc の src/data/dictionary_oss ディレクトリ")
    ap.add_argument("--out", required=True, help="出力先ディレクトリ")
    args = ap.parse_args()

    mozc_dir = pathlib.Path(args.mozc_dict_dir)
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_dict = export_mozc_system(mozc_dir, out_dir / "mozc_system.tsv")
    n_pos = export_pos_table(mozc_dir, out_dir / "pos_table.tsv")
    size = export_connection(mozc_dir, out_dir / "connection.bin", out_dir / "connection.json")

    print(
        f"Exported to {out_dir}: mozc_system.tsv={n_dict:,} entries, "
        f"pos_table.tsv={n_pos:,} POS IDs, connection.bin={size}x{size}"
    )


if __name__ == "__main__":
    main()
