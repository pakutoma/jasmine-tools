#!/usr/bin/env python3
"""Anthy corpus.1.txt (Public Domain) を取得し、評価用の items JSONL を生成する。

出力形式 (1 行 1 JSON):
  {"id": "anthy_corpus1-0", "left": "", "reading": "...", "expected": ["..."]}
"""

from __future__ import annotations

import argparse
import json
import pathlib
import urllib.request

DEFAULT_URLS = [
    "https://raw.githubusercontent.com/netsphere-labs/anthy/master/corpus/corpus.1.txt",
    "https://salsa.debian.org/debian/anthy/-/raw/master/corpus/corpus.1.txt",
]


def fetch_raw(raw_path: pathlib.Path) -> str:
    if raw_path.is_file():
        return raw_path.read_text(encoding="utf-8")
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for url in DEFAULT_URLS:
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                data = resp.read()
            raw_path.write_bytes(data)
            return data.decode("utf-8")
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download corpus.1.txt: {last_err}")


def parse_corpus1(text: str) -> list[dict]:
    items = []
    idx = 0
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("| |")
        if len(parts) != 2:
            raise ValueError(f"Unexpected line format at {idx}: {line!r}")
        reading = parts[0].lstrip("|").replace("|", "")
        surface = parts[1].rstrip("|").replace("|", "")
        if not reading or not surface:
            raise ValueError(f"Empty reading or surface at {idx}: {line!r}")
        items.append({
            "id": f"anthy_corpus1-{idx}",
            "left": "",
            "reading": reading,
            "expected": [surface],
        })
        idx += 1
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="corpus.1.txt の保存・読込先")
    ap.add_argument("--out", required=True, help="出力 JSONL のパス")
    args = ap.parse_args()

    raw_text = fetch_raw(pathlib.Path(args.raw))
    items = parse_corpus1(raw_text)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Wrote {len(items)} items to {out_path}")


if __name__ == "__main__":
    main()
