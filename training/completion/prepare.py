"""Prepare document-ordered FineWeb replay sources and report their provenance."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from jasmine_conversion_sources import normalize
from kkc_natreg_sentences import EVAL_RATE, h


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            yield json.loads(line)


def unique(path, field):
    result = {}
    for row in rows(path):
        key = row["id"]
        if key in result:
            raise ValueError(f"duplicate {key} in {path}")
        result[key] = row[field]
    return result


def doc_number(sid):
    family, shard, doc, sentence = sid.split(":")
    if family != "natreg":
        raise ValueError(f"unexpected source {sid}")
    return shard, int(doc), int(sentence)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--sources", type=Path, help="original natreg source JSONL")
    src.add_argument("--raw", type=Path, help="archived id/raw JSONL")
    p.add_argument("--readings", nargs="+", type=Path)
    p.add_argument("--require-all-ids",action="store_true",help="reject incomplete inference jobs, while counting explicit empty outputs")
    p.add_argument("--partition", choices=["train", "dev", "final"], required=True)
    p.add_argument("--stats-exclusions", type=Path, required=True)
    p.add_argument("--base-training-source", type=Path,
                   help="complete archived id/raw source used for the converter's train/valid split; "
                        "exclude entire documents with a sentence in its training partition")
    p.add_argument("--limit-docs", type=int)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    paths = [args.sources or args.raw, args.stats_exclusions]
    if args.sources:
        raw = unique(args.sources, "raw")
        kana = unique(args.sources, "kana")
        norms = unique(args.sources, "norm")
    else:
        if not args.readings:
            p.error("--raw requires --readings")
        paths += args.readings
        raw = unique(args.raw, "raw")
        norms = {}
        kana = {}
        for path in args.readings:
            part = unique(path, "output")
            if kana.keys() & part.keys():
                raise ValueError("reading shards overlap")
            kana.update(part)
        if kana.keys() - raw.keys():
            raise ValueError("unknown sentence in readings")
        if args.require_all_ids and raw.keys()!=kana.keys():
            raise ValueError(f"{len(raw.keys()-kana.keys())} source IDs are still pending")
    excludes = set(args.stats_exclusions.read_text(encoding="utf-8-sig").splitlines())
    exposed = set()
    if args.base_training_source:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp_fw2_full"))
        from train_meta_v2_rerankers import is_valid_id
        base = unique(args.base_training_source, "raw")
        if len(base) != 30_000:
            raise ValueError("expected the full 30,000-sentence source used by the released converter")
        exposed = {sid.rsplit(":", 1)[0] for sid in base if not is_valid_id(sid)}
        if args.base_training_source not in paths:
            paths.append(args.base_training_source)
    by_doc = {}
    partitions = Counter()
    for sid in raw:
        shard, doc, _ = doc_number(sid)
        key = f"{shard}:{doc}"
        final = h("natreg:split", key) % EVAL_RATE == 0
        part = "final" if final else "dev" if h("completion:dev:v1", key) % 5 == 0 else "train"
        partitions[part] += 1
        if part == args.partition and sid.rsplit(":", 1)[0] not in exposed:
            by_doc.setdefault(key, []).append(sid)
    if not by_doc:
        raise ValueError(f"no source documents in requested partition {args.partition}")
    docs = sorted(by_doc, key=lambda k: (h("completion:pilot:v1", k), k))
    if args.limit_docs is not None:
        if args.limit_docs < 1:
            raise ValueError("limit-docs must be positive")
        docs = docs[:args.limit_docs]
    selected = [sid for doc in docs for sid in sorted(by_doc[doc], key=doc_number)]
    manifest = dict(partition=args.partition, source_count=len(raw), source_partitions=dict(partitions),
                    excluded_base_fit_docs=len(exposed), eligible_docs_before_limit=len(by_doc),
                    selected_docs=len(docs), selected_sentences=len(selected),
                    missing_readings=sum(not kana.get(s) for s in selected),
                    listed_in_stats_exclusions=sum(s.removeprefix("natreg:") in excludes for s in selected),
                    sha256={str(f.resolve()): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        for sid in selected:
            if kn := kana.get(sid):
                norm = normalize(raw[sid], kn)
                if sid in norms and norm != norms[sid]:
                    raise ValueError(f"stored normalization differs for {sid}")
                print(json.dumps(dict(id=sid, raw=raw[sid], kana=kn, norm=norm), ensure_ascii=False), file=out)
    manifest["output_sha256"] = hashlib.sha256(args.out.read_bytes()).hexdigest()
    args.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
