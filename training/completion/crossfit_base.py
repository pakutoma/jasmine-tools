"""Fit the existing converter feature schema out of fold by FineWeb document."""
import argparse
import itertools
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare import rows
from provenance import digest
from kkc_natreg_sentences import h


def doc_id(sid):
    return sid.rsplit(":", 1)[0]


def fold_for(document, folds):
    return h("completion:converter-oof:v2", document) % folds


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)


def plan(args):
    args.out.mkdir(parents=True, exist_ok=False)
    seen_docs = set()
    manifest = {}
    for split, source, limit in (("train", args.train, args.train_sentences), ("dev", args.dev, args.dev_sentences)):
        counts = Counter()
        documents = set()
        handles = {}
        all_docs = set()
        try:
            for doc, group in itertools.groupby(rows(source), lambda t: doc_id(t["id"])):
                if doc in all_docs or doc in seen_docs:
                    raise ValueError(f"duplicate or interleaved document {doc}")
                all_docs.add(doc)
                if sum(counts.values()) >= limit:
                    continue
                # prepare.py already puts entire documents in a deterministic hash order.
                key = f"train-fold{fold_for(doc, args.folds)}" if split == "train" else "dev"
                if key not in handles:
                    handles[key] = (args.out / (key + ".jsonl")).open("x", encoding="utf-8", newline="\n")
                documents.add(doc)
                for row in group:
                    print(json.dumps(row, ensure_ascii=False), file=handles[key])
                    counts[key] += 1
        finally:
            for stream in handles.values():
                stream.close()
        manifest[split] = dict(source_sha256=digest(source), input_documents=len(all_docs),
                               selected_documents=len(documents), sentences=dict(counts),
                               shard_sha256={k:digest(args.out/(k+".jsonl")) for k in counts})
        seen_docs.update(all_docs)
    write_json(args.out/"partition.json", dict(folds=args.folds, populations=manifest))


def fit(args):
    started = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    template = lgb.Booster(model_file=str(args.template))
    names = template.feature_name()
    region_docs = {r["region"]:doc_id(r["id"]) for r in rows(args.regions)}
    source_docs = {doc_id(r["id"]) for r in rows(args.source)}
    dev_docs = {doc_id(r["id"]) for r in rows(args.dev)}
    if source_docs & dev_docs or not set(region_docs.values()) <= source_docs:
        raise ValueError("base training regions cross the development document boundary")
    parts = sorted(args.features.glob("feat_oof_*.npz"), key=lambda x:int(x.stem.rsplit("_",1)[1]))
    if not parts:
        raise ValueError("no converter training feature parts")
    groups, labels, document_ids = [], [], []
    path = args.out/"training.f32"
    with path.open("xb") as buffer:
        for part in parts:
            with np.load(part) as p:
                cols = p["names"].tolist()
                selected = [cols.index(n) for n in names]
                g, y = p["groups"], p["y"]
                x = p["X"][:,selected]
                documents = [region_docs[r] for r in p["region"]]
                if len(documents) != len(g) or g.sum() != len(y) or len(y) != len(x):
                    raise ValueError(f"invalid converter training groups in {part}")
                np.ascontiguousarray(x, dtype=np.float32).tofile(buffer)
                groups.extend(g)
                labels.append(y)
                document_ids.extend(documents)
    sizes = np.asarray(groups, dtype=np.int32)
    y = np.concatenate(labels)
    document_names, document_index = np.unique(document_ids, return_inverse=True)
    doc_folds = np.asarray([fold_for(doc,args.folds) for doc in document_names])
    assignments = doc_folds[document_index]
    x = np.memmap(path, dtype=np.float32, mode="r", shape=(len(y), len(names)))
    release = template.params
    # Preserve the deployed converter's tree/leaf settings. Run histogram construction on OpenCL.
    keys = ("learning_rate", "num_leaves", "max_depth", "min_data_in_leaf", "feature_fraction",
            "bagging_fraction", "bagging_freq", "lambda_l1", "lambda_l2", "max_bin",
            "lambdarank_truncation_level", "lambdarank_norm", "seed")
    params = {k:release[k] for k in keys}
    params.update(objective="lambdarank", device_type=args.device, num_threads=6, verbosity=1)
    trees = template.num_trees()
    spec = dict(source=digest(args.source), dev=digest(args.dev), template=digest(args.template),
                regions=digest(args.regions), documents=len(document_names), groups=len(sizes), rows=len(y),
                features=names, folds=args.folds, trees=trees, params=params,
                prepare_s=time.perf_counter()-started)
    print(f"matrix rows={len(y)} groups={len(sizes)} docs={len(document_names)} columns={len(names)}",flush=True)
    write_json(args.out/"matrix.json",spec)
    for k in (args.only_fold if args.only_fold is not None else [*range(args.folds), -1]):
        if k < -1 or k >= args.folds:
            raise ValueError(f"invalid fold {k}")
        tag = "dev" if k == -1 else f"train-fold{k}"
        fit_docs = document_names[doc_folds != k].tolist()
        fit_groups = assignments != k
        mask = np.repeat(fit_groups, sizes)
        if (k >= 0 and any(fold_for(d,args.folds)==k for d in fit_docs)) or set(fit_docs) & dev_docs:
            raise ValueError(f"converter fit leaks into {tag}")
        path = args.out/(tag+".txt")
        if path.exists():
            raise FileExistsError(path)
        start = time.perf_counter()
        dataset = lgb.Dataset(x[mask], label=y[mask], group=sizes[fit_groups], feature_name=names)
        model = lgb.train(params,dataset,num_boost_round=trees)
        model.save_model(str(path))
        seconds = time.perf_counter()-start
        write_json(args.out/(tag+".json"),dict(documents=fit_docs, rows=int(mask.sum()), groups=int(fit_groups.sum()),
                                               model_sha256=digest(path), trees=model.num_trees(), elapsed_s=seconds))
        print(f"{tag} rows={mask.sum()} docs={len(fit_docs)} trees={model.num_trees()} seconds={seconds:.2f}",flush=True)
        del dataset, model


def pack_fingerprint(pack_dir):
    manifest = pack_dir / "SHA256SUMS.txt"
    members = {}
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            expected, member = line.split(maxsplit=1)
            path = (pack_dir / member).resolve()
            if not path.is_relative_to(pack_dir.resolve()) or not path.is_file():
                raise ValueError(f"invalid pack manifest member: {member}")
            actual = digest(path)
            if actual.lower() != expected.lower():
                raise ValueError(f"pack hash mismatch for {member}")
            members[member] = actual
        if not members:
            raise ValueError(f"empty pack manifest: {manifest}")
        return members
    for path in sorted(p for p in pack_dir.rglob("*") if p.is_file()):
        rel = path.relative_to(pack_dir).as_posix()
        members[rel] = digest(path)
    if not members:
        raise ValueError(f"empty statistics pack directory: {pack_dir}")
    return members


def replay(args):
    key = args.shard
    partition = json.loads((args.partition/"partition.json").read_text())
    split = "dev" if key == "dev" else "train"
    source = args.partition/(key+".jsonl")
    if digest(source) != partition["populations"][split]["shard_sha256"][key]:
        raise ValueError(f"input shard changed: {key}")
    spec = json.loads((args.models/"matrix.json").read_text())
    if (spec["source"] != partition["populations"]["train"]["source_sha256"]
            or spec["dev"] != partition["populations"]["dev"]["source_sha256"] or spec["folds"] != partition["folds"]):
        raise ValueError("OOF base model fit used different source partitions")
    receipt = json.loads((args.models/(key+".json")).read_text())
    model = args.models/(key+".txt")
    docs = {doc_id(row["id"]) for row in rows(source)}
    if docs.intersection(receipt["documents"]) or digest(model) != receipt["model_sha256"]:
        raise ValueError(f"unsafe base model for {key}")
    if split == "train" and {f"train-fold{fold_for(doc, spec['folds'])}" for doc in docs} != {key}:
        raise ValueError("document assigned to the wrong OOF model")
    tag = key + ("-names" if args.name_probes else "")
    lattice = args.partition/(tag+"-lattice.jsonl")
    out = args.partition/(tag+"-pool.jsonl")
    output_receipt = args.partition/(tag+"-pool.json")
    conn_meta = args.connection.with_suffix(".json")
    if not conn_meta.is_file():
        raise FileNotFoundError(conn_meta)
    if args.backend == "go":
        if not args.binary:
            raise ValueError("go replay backend requires --binary")
        backend_receipt = dict(backend="go", binary_sha256=digest(args.binary))
    else:
        if not args.phone or not args.jar:
            raise ValueError("java replay backend requires --phone and --jar")
        jar_actual = digest(args.jar) if args.jar.is_file() else None
        if args.jar_sha256:
            if jar_actual is None:
                raise FileNotFoundError(args.jar)
            if jar_actual.lower() != args.jar_sha256.lower():
                raise ValueError("converter jar digest differs from --jar-sha256")
        backend_receipt = dict(backend="java", converter_jar_sha256=jar_actual)
    hashes = dict(
        source=digest(source),
        model=receipt["model_sha256"],
        lattice=digest(lattice),
        connection=digest(args.connection),
        connection_meta=digest(conn_meta),
        pack=pack_fingerprint(args.pack),
        **backend_receipt,
    )
    if out.exists() and output_receipt.exists():
        previous = json.loads(output_receipt.read_text())
        if previous.get("pool") != digest(out) or any(previous.get(k)!=v for k,v in hashes.items()):
            raise ValueError(f"previous {tag} pool has different inputs")
        print(f"Reusing verified {tag} pool",flush=True)
        return
    started = time.perf_counter()
    if args.backend == "go":
        command = [str(args.binary), "completion-candidates", "-packed-dir", str(args.pack),
                   "-model", str(model), "-conn", str(args.connection),
                   "-in", str(lattice), "-out", str(out), "-confidence"]
    else:
        tool = Path(__file__).with_name("candidates.ps1")
        command = ["pwsh","-NoProfile","-File",str(tool),"-JasmineRoot",str(args.phone),"-Pack",str(args.pack),
                   "-Connection",str(args.connection),"-ConverterJar",str(args.jar),"-Model",str(model),
                   "-Lattices",str(lattice),"-Out",str(out),"-Confidence"]
        if args.jar_sha256:
            command.extend(["-ConverterJarSHA256",args.jar_sha256])
    if out.exists():
        raise FileExistsError(out)
    with (args.partition/(tag+"-pool.log")).open("w",encoding="utf-8") as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    if args.backend == "java":
        hashes["converter_jar_sha256"] = digest(args.jar)
    seconds = time.perf_counter()-started
    write_json(output_receipt,dict(**hashes, pool=digest(out),
               fit_documents=len(receipt["documents"]), prediction_documents=len(docs),
               overlapping_documents=0, seconds=seconds))
    print(f"{key} OOF pool generated in {seconds:.2f}s",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest="action",required=True)
    setup=commands.add_parser("plan")
    setup.add_argument("--train", type=Path, required=True)
    setup.add_argument("--train-sentences", type=int, default=15000)
    setup.add_argument("--dev-sentences", type=int, default=2400)
    trainer=commands.add_parser("fit")
    for name in ("source","template","features","regions"):
        trainer.add_argument("--"+name,type=Path,required=True)
    trainer.add_argument("--only-fold", type=int, nargs="+")
    trainer.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    scorer=commands.add_parser("replay")
    scorer.add_argument("--shard",required=True)
    scorer.add_argument("--backend", choices=["go", "java"], default="go")
    scorer.add_argument("--binary", type=Path, help="path to jasmine-conversion executable (required for --backend go)")
    scorer.add_argument("--phone", type=Path, help="optional Jasmine repository root (required for --backend java)")
    scorer.add_argument("--jar", type=Path, help="optional compiled converter jar (required for --backend java)")
    scorer.add_argument("--jar-sha256",help="reuse the original compiled converter identified by its recorded digest")
    scorer.add_argument("--name-probes",action="store_true")
    for name in ("partition","models","pack","connection"):
        scorer.add_argument("--"+name,type=Path,required=True)
    for sub in (setup,trainer):
        sub.add_argument("--dev",type=Path,required=True)
        sub.add_argument("--out",type=Path,required=True)
        sub.add_argument("--folds",type=int,default=3)
    args=p.parse_args()
    if args.action != "replay" and args.folds < 2: p.error("at least two document folds are required")
    {"plan":plan, "fit":fit, "replay":replay}[args.action](args)
