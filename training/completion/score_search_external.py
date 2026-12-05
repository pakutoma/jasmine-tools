"""Score all frozen policies against the original public endpoint and Mozc rank assertions."""
import argparse
import json
import subprocess
from contextlib import ExitStack
from itertools import islice
from pathlib import Path

from provenance import digest
from search_round import save
from suggest import Ranker


def score(args):
    manifest=args.bundle/"comparison.json"
    spec=json.loads(manifest.read_text())
    args.out.mkdir(parents=True,exist_ok=True)
    models={name:Ranker(args.bundle,name) for name in spec["policies"]}
    if any(m.model is not None and "base_decision_margin" in m.model.feature_name() for m in models.values()) and not args.traced:
        raise ValueError("the frozen model needs pools with the base decision trace")
    counts=dict(items=0,prefixes=0)
    expected_trace=False
    with ExitStack() as stack:
        src=stack.enter_context(args.pool.open(encoding="utf-8"))
        outs={key:stack.enter_context((args.out/(key+".partial")).open("w",encoding="utf-8")) for key in models}
        while items:=list(map(json.loads,islice(src,96))):
            counts["items"]+=len(items)
            counts["prefixes"]+=sum(len(x["steps"]) for x in items)
            if args.traced and not expected_trace:
                expected_trace=any("baseDecisionMargin" in c for t in items for step in t["steps"] for c in step["candidates"])
            ordered={k:list(r.batch(items)) for k,r in models.items()}
            for i,t in enumerate(items):
                pool=set(ordered["B"][i][1])
                for k,entries in ordered.items():
                    sid,values=entries[i]
                    if (sid!=t["id"] or len(set(values))!=len(values) or
                            (not set(values)<=pool if k=="A" else set(values)!=pool)):
                        raise ValueError(f"unpaired candidates for {k}/{sid}")
                    print(json.dumps(dict(id=sid,candidates=values),ensure_ascii=False),file=outs[k])
    if args.traced and not expected_trace: raise ValueError("no traced base decisions in pool")
    results={}
    for k in models:
        rank=args.out/f"rank-{k}.jsonl"
        (args.out/(k+".partial")).replace(rank)
        raw=subprocess.check_output([str(args.binary),"score-completions","-assertions",str(args.assertions),"-ranked",str(rank)])
        results[k]=json.loads(raw)
        save(args.out/f"score-{k}.json",results[k])
    save(args.out/"summary.json",dict(counts=counts,methods=results,assertions_sha256=digest(args.assertions),
                                      pool_sha256=digest(args.pool),policies_sha256=digest(manifest)))
    print(f"external endpoints {counts} methods={len(models)}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("pool","bundle","binary","assertions","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--traced",action="store_true")
    score(p.parse_args())
