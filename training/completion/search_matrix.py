"""Materialize replay features once for cost-sensitive, mixed-unit GPU ranker trials."""
import argparse
import itertools
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from evaluate import flick_cost
from extended_features import EXTRA
from prepare import h, rows
from provenance import digest
from ranking import PrefixFeatures, Rule, names
from report import selected_targets
from train import query_weights


SCHEMA = names("D1_history") + EXTRA
WEIGHTS = (1, 2, 5)


def anchor(path):
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if "anchor" in value:
        value = value["anchor"]["rule"]
    return Rule(**value)


def usable_targets(path):
    for _, values in itertools.groupby(rows(path), key=lambda t:t["id"]):
        sentence = list(values)
        yield from ((t, 2 if t.get("probe") else 0) for t in sentence if t["kind"]=="word")
        yield from ((t, 1) for t in selected_targets(iter(sentence), "multi"))


def build(args):
    args.out.mkdir(parents=True,exist_ok=False)
    rule = anchor(args.rule)
    sizes=[]; gold=[]; grades=[]; weights=[]; types=[]; inner_dev=[]
    totals=Counter()
    with (args.out/"x.f32").open("xb") as xfile:
        for path in args.input:
            if args.wait_for_pools and not path.exists():
                print(f"Waiting for atomic candidate pool {path}",flush=True)
                while not path.exists():
                    time.sleep(5)
            for t,typ in usable_targets(path):
                state=PrefixFeatures(rule,extended=True)
                reading=t["reading"]
                costs=np.cumsum([flick_cost(ch) for ch in reading])
                positions=[]
                for k,step in enumerate(t["steps"]):
                    pool,features=state.step(t["left"],step)
                    idx=next((i for i,c in enumerate(pool) if c["surface"]==t["surface"]),None)
                    if idx is None or len(pool)<2: continue
                    positions.append(k)
                    np.asarray(features,dtype=np.float32).tofile(xfile)
                    sizes.append(len(pool))
                    gold.append(idx)
                    # A visible early answer saves the remaining flick/modifier operations.
                    # Endpoint answers use grade two; endpoint/interior mass stays independently tunable.
                    grades.append(2 if k==len(reading)-1 else min(4,int(costs[-1]-costs[k])))
                hold=h("completion:inner-stop:v2",t["id"].rsplit(":",1)[0])%12==0
                types.extend([typ]*len(positions))
                inner_dev.extend([hold]*len(positions))
                weights.extend(zip(*(query_weights(positions,len(reading)-1,w) for w in WEIGHTS)))
                totals[("word","multi","names")[typ]]+=1
            print(f"read {path.name} groups={len(sizes)} targets={dict(totals)}",flush=True)
    n=int(sum(sizes))
    if not n or (args.out/"x.f32").stat().st_size!=n*len(SCHEMA)*4:
        raise ValueError("empty or inconsistent learning matrix")
    np.savez(args.out/"groups.npz",sizes=np.asarray(sizes,np.int32),gold=np.asarray(gold,np.int32),
             grade=np.asarray(grades,np.uint8),weights=np.asarray(weights,np.float32),
             types=np.asarray(types,np.uint8),inner_dev=np.asarray(inner_dev,bool))
    spec=dict(features=SCHEMA,rows=n,groups=len(sizes),targets=totals,endpoint_weights=WEIGHTS,
              source_sha256={str(p.resolve()):digest(p) for p in args.input},rule_sha256=digest(args.rule))
    (args.out/"matrix.json").write_text(json.dumps(spec,indent=2),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",nargs="+",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--rule",type=Path,required=True)
    parser.add_argument("--wait-for-pools",action="store_true", help="consume each completed OOF shard as soon as it is published")
    build(parser.parse_args())
