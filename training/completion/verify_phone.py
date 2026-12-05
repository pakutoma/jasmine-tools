"""Check every displayed rank against the phone implementation on the same real prefix groups."""
import argparse
import json
from itertools import groupby, zip_longest
from pathlib import Path

import numpy as np

from ranking import indices,reserve_exact
from suggest import Ranker


def comparison_parity(path,targets,native):
    from compare_policies import Policies
    from evaluate import Replay
    from ranking import Rule, observed_candidates
    from report import candidate_orders
    policies=Policies(path)
    count=0
    for words,group in groupby(targets,lambda t:t["kind"]=="word"):
        items=list(group)
        cache={}
        pools=[observed_candidates(step,3) for t in items for step in t["steps"]]
        for key,spec in policies.spec["policies"].items():
            rule=Rule(**spec["rule"])
            if rule not in cache:
                cache[rule]=Replay(items,rule,cohort="word" if words else "natural",extended=True)
            data=cache[rule]
            scores=policies.score(key,data)
            _,_,need=data.orders(scores)
            for i,(pool,orders) in enumerate(zip(pools,candidate_orders(data,scores,need),strict=True)):
                expected=[pool[idx]["surface"] for idx in orders[int(spec["reserve"])]]
                if expected!=native[count+i][key]:
                    raise ValueError(f"{key} group {count+i}: expected {expected}, got {native[count+i][key]}")
        count+=len(pools)
    if len(native)!=count: raise ValueError("different number of evaluated keystrokes")
    print(f"{len(policies.spec['policies'])} methods, {count} groups, all displayed ranks matched")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("pool","config","native"):
        p.add_argument("--"+arg,required=True,type=Path)
    p.add_argument("--peer",type=Path,help="independent live or other-device order file for the same frames")
    a=p.parse_args()
    targets=[json.loads(s) for s in a.pool.open(encoding="utf-8")]
    native=[json.loads(s) for s in a.native.open(encoding="utf-8")]
    if a.peer:
        with a.peer.open(encoding="utf-8") as f:
            for i,(lhs,rhs) in enumerate(zip_longest(native,map(json.loads,f))):
                if lhs!=rhs: raise ValueError(f"device or inference-path candidate order differs at keystroke {i}")
    if (a.config/"comparison.json").exists():
        comparison_parity(a.config/"comparison.json",targets,native)
        return
    for variant in ("B","C","D0","D1"):
        r=Ranker(a.config,variant)
        data=[]
        for t in targets:
            r.state.reset()
            for step in t["steps"]:
                pool,rows=r.state.step(t["left"],step)
                data.append((pool,rows,len(step["input"])))
        x=np.asarray([row for _,rows,_ in data for row in rows],np.float32)
        if r.model:
            scores=r.model.predict(x[:,indices(variant)],num_threads=4)+r.bias*x[:,4]
        offset=0
        failures=0
        for i,(case,ref) in enumerate(zip_longest(data,native)):
            pool,rows,n=case
            if r.model:
                order=list(np.argsort(-scores[offset:offset+len(pool)],kind="stable"))
            else: order=sorted(range(len(pool)),key=lambda j:-r.rule.score(pool[j],n))
            offset+=len(pool)
            if r.protect: order=reserve_exact(order,pool,n)
            expected=[pool[k]["surface"] for k in order]
            if expected!=ref[variant]:
                failures+=1
                if failures<=2: print(variant,i,"order mismatch",flush=True)
        print(variant,len(data),"groups mismatched",failures,flush=True)
        if failures: raise SystemExit(1)


if __name__=="__main__":
    main()
