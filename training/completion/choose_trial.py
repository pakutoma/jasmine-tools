"""Choose a dev setting under a common exact-displacement cap and a shared bias across seeds."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from linear_rule import LIMITS
from search_replay import priority
from search_round import save


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def mean_panel(rows):
    result=dict(bias=rows[0]["bias"],reserve=rows[0]["reserve"])
    for panel in ("word","multi","names"):
        if panel not in rows[0]:
            continue
        result[panel]={}
        for key in rows[0][panel]:
            values=[r[panel][key] for r in rows]
            result[panel][key]=None if values[0] is None else float(np.mean(values))
    return result


def common_point(records, baseline, reference, limit):
    keyed=[{(r["bias"],r["reserve"]):r for r in record["grid"]} for record in records]
    if any(grid.keys()!=keyed[0].keys() for grid in keyed):
        raise ValueError("different bias/reserve grids across seeds")
    choices=[]
    for key in keyed[0]:
        points=[grid[key] for grid in keyed]
        mean=mean_panel(points)
        q=priority(mean,baseline,reference,limit)
        worst_violation=max(priority(point,baseline,reference,limit)[0] for point in points)
        choices.append((max(q[0],worst_violation),q[1:],mean))
    return min(choices,key=lambda item:item[:2])


def select(args):
    linear=read(args.linear)
    groups=defaultdict(dict)
    base=None
    for root in args.round:
        local=read(root/"baselines.json")
        if base is not None and local!=base:
            raise ValueError("incompatible development baselines")
        base=local
        for output in root.glob("*/development.json"):
            spec=read(output.parent/"spec.json")
            if spec["seed"] in args.seeds and (not args.only or spec["tag"] in args.only):
                groups[(str(root.resolve()),spec["tag"])][spec["seed"]]=output.parent
    grid=[]
    for (directory,tag),models in groups.items():
        if set(models)!=set(args.seeds):
            continue
        ordered=[models[seed] for seed in args.seeds]
        records=[read(m/"development.json") for m in ordered]
        points={}
        for limit in LIMITS:
            excess,cost,mean=common_point(records,base[str(limit)]["B+"],linear["A"],limit)
            points[str(limit)]=dict(excess=excess,quality_cost=cost,mean=mean)
        grid.append(dict(tag=tag,directory=directory,models=[str(m) for m in ordered],points=points,
                         mean_trees=float(np.mean([read(m/"fit"/"fit.json")["trees"] for m in ordered]))))
    if not grid: raise ValueError("no complete requested seed sets")
    limit=str(args.cap)
    grid.sort(key=lambda entry:(entry["points"][limit]["excess"],entry["points"][limit]["quality_cost"],entry["mean_trees"]))
    winner=grid[0]
    save(args.out,dict(cap=args.cap,seeds=args.seeds,selected=winner,grid=grid))
    if args.spec_out:
        trained=Path(winner["models"][0])
        save(args.spec_out,dict(read(trained/"spec.json"),gain=read(trained/"development.json")["gain"]))
    point=winner["points"][limit]["mean"]
    print(f"{winner['tag']}({args.seeds}) word={point['word']['ops100']:.3f} push={point['word']['push']:.4%} "
          f"multi={point['multi']['ops100']:.3f} bias={point['bias']}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--round",type=Path,nargs="+",required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[17])
    p.add_argument("--only",nargs="+",help="limit selection to named trial configurations")
    p.add_argument("--cap",type=float,choices=LIMITS,default=.0015)
    p.add_argument("--linear",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--spec-out",type=Path)
    select(p.parse_args())
