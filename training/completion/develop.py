"""Fit the rule, train A2000 models, and choose operating points using dev only."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

from evaluate import Replay, sweep_rules
from ranking import Rule, names, indices

ROOT=Path(__file__).resolve().parent
PROTOCOL=json.loads((ROOT/"protocol.json").read_text())


def dump(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=1),encoding="utf-8")


def gates(row,a,b=None):
    p=PROTOCOL
    return (row["push"]<=p["max_conditional_exact_displacement"] and
            row["top1"]>=a["top1"]-p["max_endpoint_top1_loss"] and
            row["top3"]>=a["top3"]-p["max_endpoint_top3_loss"] and
            (b is None or row["push"]<=b["push"]+p["max_extra_displacement_vs_b"]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",required=True,type=Path)
    p.add_argument("--dev",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--existing-rule-grid",type=Path)
    p.add_argument("--leaves",nargs="+",type=int,default=[15])
    p.add_argument("--trees",type=int,default=100)
    p.add_argument("--variants",nargs="+",default=["C","D0","D1"])
    p.add_argument("--device",choices=["gpu","cpu"],default="gpu")
    p.add_argument("--require-gpu-substring",default="",help="optional substring required in each training log")
    args=p.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    default=Replay(args.dev)
    a_scores=-np.nan_to_num(default.x[:,0],nan=np.inf)
    a=default.metrics(default.rank(a_scores)[0])
    grid=json.loads(args.existing_rule_grid.read_text()) if args.existing_rule_grid else sweep_rules(default)
    b=min((r for r in grid if gates(r,a)),key=lambda r:(r["ops100"],r["push"],-r["top1"],r["reserve"]))
    dump(out/"anchor.json",b["rule"])
    dump(out/"B-grid.json",grid)
    print("A",a,"B",b,flush=True)
    del default
    replay=Replay(args.dev,Rule(**b["rule"]))
    pool=out/"models"
    pool.mkdir(exist_ok=True)
    rows=[]
    for v in args.variants:
        for leaves in args.leaves:
            for weight in PROTOCOL["endpoint_weights"]:
                tag=f"{v}-e{weight}-l{leaves}-t{args.trees}-s17"
                mp=pool/(tag+".txt")
                log=pool/(tag+".log")
                if not mp.exists():
                    with log.open("w",encoding="utf-8") as stream:
                        cmd=[sys.executable,str(ROOT/"train.py"),"--input",str(args.train),"--out",str(pool),
                             "--variant",v,"--anchor",str(out/"anchor.json"),"--lambda-end",str(weight),
                             "--leaves",str(leaves),"--trees",str(args.trees),"--device",args.device]
                        subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=True)
                if args.require_gpu_substring and args.require_gpu_substring not in log.read_text(encoding="utf-8"):
                    raise RuntimeError(f"missing expected GPU confirmation ({args.require_gpu_substring}) for {mp}")
                model=lgb.Booster(model_file=str(mp))
                if model.feature_name()!=names(v):
                    raise ValueError(f"unexpected features in {mp}")
                scores=model.predict(replay.x[:,indices(v)],num_threads=4)
                for bias in PROTOCOL["exact_bias"]:
                    raw,post,_=replay.orders(scores+bias*replay.x[:,4])
                    for protect,ranks in ((False,raw),(True,post)):
                        rows.append(dict(variant=v,model=mp.name,weight=weight,leaves=leaves,trees=args.trees,
                                         bias=bias,reserve=protect,**replay.metrics(ranks)))
                print(tag,"done",flush=True)
    dump(out/"model-grid.json",rows)
    selected={}
    for v in args.variants:
        permitted=[r for r in rows if r["variant"]==v and gates(r,a,b)]
        if permitted:
            selected[v]=min(permitted,key=lambda r:(r["ops100"],r["push"],-r["top1"],r["reserve"]))
    dump(out/"dev-points.json",dict(A=a,B=b,models=selected))
    print(json.dumps(selected,indent=1),flush=True)


if __name__=="__main__":
    main()
