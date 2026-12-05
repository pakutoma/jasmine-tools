"""Train a phone completion reranker using query groups and per-commitment weights."""
import argparse
import json
import os
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from ranking import PrefixFeatures, Rule, names, indices


def query_weights(positions, end, endpoint_weight):
    """Allocate one unit per trainable target; a missing endpoint has no pairwise loss."""
    if endpoint_weight<=0: raise ValueError("endpoint weight must be positive")
    has_end=end in positions
    interior=len(positions)-int(has_end)
    if not positions: return []
    if not interior: return [1.]
    interior_mass=1/(1+endpoint_weight) if has_end else 1.
    return [1-interior_mass if k==end else interior_mass/interior for k in positions]


def training_data(path, anchor, endpoint_weight, variant):
    features, labels, groups, weights = [], [], [], []
    total_groups = total_rows = targets = 0
    cols = indices(variant)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            target = json.loads(line)
            if target["kind"] != "word":
                continue
            targets += 1
            state = PrefixFeatures(anchor)
            steps = target["steps"]
            trainable=[]
            for k,step in enumerate(steps):
                pool, rows = state.step(target["left"],step)
                total_groups+=1
                total_rows+=len(pool)
                y = [int(c["surface"]==target["surface"]) for c in pool]
                if len(y)<2 or not any(y):
                    continue
                trainable.append((k,rows,y))
            positions=[entry[0] for entry in trainable]
            for (_,rows,y),weight in zip(trainable,query_weights(positions,len(steps)-1,endpoint_weight)):
                groups.append(len(rows))
                features.extend([row[i] for i in cols] for row in rows)
                labels.extend(y)
                weights.extend([weight]*len(rows))
    if not groups:
        raise ValueError("no trainable groups")
    print(f"targets={targets} observed_groups={total_groups} observed_rows={total_rows} train_groups={len(groups)} train_rows={len(labels)}",flush=True)
    return lgb.Dataset(np.asarray(features,np.float32),label=labels,group=groups,weight=weights,
                       feature_name=names(variant),params={"max_bin":63,"feature_pre_filter":False})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--variant",choices=["C","D0","D1","D0_no_word","D0_no_char","D0_no_gap","D0_history","D1_history"],required=True)
    p.add_argument("--anchor",type=Path)
    p.add_argument("--lambda-end",type=float,default=2.)
    p.add_argument("--seeds",type=int,nargs="+",default=[17])
    p.add_argument("--leaves",type=int,default=15)
    p.add_argument("--trees",type=int,default=100)
    p.add_argument("--threads",type=int,default=min(6,os.cpu_count() or 1))
    p.add_argument("--device",choices=["gpu","cpu"],default="gpu")
    args=p.parse_args()
    if args.variant=="D1" and not args.anchor:
        p.error("D1 requires the B rule frozen on dev")
    args.out.mkdir(parents=True,exist_ok=True)
    anchor=Rule(**json.loads(args.anchor.read_text())) if args.anchor else Rule()
    t0=time.perf_counter()
    ds=training_data(args.input,anchor,args.lambda_end,args.variant)
    print(f"feature_matrix_s={time.perf_counter()-t0:.3f}",flush=True)
    for seed in args.seeds:
        dest=args.out/f"{args.variant}-e{args.lambda_end:g}-l{args.leaves}-t{args.trees}-s{seed}.txt"
        if dest.exists():
            raise FileExistsError(dest)
        params=dict(device_type=args.device,objective="lambdarank",metric="ndcg",eval_at=[1,3],max_bin=63,
                    num_threads=args.threads,num_leaves=args.leaves,min_data_in_leaf=30,learning_rate=.05,
                    feature_fraction=.9,bagging_fraction=.85,bagging_freq=1,bagging_by_query=True,
                    seed=seed,verbosity=1,feature_pre_filter=False)
        t0=time.perf_counter()
        model=lgb.train(params,ds,num_boost_round=args.trees)
        model.save_model(str(dest))
        print(f"model={dest.name} seed={seed} trees={model.num_trees()} train_s={time.perf_counter()-t0:.3f}",flush=True)


if __name__=="__main__":
    main()
