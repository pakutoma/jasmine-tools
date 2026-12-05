"""Fit one A2000 search trial with document-held-out early stopping."""
import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from extended_features import BACKOFF, COST, SHAPE, SOURCES
from ranking import BASIC, CONTEXT, HISTORY, PREVIOUS
from search_matrix import SCHEMA, WEIGHTS


BUNDLES = dict(basic=BASIC, word=CONTEXT[:3], char=CONTEXT[3:6], gaps=CONTEXT[6:],
               cost=COST[:6], margin=COST[6:], shape=SHAPE, sources=SOURCES,
               backoff=BACKOFF, previous=PREVIOUS, history=HISTORY)


def dataset(x, groups, selected, cols, spec, names, reference=None):
    size=groups["sizes"][selected]
    gold=groups["gold"][selected]
    positive=np.cumsum(size,dtype=np.int64)-size+gold
    weights=groups["weights"][selected,WEIGHTS.index(spec["endpoint_weight"])].astype(np.float64)
    weights*=np.take([1.,spec["multi_weight"],spec["name_weight"]],groups["types"][selected])
    # With a single relevant result, NDCG may normalize away its grade.
    # Query weights preserve the difference in saved operations between keystrokes.
    if spec.get("benefit_power",0):
        weights*=(groups["grade"][selected].astype(np.float64)/2)**spec["benefit_power"]
    y=np.zeros(int(size.sum()),np.float32)
    y[positive]=groups["grade"][selected] if spec["graded"] and spec["objective"]!="binary" else 1
    if spec["objective"]=="binary":
        # The positive and the set of negatives each receive half the query's weight.
        row_weights=np.repeat(.5*weights/(size-1),size)
        row_weights[positive]=.5*weights
    else:
        row_weights=np.repeat(weights,size)
    if not len(size):
        raise ValueError("no trainable query groups in split")
    row_indices=np.flatnonzero(np.repeat(selected,groups["sizes"]))
    sub=np.ascontiguousarray(x[np.ix_(row_indices,cols)])
    return lgb.Dataset(sub,label=y,group=size,weight=row_weights,feature_name=names,reference=reference)


def fit(matrix, spec, out, full=False, device="gpu"):
    started=time.perf_counter()
    header=json.loads((matrix/"matrix.json").read_text(encoding="utf-8"))
    if header["features"]!=SCHEMA: raise ValueError("different feature schema")
    out.mkdir(parents=True,exist_ok=False)
    names = spec.get("features")
    if names is None:
        wanted={name for bundle in spec["bundles"] for name in BUNDLES[bundle]}
        names=[n for n in SCHEMA if n in wanted]
    cols=[SCHEMA.index(n) for n in names]
    x=np.memmap(matrix/"x.f32",np.float32,mode="r",shape=(header["rows"],len(SCHEMA)))
    with np.load(matrix/"groups.npz") as source:
        groups={name:source[name] for name in source.files}
    active = (groups["types"]==0) | ((groups["types"]==1)&(spec["multi_weight"]>0)) | ((groups["types"]==2)&(spec["name_weight"]>0))
    tr=dataset(x,groups,active if full else active & ~groups["inner_dev"],cols,spec,names)
    valid=[] if full else [dataset(x,groups,active & groups["inner_dev"],cols,spec,names,tr)]
    obj=spec["objective"]
    params=dict(device_type=device,objective=obj,metric="binary_logloss" if obj=="binary" else "ndcg",
                ndcg_eval_at=[3],num_threads=6,verbosity=1,feature_pre_filter=False,
                seed=spec["seed"],bagging_freq=1,bagging_by_query=obj!="binary",**spec["params"])
    t0=time.perf_counter()
    callbacks=[lgb.log_evaluation(0)]
    if valid: callbacks.append(lgb.early_stopping(spec.get("patience",35),verbose=False))
    model=lgb.train(params,tr,num_boost_round=spec["trees"],valid_sets=valid,callbacks=callbacks)
    model.save_model(str(out/"model.txt"))
    record=dict(spec=spec,features=names,full=full,trees=model.num_trees(),best_iteration=model.best_iteration,
                inner_scores=model.best_score,train_groups=int(np.sum(active if full else active&~groups["inner_dev"])),
                prepare_s=t0-started,fit_s=time.perf_counter()-t0)
    (out/"fit.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    print(f"model {out.name} trees={record['trees']} groups={record['train_groups']} fit_s={record['fit_s']:.2f}",flush=True)
    return record


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix",type=Path,required=True)
    parser.add_argument("--spec",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--full",action="store_true")
    parser.add_argument("--device",choices=["gpu","cpu"],default="gpu")
    args=parser.parse_args()
    fit(args.matrix,json.loads(args.spec.read_text(encoding="utf-8-sig")),args.out,args.full,device=args.device)
