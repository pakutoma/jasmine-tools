"""Evaluate frozen rule and tree policies on shared pools with paired document intervals."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np

from develop import PROTOCOL
from evaluate import Replay, rule_scores
from linear_rule import scores as linear_scores, statistics_terms
from provenance import digest
from ranking import Rule, observed_candidates
from report import FIELDS, batches, bootstrap, candidate_orders, column_counts, metrics
from search_matrix import SCHEMA
from search_round import save


class Policies:
    def __init__(self,manifest):
        self.spec=json.loads(manifest.read_text(encoding="utf-8"))
        self.models={}
        for key,row in self.spec["policies"].items():
            if row["method"] in ("A","B","B+"): continue
            path=manifest.parent/row["model"]
            if digest(path)!=row["model_sha256"]: raise ValueError(f"changed weights: {key}")
            self.models[key]=lgb.Booster(model_file=str(path))

    def score(self,key,replay):
        return self.score_features(key,replay.x)

    def score_features(self,key,x):
        row=self.spec["policies"][key]
        method=row["method"]
        if method=="A": return -np.nan_to_num(x[:,0],nan=np.inf)
        if method in ("B","B+"):
            scores=rule_scores(x,Rule(**row["rule"]))
            if method=="B+": scores=linear_scores(scores,statistics_terms(x),row["weights"])
            return scores
        model=self.models[key]
        columns=[SCHEMA.index(n) for n in model.feature_name()]
        return model.predict(x[:,columns],num_threads=4,raw_score=True)+row["bias"]*x[:,4]


def paired(documents,means,comparisons):
    doc_names=sorted(next(iter(documents.values())))
    single={}
    for name,by_doc in documents.items():
        if set(by_doc)!=set(doc_names): raise ValueError("different document sets for paired comparison")
        single[name]=np.array([by_doc[d] for d in doc_names],dtype=np.int64)
    arrays={name:values.astype(np.float64) for name,values in single.items()}
    for key,seeds in means.items():
        arrays[key]=sum(single[seed] for seed in seeds)/len(seeds)
    results={name:metrics(values.sum(axis=0)) for name,values in arrays.items()}
    pairs={}
    for new,old in comparisons:
        a,b=arrays[new],arrays[old]
        if not np.array_equal(a[:,[0,4]],b[:,[0,4]]): raise ValueError("unpaired denominators")
        pair={}
        for metric,den,num in (("saved_operations",a[:,0],b[:,1]-a[:,1]),
                               ("top1_change_pp",a[:,0],a[:,2]-b[:,2]),("top3_change_pp",a[:,0],a[:,3]-b[:,3]),
                               ("push_change_pp",a[:,4],a[:,5]-b[:,5])):
            pair[metric]=bootstrap(den,num,PROTOCOL) if den.sum() else None
        pairs[new+"_vs_"+old]=pair
    return dict(documents=len(doc_names),metrics=results,paired=pairs)


def evaluate(args):
    policies=Policies(args.manifest)
    per_doc=defaultdict(dict)
    counts=defaultdict(int)
    if args.orders: order_stream=args.orders.open("x",encoding="utf-8")
    else: order_stream=None
    try:
        for path in args.input:
            for items in batches(path,args.batch,args.cohort):
                cache={}
                displays={}
                cohort="natural" if args.cohort=="multi" else "word"
                for key,setting in policies.spec["policies"].items():
                    # Only previous-key features and the in-strip rule-score gap depend on the anchor.
                    anchor=Rule(**setting["rule"])
                    minimum=setting.get("minimum",3)
                    cache_key=(anchor,minimum)
                    if cache_key not in cache: cache[cache_key]=Replay(items,anchor,minimum=minimum,cohort=cohort,extended=True)
                    data=cache[cache_key]
                    scores=policies.score(key,data)
                    raw,post,need=data.orders(scores)
                    order=post if setting["reserve"] else raw
                    if order_stream:
                        displays[key]=[]
                        pools=(observed_candidates(step,data.minimum) for t in items for step in t["steps"])
                        for pool,orders in zip(pools,candidate_orders(data,scores,need),strict=True):
                            idx=orders[int(setting["reserve"])]
                            displays[key].append([pool[i]["surface"] for i in idx])
                    flags=np.ones(len(data.ids),dtype=bool)
                    if args.surname: flags=np.array([t.get("probe")=="surname" for t in items])
                    for tap,stable in args.policies:
                        name=key if (tap,stable)==(3,False) else f"{key}/tap{tap}-stable{int(stable)}"
                        values=column_counts(data,order,raw,post,need,tap,stable)
                        docs,inv=np.unique(data.docs[flags],return_inverse=True)
                        totals=np.zeros((len(docs),len(FIELDS)),dtype=np.int64)
                        np.add.at(totals,inv,values[flags])
                        for document,vec in zip(docs,totals,strict=True):
                            if document in per_doc[name]: per_doc[name][document]+=vec
                            else: per_doc[name][document]=vec
                        counts[name]+=int(flags.sum())
                if order_stream:
                    for group in zip(*displays.values(),strict=True):
                        print(json.dumps(dict(zip(displays,group)),ensure_ascii=False),file=order_stream)
    finally:
        if order_stream: order_stream.close()
    if not per_doc: raise ValueError("no targets in requested slice")
    result=paired(per_doc,policies.spec.get("means",{}),policies.spec["comparisons"])
    save(args.out,result)
    if args.documents:
        save(args.documents,{k:{doc:vec.tolist() for doc,vec in dd.items()} for k,dd in per_doc.items()})
    print(f"{args.cohort}: {result['documents']} docs, {next(iter(counts.values()))} commitments",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,nargs="+",required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--cohort",choices=["word","multi"],default="word")
    p.add_argument("--surname",action="store_true")
    p.add_argument("--sensitivity",action="store_true")
    p.add_argument("--orders",type=Path)
    p.add_argument("--documents",type=Path)
    p.add_argument("--batch",type=int,default=512)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.policies=[(3,False),(2,False),(4,False),(3,True)] if args.sensitivity else [(3,False)]
    evaluate(args)
