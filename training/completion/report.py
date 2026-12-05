"""Score every frozen operating point, preserving document pairing and nominal denominators."""
import argparse
import csv
import gzip
import itertools
import json
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import lightgbm as lgb
import numpy as np

from evaluate import DocumentOccurrences, Replay
from ranking import Rule,indices,observed_candidates

FIELDS=["commits","actions","top1","top3","eligible","displaced","policy_rescues","wrong_homophone",
        "policy_lost_completion","remaining_ops_first_visible","visible_commits","dict_pair","intermediate_groups",
        "generated_pair","capped_pair","shown_pair","all_groups","any_generated","any_capped","any_shown"]


def column_counts(d,rank,raw,post,need,tap,stable):
    actions,endrank=d.outcomes(rank,tap,stable)
    counts=np.zeros((len(actions),len(FIELDS)),dtype=np.int64)
    counts[:,0]=1
    counts[:,1]=actions
    counts[:,2]=endrank==1
    counts[:,3]=endrank<=3
    counts[:,4]=d.exact_eligible
    counts[:,5]=d.exact_eligible&(endrank>3)
    ge=d.gold[d.end]
    gexact=(ge>=0)&(d.exact[d.end,np.maximum(0,ge)]>0)
    counts[:,6]=gexact&(raw[d.end]>3)&(post[d.end]<=3)
    counts[:,7]=need[d.end]&(ge!=d.exact_best[d.end])
    intermediate=d.pos<d.lengths[d.target]
    at_risk=intermediate&(d.pos>=d.minimum)
    strict_rank=d.strict&(rank<=3)
    first=np.full(len(actions),len(rank))
    visible=at_risk & strict_rank
    np.minimum.at(first,d.target[visible],np.flatnonzero(visible))
    mask=first<len(rank)
    counts[mask,9]=d.cost[d.end[mask]]-d.cost[first[mask]]
    counts[:,10]=mask
    counts[:,11]=d.dictionary
    counts[:,16]=d.lengths
    exact_in_pool=(d.gold>=0)&(d.exact[np.arange(len(d.gold)),np.maximum(0,d.gold)]>0)
    per_group={8:at_risk&d.strict&(raw<=3)&(post>3),12:at_risk,13:at_risk&d.gen,
               14:at_risk&d.cap,15:at_risk&strict_rank,17:exact_in_pool|d.gen,
               18:exact_in_pool|d.cap,19:rank<=3}
    for i,event in per_group.items():
        np.add.at(counts[:,i],d.target,event.astype(np.int64))
    return counts


def metrics(c):
    n,ops,t1,t3,eligible,push=c[:6]
    div=lambda a,b:float(a/b) if b else None
    return dict(n=int(n),ops100=div(100*ops,n),top1=div(t1,n),top3=div(t3,n),push=div(push,eligible),
                rescue_per_endpoint=div(c[6],n),wrong_homophone_per_endpoint=div(c[7],n),
                lost_completion_per_eligible_prefix=div(c[8],c[12]),first_visible_mean_remaining=div(c[9],c[10]),
                visible_commits=int(c[10]),dict_pair=div(c[11],n),intermediate_groups=int(c[12]),
                generated_pair=div(c[13],c[12]),capped_pair=div(c[14],c[12]),shown_pair=div(c[15],c[12]),
                any_generated=div(c[17],c[16]),any_capped=div(c[18],c[16]),any_shown=div(c[19],c[16]))


def selected_targets(stream,cohort):
    if cohort!="multi":
        yield from (t for t in stream if (t["kind"]=="word")==(cohort=="word"))
        return
    # Pools are in source-sentence order. A multiword region contains at least two
    # complete primary word/compound commitments, including their original boundaries.
    for _,members in itertools.groupby(stream,key=lambda t:t["id"]):
        sentence=list(members)
        words=[(t["start"],t["end"]) for t in sentence if t["kind"]=="word"]
        for t in sentence:
            if t["kind"]!="word" and sum(t["start"]<=s and e<=t["end"] for s,e in words)>=2:
                yield t


def batches(path,limit,cohort,wait=False):
    if wait:
        # Candidate generation publishes a complete pool.jsonl by atomic rename.
        if not path.exists():
            print(f"Waiting for {path}", flush=True)
        while not path.exists():
            time.sleep(5)
        print(f"Scoring {path}", flush=True)
    with path.open(encoding="utf-8") as f:
        it=selected_targets(map(json.loads,f),cohort)
        while batch:=list(itertools.islice(it,limit)):
            yield batch


def bootstrap(den,num,protocol):
    rng=np.random.default_rng(protocol["bootstrap_seed"])
    draws=[]
    for k in range(0,protocol["bootstrap_samples"],64):
        size=min(64,protocol["bootstrap_samples"]-k)
        pick=rng.integers(len(den),size=(size,len(den)))
        draws.extend(100*num[pick].sum(axis=1)/den[pick].sum(axis=1))
    lo,hi=np.quantile(draws,[.025,.975])
    return dict(saved_per100=float(100*num.sum()/den.sum()),ci95=[float(lo),float(hi)])


def candidate_orders(d,scores,need):
    matrix=d.matrix(scores,-np.inf)
    sorted_rows=np.argsort(-matrix,axis=1,kind="stable")
    for g,order in enumerate(sorted_rows):
        raw=order[np.isfinite(matrix[g,order])].tolist()
        if need[g]:
            best=int(d.exact_best[g])
            rest=[k for k in raw if k!=best]
            reserved=rest[:2]+[best]+rest[2:]
        else:
            reserved=raw
        yield raw,reserved


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,nargs="+",required=True,help="disjoint replay shards; document totals are combined before bootstrapping")
    p.add_argument("--wait-for-inputs",action="store_true",help="consume each listed pool once its producer publishes the complete file")
    p.add_argument("--include-ids",type=Path,help="JSONL of independently identified source IDs for a specified population")
    p.add_argument("--frozen",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cohort",choices=["word","natural","multi"],default="word")
    p.add_argument("--history",action="store_true")
    p.add_argument("--rank-audit",action="store_true",help="save both full orders for every primary-condition keystroke")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    config=json.loads((a.frozen/"operating-points.json").read_text())
    b=Rule(**config["B"]["rule"])
    models={}
    for v,cfg in config["models"].items():
        for seed in config["protocol"]["final_seeds"]:
            name=cfg["model"].replace("-s17.",f"-s{seed}.")
            models[f"{v}.{seed}"]=(v,cfg,lgb.Booster(model_file=str(a.frozen/"models"/name)))
    totals={}
    paired=defaultdict(dict)
    protected={}
    with ExitStack() as stack:
        audit=stack.enter_context(gzip.open(a.out/"rankings.jsonl.gz","xt",encoding="utf-8")) if a.rank_audit else None
        collect(a,config,b,models,totals,paired,protected,audit)
    finish(a,config,totals,paired)


def collect(a,config,b,models,totals,paired,protected,audit):
    ids=None
    if a.include_ids:
        with a.include_ids.open(encoding="utf-8") as f: ids={json.loads(line)["id"] for line in f}
    seen={}
    history = DocumentOccurrences() if a.history else None
    for shard,batch in ((shard,b) for shard in a.input for b in batches(shard,300,a.cohort,a.wait_for_inputs)):
        if history is not None:
            # Preserve prior commitments across batches and before selecting a subset of IDs.
            repeats = np.asarray(history.flags((t["id"], t["reading"], t["surface"]) for t in batch))
        if ids is not None:
            included = [t["id"] in ids for t in batch]
            batch = list(itertools.compress(batch, included))
            if history is not None:
                repeats = repeats[included]
        if not batch: continue
        for t in batch:
            if seen.setdefault(t["id"],shard)!=shard: raise ValueError(f"sentence occurs in multiple shards: {t['id']}")
        for minimum in (3,2):
            d=Replay(batch,b,minimum,a.cohort)
            scores={"A":-np.nan_to_num(d.x[:,0],nan=np.inf),"B":d.rule_scores(b)}
            protected.update(A=False,B=config["B"]["reserve"])
            for key,(v,cfg,m) in models.items():
                scores[key]=(m.predict(d.x[:,indices(v)],num_threads=4)+cfg["bias"]*d.x[:,4]
                             if len(d.x) else np.empty(0))
                protected[key]=cfg["reserve"]
            docs,doc_idx=np.unique(d.docs,return_inverse=True)
            audit_rows=[]
            if audit and minimum==3:
                for t in batch:
                    for step in t["steps"]:
                        pool=observed_candidates(step,minimum)
                        audit_rows.append(dict(id=t["id"],start=t["start"],end=t["end"],kind=t["kind"],input=step["input"],
                                               surfaces=[c["surface"] for c in pool],orders={}))
            for key,s in scores.items():
                raw,post,need=d.orders(s)
                if audit_rows:
                    for row,orders in zip(audit_rows,candidate_orders(d,s,need),strict=True):
                        row["orders"][key]=orders
                for protect,ranks in ((False,raw),(True,post)):
                    scenarios=[(3,False),(4,False),(3,True)] if minimum==3 else [(2,False)]
                    for tap,stable in scenarios:
                        prefix=f"{key}/{'reserved' if protect else 'raw'}/gen{minimum}-tap{tap}"+("-stable2" if stable else "")
                        counts=column_counts(d,ranks,raw,post,need,tap,stable)
                        totals[prefix]=totals.get(prefix,0)+counts.sum(axis=0)
                        if a.history:
                            for repeat in (False,True):
                                sk=prefix+("/repeat" if repeat else "/first")
                                totals[sk]=totals.get(sk,0)+counts[repeats==repeat].sum(axis=0)
                        if minimum==3 and tap==3 and not stable and protect==protected[key]:
                            parts=np.zeros((len(docs),6),dtype=np.int64)
                            np.add.at(parts,doc_idx,counts[:,:6])
                            for doc,values in zip(docs,parts):
                                paired[key][doc]=paired[key].get(doc,0)+values
            for row in audit_rows:
                print(json.dumps(row,ensure_ascii=False,separators=(",",":")),file=audit)


def finish(a,config,totals,paired):
    table={key:metrics(v) for key,v in totals.items()}
    (a.out/"metrics.json").write_text(json.dumps(table,indent=1),encoding="utf-8")
    docs=sorted(paired["B"])
    with (a.out/"paired-documents.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.writer(stream)
        writer.writerow(["doc","method",*FIELDS[:6]])
        for key,dd in paired.items():
            for doc in docs: writer.writerow([doc,key,*dd[doc]])
    arrays={k:np.array([dd[s] for s in docs],dtype=float) for k,dd in paired.items()}
    for v in config["models"]:
        arrays[v]=np.mean([arrays[f"{v}.{s}"] for s in config["protocol"]["final_seeds"]],axis=0)
    pairs=[("A","B")]+[("B",v) for v in config["models"]]+[(x,y) for x,y in (("C","D0"),("D0","D1")) if x in arrays and y in arrays]
    pairs += [("B",f"{v}.{s}") for v in config["models"] for s in config["protocol"]["final_seeds"]]
    delta={}
    for base,variant in pairs:
        old,new=arrays[base],arrays[variant]
        if not np.array_equal(old[:,0],new[:,0]): raise ValueError("different targets")
        delta[f"{variant}_vs_{base}"]=bootstrap(old[:,0],old[:,1]-new[:,1],config["protocol"])
    summary=dict(documents=len(docs),cohort=a.cohort,delta=delta,
                 primary={key:metrics(np.pad(arr.sum(axis=0),(0,len(FIELDS)-6))) for key,arr in arrays.items()})
    # The primary table contains only metrics stored in the paired vectors.
    for key,value in summary["primary"].items():
        summary["primary"][key]={k:value[k] for k in ("n","ops100","top1","top3","push")}
    (a.out/"paired-summary.json").write_text(json.dumps(summary,indent=1),encoding="utf-8")
    print(json.dumps(delta),flush=True)


if __name__=="__main__":
    main()
