"""Replay complete commitments and compare rankings on identical observed candidate lists."""
import argparse
import itertools
import json
import unicodedata
from dataclasses import asdict
from pathlib import Path

import numpy as np
import lightgbm as lgb

from ranking import PrefixFeatures, Rule, names, indices
from extended_features import EXTRA


def flick_cost(ch):
    # One directional press plus a modifier for voiced, semi-voiced, or small kana.
    return 1 + int(ch in "ぁぃぅぇぉっゃゅょゎゕゖァィゥェォッャュョヮヵヶ" or
                   any(mark in unicodedata.normalize("NFD",ch) for mark in ("\u3099","\u309a")))


def rule_scores(x,rule):
    e,c,n,extra=x[:,:4].T
    penalty=np.log1p(extra) if rule.logarithmic else extra
    mix=rule.insertion+rule.source_rank*(c-1)+rule.length_cost*penalty-rule.input_bonus*np.minimum(n-3,5)
    history=rule.history_insertion+rule.history_recency*np.log(x[:,20])+rule.history_length*x[:,21]
    return -np.fmin(np.fmin(e,mix),history)


class DocumentOccurrences:
    """Count previous commitments even after their candidates leave the LRU."""
    def __init__(self):
        self.document = None
        self.terms = set()

    def observe(self, sid, reading, surface):
        document = sid.rsplit(":", 1)[0]
        if document != self.document:
            self.document = document
            self.terms.clear()
        term = reading, surface
        repeated = term in self.terms
        self.terms.add(term)
        return repeated

    def flags(self, commitments):
        return [self.observe(*term) for term in commitments]


class Replay:
    def __init__(self, path, rule=Rule(), minimum=3, cohort="word", extended=False):
        self.minimum=minimum
        features=[]
        sizes=[]
        gold=[]
        self.ids=[]
        self.readings=[]
        self.surfaces=[]
        self.dictionary=[]
        self.generated=[]
        self.capped=[]
        costs=[]
        strict=[]
        items=(json.loads(line) for line in path.open(encoding="utf-8")) if isinstance(path,Path) else path
        for t in items:
            if (cohort=="word") != (t["kind"]=="word"):
                continue
            self.ids.append(t["id"])
            self.surfaces.append(t["surface"])
            self.readings.append(t["reading"])
            self.dictionary.append(t["in_dict"])
            cum=0
            state=PrefixFeatures(rule,minimum,extended=extended)
            for step in t["steps"]:
                pool,rows=state.step(t["left"],step)
                features.extend(rows)
                sizes.append(len(rows))
                idx=next((i for i,c in enumerate(pool) if c["surface"]==t["surface"]),-1)
                gold.append(idx)
                strict.append(idx>=0 and (t["reading"] in pool[idx]["readings"] or
                                          pool[idx].get("historyReading")==t["reading"]))
                enabled=len(step["input"])>=minimum
                self.generated.append(enabled and step["generated_pair"])
                self.capped.append(enabled and step["capped_pair"])
                cum+=flick_cost(step["input"][-1])
                costs.append(cum)
        if not self.ids:
            raise ValueError("no commitments of the requested kind in the supplied population")
        width=len(names("D1_history")) + (len(EXTRA) if extended else 0)
        self.x=np.asarray(features,np.float32).reshape(-1,width)
        self.sizes=np.asarray(sizes)
        self.gold=np.asarray(gold)
        self.strict=np.asarray(strict)
        self.lengths=np.array([len(s) for s in self.readings])
        self.target=np.repeat(np.arange(len(self.ids)),self.lengths)
        self.end=np.cumsum(self.lengths)-1
        self.start=self.end+1-self.lengths
        self.pos=np.arange(len(sizes))-self.start[self.target]+1
        self.cost=np.array(costs)
        self.gen=np.array(self.generated)
        self.cap=np.array(self.capped)
        self.docs=np.array([sid.rsplit(":",1)[0] for sid in self.ids])
        self.row_group=np.repeat(np.arange(len(sizes)),self.sizes)
        self.row_col=np.arange(len(self.x))-np.repeat(np.cumsum(self.sizes)-self.sizes,self.sizes)
        self.shape=(len(sizes),max(1,int(max(sizes))))
        system=np.nan_to_num(self.x[:,0],nan=0)
        # Any history candidate with the typed reading can satisfy the guarantee.
        # Prefer the converter's original order when choosing a rescue candidate.
        history_priority=system.max(initial=0)+np.nan_to_num(self.x[:,20],nan=0)
        self.exact=self.matrix(np.where((system==0)&(self.x[:,22]>0),history_priority,system),0)
        self.exact_best=np.where(self.exact>0,self.exact,np.inf).argmin(axis=1)
        self.a_rank=self.rank(-np.nan_to_num(self.x[:,0],nan=np.inf))[0]
        self.exact_eligible=(self.a_rank[self.end]<=3)
        self.groups=np.arange(len(sizes))

    @property
    def repeat(self):
        return DocumentOccurrences().flags(zip(self.ids, self.readings, self.surfaces, strict=True))

    def matrix(self,flat,missing):
        data=np.full(self.shape,missing,dtype=np.float64)
        data[self.row_group,self.row_col]=flat
        return data

    def rank(self,scores):
        data=self.matrix(scores,-np.inf)
        groups=np.arange(len(data))
        col=np.maximum(0,self.gold)
        target=data[groups,col]
        # Stable source order resolves ties. Nonexistent candidates are never ranked.
        cols=np.arange(self.shape[1])
        def position(values,indices):
            return 1+(data>values[:,None]).sum(axis=1)+((data==values[:,None])&(cols<indices[:,None])).sum(axis=1)
        ranks=np.where((self.gold>=0)&np.isfinite(target),position(target,col),np.inf)
        best=data[groups,self.exact_best]
        protected_rank=position(best,self.exact_best)
        any_exact=np.max(np.where(self.exact>0,data,-np.inf),axis=1)
        best_exact_col=np.argmax(np.where(self.exact>0,data,-np.inf),axis=1)
        need=np.isfinite(any_exact) & (position(any_exact,best_exact_col)>3)
        return ranks,need,protected_rank

    def rule_scores(self,r):
        return rule_scores(self.x,r)

    def orders(self,scores):
        raw,need,old=self.rank(scores)
        rescued=need & (self.gold==self.exact_best)
        shifted=need & (raw>=3) & (raw<old)
        post=np.where(rescued,3,raw+shifted)
        return raw,post,need

    def outcomes(self,ranks,tap_min=3,stable=False):
        end_rank=ranks[self.end]
        end_typing=self.cost[self.end]
        # Terminal action model: visible candidate=1, expansion+selection=2.
        # Missing after expansion: re-enter the reading once and confirm.
        terminal=end_typing+np.where(end_rank<=3,1,np.where(np.isfinite(end_rank),2,2+end_typing))
        seen=(ranks<=3) & (self.pos>=tap_min) & (self.pos<self.lengths[self.target])
        if stable:
            previous=np.r_[False,ranks[:-1]<=3]
            seen &= previous & (self.pos>1)
        cheaper=seen & (self.cost+1<terminal[self.target])
        costs=terminal.copy()
        np.minimum.at(costs,self.target[cheaper],self.cost[cheaper]+1)
        return costs,end_rank

    def metrics(self,ranks,tap_min=3,stable=False):
        cost,rank=self.outcomes(ranks,tap_min,stable)
        eligible=self.exact_eligible
        return dict(n=len(cost),ops100=float(np.mean(cost)*100),top1=float(np.mean(rank<=1)),
                    top3=float(np.mean(rank<=3)),push=float(np.mean(rank[eligible]>3)) if eligible.any() else None,
                    exact_eligible=int(eligible.sum()))


def sweep_rules(data):
    result=[]
    for vals in itertools.product([0.,1.,2.,3.5,5.], [.5,1.,2.], [0.,.25,.75], [0.,.5,1.5,3.], [False,True]):
        rule=Rule(*vals)
        if not rule.length_cost and rule.logarithmic:
            continue
        raw,post,_=data.orders(data.rule_scores(rule))
        for protected,rank in ((False,raw),(True,post)):
            result.append(dict(rule=asdict(rule),reserve=protected,**data.metrics(rank)))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--sweep-rules",action="store_true")
    p.add_argument("--anchor",type=Path)
    p.add_argument("--model",type=Path,nargs="*",default=[])
    p.add_argument("--cohort",choices=["word","natural"],default="word")
    p.add_argument("--minimum",type=int,default=3)
    a=p.parse_args()
    rule=Rule(**json.loads(a.anchor.read_text())) if a.anchor else Rule()
    d=Replay(a.input,rule,a.minimum,a.cohort)
    results=[]
    if a.sweep_rules:
        results=sweep_rules(d)
    else:
        options={"A":-np.nan_to_num(d.x[:,0],nan=np.inf),"B":d.rule_scores(rule)}
        for path in a.model:
            model=lgb.Booster(model_file=str(path))
            variant=path.name.split("-")[0]
            assert model.feature_name()==names(variant)
            options[path.stem]=model.predict(d.x[:,indices(variant)],num_threads=4)
        for tag,scores in options.items():
            raw,post,need=d.orders(scores)
            for reserve,r in ((False,raw),(True,post)):
                for tap,stable in ((d.minimum,False),(4,False),(d.minimum,True)):
                    results.append(dict(method=tag,reserve=reserve,tap=tap,stable=stable,**d.metrics(r,tap,stable)))
    with a.out.open("x",encoding="utf-8") as stream:
        json.dump(results,stream,indent=1)
    print(f"targets={len(d.ids)} groups={len(d.sizes)} candidates={len(d.x)} reports={len(results)}")


if __name__=="__main__":
    main()
