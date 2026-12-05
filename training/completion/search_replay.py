"""Score candidate settings on development commitments and the two weakness slices."""
import json

import lightgbm as lgb
import numpy as np

from evaluate import Replay
from linear_rule import LIMITS, criterion, statistics_terms, scores as linear_scores
from prepare import rows
from ranking import Rule
from report import selected_targets
from search_matrix import SCHEMA


def priority(row,base,reference,limit):
    quality=criterion(dict(row["word"],reserve=row["reserve"]),reference,limit)
    loss=max(0.,row["multi"]["ops100"]-base["multi"]["ops100"])
    if "names" in base:
        loss+=100*max(0.,base["names"]["top1"]-row["names"]["top1"])
        if base["names"]["surname_top1"] is not None:
            loss+=100*max(0.,base["names"]["surname_top1"]-row["names"]["surname_top1"])
    return (quality[0],quality[1]+loss,*quality[1:])


class Development:
    def __init__(self, dev, names, linear):
        self.linear = json.loads(linear.read_text(encoding="utf-8"))
        rule=Rule(**self.linear["anchor"]["rule"])
        self.word=Replay(dev,rule,extended=True)
        self.multi=Replay(selected_targets(rows(dev),"multi"),rule,cohort="natural",extended=True)
        self.slices={"word":self.word,"multi":self.multi}
        self.surnames=None
        if names:
            probes=list(rows(names))
            self.surnames=np.array([p["probe"]=="surname" for p in probes])
            if any(t["left"] for t in probes): raise ValueError("name probes must have no left context")
            self.slices["names"]=Replay(probes,rule,extended=True)
        self.ref=self.word.metrics(self.word.a_rank)
        self.baselines={}
        for limit in LIMITS:
            methods=self.linear["limits"][str(limit)]
            baseline={}
            for method,setting in methods.items():
                observed={}
                for panel,d in self.slices.items():
                    rule=Rule(**setting.get("rule", self.linear["anchor"]["rule"]))
                    s=d.rule_scores(rule)
                    if method=="B+":
                        s=linear_scores(s,statistics_terms(d.x),setting["weights"])
                    rank=d.orders(s)[int(setting["reserve"])]
                    observed[panel]=self.metrics(panel,d,rank)
                if abs(observed["word"]["ops100"]-setting["ops100"])>1e-8:
                    raise ValueError(f"development baseline does not reproduce: {method} {limit}")
                baseline[method]=observed
            self.baselines[str(limit)]=baseline

    def metrics(self,panel,data,ranks):
        result=data.metrics(ranks)
        if panel=="names":
            subset=ranks[data.end][self.surnames]
            result.update(surnames=len(subset), surname_top1=float(np.mean(subset==1)) if len(subset) else None)
        return result

    def evaluate(self,model_file,biases):
        model=lgb.Booster(model_file=str(model_file))
        cols=[SCHEMA.index(n) for n in model.feature_name()]
        predicted={k:model.predict(d.x[:,cols],num_threads=4,raw_score=True) for k,d in self.slices.items()}
        grid=[]
        for bias in biases:
            policies=[{},{}]
            for key,d in self.slices.items():
                raw,post,_=d.orders(predicted[key]+bias*d.x[:,4])
                for pol,rank in zip(policies,(raw,post)):
                    pol[key]=self.metrics(key,d,rank)
            for reserve,panel in enumerate(policies):
                grid.append(dict(bias=bias,reserve=bool(reserve),**panel))
        frontier={}
        for limit in LIMITS:
            base=self.baselines[str(limit)]["B+"]
            frontier[str(limit)]=min(grid,key=lambda row:priority(row,base,self.ref,limit))
        return dict(frontier=frontier,grid=grid,
                    gain=dict(zip(model.feature_name(),model.feature_importance(importance_type="gain").tolist())))
