"""Rank observed candidate pools with the frozen rule or a LightGBM model.

The query input need only carry left context, observed input and source candidates.
The decoder does not read any reference surface, future reading, or target boundary
while computing scores. A new target resets the previous-prefix state.
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from ranking import PrefixFeatures,Rule,indices,names,reserve_exact


class Ranker:
    def __init__(self,config,method,seed=17,minimum=3):
        self.comparison=None
        if (config/"comparison.json").exists():
            from compare_policies import Policies
            self.comparison=Policies(config/"comparison.json")
            cfg=self.comparison.spec["policies"][method]
            self.key=method
            self.method=cfg["method"]
            self.rule=Rule(**cfg["rule"])
            self.state=PrefixFeatures(self.rule,cfg["minimum"],extended=True)
            self.protect=cfg["reserve"]
            self.model=self.comparison.models.get(method)
            self.bias=cfg["bias"]
            return
        spec=json.loads((config/"operating-points.json").read_text())
        self.rule=Rule(**spec["B"]["rule"])
        self.state=PrefixFeatures(self.rule,minimum)
        self.method=method
        self.model=None
        self.bias=0.
        self.protect=False
        if method=="B":
            self.protect=spec["B"]["reserve"]
        elif method!="A":
            cfg=spec["models"][method]
            self.protect=cfg["reserve"]
            self.bias=cfg["bias"]
            path=config/"models"/cfg["model"].replace("-s17.",f"-s{seed}.")
            self.model=lgb.Booster(model_file=str(path))
            if self.model.feature_name()!=names(method):
                raise ValueError("model feature schema mismatch")

    def prefixes(self,targets):
        features=[]
        groups=[]
        lengths=[]
        for t in targets:
            self.state.reset()
            for step in t["steps"]:
                pool,rows=self.state.step(t["left"],step)
                groups.append(pool)
                lengths.append(len(step["input"]))
                features.extend(rows)
        if self.comparison is not None and features:
            scores=self.comparison.score_features(self.key,np.asarray(features,np.float32))
        elif self.model is not None and features:
            x=np.asarray(features,np.float32)
            scores=self.model.predict(x[:,indices(self.method)],num_threads=4)+self.bias*x[:,4]
        else:
            scores=None
        out=[]
        offset=0
        for pool,length in zip(groups,lengths):
            if self.method=="A":
                order=sorted((i for i,c in enumerate(pool) if c["exact"]),key=lambda i:pool[i]["exact"])
            elif scores is None:
                order=sorted(range(len(pool)),key=lambda i:-self.rule.score(pool[i],length))
            else:
                order=list(np.argsort(-scores[offset:offset+len(pool)],kind="stable"))
            offset+=len(pool)
            if self.protect:
                order=reserve_exact(order,pool,length)
            out.append([pool[i]["surface"] for i in order])
        offset=0
        for t in targets:
            end=offset+len(t["steps"])
            yield t["id"],out[offset:end]
            offset=end

    def batch(self,targets):
        for sid,steps in self.prefixes(targets):
            yield sid,steps[-1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool",type=Path,required=True)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--method",required=True)
    p.add_argument("--seed",type=int,default=17)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    ranker=Ranker(a.config,a.method,a.seed)
    with a.pool.open(encoding="utf-8") as inp,a.out.open("x",encoding="utf-8") as out:
        batch=[]
        def emit():
            for sid,surfaces in ranker.batch(batch):
                print(json.dumps(dict(id=sid,candidates=surfaces),ensure_ascii=False),file=out)
            batch.clear()
        for line in inp:
            batch.append(json.loads(line))
            if len(batch)==128: emit()
        if batch: emit()


if __name__=="__main__":
    main()
