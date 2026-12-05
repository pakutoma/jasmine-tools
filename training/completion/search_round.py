"""Run resumable, sequential A2000 trials and measure their commitment-level dev frontier."""
import argparse
import json
import shutil
import subprocess
import sys
from collections import deque
from pathlib import Path

import numpy as np

from provenance import digest
from search_replay import Development, priority


BASE = ["basic", "word", "char", "gaps"]
EXTENDED = BASE + ["cost", "shape", "sources", "backoff"]
DEFAULT_PARAMS = dict(num_leaves=31, max_depth=7, min_data_in_leaf=48, learning_rate=.06,
                      max_bin=63, feature_fraction=.9, bagging_fraction=.9, lambda_l1=0.,
                      lambda_l2=1., lambdarank_truncation_level=6)
BIASES = [-2., -1., -.5, 0., .25, .5, .75, 1., 1.5, 2., 3., 4., 6., 9., 16.]


def trial(tag, explanation, bundles, **changes):
    params = dict(DEFAULT_PARAMS, **changes.pop("params", {}))
    return dict(tag=tag, hypothesis=explanation, bundles=bundles, params=params,
                **dict(dict(objective="lambdarank", graded=False, endpoint_weight=2,
                            multi_weight=0., name_weight=0., trees=280, patience=35), **changes))


def design(phase, parent=None, draws=18):
    if phase == "features":
        return [
            trial("basic", "Measure ranks and input lengths alone.", ["basic"]),
            trial("context", "Anchor the effect of the original statistics.", BASE),
            trial("cost", "Absolute costs and separation may protect confident exact matches.", BASE+["cost"]),
            trial("shape", "Surface script and size could change how early a completion is useful.", BASE+["shape"]),
            trial("source-backoff", "Source ambiguity and missing n-grams can identify unreliable completions.", BASE+["sources","backoff"]),
            trial("all", "Test the combined observable features.", EXTENDED),
            trial("margin", "Test the extra cost of tracing the base decision margin.", EXTENDED+["margin"]),
            trial("no-char", "Remove character frequencies that may favor frequent homophones.", [b for b in EXTENDED if b!="char"]),
        ]
    if parent is None:
        raise ValueError("a selected parent spec is required after the feature round")
    def variant(tag, hypothesis, **overrides):
        return dict(parent, **dict(tag=tag, hypothesis=hypothesis, **overrides))
    if phase == "targets":
        mixed = dict(multi_weight=2., name_weight=1.)
        return [
            variant("control", "Retain the selected feature-only setting."),
            variant("multi", "Give natural multiple-word commitments gradient mass.", multi_weight=2.),
            variant("names", "Protect context-free names independently.", name_weight=1.),
            variant("mixed", "Jointly fit names and natural multiple-word commitments.", **mixed),
            variant("graded", "Grade early completions by their remaining flick operations.", graded=True, **mixed),
            variant("benefit", "Give larger savings more query weight even when NDCG normalizes the grade.", graded=True, benefit_power=1., **mixed),
            variant("rare", "Increase training mass for multiword spans and names with no left context.", multi_weight=8.,name_weight=6.),
            variant("endpoint1", "Reduce endpoint mass to reward early visibility.", graded=True, endpoint_weight=1, **mixed),
            variant("endpoint5", "Increase endpoint mass to protect exact names.", graded=True, endpoint_weight=5, **mixed),
            variant("xe", "Compare expected NDCG on the same graded commitments.", objective="rank_xendcg", graded=True, **mixed),
            variant("binary", "Compare pointwise balanced positive/negative log loss.", objective="binary", graded=False, **mixed),
        ]
    if phase == "state":
        from ranking import PREVIOUS
        result=[]
        for stateful in (False,True):
            bundles=[b for b in parent["bundles"] if b!="previous"]+(["previous"] if stateful else [])
            v=variant("stateful" if stateful else "stateless","Measure the incremental value of previous-key ranks.",bundles=bundles)
            # Shallow candidates reached iteration 438 of 440 in the capacity search.
            # Let each confirmation seed actually reach its inner-document early stop.
            v["screen_tree_limit"]=parent["trees"]
            v["trees"]=max(640,2*parent["trees"])
            v["patience"]=max(55,parent["patience"])
            if parent.get("features"):
                v["features"]=[f for f in parent["features"] if f not in PREVIOUS]+(PREVIOUS if stateful else [])
            result.append(v)
        return result
    if phase == "refine":
        if not parent.get("gain"): raise ValueError("refinement needs the selected development model's training gain")
        gain=parent["gain"]
        ordered=sorted(gain,key=gain.get,reverse=True)
        core={"exact_rank","completion_rank","is_exact"}
        opts=[variant("control","Keep the best operating point as a control.")]
        for fraction in (.5,.75):
            chosen=set(ordered[:max(4,int(len(ordered)*fraction))])|core
            opts.append(variant(f"prune{int(100*fraction)}","Remove low-gain features and measure the latency/quality tradeoff.",
                                features=[f for f in gain if f in chosen]))
        opts.append(variant("rare-benefit","Weight high-savings prefixes and reinforce natural multiple-word intervals and names.",
                            graded=True,benefit_power=.5,multi_weight=6.,name_weight=4.))
        for trunc in (3,9):
            opts.append(variant(f"cut{trunc}","Retune the size of the top-ranked list near the current optimum.",
                                params=dict(parent["params"],lambdarank_truncation_level=trunc)))
        return opts
    rng = np.random.default_rng(919)
    choices = dict(num_leaves=[7,15,31,47,63,95], max_depth=[3,5,7,9,-1], min_data_in_leaf=[24,48,96,192,384],
                   learning_rate=[.025,.045,.07,.1], max_bin=[31,63,127], feature_fraction=[.65,.8,1.],
                   bagging_fraction=[.7,.85,1.], lambda_l1=[0.,.3,1.,4.], lambda_l2=[0.,1.,4.,12.],
                   lambdarank_truncation_level=[3,5,8,12])
    settings=[variant("control", "Keep the selected objective and feature setting.")]
    for k in range(draws):
        params={key:rng.choice(values).item() for key,values in choices.items()}
        if params["max_depth"]>0:
            params["num_leaves"]=min(params["num_leaves"],2**params["max_depth"])
        settings.append(variant(f"draw-{k:02d}", "Vary capacity, regularization, sampling and truncation together.",
                                params=params, trees=440, patience=44))
    return settings


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def neighbors(spec,number):
    # Alternate capacity, sampling and objective-weight neighborhoods of the current optimum.
    params=spec["params"]
    options=[]
    for sign in (-1,1):
        factor=(1.3 if number<3 else 1.15)**sign
        if number%3==1:
            update=dict(min_data_in_leaf=max(12,round(params["min_data_in_leaf"]*factor)),
                        lambda_l2=max(.1,params["lambda_l2"]+.8*sign))
            changes=dict(params=dict(params,**update))
            reason="Vary leaf support and L2 around the best development setting."
        elif number%3==2:
            changes=dict(params=dict(params,learning_rate=min(.15,max(.012,params["learning_rate"]*factor)),
                                     feature_fraction=min(1.,max(.5,params["feature_fraction"]+.08*sign))))
            reason="Vary shrinkage and feature sampling around the development optimum."
        else:
            changes=dict(multi_weight=max(.25,spec["multi_weight"]*factor),name_weight=max(.25,spec["name_weight"]/factor),
                         benefit_power=max(0.,min(1.5,spec.get("benefit_power",0)+sign*.2)))
            reason="Retune rare-commitment and saved-operation weights near the optimum."
        options.append(dict(spec,**dict(changes,tag=f"local-{number}-{'lo' if sign<0 else 'hi'}",hypothesis=reason)))
    return options


def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    biases=BIASES if args.phase not in ("refine","state") else sorted(set(BIASES+[-.375,-.25,-.125,.125,.375,.625,.875,1.25,2.5]))
    source=dict(matrix=digest(args.matrix/"matrix.json"), dev=digest(args.dev), linear=digest(args.linear),
                names=digest(args.names) if args.names else None, biases=biases, phase=args.phase)
    manifest=args.out/"inputs.json"
    if manifest.exists() and json.loads(manifest.read_text())!=source:
        raise ValueError("refusing to mix search inputs")
    save(manifest,source)
    parent=json.loads(args.parent.read_text(encoding="utf-8-sig")) if args.parent else None
    specs=deque(design(args.phase, parent, args.draws))
    dev=Development(args.dev,args.names,args.linear)
    save(args.out/"baselines.json",dev.baselines)
    best_key=best_spec=None
    rounds=[]
    quiet=0
    while specs:
        setting=specs.popleft()
        if args.only and setting["tag"] not in args.only:
            continue
        for seed in args.seeds:
            spec=dict(setting,seed=seed)
            tag=f"{spec['tag']}-s{seed}"
            folder=args.out/tag
            folder.mkdir(exist_ok=True)
            spec_file=folder/"spec.json"
            if spec_file.exists() and json.loads(spec_file.read_text())!=spec:
                raise ValueError(f"changed spec in {tag}")
            save(spec_file,spec)
            model=folder/"fit"/"model.txt"
            status=folder/"fit"/"fit.json"
            log=folder/"fit.log"
            if not status.exists():
                # A failed attempt is retained separately. Reuse completed earlier trials.
                if model.parent.exists():
                    i=1
                    while (folder/f"failed-{i}").exists(): i+=1
                    model.parent.rename(folder/f"failed-{i}")
                    if log.exists(): shutil.move(log,folder/f"failed-{i}"/"fit.log")
                command=[sys.executable,str(Path(__file__).with_name("train_trial.py")),"--matrix",
                         str(args.matrix),"--spec",str(spec_file),"--out",str(model.parent),"--device",args.device]
                with log.open("w",encoding="utf-8") as f:
                    subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)
            if args.require_gpu_substring and args.require_gpu_substring not in log.read_text(encoding="utf-8",errors="replace"):
                raise ValueError(f"missing expected GPU confirmation ({args.require_gpu_substring}) for {tag}")
            output=folder/"development.json"
            if not output.exists():
                result=dev.evaluate(model,biases)
                result.update(model_sha256=digest(model),spec_sha256=digest(spec_file))
                save(output,result)
            result=json.loads(output.read_text())
            point=result["frontier"]["0.0015"]
            print(f"{tag} word_ops={point['word']['ops100']:.3f} push={point['word']['push']:.4%} "
                  f"multi_ops={point['multi']['ops100']:.3f} bias={point['bias']}",flush=True)
            key=priority(point,dev.baselines["0.0015"]["B+"],dev.ref,.0015)
            if best_key is None or key<best_key: best_key,best_spec=key,setting
        if args.phase=="refine" and not args.only and not specs:
            prior=rounds[-1] if rounds else None
            delta=None if not prior else prior["penalized_ops100"]-best_key[1]
            if prior:
                quiet=quiet+1 if delta<.10 and best_key[0]>=prior["quality_excess"] else 0
            rounds.append(dict(round=len(rounds),tag=best_spec["tag"],quality_excess=best_key[0],
                               penalized_ops100=best_key[1],improvement=delta,quiet_rounds=quiet))
            save(args.out/"plateau.json",dict(material_ops100=.10,required_quiet_rounds=2,rounds=rounds))
            if quiet<2:
                if len(rounds)>9: raise RuntimeError("development still improving: review before freezing")
                specs.extend(neighbors(best_spec,len(rounds)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("matrix","dev","linear","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--names",type=Path)
    p.add_argument("--parent",type=Path)
    p.add_argument("--seeds",type=int,nargs="+",default=[17])
    p.add_argument("--phase",choices=["features","targets","tune","refine","state"],required=True)
    p.add_argument("--draws",type=int,default=18)
    p.add_argument("--only",nargs="+")
    p.add_argument("--device",choices=["gpu","cpu"],default="gpu")
    p.add_argument("--require-gpu-substring",default="",help="optional substring required in each training log (e.g. 'Using GPU Device:')")
    run(p.parse_args())
