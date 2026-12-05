"""Tune an additive statistics rule against the same replay and displacement caps as the trees."""
import argparse
import json
from pathlib import Path

import numpy as np

from develop import PROTOCOL, gates
from evaluate import Replay, sweep_rules
from ranking import Rule


TERMS = ("log_uni", "log_word2", "log_word3", "log_char2", "log_char3", "log_char4",
         "exact_cost_gap_per_1000", "completion_cost_gap_per_1000", "exact_bias")
LIMITS = (0.0005, 0.001, 0.0015, PROTOCOL["max_conditional_exact_displacement"])


def statistics_terms(x):
    terms = np.empty((len(x), len(TERMS)), dtype=np.float64)
    terms[:, :6] = x[:, 6:12]
    terms[:, 6:8] = np.nan_to_num(x[:, 14:16], nan=0) / 1000
    terms[:, 8] = x[:, 4]
    return terms


def scores(base_scores, terms, weights):
    return base_scores + np.einsum("ij,j->i", terms, weights)


def criterion(row, reference, limit):
    excess = (max(0., row["push"] - limit)
              + max(0., reference["top1"] - PROTOCOL["max_endpoint_top1_loss"] - row["top1"])
              + max(0., reference["top3"] - PROTOCOL["max_endpoint_top3_loss"] - row["top3"]))
    return (excess, row["ops100"], row["push"], -row["top1"], row["reserve"])


def optimize(data, rule, reference, trials, random_starts):
    terms = statistics_terms(data.x)
    base = data.rule_scores(rule)
    tested = {}
    def evaluate(weights):
        key = tuple(np.round(weights, 8))
        if key not in tested:
            raw, post, _ = data.orders(scores(base, terms, key))
            tested[key] = [dict(weights=list(map(float, key)), reserve=protect, **data.metrics(order))
                           for protect, order in ((False,raw),(True,post))]
            trials.extend(tested[key])
        return tested[key]

    # Anchor (all zeroes) exactly reproduces B. Seed other starts using independent
    # coefficients for word statistics, character statistics, costs and the exact source.
    zero = np.zeros(len(TERMS))
    evaluate(zero)
    scales = np.array([.3,.4,.5,.18,.18,.18,.45,.45,2.])
    for i in range(len(TERMS)):
        for direction in (-1,1):
            w = zero.copy()
            w[i] = direction*scales[i]
            evaluate(w)
    rng = np.random.default_rng(24601)
    for _ in range(random_starts):
        evaluate(rng.normal(size=len(TERMS))*scales)
    for limit in reversed(LIMITS):
        best = min(trials, key=lambda row:criterion(row,reference,limit))
        for factor in (1.,.4,.15):
            for _ in range(3):
                changed = False
                for i in range(len(TERMS)):
                    w = np.array(best["weights"])
                    local = [best]
                    for sign in (-1,1):
                        point = w.copy()
                        point[i] += sign*factor*scales[i]
                        local.extend(evaluate(point))
                    winner = min(local, key=lambda row:criterion(row,reference,limit))
                    if criterion(winner,reference,limit) < criterion(best,reference,limit):
                        best, changed = winner, True
                if not changed: break
        print(f"limit={limit:.4%} tried={len(tested)} ops100={best['ops100']:.3f} push={best['push']:.4%}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--b-grid", type=Path, help="use a B grid scored on this same development pool")
    p.add_argument("--random-starts", type=int, default=96)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    data=Replay(args.dev)
    a=data.metrics(data.a_rank)
    grid=json.loads(args.b_grid.read_text()) if args.b_grid else sweep_rules(data)
    anchor=min((r for r in grid if gates(r,a)),key=lambda r:criterion(r,a,LIMITS[-1]))
    rule=Rule(**anchor["rule"])
    raw, post, _ = data.orders(data.rule_scores(rule))
    actual=data.metrics(post if anchor["reserve"] else raw)
    if actual!= {k:anchor[k] for k in actual}: raise ValueError("B grid does not reproduce on the supplied dev")
    # The train matrix uses only the basic rule for its previous-keystroke features.
    # Publish it before the independent linear-coefficient search.
    temp_anchor=args.out/"anchor.partial"
    temp_anchor.write_text(json.dumps(anchor["rule"],indent=2),encoding="utf-8")
    temp_anchor.replace(args.out/"anchor.json")
    (args.out/"basic-grid.json").write_text(json.dumps(grid,indent=1),encoding="utf-8")
    trials=[]
    anchors = {}
    for limit in LIMITS:
        entry = min(grid, key=lambda r:criterion(r,a,limit))
        anchors[Rule(**entry["rule"])] = entry
    for candidate in anchors:
        local = []
        optimize(data,candidate,a,local,args.random_starts)
        for point in local:
            point["rule"] = anchors[candidate]["rule"]
        trials.extend(local)
    frontier={}
    for limit in LIMITS:
        frontier[str(limit)] = {name:min(rows,key=lambda r:criterion(r,a,limit))
                                for name,rows in (("B",grid),("B+",trials))}
    output=dict(terms=TERMS,A=a,anchor=anchor,limits=frontier)
    for name, value in (("selection",output),("linear-grid",trials)):
        (args.out/(name+".json")).write_text(json.dumps(value,indent=1),encoding="utf-8")


if __name__=="__main__": main()
