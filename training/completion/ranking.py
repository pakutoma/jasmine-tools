"""Ranking and feature extraction shared by training, replay, and interactive inference."""
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Rule:
    insertion: float = 0.8
    source_rank: float = 1.
    input_bonus: float = 0.25
    length_cost: float = 0.5
    logarithmic: bool = False
    history_insertion: float = 0.
    history_recency: float = 0.25
    history_length: float = 0.5

    def score(self, candidate, length):
        exact = candidate["exact"] or math.inf
        comp = math.inf
        if rank := candidate["completion"]:
            extra = len(candidate["reading"]) - length
            if self.logarithmic:
                extra = math.log1p(extra)
            comp = self.insertion + self.source_rank * (rank - 1) + self.length_cost * extra - self.input_bonus * min(length-3, 5)
        hist = math.inf
        if recency := candidate.get("historyRank",0):
            hist = self.history_insertion + self.history_recency * math.log1p(recency-1) + self.history_length * (len(candidate["historyReading"])-length)
        return -min(exact, comp, hist)


BASIC = ["exact_rank", "completion_rank", "input_length", "completion_length", "is_exact", "is_completion"]
CONTEXT = ["log_uni", "log_word2", "log_word3", "log_char2", "log_char3", "log_char4",
           "left_length", "pool_size", "exact_cost_gap", "completion_cost_gap"]
PREVIOUS = ["previous_rank", "rank_change", "new_surface", "became_exact"]
HISTORY = ["history_rank", "history_length", "history_exact"]


def observed_candidates(step, minimum):
    if len(step["input"]) >= minimum:
        return step["candidates"]
    # A duplicate surface may still be displayed by the exact converter.
    pool = []
    for c in step["candidates"]:
        hist_exact = c.get("historyReading")==step["input"]
        if c["exact"] or hist_exact:
            pool.append(dict(c,completion=0,readings=[],reading=None,cost=None,
                             historyRank=c.get("historyRank",0) if hist_exact else 0))
    return pool


def reserve_exact(order, pool, length):
    def priority(c):
        if c["exact"]:
            return (0,c["exact"])
        if c.get("historyRank") and len(c["historyReading"])==length:
            return (1,c["historyRank"])
        return (2,0)

    if any(priority(pool[k])[0]<2 for k in order[:3]):
        return order
    exact = [i for i in order if priority(pool[i])[0]<2]
    if not exact:
        return order
    k = min(exact, key=lambda i:priority(pool[i]))
    others = [i for i in order if i != k]
    return others[:2] + [k] + others[2:]


class PrefixFeatures:
    def __init__(self, rule, minimum=3, extended=False):
        self.rule = rule
        self.minimum = minimum
        self.extended = extended
        self.reset()

    def reset(self):
        self.previous = {}
        self.current = {}
        self.input = ""
        self.left = None

    def step(self, left, step):
        text = step["input"]
        if text != self.input or left != self.left:
            if text[:-1] == self.input and left == self.left:
                self.previous = self.current
            else:
                self.reset()
            self.input, self.left = text, left
        pool = observed_candidates(step,self.minimum)
        scores = [self.rule.score(c,len(text)) for c in pool]
        order = sorted(range(len(pool)), key=lambda i:-scores[i])
        ranks = {i:r for r,i in enumerate(order,1)}
        exact_cost = min((c["exactCost"] for c in pool if c["exact"]), default=0)
        completion_cost = min((c["cost"] for c in pool if c["completion"]), default=0)
        features = []
        for i,c in enumerate(pool):
            e,p = c["exact"],c["completion"]
            prev = self.previous.get(c["surface"])
            row = [e or np.nan, p or np.nan, len(text), len(c["reading"])-len(text) if p else 0,
                   bool(e),bool(p),*c["context"],len(left),len(pool),
                   c["exactCost"]-exact_cost if e else np.nan, c["cost"]-completion_cost if p else np.nan,
                   prev[0] if prev else np.nan, prev[0]-ranks[i] if prev else np.nan,
                   prev is None, bool(prev and prev[1] and not prev[2] and e)]
            history = c.get("historyRank",0)
            extension = len(c["historyReading"])-len(text) if history else 0
            features.append(row+[history or np.nan, extension, bool(history and extension==0)])
        if self.extended and pool:
            from extended_features import append_features
            append_features(features, pool, scores, left, len(text))
        self.current = {c["surface"]:(ranks[i],c["completion"],c["exact"]) for i,c in enumerate(pool)}
        return pool, features


def names(variant):
    if variant.endswith("_history"):
        return names(variant.removesuffix("_history")) + HISTORY
    if variant == "C":
        return BASIC
    exclude = {"D0_no_word": CONTEXT[:3], "D0_no_char": CONTEXT[3:6],
               "D0_no_gap": CONTEXT[-2:]}
    if variant not in ("D0","D1") and variant not in exclude:
        raise ValueError(f"unknown variant {variant}")
    return BASIC + [n for n in CONTEXT if n not in exclude.get(variant,())] + (PREVIOUS if variant=="D1" else [])


def indices(variant):
    full = BASIC + CONTEXT + PREVIOUS + HISTORY
    return [full.index(n) for n in names(variant)]
