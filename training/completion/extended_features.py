"""Observable candidate and strip features for the second development search."""
from functools import lru_cache
import math


COST = ["exact_cost", "dictionary_cost", "exact_cost_per_kana", "dictionary_cost_per_kana",
        "second_minus_first_exact_cost", "first_minus_second_rule_score", "base_decision_margin"]
SHAPE = ["surface_length", "han_fraction", "hiragana_fraction", "katakana_fraction", "latin_digit_fraction",
         "full_reading_length", "typed_fraction"]
SOURCES = ["exact_count", "completion_count", "exact_and_completion"]
BACKOFF = ["log_bigram_minus_unigram", "log_trigram_minus_bigram", "word_bigram_seen",
           "word_trigram_seen", "has_left", "sentence_start"]
EXTRA = COST + SHAPE + SOURCES + BACKOFF


@lru_cache(maxsize=65536)
def shape(surface):
    n = len(surface)
    han = hiragana = katakana = latin = 0
    for ch in surface:
        cp = ord(ch)
        if (0x3400 <= cp <= 0x4dbf or 0x4e00 <= cp <= 0x9fff or 0xf900 <= cp <= 0xfaff
                or 0x20000 <= cp <= 0x2fa1f or 0x30000 <= cp <= 0x323af):
            han += 1
        elif 0x3040 <= cp <= 0x309f:
            hiragana += 1
        elif 0x30a0 <= cp <= 0x30ff or 0xff66 <= cp <= 0xff9f:
            katakana += 1
        elif (ch.isascii() and ch.isalnum() or 0xff10 <= cp <= 0xff19
                or 0xff21 <= cp <= 0xff3a or 0xff41 <= cp <= 0xff5a):
            latin += 1
    return n, han/max(n,1), hiragana/max(n,1), katakana/max(n,1), latin/max(n,1)


def append_features(rows, pool, scores, left, typed):
    exact = sorted((c["exact"], i) for i,c in enumerate(pool) if c["exact"])
    cost_gap = score_gap = margin = math.nan
    if exact:
        first = exact[0][1]
        margin = pool[first].get("baseDecisionMargin", math.nan)
        if len(exact) >= 2:
            second = exact[1][1]
            cost_gap = pool[second]["exactCost"] - pool[first]["exactCost"]
            score_gap = scores[first] - scores[second]
    completions = sum(bool(c["completion"]) for c in pool)
    for row,c in zip(rows,pool,strict=True):
        e, p = bool(c["exact"]), bool(c["completion"])
        e_cost = c["exactCost"] if e else math.nan
        d_cost = c["cost"] if p else math.nan
        reading_length = len(c["reading"]) if p else typed
        uni, bi, tri = c["context"][:3]
        row.extend([e_cost, d_cost, e_cost/typed, d_cost/reading_length, cost_gap, score_gap, margin,
                    *shape(c["surface"]), reading_length, typed/reading_length,
                    len(exact), completions, e and p, bi-uni, tri-bi, bi>0, tri>0, bool(left),
                    not left or left[-1] in "。！？!?\n"])
