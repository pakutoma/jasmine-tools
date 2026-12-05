# -*- coding: utf-8 -*-
"""Deterministic POS mapping from SudachiDict / NEologd (IPAdic) to Mozc id.def (0..2671).

All target (lid, rid) pairs are verified to exist as diagonal (id, id) entries in
pos_table.tsv / pos_table.dat so no POS re-indexing is required.

Third-party specification references (independent mapping implementation):
  - Mozc id.def POS ID taxonomy: https://github.com/google/mozc (BSD-3-Clause, Copyright Google Inc.)
  - SudachiDict POS tagset: https://github.com/WorksApplications/SudachiDict (Apache-2.0)
  - mecab-ipadic-NEologd (IPAdic POS tagset): https://github.com/neologd/mecab-ipadic-neologd (Apache-2.0)
"""

# NEologd (IPAdic POS1..POS4) -> id.def ID
NEOLOGD_POS_MAP = {
    ("名詞", "固有名詞", "一般", "*"): 1920,
    ("名詞", "固有名詞", "人名", "一般"): 1921,
    ("名詞", "固有名詞", "人名", "名"): 1922,
    ("名詞", "固有名詞", "人名", "姓"): 1923,
    ("名詞", "固有名詞", "地域", "一般"): 1924,
    ("名詞", "固有名詞", "組織", "*"): 1929,
    ("名詞", "一般", "*", "*"): 1851,
    ("名詞", "サ変接続", "*", "*"): 1841,
}

# Sudachi (POS1, POS2, POS3, POS4) -> id.def ID for non-inflecting categories
SUDACHI_STATIC_POS_MAP = {
    ("名詞", "普通名詞", "一般", "*"): 1851,          # 名詞,一般,*,*,*,*,*
    ("名詞", "普通名詞", "サ変可能", "*"): 1841,      # 名詞,サ変接続,*,*,*,*,*
    ("名詞", "普通名詞", "形状詞可能", "*"): 1931,    # 名詞,形容動詞語幹,*,*,*,*,*
    ("名詞", "普通名詞", "サ変形状詞可能", "*"): 1841,# 名詞,サ変接続,*,*,*,*,*
    ("名詞", "普通名詞", "副詞可能", "*"): 1909,      # 名詞,副詞可能,*,*,*,*,*
    ("名詞", "普通名詞", "助数詞可能", "*"): 1851,    # 名詞,一般,*,*,*,*,*
    ("名詞", "固有名詞", "一般", "*"): 1920,          # 名詞,固有名詞,一般,*,*,*,*
    ("名詞", "固有名詞", "人名", "一般"): 1921,       # 名詞,固有名詞,人名,一般,*,*,*
    ("名詞", "固有名詞", "人名", "名"): 1922,         # 名詞,固有名詞,人名,名,*,*,*
    ("名詞", "固有名詞", "人名", "姓"): 1923,         # 名詞,固有名詞,人名,姓,*,*,*
    ("名詞", "固有名詞", "地名", "一般"): 1924,       # 名詞,固有名詞,地域,一般,*,*,*
    ("名詞", "固有名詞", "地名", "国"): 1928,         # 名詞,固有名詞,地域,国,*,*,*
    ("名詞", "数詞", "*", "*"): 2046,                 # 名詞,数,漢数字,*,*,*,* (exists in pos_table)
    ("形状詞", "一般", "*", "*"): 1931,               # 名詞,形容動詞語幹,*,*,*,*,*
    ("形状詞", "タリ", "*", "*"): 1931,               # 名詞,形容動詞語幹,*,*,*,*,*
    ("副詞", "*", "*", "*"): 12,                      # 副詞,一般,*,*,*,*,*
    ("感動詞", "一般", "*", "*"): 2591,               # 感動詞,*,*,*,*,*,*
    ("接続詞", "*", "*", "*"): 2593,                  # 接続詞,*,*,*,*,*,*
    ("連体詞", "*", "*", "*"): 2659,                  # 連体詞,*,*,*,*,*,*
    ("代名詞", "*", "*", "*"): 1899,                  # 名詞,代名詞,一般,*,*,*,*
    ("接頭辞", "*", "*", "*"): 2600,                  # 接頭詞,名詞接続,*,*,*,*,*
    ("接尾辞", "名詞的", "一般", "*"): 1949,          # 名詞,接尾,一般,*,*,*,*
    ("接尾辞", "名詞的", "助数詞", "*"): 2011,        # 名詞,接尾,助数詞,*,*,*,*
    ("接尾辞", "名詞的", "副詞可能", "*"): 2000,      # 名詞,接尾,副詞可能,*,*,*,*
    ("接尾辞", "名詞的", "サ変可能", "*"): 1949,      # 名詞,接尾,一般,*,*,*,*
    ("接尾辞", "形状詞的", "*", "*"): 2028,           # 名詞,接尾,形容動詞語幹,*,*,*,*
}

# Excluded conjugation forms / subtypes for Sudachi verbs & adjectives
EXCLUDED_INFLECTION_SUBSTRINGS = (
    "撥音便",
    "省略",
    "ク語法",
    "補助",
    "未然形-セ",
    "未然形-サ",
    "キ接続",
    "終止形-ウ音便",
    "連体形-ウ音便",
    "終止形-融合",
    "連体形-イ音便",
)

# 動詞,一般 (五段汎用: 833..842, 一段: 645..701, サ変: 617..626, カ変: 579..595)
GODAN_POS6_MAP = {
    "終止形-一般": 837,     # 基本形
    "連体形-一般": 837,     # 基本形
    "未然形-一般": 839,     # 未然形
    "意志推量形": 838,      # 未然ウ接続
    "連用形-一般": 842,     # 連用形
    "連用形-促音便": 841,   # 連用タ接続
    "連用形-イ音便": 841,   # 連用タ接続
    "連用形-ウ音便": 841,   # 連用タ接続
    "仮定形-一般": 833,     # 仮定形
    "仮定形-融合": 834,     # 仮定縮約１
    "連用形-融合": 834,     # 仮定縮約１
    "命令形": 836,          # 命令ｅ
}

ICHIDAN_POS6_MAP = {
    "終止形-一般": 680,     # 基本形
    "連体形-一般": 680,     # 基本形
    "未然形-一般": 694,     # 未然形
    "意志推量形": 687,      # 未然ウ接続
    "連用形-一般": 701,     # 連用形
    "仮定形-一般": 645,     # 仮定形
    "仮定形-融合": 652,     # 仮定縮約１
}

SAHEN_POS6_MAP = {
    "終止形-一般": 621,     # サ変,基本形
    "連体形-一般": 621,     # サ変,基本形
    "未然形-一般": 623,     # サ変,未然形
    "意志推量形": 622,      # サ変,未然ウ接続
    "連用形-一般": 626,     # サ変,連用形
    "連用形-促音便": 625,   # サ変,連用タ接続
    "仮定形-一般": 617,     # サ変,仮定形
    "仮定形-融合": 618,     # サ変,仮定縮約１
}

KAHEN_POS6_MAP = {
    "終止形-一般": 585,     # カ変・クル,基本形
    "連体形-一般": 585,     # カ変・クル,基本形
    "未然形-一般": 589,     # カ変・クル,未然形
    "意志推量形": 587,      # カ変・クル,未然ウ接続
    "連用形-一般": 593,     # カ変・クル,連用形
    "仮定形-一般": 579,     # カ変・クル,仮定形
    "仮定形-融合": 581,     # カ変・クル,仮定縮約１
}

# 形容詞,一般 (アウオ段: 2393..2454, イ段: 2461..2472)
ADJ_AUO_POS6_MAP = {
    "終止形-一般": 2425,    # 基本形
    "連体形-一般": 2425,    # 基本形
    "連用形-一般": 2454,    # 連用テ接続
    "連用形-促音便": 2449,  # 連用タ接続
    "連用形-ウ音便": 2444,  # 連用ゴザイ接続
    "仮定形-一般": 2398,    # 仮定形
    "仮定形-融合": 2403,    # 仮定縮約１
    "意志推量形": 2434,     # 未然ウ接続
    "語幹-一般": 2393,      # ガル接続
    "命令形": 2420,         # 命令ｅ
    "未然形-一般": 2439,    # 未然ヌ接続
}

ADJ_I_POS6_MAP = {
    "終止形-一般": 2467,    # 基本形
    "連体形-一般": 2467,    # 基本形
    "連用形-一般": 2472,    # 連用テ接続
    "連用形-促音便": 2471,  # 連用タ接続
    "連用形-ウ音便": 2470,  # 連用ゴザイ接続
    "仮定形-一般": 2462,    # 仮定形
    "仮定形-融合": 2464,    # 仮定縮約２
    "意志推量形": 2468,     # 未然ウ接続
    "語幹-一般": 2461,      # ガル接続
    "命令形": 2466,         # 命令ｅ
    "未然形-一般": 2469,    # 未然ヌ接続
}


def map_sudachi_pos(pos1: str, pos2: str, pos3: str, pos4: str, pos5: str, pos6: str, surface: str) -> int | None:
    """Map Sudachi POS1..6 to a Mozc id.def POS ID, or return None if excluded."""
    static_id = SUDACHI_STATIC_POS_MAP.get((pos1, pos2, pos3, pos4))
    if static_id is not None:
        return static_id

    if pos1 == "動詞" and pos2 == "一般":
        if pos5.startswith("文語"):
            return None
        if any(sub in pos6 for sub in EXCLUDED_INFLECTION_SUBSTRINGS):
            return None
        if pos6 == "意志推量形" and surface.endswith("っ"):
            return None

        if pos5.startswith("五段-"):
            if pos5 == "五段-カ行" and pos6 == "連用形-イ音便":
                return 726
            return GODAN_POS6_MAP.get(pos6)
        if pos5.startswith("上一段-") or pos5.startswith("下一段-"):
            if pos6 == "命令形":
                return 673 if surface.endswith("よ") else 666
            return ICHIDAN_POS6_MAP.get(pos6)
        if pos5 == "サ行変格":
            if pos6 == "命令形":
                return 620 if surface.endswith("よ") else 619
            return SAHEN_POS6_MAP.get(pos6)
        if pos5 == "カ行変格":
            if pos6 == "命令形":
                return 591 if surface.endswith("よ") else 590
            return KAHEN_POS6_MAP.get(pos6)
        return None

    if pos1 == "形容詞" and pos2 == "一般":
        if pos5 != "形容詞":
            return None
        if any(sub in pos6 for sub in EXCLUDED_INFLECTION_SUBSTRINGS):
            return None
        # Distinguish イ段 (e.g. 美しい/し) vs アウオ段
        is_shiku = (
            surface.endswith("しい")
            or surface.endswith("しく")
            or surface.endswith("しかっ")
            or surface.endswith("しかろ")
            or surface.endswith("しけれ")
            or surface.endswith("しゅ")
        )
        tbl = ADJ_I_POS6_MAP if is_shiku else ADJ_AUO_POS6_MAP
        return tbl.get(pos6)

    return None


def map_neologd_pos(pos1: str, pos2: str, pos3: str, pos4: str) -> int | None:
    """Map NEologd IPAdic POS1..4 to a Mozc id.def POS ID, or return None if excluded."""
    return NEOLOGD_POS_MAP.get((pos1, pos2, pos3, pos4))


def pos_group_of(pid: int) -> str:
    """Coarse POS group for corpus-frequency regression & cost bounds."""
    if pid == 1920:
        return "PROPER_GENERAL"
    if pid in (1921, 1922, 1923):
        return "PROPER_PERSON"
    if pid in (1924, 1928):
        return "PROPER_PLACE"
    if pid == 1929:
        return "PROPER_ORG"
    if pid in (1841, 1851, 1909, 1931, 1949, 2000, 2011, 2028, 2046, 1899):
        return "NOUN_GENERAL"
    if 577 <= pid <= 856:
        return "VERB"
    if 2391 <= pid <= 2472:
        return "ADJ"
    if pid in (12, 16):
        return "ADV"
    return "OTHER"
