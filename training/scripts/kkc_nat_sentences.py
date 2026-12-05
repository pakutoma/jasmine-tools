# -*- coding: utf-8 -*-
"""JasmineConversion の統計を作り直すための、FineWeb-2 の自然な文 (語で選ばずに無作為に抜いた文) を取り出す。

床 200 の読み付け (統計のコーパス) は「学習データで 200 回に満たない語を含む文」を選んだもので、珍しい語ほど多めに数えられる
(自然な回数で 500 倍ある差がコーパスでは 8 倍に縮む)。ユーザー「1で」(10/20): 自然な文から統計を作り直す。

- ファイル: 床 200 (と評価・学習の文) を取った 8 ファイルは使わず、FILES の 5 ファイルから取る。
- 文書の id のハッシュで RATE 分の 1 の文書を取り、文に分ける (床 200 の fineweb_sentences.py と同じ: 改行と 。！？!? の後ろで区切り、
  前後の空白を除き、512 字以下)。仮名か漢字を含む文だけ。
- 正規化: 空白を除き、記号・句読点は、読み上げられる記号 (jasmine_conversion_sources.READ_SYMBOLS) と日本語の句読点・かっこ (KEEP) だけを残す
  (床 200 のコーパスは読みに出てくる記号を残している。読みがないので、読みに出やすいものを決め打ちで残す)。
- 同じ文は 1 つにする。評価・学習の文 (eval_src / train_src) と同じ表記の文は除く。
出力: .tmp/kkc/corpus_nat/sentences.tsv (id \t 正規化した表記)、summary.json
使い方 (pyarrow の入った Python): python tools/kkc_nat_sentences.py
"""
import hashlib
import json
import os
import re
import sys
import unicodedata
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.environ.get('FINEWEB2_TRAIN_DIR', os.path.join(ROOT, '.tmp', 'fineweb-2', 'jpn_Jpan', 'train'))
OUT = os.path.join(ROOT, '.tmp', 'kkc', 'corpus_nat')
SAMPLES = os.path.join(ROOT, '.tmp', 'kkc', 'samples')
FILES = ('000_00010', '001_00020', '002_00005', '003_00015', '004_00030')
RATE = 5
READ_SYMBOLS = set('%％&＆+＋=＝℃°×÷#＃@＠$＄¥￥〜~')
KEEP = set('、。，．・「」『』（）【】！？…ー')
JA = re.compile(r'[぀-ヿ一-鿿㐀-䶿々〆]')
SPLIT = re.compile(r'(?<=[。！？!?])|\n')
MAX_RUNES = 512


def normalize(raw):
    out = []
    for ch in raw:
        if ch.isspace():
            continue
        if unicodedata.category(ch)[0] in 'PS' and ch not in READ_SYMBOLS and ch not in KEEP:
            continue
        out.append(ch)
    return ''.join(out)


def take(name):
    import pyarrow.parquet as pq
    path = os.path.join(SOURCE, name + '.parquet')
    part = os.path.join(OUT, f'part_{name}.tsv')
    out = open(part, 'w', encoding='utf-8', newline=chr(10))
    n = 0
    doc = 0
    f = pq.ParquetFile(path)
    for batch in f.iter_batches(columns=['text'], batch_size=2000):
        for text in batch.column(0).to_pylist():
            key = f'{name}:{doc}'
            doc += 1
            if int(hashlib.md5(key.encode()).hexdigest(), 16) % RATE:
                continue
            for k, s in enumerate(SPLIT.split(text)):
                s = s.strip()
                if not s or len(s) > MAX_RUNES or not JA.search(s):
                    continue
                t = normalize(s)
                if t:
                    out.write(f'nat:{key}:{k}' + chr(9) + t + chr(10))
                    n += 1
    out.close()
    print(f'{name} documents {doc} sentences {n}', flush=True)
    return part


def main():
    os.makedirs(OUT, exist_ok=True)
    exclude = set()
    for src in ('eval_src', 'train_src'):
        for line in open(os.path.join(SAMPLES, f'{src}.jsonl'), encoding='utf-8'):
            exclude.add(json.loads(line)['norm'])
    with Pool(len(FILES)) as pool:
        parts = pool.map(take, FILES)
    seen = set()
    n = dup = excl = 0
    with open(os.path.join(OUT, 'sentences.tsv'), 'w', encoding='utf-8', newline='\n') as f:
        for part in parts:
            for line in open(part, encoding='utf-8'):
                sid, s = line.rstrip(chr(10)).split(chr(9), 1)
                h = hashlib.blake2b(s.encode(), digest_size=8).digest()
                if h in seen:
                    dup += 1
                    continue
                seen.add(h)
                if s in exclude:
                    excl += 1
                    continue
                f.write(f'{sid}\t{s}\n')
                n += 1
    summary = {'files': FILES, 'rate': RATE, 'sentences': n, 'duplicates': dup, 'excluded_eval_train': excl}
    json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
    for part in parts:
        os.remove(part)
    print(summary)


if __name__ == '__main__':
    sys.exit(main())
