# -*- coding: utf-8 -*-
"""JasmineConversion の学習と評価の元の文を、統計に使っていない自然な文から絞り込みなしで取り直す (docs/PLAN-kkc-b-unbiased-regions-20261111.md §3)。

今までの学習の文 (nat_*_src.jsonl) は、16 字以上で床 200 の対象の語を含む文に絞ってあり、しかも統計 (corpus_natfull) の文の一部だった。
ここでは:
- 統計と同じ 5 ファイル (kkc_nat_sentences.FILES) の、統計に使っていない文書 (md5(ファイル:文書) % RATE != 0) から取る。
- 文の区切り・条件は kkc_nat_sentences と同じ (改行と 。！？!? の後ろ、512 字以下、仮名か漢字を含む)。字数の下限と語での絞り込みはしない。
- 文書は 1/DOC_RATE をハッシュで選び、1 文書から最大 PER_DOC 文 (ハッシュで選ぶ)。学習と評価は文書のハッシュで分ける (評価 1/EVAL_RATE)。
- 統計の文 (corpus_nat/sentences.tsv) と同じ正規化表記の文と、選んだ文どうしの重複は外す。
- 文のハッシュの順に、学習 TRAIN 文・評価 EVAL 文を取る。

  extract: 文を選び、.tmp/kkc/natreg/sentences.jsonl (id, raw, split) と読みの入力 READ\\inputs\\chunk_NNN.jsonl (id, raw) を書く。
  sources: 読み (READ\\outputs) と合わせて samples/natreg_src.jsonl (学習)・natreg_eval_src.jsonl (評価) を書く
           (id, raw, norm, kana, targets=[], heldout=[]。norm は jasmine_conversion_sources.normalize)。

使い方: py tools/kkc_natreg_sentences.py extract   (pyarrow の入った Python)
        py tools/kkc_natreg_sentences.py sources
"""
import hashlib
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kkc_nat_sentences import FILES, JA, MAX_RUNES, RATE, SOURCE, SPLIT, normalize as stats_normalize  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KKC = os.path.join(ROOT, '.tmp', 'kkc')
OUT = os.path.join(KKC, 'natreg')
SAMPLES = os.path.join(KKC, 'samples')
STATS_SENTENCES = os.path.join(KKC, 'corpus_nat', 'sentences.tsv')
READ = os.environ.get('KKC_NATREG_READ_DIR', os.path.join(KKC, 'natreg_read'))
DOC_RATE = 200
EVAL_RATE = 5
PER_DOC = 3
TRAIN = 30_000
EVAL = 10_000
CHUNK = 20_000


def h(tag, s):
    return int.from_bytes(hashlib.blake2b((tag + ':' + s).encode('utf-8'), digest_size=8).digest(), 'little')


def in_stats(key):
    """kkc_nat_sentences.take が取った文書 (統計の文書) か。"""
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % RATE == 0


def take(name):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(os.path.join(SOURCE, name + '.parquet'))
    out = []
    doc = 0
    docs = 0
    for g in range(f.metadata.num_row_groups):
        texts = f.read_row_group(g, columns=['text']).column(0).to_pylist()
        for text in texts:
            key = f'{name}:{doc}'
            doc += 1
            if in_stats(key) or h('natreg:doc', key) % DOC_RATE:
                continue
            docs += 1
            split = 'eval' if h('natreg:split', key) % EVAL_RATE == 0 else 'train'
            cands = []
            for k, s in enumerate(SPLIT.split(text)):
                s = s.strip()
                if not s or len(s) > MAX_RUNES or not JA.search(s):
                    continue
                t = stats_normalize(s)
                if t:
                    sid = f'natreg:{key}:{k}'
                    cands.append((h('natreg:sent', sid), sid, s, t))
            cands.sort()
            for _, sid, s, t in cands[:PER_DOC]:
                out.append((sid, split, s, t))
    print(f'{name} documents {doc} picked {docs} sentences {len(out)}', flush=True)
    return out


def cmd_extract():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(READ, 'inputs'), exist_ok=True)
    with Pool(len(FILES)) as pool:
        parts = pool.map(take, FILES)
    rows = [r for p in parts for r in p]
    print('candidates', len(rows), flush=True)
    # 選んだ文どうしの重複 (正規化表記が同じ) は、文のハッシュの小さいほうを残す
    rows.sort(key=lambda r: h('natreg:order', r[0]))
    seen, uniq = set(), []
    for r in rows:
        if r[3] in seen:
            continue
        seen.add(r[3])
        uniq.append(r)
    # 統計の文と同じ正規化表記の文を外す
    hit = set()
    with open(STATS_SENTENCES, encoding='utf-8') as f:
        for line in f:
            t = line.rstrip('\n').split('\t', 1)[1]
            if t in seen:
                hit.add(t)
    kept = [r for r in uniq if r[3] not in hit]
    print(f'unique {len(uniq)} in_stats {len(uniq) - len(kept)} kept {len(kept)}', flush=True)
    train = [r for r in kept if r[1] == 'train'][:TRAIN]
    ev = [r for r in kept if r[1] == 'eval'][:EVAL]
    assert len(train) == TRAIN and len(ev) == EVAL, (len(train), len(ev))
    chosen = train + ev
    with open(os.path.join(OUT, 'sentences.jsonl'), 'w', encoding='utf-8', newline='\n') as f:
        for sid, split, s, _ in chosen:
            f.write(json.dumps(dict(id=sid, raw=s, split=split), ensure_ascii=False) + '\n')
    for k in range(0, len(chosen), CHUNK):
        with open(os.path.join(READ, 'inputs', f'chunk_{k // CHUNK:03d}.jsonl'), 'w', encoding='utf-8', newline='\n') as f:
            for sid, _, s, _ in chosen[k:k + CHUNK]:
                f.write(json.dumps(dict(id=sid, raw=s), ensure_ascii=False) + '\n')
    lens = sorted(len(r[2]) for r in chosen)
    summary = dict(files=FILES, doc_rate=DOC_RATE, eval_rate=EVAL_RATE, per_doc=PER_DOC, candidates=len(rows),
                   unique=len(uniq), in_stats=len(uniq) - len(kept), train=len(train), eval=len(ev),
                   train_docs=len({r[0].rsplit(':', 1)[0] for r in train}), eval_docs=len({r[0].rsplit(':', 1)[0] for r in ev}),
                   chars_median=lens[len(lens) // 2], chars_p10=lens[len(lens) // 10], chars_p90=lens[len(lens) * 9 // 10],
                   under16=sum(x < 16 for x in lens) / len(lens))
    json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(summary)


def cmd_sources():
    from jasmine_conversion_sources import normalize
    kana = {}
    out_dir = os.path.join(READ, 'outputs')
    for name in sorted(os.listdir(out_dir)):
        if name.endswith('.jsonl'):
            for line in open(os.path.join(out_dir, name), encoding='utf-8'):
                r = json.loads(line)
                kana[r['id']] = r['output']
    n = {'train': 0, 'eval': 0}
    missing = 0
    files = {'train': open(os.path.join(SAMPLES, 'natreg_src.jsonl'), 'w', encoding='utf-8', newline='\n'),
             'eval': open(os.path.join(SAMPLES, 'natreg_eval_src.jsonl'), 'w', encoding='utf-8', newline='\n')}
    for line in open(os.path.join(OUT, 'sentences.jsonl'), encoding='utf-8'):
        r = json.loads(line)
        kn = kana.get(r['id'], '')
        if not kn:
            missing += 1
            continue
        files[r['split']].write(json.dumps(dict(id=r['id'], raw=r['raw'], norm=normalize(r['raw'], kn), kana=kn, targets=[],
                                                heldout=[]), ensure_ascii=False) + '\n')
        n[r['split']] += 1
    for f in files.values():
        f.close()
    print(f'read {len(kana)} train {n["train"]} eval {n["eval"]} missing {missing}')


if __name__ == '__main__':
    {'extract': cmd_extract, 'sources': cmd_sources}[sys.argv[1]]()
