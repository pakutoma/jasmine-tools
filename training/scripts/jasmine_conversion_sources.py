# -*- coding: utf-8 -*-
"""JasmineConversion の、学習と評価の元になる文を作る。

- 学習の元: FineWeb の省エネ版 (語ごとに 10 文、16 字以上) の文。文ごとの対象の語 (72,342 語のうち文に入っているもの)
  は 1 回目の流し読みの候補の記録 (candidates.jsonl) から取る (make_lite.py と同じ)。
- 評価の元: 床 200 の読み付け 1,029 万文のうち、省エネ版の文書 (ファイル + 文書番号) と重ならない文書から、
  対象の語ごとに 1 文 (16 字以上、ハッシュで決まる順に最初の 1 文)。
- 学習にない語: 対象の語の 1 割 (語のハッシュで決める) を held-out とし、学習の対象の語から外す。評価では分けて集計する。
- 正解の表記 (norm): 空白を取り除く。記号 (Unicode の P* / S*) は、読みに 1 回も出てこないものを取り除く。
  ただし読み上げられる記号 (READ_SYMBOLS) は残す。数字・英字は残す。

出力 (.tmp/kkc/samples/): train_src.jsonl / eval_src.jsonl (id, raw, norm, kana, targets, heldout) と summary.json

使い方: .tmp/kkc-venv/Scripts/python.exe tools/jasmine_conversion_sources.py
"""
import hashlib
import json
import os
import unicodedata
from array import array

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get('KKC_SAMPLES_OUT', os.path.join(ROOT, '.tmp', 'kkc', 'samples'))
SCAN = os.environ.get('KKC_SCAN_DIR', os.path.join(ROOT, '.tmp', 'fineweb2_floor200', '01_scan'))
SELECT = os.environ.get('KKC_SELECT_DIR', os.path.join(ROOT, '.tmp', 'fineweb2_floor200', '02_select'))
READ = os.environ.get('KKC_READ_DIR', os.path.join(ROOT, '.tmp', 'fineweb2_floor200_read', 'outputs'))
LITE = os.environ.get('KKC_LITE_JSONL', os.path.join(ROOT, '.tmp', 'fineweb2_floor200_read', 'lite_10_min16', 'lite.jsonl'))
FLOOR, MIN_CHARS = 200, 16
READ_SYMBOLS = set('%％&＆+＋=＝℃°×÷#＃@＠$＄¥￥〜~')


def h(s):
    return int.from_bytes(hashlib.blake2b(s.encode('utf-8'), digest_size=8).digest(), 'little')


def heldout(word):
    return h('heldout:' + word) % 10 == 0


def doc_of(sid):
    p = sid.split(':')
    return p[1] + ':' + p[2]


def normalize(raw, kana):
    out = []
    for ch in raw:
        if ch.isspace():
            continue
        cat = unicodedata.category(ch)
        if cat[0] in 'PS' and ch not in READ_SYMBOLS and ch not in kana:
            continue
        out.append(ch)
    return ''.join(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    words = []
    for line in open(os.path.join(SCAN, 'fineweb_counts.jsonl'), encoding='utf-8'):
        r = json.loads(line)
        if r['fineweb'] >= FLOOR - r['teacher']:
            words.append(r['surface'])
    wid = {w: i for i, w in enumerate(words)}
    print('target words', len(words), 'heldout', sum(heldout(w) for w in words), flush=True)

    # 選んだ文 (selected.jsonl) の id と表記、候補の記録の行番号
    ids, raws = [], []
    for line in open(os.path.join(SELECT, 'selected.jsonl'), encoding='utf-8'):
        r = json.loads(line)
        ids.append(r['id'])
        raws.append(r['raw'])
    lines = [int(i.rsplit(':', 1)[1]) for i in ids]
    start, tw = array('q', [0]), array('i')
    j = 0
    for n, line in enumerate(open(os.path.join(SCAN, 'candidates.jsonl'), encoding='utf-8')):
        if j >= len(lines):
            break
        if n != lines[j]:
            continue
        r = json.loads(line)
        assert r['raw'] == raws[j], n
        tw.extend(wid[w] for w in r['words'] if w in wid)
        start.append(len(tw))
        j += 1
    assert j == len(lines)
    print('selected', len(ids), flush=True)

    lite_ids = set()
    for line in open(LITE, encoding='utf-8'):
        lite_ids.add(json.loads(line)['id'])
    lite_docs = {doc_of(i) for i in lite_ids}
    print('lite sentences', len(lite_ids), 'docs', len(lite_docs), flush=True)

    # 評価: 省エネ版の文書と重ならない文から、語ごとに 1 文 (ハッシュの小さい順に最初の 1 文、文は 1 回だけ使う)
    by_word = {}
    for k, sid in enumerate(ids):
        if len(raws[k]) < MIN_CHARS or doc_of(sid) in lite_docs:
            continue
        hk = h(sid)
        for w in tw[start[k]:start[k + 1]]:
            cur = by_word.get(w)
            if cur is None or hk < cur[0]:
                by_word[w] = (hk, k)
    eval_pick = {}
    for w, (_, k) in sorted(by_word.items(), key=lambda t: t[1][0]):
        if k not in eval_pick:
            eval_pick[k] = w
    print('eval sentences', len(eval_pick), 'of words', len(by_word), flush=True)

    need = {ids[k] for k in eval_pick} | lite_ids
    kana = {}
    for name in sorted(os.listdir(READ)):
        for line in open(os.path.join(READ, name), encoding='utf-8'):
            r = json.loads(line)
            if r['id'] in need:
                kana[r['id']] = r['output']
    index = {sid: k for k, sid in enumerate(ids)}

    def row(k, targets):
        sid = ids[k]
        kn = kana[sid]
        return dict(id=sid, raw=raws[k], norm=normalize(raws[k], kn), kana=kn,
                    targets=[words[w] for w in targets], heldout=[heldout(words[w]) for w in targets])

    n_train = 0
    with open(os.path.join(OUT, 'train_src.jsonl'), 'w', encoding='utf-8', newline='\n') as f:
        for sid in sorted(lite_ids):
            k = index[sid]
            targets = [w for w in tw[start[k]:start[k + 1]] if not heldout(words[w])]
            if not targets:
                continue
            f.write(json.dumps(row(k, targets), ensure_ascii=False) + '\n')
            n_train += 1
    with open(os.path.join(OUT, 'eval_src.jsonl'), 'w', encoding='utf-8', newline='\n') as f:
        for k in sorted(eval_pick):
            f.write(json.dumps(row(k, [eval_pick[k]]), ensure_ascii=False) + '\n')
    summary = dict(target_words=len(words), heldout_words=sum(heldout(w) for w in words), train_sentences=n_train,
                   eval_sentences=len(eval_pick), eval_heldout=sum(heldout(words[w]) for w in eval_pick.values()),
                   lite_docs=len(lite_docs))
    json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
