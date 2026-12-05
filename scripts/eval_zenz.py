#!/usr/bin/env python3
"""zenz GGUF モデルを llama-server (貪欲デコード・正規化なし) で評価するスクリプト。

AJIMEE-Bench (JWTD_v2/v1 evaluation_items.json) および Anthy corpus.1 (.jsonl) の両方に対応し、
AJIMEE-Bench 公式 utils.py と同一の定義 (正規化なし・Acc@1・MinCER) で集計する。

AJIMEE-Bench の evaluation_items.json に含まれる `splitted_input_for_limited_input_length`
(入力長制約のある手法向けの公式分割) に対応しており、該当する 33 問は各チャンクを左から順に
変換しつつ、直前チャンクの変換出力を左文脈 (context_text) に連結して次チャンクを推論する。

Third-party metric specification references (independent Python re-implementation; evaluation only):
  - azooKey/AJIMEE-Bench utils.py (https://github.com/azooKey/AJIMEE-Bench, CC-BY-SA 3.0)
  - Zenzai paper (NLP2025 P1-19 p.3) Acc@1 / micro-CER metric definitions
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import subprocess
import tempfile
import time
import urllib.error
import urllib.request


def hiragana_to_katakana(s: str) -> str:
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in s)


def katakana_to_hiragana(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


def unesc_tsv(s: str) -> str:
    return s.replace("\\t", "\t").replace("\\n", "\n").replace("\\\\", "\\")


def prompt_of(left: str, reading: str) -> str:
    # zenz プロンプト契約: \uEE02 + 左文脈 + \uEE00 + カタカナ読み + \uEE01
    p = ("\uEE02" + left if left else "") + "\uEE00" + hiragana_to_katakana(reading) + "\uEE01"
    return p.replace(" ", "\u3000").replace("\n", "").replace("\r", "")


def levenshtein(a: str, b: str) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def min_cer_detail(refs: list[str], hyp: str) -> tuple[float, int, int]:
    best_cer = float("inf")
    best_d = 0
    best_l = 0
    for r in refs:
        if not r:
            continue
        d = levenshtein(r, hyp)
        c = d / len(r)
        if c < best_cer:
            best_cer, best_d, best_l = c, d, len(r)
    return best_cer, best_d, best_l


def load_items(path: pathlib.Path, prefix: str, use_split: bool) -> list[dict]:
    ext = path.suffix.lower()
    if ext == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        items = []
        for it in raw:
            idx = str(it["index"])
            item_id = f"{prefix}-{idx}" if prefix else idx
            inp_kata = it["input"]
            splitted = it.get("splitted_input_for_limited_input_length") or []
            if use_split and splitted:
                chunks = [katakana_to_hiragana(ch) for ch in splitted]
            else:
                chunks = [katakana_to_hiragana(inp_kata)]
            items.append({
                "id": item_id,
                "left": it.get("context_text", ""),
                "reading": katakana_to_hiragana(inp_kata),
                "chunks": chunks,
                "expected": it["expected_output"],
            })
        return items
    if ext == ".jsonl":
        items = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            rd = rec["reading"]
            items.append({
                "id": rec["id"],
                "left": rec.get("left", ""),
                "reading": rd,
                "chunks": [rd],
                "expected": rec["expected"],
            })
        return items
    # AJIMEE TSV 形式 (分割情報なし)
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c = line.split("\t")
        rd = katakana_to_hiragana(unesc_tsv(c[2]))
        items.append({
            "id": f"{prefix}-{c[0]}" if prefix else c[0],
            "left": unesc_tsv(c[3]),
            "reading": rd,
            "chunks": [rd],
            "expected": [unesc_tsv(e) for e in c[4].split("|")],
        })
    return items


def wait_health(port: int, proc: subprocess.Popen) -> None:
    for _ in range(300):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early: code={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if json.load(r).get("status") == "ok":
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("llama-server health check timed out")


def post_json(port: int, path: str, body: dict) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)


def complete_one(port: int, prompt: str, max_tokens: int) -> str | None:
    tokens = post_json(
        port,
        "/tokenize",
        {"content": prompt, "add_special": False, "parse_special": False},
    )["tokens"]
    try:
        payload = post_json(
            port,
            "/completion",
            {
                "prompt": tokens,
                "temperature": 0.0,
                "top_k": 1,
                "samplers": ["top_k"],
                "n_predict": max_tokens,
                "stop": ["</s>", "\uEE00", "\uEE01", "\uEE02"],
                "cache_prompt": False,
            },
        )
        return payload.get("content", "")
    except urllib.error.HTTPError as exc:
        if exc.code == 500:
            return None
        raise


def detect_stop_token_id(server: str, model: str, port: int) -> int | None:
    cmd = [
        server,
        "-m", model,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", "256",
        "-ngl", "0",
        "--no-webui",
        "--override-kv", "tokenizer.ggml.pre=str:gpt-2",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_health(port, proc)
        toks = post_json(port, "/tokenize", {"content": "</s>", "add_special": False, "parse_special": True})["tokens"]
        if len(toks) == 1:
            return int(toks[0])
        return None
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def run_completion_cli_fallback(
    cli: str,
    model: str,
    prompt: str,
    max_tokens: int,
    ngl: int,
    stop_id: int | None,
) -> str:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tf:
        tf.write(prompt)
        pf = tf.name
    try:
        cmd = [
            cli,
            "-m", model,
            "-ngl", str(ngl),
            "--temp", "0",
            "--top-k", "1",
            "-n", str(max_tokens),
            "--no-display-prompt",
            "--simple-io",
            "-no-cnv",
            "--override-kv", "tokenizer.ggml.pre=str:gpt-2",
            "--override-kv", "tokenizer.ggml.add_bos_token=bool:false",
            "-f", pf,
        ]
        if stop_id is not None:
            cmd += ["--override-kv", f"tokenizer.ggml.eos_token_id=int:{stop_id}"]
        res = subprocess.run(cmd, capture_output=True, timeout=180)
        text = res.stdout.decode("utf-8", "replace")
        text = text.rstrip("\r\n")
        for marker in (" [end of text]", "[end of text]"):
            if text.endswith(marker):
                text = text[: -len(marker)]
        for stop in ("</s>", "\uEE00", "\uEE01", "\uEE02"):
            pos = text.find(stop)
            if pos != -1:
                text = text[:pos]
        return text
    finally:
        pathlib.Path(pf).unlink(missing_ok=True)


def run_all_items(
    server: str,
    cli: str,
    model: str,
    items: list[dict],
    port: int,
    slots: int,
    threads: int,
    ngl: int,
    max_tokens: int,
    stop_id: int | None,
) -> tuple[list[str], int]:
    cmd = [
        server,
        "-m", model,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(slots * 512),
        "-np", str(slots),
        "-t", str(threads),
        "-ngl", str(ngl),
        "--no-webui",
        "--override-kv", "tokenizer.ggml.pre=str:gpt-2",
    ]
    if stop_id is not None:
        cmd += ["--override-kv", f"tokenizer.ggml.eos_token_id=int:{stop_id}"]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    fallbacks = 0
    try:
        wait_health(port, proc)
        complete_one(port, prompt_of(items[0]["left"], items[0]["chunks"][0]), max_tokens)

        def call_item(it: dict) -> tuple[str, int]:
            cur_left = it["left"]
            outs = []
            fb = 0
            for ch in it["chunks"]:
                p = prompt_of(cur_left, ch)
                o = complete_one(port, p, max_tokens)
                if o is None:
                    o = run_completion_cli_fallback(cli, model, p, max_tokens, ngl, stop_id)
                    fb += 1
                outs.append(o)
                cur_left += o
            return "".join(outs), fb

        with concurrent.futures.ThreadPoolExecutor(max_workers=slots) as ex:
            results = list(ex.map(call_item, items))
        outputs = [r[0] for r in results]
        fallbacks = sum(r[1] for r in results)
        return outputs, fallbacks
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0, "correct": 0, "acc_at_1": 0.0, "cer": 0.0, "macro_cer": 0.0, "total_edit_distance": 0, "total_ref_chars": 0}
    c = sum(1 for r in rows if r["exact"])
    tot_d = sum(r["edit_distance"] for r in rows)
    tot_l = sum(r["ref_len"] for r in rows)
    macro = sum(r["min_cer"] for r in rows) / n
    micro = tot_d / tot_l if tot_l > 0 else 0.0
    return {
        "n": n,
        "correct": c,
        "acc_at_1": c / n,
        "cer": micro,
        "macro_cer": macro,
        "total_edit_distance": tot_d,
        "total_ref_chars": tot_l,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="llama-server", help="llama-server 実行ファイル")
    ap.add_argument("--cli", default="llama-completion", help="HTTP 500 (invalid UTF-8) 時フォールバック用 CLI")
    ap.add_argument("--model", required=True, help="zenz GGUF モデルパス")
    ap.add_argument("--label", required=True, help="表示ラベル")
    ap.add_argument("--dataset", required=True, help="評価データ (.json / .jsonl / .tsv)")
    ap.add_argument("--dataset-name", required=True, help="データセット名")
    ap.add_argument("--prefix", default="", help="ID 接頭辞")
    ap.add_argument("--use-split", action="store_true", help="splitted_input_for_limited_input_length を使用する")
    ap.add_argument("--out", required=True, help="出力 JSON パス")
    ap.add_argument("--port", type=int, default=18091)
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--ngl", type=int, default=99, help="GPU オフロード層数 (0 で CPU)")
    ap.add_argument("--max-tokens", type=int, default=128)
    args = ap.parse_args()

    use_split = args.use_split
    items = load_items(pathlib.Path(args.dataset), args.prefix, use_split=use_split)
    split_count = sum(1 for it in items if len(it["chunks"]) > 1)
    t0 = time.perf_counter()
    stop_id = detect_stop_token_id(args.server, args.model, args.port)
    outputs, fallbacks = run_all_items(
        args.server, args.cli, args.model, items, args.port, args.slots, args.threads, args.ngl, args.max_tokens, stop_id
    )

    rows = []
    for it, out in zip(items, outputs):
        exp = it["expected"]
        mc, ed, rl = min_cer_detail(exp, out)
        rows.append({
            "id": it["id"],
            "has_context": bool(it["left"]),
            "split_chunks": len(it["chunks"]),
            "left": it["left"],
            "reading": it["reading"],
            "expected": exp,
            "output": out,
            "exact": out in exp,
            "min_cer": mc,
            "edit_distance": ed,
            "ref_len": rl,
        })

    elapsed = time.perf_counter() - t0
    overall = summarize(rows)
    ctx_rows = [r for r in rows if r["has_context"]]
    no_ctx_rows = [r for r in rows if not r["has_context"]]
    report = {
        "dataset": args.dataset_name,
        "label": args.label,
        "normalization": "none",
        "use_split": use_split,
        "split_items": split_count,
        "cli_fallbacks": fallbacks,
        "overall": overall,
        "elapsed_sec": round(elapsed, 2),
        "items": rows,
    }
    if ctx_rows and no_ctx_rows:
        report["with_context"] = summarize(ctx_rows)
        report["without_context"] = summarize(no_ctx_rows)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[{args.dataset_name} | {args.label}] (no norm, split={split_count}, fb={fallbacks}) "
        f"Acc@1: {overall['acc_at_1']*100:.2f}% ({overall['correct']}/{overall['n']}), "
        f"CER(micro): {overall['cer']*100:.2f}% (macro: {overall['macro_cer']*100:.2f}%) [{elapsed:.1f}s]"
    )
    if ctx_rows and no_ctx_rows:
        wc, nc = report["with_context"], report["without_context"]
        print(f"  with_context   : Acc@1 {wc['acc_at_1']*100:.2f}% ({wc['correct']}/{wc['n']}), CER {wc['cer']*100:.2f}% (macro {wc['macro_cer']*100:.2f}%)")
        print(f"  without_context: Acc@1 {nc['acc_at_1']*100:.2f}% ({nc['correct']}/{nc['n']}), CER {nc['cer']*100:.2f}% (macro {nc['macro_cer']*100:.2f}%)")


if __name__ == "__main__":
    main()
