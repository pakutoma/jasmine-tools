#!/usr/bin/env python3
"""計測済み JSON レポート (.tmp/*.json) を NLP2025 Zenzai 原論文 (P1-19 p.3) の定義
(正規化なし・Acc@1・micro CER) で一括検算・集計し、bench/results/summary.json を生成する。

オプション:
  - 既定: 精度 JSON (20 本) から results を再集計し、既存の speed_benchmark セクションを保持
  - --include-speed: 精度 JSON (20 本) + Android 実機速度 JSON (3 本) を同時に再集計
  - --speed-only: 既存の results を保持したまま Android 実機速度 JSON (3 本) のみを検証・再集計
"""

from __future__ import annotations

import argparse
import json
import pathlib


EXPECTED_AJIMEE_ITEMS = 200
EXPECTED_AJIMEE_STEPS = 5820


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


def calc_metrics(items: list[dict]) -> dict:
    n = len(items)
    if n == 0:
        return {}
    exact = 0
    tot_d, tot_l = 0, 0
    macro_sum = 0.0
    for it in items:
        hyp = it["output"]
        refs = it["expected"]
        if hyp in refs:
            exact += 1
        best_c, best_d, best_l = 1e9, 0, 1
        for r in refs:
            d = levenshtein(r, hyp)
            c = d / len(r)
            if c < best_c:
                best_c, best_d, best_l = c, d, len(r)
        tot_d += best_d
        tot_l += best_l
        macro_sum += best_c
    return {
        "n": n,
        "correct": exact,
        "acc_at_1": exact / n,
        "cer": tot_d / tot_l,
        "macro_cer": macro_sum / n,
        "total_edit_distance": tot_d,
        "total_ref_chars": tot_l,
    }


def _device_key(dev: dict) -> tuple[str, str, str]:
    return (
        str(dev.get("model", "")),
        str(dev.get("soc", "")),
        str(dev.get("android", "")),
    )


def validate_and_build_speed_section(tmp: pathlib.Path) -> dict:
    speed_specs = [
        ("mozc_d0", "素の Mozc + 拡張辞書", "ajimee", "speed_android_inc_mozc_d0_ajimee.json"),
        ("zenz_v32_small_q5", "zenz-v3.2-small (Q5_K_M, llama.cpp CPU)", "ajimee", "speed_android_inc_zenz_v32_small_q5_ajimee.json"),
        ("jasmine_5gb", "Jasmine 変換 標準版 (5GB, 4.999 GB)", "ajimee", "speed_android_inc_jasmine_5gb_ajimee.json"),
    ]
    missing = [fname for _, _, _, fname in speed_specs if not (tmp / fname).is_file()]
    if missing:
        raise FileNotFoundError(f"速度集計に必要な JSON が {tmp} に不足しています: {missing}")

    raw_speed: dict[tuple[str, str], dict] = {
        (key, ds): json.loads((tmp / fname).read_text(encoding="utf-8"))
        for key, _, ds, fname in speed_specs
    }

    # 全モデルの計測条件を厳格に照合し、不整合なランが公式プロトコルとして混入するのを防ぐ
    devices = {key: _device_key(raw_speed[(key, "ajimee")].get("device", {})) for key, _, _, _ in speed_specs}
    if len(set(devices.values())) != 1 or ("", "", "") in devices.values():
        raise ValueError(f"速度計測 JSON 間で端末情報が一致しないか欠落しています: {devices}")

    for key, _, ds, fname in speed_specs:
        d = raw_speed[(key, ds)]
        if d.get("dataset") != "ajimee":
            raise ValueError(f"{fname}: dataset={d.get('dataset')!r} (期待: 'ajimee')")
        if d.get("incremental") is not True:
            raise ValueError(f"{fname}: incremental={d.get('incremental')!r} (期待: True)")
        if d.get("n") != EXPECTED_AJIMEE_ITEMS or d.get("n_steps") != EXPECTED_AJIMEE_STEPS:
            raise ValueError(
                f"{fname}: n={d.get('n')}, n_steps={d.get('n_steps')} "
                f"(期待: n={EXPECTED_AJIMEE_ITEMS}, n_steps={EXPECTED_AJIMEE_STEPS})"
            )
        if not d.get("runs") or int(d.get("runs_count", 0)) < 1:
            raise ValueError(f"{fname}: runs が空です")
        if key == "mozc_d0" and d.get("model") != "jasmine_base_mozc":
            raise ValueError(f"{fname}: model={d.get('model')!r} (期待: 'jasmine_base_mozc')")
        if key in ("mozc_d0", "jasmine_5gb"):
            if d.get("sudachi_loaded") is not True or d.get("neologd_loaded") is not True:
                raise ValueError(
                    f"{fname}: 拡張辞書ロード状態が不完全です "
                    f"(sudachi={d.get('sudachi_loaded')}, neologd={d.get('neologd_loaded')})"
                )
            if d.get("include_user_dict") is True:
                raise ValueError(f"{fname}: 公式速度計測では include_user_dict=false である必要があります")
        if key == "jasmine_5gb":
            if d.get("model") != "jasmine_5gb":
                raise ValueError(f"{fname}: model={d.get('model')!r} (期待: 'jasmine_5gb')")
            pack_bytes = d.get("pack_total_bytes")
            if not isinstance(pack_bytes, int) or not (4_500_000_000 <= pack_bytes <= 5_500_000_000):
                raise ValueError(
                    f"{fname}: Pack v2 合計サイズが未記録または 5GB 標準版の範囲外です (pack_total_bytes={pack_bytes!r})"
                )
        if key == "zenz_v32_small_q5":
            if d.get("model") != "zenz_v32_small_q5":
                raise ValueError(f"{fname}: model={d.get('model')!r} (期待: 'zenz_v32_small_q5')")
            z_name = str(d.get("zenz_model_name") or "").lower()
            if "zenz-v3.2-small" not in z_name or "q5_k_m" not in z_name:
                raise ValueError(
                    f"{fname}: zenz-v3.2-small (Q5_K_M) の GGUF 名が確認できません (zenz_model_name={d.get('zenz_model_name')!r})"
                )
            if d.get("cache_prompt") is not True:
                raise ValueError(f"{fname}: cache_prompt={d.get('cache_prompt')!r} (期待: True)")
            if int(d.get("failed_steps", 0)) != 0:
                raise ValueError(f"{fname}: failed_steps={d.get('failed_steps')} (不完全なランは集計不可)")
            for r in d["runs"]:
                if int(r.get("http_500_count", 0)) != 0 or int(r.get("failed_steps", 0)) != 0:
                    raise ValueError(f"{fname}: run {r.get('run')} に推論失敗が含まれています")

    base_key = "zenz_v32_small_q5"
    mozc_raw = raw_speed[("mozc_d0", "ajimee")]
    jasmine_raw = raw_speed[("jasmine_5gb", "ajimee")]
    zenz_raw = raw_speed[(base_key, "ajimee")]

    dev_info = zenz_raw.get("device", {})
    z_threads = zenz_raw.get("threads")
    z_mask = zenz_raw.get("cpu_mask") or "none"
    z_label = f"zenz-v3.2-small (Q5_K_M, llama.cpp CPU {z_threads}T, KV cache)"

    speed_section: dict = {
        "device": dev_info,
        "protocol": {
            "mode": "incremental_per_keystroke",
            "dataset": f"AJIMEE-Bench (JWTD_v2/v1, {EXPECTED_AJIMEE_ITEMS} items, {EXPECTED_AJIMEE_STEPS:,} keystrokes, no split)",
            "execution": "Same Android device, CPU-only, batch size 1 sequential (no NPU/GPU offload)",
            "baseline_model": base_key,
            "relative_speed_definition": "T_baseline_mean / T_target_mean (higher is faster)",
            "app_build": (
                "benchmarkRelease (debuggable=false, minifyEnabled=true, "
                "cmd package compile -m speed -f, CPU 1T, SudachiDict+NEologd enabled, direct engine invocation)"
            ),
            "zenz_runtime": (
                f"llama-server ARM64 CPU (Q5_K_M, threads={z_threads}, cpu-mask={z_mask}, "
                "cache_prompt=true, internal timings prompt_ms+predicted_ms)"
            ),
            "warmup_and_runs": (
                f"Mozc: warmup={mozc_raw.get('warmup')}, runs={mozc_raw.get('runs_count')}; "
                f"Jasmine 5GB: warmup={jasmine_raw.get('warmup')}, runs={jasmine_raw.get('runs_count')}; "
                f"Zenz: warmup_n={zenz_raw.get('warmup_n')}, runs={zenz_raw.get('runs_count')}"
            ),
        },
        "provenance": {
            "source_files": {key: fname for key, _, _, fname in speed_specs},
        },
        "results": {},
    }

    print("\n=== Android Incremental Speed Benchmark (AJIMEE-Bench, 5,820 keystrokes) ===")
    for key, default_label, ds, _ in speed_specs:
        label = z_label if key == base_key else default_label
        d = raw_speed[(key, ds)]
        s = d["summary"]
        b = raw_speed[(base_key, ds)]["summary"]
        rel_mean = b["mean_ms"] / s["mean_ms"]
        rel_p50 = b["p50_ms"] / s["p50_ms"]
        ent = speed_section["results"].setdefault(key, {"label": label, "runtime": d.get("runtime", "")})
        rec: dict = {
            "n": d["n"],
            "n_steps": d.get("n_steps", d["n"]),
            "runs_count": d["runs_count"],
            "mean_ms": round(s["mean_ms"], 3),
            "mean_ms_stdev": round(s.get("mean_ms_stdev", 0.0), 3),
            "p50_ms": round(s["p50_ms"], 3),
            "p95_ms": round(s["p95_ms"], 3),
            "final_key_mean_ms": round(s.get("final_key_mean_ms", s["mean_ms"]), 3),
            "total_sec": round(s["total_sec"], 3),
            "relative_speed": round(rel_mean, 2),
            "relative_speed_p50": round(rel_p50, 2),
            "all_run_mean_ms": [round(x, 3) for x in s["all_run_mean_ms"]],
            "accuracy_check": {
                "acc_at_1": d["accuracy_check"]["acc_at_1"],
                "correct": d["accuracy_check"]["correct"],
                "cer": d["accuracy_check"]["cer"],
            },
        }
        if "lattice_mean_ms" in s:
            rec["lattice_mean_ms"] = round(s["lattice_mean_ms"], 3)
            rec["rerank_mean_ms"] = round(s["rerank_mean_ms"], 3)
        if "prompt_mean_ms" in s:
            rec["prompt_mean_ms"] = round(s["prompt_mean_ms"], 3)
            rec["predicted_mean_ms"] = round(s["predicted_mean_ms"], 3)
            rec["wall_mean_ms"] = round(s["wall_mean_ms"], 3)
            rec["kv_cache_hit_ratio"] = round(s["kv_cache_hit_ratio"], 4)
            rec["decode_tok_per_sec"] = round(s["decode_tok_per_sec"], 1)
        if d.get("temp_before_c") is not None:
            rec["temp_before_c"] = d.get("temp_before_c")
            rec["temp_after_c"] = d.get("temp_after_c")
        ent[ds] = rec
        print(
            f"{key:20s} {ds:13s} | mean {s['mean_ms']:6.2f}ms/key ({rel_mean:5.2f}x) | "
            f"p50 {s['p50_ms']:6.2f}ms | p95 {s['p95_ms']:6.2f}ms | "
            f"final {s.get('final_key_mean_ms', s['mean_ms']):6.2f}ms"
        )
    return speed_section


def main() -> None:
    ap = argparse.ArgumentParser(description="bench/results/summary.json を検算・再生成する")
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument(
        "--include-speed",
        action="store_true",
        help="精度 JSON (20 本) に加え、.tmp/speed_android_inc_*_ajimee.json (3 本) から speed_benchmark も再集計する",
    )
    mode_grp.add_argument(
        "--speed-only",
        action="store_true",
        help="既存の精度 results を保持したまま、.tmp/speed_android_inc_*_ajimee.json (3 本) から speed_benchmark のみを更新する",
    )
    ap.add_argument("--tmp-dir", type=pathlib.Path, default=None, help="入力 JSON ディレクトリ (既定: .tmp)")
    ap.add_argument("--out", type=pathlib.Path, default=None, help="出力先 JSON パス (既定: bench/results/summary.json)")
    args = ap.parse_args()

    repo = pathlib.Path(__file__).resolve().parent.parent
    tmp = args.tmp_dir if args.tmp_dir is not None else (repo / ".tmp")
    out = args.out if args.out is not None else (repo / "bench" / "results" / "summary.json")
    prev_summary = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}

    if args.speed_only:
        if not prev_summary or "results" not in prev_summary:
            raise FileNotFoundError(f"--speed-only には既存の精度結果を含む {out} が必要です")
        summary = dict(prev_summary)
        summary["speed_benchmark"] = validate_and_build_speed_section(tmp)
    else:
        specs = [
            ("mozc_d0", "Mozc + 拡張辞書 (D0)", "ajimee", "mozc_d0_ajimee.json"),
            ("mozc_d0", "Mozc + 拡張辞書 (D0)", "anthy_corpus1", "mozc_d0_corpus1.json"),
            ("jasmine_1gb", "Jasmine 1GB (0.992 GB)", "ajimee", "jasmine_1gb_ajimee.json"),
            ("jasmine_1gb", "Jasmine 1GB (0.992 GB)", "anthy_corpus1", "jasmine_1gb_corpus1.json"),
            ("jasmine_5gb", "Jasmine 5GB (4.999 GB)", "ajimee", "jasmine_5gb_ajimee.json"),
            ("jasmine_5gb", "Jasmine 5GB (4.999 GB)", "anthy_corpus1", "jasmine_5gb_corpus1.json"),
            ("jasmine_10gb", "Jasmine 10GB (9.968 GB)", "ajimee", "jasmine_10gb_ajimee.json"),
            ("jasmine_10gb", "Jasmine 10GB (9.968 GB)", "anthy_corpus1", "jasmine_10gb_corpus1.json"),
            ("zenz_v32_xsmall_q5", "zenz-v3.2-xsmall (Q5_K_M)", "ajimee", "zenz_v32_xsmall_q5_nosplit_ajimee.json"),
            ("zenz_v32_xsmall_q5", "zenz-v3.2-xsmall (Q5_K_M)", "ajimee_split", "zenz_v32_xsmall_q5_ajimee.json"),
            ("zenz_v32_xsmall_q5", "zenz-v3.2-xsmall (Q5_K_M)", "anthy_corpus1", "zenz_v32_xsmall_q5_corpus1.json"),
            ("zenz_v32_small_q5", "zenz-v3.2-small (Q5_K_M)", "ajimee", "zenz_v32_small_q5_nosplit_ajimee.json"),
            ("zenz_v32_small_q5", "zenz-v3.2-small (Q5_K_M)", "ajimee_split", "zenz_v32_small_q5_ajimee.json"),
            ("zenz_v32_small_q5", "zenz-v3.2-small (Q5_K_M)", "anthy_corpus1", "zenz_v32_small_q5_corpus1.json"),
            ("zenz_v31_small_q5", "zenz-v3.1-small (Q5_K_M)", "ajimee", "zenz_v31_small_q5_nosplit_ajimee.json"),
            ("zenz_v31_small_q5", "zenz-v3.1-small (Q5_K_M)", "ajimee_split", "zenz_v31_small_q5_ajimee.json"),
            ("zenz_v31_small_q5", "zenz-v3.1-small (Q5_K_M)", "anthy_corpus1", "zenz_v31_small_q5_corpus1.json"),
            ("zenz_v25_medium_q5", "zenz-v2.5-medium (Q5_K_M)", "ajimee", "zenz_v25_medium_q5_nosplit_ajimee.json"),
            ("zenz_v25_medium_q5", "zenz-v2.5-medium (Q5_K_M)", "ajimee_split", "zenz_v25_medium_q5_ajimee.json"),
            ("zenz_v25_medium_q5", "zenz-v2.5-medium (Q5_K_M)", "anthy_corpus1", "zenz_v25_medium_q5_corpus1.json"),
        ]

        summary = {
            "normalization": "none",
            "cer_definition": "micro CER = sum(EditDistance(ref_i, hyp_i)) / sum(Length(ref_i)) (NLP2025 Zenzai P1-19 p.3)",
            "results": {},
        }

        for key, label, ds, fname in specs:
            d = json.loads((tmp / fname).read_text(encoding="utf-8"))
            items = d["items"]
            ov = calc_metrics(items)
            ent = summary["results"].setdefault(key, {"label": label})
            ds_obj: dict = {"overall": ov}
            ctx = [it for it in items if it.get("has_context")]
            noctx = [it for it in items if not it.get("has_context")]
            if ctx and noctx:
                wc = calc_metrics(ctx)
                nc = calc_metrics(noctx)
                ds_obj["with_context"] = wc
                ds_obj["without_context"] = nc
                print(
                    f"{key:20s} {ds:13s} | ALL {ov['acc_at_1']*100:5.2f}% ({ov['correct']:3d}/{ov['n']}) CER {ov['cer']*100:5.2f}% | "
                    f"CTX {wc['acc_at_1']*100:5.2f}%/{wc['cer']*100:5.2f}% | NOCTX {nc['acc_at_1']*100:5.2f}%/{nc['cer']*100:5.2f}%"
                )
            else:
                print(
                    f"{key:20s} {ds:13s} | ALL {ov['acc_at_1']*100:5.2f}% ({ov['correct']:4d}/{ov['n']}) CER {ov['cer']*100:5.2f}%"
                )
            ent[ds] = ds_obj

        if args.include_speed:
            summary["speed_benchmark"] = validate_and_build_speed_section(tmp)
        elif "speed_benchmark" in prev_summary:
            summary["speed_benchmark"] = prev_summary["speed_benchmark"]

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Saved:", out)


if __name__ == "__main__":
    main()
