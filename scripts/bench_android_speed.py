#!/usr/bin/env python3
"""Android 実機上で以下 3 対象の推論速度を CPU 統一（逐次打鍵 / 一括）で計測するスクリプト:
  1. 素の Mozc + 拡張辞書 (Jasmine Android benchmarkRelease APK, mode=base)
  2. zenz-v3.2-small (Q5_K_M, Android ARM64 llama-server CPU, 内部タイマー)
  3. Jasmine 変換 標準版 5GB (Jasmine Android benchmarkRelease APK, mode=jasmine, Pack v2)

データセット:
  - AJIMEE-Bench (JWTD_v2/v1, 200 問 / 計 5,820 打鍵, 分割なし)
  - Anthy corpus.1 (1,745 問)

出力:
  - <out-dir>/speed_android_inc_<model>_<dataset>.json  (逐次打鍵, デフォルト)
  - <out-dir>/speed_android_<model>_<dataset>.json      (--one-shot 指定時)

個人環境パスはハードコードせず、CLI 引数または環境変数で指定します。
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import pathlib
import re
import shlex
import statistics
import subprocess
import time
import urllib.error
import urllib.request


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_TMP_DIR = REPO_ROOT / ".tmp"

DEFAULT_APP_PKG = "net.pakutoma.jasmine"
LLAMA_DEVICE_DIR = "/data/local/tmp/speed-bench"

SUPPORTED_MODELS = ("base", "jasmine_5gb", "zenz")
SUPPORTED_DATASETS = ("ajimee", "anthy_corpus1")

PKG_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(\.[A-Za-z][A-Za-z0-9_]*)+$")
SUBDIR_RE = re.compile(r"^[A-Za-z0-9._-]+$")
CPU_MASK_RE = re.compile(r"^(0x)?[0-9A-Fa-f]+$")


def _env_path(name: str) -> pathlib.Path | None:
    val = os.environ.get(name, "").strip()
    return pathlib.Path(val) if val else None


def validate_app_pkg(pkg: str) -> str:
    if not PKG_RE.fullmatch(pkg):
        raise ValueError(f"不正な Android パッケージ名です: {pkg!r}")
    return pkg


def validate_subdir_name(name: str) -> str:
    if not SUBDIR_RE.fullmatch(name) or ".." in name or name in (".", ".."):
        raise ValueError(f"不正なサブディレクトリ名です: {name!r}")
    return name


def validate_cpu_mask(mask: str) -> str:
    if not mask:
        return ""
    if not CPU_MASK_RE.fullmatch(mask):
        raise ValueError(f"不正な --zenz-cpu-mask 形式です (16 進文字列を指定してください): {mask!r}")
    return mask


def validate_safe_filename(name: str, label: str = "filename") -> str:
    if not name or "/" in name or "\\" in name or ".." in name or any(ord(c) < 32 for c in name):
        raise ValueError(f"不正な {label} です: {name!r}")
    return name


def validate_args(args: argparse.Namespace) -> tuple[list[str], list[str]]:
    validate_app_pkg(args.app_pkg)
    validate_subdir_name(args.pack_remote_subdir)
    validate_cpu_mask(args.zenz_cpu_mask)

    if not (1 <= args.port <= 65535):
        raise ValueError(f"--port は 1..65535 の範囲で指定してください: {args.port}")
    if args.interval_sec < 0:
        raise ValueError(f"--interval-sec は 0 以上で指定してください: {args.interval_sec}")
    if args.app_warmup < 0:
        raise ValueError(f"--app-warmup は 0 以上で指定してください: {args.app_warmup}")
    if args.zenz_warmup_n < 0:
        raise ValueError(f"--zenz-warmup-n は 0 以上で指定してください: {args.zenz_warmup_n}")
    if args.zenz_threads < 0:
        raise ValueError(f"--zenz-threads は 0 以上で指定してください: {args.zenz_threads}")

    ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    if not ds_list:
        raise ValueError("--datasets が空です。ajimee または anthy_corpus1 を指定してください。")
    for ds in ds_list:
        if ds not in SUPPORTED_DATASETS:
            raise ValueError(f"未対応の dataset です: {ds!r} (対応: {', '.join(SUPPORTED_DATASETS)})")

    model_list = [m.strip() for m in args.models.split(",") if m.strip()]
    if not args.setup_only and not args.sweep_only:
        if not model_list:
            raise ValueError("--models が空です。base,jasmine_5gb,zenz から 1 つ以上指定してください。")
    for m in model_list:
        if m not in SUPPORTED_MODELS:
            raise ValueError(f"未対応の model です: {m!r} (対応: {', '.join(SUPPORTED_MODELS)})")

    if not args.setup_only and not args.sweep_only:
        if any(m in ("base", "jasmine_5gb") for m in model_list) and args.app_runs < 1:
            raise ValueError(f"--app-runs は 1 以上で指定してください: {args.app_runs}")
        if "zenz" in model_list:
            if "ajimee" in ds_list and args.zenz_runs_ajimee < 1:
                raise ValueError(f"--zenz-runs-ajimee は 1 以上で指定してください: {args.zenz_runs_ajimee}")
            if "anthy_corpus1" in ds_list and args.zenz_runs_anthy < 1:
                raise ValueError(f"--zenz-runs-anthy は 1 以上で指定してください: {args.zenz_runs_anthy}")

    if args.ajimee_lattices is not None and not args.ajimee_lattices.is_file():
        raise FileNotFoundError(f"明示指定された --ajimee-lattices が存在しません: {args.ajimee_lattices}")

    if args.zenz_model_name:
        validate_safe_filename(args.zenz_model_name, "--zenz-model-name")
    if args.zenz_model is not None:
        validate_safe_filename(args.zenz_model.name, "--zenz-model ファイル名")

    return model_list, ds_list


def run_cmd(
    cmd: list[str],
    check: bool = True,
    capture: bool = True,
    timeout: int | None = None,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        check=check,
        capture_output=capture,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


class AdbClient:
    def __init__(self, serial: str = "") -> None:
        self.serial = serial.strip()

    def base_cmd(self) -> list[str]:
        return ["adb", "-s", self.serial] if self.serial else ["adb"]

    def run(
        self,
        *args: str,
        check: bool = True,
        timeout: int | None = None,
    ) -> subprocess.CompletedProcess:
        return run_cmd([*self.base_cmd(), *args], check=check, timeout=timeout)

    def shell(self, cmd_str: str, check: bool = True, timeout: int | None = None) -> str:
        res = self.run("shell", cmd_str, check=check, timeout=timeout)
        return res.stdout

    def popen_shell(self, cmd_str: str) -> subprocess.Popen:
        return subprocess.Popen(
            [*self.base_cmd(), "shell", cmd_str],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


class StayOnGuard:
    """計測中の画面常時点灯を管理し、終了時に元の stay_on_while_plugged_in 設定へ復元する。"""

    def __init__(self, adb: AdbClient) -> None:
        self.adb = adb
        self.orig_val: str | None = None

    def __enter__(self) -> StayOnGuard:
        raw = self.adb.shell("settings get global stay_on_while_plugged_in", check=False, timeout=15).strip()
        if raw.isdigit():
            self.orig_val = raw
        self.adb.shell("svc power stayon true", check=False, timeout=15)
        self.adb.shell("input keyevent KEYCODE_WAKEUP", check=False, timeout=15)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.orig_val is not None:
            self.adb.shell(
                f"settings put global stay_on_while_plugged_in {shlex.quote(self.orig_val)}",
                check=False,
                timeout=15,
            )
        else:
            self.adb.shell("svc power stayon false", check=False, timeout=15)


def get_battery_temp_c(adb: AdbClient) -> float | None:
    try:
        out = adb.shell("dumpsys battery", check=False, timeout=15)
        m = re.search(r"temperature:\s*(\d+)", out)
        if m:
            return int(m.group(1)) / 10.0
    except Exception:
        pass
    return None


def get_device_info(adb: AdbClient) -> dict[str, str]:
    script = (
        'echo "model=$(getprop ro.product.model)"; '
        'echo "soc=$(getprop ro.soc.model)"; '
        'echo "android=$(getprop ro.build.version.release)"; '
        'echo "cores=$(nproc)"; '
        'grep MemTotal /proc/meminfo'
    )
    out = adb.shell(script, check=False, timeout=15)
    info: dict[str, str] = {}
    for line in out.splitlines():
        line = line.strip()
        if "=" in line:
            k, v = line.split("=", 1)
            info[k.strip()] = v.strip()
        elif line.startswith("MemTotal:"):
            info["mem_total"] = line.split(":", 1)[1].strip()
    return info


def hiragana_to_katakana(s: str) -> str:
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in s)


def katakana_to_hiragana(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


def prompt_of(left: str, reading: str) -> str:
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


def evaluate_outputs(items: list[dict], outputs: list[str]) -> dict:
    assert len(items) == len(outputs), f"len mismatch: {len(items)} vs {len(outputs)}"
    n = len(items)
    exact = 0
    tot_d = 0
    tot_l = 0
    macro_sum = 0.0
    for it, hyp in zip(items, outputs):
        refs = it["expected"]
        if hyp in refs:
            exact += 1
        best_c, best_d, best_l = 1e9, 0, 1
        for r in refs:
            if not r:
                continue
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
        "acc_at_1": exact / n if n else 0.0,
        "cer": tot_d / tot_l if tot_l else 0.0,
        "macro_cer": macro_sum / n if n else 0.0,
        "total_edit_distance": tot_d,
        "total_ref_chars": tot_l,
    }


def prepare_datasets(
    ds_list: list[str],
    out_dir: pathlib.Path,
    ajimee_json: pathlib.Path | None,
    ajimee_lattices: pathlib.Path | None,
    anthy_items_path: pathlib.Path | None,
) -> dict[str, tuple[pathlib.Path, list[dict]]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets: dict[str, tuple[pathlib.Path, list[dict]]] = {}

    if "ajimee" in ds_list:
        if ajimee_json is None or not ajimee_json.is_file():
            raise FileNotFoundError(
                "AJIMEE-Bench の evaluation_items.json が見つかりません。"
                "--ajimee-json (または環境変数 JASMINE_AJIMEE_JSON) で指定してください。"
            )
        ajimee_raw = json.loads(ajimee_json.read_text(encoding="utf-8"))
        ans_map = {f"ajimee-{it['index']}": it["expected_output"] for it in ajimee_raw}
        ajimee_items: list[dict] = []
        if ajimee_lattices is not None:
            if not ajimee_lattices.is_file():
                raise FileNotFoundError(f"指定された --ajimee-lattices が見つかりません: {ajimee_lattices}")
            for line in ajimee_lattices.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                ajimee_items.append(
                    {
                        "id": rec["id"],
                        "left": rec.get("left", ""),
                        "reading": rec["reading"],
                        "expected": ans_map[rec["id"]],
                    }
                )
        else:
            for it in ajimee_raw:
                item_id = f"ajimee-{it['index']}"
                ajimee_items.append(
                    {
                        "id": item_id,
                        "left": it.get("context_text", ""),
                        "reading": katakana_to_hiragana(it["input"]),
                        "expected": it["expected_output"],
                    }
                )

        ajimee_jsonl = out_dir / "bench_ajimee_items.jsonl"
        with ajimee_jsonl.open("w", encoding="utf-8", newline="\n") as f:
            for it in ajimee_items:
                f.write(
                    json.dumps(
                        {"id": it["id"], "left": it["left"], "reading": it["reading"]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        datasets["ajimee"] = (ajimee_jsonl, ajimee_items)

    if "anthy_corpus1" in ds_list:
        if anthy_items_path is None or not anthy_items_path.is_file():
            raise FileNotFoundError(
                "Anthy corpus.1 の items JSONL が見つかりません。"
                "scripts/prepare_anthy_corpus1.py で生成し、--anthy-items (または環境変数 JASMINE_ANTHY_ITEMS) で指定してください。"
            )
        anthy_items: list[dict] = []
        for line in anthy_items_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            anthy_items.append(
                {
                    "id": rec["id"],
                    "left": rec.get("left", ""),
                    "reading": rec["reading"],
                    "expected": rec["expected"],
                }
            )
        anthy_jsonl = out_dir / "bench_anthy_corpus1_items.jsonl"
        with anthy_jsonl.open("w", encoding="utf-8", newline="\n") as f:
            for it in anthy_items:
                f.write(
                    json.dumps(
                        {"id": it["id"], "left": it["left"], "reading": it["reading"]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        datasets["anthy_corpus1"] = (anthy_jsonl, anthy_items)

    return datasets


def local_sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def remote_sha256(adb: AdbClient, remote_path: str) -> str | None:
    out = adb.shell(f"sha256sum {shlex.quote(remote_path)} 2>/dev/null || true", check=False, timeout=180).strip()
    if not out:
        return None
    tok = out.split()[0].lower()
    if len(tok) == 64 and all(c in "0123456789abcdef" for c in tok):
        return tok
    return None


def push_file(
    adb: AdbClient,
    local_path: pathlib.Path,
    remote_dir: str,
    force: bool = False,
) -> None:
    validate_safe_filename(local_path.name, "転送ファイル名")
    remote_path = f"{remote_dir}/{local_path.name}"
    sz = local_path.stat().st_size
    if not force:
        r_hash = remote_sha256(adb, remote_path)
        if r_hash is not None and r_hash == local_sha256(local_path):
            return
    print(f"  push {local_path.name} ({sz / (1024 * 1024):.1f} MiB) -> {remote_dir}/", flush=True)
    adb.run("push", str(local_path), remote_path)


def dir_total_bytes(path: pathlib.Path | None) -> int | None:
    if path is None or not path.is_dir():
        return None
    return sum(p.stat().st_size for p in path.iterdir() if p.is_file())


def init_app_external_dirs(adb: AdbClient, app_pkg: str) -> None:
    """新規インストール直後に getExternalFilesDir()/bench が未作成で EACCES になるのを防ぐ。"""
    app_activity = f"{app_pkg}/.SpeedBenchmarkActivity"
    print(f"[setup] Initializing app external storage via {app_activity}...", flush=True)
    adb.shell(f"am start -W -n {shlex.quote(app_activity)}", timeout=60)
    time.sleep(1.0)


def setup_device(
    adb: AdbClient,
    app_pkg: str,
    datasets: dict[str, tuple[pathlib.Path, list[dict]]],
    pack_dir: pathlib.Path | None,
    pack_remote_subdir: str,
    llama_pkg_dir: pathlib.Path | None,
    zenz_model: pathlib.Path | None,
    scope: str = "all",
    need_pack: bool = True,
) -> None:
    app_bench_dir = f"/sdcard/Android/data/{app_pkg}/files/bench"
    print(f"[setup] Preparing directories on device (scope={scope})...", flush=True)

    if scope in ("all", "app"):
        init_app_external_dirs(adb, app_pkg)
        adb.shell(f"mkdir -p {shlex.quote(app_bench_dir)}")
        # 入力 JSONL は軽量なため毎回転送して古い入力の再利用を防止する
        for _ds_name, (jsonl_path, _) in datasets.items():
            push_file(adb, jsonl_path, app_bench_dir, force=True)

        if need_pack:
            if pack_dir is None or not pack_dir.is_dir():
                raise FileNotFoundError(
                    "Jasmine 変換 Pack v2 ディレクトリが見つかりません。"
                    "--pack-dir (または環境変数 JASMINE_PACK_DIR) で指定してください。"
                )
            pack_remote = f"{app_bench_dir}/{pack_remote_subdir}"
            adb.shell(f"mkdir -p {shlex.quote(pack_remote)}")
            print(f"[setup] Syncing Pack v2 from {pack_dir} (verified by SHA-256)...", flush=True)
            pack_files = sorted(p for p in pack_dir.iterdir() if p.is_file())
            t0 = time.perf_counter()
            for pf in pack_files:
                push_file(adb, pf, pack_remote, force=False)
            print(f"[setup] Pack v2 synced in {time.perf_counter() - t0:.1f}s", flush=True)

    if scope in ("all", "llama"):
        if llama_pkg_dir is None or not llama_pkg_dir.is_dir():
            raise FileNotFoundError(
                "Android ARM64 版 llama-server の配置ディレクトリが見つかりません。"
                "--llama-pkg-dir (または環境変数 JASMINE_LLAMA_PKG_DIR) で指定してください。"
            )
        if zenz_model is None or not zenz_model.is_file():
            raise FileNotFoundError(
                "zenz GGUF モデルファイルが見つかりません。"
                "--zenz-model (または環境変数 JASMINE_ZENZ_MODEL) で指定してください。"
            )

        adb.shell(f"mkdir -p {shlex.quote(LLAMA_DEVICE_DIR)}")
        print(f"[setup] Syncing llama-server (ARM64 CPU) and {zenz_model.name} (verified by SHA-256)...", flush=True)

        server_bin = llama_pkg_dir / "bin" / "llama-server"
        if not server_bin.is_file():
            server_bin = llama_pkg_dir / "llama-server"
        if not server_bin.is_file():
            raise FileNotFoundError(
                f"llama-server 実行ファイルが見つかりません: {llama_pkg_dir}/bin/llama-server または {llama_pkg_dir}/llama-server"
            )
        push_file(adb, server_bin, LLAMA_DEVICE_DIR, force=False)
        push_file(adb, zenz_model, LLAMA_DEVICE_DIR, force=False)

        # 共有ライブラリ (lib/ またはパッケージ直下。Hexagon/HTP バックエンドは CPU 統一計測から除外)
        so_dirs = [d for d in (llama_pkg_dir / "lib", llama_pkg_dir) if d.is_dir()]
        seen_so: set[str] = set()
        for so_dir in so_dirs:
            for so in sorted(so_dir.glob("*.so*")):
                if not so.is_file() or so.name in seen_so:
                    continue
                if "hexagon" in so.name or "htp" in so.name or so.name == "libggml-cpu.so":
                    continue
                seen_so.add(so.name)
                push_file(adb, so, LLAMA_DEVICE_DIR, force=False)

        for cpu_backend in (
            llama_pkg_dir / "bin" / "libggml-cpu.so",
            llama_pkg_dir / "lib" / "libggml-cpu.so",
            llama_pkg_dir / "libggml-cpu.so",
        ):
            if cpu_backend.is_file():
                push_file(adb, cpu_backend, LLAMA_DEVICE_DIR, force=False)
                break

        adb.shell(f"chmod +x {shlex.quote(f'{LLAMA_DEVICE_DIR}/llama-server')}")
    print("[setup] Done.", flush=True)


def run_app_benchmark(
    adb: AdbClient,
    app_pkg: str,
    mode: str,
    dataset_name: str,
    items: list[dict],
    input_remote: str,
    pack_remote: str,
    pack_dir_local: pathlib.Path | None,
    warmup: int,
    runs: int,
    out_dir: pathlib.Path,
    out_json_local: pathlib.Path,
    device_info: dict,
    incremental: bool = True,
    enable_profile: bool = False,
    enable_phase_profile: bool = False,
    include_user_dict: bool = False,
) -> dict:
    app_activity = f"{app_pkg}/.SpeedBenchmarkActivity"
    app_media_out_dir = f"/sdcard/Android/media/{app_pkg}"

    tag = (
        ("inc" if incremental else "oneshot")
        + ("_prof" if enable_profile else "")
        + ("_pprof" if enable_phase_profile else "")
    )
    remote_out = f"{app_media_out_dir}/res_{tag}_{mode}_{dataset_name}.json"
    q_media = shlex.quote(app_media_out_dir)
    q_out = shlex.quote(remote_out)
    q_done = shlex.quote(f"{remote_out}.done")
    q_err = shlex.quote(f"{remote_out}.error")
    q_tmp = shlex.quote(f"{remote_out}.tmp")

    adb.shell(f"mkdir -p {q_media} && rm -f {q_out} {q_done} {q_err} {q_tmp}")
    adb.shell(f"am force-stop {shlex.quote(app_pkg)}")

    temp_before = get_battery_temp_c(adb)
    print(
        f"\n[app:{mode}:{tag} | {dataset_name}] start "
        f"(warmup={warmup}, runs={runs}, profile={enable_profile}, phase_profile={enable_phase_profile}, "
        f"include_user_dict={include_user_dict}, temp={temp_before}C)...",
        flush=True,
    )

    cmd_parts = [
        "am", "start", "-W", "-n", app_activity,
        "--es", "mode", mode,
        "--ez", "incremental", "true" if incremental else "false",
        "--ez", "profile", "true" if enable_profile else "false",
        "--ez", "phase_profile", "true" if enable_phase_profile else "false",
        "--ez", "include_user_dict", "true" if include_user_dict else "false",
        "--es", "input_path", input_remote,
        "--es", "output_path", remote_out,
        "--ei", "warmup", str(warmup),
        "--ei", "runs", str(runs),
    ]
    if pack_remote:
        cmd_parts.extend(["--es", "pack_dir", pack_remote])
    adb.shell(" ".join(shlex.quote(p) for p in cmd_parts))

    t0 = time.perf_counter()
    while True:
        check_out = adb.shell(
            f"if [ -f {q_done} ]; then echo DONE; "
            f"elif [ -f {q_err} ]; then echo ERROR; "
            f"else echo RUNNING; fi",
            check=False,
        ).strip()
        if check_out == "DONE":
            break
        if check_out == "ERROR":
            err_txt = adb.shell(f"cat {q_err}", check=False)
            raise RuntimeError(f"SpeedBenchmarkActivity failed ({mode}/{dataset_name}):\n{err_txt}")
        if time.perf_counter() - t0 > 3600:
            raise TimeoutError(f"Timed out waiting for SpeedBenchmarkActivity ({mode}/{dataset_name})")
        adb.shell("input keyevent KEYCODE_WAKEUP", check=False)
        time.sleep(2.0)

    temp_after = get_battery_temp_c(adb)
    raw_local = out_dir / f"raw_app_{tag}_{mode}_{dataset_name}.json"
    adb.run("pull", remote_out, str(raw_local))
    raw = json.loads(raw_local.read_text(encoding="utf-8"))

    out_map = {r["id"]: r["output"] for r in raw["items"]}
    outputs = [out_map[it["id"]] for it in items]
    acc = evaluate_outputs(items, outputs)

    run_means = [r["mean_ms"] for r in raw["runs"]]
    run_p50s = [r["p50_ms"] for r in raw["runs"]]
    run_p95s = [r["p95_ms"] for r in raw["runs"]]
    run_final_means = [r.get("final_key_mean_ms", r["mean_ms"]) for r in raw["runs"]]
    run_final_p50s = [r.get("final_key_p50_ms", r["p50_ms"]) for r in raw["runs"]]
    run_lat_means = [r["lattice_mean_ms"] for r in raw["runs"]]
    run_rer_means = [r["rerank_mean_ms"] for r in raw["runs"]]

    median_idx = sorted(range(len(run_means)), key=lambda i: run_means[i])[len(run_means) // 2]
    rep_run = raw["runs"][median_idx]
    n_steps = int(raw.get("n_steps", len(items)))

    pack_bytes = dir_total_bytes(pack_dir_local) if mode == "jasmine" else None
    pack_name = pack_dir_local.name if (mode == "jasmine" and pack_dir_local is not None) else ""
    if mode == "base":
        model_key = "jasmine_base_mozc"
        model_label = "素の Mozc + 拡張辞書"
    elif not pack_name or pack_name.upper() == "5GB":
        model_key = "jasmine_5gb"
        model_label = "Jasmine 変換 標準版 (5GB)"
    else:
        model_key = f"jasmine_{pack_name.lower()}"
        model_label = f"Jasmine 変換 ({pack_name})"

    report = {
        "model": model_key,
        "label": model_label,
        "dataset": dataset_name,
        "incremental": incremental,
        "include_user_dict": raw.get("include_user_dict", include_user_dict),
        "pack_dir_name": pack_name,
        "pack_total_bytes": pack_bytes,
        "device": device_info,
        "runtime": "android_benchmarkRelease_aot_speed",
        "n": len(items),
        "n_steps": n_steps,
        "warmup": warmup,
        "runs_count": runs,
        "temp_before_c": temp_before,
        "temp_after_c": temp_after,
        "engine_load_ms": raw.get("engine_load_ms"),
        "pack_load_ms": raw.get("pack_load_ms"),
        "sudachi_loaded": raw.get("sudachi_loaded"),
        "neologd_loaded": raw.get("neologd_loaded"),
        "all_runs_identical": raw.get("all_runs_identical", True),
        "accuracy_check": acc,
        "summary": {
            "median_run_index": median_idx + 1,
            "mean_ms": statistics.median(run_means),
            "mean_ms_stdev": statistics.stdev(run_means) if len(run_means) > 1 else 0.0,
            "p50_ms": statistics.median(run_p50s),
            "p95_ms": statistics.median(run_p95s),
            "final_key_mean_ms": statistics.median(run_final_means),
            "final_key_p50_ms": statistics.median(run_final_p50s),
            "total_sec": statistics.median(run_means) * n_steps / 1000.0,
            "lattice_mean_ms": statistics.median(run_lat_means),
            "rerank_mean_ms": statistics.median(run_rer_means),
            "all_run_mean_ms": run_means,
            "drift_first_k_ms": rep_run.get("drift_first_k_ms", 0.0),
            "drift_last_k_ms": rep_run.get("drift_last_k_ms", 0.0),
            "drift_ratio_last_over_first": rep_run.get("drift_ratio_last_over_first", 1.0),
        },
        "runs": raw["runs"],
        "items": raw["items"],
    }

    out_json_local.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    s = report["summary"]
    unit = "ms/key" if incremental else "ms"
    print(
        f"[app:{mode}:{tag} | {dataset_name}] steps={n_steps} mean={s['mean_ms']:.3f}{unit} "
        f"(runs={[round(x, 3) for x in run_means]}), p50={s['p50_ms']:.3f}ms, p95={s['p95_ms']:.3f}ms, "
        f"final_mean={s['final_key_mean_ms']:.3f}ms (lat={s['lattice_mean_ms']:.3f} rer={s['rerank_mean_ms']:.3f}) | "
        f"Acc@1={acc['acc_at_1']*100:.2f}% ({acc['correct']}/{acc['n']}) CER={acc['cer']*100:.2f}% | "
        f"temp={temp_before}->{temp_after}C",
        flush=True,
    )
    return report


def post_json(port: int, path: str, body: dict) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)


def wait_llama_health(port: int, proc: subprocess.Popen) -> None:
    for _ in range(120):
        if proc.poll() is not None:
            raise RuntimeError(f"adb llama-server exited early: code={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if json.load(r).get("status") == "ok":
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("llama-server health check timed out on device")


def kill_device_llama(adb: AdbClient) -> None:
    adb.shell(f"pkill -9 -f {shlex.quote(f'{LLAMA_DEVICE_DIR}/llama-server')} 2>/dev/null || true", check=False)
    time.sleep(0.5)


class DeviceLlamaServer:
    """端末上 llama-server と adb forward のライフサイクルを確実に後始末するコンテキストマネージャ。"""

    def __init__(
        self,
        adb: AdbClient,
        model_name: str,
        threads: int,
        port: int,
        stop_id: int | None,
        cpu_mask: str = "",
    ) -> None:
        self.adb = adb
        self.model_name = validate_safe_filename(model_name, "zenz モデル名")
        self.threads = threads
        self.port = port
        self.stop_id = stop_id
        self.cpu_mask = validate_cpu_mask(cpu_mask)
        self.proc: subprocess.Popen | None = None
        self.forwarded = False

    def __enter__(self) -> DeviceLlamaServer:
        kill_device_llama(self.adb)
        self.adb.run("forward", "--no-rebind", f"tcp:{self.port}", f"tcp:{self.port}")
        self.forwarded = True

        cmd_args = [
            f"{LLAMA_DEVICE_DIR}/llama-server",
            "-m", f"{LLAMA_DEVICE_DIR}/{self.model_name}",
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", "512",
            "-np", "1",
            "-t", str(self.threads),
            "-ngl", "0",
            "--no-webui",
            "--override-kv", "tokenizer.ggml.pre=str:gpt-2",
        ]
        if self.stop_id is not None:
            cmd_args.extend(["--override-kv", f"tokenizer.ggml.eos_token_id=int:{self.stop_id}"])
        if self.cpu_mask:
            cmd_args.extend(["--cpu-mask", self.cpu_mask, "--cpu-strict", "1"])

        remote_cmd = (
            f"cd {shlex.quote(LLAMA_DEVICE_DIR)} && "
            f"LD_LIBRARY_PATH={shlex.quote(LLAMA_DEVICE_DIR)} "
            + " ".join(shlex.quote(a) for a in cmd_args)
        )
        try:
            self.proc = self.adb.popen_shell(remote_cmd)
            wait_llama_health(self.port, self.proc)
            return self
        except Exception:
            self._cleanup()
            raise

    def _cleanup(self) -> None:
        try:
            kill_device_llama(self.adb)
        except Exception:
            pass
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            except Exception:
                pass
            self.proc = None
        if self.forwarded:
            try:
                self.adb.run("forward", "--remove", f"tcp:{self.port}", check=False)
            except Exception:
                pass
            self.forwarded = False

    def __exit__(self, exc_type, exc, tb) -> None:
        self._cleanup()


def detect_device_stop_id(adb: AdbClient, model_name: str, port: int) -> int | None:
    with DeviceLlamaServer(adb, model_name, threads=2, port=port, stop_id=None):
        toks = post_json(port, "/tokenize", {"content": "</s>", "add_special": False, "parse_special": True})["tokens"]
        return int(toks[0]) if len(toks) == 1 else None


class KeepAliveClient:
    def __init__(self, port: int) -> None:
        self.port = port
        self.conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)

    def post_json(self, path: str, body: dict) -> tuple[int, dict]:
        data = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
        for attempt in range(2):
            try:
                self.conn.request("POST", path, body=data, headers=headers)
                resp = self.conn.getresponse()
                raw = resp.read()
                status = resp.status
                if status == 200:
                    return status, json.loads(raw.decode("utf-8"))
                return status, {}
            except (http.client.HTTPException, OSError):
                self.close()
                self.conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=180)
                if attempt == 1:
                    raise
        raise RuntimeError("unreachable")

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass


def _parse_required_timings(payload: dict) -> tuple[float, float, int, int, int]:
    timings = payload.get("timings")
    if not isinstance(timings, dict):
        raise RuntimeError(f"/completion レスポンスに timings がありません: {list(payload.keys())}")
    raw_prompt_ms = timings.get("prompt_ms")
    raw_pred_ms = timings.get("predicted_ms")
    if not isinstance(raw_prompt_ms, (int, float)) or not isinstance(raw_pred_ms, (int, float)):
        raise RuntimeError(f"/completion timings に prompt_ms / predicted_ms が不足しています: {timings}")
    prompt_ms = float(raw_prompt_ms)
    pred_ms = float(raw_pred_ms)
    if prompt_ms < 0.0 or pred_ms < 0.0:
        raise RuntimeError(f"/completion timings に負の値が含まれています: prompt_ms={prompt_ms}, predicted_ms={pred_ms}")
    return (
        prompt_ms,
        pred_ms,
        int(timings.get("prompt_n", 0)),
        int(timings.get("cache_n", 0)),
        int(timings.get("predicted_n", 0)),
    )


def complete_one_timed(
    port: int,
    prompt: str,
    max_tokens: int = 128,
    cache_prompt: bool = False,
    client: KeepAliveClient | None = None,
) -> dict:
    t0 = time.perf_counter()
    if client is not None:
        st_tok, tok_body = client.post_json(
            "/tokenize",
            {"content": prompt, "add_special": False, "parse_special": False},
        )
        if st_tok != 200:
            raise RuntimeError(f"/tokenize failed: HTTP {st_tok}")
        toks = tok_body["tokens"]
    else:
        toks = post_json(port, "/tokenize", {"content": prompt, "add_special": False, "parse_special": False})["tokens"]
    t_tok = time.perf_counter()
    comp_body = {
        "prompt": toks,
        "temperature": 0.0,
        "top_k": 1,
        "samplers": ["top_k"],
        "n_predict": max_tokens,
        "stop": ["</s>", "\uEE00", "\uEE01", "\uEE02"],
        "cache_prompt": cache_prompt,
    }
    if client is not None:
        status, payload = client.post_json("/completion", comp_body)
        t1 = time.perf_counter()
        if status != 200:
            raise RuntimeError(f"/completion failed: HTTP {status} (推論失敗を正常レイテンシに混入させないため中断します)")
    else:
        payload = post_json(port, "/completion", comp_body)
        t1 = time.perf_counter()

    prompt_ms, pred_ms, prompt_n, cache_n, pred_n = _parse_required_timings(payload)
    return {
        "content": payload.get("content", ""),
        "prompt_ms": prompt_ms,
        "predicted_ms": pred_ms,
        "infer_ms": prompt_ms + pred_ms,
        "prompt_n": prompt_n if prompt_n > 0 else len(toks),
        "cache_n": cache_n,
        "predicted_n": pred_n,
        "tokenize_ms": (t_tok - t0) * 1000.0,
        "wall_ms": (t1 - t0) * 1000.0,
    }


def sweep_zenz_threads(
    adb: AdbClient,
    model_name: str,
    items: list[dict],
    port: int,
    stop_id: int | None,
    candidates: list[int],
    incremental: bool = True,
    cpu_mask: str = "",
    sample_n: int | None = None,
) -> tuple[int, dict[int, float]]:
    eff_sample_n = sample_n if sample_n is not None else (10 if incremental else 25)
    sample = items[:eff_sample_n]
    results: dict[int, float] = {}
    mode_lbl = "incremental+kv_cache" if incremental else "one-shot"
    print(
        f"\n[zenz sweep] Sweeping threads={candidates} on {len(sample)} items "
        f"(mode={mode_lbl}, mask={cpu_mask or 'none'})...",
        flush=True,
    )
    for t in candidates:
        with DeviceLlamaServer(adb, model_name, threads=t, port=port, stop_id=stop_id, cpu_mask=cpu_mask):
            client = KeepAliveClient(port)
            try:
                for it in sample[:2]:
                    if incremental:
                        rd = it["reading"]
                        for k in range(1, min(len(rd), 8) + 1):
                            complete_one_timed(port, prompt_of(it["left"], rd[:k]), cache_prompt=True, client=client)
                    else:
                        complete_one_timed(port, prompt_of(it["left"], it["reading"]), cache_prompt=False, client=client)
                infer_list: list[float] = []
                tok_sec_list: list[float] = []
                for it in sample:
                    if incremental:
                        rd = it["reading"]
                        for k in range(1, len(rd) + 1):
                            r = complete_one_timed(port, prompt_of(it["left"], rd[:k]), cache_prompt=True, client=client)
                            infer_list.append(r["infer_ms"])
                            if r["predicted_ms"] > 0 and r["predicted_n"] > 0:
                                tok_sec_list.append(r["predicted_n"] / (r["predicted_ms"] / 1000.0))
                    else:
                        r = complete_one_timed(port, prompt_of(it["left"], it["reading"]), cache_prompt=False, client=client)
                        infer_list.append(r["infer_ms"])
                        if r["predicted_ms"] > 0 and r["predicted_n"] > 0:
                            tok_sec_list.append(r["predicted_n"] / (r["predicted_ms"] / 1000.0))
                mean_ms = statistics.mean(infer_list)
                med_ms = statistics.median(infer_list)
                tps = statistics.mean(tok_sec_list) if tok_sec_list else 0.0
                results[t] = mean_ms
                print(f"  threads={t}: mean={mean_ms:.2f}ms, p50={med_ms:.2f}ms, decode={tps:.1f} tok/s", flush=True)
            finally:
                client.close()
        time.sleep(3.0)
    best_t = min(results, key=lambda k: results[k])
    print(f"[zenz sweep] Best threads = {best_t} (mean={results[best_t]:.2f}ms)", flush=True)
    return best_t, results


def run_zenz_benchmark(
    adb: AdbClient,
    model_name: str,
    model_bytes: int | None,
    dataset_name: str,
    items: list[dict],
    threads: int,
    port: int,
    stop_id: int | None,
    warmup_n: int,
    runs: int,
    out_json_local: pathlib.Path,
    device_info: dict,
    sweep_results: dict[int, float] | None = None,
    cpu_mask: str = "",
    incremental: bool = True,
) -> dict:
    tag = "inc" if incremental else "oneshot"
    total_steps = sum(len(it["reading"]) for it in items) if incremental else len(items)
    temp_before = get_battery_temp_c(adb)
    print(
        f"\n[zenz:{tag} | {dataset_name}] start (threads={threads}, mask={cpu_mask or 'none'}, "
        f"items={len(items)}, steps={total_steps}, cache_prompt={incremental}, warmup_n={warmup_n}, runs={runs}, temp={temp_before}C)...",
        flush=True,
    )

    run_records = []
    first_run_outputs: list[str] | None = None
    last_outputs: list[str] = []
    all_runs_identical = True

    with DeviceLlamaServer(adb, model_name, threads=threads, port=port, stop_id=stop_id, cpu_mask=cpu_mask):
        client = KeepAliveClient(port)
        try:
            for it in items[:warmup_n]:
                if incremental:
                    rd = it["reading"]
                    for k in range(1, min(len(rd), 8) + 1):
                        complete_one_timed(port, prompt_of(it["left"], rd[:k]), cache_prompt=True, client=client)
                else:
                    complete_one_timed(port, prompt_of(it["left"], it["reading"]), cache_prompt=False, client=client)

            for r_idx in range(1, runs + 1):
                t_run0 = time.perf_counter()
                infer_ms_list: list[float] = []
                prompt_ms_list: list[float] = []
                pred_ms_list: list[float] = []
                wall_ms_list: list[float] = []
                final_key_ms_list: list[float] = []
                prompt_n_sum = 0
                cache_n_sum = 0
                pred_n_sum = 0
                outs: list[str] = []

                for idx, it in enumerate(items, 1):
                    rd = it["reading"]
                    left = it["left"]
                    if incremental:
                        final_out = ""
                        final_inf = 0.0
                        for k in range(1, len(rd) + 1):
                            res = complete_one_timed(port, prompt_of(left, rd[:k]), cache_prompt=True, client=client)
                            infer_ms_list.append(res["infer_ms"])
                            prompt_ms_list.append(res["prompt_ms"])
                            pred_ms_list.append(res["predicted_ms"])
                            wall_ms_list.append(res["wall_ms"])
                            prompt_n_sum += res["prompt_n"]
                            cache_n_sum += res["cache_n"]
                            pred_n_sum += res["predicted_n"]
                            if k == len(rd):
                                final_out = res["content"]
                                final_inf = res["infer_ms"]
                        outs.append(final_out)
                        final_key_ms_list.append(final_inf)
                    else:
                        res = complete_one_timed(port, prompt_of(left, rd), cache_prompt=False, client=client)
                        outs.append(res["content"])
                        infer_ms_list.append(res["infer_ms"])
                        prompt_ms_list.append(res["prompt_ms"])
                        pred_ms_list.append(res["predicted_ms"])
                        wall_ms_list.append(res["wall_ms"])
                        final_key_ms_list.append(res["infer_ms"])
                        prompt_n_sum += res["prompt_n"]
                        cache_n_sum += res["cache_n"]
                        pred_n_sum += res["predicted_n"]

                    prog_every = 25 if (incremental and len(items) <= 250) else (100 if incremental else 200)
                    if idx % prog_every == 0 or idx == len(items):
                        tot_tok_in = prompt_n_sum + cache_n_sum
                        hit_pct = (cache_n_sum / tot_tok_in * 100.0) if tot_tok_in > 0 else 0.0
                        print(
                            f"  run {r_idx}/{runs}: items={idx}/{len(items)} steps={len(infer_ms_list)}/{total_steps} "
                            f"(mean={statistics.mean(infer_ms_list):.2f}ms/key, kv_hit={hit_pct:.1f}%, temp={get_battery_temp_c(adb)}C)",
                            flush=True,
                        )

                if first_run_outputs is None:
                    first_run_outputs = outs
                    diff_from_run1 = 0
                else:
                    diff_from_run1 = sum(1 for a, b in zip(first_run_outputs, outs) if a != b)
                    if diff_from_run1 > 0:
                        all_runs_identical = False
                last_outputs = outs

                run_wall_s = time.perf_counter() - t_run0
                sorted_inf = sorted(infer_ms_list)
                sorted_fin = sorted(final_key_ms_list)
                mean_ms = statistics.mean(infer_ms_list)
                p50_ms = sorted_inf[len(sorted_inf) // 2]
                p95_ms = sorted_inf[(len(sorted_inf) * 95) // 100]
                p99_ms = sorted_inf[(len(sorted_inf) * 99) // 100]
                k_drift = min(500, len(infer_ms_list) // 2)
                first_k = statistics.mean(infer_ms_list[:k_drift]) if k_drift > 0 else 0.0
                last_k = statistics.mean(infer_ms_list[-k_drift:]) if k_drift > 0 else 0.0
                tot_tok_in = prompt_n_sum + cache_n_sum
                run_records.append(
                    {
                        "run": r_idx,
                        "n_items": len(items),
                        "n_steps": len(infer_ms_list),
                        "total_ms": sum(infer_ms_list),
                        "wall_sec": run_wall_s,
                        "mean_ms": mean_ms,
                        "p50_ms": p50_ms,
                        "p95_ms": p95_ms,
                        "p99_ms": p99_ms,
                        "final_key_mean_ms": statistics.mean(final_key_ms_list),
                        "final_key_p50_ms": sorted_fin[len(sorted_fin) // 2],
                        "prompt_mean_ms": statistics.mean(prompt_ms_list),
                        "predicted_mean_ms": statistics.mean(pred_ms_list),
                        "wall_mean_ms": statistics.mean(wall_ms_list),
                        "prompt_tokens_total": prompt_n_sum,
                        "cache_tokens_total": cache_n_sum,
                        "kv_cache_hit_ratio": (cache_n_sum / tot_tok_in) if tot_tok_in > 0 else 0.0,
                        "predicted_tokens_total": pred_n_sum,
                        "decode_tok_per_sec": pred_n_sum / (sum(pred_ms_list) / 1000.0) if sum(pred_ms_list) > 0 else 0.0,
                        "http_500_count": 0,
                        "failed_steps": 0,
                        "drift_first_k_ms": first_k,
                        "drift_last_k_ms": last_k,
                        "drift_ratio_last_over_first": (last_k / first_k) if first_k > 0 else 1.0,
                        "output_diff_from_run1": diff_from_run1,
                        "items": [{"id": it["id"], "output": out} for it, out in zip(items, outs)],
                    }
                )
        finally:
            client.close()

    temp_after = get_battery_temp_c(adb)
    acc = evaluate_outputs(items, last_outputs)

    run_means = [r["mean_ms"] for r in run_records]
    run_p50s = [r["p50_ms"] for r in run_records]
    run_p95s = [r["p95_ms"] for r in run_records]
    run_fin_means = [r["final_key_mean_ms"] for r in run_records]
    run_fin_p50s = [r["final_key_p50_ms"] for r in run_records]
    median_idx = sorted(range(len(run_means)), key=lambda i: run_means[i])[len(run_means) // 2]
    rep = run_records[median_idx]

    report = {
        "model": "zenz_v32_small_q5",
        "label": "zenz-v3.2-small (Q5_K_M)",
        "zenz_model_name": model_name,
        "zenz_model_bytes": model_bytes,
        "dataset": dataset_name,
        "incremental": incremental,
        "cache_prompt": incremental,
        "device": device_info,
        "runtime": f"android_llama_server_cpu_t{threads}_{cpu_mask or 'nomask'}",
        "threads": threads,
        "cpu_mask": cpu_mask,
        "thread_sweep_mean_ms": sweep_results,
        "n": len(items),
        "n_steps": total_steps,
        "warmup_n": warmup_n,
        "runs_count": runs,
        "failed_steps": 0,
        "all_runs_identical": all_runs_identical,
        "temp_before_c": temp_before,
        "temp_after_c": temp_after,
        "accuracy_check": acc,
        "summary": {
            "median_run_index": median_idx + 1,
            "mean_ms": statistics.median(run_means),
            "mean_ms_stdev": statistics.stdev(run_means) if len(run_means) > 1 else 0.0,
            "p50_ms": statistics.median(run_p50s),
            "p95_ms": statistics.median(run_p95s),
            "final_key_mean_ms": statistics.median(run_fin_means),
            "final_key_p50_ms": statistics.median(run_fin_p50s),
            "total_sec": statistics.median(run_means) * total_steps / 1000.0,
            "prompt_mean_ms": rep["prompt_mean_ms"],
            "predicted_mean_ms": rep["predicted_mean_ms"],
            "wall_mean_ms": rep["wall_mean_ms"],
            "kv_cache_hit_ratio": rep["kv_cache_hit_ratio"],
            "decode_tok_per_sec": rep["decode_tok_per_sec"],
            "all_run_mean_ms": run_means,
            "drift_first_k_ms": rep["drift_first_k_ms"],
            "drift_last_k_ms": rep["drift_last_k_ms"],
            "drift_ratio_last_over_first": rep["drift_ratio_last_over_first"],
        },
        "runs": run_records,
        "items": [{"id": it["id"], "output": out} for it, out in zip(items, last_outputs)],
    }
    out_json_local.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    s = report["summary"]
    unit = "ms/key" if incremental else "ms"
    print(
        f"[zenz:{tag} | {dataset_name}] steps={total_steps} mean={s['mean_ms']:.2f}{unit} "
        f"(runs={[round(x, 2) for x in run_means]}), p50={s['p50_ms']:.2f}ms, p95={s['p95_ms']:.2f}ms, "
        f"final_mean={s['final_key_mean_ms']:.2f}ms, kv_hit={s['kv_cache_hit_ratio']*100:.1f}%, "
        f"decode={s['decode_tok_per_sec']:.1f} tok/s | "
        f"Acc@1={acc['acc_at_1']*100:.2f}% ({acc['correct']}/{acc['n']}) CER={acc['cer']*100:.2f}% | "
        f"temp={temp_before}->{temp_after}C",
        flush=True,
    )
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Android 実機上で Mozc / Jasmine 変換 / zenz-v3.2-small の変換速度を CPU 統一で計測する"
    )
    ap.add_argument("--adb-serial", default=os.environ.get("ANDROID_SERIAL", ""), help="adb -s 対象シリアル (省略時は接続中の単一端末)")
    ap.add_argument("--app-pkg", default=DEFAULT_APP_PKG, help="計測対象 Android アプリパッケージ名")
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_TMP_DIR, help="結果 JSON および一時ファイルの出力先ディレクトリ")

    ap.add_argument("--ajimee-json", type=pathlib.Path, default=_env_path("JASMINE_AJIMEE_JSON"), help="AJIMEE-Bench evaluation_items.json のパス")
    ap.add_argument("--ajimee-lattices", type=pathlib.Path, default=_env_path("JASMINE_AJIMEE_LATTICES"), help="(任意) 順序・入力を揃える ajimee_lattices.jsonl のパス")
    ap.add_argument(
        "--anthy-items",
        type=pathlib.Path,
        default=_env_path("JASMINE_ANTHY_ITEMS") or (DEFAULT_TMP_DIR / "anthy_corpus1_items.jsonl"),
        help="Anthy corpus.1 の items JSONL パス (scripts/prepare_anthy_corpus1.py で生成)",
    )
    ap.add_argument("--pack-dir", type=pathlib.Path, default=_env_path("JASMINE_PACK_DIR"), help="Pack v2 モデルディレクトリ (例: 5GB/)")
    ap.add_argument("--pack-remote-subdir", default="5GB", help="端末側 bench ディレクトリ配下の Pack v2 サブディレクトリ名")
    ap.add_argument("--llama-pkg-dir", type=pathlib.Path, default=_env_path("JASMINE_LLAMA_PKG_DIR"), help="Android ARM64 版 llama-server と .so を含むディレクトリ")
    ap.add_argument("--zenz-model", type=pathlib.Path, default=_env_path("JASMINE_ZENZ_MODEL"), help="zenz GGUF モデルファイル (例: zenz-v3.2-small-Q5_K_M.gguf)")
    ap.add_argument("--zenz-model-name", default="", help="--skip-setup 時に端末上 /data/local/tmp/speed-bench/ にある GGUF ファイル名を直接指定")

    ap.add_argument("--setup-only", action="store_true", help="端末へのファイル配置のみ実行")
    ap.add_argument("--setup-scope", default="all", choices=["all", "app", "llama"], help="setup 対象スコープ")
    ap.add_argument("--skip-setup", action="store_true", help="端末へのファイル配置をスキップ")
    ap.add_argument("--models", default="base,jasmine_5gb,zenz", help="実行対象 (カンマ区切り: base,jasmine_5gb,zenz)")
    ap.add_argument("--datasets", default="ajimee", help="データセット (カンマ区切り: ajimee,anthy_corpus1)")
    ap.add_argument("--one-shot", action="store_true", help="逐次打鍵ではなく全文一括変換 (one-shot) で計測する")
    ap.add_argument("--profile", action="store_true", help="JasmineConversionProfiler を有効化してコンポーネント別内訳を計測する")
    ap.add_argument("--phase-profile", action="store_true", help="JasmineConversionPhaseProfiler を有効化してフェーズ別・キャッシュ内訳を計測する")
    ap.add_argument("--include-user-dict", action="store_true", help="端末のユーザー辞書をラティスに含める (デフォルトは無効)")
    ap.add_argument("--app-warmup", type=int, default=1)
    ap.add_argument("--app-runs", type=int, default=3)
    ap.add_argument("--zenz-warmup-n", type=int, default=5)
    ap.add_argument("--zenz-runs-ajimee", type=int, default=1)
    ap.add_argument("--zenz-runs-anthy", type=int, default=1)
    ap.add_argument("--zenz-threads", type=int, default=0, help="0 なら本計測と同条件でスイープして自動決定 (Galaxy S25 計測時は 6)")
    ap.add_argument("--zenz-cpu-mask", default="", help="llama-server の --cpu-mask (例: 0x3F)")
    ap.add_argument("--sweep-only", action="store_true", help="Zenz スレッド数スイープのみ実行")
    ap.add_argument("--port", type=int, default=18091)
    ap.add_argument("--interval-sec", type=int, default=10, help="モデル切替時の固定インターバル秒")
    return ap


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()

    # ADB 操作前にすべての引数・入力ファイルを厳格検証する
    model_list, ds_list = validate_args(args)
    datasets = prepare_datasets(
        ds_list=ds_list,
        out_dir=args.out_dir,
        ajimee_json=args.ajimee_json,
        ajimee_lattices=args.ajimee_lattices,
        anthy_items_path=args.anthy_items,
    )

    zenz_model_name = args.zenz_model_name or (args.zenz_model.name if args.zenz_model is not None else "")
    zenz_model_bytes = args.zenz_model.stat().st_size if (args.zenz_model is not None and args.zenz_model.is_file()) else None
    need_zenz_runtime = (not args.setup_only) and (("zenz" in model_list) or args.sweep_only)
    if need_zenz_runtime and not zenz_model_name:
        raise ValueError("zenz モデル名が不明です。--zenz-model または --zenz-model-name を指定してください。")

    adb = AdbClient(serial=args.adb_serial)
    device_info = get_device_info(adb)
    print("[device]", device_info, flush=True)

    if not args.skip_setup:
        effective_scope = args.setup_scope
        if not args.setup_only and effective_scope == "all":
            need_app = any(m in ("base", "jasmine_5gb") for m in model_list)
            need_llama = ("zenz" in model_list) or args.sweep_only
            if need_app and not need_llama:
                effective_scope = "app"
            elif need_llama and not need_app:
                effective_scope = "llama"
        setup_device(
            adb=adb,
            app_pkg=args.app_pkg,
            datasets=datasets,
            pack_dir=args.pack_dir,
            pack_remote_subdir=args.pack_remote_subdir,
            llama_pkg_dir=args.llama_pkg_dir,
            zenz_model=args.zenz_model,
            scope=effective_scope,
            need_pack=("jasmine_5gb" in model_list) or args.setup_only,
        )
    if args.setup_only:
        return

    incremental = not args.one_shot
    file_prefix = "speed_android_inc" if incremental else "speed_android"
    app_bench_dir = f"/sdcard/Android/data/{args.app_pkg}/files/bench"

    with StayOnGuard(adb):
        best_threads = args.zenz_threads
        sweep_res: dict[int, float] | None = None
        stop_id: int | None = None

        if "zenz" in model_list or args.sweep_only:
            stop_id = detect_device_stop_id(adb, zenz_model_name, args.port)
            print(f"[zenz] detected stop_id={stop_id}", flush=True)
            if best_threads <= 0:
                sweep_ds = "ajimee" if "ajimee" in datasets else ds_list[0]
                best_threads, sweep_res = sweep_zenz_threads(
                    adb=adb,
                    model_name=zenz_model_name,
                    items=datasets[sweep_ds][1],
                    port=args.port,
                    stop_id=stop_id,
                    candidates=[1, 2, 4, 6, 8],
                    incremental=incremental,
                    cpu_mask=args.zenz_cpu_mask,
                )
            if args.sweep_only:
                return

        for m_idx, model in enumerate(model_list):
            if m_idx > 0 and args.interval_sec > 0:
                print(f"\n[interval] sleeping {args.interval_sec}s before next model ({model})...", flush=True)
                time.sleep(args.interval_sec)

            for ds in ds_list:
                jsonl_path, items = datasets[ds]
                remote_input = f"{app_bench_dir}/{jsonl_path.name}"
                if model == "base":
                    run_app_benchmark(
                        adb=adb,
                        app_pkg=args.app_pkg,
                        mode="base",
                        dataset_name=ds,
                        items=items,
                        input_remote=remote_input,
                        pack_remote="",
                        pack_dir_local=None,
                        warmup=args.app_warmup,
                        runs=args.app_runs,
                        out_dir=args.out_dir,
                        out_json_local=args.out_dir / f"{file_prefix}_mozc_d0_{ds}.json",
                        device_info=device_info,
                        incremental=incremental,
                        include_user_dict=args.include_user_dict,
                    )
                elif model == "jasmine_5gb":
                    suffix = ("_profile" if args.profile else "") + ("_phase" if args.phase_profile else "")
                    run_app_benchmark(
                        adb=adb,
                        app_pkg=args.app_pkg,
                        mode="jasmine",
                        dataset_name=ds,
                        items=items,
                        input_remote=remote_input,
                        pack_remote=f"{app_bench_dir}/{args.pack_remote_subdir}",
                        pack_dir_local=args.pack_dir,
                        warmup=args.app_warmup,
                        runs=args.app_runs,
                        out_dir=args.out_dir,
                        out_json_local=args.out_dir / f"{file_prefix}_jasmine_5gb{suffix}_{ds}.json",
                        device_info=device_info,
                        incremental=incremental,
                        enable_profile=args.profile,
                        enable_phase_profile=args.phase_profile,
                        include_user_dict=args.include_user_dict,
                    )
                elif model == "zenz":
                    z_runs = args.zenz_runs_ajimee if ds == "ajimee" else args.zenz_runs_anthy
                    run_zenz_benchmark(
                        adb=adb,
                        model_name=zenz_model_name,
                        model_bytes=zenz_model_bytes,
                        dataset_name=ds,
                        items=items,
                        threads=best_threads,
                        port=args.port,
                        stop_id=stop_id,
                        warmup_n=args.zenz_warmup_n,
                        runs=z_runs,
                        out_json_local=args.out_dir / f"{file_prefix}_zenz_v32_small_q5_{ds}.json",
                        device_info=device_info,
                        sweep_results=sweep_res,
                        cpu_mask=args.zenz_cpu_mask,
                        incremental=incremental,
                    )


if __name__ == "__main__":
    main()
