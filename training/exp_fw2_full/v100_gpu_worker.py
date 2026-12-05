# -*- coding: utf-8 -*-
"""GPU サーバー オンサーバー完結・常駐 Go 特徴抽出 + 並列 LightGBM CUDA 学習ランナー。

使い方 ($KKC_WORK_ROOT 上):
  # 1) 速度・精度パリティベンチ (GPU 3並列 vs GPU 1枚共有Dataset vs CPU 共有Dataset)
  python v100_gpu_worker.py --mode bench --cols-file denoised_cols_155.json --thresh '{"wng":...}'

  # 2) 常駐 Go バッチ + 3-GPU 並列による複数試行連続評価 (JSONL 入力)
  python v100_gpu_worker.py --mode batch --cols-file denoised_cols_155.json --jobs-jsonl jobs.jsonl --out-jsonl results.jsonl
"""
import argparse
import gc
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import lgb_lib as L  # noqa: E402


def _gpu_seed_worker(args):
    """1 GPU = 1 seed の並列ワーカー (spawn プロセス)。"""
    raw_dir, seed, gpu_id, num_threads, fast_search, save_dir, tag = args
    t0 = time.time()
    import lightgbm as lgb

    d = L.load_raw_feat_dir(raw_dir)
    cols = d["cols"]
    tr = d["train"]
    va = d["valid"]
    Xva = np.asarray(va["X"], dtype=np.float32)

    params = L.make_lgb_params(
        seed=seed,
        num_threads=num_threads,
        device="cuda",
        gpu_device_id=gpu_id,
    )
    t_ds = time.time()
    dtr = lgb.Dataset(
        tr["X"], tr["y"], group=tr["groups"], feature_name=cols,
        params=params, free_raw_data=True,
    )
    dtr.construct()
    ds_sec = time.time() - t_ds

    t_tr = time.time()
    m = lgb.train(params, dtr, num_boost_round=L.T_MAX, valid_sets=[])
    train_sec = time.time() - t_tr

    t_ev = time.time()
    ev = L._eval_booster_plan_a(m, Xva, va, num_threads=num_threads, verify_inc=(not fast_search))
    eval_sec = time.time() - t_ev

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        m.save_model(os.path.join(save_dir, f"{tag}_s{seed}.txt"), num_iteration=ev["n_trees"])

    ev.pop("sc_at_t_star", None)
    ev["seed"] = int(seed)
    ev["gpu_id"] = int(gpu_id)
    ev["construct_sec"] = round(ds_sec, 2)
    ev["train_sec"] = round(train_sec, 2)
    ev["eval_sec"] = round(eval_sec, 2)
    ev["worker_total_sec"] = round(time.time() - t0, 2)
    del dtr, m
    gc.collect()
    return ev


def run_parallel_gpu_seeds(raw_dir, tag, seeds=(1, 2, 3), gpus=(0, 1, 2), threads_per_worker=4, fast_search=True, save_dir=""):
    """複数 seed を複数 GPU (1 GPU = 1 seed) で並列学習する。"""
    t0 = time.time()
    ctx = mp.get_context("spawn")
    n_par = min(len(seeds), len(gpus))
    tasks = [
        (raw_dir, int(sd), int(gpus[i % len(gpus)]), int(threads_per_worker), fast_search, save_dir, tag)
        for i, sd in enumerate(seeds)
    ]
    with ctx.Pool(processes=n_par) as pool:
        per_seed = pool.map(_gpu_seed_worker, tasks)
    per_seed.sort(key=lambda r: r["seed"])
    vmins = [r["v_ll_min"] for r in per_seed]
    vstars = [r["v_ll_star"] for r in per_seed]
    sms = [r["net0_smooth_star"] for r in per_seed]
    ndcgs = [r["valid_ndcg1"] for r in per_seed]
    return {
        "tag": tag,
        "device": f"cuda_par{n_par}",
        "gpus": list(gpus[:n_par]),
        "seeds": [int(s) for s in seeds],
        "total_sec": round(time.time() - t0, 2),
        "per_seed": per_seed,
        "mean_v_ll_min": float(np.mean(vmins)),
        "std_v_ll_min": float(np.std(vmins)),
        "mean_v_ll_star": float(np.mean(vstars)),
        "mean_net0_smooth_star": float(np.mean(sms)),
        "std_net0_smooth_star": float(np.std(sms)),
        "mean_valid_ndcg1": float(np.mean(ndcgs)),
    }


def _gpu_shared_3seed_worker(args):
    """1 GPU 専任で lgb.Dataset.construct() を 1 回だけ構築し、複数 seed を連続学習するワーカー (spawn 子プロセス).

    - CUDA_DEVICE_ORDER=PCI_BUS_ID と CUDA_VISIBLE_DEVICES=<gpu_id> を LightGBM ロード前に設定し、
      物理 GPU 1 を OS/CUDA 層で完全遮断する (LightGBM へは論理 gpu_device_id=0 を渡す)。
    - 結果は Queue ではなく raw_dir/worker_result.json 経由で受け渡し、パイプ詰まり・レースを根絶する。
    """
    raw_dir, tag, seeds, gpu_id, num_threads, fast_search, save_dir, result_path = args
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(int(gpu_id))
    payload = None
    try:
        d = L.load_raw_feat_dir(raw_dir)
        res = L.train_multiseed_shared_dataset(
            tag,
            d["cols"],
            d["train"]["X"],
            d["train"]["y"],
            d["train"]["groups"],
            d["valid"],
            seeds=seeds,
            models_dir=(save_dir if save_dir else None),
            save_models=bool(save_dir),
            fast_search=fast_search,
            device="cuda",
            gpu_device_id=0,
            num_threads=num_threads,
            deterministic=False,
        )
        res["gpu_id"] = int(gpu_id)
        del d
        gc.collect()
        payload = {"ok": True, "result": res}
    except Exception as e:
        import traceback
        payload = {"ok": False, "error": repr(e), "traceback": traceback.format_exc()}
    finally:
        if payload is not None:
            tmp = result_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, result_path)


class TwoGpuTrialPipeline:
    """Go 常駐特徴抽出 (CPU) と複数 GPU 専任ワーカー (各 1-GPU 共有 Dataset 3-seed) をパイプライン並列実行する。

    - 各 GPU スロットごとに spawn 子プロセスを 1 試行ずつ起動・終了することで、VRAM 断片化とメモリリークをゼロに保つ。
    - CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES で物理 GPU 1 を完全遮断する。
    - 学習完了直後に /dev/shm/<tag> を即座に削除し、GPU 温度・NaN 異常を厳格チェックする。
    """

    def __init__(
        self,
        extractor,
        gpus=(0, 2),
        seeds=(1, 2, 3),
        threads_per_gpu=8,
        shm_root="/dev/shm/kkc_fast_tmp",
        fast_search=True,
        max_temp_c=80.0,
        allow_gpu1=False,
    ):
        self.gpus = [int(g) for g in gpus]
        if not self.gpus:
            raise ValueError("gpus must not be empty")
        if (not allow_gpu1) and (1 in self.gpus):
            raise ValueError("GPU 1 is excluded for safety/performance (use gpus=(0, 2))")
        self.extractor = extractor
        self.seeds = tuple(int(s) for s in seeds)
        self.threads_per_gpu = int(threads_per_gpu)
        self.shm_root = shm_root
        self.fast_search = bool(fast_search)
        self.max_temp_c = float(max_temp_c)
        self.ctx = mp.get_context("spawn")
        # gpu_id -> None or dict(proc, result_path, tag, raw_dir, meta, t_submit, go_sec, gpu_id)
        self.slots = {g: None for g in self.gpus}
        os.makedirs(self.shm_root, exist_ok=True)

    def free_gpus(self):
        return [g for g in self.gpus if self.slots[g] is None]

    def busy_count(self):
        return sum(1 for g in self.gpus if self.slots[g] is not None)

    def submit_trial(self, tag, thresh, quant_counts="log11", quant_w2v="int8", meta=None, save_dir="", gpu_id=None):
        """空き GPU に 1 試行を投入する (Go 抽出は同期実行、GPU 学習は非同期起動)。"""
        free = self.free_gpus()
        if not free:
            raise RuntimeError("No free GPU slot available; call wait_any() first")
        gid = free[0] if gpu_id is None else int(gpu_id)
        if gid not in self.slots or self.slots[gid] is not None:
            raise RuntimeError(f"Requested GPU {gid} is not free")

        raw_dir = os.path.join(self.shm_root, f"trial_{tag}")
        if os.path.isdir(raw_dir):
            shutil.rmtree(raw_dir)
        t_ext = time.time()
        r_ext = self.extractor.extract(
            raw_dir,
            thresh,
            quant_counts=quant_counts,
            quant_w2v=quant_w2v,
            write_labels=True,
        )
        if not r_ext.get("ok"):
            raise RuntimeError(f"Go extract failed for {tag}: {r_ext}")
        go_sec = round(time.time() - t_ext, 2)

        result_path = os.path.join(raw_dir, "worker_result.json")
        proc = self.ctx.Process(
            target=_gpu_shared_3seed_worker,
            args=((raw_dir, tag, self.seeds, gid, self.threads_per_gpu, self.fast_search, save_dir, result_path),),
        )
        proc.start()
        self.slots[gid] = {
            "proc": proc,
            "result_path": result_path,
            "tag": tag,
            "raw_dir": raw_dir,
            "meta": meta,
            "t_submit": t_ext,
            "go_sec": go_sec,
            "gpu_id": gid,
        }
        return gid, go_sec

    def _collect_slot(self, gid):
        slot = self.slots[gid]
        proc = slot["proc"]
        result_path = slot["result_path"]
        raw_dir = slot["raw_dir"]
        tag = slot["tag"]
        try:
            proc.join()
            payload = None
            if os.path.isfile(result_path):
                with open(result_path, encoding="utf-8") as rf:
                    payload = json.load(rf)
            if proc.exitcode != 0:
                raise RuntimeError(f"GPU {gid} worker crashed for {tag} exitcode={proc.exitcode} payload={payload}")
            if payload is None:
                raise RuntimeError(f"GPU {gid} worker exited without writing {result_path} for {tag}")
            if not payload.get("ok"):
                raise RuntimeError(f"GPU {gid} worker error for {tag}: {payload.get('error')}\n{payload.get('traceback','')}")
            res = payload["result"]
            # NaN / Inf / 異常値厳格ガード
            v_ll = float(res["mean_v_ll_min"])
            sm = float(res["mean_net0_smooth_star"])
            if not (np.isfinite(v_ll) and np.isfinite(sm)):
                raise RuntimeError(f"Non-finite metric detected for {tag}: v_ll={v_ll} sm={sm}")
            for ps in res["per_seed"]:
                if int(ps["n_trees"]) <= 0 or not np.isfinite(ps["v_ll_min"]) or not np.isfinite(ps["net0_smooth_star"]):
                    raise RuntimeError(f"Invalid per-seed result for {tag}: {ps}")

            temps = query_gpu_temps(strict=True)
            active_temps = [t for t in temps if t["gpu"] in self.gpus]
            if len(active_temps) != len(self.gpus):
                raise RuntimeError(f"Missing GPU telemetry for active gpus={self.gpus}: got {temps}")
            if any((t["temp_c"] is None) or (not np.isfinite(t["temp_c"])) or (t["temp_c"] >= self.max_temp_c) for t in active_temps):
                raise RuntimeError(f"GPU thermal safety stop (>= {self.max_temp_c}C): {temps}")

            return {
                "tag": tag,
                "gpu_id": gid,
                "go_sec": slot["go_sec"],
                "train_sec": res["total_sec"],
                "wall_sec": round(time.time() - slot["t_submit"], 2),
                "train_result": res,
                "meta": slot["meta"],
                "temps": temps,
            }
        finally:
            self.slots[gid] = None
            shutil.rmtree(raw_dir, ignore_errors=True)

    def poll_completed(self):
        """完了済みの GPU スロットがあればすべて回収してリストで返す。"""
        done = []
        for gid in list(self.gpus):
            slot = self.slots[gid]
            if slot is not None and (not slot["proc"].is_alive()):
                done.append(self._collect_slot(gid))
        return done

    def wait_any(self, poll_sec=0.5):
        """稼働中スロットのうち少なくとも 1 つが完了するまで待ち、完了分をすべて返す。"""
        if self.busy_count() == 0:
            return []
        while True:
            done = self.poll_completed()
            if done:
                return done
            time.sleep(poll_sec)

    def wait_all(self, poll_sec=0.5):
        """稼働中の全スロットが完了するまで待ってすべて回収する。"""
        out = []
        while self.busy_count() > 0:
            out.extend(self.wait_any(poll_sec=poll_sec))
        return out

    def abort_all(self):
        """エラー時に稼働中子プロセスと /dev/shm 一時領域をすべてクリーンに停止・削除する。"""
        for gid in list(self.gpus):
            slot = self.slots[gid]
            if slot is not None:
                try:
                    if slot["proc"].is_alive():
                        slot["proc"].terminate()
                        slot["proc"].join(timeout=5)
                    if slot["proc"].is_alive():
                        slot["proc"].kill()
                        slot["proc"].join(timeout=5)
                except Exception:
                    pass
                shutil.rmtree(slot["raw_dir"], ignore_errors=True)
                self.slots[gid] = None


def _parse_opt_float(s):
    try:
        return float(s)
    except Exception:
        return None


def query_gpu_temps(strict=True):
    """nvidia-smi で GPU 温度・電力・VRAM を取得する。strict=True の場合、失敗・温度取得不能で即停止する。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,temperature.gpu,power.draw,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=15,
        ).strip()
    except Exception as e:
        if strict:
            raise RuntimeError(f"nvidia-smi failed: {e}") from e
        return []
    rows = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        gpu_idx = int(parts[0])
        temp_c = _parse_opt_float(parts[1])
        if strict and (temp_c is None or not np.isfinite(temp_c)):
            raise RuntimeError(f"Invalid GPU temperature from nvidia-smi: {line!r}")
        rows.append({
            "gpu": gpu_idx,
            "temp_c": temp_c,
            "power_w": _parse_opt_float(parts[2]),
            "mem_mib": _parse_opt_float(parts[3]),
        })
    if strict and not rows:
        raise RuntimeError("nvidia-smi returned no GPU rows")
    return rows


class PersistentFeatureExtractor:
    """kkcgo_fw2_linux features -batch-stdin を常駐起動して RAM 常駐のまま特徴行列を生成する。"""

    def __init__(self, kkcgo_bin, work_root, load_cache, samples_bin, w2v_cache, cols_file, filter_scores, threads=12):
        env = os.environ.copy()
        env["KKC_CORPUS"] = "corpus_fw2_full"
        cmd = [
            kkcgo_bin, "features",
            "-load-cache", load_cache,
            "-samples-bin", samples_bin,
            "-w2v-cache", w2v_cache,
            "-cols-file", cols_file,
            "-filter-scores", filter_scores,
            "-batch-stdin",
            "-threads", str(threads),
            "train", "valid",
        ]
        self.proc = subprocess.Popen(
            cmd, cwd=work_root, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        t0 = time.time()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.wait()
                raise RuntimeError(f"kkcgo batch exited early rc={rc}")
            print("  [go]", line.rstrip(), flush=True)
            if line.startswith("[batch:ready]"):
                break
        self.init_sec = round(time.time() - t0, 2)

    def extract(self, out_dir, thresh, quant_counts="log11", quant_w2v="int8", write_labels=True):
        req = {
            "out": out_dir,
            "thresh": thresh,
            "quant_counts": quant_counts,
            "quant_w2v": quant_w2v,
            "names": ["train", "valid"],
            "write_labels": write_labels,
        }
        self.proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.wait()
                raise RuntimeError(f"kkcgo batch died rc={rc}")
            print("  [go]", line.rstrip(), flush=True)
            if line.startswith("BATCH_RESULT "):
                return json.loads(line[len("BATCH_RESULT "):])

    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
            self.proc.wait(timeout=10)


def main():
    default_work_root = os.environ.get("KKC_WORK_ROOT", os.path.join(".", "work_kkc"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("bench", "batch"), required=True)
    ap.add_argument("--work-root", default=default_work_root)
    ap.add_argument("--kkcgo", default=None)
    ap.add_argument("--load-cache", default=None)
    ap.add_argument("--samples-bin", default=None)
    ap.add_argument("--w2v-cache", default=None)
    ap.add_argument("--filter-scores", default=None)
    ap.add_argument("--cols-file", required=True)
    ap.add_argument("--shm-root", default="/dev/shm/kkc_fast_tmp")
    ap.add_argument("--gpus", default="0,2")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--go-threads", type=int, default=12)
    ap.add_argument("--threads-per-gpu", type=int, default=8)
    ap.add_argument("--thresh", default='{"wng":0.2573233342298918,"cwn":0.232245346636425,"chr":5.57755216479126,"pmi":237.16355295871682,"w2v":19.37274511877173}')
    ap.add_argument("--quant-w2v", default="int8")
    ap.add_argument("--jobs-jsonl", default="")
    ap.add_argument("--out-jsonl", default="")
    ap.add_argument("--run-cpu-ref", action="store_true", help="bench モードで CPU 3-seed 共有 Dataset とも比較する")
    ap.add_argument("--max-temp-c", type=float, default=80.0)
    args = ap.parse_args()

    if args.kkcgo is None:
        args.kkcgo = os.environ.get("JASMINE_BIN") or os.path.join(args.work_root, "bin", "jasmine-conversion")
    if args.load_cache is None:
        args.load_cache = os.path.join(args.work_root, "cache_yomi4b")
    if args.samples_bin is None:
        args.samples_bin = os.path.join(args.work_root, "fast_cache", "samples_yomi4b.bin")
    if args.w2v_cache is None:
        args.w2v_cache = os.path.join(args.work_root, "fast_cache", "w2v_minicache.bin")
    if args.filter_scores is None:
        args.filter_scores = os.path.join(args.work_root, "curves_meta_v2_winner")

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    if 1 in gpus:
        raise ValueError("GPU 1 is excluded (use --gpus 0,2)")
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    ext = PersistentFeatureExtractor(
        args.kkcgo, args.work_root, args.load_cache, args.samples_bin,
        args.w2v_cache, args.cols_file, args.filter_scores, threads=args.go_threads,
    )
    try:
        if args.mode == "bench":
            th = json.loads(args.thresh)
            raw_dir = os.path.join(args.shm_root, "bench_trial")
            if os.path.isdir(raw_dir):
                shutil.rmtree(raw_dir)
            print("=== [1] Go Persistent Extract -> /dev/shm (trial 1) ===", flush=True)
            r_ext1 = ext.extract(raw_dir, th, quant_counts="log11", quant_w2v=args.quant_w2v)
            print(f"Go extract #1 (on /dev/shm): {r_ext1['elapsed_s']}s (init={ext.init_sec}s)", flush=True)

            print("=== [2] LightGBM CUDA 3-GPU Parallel (3-seed) ===", flush=True)
            r_par = run_parallel_gpu_seeds(raw_dir, "bench_par3", seeds=seeds, gpus=gpus, threads_per_worker=4, fast_search=True)
            print(json.dumps(r_par, indent=2), flush=True)
            temps = query_gpu_temps()
            print("GPU temps after 3-GPU par:", temps, flush=True)

            print("=== [3] LightGBM CUDA 1-GPU Shared Dataset (3-seed) ===", flush=True)
            d = L.load_raw_feat_dir(raw_dir)
            r_gpu1 = L.train_multiseed_shared_dataset(
                "bench_gpu1", d["cols"],
                d["train"]["X"], d["train"]["y"], d["train"]["groups"],
                d["valid"], seeds=seeds, fast_search=True, device="cuda", gpu_device_id=gpus[0], num_threads=12,
            )
            print(json.dumps(r_gpu1, indent=2), flush=True)

            r_cpu = None
            if args.run_cpu_ref:
                print("=== [4] LightGBM CPU Shared Dataset (3-seed, 12T) ===", flush=True)
                r_cpu = L.train_multiseed_shared_dataset(
                    "bench_cpu", d["cols"],
                    d["train"]["X"], d["train"]["y"], d["train"]["groups"],
                    d["valid"], seeds=seeds, fast_search=True, device="cpu", num_threads=12, deterministic=True,
                )
                print(json.dumps(r_cpu, indent=2), flush=True)

            del d
            gc.collect()
            shutil.rmtree(raw_dir, ignore_errors=True)

            summary = {
                "go_init_sec": ext.init_sec,
                "go_extract_shm_sec": r_ext1["elapsed_s"],
                "gpu_par3": r_par,
                "gpu1_shared": r_gpu1,
                "cpu_shared": r_cpu,
                "e2e_gpu_par3_sec": round(r_ext1["elapsed_s"] + r_par["total_sec"], 2),
                "e2e_gpu1_shared_sec": round(r_ext1["elapsed_s"] + r_gpu1["total_sec"], 2),
                "temps": query_gpu_temps(),
            }
            print("=== BENCH_SUMMARY ===", flush=True)
            print(json.dumps(summary, indent=2), flush=True)
        else:
            os.makedirs(os.path.dirname(os.path.abspath(args.out_jsonl)), exist_ok=True)
            jobs = []
            with open(args.jobs_jsonl, encoding="utf-8") as jf:
                for line in jf:
                    line = line.strip()
                    if line:
                        jobs.append(json.loads(line))
            pipe = TwoGpuTrialPipeline(
                ext,
                gpus=gpus,
                seeds=seeds,
                threads_per_gpu=args.threads_per_gpu,
                shm_root=args.shm_root,
                fast_search=True,
                max_temp_c=args.max_temp_c,
            )
            try:
                with open(args.out_jsonl, "a", encoding="utf-8") as of:
                    def _write_done(items):
                        for item in items:
                            r_tr = item["train_result"]
                            rec = {
                                "tag": item["tag"],
                                "gpu_id": item["gpu_id"],
                                "go_sec": item["go_sec"],
                                "train_sec": item["train_sec"],
                                "wall_sec": item["wall_sec"],
                                "mean_v_ll_min": r_tr["mean_v_ll_min"],
                                "std_v_ll_min": r_tr["std_v_ll_min"],
                                "mean_net0_smooth_star": r_tr["mean_net0_smooth_star"],
                                "std_net0_smooth_star": r_tr["std_net0_smooth_star"],
                                "mean_valid_ndcg1": r_tr["mean_valid_ndcg1"],
                                "per_seed": r_tr["per_seed"],
                                "temps": item["temps"],
                                "meta": item["meta"],
                            }
                            of.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            of.flush()

                    for job in jobs:
                        while not pipe.free_gpus():
                            _write_done(pipe.wait_any())
                        pipe.submit_trial(
                            job["tag"],
                            job["thresh"],
                            quant_counts=job.get("quant_counts", "log11"),
                            quant_w2v=job.get("quant_w2v", args.quant_w2v),
                            meta=job.get("meta"),
                        )
                    _write_done(pipe.wait_all())
            except Exception:
                pipe.abort_all()
                raise
    finally:
        ext.close()


if __name__ == "__main__":
    main()
