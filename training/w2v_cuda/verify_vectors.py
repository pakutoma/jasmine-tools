# -*- coding: utf-8 -*-
"""Verify vectors.tsv compatibility with kkcgo pack and inspect embedding quality stats."""
import argparse
import math
import sys
import time
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--allow-zero", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    vocab = set()
    with open(args.vocab, "rb") as f:
        for raw in f:
            line = raw.rstrip(b"\r\n")
            if not line or line == b"\x00":
                continue
            vocab.add(line.decode("utf-8"))
    print(f"Loaded vocab={len(vocab)} in {time.time() - t0:.1f}s")

    seen = set()
    norms_sum = 0.0
    norms_sq = 0.0
    sample_vecs = []
    n = 0
    bad_dim = 0
    bad_float = 0
    oov = 0
    dup = 0
    zero = 0

    with open(args.vectors, encoding="utf-8") as f:
        for line in f:
            w, rest = line.rstrip("\n").split("\t", 1)
            if w in seen:
                dup += 1
            seen.add(w)
            if w not in vocab:
                oov += 1
            arr = np.fromstring(rest, dtype=np.float32, sep=" ")
            if arr.size != args.dim:
                bad_dim += 1
                continue
            if not np.isfinite(arr).all():
                bad_float += 1
                continue
            sq = float(np.dot(arr, arr))
            if sq == 0.0:
                zero += 1
            norm = math.sqrt(sq)
            norms_sum += norm
            norms_sq += norm * norm
            if n < 100_000:
                sample_vecs.append(arr)
            n += 1

    mat = np.vstack(sample_vecs)
    norms = np.linalg.norm(mat, axis=1)
    nonzero_mask = norms > 0
    mat_n = mat[nonzero_mask] / norms[nonzero_mask, None]
    rng = np.random.default_rng(1)
    a = rng.integers(0, len(mat_n), 20_000)
    b = rng.integers(0, len(mat_n), 20_000)
    rcos = (mat_n[a] * mat_n[b]).sum(axis=1)

    mean_norm = norms_sum / max(n, 1)
    std_norm = math.sqrt(max(0.0, norms_sq / max(n, 1) - mean_norm * mean_norm))
    print(
        f"vectors={n} dim={args.dim} bad_dim={bad_dim} bad_float={bad_float} "
        f"zero={zero} dup={dup} oov={oov}\n"
        f"norm mean={mean_norm:.4f} std={std_norm:.4f} | "
        f"rand_cos mean={rcos.mean():.4f} std={rcos.std():.4f} ({time.time() - t0:.1f}s)"
    )
    if bad_dim or bad_float or dup or oov or (zero and not args.allow_zero):
        sys.exit(1)


if __name__ == "__main__":
    main()
