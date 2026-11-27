#!/usr/bin/env python3
"""Compares tge's matmul throughput against NumPy's, and discloses
which BLAS backend NumPy is using (see README "Benchmark
methodology" -- a matmul benchmark that doesn't disclose this is
comparing against an unknown, possibly multithreaded, hand-tuned
assembly kernel without saying so).

Writes raw CSV (results/bench_numpy_matmul.csv) with the same
size/variant/mean_latency_ms/gflops columns as
results/bench_matmul.csv (from the C++ benchmark) so the two can be
read side by side.
"""
from __future__ import annotations

import csv
import io
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = 1234


def blas_summary() -> str:
    buf = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = buf
    try:
        np.show_config()
    finally:
        sys.stdout = old_stdout
    text = buf.getvalue()
    for line in text.splitlines():
        if '"name"' in line and ("blas" in text.lower()):
            pass
    # np.show_config(mode="dicts") is cleaner where available (NumPy >= 2.0).
    try:
        config = np.show_config(mode="dicts")
        blas = config["Build Dependencies"]["blas"]
        return f'{blas.get("name", "unknown")} (found={blas.get("found", "unknown")})'
    except Exception:
        return "unknown (see `python -c 'import numpy; numpy.show_config()'`)"


def main() -> None:
    print(f"NumPy version: {np.__version__}")
    print(f"BLAS backend: {blas_summary()}")

    rng = np.random.default_rng(SEED)
    sizes = [32, 64, 128, 256, 512]
    rows = []
    for n in sizes:
        a = rng.normal(size=(n, n)).astype(np.float32)
        b = rng.normal(size=(n, n)).astype(np.float32)
        iterations = 20 if n <= 128 else 5
        a @ b  # warmup
        start = time.perf_counter()
        for _ in range(iterations):
            a @ b
        elapsed_ms = (time.perf_counter() - start) * 1000.0 / iterations
        flops = 2.0 * n**3
        gflops = (flops / (elapsed_ms / 1000.0)) / 1e9
        rows.append((n, "numpy", elapsed_ms, gflops))
        print(f"n={n}: {elapsed_ms:.4f} ms/call, {gflops:.1f} GFLOP/s")

    out_path = REPO_ROOT / "results" / "bench_numpy_matmul.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["size", "variant", "mean_latency_ms", "gflops"])
        writer.writerows(rows)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
