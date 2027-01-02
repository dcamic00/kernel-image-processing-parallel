"""Time and validate one Python convolution mode; same CSV columns as conv_cpp.

To add a new parallel mode, add its name to MODES and a branch to `run_mode`.
"""
import argparse
import csv
import math
import multiprocessing as mp
import os
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image
from joblib import Parallel

import conv_python as cp

from concurrent.futures import ThreadPoolExecutor
from multiprocessing import shared_memory

MODES = (
    "numpy_2d", "numpy_sep",
    "mp_2d", "mp_sep",
    "shm_sep", "threads_sep",
    "joblib_2d", "joblib_sep",
    "numba_2d", "numba_sep",
)

FIELDS = [
    "lang", "mode", "filter", "width", "height", "threads", "schedule", "chunk",
    "iters", "warmup", "runs", "mean_ms", "median_ms", "std_ms", "min_ms", "max_ms",
    "io_read_ms", "io_write_ms", "max_abs_diff_f32", "rmse_f32", "max_abs_diff_u8",
]


def append_csv(csv_path: str, row: dict) -> None:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def compare_with_png(soa: np.ndarray, ref_png: str) -> tuple[int, int, float]:
    """Return (max difference, number of differing values, percentage) against a PNG."""
    out_u8 = cp.soa_to_u8(soa).astype(np.int32)
    ref_u8 = np.asarray(Image.open(ref_png).convert("RGB"), dtype=np.int32)
    if out_u8.shape != ref_u8.shape:
        raise ValueError(f"Shape mismatch: {out_u8.shape} vs {ref_u8.shape}")
    diff = np.abs(out_u8 - ref_u8)
    n_diff = int((diff > 0).sum())
    return int(diff.max()), n_diff, 100.0 * n_diff / diff.size


def measure(one_pass, args) -> tuple[np.ndarray, list[float]]:
    """Warm up, optionally calibrate args.iters, then time args.runs repetitions."""
    def timed_run() -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        for _ in range(args.iters):
            out = one_pass()
        return out, (time.perf_counter() - t0) * 1000.0

    if args.target_ms > 0:
        args.iters = 1
        timed_run()  # cold run: worker start-up, Numba JIT compilation
        args.iters = max(1, math.ceil(args.target_ms / timed_run()[1]))
    for _ in range(args.warmup):
        timed_run()
    results = [timed_run() for _ in range(args.runs)]
    return results[-1][0], [ms for _, ms in results]


def run_mode(src: np.ndarray, kernel: dict, args) -> tuple[np.ndarray, list[float], int, str]:
    """Return (output, times in ms, effective workers, schedule label)."""
    n = args.threads
    if args.mode.startswith("numpy_"):
        fn = cp.conv2d_numpy if args.mode == "numpy_2d" else cp.conv2d_numpy_sep
        out, times = measure(lambda: fn(src, kernel), args)
        return out, times, 1, "none"

    if args.mode.startswith("mp_"):
        fn = cp.conv2d_mp if args.mode == "mp_2d" else cp.conv2d_mp_sep
        with mp.Pool(processes=n) as pool:
            out, times = measure(lambda: fn(src, kernel, n, pool), args)
        return out, times, n, "strip_halo"

    if args.mode.startswith("joblib_"):
        fn = cp.conv2d_joblib if args.mode == "joblib_2d" else cp.conv2d_joblib_sep
        with Parallel(n_jobs=n, backend="loky") as parallel:
            out, times = measure(lambda: fn(src, kernel, n, parallel), args)
        return out, times, n, "strip_halo"

    if args.mode == "shm_sep":
        shm_src = shared_memory.SharedMemory(create=True, size=src.nbytes)
        shm_dst = shared_memory.SharedMemory(create=True, size=src.nbytes)
        src_view = np.ndarray(src.shape, dtype=src.dtype, buffer=shm_src.buf)
        dst_view = np.ndarray(src.shape, dtype=src.dtype, buffer=shm_dst.buf)
        out_view = None
        try:
            np.copyto(src_view, src)
            pool = mp.Pool(
                processes=n,
                initializer=cp._init_shm_worker,
                initargs=(shm_src.name, shm_dst.name, src.shape),
            )
            try:
                out_view, times = measure(
                    lambda: cp.conv2d_shm_sep(dst_view, kernel, n, pool), args
                )
                out = out_view.copy()
            finally:
                pool.close()
                pool.join()
        finally:
            del src_view, dst_view, out_view
            shm_src.close()
            shm_dst.close()
            shm_src.unlink()
            shm_dst.unlink()
        return out, times, n, "strip_halo"

    if args.mode == "threads_sep":
        dst = np.empty_like(src)
        with ThreadPoolExecutor(max_workers=n) as executor:
            out, times = measure(lambda: cp.conv2d_threads_sep(src, dst, kernel, n, executor), args)
        return out, times, n, "strip_halo"

    n = cp.set_numba_threads_safe(n)
    dst = np.empty_like(src)
    if args.mode == "numba_2d":
        out, times = measure(lambda: cp.conv2d_numba(src, dst, kernel), args)
    else:
        tmp = np.empty_like(src)
        out, times = measure(lambda: cp.conv2d_numba_sep(src, tmp, dst, kernel), args)
    return out, times, n, "prange"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", required=True, help="Input image (.png/.jpg).")
    p.add_argument("--output", default="", help="Save the filtered image as PNG.")
    p.add_argument("--filter", default="gauss9", help="sharpen | box3 | gauss3 | gauss9 | gauss15")
    p.add_argument("--mode", default="numba_2d", choices=MODES)
    p.add_argument("--threads", type=int, default=os.cpu_count() or 1, help="Threads or processes.")
    p.add_argument("--warmup", type=int, default=1, help="Discarded warm-up runs (at least 1 for Numba).")
    p.add_argument("--runs", type=int, default=5, help="Timed repetitions.")
    p.add_argument("--iters", type=int, default=1, help="Filter passes per timed run.")
    p.add_argument("--target-ms", type=float, default=0.0,
                   help="Pick --iters so that each timed run lasts about this long.")
    p.add_argument("--verify", action="store_true", help="Compare against numpy_2d.")
    p.add_argument("--compare", default="", help="Compare the uint8 output against a C++ PNG.")
    p.add_argument("--csv", default="", help="Append one result row to this CSV file.")
    args = p.parse_args()
    if args.threads < 1 or args.runs < 1 or args.iters < 1 or args.warmup < 0:
        p.error("--threads, --runs and --iters must be >= 1, --warmup must be >= 0")
    if args.mode.startswith("numba_"):
        args.warmup = max(1, args.warmup)  # never time the JIT compilation
    return args


def main() -> None:
    args = parse_args()
    kernel = cp.get_kernel(args.filter)
    if args.mode.endswith("_sep") and not kernel["separable"]:
        raise ValueError(f"Filter '{args.filter}' is not separable.")

    t0 = time.perf_counter()
    src = cp.load_image_soa(args.input)
    io_read_ms = (time.perf_counter() - t0) * 1000.0
    _, h, w = src.shape

    out, times, workers, sched = run_mode(src, kernel, args)
    mean, median = statistics.mean(times), statistics.median(times)
    std = statistics.stdev(times) if len(times) > 1 else 0.0

    io_write_ms = 0.0
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        cp.save_image_soa(args.output, out)
        io_write_ms = (time.perf_counter() - t0) * 1000.0

    msg = (f"[PY ] mode={args.mode} filter={args.filter} size={w}x{h} threads={workers} "
           f"sched={sched} iters={args.iters} | mean={mean:.2f} ms median={median:.2f} ms "
           f"std={std:.2f} ms min={min(times):.2f} ms | io_r={io_read_ms:.2f} ms")
    diff = ("", "", "")
    if args.verify:
        max_f32, rmse, max_u8 = cp.compute_diff(out, cp.conv2d_numpy(src, kernel))
        diff = (f"{max_f32:.6f}", f"{rmse:.6f}", str(max_u8))
        msg += f" | max_f32={diff[0]} rmse_f32={diff[1]} max_u8={diff[2]}"
    if args.compare:
        c_max, c_cnt, c_pct = compare_with_png(out, args.compare)
        msg += f" | vs_cpp(max_u8={c_max}, diff_vals={c_cnt}, {c_pct:.4f}%)"
    print(msg)

    if args.csv:
        stats = [f"{v:.4f}" for v in (mean, median, std, min(times), max(times), io_read_ms, io_write_ms)]
        append_csv(args.csv, dict(zip(FIELDS, [
            "python", args.mode, args.filter, w, h, workers, sched, 0,
            args.iters, args.warmup, args.runs, *stats, *diff,
        ])))


if __name__ == "__main__":
    main()
