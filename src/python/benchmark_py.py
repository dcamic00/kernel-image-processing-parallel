import argparse
import csv
import multiprocessing as mp
import os
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image
from joblib import Parallel

from conv_python import (
    compute_diff,
    conv2d_joblib,
    conv2d_joblib_sep,
    conv2d_mp,
    conv2d_mp_sep,
    conv2d_numba,
    conv2d_numba_sep,
    conv2d_numpy,
    conv2d_numpy_sep,
    get_kernel,
    load_image_soa,
    save_image_soa,
    set_numba_threads_safe,
    soa_to_u8,
)

MODES = (
    "numpy_2d",
    "numpy_sep",
    "mp_2d",
    "mp_sep",
    "joblib_2d",
    "joblib_sep",
    "numba_2d",
    "numba_sep",
)


def append_csv(csv_path: str, row: dict) -> None:
    p = Path(csv_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    exists = p.exists()
    fieldnames = [
        "lang", "mode", "filter", "width", "height", "threads", "schedule", "chunk",
        "iters", "warmup", "runs", "mean_ms", "median_ms", "std_ms", "min_ms",
        "io_read_ms", "io_write_ms", "max_abs_diff_f32", "rmse_f32", "max_abs_diff_u8",
    ]
    with p.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def compare_with_png(soa: np.ndarray, ref_png: str) -> tuple[int, int, float]:
    out_u8 = soa_to_u8(soa).astype(np.int32)
    ref_u8 = np.asarray(Image.open(ref_png).convert("RGB"), dtype=np.int32)
    if out_u8.shape != ref_u8.shape:
        raise ValueError(f"Dimensiones distintas: {out_u8.shape} vs {ref_u8.shape}")
    diff = np.abs(out_u8 - ref_u8)
    max_diff = int(diff.max())
    n_diff = int((diff > 0).sum())
    pct_diff = 100.0 * n_diff / diff.size
    return max_diff, n_diff, pct_diff


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark y validacion de convolucion 2D en Python.")
    parser.add_argument("--input", required=True, help="Imagen de entrada (.png/.jpg).")
    parser.add_argument("--output", default="", help="Ruta PNG de salida opcional.")
    parser.add_argument("--filter", default="gauss9", help="sharpen | box3 | gauss3 | gauss9 | gauss15")
    parser.add_argument("--mode", default="numba_2d", choices=MODES)
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--iters", type=int, default=1)
    parser.add_argument("--verify", action="store_true", help="Compara contra numpy_2d.")
    parser.add_argument("--compare", default="", help="Compara salida uint8 contra un PNG de C++.")
    parser.add_argument("--csv", default="", help="Archivo CSV al que anadir la fila de resultados.")
    args = parser.parse_args()

    if args.threads < 1:
        raise ValueError("--threads debe ser >= 1")
    if args.warmup < 0:
        raise ValueError("--warmup debe ser >= 0")
    if args.runs < 1:
        raise ValueError("--runs debe ser >= 1")
    if args.iters < 1:
        raise ValueError("--iters debe ser >= 1")

    kernel = get_kernel(args.filter)
    if args.mode.endswith("_sep") and not kernel["separable"]:
        raise ValueError(f"El filtro '{args.filter}' no es separable.")

    t_io0 = time.perf_counter()
    src = load_image_soa(args.input)
    io_read_ms = (time.perf_counter() - t_io0) * 1000.0
    _, h, w = src.shape

    eff_threads = 1 if args.mode.startswith("numpy_") else args.threads
    sched_label = "none" if args.mode.startswith("numpy_") else (
        "prange" if args.mode.startswith("numba_") else "strip_halo"
    )

    times_ms: list[float] = []
    out: np.ndarray | None = None

    if args.mode == "numpy_2d":
        def run_once():
            res = None
            for _ in range(args.iters):
                res = conv2d_numpy(src, kernel)
            return res
        for _ in range(args.warmup):
            out = run_once()
        for _ in range(args.runs):
            t0 = time.perf_counter()
            out = run_once()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    elif args.mode == "numpy_sep":
        def run_once():
            res = None
            for _ in range(args.iters):
                res = conv2d_numpy_sep(src, kernel)
            return res
        for _ in range(args.warmup):
            out = run_once()
        for _ in range(args.runs):
            t0 = time.perf_counter()
            out = run_once()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    elif args.mode in ("mp_2d", "mp_sep"):
        fn = conv2d_mp if args.mode == "mp_2d" else conv2d_mp_sep
        with mp.Pool(processes=eff_threads) as pool:
            def run_once():
                res = None
                for _ in range(args.iters):
                    res = fn(src, kernel, eff_threads, pool)
                return res
            for _ in range(args.warmup):
                out = run_once()
            for _ in range(args.runs):
                t0 = time.perf_counter()
                out = run_once()
                times_ms.append((time.perf_counter() - t0) * 1000.0)

    elif args.mode in ("joblib_2d", "joblib_sep"):
        fn = conv2d_joblib if args.mode == "joblib_2d" else conv2d_joblib_sep
        with Parallel(n_jobs=eff_threads, backend="loky") as parallel:
            def run_once():
                res = None
                for _ in range(args.iters):
                    res = fn(src, kernel, eff_threads, parallel)
                return res
            for _ in range(args.warmup):
                out = run_once()
            for _ in range(args.runs):
                t0 = time.perf_counter()
                out = run_once()
                times_ms.append((time.perf_counter() - t0) * 1000.0)

    elif args.mode in ("numba_2d", "numba_sep"):
        eff_threads = set_numba_threads_safe(args.threads)
        dst = np.empty_like(src)
        tmp = np.empty_like(src) if args.mode == "numba_sep" else None

        def run_once():
            for _ in range(args.iters):
                if args.mode == "numba_2d":
                    conv2d_numba(src, dst, kernel)
                else:
                    conv2d_numba_sep(src, tmp, dst, kernel)
            return dst

        # Warm-up obligatorio para excluir la compilacion JIT
        out = run_once()
        for _ in range(max(0, args.warmup - 1)):
            out = run_once()
        for _ in range(args.runs):
            t0 = time.perf_counter()
            out = run_once()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    assert out is not None

    mean_ms = statistics.mean(times_ms)
    median_ms = statistics.median(times_ms)
    std_ms = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0
    min_ms = min(times_ms)

    io_write_ms = 0.0
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        tw0 = time.perf_counter()
        save_image_soa(args.output, out)
        io_write_ms = (time.perf_counter() - tw0) * 1000.0

    has_diff = False
    max_f32 = rmse_f32 = 0.0
    max_u8 = 0
    if args.verify:
        if args.mode == "numpy_2d":
            has_diff = True
        else:
            ref = conv2d_numpy(src, kernel)
            max_f32, rmse_f32, max_u8 = compute_diff(out, ref)
            has_diff = True

    msg = (
        f"[PY ] mode={args.mode} filter={args.filter} size={w}x{h} "
        f"threads={eff_threads} sched={sched_label} iters={args.iters} | "
        f"mean={mean_ms:.2f} ms median={median_ms:.2f} ms std={std_ms:.2f} ms min={min_ms:.2f} ms | "
        f"io_r={io_read_ms:.2f} ms"
    )
    if args.output:
        msg += f" io_w={io_write_ms:.2f} ms"
    if has_diff:
        msg += f" | max_f32={max_f32:.6f} rmse_f32={rmse_f32:.6f} max_u8={max_u8}"
    if args.compare:
        c_max, c_cnt, c_pct = compare_with_png(out, args.compare)
        msg += f" | vs_cpp(max_u8={c_max}, diff_vals={c_cnt}, {c_pct:.4f}%)"
    print(msg)

    if args.csv:
        append_csv(args.csv, {
            "lang": "python",
            "mode": args.mode,
            "filter": args.filter,
            "width": w,
            "height": h,
            "threads": eff_threads,
            "schedule": sched_label,
            "chunk": 0,
            "iters": args.iters,
            "warmup": args.warmup,
            "runs": args.runs,
            "mean_ms": f"{mean_ms:.4f}",
            "median_ms": f"{median_ms:.4f}",
            "std_ms": f"{std_ms:.4f}",
            "min_ms": f"{min_ms:.4f}",
            "io_read_ms": f"{io_read_ms:.4f}",
            "io_write_ms": f"{io_write_ms:.4f}",
            "max_abs_diff_f32": f"{max_f32:.6f}" if has_diff else "",
            "rmse_f32": f"{rmse_f32:.6f}" if has_diff else "",
            "max_abs_diff_u8": str(max_u8) if has_diff else "",
        })


if __name__ == "__main__":
    main()