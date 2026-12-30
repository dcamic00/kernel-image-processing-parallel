import argparse
import csv
import multiprocessing as mp
import statistics
import time
from pathlib import Path

from joblib import Parallel, delayed

from conv_python import (
    conv2d_numpy,
    conv2d_numpy_sep,
    get_kernel,
    load_image_soa,
    save_image_soa,
)


def _process_one(args: tuple[str, str, str, bool]) -> int:
    in_path, out_path, filter_name, write_out = args
    kernel = get_kernel(filter_name)
    src = load_image_soa(in_path)
    out = conv2d_numpy_sep(src, kernel) if kernel["separable"] else conv2d_numpy(src, kernel)
    if write_out:
        save_image_soa(out_path, out)
    return 1


def _process_one_joblib(in_path: str, out_path: str, filter_name: str, write_out: bool) -> int:
    return _process_one((in_path, out_path, filter_name, write_out))


def append_csv(csv_path: str, row: dict) -> None:
    p = Path(csv_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    exists = p.exists()
    fieldnames = [
        "mode", "filter", "n_images", "workers", "write_out", "runs",
        "mean_ms", "median_ms", "std_ms", "min_ms", "images_per_sec",
    ]
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark de procesamiento por lote de imagenes en Python.")
    parser.add_argument("--input-dir", default="data/batch_1080p")
    parser.add_argument("--output-dir", default="output/batch_tmp")
    parser.add_argument("--filter", default="gauss9")
    parser.add_argument("--mode", choices=("seq", "mp", "joblib"), required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--no-write", action="store_true", help="Omitir escritura PNG de salida.")
    parser.add_argument("--csv", default="")
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    files = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not files:
        raise FileNotFoundError(f"No hay imagenes en {in_dir}")

    write_out = not args.no_write
    out_dir = Path(args.output_dir)
    if write_out:
        out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(str(p), str(out_dir / p.name), args.filter, write_out) for p in files]
    eff_workers = 1 if args.mode == "seq" else max(1, args.workers)
    times_ms: list[float] = []

    if args.mode == "seq":
        # Warm-up de cache de disco (1 imagen)
        _process_one(tasks[0])
        for _ in range(args.runs):
            t0 = time.perf_counter()
            for t in tasks:
                _process_one(t)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    elif args.mode == "mp":
        with mp.Pool(processes=eff_workers) as pool:
            pool.map(_process_one, tasks[: min(eff_workers, len(tasks))])
            for _ in range(args.runs):
                t0 = time.perf_counter()
                pool.map(_process_one, tasks)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
    else:
        with Parallel(n_jobs=eff_workers, backend="loky") as parallel:
            parallel(delayed(_process_one_joblib)(*t) for t in tasks[: min(eff_workers, len(tasks))])
            for _ in range(args.runs):
                t0 = time.perf_counter()
                parallel(delayed(_process_one_joblib)(*t) for t in tasks)
                times_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = statistics.mean(times_ms)
    median_ms = statistics.median(times_ms)
    std_ms = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0
    min_ms = min(times_ms)
    ips = len(files) / (median_ms / 1000.0)

    print(
        f"[BAT] mode={args.mode} filter={args.filter} n={len(files)} workers={eff_workers} "
        f"write={write_out} | median={median_ms:.2f} ms std={std_ms:.2f} ms | {ips:.2f} img/s"
    )

    if args.csv:
        append_csv(args.csv, {
            "mode": args.mode,
            "filter": args.filter,
            "n_images": len(files),
            "workers": eff_workers,
            "write_out": int(write_out),
            "runs": args.runs,
            "mean_ms": f"{mean_ms:.4f}",
            "median_ms": f"{median_ms:.4f}",
            "std_ms": f"{std_ms:.4f}",
            "min_ms": f"{min_ms:.4f}",
            "images_per_sec": f"{ips:.4f}",
        })


if __name__ == "__main__":
    main()