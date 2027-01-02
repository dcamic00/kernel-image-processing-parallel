"""Run the whole benchmark suite and write one CSV per experiment in results/.

Method: 1 calibration and 1 warm-up run (both discarded), then 5 timed runs per
configuration. The number of filter passes is calibrated so that every timed run lasts
about 1 s (10 s for the sequential baselines). Configurations run in random order with a
pause in between, so that CPU heating does not always penalize the same ones.
"""
import argparse
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CPP_EXE = ROOT / "conv_cpp.exe"
CPP_NOSIMD_EXE = ROOT / "conv_cpp_nosimd.exe"
PY_DIR = ROOT / "src" / "python"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
IMG = {"1080p": DATA / "bench_1080p.png", "4k": DATA / "bench_4k.png"}

N_CPU = os.cpu_count() or 1
THREADS = [t for t in (1, 2, 4, 8, 10, 12, 16) if t <= N_CPU]
T_MAX = THREADS[-1]
RUNS = 5
TARGET_MS = 1000
SEQ_TARGET_MS = 10000


def cpp(csv: str, img: str, flt: str, mode: str, threads: int = 1, sched: str = "static",
        chunk: int = 0, target: int = TARGET_MS, exe: Path = CPP_EXE) -> list[str]:
    return [str(exe), "--input", str(IMG[img]), "--filter", flt, "--mode", mode,
            "--threads", str(threads), "--schedule", sched, "--chunk", str(chunk),
            "--target-ms", str(target), "--runs", str(RUNS), "--csv", str(RESULTS / csv)]


def py(csv: str, img: str, flt: str, mode: str, threads: int = 1) -> list[str]:
    return [sys.executable, str(PY_DIR / "benchmark_py.py"), "--input", str(IMG[img]),
            "--filter", flt, "--mode", mode, "--threads", str(threads),
            "--target-ms", str(TARGET_MS), "--runs", str(RUNS), "--csv", str(RESULTS / csv)]


def exp1() -> tuple[str, list]:
    """Strong scaling, 1080p, gauss9."""
    f = "exp1_scaling_1080p.csv"
    jobs = [cpp(f, "1080p", "gauss9", "seq", target=SEQ_TARGET_MS)]
    jobs += [py(f, "1080p", "gauss9", m) for m in ("numpy_2d", "numpy_sep")]
    for t in THREADS:
        jobs += [cpp(f, "1080p", "gauss9", m, t) for m in ("omp_aos", "omp_soa", "omp_sep")]
        jobs += [py(f, "1080p", "gauss9", m, t)
                 for m in ("numba_2d", "numba_sep", "mp_2d", "mp_sep", "shm_sep", "threads_sep", "joblib_sep")]
    return f, jobs


def exp2() -> tuple[str, list]:
    """Strong scaling, 4K, gauss9."""
    f = "exp2_scaling_4k.csv"
    jobs = [cpp(f, "4k", "gauss9", "seq", target=SEQ_TARGET_MS)]
    jobs += [py(f, "4k", "gauss9", m) for m in ("numpy_2d", "numpy_sep")]
    for t in THREADS:
        jobs += [cpp(f, "4k", "gauss9", m, t) for m in ("omp_aos", "omp_soa", "omp_sep")]
        jobs += [py(f, "4k", "gauss9", m, t)
                 for m in ("numba_2d", "numba_sep", "mp_sep", "shm_sep", "threads_sep", "joblib_sep")]
    return f, jobs


def exp3() -> tuple[str, list]:
    """OpenMP schedule and chunk size, 4K, gauss9, all logical CPUs."""
    f = "exp3_scheduling_4k.csv"
    return f, [cpp(f, "4k", "gauss9", m, T_MAX, s, c)
               for m in ("omp_soa", "omp_sep")
               for s in ("static", "dynamic", "guided")
               for c in (0, 1, 8, 32, 64)]


def exp4() -> tuple[str, list]:
    """Kernel size, 1080p, all logical CPUs."""
    f = "exp4_kernels_1080p.csv"
    jobs = []
    for flt in ("sharpen", "box3", "gauss3", "gauss9", "gauss15"):
        sep = flt != "sharpen"
        jobs += [cpp(f, "1080p", flt, "seq", target=2 * TARGET_MS), py(f, "1080p", flt, "numpy_2d")]
        jobs += [cpp(f, "1080p", flt, m, T_MAX) for m in ("omp_aos", "omp_soa", *(["omp_sep"] if sep else []))]
        jobs += [py(f, "1080p", flt, m, T_MAX) for m in ("numba_2d", *(["numba_sep"] if sep else []))]
        if sep:
            jobs.append(py(f, "1080p", flt, "numpy_sep"))
    return f, jobs


def exp5() -> tuple[str, list]:
    """Batch of PNG images, one image per worker, I/O included."""
    f = "exp5_batch_1080p.csv"
    base = [sys.executable, str(PY_DIR / "batch_py.py"), "--input-dir", str(DATA / "batch_1080p"),
            "--filter", "gauss9", "--runs", str(RUNS), "--csv", str(RESULTS / f)]
    jobs = [base + ["--mode", "seq", "--workers", "1"]]
    jobs += [base + ["--mode", m, "--workers", str(w)]
             for m in ("mp", "joblib") for w in (2, 4, 8, 12) if w <= N_CPU]
    return f, jobs


def exp6() -> tuple[str, list]:
    """SIMD ablation (with vs without vectorization), 1 thread, gauss9."""
    f = "exp6_simd_ablation.csv"
    jobs = []
    for img in ("1080p", "4k"):
        for exe in (CPP_EXE, CPP_NOSIMD_EXE):
            jobs.append(cpp(f, img, "gauss9", "seq", 1, exe=exe))
            jobs += [cpp(f, img, "gauss9", m, 1, exe=exe) for m in ("omp_soa", "omp_sep")]
    return f, jobs


EXPERIMENTS = {"exp1": exp1, "exp2": exp2, "exp3": exp3, "exp4": exp4, "exp5": exp5, "exp6": exp6}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--only", nargs="+", choices=list(EXPERIMENTS), default=list(EXPERIMENTS),
                   help="Run only these experiments, for example: --only exp1 exp3")
    p.add_argument("--cooldown", type=float, default=2.0, help="Pause between configurations (s).")
    args = p.parse_args()

    required = [CPP_EXE, *IMG.values(), DATA / "batch_1080p"]
    if "exp6" in args.only:
        required.append(CPP_NOSIMD_EXE)
    missing = [str(x) for x in required if not x.exists()]
    if missing:
        sys.exit("Missing files (run make and scripts/generate_dataset.py --batch 16 first):\n  "
                 + "\n  ".join(missing))
    RESULTS.mkdir(exist_ok=True)

    start = time.perf_counter()
    for name in args.only:
        csv_name, jobs = EXPERIMENTS[name]()
        random.Random(0).shuffle(jobs)
        print(f"\n===== {name}: {EXPERIMENTS[name].__doc__} ({len(jobs)} configurations) =====")
        (RESULTS / csv_name).unlink(missing_ok=True)
        t0 = time.perf_counter()
        for i, cmd in enumerate(jobs, 1):
            res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            if res.returncode != 0:
                sys.exit(f"Command failed: {' '.join(cmd)}\n{res.stdout}{res.stderr}")
            print(f"[{i}/{len(jobs)}] {res.stdout.strip()}", flush=True)
            time.sleep(args.cooldown)
        print(f"  -> {name} finished in {(time.perf_counter() - t0) / 60:.1f} min")
    print(f"\nDone in {(time.perf_counter() - start) / 60:.1f} min. CSV files in {RESULTS}")


if __name__ == "__main__":
    main()
