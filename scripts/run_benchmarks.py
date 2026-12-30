import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CPP_EXE = ROOT / "conv_cpp.exe"
BENCH_PY = ROOT / "src" / "python" / "benchmark_py.py"
BATCH_PY = ROOT / "src" / "python" / "batch_py.py"
DATA_1080 = ROOT / "data" / "bench_1080p.png"
DATA_4K = ROOT / "data" / "bench_4k.png"
BATCH_DIR = ROOT / "data" / "batch_1080p"
RESULTS_DIR = ROOT / "results"

# Topologia i7-1255U: 2P (4 hilos SMT) + 8E (8 hilos) = 10 nucleos / 12 hilos
THREADS_FULL = [1, 2, 4, 8, 10, 12]
THREADS_4K_SUB = [1, 4, 10, 12]


def run_cmd(cmd: list[str]) -> None:
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Fallo: {' '.join(cmd)}\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}")
    for line in res.stdout.strip().splitlines():
        print(" ", line)


def cpp(csv_path: Path, img: Path, flt: str, mode: str, threads: int = 12,
        sched: str = "static", chunk: int = 0, iters: int = 1, warmup: int = 1, runs: int = 5) -> None:
    run_cmd([
        str(CPP_EXE), "--input", str(img), "--filter", flt, "--mode", mode,
        "--threads", str(threads), "--schedule", sched, "--chunk", str(chunk),
        "--iters", str(iters), "--warmup", str(warmup), "--runs", str(runs),
        "--csv", str(csv_path),
    ])


def py(csv_path: Path, img: Path, flt: str, mode: str, threads: int = 12,
       iters: int = 1, warmup: int = 1, runs: int = 4) -> None:
    run_cmd([
        sys.executable, str(BENCH_PY), "--input", str(img), "--filter", flt, "--mode", mode,
        "--threads", str(threads), "--iters", str(iters), "--warmup", str(warmup),
        "--runs", str(runs), "--csv", str(csv_path),
    ])


def reset_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()


def exp1_scaling_1080p() -> None:
    print("\n================ EXP 1: Escalado fuerte 1080p (gauss9) ================")
    csv_path = RESULTS_DIR / "exp1_scaling_1080p.csv"
    reset_csv(csv_path)

    cpp(csv_path, DATA_1080, "gauss9", "seq", threads=1, iters=3, warmup=1, runs=4)
    for t in THREADS_FULL:
        cpp(csv_path, DATA_1080, "gauss9", "omp_aos", threads=t, iters=(4 if t >= 4 else 2), warmup=1, runs=5)
        cpp(csv_path, DATA_1080, "gauss9", "omp_soa", threads=t, iters=(15 if t >= 4 else 5), warmup=1, runs=5)
        cpp(csv_path, DATA_1080, "gauss9", "omp_sep", threads=t, iters=(30 if t >= 4 else 10), warmup=1, runs=5)

    py(csv_path, DATA_1080, "gauss9", "numpy_2d", threads=1, iters=1, warmup=1, runs=3)
    py(csv_path, DATA_1080, "gauss9", "numpy_sep", threads=1, iters=1, warmup=1, runs=4)
    for t in THREADS_FULL:
        py(csv_path, DATA_1080, "gauss9", "numba_2d", threads=t, iters=(3 if t >= 4 else 1), warmup=1, runs=4)
        py(csv_path, DATA_1080, "gauss9", "numba_sep", threads=t, iters=(10 if t >= 4 else 4), warmup=1, runs=4)
    for t in THREADS_FULL:
        py(csv_path, DATA_1080, "gauss9", "mp_2d", threads=t, iters=1, warmup=1, runs=3)
        py(csv_path, DATA_1080, "gauss9", "mp_sep", threads=t, iters=1, warmup=1, runs=4)
        py(csv_path, DATA_1080, "gauss9", "joblib_sep", threads=t, iters=1, warmup=1, runs=4)


def exp2_scaling_4k() -> None:
    print("\n================ EXP 2: Resolucion 4K (gauss9) ================")
    csv_path = RESULTS_DIR / "exp2_scaling_4k.csv"
    reset_csv(csv_path)

    cpp(csv_path, DATA_4K, "gauss9", "seq", threads=1, iters=1, warmup=1, runs=3)
    for t in [1, 12]:
        cpp(csv_path, DATA_4K, "gauss9", "omp_aos", threads=t, iters=(2 if t >= 4 else 1), warmup=1, runs=4)
    for t in THREADS_4K_SUB:
        cpp(csv_path, DATA_4K, "gauss9", "omp_soa", threads=t, iters=(5 if t >= 4 else 2), warmup=1, runs=5)
        cpp(csv_path, DATA_4K, "gauss9", "omp_sep", threads=t, iters=(10 if t >= 4 else 4), warmup=1, runs=5)

    py(csv_path, DATA_4K, "gauss9", "numpy_2d", threads=1, iters=1, warmup=1, runs=2)
    py(csv_path, DATA_4K, "gauss9", "numpy_sep", threads=1, iters=1, warmup=1, runs=3)
    for t in [1, 12]:
        py(csv_path, DATA_4K, "gauss9", "numba_2d", threads=t, iters=1, warmup=1, runs=3)
    for t in THREADS_4K_SUB:
        py(csv_path, DATA_4K, "gauss9", "numba_sep", threads=t, iters=(4 if t >= 4 else 2), warmup=1, runs=4)
    for t in [4, 8, 12]:
        py(csv_path, DATA_4K, "gauss9", "mp_sep", threads=t, iters=1, warmup=1, runs=3)
        py(csv_path, DATA_4K, "gauss9", "joblib_sep", threads=t, iters=1, warmup=1, runs=3)


def exp3_scheduling_4k() -> None:
    print("\n================ EXP 3: Scheduling OpenMP en 4K (12 hilos, gauss9) ================")
    csv_path = RESULTS_DIR / "exp3_scheduling_4k.csv"
    reset_csv(csv_path)

    for mode, iters in [("omp_soa", 5), ("omp_sep", 10)]:
        for sched in ["static", "dynamic", "guided"]:
            for chunk in [0, 1, 8, 32, 64]:
                cpp(csv_path, DATA_4K, "gauss9", mode, threads=12, sched=sched, chunk=chunk,
                    iters=iters, warmup=2, runs=5)


def exp4_kernels_1080p() -> None:
    print("\n================ EXP 4: Tamano de kernel en 1080p (12 hilos) ================")
    csv_path = RESULTS_DIR / "exp4_kernels_1080p.csv"
    reset_csv(csv_path)

    specs = [
        ("sharpen", False, 5, 15, 50, 0, 15, 0),
        ("box3",    True,  5, 15, 50, 35, 15, 15),
        ("gauss3",  True,  5, 15, 50, 35, 15, 15),
        ("gauss9",  True,  3, 5,  15, 30, 3,  10),
        ("gauss15", True,  1, 2,  6,  20, 1,  8),
    ]
    for flt, is_sep, it_seq, it_aos, it_soa, it_sep, it_nb2, it_nbs in specs:
        cpp(csv_path, DATA_1080, flt, "seq", threads=1, iters=it_seq, warmup=1, runs=3)
        cpp(csv_path, DATA_1080, flt, "omp_aos", threads=12, iters=it_aos, warmup=1, runs=5)
        cpp(csv_path, DATA_1080, flt, "omp_soa", threads=12, iters=it_soa, warmup=1, runs=5)
        if is_sep:
            cpp(csv_path, DATA_1080, flt, "omp_sep", threads=12, iters=it_sep, warmup=1, runs=5)

        py(csv_path, DATA_1080, flt, "numpy_2d", threads=1, iters=1, warmup=1, runs=3)
        if is_sep:
            py(csv_path, DATA_1080, flt, "numpy_sep", threads=1, iters=1, warmup=1, runs=3)
        py(csv_path, DATA_1080, flt, "numba_2d", threads=12, iters=it_nb2, warmup=1, runs=4)
        if is_sep:
            py(csv_path, DATA_1080, flt, "numba_sep", threads=12, iters=it_nbs, warmup=1, runs=4)


def exp5_batch_1080p() -> None:
    print("\n================ EXP 5: Procesamiento por lote (16 x 1080p, gauss9) ================")
    csv_path = RESULTS_DIR / "exp5_batch_1080p.csv"
    reset_csv(csv_path)
    if not BATCH_DIR.exists():
        print(f"  [SKIP] No existe {BATCH_DIR}")
        return

    run_cmd([
        sys.executable, str(BATCH_PY), "--input-dir", str(BATCH_DIR),
        "--filter", "gauss9", "--mode", "seq", "--workers", "1", "--runs", "2", "--csv", str(csv_path),
    ])
    for w in [2, 4, 8, 12]:
        run_cmd([
            sys.executable, str(BATCH_PY), "--input-dir", str(BATCH_DIR),
            "--filter", "gauss9", "--mode", "mp", "--workers", str(w), "--runs", "2", "--csv", str(csv_path),
        ])
        run_cmd([
            sys.executable, str(BATCH_PY), "--input-dir", str(BATCH_DIR),
            "--filter", "gauss9", "--mode", "joblib", "--workers", str(w), "--runs", "2", "--csv", str(csv_path),
        ])


EXPERIMENTS = {
    "exp1": exp1_scaling_1080p,
    "exp2": exp2_scaling_4k,
    "exp3": exp3_scheduling_4k,
    "exp4": exp4_kernels_1080p,
    "exp5": exp5_batch_1080p,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ejecuta la suite completa de benchmarks C++ y Python.")
    parser.add_argument("--only", nargs="*", choices=list(EXPERIMENTS.keys()),
                        help="Subconjunto de experimentos (ej: --only exp1 exp3). Por defecto ejecuta todos.")
    args = parser.parse_args()

    if not CPP_EXE.exists():
        raise FileNotFoundError(f"No se encuentra {CPP_EXE}")
    if not DATA_1080.exists() or not DATA_4K.exists():
        raise FileNotFoundError("Faltan bench_1080p.png o bench_4k.png en data/.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    selected = args.only if args.only else list(EXPERIMENTS.keys())
    t_all0 = time.perf_counter()

    for key in selected:
        t0 = time.perf_counter()
        EXPERIMENTS[key]()
        print(f"  -> {key} completado en {time.perf_counter() - t0:.1f} s")

    print(f"\nSuite finalizada en {(time.perf_counter() - t_all0) / 60.0:.2f} min. CSVs en {RESULTS_DIR}.")


if __name__ == "__main__":
    main()