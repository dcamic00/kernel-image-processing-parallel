import csv
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CPP_EXE = ROOT / "conv_cpp.exe"
BENCH_PY = ROOT / "src" / "python" / "benchmark_py.py"
INPUT_IMG = ROOT / "data" / "bench_1080p.png"
VAL_DIR = ROOT / "output" / "validation"
REPORT_CSV = ROOT / "results" / "validation_report.csv"

FILTERS = [
    ("sharpen", False),
    ("box3", True),
    ("gauss3", True),
    ("gauss9", True),
    ("gauss15", True),
]


def run_cmd(cmd: list[str]) -> str:
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}")
    return res.stdout.strip()


def parse_float(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None


def parse_int(pattern: str, text: str) -> int | None:
    m = re.search(pattern, text)
    return int(m.group(1)) if m else None


def main() -> None:
    if not CPP_EXE.exists():
        raise FileNotFoundError(f"{CPP_EXE} not found, run make first")
    if not INPUT_IMG.exists():
        raise FileNotFoundError(f"{INPUT_IMG} not found, run scripts/generate_dataset.py first")

    VAL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    all_ok = True

    print(f"Validating 5 filters on {INPUT_IMG.name}...")
    for flt, is_sep in FILTERS:
        print(f"\n=== Filter: {flt} (separable={is_sep}) ===")
        ref_png = VAL_DIR / f"cpp_seq_{flt}.png"

        # 1) C++ seq (writes the reference PNG)
        out = run_cmd([
            str(CPP_EXE), "--input", str(INPUT_IMG), "--filter", flt,
            "--mode", "seq", "--warmup", "0", "--runs", "1",
            "--output", str(ref_png),
        ])
        print(" ", out)
        rows.append({
            "filter": flt, "lang": "cpp", "mode": "seq",
            "max_f32_internal": 0.0, "rmse_f32_internal": 0.0, "max_u8_internal": 0,
            "vs_cpp_max_u8": 0, "vs_cpp_diff_vals": 0, "vs_cpp_diff_pct": 0.0, "status": "REF",
        })

        # 2) C++ parallel modes vs C++ seq
        cpp_modes = ["omp_aos", "omp_soa"] + (["omp_sep"] if is_sep else [])
        for mode in cpp_modes:
            out = run_cmd([
                str(CPP_EXE), "--input", str(INPUT_IMG), "--filter", flt,
                "--mode", mode, "--threads", "12", "--warmup", "0", "--runs", "1", "--verify",
            ])
            max_f32 = parse_float(r"max_f32=([0-9.eE+-]+)", out) or 0.0
            rmse_f32 = parse_float(r"rmse_f32=([0-9.eE+-]+)", out) or 0.0
            max_u8 = parse_int(r"max_u8=([0-9]+)", out) or 0
            ok = (max_u8 == 0) if flt == "sharpen" else (max_u8 <= 1 and rmse_f32 < 1e-3)
            status = "PASS" if ok else "FAIL"
            if not ok:
                all_ok = False
            print(f"  [{status}] cpp:{mode:<10} max_f32={max_f32:.6f} rmse_f32={rmse_f32:.6f} max_u8={max_u8}")
            rows.append({
                "filter": flt, "lang": "cpp", "mode": mode,
                "max_f32_internal": max_f32, "rmse_f32_internal": rmse_f32, "max_u8_internal": max_u8,
                "vs_cpp_max_u8": max_u8, "vs_cpp_diff_vals": "", "vs_cpp_diff_pct": "", "status": status,
            })

        # 3) Python modes vs numpy_2d and vs the C++ seq PNG
        py_modes = ["numpy_2d", "mp_2d", "joblib_2d", "numba_2d"]
        if is_sep:
            py_modes += ["numpy_sep", "mp_sep", "shm_sep", "threads_sep", "joblib_sep", "numba_sep"]

        for mode in py_modes:
            cmd = [
                sys.executable, str(BENCH_PY),
                "--input", str(INPUT_IMG), "--filter", flt, "--mode", mode,
                "--threads", "8" if mode.startswith(("mp_", "joblib_", "shm_")) else "12",
                "--warmup", "1", "--runs", "1", "--compare", str(ref_png),
            ]

        for mode in py_modes:
            cmd = [
                sys.executable, str(BENCH_PY),
                "--input", str(INPUT_IMG), "--filter", flt, "--mode", mode,
                "--threads", "8" if mode.startswith(("mp_", "joblib_")) else "12",
                "--warmup", "1", "--runs", "1", "--compare", str(ref_png),
            ]
            if mode != "numpy_2d":
                cmd.append("--verify")
            out = run_cmd(cmd)
            max_f32 = parse_float(r"max_f32=([0-9.eE+-]+)", out) if mode != "numpy_2d" else 0.0
            rmse_f32 = parse_float(r"rmse_f32=([0-9.eE+-]+)", out) if mode != "numpy_2d" else 0.0
            max_u8 = parse_int(r"max_u8=([0-9]+)", out) if mode != "numpy_2d" else 0

            m_cmp = re.search(r"vs_cpp\(max_u8=([0-9]+), diff_vals=([0-9]+), ([0-9.]+)%\)", out)
            if not m_cmp:
                raise RuntimeError(f"Cannot parse vs_cpp in: {out}")
            c_max = int(m_cmp.group(1))
            c_cnt = int(m_cmp.group(2))
            c_pct = float(m_cmp.group(3))

            ok = (c_max == 0 and (max_u8 or 0) == 0) if flt == "sharpen" else (
                c_max <= 1 and c_pct < 0.05 and (max_u8 or 0) <= 1
            )
            status = "PASS" if ok else "FAIL"
            if not ok:
                all_ok = False
            print(
                f"  [{status}] py :{mode:<10} int_max_u8={max_u8} | "
                f"vs_cpp(max_u8={c_max}, diff_vals={c_cnt}, {c_pct:.4f}%)"
            )
            rows.append({
                "filter": flt, "lang": "python", "mode": mode,
                "max_f32_internal": max_f32, "rmse_f32_internal": rmse_f32, "max_u8_internal": max_u8,
                "vs_cpp_max_u8": c_max, "vs_cpp_diff_vals": c_cnt, "vs_cpp_diff_pct": c_pct, "status": status,
            })

    with REPORT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nReport saved to {REPORT_CSV}")
    if all_ok:
        print("OVERALL: PASS (every mode and filter validated).")
        sys.exit(0)
    else:
        print("OVERALL: FAIL (check the rows marked FAIL).")
        sys.exit(1)


if __name__ == "__main__":
    main()
