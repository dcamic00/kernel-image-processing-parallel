"""Edge-case tests for small and non-square images across all filters and modes.

Verifies C++ (conv_cpp.exe) and Python (benchmark_py.py) modes on dimensions
smaller than or non-aligned with the largest kernel (gauss15):
  (1, 1), (1, 50), (50, 1), (5, 5), (14, 14), (16, 3)

Compares outputs against a standalone reference calculation (float32 clamp/edge
convolution and uint8 quantization).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CPP_EXE = ROOT / "conv_cpp.exe"
PY_BENCH = ROOT / "src" / "python" / "benchmark_py.py"

SIZES: list[tuple[int, int]] = [
    (1, 1),
    (1, 50),
    (50, 1),
    (5, 5),
    (14, 14),
    (16, 3),
]

FILTERS: list[tuple[str, bool]] = [
    ("sharpen", False),
    ("box3", True),
    ("gauss3", True),
    ("gauss9", True),
    ("gauss15", True),
]

CPP_MODES_2D = ["seq", "omp_aos", "omp_soa"]
CPP_MODES_SEP = ["omp_sep"]

PY_MODES_2D = ["numpy_2d", "mp_2d", "joblib_2d", "numba_2d"]
PY_MODES_SEP = ["numpy_sep", "mp_sep", "shm_sep", "threads_sep", "joblib_sep", "numba_sep"]


def make_kernel_1d(name: str) -> np.ndarray:
    """Independent 1D kernel definitions matching the C++/Python kernels."""
    if name == "box3":
        return np.full(3, 1.0 / 3.0, dtype=np.float32)
    if name == "gauss3":
        return np.array([0.25, 0.50, 0.25], dtype=np.float32)

    sigma_map = {"gauss9": 2.0, "gauss15": 3.0}
    size_map = {"gauss9": 9, "gauss15": 15}
    n = size_map[name]
    sigma = sigma_map[name]
    r = n // 2
    xs = np.arange(-r, r + 1, dtype=np.float64)
    w = np.exp(-(xs * xs) / (2.0 * sigma * sigma))
    w /= w.sum()
    return w.astype(np.float32)


def make_kernel_2d(name: str) -> tuple[np.ndarray, bool]:
    """Return (kernel_2d_float32, separable)."""
    if name == "sharpen":
        k = np.array(
            [
                [0.0, -1.0, 0.0],
                [-1.0, 5.0, -1.0],
                [0.0, -1.0, 0.0],
            ],
            dtype=np.float32,
        )
        return k, False

    w1d = make_kernel_1d(name)
    k2d = np.outer(w1d, w1d).astype(np.float32)
    return k2d, True


def oracle_conv_u8(img_u8: np.ndarray, filter_name: str) -> np.ndarray:
    """Simple, independent reference convolution using edge-clamped float32 math."""
    h, w, c = img_u8.shape
    src = img_u8.astype(np.float32)
    k2d, separable = make_kernel_2d(filter_name)

    if separable:
        w1d = make_kernel_1d(filter_name)
        r = len(w1d) // 2
        tmp = np.zeros_like(src, dtype=np.float32)
        for y in range(h):
            for x in range(w):
                acc = np.zeros(c, dtype=np.float32)
                for dx in range(-r, r + 1):
                    sx = min(max(x + dx, 0), w - 1)
                    acc += w1d[dx + r] * src[y, sx]
                tmp[y, x] = acc

        out = np.zeros_like(src, dtype=np.float32)
        for y in range(h):
            for x in range(w):
                acc = np.zeros(c, dtype=np.float32)
                for dy in range(-r, r + 1):
                    sy = min(max(y + dy, 0), h - 1)
                    acc += w1d[dy + r] * tmp[sy, x]
                out[y, x] = acc
    else:
        kh, kw = k2d.shape
        ry, rx = kh // 2, kw // 2
        out = np.zeros_like(src, dtype=np.float32)
        for y in range(h):
            for x in range(w):
                acc = np.zeros(c, dtype=np.float32)
                for dy in range(-ry, ry + 1):
                    sy = min(max(y + dy, 0), h - 1)
                    for dx in range(-rx, rx + 1):
                        sx = min(max(x + dx, 0), w - 1)
                        acc += k2d[dy + ry, dx + rx] * src[sy, sx]
                out[y, x] = acc

    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def detect_supported_py_modes() -> set[str]:
    """Read benchmark_py.py to see which modes exist in this branch."""
    text = PY_BENCH.read_text(encoding="utf-8", errors="ignore")
    found = set(re.findall(r"""["'](numpy_2d|mp_2d|joblib_2d|numba_2d|numpy_sep|mp_sep|shm_sep|threads_sep|joblib_sep|numba_sep)["']""", text))
    return found


def detect_supported_cpp_modes() -> set[str]:
    """Query conv_cpp.exe --help for supported modes."""
    if not CPP_EXE.exists():
        return set()
    res = subprocess.run([str(CPP_EXE), "--help"], cwd=ROOT, capture_output=True, text=True)
    blob = f"{res.stdout}\n{res.stderr}"
    supported = set()
    for m in CPP_MODES_2D + CPP_MODES_SEP:
        if re.search(rf"\b{re.escape(m)}\b", blob):
            supported.add(m)
    return supported or set(CPP_MODES_2D + CPP_MODES_SEP)


def run_cmd(cmd: list[str], label: str) -> tuple[bool, str]:
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "2")
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
    if res.returncode != 0:
        return False, f"{label} FAILED (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
    return True, ""


def compare_images(actual_path: Path, expected_u8: np.ndarray, label: str) -> tuple[bool, str]:
    if not actual_path.exists():
        return False, f"{label}: output image not created ({actual_path})"
    actual_u8 = np.array(Image.open(actual_path).convert("RGB"), dtype=np.uint8)
    if actual_u8.shape != expected_u8.shape:
        return False, f"{label}: shape mismatch {actual_u8.shape} vs {expected_u8.shape}"
    diff = np.abs(actual_u8.astype(np.int16) - expected_u8.astype(np.int16))
    max_diff = int(diff.max()) if diff.size else 0
    # Allow at most 1 uint8 rounding unit due to separable float32 order of operations.
    if max_diff > 1:
        return False, f"{label}: max uint8 diff {max_diff} (> 1)"
    return True, ""


def main() -> int:
    rng = np.random.default_rng(42)
    py_supported = detect_supported_py_modes()
    cpp_supported = detect_supported_cpp_modes()

    failures: list[str] = []
    checks = 0

    with tempfile.TemporaryDirectory(prefix="edge_conv_") as tmp:
        tmp_dir = Path(tmp)

        for w, h in SIZES:
            img_u8 = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
            in_path = tmp_dir / f"in_{w}x{h}.png"
            Image.fromarray(img_u8, mode="RGB").save(in_path)

            for flt, is_sep in FILTERS:
                expected = oracle_conv_u8(img_u8, flt)

                # C++ modes
                cpp_modes = list(CPP_MODES_2D) + (CPP_MODES_SEP if is_sep else [])
                for mode in cpp_modes:
                    if mode not in cpp_supported:
                        continue
                    out_path = tmp_dir / f"cpp_{mode}_{flt}_{w}x{h}.png"
                    cmd = [
                        str(CPP_EXE),
                        "--input", str(in_path),
                        "--output", str(out_path),
                        "--filter", flt,
                        "--mode", mode,
                        "--threads", "2",
                        "--warmup", "0",
                        "--runs", "1",
                    ]
                    checks += 1
                    ok, err = run_cmd(cmd, f"cpp:{mode} {flt} {w}x{h}")
                    if not ok:
                        failures.append(err)
                        continue
                    ok, err = compare_images(out_path, expected, f"cpp:{mode} {flt} {w}x{h}")
                    if not ok:
                        failures.append(err)

                # Python modes
                py_modes = list(PY_MODES_2D) + (PY_MODES_SEP if is_sep else [])
                for mode in py_modes:
                    if mode not in py_supported:
                        continue
                    out_path = tmp_dir / f"py_{mode}_{flt}_{w}x{h}.png"
                    cmd = [
                        sys.executable,
                        str(PY_BENCH),
                        "--input", str(in_path),
                        "--output", str(out_path),
                        "--filter", flt,
                        "--mode", mode,
                        "--threads", "2",
                        "--warmup", "0",
                        "--runs", "1",
                    ]
                    checks += 1
                    ok, err = run_cmd(cmd, f"py:{mode} {flt} {w}x{h}")
                    if not ok:
                        failures.append(err)
                        continue
                    ok, err = compare_images(out_path, expected, f"py:{mode} {flt} {w}x{h}")
                    if not ok:
                        failures.append(err)

    print(f"Edge-case checks executed: {checks}, failures: {len(failures)}")
    if failures:
        for f in failures:
            print("FAIL:", f)
        return 1
    print("OVERALL: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())