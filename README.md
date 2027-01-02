# Parallel kernel image processing

Image filtering (sharpening, box blur and Gaussian blur) parallelized in two ways: **C++ with OpenMP and SIMD**,
and **Python with multiprocessing, Joblib and Numba**. Final assignment of *Parallel Programming for Machine
Learning*, University of Florence, 2026-2027.

The technical report is in [`report/report.pdf`](report/report.pdf).

![Effect of the filters](results/plots/filters.png)

## Main results

Intel Core i7-1255U (2 P-cores + 8 E-cores), 1080p image, 9×9 Gaussian, median of 5 runs:

| Version | Threads | Time | Speedup over the sequential loop |
|---|---:|---:|---:|
| Sequential C++ | 1 | 189.4 ms | 1.0 |
| C++, SoA + SIMD | 1 | 42.5 ms | 4.5 |
| C++, separable + SIMD | 1 | 12.7 ms | 15.0 |
| C++, separable + SIMD | 12 | 4.9 ms | 39.0 |
| Python, Numba separable | 10 | 5.3 ms | 36.1 |

All the results are in [`results/summary_table.md`](results/summary_table.md), and the figures in `results/plots/`.

## Build

Requirements: a C++17 compiler with OpenMP, `make`, and Python 3.11 or later.

On Windows, conda provides everything, including a 64-bit GCC:

```bash
conda create -n kernel-img python=3.11 -y
conda activate kernel-img
conda install -c conda-forge gxx make -y
pip install numpy pillow matplotlib pandas joblib numba
make
```

On Linux, install `g++` and `make` with the package manager and run the last two commands. The program is called
`conv_cpp.exe` on both systems. `make` also builds `conv_cpp_nosimd.exe`, the same program without vectorization,
to measure the effect of SIMD.

## Run

Put a photo in `data/` (optional: without one, the script draws a synthetic image) and create the test images:

```bash
python scripts/generate_dataset.py --batch 16
```

Filter one image with each method:

```bash
./conv_cpp.exe --input data/bench_1080p.png --filter gauss9 --mode omp_sep --threads 8 --output output/blur.png
python src/python/benchmark_py.py --input data/bench_1080p.png --filter gauss9 --mode numba_sep --threads 8
```

Reproduce the experiments of the report:

```bash
python scripts/validate.py          # compares every version with the sequential one
python tests/test_edge_cases.py     # images smaller than the kernel
python scripts/run_benchmarks.py    # about 45 minutes; --only exp1 exp3 runs a part
python scripts/plot_results.py      # figures and summary table
```

## Parameters

| Option | Values | Meaning |
|---|---|---|
| `--filter` | `sharpen`, `box3`, `gauss3`, `gauss9`, `gauss15` | Kernel. The number is its size |
| `--mode` (C++) | `seq`, `omp_aos`, `omp_soa`, `omp_sep` | Sequential, interleaved colors, one plane per color with SIMD, separable with SIMD |
| `--mode` (Python) | `numpy`, `mp`, `joblib` or `numba`, plus `_2d` or `_sep` | Library and algorithm, for example `numba_sep` |
| | `shm_sep`, `threads_sep` | Processes with shared memory; NumPy in threads |
| `--threads` | 1, 2, 4, ... | Threads or processes |
| `--schedule`, `--chunk` (C++) | `static`, `dynamic`, `guided`; rows | OpenMP schedule and chunk size |
| `--runs`, `--warmup` | numbers | Timed and discarded repetitions |
| `--iters`, `--target-ms` | numbers | Filter passes per measurement, fixed or chosen to reach a duration |
| `--verify` | | Compare the output with the reference version |
| `--csv` | file | Append the result to a CSV file |

## Contents

| Path | Contents |
|---|---|
| `src/cpp/` | C++ program: kernels, image input and output, sequential and OpenMP versions |
| `src/python/` | Python kernels, single-image benchmark and batch benchmark |
| `scripts/` | Test images, validation, benchmarks and figures |
| `tests/` | Edge cases: images smaller than the kernel |
| `results/` | Measurements (CSV), summary table and figures |
| `report/` | Technical report (LaTeX and PDF) |
| `presentation/` | Slides |

## Credits

- Test photograph: Carol M. Highsmith, [*Archives II*](https://hdl.loc.gov/loc.pnp/highsm.15000), Library of
  Congress. No known restrictions on publication.
- Image reading and writing: [stb](https://github.com/nothings/stb), public domain.
- Authors: David Caminero Calleja and Jesús Cánovas.
