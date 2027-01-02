# Results: 9×9 Gaussian

`Speedup` compares with the sequential version of the *same* algorithm, so it measures only the
parallelization. `vs C++ seq` compares with the plain sequential 2D C++ loop, so it also includes SIMD
and the separable algorithm. `e` is the Karp-Flatt serial fraction, (1/S - 1/p) / (1 - 1/p).

## 1080p

| Implementation | p | Median (ms) | Std (ms) | Mpx/s | Speedup | Efficiency | e | vs C++ seq |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenMP AoS | 1 | 209.00 | 1.54 | 9.9 | 1.00 | 100% |  | 0.91 |
| OpenMP AoS | 2 | 105.21 | 0.96 | 19.7 | 1.99 | 99% | 0.01 | 1.80 |
| OpenMP AoS | 4 | 75.47 | 0.52 | 27.5 | 2.77 | 69% | 0.15 | 2.51 |
| OpenMP AoS | 8 | 45.00 | 0.45 | 46.1 | 4.64 | 58% | 0.10 | 4.21 |
| OpenMP AoS | 10 | 38.13 | 0.14 | 54.4 | 5.48 | 55% | 0.09 | 4.97 |
| OpenMP AoS | 12 | 45.05 | 7.50 | 46.0 | 4.64 | 39% | 0.14 | 4.20 |
| OpenMP SoA + SIMD | 1 | 42.51 | 2.92 | 48.8 | 1.00 | 100% |  | 4.46 |
| OpenMP SoA + SIMD | 2 | 25.62 | 0.34 | 80.9 | 1.66 | 83% | 0.21 | 7.39 |
| OpenMP SoA + SIMD | 4 | 15.08 | 0.06 | 137.5 | 2.82 | 70% | 0.14 | 12.56 |
| OpenMP SoA + SIMD | 8 | 9.23 | 0.07 | 224.6 | 4.61 | 58% | 0.11 | 20.52 |
| OpenMP SoA + SIMD | 10 | 8.19 | 0.42 | 253.1 | 5.19 | 52% | 0.10 | 23.12 |
| OpenMP SoA + SIMD | 12 | 6.77 | 0.21 | 306.3 | 6.28 | 52% | 0.08 | 27.98 |
| OpenMP separable + SIMD | 1 | 12.66 | 0.17 | 163.8 | 1.00 | 100% |  | 14.97 |
| OpenMP separable + SIMD | 2 | 6.98 | 0.11 | 297.0 | 1.81 | 91% | 0.10 | 27.13 |
| OpenMP separable + SIMD | 4 | 6.04 | 0.05 | 343.5 | 2.10 | 52% | 0.30 | 31.38 |
| OpenMP separable + SIMD | 8 | 5.07 | 0.16 | 409.4 | 2.50 | 31% | 0.31 | 37.40 |
| OpenMP separable + SIMD | 10 | 5.10 | 0.19 | 406.5 | 2.48 | 25% | 0.34 | 37.14 |
| OpenMP separable + SIMD | 12 | 4.86 | 0.07 | 426.7 | 2.60 | 22% | 0.33 | 38.98 |
| Numba 2D | 1 | 44.36 | 1.36 | 46.7 | 1.00 | 100% |  | 4.27 |
| Numba 2D | 2 | 26.76 | 1.33 | 77.5 | 1.66 | 83% | 0.21 | 7.08 |
| Numba 2D | 4 | 17.67 | 0.41 | 117.4 | 2.51 | 63% | 0.20 | 10.72 |
| Numba 2D | 8 | 9.31 | 0.13 | 222.8 | 4.77 | 60% | 0.10 | 20.35 |
| Numba 2D | 10 | 7.57 | 0.32 | 274.1 | 5.86 | 59% | 0.08 | 25.04 |
| Numba 2D | 12 | 7.80 | 0.52 | 265.8 | 5.69 | 47% | 0.10 | 24.29 |
| Numba separable | 1 | 13.09 | 0.33 | 158.4 | 1.00 | 100% |  | 14.47 |
| Numba separable | 2 | 7.90 | 0.22 | 262.3 | 1.66 | 83% | 0.21 | 23.97 |
| Numba separable | 4 | 7.43 | 0.24 | 279.2 | 1.76 | 44% | 0.42 | 25.51 |
| Numba separable | 8 | 5.31 | 0.31 | 390.8 | 2.47 | 31% | 0.32 | 35.70 |
| Numba separable | 10 | 5.25 | 0.37 | 394.7 | 2.49 | 25% | 0.33 | 36.06 |
| Numba separable | 12 | 6.29 | 0.63 | 329.4 | 2.08 | 17% | 0.43 | 30.09 |
| multiprocessing 2D | 1 | 1159.75 | 91.06 | 1.8 | 0.97 | 97% |  | 0.16 |
| multiprocessing 2D | 2 | 751.89 | 18.28 | 2.8 | 1.50 | 75% | 0.33 | 0.25 |
| multiprocessing 2D | 4 | 623.57 | 2.86 | 3.3 | 1.81 | 45% | 0.40 | 0.30 |
| multiprocessing 2D | 8 | 568.80 | 1.78 | 3.6 | 1.98 | 25% | 0.43 | 0.33 |
| multiprocessing 2D | 10 | 620.08 | 17.49 | 3.3 | 1.82 | 18% | 0.50 | 0.31 |
| multiprocessing 2D | 12 | 588.78 | 16.54 | 3.5 | 1.92 | 16% | 0.48 | 0.32 |
| multiprocessing separable | 1 | 351.24 | 6.65 | 5.9 | 0.71 | 71% |  | 0.54 |
| multiprocessing separable | 2 | 258.16 | 13.70 | 8.0 | 0.96 | 48% | 1.08 | 0.73 |
| multiprocessing separable | 4 | 204.67 | 9.47 | 10.1 | 1.21 | 30% | 0.76 | 0.93 |
| multiprocessing separable | 8 | 192.83 | 5.23 | 10.8 | 1.29 | 16% | 0.74 | 0.98 |
| multiprocessing separable | 10 | 196.70 | 10.48 | 10.5 | 1.26 | 13% | 0.77 | 0.96 |
| multiprocessing separable | 12 | 203.16 | 11.03 | 10.2 | 1.22 | 10% | 0.80 | 0.93 |
| Shared memory separable | 1 | 216.26 | 3.58 | 9.6 | 1.15 | 115% |  | 0.88 |
| Shared memory separable | 2 | 140.55 | 4.36 | 14.8 | 1.77 | 88% | 0.13 | 1.35 |
| Shared memory separable | 4 | 135.99 | 15.06 | 15.2 | 1.83 | 46% | 0.40 | 1.39 |
| Shared memory separable | 8 | 138.44 | 6.71 | 15.0 | 1.79 | 22% | 0.49 | 1.37 |
| Shared memory separable | 10 | 124.70 | 10.04 | 16.6 | 1.99 | 20% | 0.45 | 1.52 |
| Shared memory separable | 12 | 130.59 | 6.54 | 15.9 | 1.90 | 16% | 0.48 | 1.45 |
| NumPy threads separable | 1 | 216.83 | 3.30 | 9.6 | 1.15 | 115% |  | 0.87 |
| NumPy threads separable | 2 | 146.59 | 3.44 | 14.1 | 1.70 | 85% | 0.18 | 1.29 |
| NumPy threads separable | 4 | 130.93 | 9.74 | 15.8 | 1.90 | 47% | 0.37 | 1.45 |
| NumPy threads separable | 8 | 130.55 | 5.32 | 15.9 | 1.90 | 24% | 0.46 | 1.45 |
| NumPy threads separable | 10 | 128.39 | 3.13 | 16.2 | 1.94 | 19% | 0.46 | 1.48 |
| NumPy threads separable | 12 | 132.99 | 7.82 | 15.6 | 1.87 | 16% | 0.49 | 1.42 |
| Joblib separable | 1 | 258.67 | 7.82 | 8.0 | 0.96 | 96% |  | 0.73 |
| Joblib separable | 2 | 261.49 | 8.51 | 7.9 | 0.95 | 48% | 1.10 | 0.72 |
| Joblib separable | 4 | 219.53 | 4.94 | 9.4 | 1.13 | 28% | 0.84 | 0.86 |
| Joblib separable | 8 | 214.13 | 7.45 | 9.7 | 1.16 | 15% | 0.84 | 0.88 |
| Joblib separable | 10 | 232.31 | 19.78 | 8.9 | 1.07 | 11% | 0.93 | 0.82 |
| Joblib separable | 12 | 248.77 | 59.04 | 8.3 | 1.00 | 8% | 1.00 | 0.76 |
| Sequential C++ (2D) | 1 | 189.43 | 1.75 | 10.9 | 1.00 | 100% |  | 1.00 |
| NumPy 2D | 1 | 1128.09 | 76.17 | 1.8 | 1.00 | 100% |  | 0.17 |
| NumPy separable | 1 | 248.48 | 4.03 | 8.3 | 1.00 | 100% |  | 0.76 |

## 4K

| Implementation | p | Median (ms) | Std (ms) | Mpx/s | Speedup | Efficiency | e | vs C++ seq |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenMP AoS | 1 | 837.70 | 12.84 | 9.9 | 1.00 | 100% |  | 0.91 |
| OpenMP AoS | 2 | 420.75 | 10.64 | 19.7 | 1.99 | 100% | 0.00 | 1.81 |
| OpenMP AoS | 4 | 280.98 | 4.54 | 29.5 | 2.98 | 75% | 0.11 | 2.71 |
| OpenMP AoS | 8 | 174.69 | 1.31 | 47.5 | 4.80 | 60% | 0.10 | 4.35 |
| OpenMP AoS | 10 | 155.93 | 1.98 | 53.2 | 5.37 | 54% | 0.10 | 4.88 |
| OpenMP AoS | 12 | 138.63 | 13.60 | 59.8 | 6.04 | 50% | 0.09 | 5.49 |
| OpenMP SoA + SIMD | 1 | 163.21 | 2.17 | 50.8 | 1.00 | 100% |  | 4.66 |
| OpenMP SoA + SIMD | 2 | 99.81 | 2.00 | 83.1 | 1.64 | 82% | 0.22 | 7.62 |
| OpenMP SoA + SIMD | 4 | 59.79 | 0.28 | 138.7 | 2.73 | 68% | 0.16 | 12.72 |
| OpenMP SoA + SIMD | 8 | 36.55 | 0.72 | 227.0 | 4.47 | 56% | 0.11 | 20.81 |
| OpenMP SoA + SIMD | 10 | 34.00 | 0.21 | 244.0 | 4.80 | 48% | 0.12 | 22.37 |
| OpenMP SoA + SIMD | 12 | 34.66 | 0.97 | 239.3 | 4.71 | 39% | 0.14 | 21.95 |
| OpenMP separable + SIMD | 1 | 53.56 | 1.61 | 154.9 | 1.00 | 100% |  | 14.20 |
| OpenMP separable + SIMD | 2 | 32.16 | 0.19 | 257.9 | 1.67 | 83% | 0.20 | 23.65 |
| OpenMP separable + SIMD | 4 | 27.99 | 1.58 | 296.3 | 1.91 | 48% | 0.36 | 27.17 |
| OpenMP separable + SIMD | 8 | 20.74 | 0.50 | 399.9 | 2.58 | 32% | 0.30 | 36.67 |
| OpenMP separable + SIMD | 10 | 19.82 | 0.43 | 418.5 | 2.70 | 27% | 0.30 | 38.38 |
| OpenMP separable + SIMD | 12 | 20.71 | 0.28 | 400.6 | 2.59 | 22% | 0.33 | 36.73 |
| Numba 2D | 1 | 171.69 | 3.00 | 48.3 | 1.00 | 100% |  | 4.43 |
| Numba 2D | 2 | 106.57 | 2.55 | 77.8 | 1.61 | 81% | 0.24 | 7.14 |
| Numba 2D | 4 | 72.72 | 2.29 | 114.1 | 2.36 | 59% | 0.23 | 10.46 |
| Numba 2D | 8 | 45.76 | 1.43 | 181.3 | 3.75 | 47% | 0.16 | 16.62 |
| Numba 2D | 10 | 41.78 | 1.16 | 198.5 | 4.11 | 41% | 0.16 | 18.20 |
| Numba 2D | 12 | 40.88 | 1.27 | 202.9 | 4.20 | 35% | 0.17 | 18.60 |
| Numba separable | 1 | 52.90 | 1.88 | 156.8 | 1.00 | 100% |  | 14.38 |
| Numba separable | 2 | 39.36 | 0.60 | 210.7 | 1.34 | 67% | 0.49 | 19.32 |
| Numba separable | 4 | 28.98 | 0.51 | 286.2 | 1.83 | 46% | 0.40 | 26.25 |
| Numba separable | 8 | 21.76 | 1.06 | 381.1 | 2.43 | 30% | 0.33 | 34.95 |
| Numba separable | 10 | 21.15 | 0.93 | 392.2 | 2.50 | 25% | 0.33 | 35.96 |
| Numba separable | 12 | 20.66 | 1.07 | 401.5 | 2.56 | 21% | 0.34 | 36.82 |
| multiprocessing separable | 1 | 1633.20 | 126.19 | 5.1 | 0.68 | 68% |  | 0.47 |
| multiprocessing separable | 2 | 1065.55 | 27.59 | 7.8 | 1.04 | 52% | 0.92 | 0.71 |
| multiprocessing separable | 4 | 863.21 | 47.37 | 9.6 | 1.28 | 32% | 0.71 | 0.88 |
| multiprocessing separable | 8 | 786.12 | 53.42 | 10.6 | 1.41 | 18% | 0.67 | 0.97 |
| multiprocessing separable | 10 | 794.31 | 30.69 | 10.4 | 1.39 | 14% | 0.69 | 0.96 |
| multiprocessing separable | 12 | 792.38 | 25.29 | 10.5 | 1.40 | 12% | 0.69 | 0.96 |
| Shared memory separable | 1 | 951.89 | 25.42 | 8.7 | 1.16 | 116% |  | 0.80 |
| Shared memory separable | 2 | 622.62 | 22.30 | 13.3 | 1.78 | 89% | 0.12 | 1.22 |
| Shared memory separable | 4 | 538.92 | 26.63 | 15.4 | 2.05 | 51% | 0.32 | 1.41 |
| Shared memory separable | 8 | 511.65 | 37.53 | 16.2 | 2.16 | 27% | 0.39 | 1.49 |
| Shared memory separable | 10 | 489.11 | 5.96 | 17.0 | 2.26 | 23% | 0.38 | 1.56 |
| Shared memory separable | 12 | 508.44 | 16.26 | 16.3 | 2.18 | 18% | 0.41 | 1.50 |
| NumPy threads separable | 1 | 989.77 | 16.67 | 8.4 | 1.12 | 112% |  | 0.77 |
| NumPy threads separable | 2 | 641.85 | 21.93 | 12.9 | 1.73 | 86% | 0.16 | 1.19 |
| NumPy threads separable | 4 | 555.21 | 11.81 | 14.9 | 1.99 | 50% | 0.34 | 1.37 |
| NumPy threads separable | 8 | 511.59 | 7.31 | 16.2 | 2.16 | 27% | 0.39 | 1.49 |
| NumPy threads separable | 10 | 491.56 | 6.82 | 16.9 | 2.25 | 23% | 0.38 | 1.55 |
| NumPy threads separable | 12 | 513.95 | 14.79 | 16.1 | 2.15 | 18% | 0.42 | 1.48 |
| Joblib separable | 1 | 1162.46 | 54.11 | 7.1 | 0.95 | 95% |  | 0.65 |
| Joblib separable | 2 | 1107.78 | 108.30 | 7.5 | 1.00 | 50% | 1.00 | 0.69 |
| Joblib separable | 4 | 866.59 | 40.42 | 9.6 | 1.28 | 32% | 0.71 | 0.88 |
| Joblib separable | 8 | 803.19 | 28.82 | 10.3 | 1.38 | 17% | 0.69 | 0.95 |
| Joblib separable | 10 | 785.65 | 26.80 | 10.6 | 1.41 | 14% | 0.68 | 0.97 |
| Joblib separable | 12 | 796.68 | 25.05 | 10.4 | 1.39 | 12% | 0.69 | 0.95 |
| Sequential C++ (2D) | 1 | 760.62 | 10.39 | 10.9 | 1.00 | 100% |  | 1.00 |
| NumPy 2D | 1 | 4771.75 | 70.77 | 1.7 | 1.00 | 100% |  | 0.16 |
| NumPy separable | 1 | 1107.46 | 37.85 | 7.5 | 1.00 | 100% |  | 0.69 |

## Effect of SIMD (1 thread)

| Image | Version | Without SIMD (ms) | With SIMD (ms) | Gain |
|---|---|---:|---:|---:|
| 1080p | Sequential C++ (2D) | 188.05 | 189.32 | 0.99 |
| 1080p | OpenMP SoA + SIMD | 168.09 | 41.19 | 4.08 |
| 1080p | OpenMP separable + SIMD | 43.82 | 13.36 | 3.28 |
| 4K | Sequential C++ (2D) | 762.43 | 760.24 | 1.00 |
| 4K | OpenMP SoA + SIMD | 689.62 | 165.03 | 4.18 |
| 4K | OpenMP separable + SIMD | 182.69 | 52.03 | 3.51 |
