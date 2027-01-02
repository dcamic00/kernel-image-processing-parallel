#ifndef CONV_OMP_HPP
#define CONV_OMP_HPP

#include <cstddef>
#include <omp.h>
#include <stdexcept>
#include <string>

#include "image_io.hpp"
#include "kernels.hpp"

inline void apply_omp_schedule(const std::string& sched, int chunk) {
    if (sched == "static") {
        omp_set_schedule(omp_sched_static, chunk);
    } else if (sched == "dynamic") {
        omp_set_schedule(omp_sched_dynamic, chunk);
    } else if (sched == "guided") {
        omp_set_schedule(omp_sched_guided, chunk);
    } else {
        throw std::invalid_argument("Unsupported schedule: " + sched + " (use: static, dynamic, guided)");
    }
}

inline void conv2d_omp_aos(const ImageAoSF32& src, ImageAoSF32& dst, const Kernel2D& k, int threads) {
    const int w = src.w;
    const int h = src.h;
    const int K = k.size;
    const int r = k.radius;
    const float* sdata = src.data.data();
    float* ddata = dst.data.data();
    const float* kw = k.w2d.data();

    #pragma omp parallel for num_threads(threads) schedule(runtime)
    for (int y = 0; y < h; ++y) {
        const std::size_t row_off = static_cast<std::size_t>(y) * w * 3;
        for (int x = 0; x < w; ++x) {
            float acc_r = 0.0f;
            float acc_g = 0.0f;
            float acc_b = 0.0f;
            for (int ky = 0; ky < K; ++ky) {
                const int sy = clamp_idx(y + ky - r, h);
                const std::size_t srow_off = static_cast<std::size_t>(sy) * w * 3;
                const int krow_off = ky * K;
                for (int kx = 0; kx < K; ++kx) {
                    const int sx = clamp_idx(x + kx - r, w);
                    const std::size_t idx = srow_off + static_cast<std::size_t>(sx) * 3;
                    const float wval = kw[krow_off + kx];
                    acc_r += wval * sdata[idx + 0];
                    acc_g += wval * sdata[idx + 1];
                    acc_b += wval * sdata[idx + 2];
                }
            }
            const std::size_t out_idx = row_off + static_cast<std::size_t>(x) * 3;
            ddata[out_idx + 0] = acc_r;
            ddata[out_idx + 1] = acc_g;
            ddata[out_idx + 2] = acc_b;
        }
    }
}

inline void conv2d_row_soa(const float* src, float* dst_row, int y, int w, int h, const Kernel2D& k) {
    const int K = k.size;
    const int r = k.radius;
    const float* kw_all = k.w2d.data();

    if (w <= 2 * r) {
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int ky = 0; ky < K; ++ky) {
                const int sy = clamp_idx(y + ky - r, h);
                const float* srow = src + static_cast<std::size_t>(sy) * w;
                const float* krow = kw_all + ky * K;
                for (int kx = 0; kx < K; ++kx) {
                    acc += krow[kx] * srow[clamp_idx(x + kx - r, w)];
                }
            }
            dst_row[x] = acc;
        }
        return;
    }

    // Left border (clamped indices)
    for (int x = 0; x < r; ++x) {
        float acc = 0.0f;
        for (int ky = 0; ky < K; ++ky) {
            const int sy = clamp_idx(y + ky - r, h);
            const float* srow = src + static_cast<std::size_t>(sy) * w;
            const float* krow = kw_all + ky * K;
            for (int kx = 0; kx < K; ++kx) {
                acc += krow[kx] * srow[clamp_idx(x + kx - r, w)];
            }
        }
        dst_row[x] = acc;
    }

    // Branch-free interior: this is the loop GCC vectorizes
    for (int x = r; x < w - r; ++x) {
        dst_row[x] = 0.0f;
    }
    for (int ky = 0; ky < K; ++ky) {
        const int sy = clamp_idx(y + ky - r, h);
        const float* srow = src + static_cast<std::size_t>(sy) * w;
        const float* krow = kw_all + ky * K;
        for (int kx = 0; kx < K; ++kx) {
            const float kw = krow[kx];
            const int offset = kx - r;
            #ifndef NO_SIMD
            #pragma omp simd
            #endif            
            for (int x = r; x < w - r; ++x) {
                dst_row[x] += kw * srow[x + offset];
            }
        }
    }

    // Right border (clamped indices)
    for (int x = w - r; x < w; ++x) {
        float acc = 0.0f;
        for (int ky = 0; ky < K; ++ky) {
            const int sy = clamp_idx(y + ky - r, h);
            const float* srow = src + static_cast<std::size_t>(sy) * w;
            const float* krow = kw_all + ky * K;
            for (int kx = 0; kx < K; ++kx) {
                acc += krow[kx] * srow[clamp_idx(x + kx - r, w)];
            }
        }
        dst_row[x] = acc;
    }
}

inline void conv2d_omp_soa(const ImageSoAF32& src, ImageSoAF32& dst, const Kernel2D& k, int threads) {
    const int w = src.w;
    const int h = src.h;

    #pragma omp parallel for num_threads(threads) schedule(runtime)
    for (int y = 0; y < h; ++y) {
        const std::size_t row_off = static_cast<std::size_t>(y) * w;
        conv2d_row_soa(src.r.data(), dst.r.data() + row_off, y, w, h, k);
        conv2d_row_soa(src.g.data(), dst.g.data() + row_off, y, w, h, k);
        conv2d_row_soa(src.b.data(), dst.b.data() + row_off, y, w, h, k);
    }
}

inline void conv1d_h_row(const float* srow, float* trow, int w, const Kernel2D& k) {
    const int K = k.size;
    const int r = k.radius;
    const float* w1d = k.w1d.data();

    if (w <= 2 * r) {
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int kx = 0; kx < K; ++kx) {
                acc += w1d[kx] * srow[clamp_idx(x + kx - r, w)];
            }
            trow[x] = acc;
        }
        return;
    }

    for (int x = 0; x < r; ++x) {
        float acc = 0.0f;
        for (int kx = 0; kx < K; ++kx) {
            acc += w1d[kx] * srow[clamp_idx(x + kx - r, w)];
        }
        trow[x] = acc;
    }

    for (int x = r; x < w - r; ++x) {
        trow[x] = 0.0f;
    }
    for (int kx = 0; kx < K; ++kx) {
        const float kw = w1d[kx];
        const int offset = kx - r;
        #ifndef NO_SIMD
        #pragma omp simd
        #endif
        for (int x = r; x < w - r; ++x) {
            trow[x] += kw * srow[x + offset];
        }
    }

    for (int x = w - r; x < w; ++x) {
        float acc = 0.0f;
        for (int kx = 0; kx < K; ++kx) {
            acc += w1d[kx] * srow[clamp_idx(x + kx - r, w)];
        }
        trow[x] = acc;
    }
}

inline void conv1d_v_row(const float* tmp, float* drow, int y, int w, int h, const Kernel2D& k) {
    const int K = k.size;
    const int r = k.radius;
    const float* w1d = k.w1d.data();

    for (int x = 0; x < w; ++x) {
        drow[x] = 0.0f;
    }
    for (int ky = 0; ky < K; ++ky) {
        const int sy = clamp_idx(y + ky - r, h);
        const float kw = w1d[ky];
        const float* trow = tmp + static_cast<std::size_t>(sy) * w;
        #ifndef NO_SIMD
        #pragma omp simd
        #endif
        for (int x = 0; x < w; ++x) {
            drow[x] += kw * trow[x];
        }
    }
}

inline void conv2d_omp_sep(const ImageSoAF32& src, ImageSoAF32& tmp, ImageSoAF32& dst,
                           const Kernel2D& k, int threads) {
    if (!k.separable) {
        throw std::invalid_argument("Filter '" + k.name + "' is not separable.");
    }
    const int w = src.w;
    const int h = src.h;

    #pragma omp parallel num_threads(threads)
    {
        // Pass 1: horizontal 1D (src -> tmp)
        #pragma omp for schedule(runtime)
        for (int y = 0; y < h; ++y) {
            const std::size_t row_off = static_cast<std::size_t>(y) * w;
            conv1d_h_row(src.r.data() + row_off, tmp.r.data() + row_off, w, k);
            conv1d_h_row(src.g.data() + row_off, tmp.g.data() + row_off, w, k);
            conv1d_h_row(src.b.data() + row_off, tmp.b.data() + row_off, w, k);
        }
        // Implicit barrier: every row of tmp must be ready before pass 2

        // Pass 2: vertical 1D (tmp -> dst)
        #pragma omp for schedule(runtime)
        for (int y = 0; y < h; ++y) {
            const std::size_t row_off = static_cast<std::size_t>(y) * w;
            conv1d_v_row(tmp.r.data(), dst.r.data() + row_off, y, w, h, k);
            conv1d_v_row(tmp.g.data(), dst.g.data() + row_off, y, w, h, k);
            conv1d_v_row(tmp.b.data(), dst.b.data() + row_off, y, w, h, k);
        }
    }
}

#endif
