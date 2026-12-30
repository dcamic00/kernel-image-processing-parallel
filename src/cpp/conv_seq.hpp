#ifndef CONV_SEQ_HPP
#define CONV_SEQ_HPP

#include <cstddef>

#include "image_io.hpp"
#include "kernels.hpp"

inline void conv2d_seq_soa(const ImageSoAF32& src, ImageSoAF32& dst, const Kernel2D& k) {
    const int w = src.w;
    const int h = src.h;
    const int K = k.size;
    const int r = k.radius;
    const float* sr = src.r.data();
    const float* sg = src.g.data();
    const float* sb = src.b.data();
    float* dr = dst.r.data();
    float* dg = dst.g.data();
    float* db = dst.b.data();
    const float* kw = k.w2d.data();

    for (int y = 0; y < h; ++y) {
        const std::size_t row_off = static_cast<std::size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            float acc_r = 0.0f;
            float acc_g = 0.0f;
            float acc_b = 0.0f;
            for (int ky = 0; ky < K; ++ky) {
                const int sy = clamp_idx(y + ky - r, h);
                const std::size_t srow_off = static_cast<std::size_t>(sy) * w;
                const int krow_off = ky * K;
                for (int kx = 0; kx < K; ++kx) {
                    const int sx = clamp_idx(x + kx - r, w);
                    const std::size_t idx = srow_off + sx;
                    const float wval = kw[krow_off + kx];
                    acc_r += wval * sr[idx];
                    acc_g += wval * sg[idx];
                    acc_b += wval * sb[idx];
                }
            }
            dr[row_off + x] = acc_r;
            dg[row_off + x] = acc_g;
            db[row_off + x] = acc_b;
        }
    }
}

#endif
