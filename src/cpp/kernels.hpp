#ifndef KERNELS_HPP
#define KERNELS_HPP

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

struct Kernel2D {
    std::string name;
    int size = 0;
    int radius = 0;
    bool separable = false;
    std::vector<float> w2d; // size * size
    std::vector<float> w1d; // size (separable kernels only)
};

inline int clamp_idx(int idx, int limit) {
    if (idx < 0) return 0;
    if (idx >= limit) return limit - 1;
    return idx;
}

inline std::vector<float> make_gaussian_1d(int size, float sigma) {
    std::vector<float> w(size);
    const int r = size / 2;
    const double inv_2s2 = 1.0 / (2.0 * static_cast<double>(sigma) * static_cast<double>(sigma));
    double sum = 0.0;
    for (int i = -r; i <= r; ++i) {
        const double val = std::exp(-static_cast<double>(i * i) * inv_2s2);
        w[i + r] = static_cast<float>(val);
        sum += val;
    }
    for (int i = 0; i < size; ++i) {
        w[i] = static_cast<float>(static_cast<double>(w[i]) / sum);
    }
    return w;
}

inline std::vector<float> make_outer_2d(const std::vector<float>& w1d) {
    const int n = static_cast<int>(w1d.size());
    std::vector<float> w2d(static_cast<std::size_t>(n) * n);
    for (int ky = 0; ky < n; ++ky) {
        for (int kx = 0; kx < n; ++kx) {
            w2d[ky * n + kx] = w1d[ky] * w1d[kx];
        }
    }
    return w2d;
}

inline Kernel2D get_kernel(const std::string& name) {
    Kernel2D k;
    k.name = name;

    if (name == "sharpen") {
        k.size = 3;
        k.radius = 1;
        k.separable = false;
        k.w2d = {
             0.0f, -1.0f,  0.0f,
            -1.0f,  5.0f, -1.0f,
             0.0f, -1.0f,  0.0f
        };
    } else if (name == "box3") {
        k.size = 3;
        k.radius = 1;
        k.separable = true;
        k.w1d = {1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f};
        k.w2d = make_outer_2d(k.w1d);
    } else if (name == "gauss3") {
        k.size = 3;
        k.radius = 1;
        k.separable = true;
        k.w1d = {0.25f, 0.50f, 0.25f};
        k.w2d = make_outer_2d(k.w1d);
    } else if (name == "gauss9") {
        k.size = 9;
        k.radius = 4;
        k.separable = true;
        k.w1d = make_gaussian_1d(9, 2.0f);
        k.w2d = make_outer_2d(k.w1d);
    } else if (name == "gauss15") {
        k.size = 15;
        k.radius = 7;
        k.separable = true;
        k.w1d = make_gaussian_1d(15, 3.0f);
        k.w2d = make_outer_2d(k.w1d);
    } else {
        throw std::invalid_argument("Unsupported filter: " + name +
                                    " (use: sharpen, box3, gauss3, gauss9, gauss15)");
    }

    return k;
}

#endif
