#ifndef IMAGE_IO_HPP
#define IMAGE_IO_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "stb_image.h"
#include "stb_image_write.h"

struct ImageU8 {
    int w = 0;
    int h = 0;
    int c = 3;
    std::vector<uint8_t> data; // AoS RGB
};

struct ImageAoSF32 {
    int w = 0;
    int h = 0;
    std::vector<float> data; // Intercalado: RGBRGB...
};

struct ImageSoAF32 {
    int w = 0;
    int h = 0;
    std::vector<float> r;
    std::vector<float> g;
    std::vector<float> b;
};

struct DiffStats {
    float max_abs_f32 = 0.0f;
    double rmse_f32 = 0.0;
    int max_abs_u8 = 0;
};

inline uint8_t float_to_u8(float v) {
    if (v < 0.0f) v = 0.0f;
    else if (v > 255.0f) v = 255.0f;
    return static_cast<uint8_t>(std::floor(v + 0.5f));
}

inline ImageU8 load_image_u8(const std::string& path) {
    int w = 0, h = 0, orig_c = 0;
    unsigned char* raw = stbi_load(path.c_str(), &w, &h, &orig_c, 3);
    if (!raw) {
        throw std::runtime_error("No se pudo cargar la imagen: " + path + " (" +
                                 (stbi_failure_reason() ? stbi_failure_reason() : "error desconocido") + ")");
    }
    ImageU8 img;
    img.w = w;
    img.h = h;
    img.c = 3;
    const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3;
    img.data.assign(raw, raw + n);
    stbi_image_free(raw);
    return img;
}

inline void save_image_u8(const std::string& path, const ImageU8& img) {
    const int ok = stbi_write_png(path.c_str(), img.w, img.h, 3, img.data.data(), img.w * 3);
    if (!ok) {
        throw std::runtime_error("No se pudo guardar la imagen PNG: " + path);
    }
}

inline ImageAoSF32 u8_to_aos_f32(const ImageU8& src) {
    ImageAoSF32 dst;
    dst.w = src.w;
    dst.h = src.h;
    const std::size_t n = src.data.size();
    dst.data.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        dst.data[i] = static_cast<float>(src.data[i]);
    }
    return dst;
}

inline ImageSoAF32 u8_to_soa_f32(const ImageU8& src) {
    ImageSoAF32 dst;
    dst.w = src.w;
    dst.h = src.h;
    const std::size_t px = static_cast<std::size_t>(src.w) * static_cast<std::size_t>(src.h);
    dst.r.resize(px);
    dst.g.resize(px);
    dst.b.resize(px);
    for (std::size_t i = 0; i < px; ++i) {
        dst.r[i] = static_cast<float>(src.data[3 * i + 0]);
        dst.g[i] = static_cast<float>(src.data[3 * i + 1]);
        dst.b[i] = static_cast<float>(src.data[3 * i + 2]);
    }
    return dst;
}

inline ImageSoAF32 make_empty_soa_f32(int w, int h) {
    ImageSoAF32 dst;
    dst.w = w;
    dst.h = h;
    const std::size_t px = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    dst.r.resize(px);
    dst.g.resize(px);
    dst.b.resize(px);
    return dst;
}

inline ImageU8 aos_f32_to_u8(const ImageAoSF32& src) {
    ImageU8 dst;
    dst.w = src.w;
    dst.h = src.h;
    dst.c = 3;
    const std::size_t n = src.data.size();
    dst.data.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        dst.data[i] = float_to_u8(src.data[i]);
    }
    return dst;
}

inline ImageU8 soa_f32_to_u8(const ImageSoAF32& src) {
    ImageU8 dst;
    dst.w = src.w;
    dst.h = src.h;
    dst.c = 3;
    const std::size_t px = static_cast<std::size_t>(src.w) * static_cast<std::size_t>(src.h);
    dst.data.resize(px * 3);
    for (std::size_t i = 0; i < px; ++i) {
        dst.data[3 * i + 0] = float_to_u8(src.r[i]);
        dst.data[3 * i + 1] = float_to_u8(src.g[i]);
        dst.data[3 * i + 2] = float_to_u8(src.b[i]);
    }
    return dst;
}

inline DiffStats compute_diff_soa(const ImageSoAF32& a, const ImageSoAF32& b) {
    DiffStats s;
    const std::size_t px = static_cast<std::size_t>(a.w) * static_cast<std::size_t>(a.h);
    double sq_sum = 0.0;
    for (std::size_t i = 0; i < px; ++i) {
        const float dr = std::fabs(a.r[i] - b.r[i]);
        const float dg = std::fabs(a.g[i] - b.g[i]);
        const float db = std::fabs(a.b[i] - b.b[i]);
        s.max_abs_f32 = std::max(s.max_abs_f32, std::max(dr, std::max(dg, db)));
        sq_sum += static_cast<double>(dr) * dr + static_cast<double>(dg) * dg + static_cast<double>(db) * db;

        const int ur = std::abs(static_cast<int>(float_to_u8(a.r[i])) - static_cast<int>(float_to_u8(b.r[i])));
        const int ug = std::abs(static_cast<int>(float_to_u8(a.g[i])) - static_cast<int>(float_to_u8(b.g[i])));
        const int ub = std::abs(static_cast<int>(float_to_u8(a.b[i])) - static_cast<int>(float_to_u8(b.b[i])));
        s.max_abs_u8 = std::max(s.max_abs_u8, std::max(ur, std::max(ug, ub)));
    }
    s.rmse_f32 = std::sqrt(sq_sum / static_cast<double>(px * 3));
    return s;
}

inline DiffStats compute_diff_aos_soa(const ImageAoSF32& a, const ImageSoAF32& b) {
    DiffStats s;
    const std::size_t px = static_cast<std::size_t>(b.w) * static_cast<std::size_t>(b.h);
    double sq_sum = 0.0;
    for (std::size_t i = 0; i < px; ++i) {
        const float dr = std::fabs(a.data[3 * i + 0] - b.r[i]);
        const float dg = std::fabs(a.data[3 * i + 1] - b.g[i]);
        const float db = std::fabs(a.data[3 * i + 2] - b.b[i]);
        s.max_abs_f32 = std::max(s.max_abs_f32, std::max(dr, std::max(dg, db)));
        sq_sum += static_cast<double>(dr) * dr + static_cast<double>(dg) * dg + static_cast<double>(db) * db;

        const int ur = std::abs(static_cast<int>(float_to_u8(a.data[3 * i + 0])) - static_cast<int>(float_to_u8(b.r[i])));
        const int ug = std::abs(static_cast<int>(float_to_u8(a.data[3 * i + 1])) - static_cast<int>(float_to_u8(b.g[i])));
        const int ub = std::abs(static_cast<int>(float_to_u8(a.data[3 * i + 2])) - static_cast<int>(float_to_u8(b.b[i])));
        s.max_abs_u8 = std::max(s.max_abs_u8, std::max(ur, std::max(ug, ub)));
    }
    s.rmse_f32 = std::sqrt(sq_sum / static_cast<double>(px * 3));
    return s;
}

#endif