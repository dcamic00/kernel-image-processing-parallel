#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

#include "conv_omp.hpp"
#include "conv_seq.hpp"
#include "image_io.hpp"
#include "kernels.hpp"

struct Config {
    std::string input;
    std::string output;
    std::string filter = "gauss9";
    std::string mode = "omp_soa";
    std::string schedule = "static";
    std::string csv_path;
    int threads = 0;
    int chunk = 0;
    int warmup = 1;
    int runs = 5;
    int iters = 1;
    bool verify = false;
};

static std::string require_arg(int& i, int argc, char** argv, const std::string& flag) {
    if (i + 1 >= argc) {
        throw std::invalid_argument("Falta valor para " + flag);
    }
    return argv[++i];
}

static void print_usage() {
    std::cout << "Uso: conv_cpp --input <img.png> [opciones]\n"
              << "  --output <path>       Guarda la imagen filtrada en PNG\n"
              << "  --filter <name>       sharpen | box3 | gauss3 | gauss9 | gauss15 (def: gauss9)\n"
              << "  --mode <name>         seq | omp_aos | omp_soa | omp_sep (def: omp_soa)\n"
              << "  --threads <N>         Hilos OpenMP (def: max hilos)\n"
              << "  --schedule <name>     static | dynamic | guided (def: static)\n"
              << "  --chunk <N>           Tamano de chunk OpenMP; 0 = default (def: 0)\n"
              << "  --warmup <N>          Ejecuciones de calentamiento descartadas (def: 1)\n"
              << "  --runs <N>            Repeticiones cronometradas (def: 5)\n"
              << "  --iters <N>           Pasadas del filtro por ejecucion (def: 1)\n"
              << "  --verify              Compara contra seq (float32 y uint8)\n"
              << "  --csv <path>          Anade una fila de resultados al CSV\n";
}

static Config parse_args(int argc, char** argv) {
    Config cfg;
    cfg.threads = omp_get_max_threads();
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--input") cfg.input = require_arg(i, argc, argv, a);
        else if (a == "--output") cfg.output = require_arg(i, argc, argv, a);
        else if (a == "--filter") cfg.filter = require_arg(i, argc, argv, a);
        else if (a == "--mode") cfg.mode = require_arg(i, argc, argv, a);
        else if (a == "--schedule") cfg.schedule = require_arg(i, argc, argv, a);
        else if (a == "--csv") cfg.csv_path = require_arg(i, argc, argv, a);
        else if (a == "--threads") cfg.threads = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--chunk") cfg.chunk = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--warmup") cfg.warmup = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--runs") cfg.runs = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--iters") cfg.iters = std::stoi(require_arg(i, argc, argv, a));
        else if (a == "--verify") cfg.verify = true;
        else if (a == "--help" || a == "-h") {
            print_usage();
            std::exit(0);
        } else {
            throw std::invalid_argument("Argumento desconocido: " + a);
        }
    }
    if (cfg.input.empty()) throw std::invalid_argument("Debes indicar --input <archivo>");
    if (cfg.mode != "seq" && cfg.mode != "omp_aos" && cfg.mode != "omp_soa" && cfg.mode != "omp_sep") {
        throw std::invalid_argument("Modo no soportado: " + cfg.mode);
    }
    if (cfg.threads < 1) throw std::invalid_argument("--threads debe ser >= 1");
    if (cfg.chunk < 0) throw std::invalid_argument("--chunk debe ser >= 0");
    if (cfg.warmup < 0) throw std::invalid_argument("--warmup debe ser >= 0");
    if (cfg.runs < 1) throw std::invalid_argument("--runs debe ser >= 1");
    if (cfg.iters < 1) throw std::invalid_argument("--iters debe ser >= 1");
    return cfg;
}

static void compute_stats(const std::vector<double>& vals, double& mean, double& median,
                          double& stdev, double& minv) {
    const std::size_t n = vals.size();
    const double sum = std::accumulate(vals.begin(), vals.end(), 0.0);
    mean = sum / static_cast<double>(n);

    std::vector<double> s = vals;
    std::sort(s.begin(), s.end());
    minv = s.front();
    median = (n % 2 == 1) ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);

    if (n > 1) {
        double acc = 0.0;
        for (double v : vals) {
            const double d = v - mean;
            acc += d * d;
        }
        stdev = std::sqrt(acc / static_cast<double>(n - 1));
    } else {
        stdev = 0.0;
    }
}

static void append_csv(const std::string& path, const Config& cfg, int w, int h,
                       double mean_ms, double median_ms, double std_ms, double min_ms,
                       double io_read_ms, double io_write_ms,
                       bool has_diff, const DiffStats& diff) {
    bool exists = false;
    {
        std::ifstream test(path.c_str());
        exists = test.good();
    }
    std::ofstream out(path.c_str(), std::ios::app);
    if (!out) {
        throw std::runtime_error("No se pudo abrir CSV para escritura: " + path);
    }
    if (!exists) {
        out << "lang,mode,filter,width,height,threads,schedule,chunk,iters,warmup,runs,"
            << "mean_ms,median_ms,std_ms,min_ms,io_read_ms,io_write_ms,"
            << "max_abs_diff_f32,rmse_f32,max_abs_diff_u8\n";
    }
    const int eff_threads = (cfg.mode == "seq") ? 1 : cfg.threads;
    const std::string eff_sched = (cfg.mode == "seq") ? "none" : cfg.schedule;
    const int eff_chunk = (cfg.mode == "seq") ? 0 : cfg.chunk;

    out << std::fixed << std::setprecision(4)
        << "cpp," << cfg.mode << "," << cfg.filter << "," << w << "," << h << ","
        << eff_threads << "," << eff_sched << "," << eff_chunk << ","
        << cfg.iters << "," << cfg.warmup << "," << cfg.runs << ","
        << mean_ms << "," << median_ms << "," << std_ms << "," << min_ms << ","
        << io_read_ms << "," << io_write_ms << ",";
    if (has_diff) {
        out << std::setprecision(6) << diff.max_abs_f32 << "," << diff.rmse_f32 << "," << diff.max_abs_u8 << "\n";
    } else {
        out << ",,\n";
    }
}

int main(int argc, char** argv) {
    try {
        const Config cfg = parse_args(argc, argv);
        const Kernel2D k = get_kernel(cfg.filter);
        if (cfg.mode == "omp_sep" && !k.separable) {
            throw std::invalid_argument("El filtro '" + cfg.filter + "' no es separable (usa sharpen con seq, omp_aos u omp_soa).");
        }
        if (cfg.mode != "seq") {
            apply_omp_schedule(cfg.schedule, cfg.chunk);
        }

        const double t_io0 = omp_get_wtime();
        ImageU8 in_u8 = load_image_u8(cfg.input);
        const double io_read_ms = (omp_get_wtime() - t_io0) * 1000.0;
        const int w = in_u8.w;
        const int h = in_u8.h;

        std::vector<double> times_ms;
        times_ms.reserve(cfg.runs);
        DiffStats diff;
        bool has_diff = false;
        double io_write_ms = 0.0;

        if (cfg.mode == "omp_aos") {
            ImageAoSF32 src = u8_to_aos_f32(in_u8);
            ImageAoSF32 dst;
            dst.w = w;
            dst.h = h;
            dst.data.resize(src.data.size());

            auto run_once = [&]() {
                for (int it = 0; it < cfg.iters; ++it) {
                    conv2d_omp_aos(src, dst, k, cfg.threads);
                }
            };
            for (int r = 0; r < cfg.warmup; ++r) run_once();
            for (int r = 0; r < cfg.runs; ++r) {
                const double t0 = omp_get_wtime();
                run_once();
                times_ms.push_back((omp_get_wtime() - t0) * 1000.0);
            }
            if (cfg.verify) {
                ImageSoAF32 src_soa = u8_to_soa_f32(in_u8);
                ImageSoAF32 ref = make_empty_soa_f32(w, h);
                conv2d_seq_soa(src_soa, ref, k);
                diff = compute_diff_aos_soa(dst, ref);
                has_diff = true;
            }
            if (!cfg.output.empty()) {
                ImageU8 out_u8 = aos_f32_to_u8(dst);
                const double tw0 = omp_get_wtime();
                save_image_u8(cfg.output, out_u8);
                io_write_ms = (omp_get_wtime() - tw0) * 1000.0;
            }
        } else {
            ImageSoAF32 src = u8_to_soa_f32(in_u8);
            ImageSoAF32 dst = make_empty_soa_f32(w, h);
            ImageSoAF32 tmp;
            if (cfg.mode == "omp_sep") {
                tmp = make_empty_soa_f32(w, h);
            }

            auto run_once = [&]() {
                for (int it = 0; it < cfg.iters; ++it) {
                    if (cfg.mode == "seq") {
                        conv2d_seq_soa(src, dst, k);
                    } else if (cfg.mode == "omp_soa") {
                        conv2d_omp_soa(src, dst, k, cfg.threads);
                    } else {
                        conv2d_omp_sep(src, tmp, dst, k, cfg.threads);
                    }
                }
            };
            for (int r = 0; r < cfg.warmup; ++r) run_once();
            for (int r = 0; r < cfg.runs; ++r) {
                const double t0 = omp_get_wtime();
                run_once();
                times_ms.push_back((omp_get_wtime() - t0) * 1000.0);
            }
            if (cfg.verify) {
                if (cfg.mode == "seq") {
                    has_diff = true;
                } else {
                    ImageSoAF32 ref = make_empty_soa_f32(w, h);
                    conv2d_seq_soa(src, ref, k);
                    diff = compute_diff_soa(dst, ref);
                    has_diff = true;
                }
            }
            if (!cfg.output.empty()) {
                ImageU8 out_u8 = soa_f32_to_u8(dst);
                const double tw0 = omp_get_wtime();
                save_image_u8(cfg.output, out_u8);
                io_write_ms = (omp_get_wtime() - tw0) * 1000.0;
            }
        }

        double mean_ms = 0.0, median_ms = 0.0, std_ms = 0.0, min_ms = 0.0;
        compute_stats(times_ms, mean_ms, median_ms, std_ms, min_ms);

        const int eff_threads = (cfg.mode == "seq") ? 1 : cfg.threads;
        std::cout << std::fixed << std::setprecision(2)
                  << "[CPP] mode=" << cfg.mode
                  << " filter=" << cfg.filter
                  << " size=" << w << "x" << h
                  << " threads=" << eff_threads
                  << " sched=" << (cfg.mode == "seq" ? "none" : cfg.schedule)
                  << " chunk=" << (cfg.mode == "seq" ? 0 : cfg.chunk)
                  << " iters=" << cfg.iters
                  << " | mean=" << mean_ms << " ms"
                  << " median=" << median_ms << " ms"
                  << " std=" << std_ms << " ms"
                  << " min=" << min_ms << " ms"
                  << " | io_r=" << io_read_ms << " ms";
        if (!cfg.output.empty()) {
            std::cout << " io_w=" << io_write_ms << " ms";
        }
        if (has_diff) {
            std::cout << std::setprecision(6)
                      << " | max_f32=" << diff.max_abs_f32
                      << " rmse_f32=" << diff.rmse_f32
                      << " max_u8=" << diff.max_abs_u8;
        }
        std::cout << "\n";

        if (!cfg.csv_path.empty()) {
            append_csv(cfg.csv_path, cfg, w, h, mean_ms, median_ms, std_ms, min_ms,
                       io_read_ms, io_write_ms, has_diff, diff);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }
}