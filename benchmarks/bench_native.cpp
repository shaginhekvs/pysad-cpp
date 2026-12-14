#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/metal_backend.hpp>
#include <sad/models/exact_storm.hpp>
#include <sad/models/half_space_trees.hpp>
#include <sad/models/loda.hpp>
#include <sad/models/rrcf.hpp>
#include <sad/models/univariate.hpp>
#include <sad/rng.hpp>
#include <sad/simd.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <vector>

#if defined(__APPLE__) || defined(__unix__)
#include <sys/resource.h>
#endif

namespace {

volatile double g_sink_f64 = 0.0;
volatile std::uint64_t g_sink_u64 = 0;

using Clock = std::chrono::steady_clock;

double peak_rss_mib() noexcept {
#if defined(__APPLE__)
    rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
    }
    return 0.0;
#elif defined(__unix__)
    rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<double>(ru.ru_maxrss) / 1024.0;
    }
    return 0.0;
#else
    return 0.0;
#endif
}

std::vector<double> make_gaussian_matrix(std::size_t rows, std::size_t cols, std::uint64_t seed) {
    sad::Pcg64Rng rng(seed);
    std::vector<double> data(rows * cols);
    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = rng.normal();
    }
    return data;
}

double quantile_sorted(const std::vector<double>& sorted, double q) {
    if (sorted.empty()) {
        return 0.0;
    }
    const double idx_f = q * static_cast<double>(sorted.size() - 1);
    const std::size_t idx = static_cast<std::size_t>(std::min<double>(
        static_cast<double>(sorted.size() - 1), std::max<double>(0.0, std::floor(idx_f))));
    return sorted[idx];
}

struct LatencyStats {
    std::string name;
    std::size_t n_pts = 0;
    double mean_ns = 0.0;
    double p50_ns = 0.0;
    double p95_ns = 0.0;
    double p99_ns = 0.0;
    double p999_ns = 0.0;
    double tight_loop_ns = 0.0;
    double throughput_pts_s = 0.0;
};

template <typename Fn>
LatencyStats measure_single_point(
    const std::string& name,
    std::size_t warmup_pts,
    std::size_t measure_pts,
    Fn&& step_fn) {
    double acc = 0.0;
    for (std::size_t i = 0; i < warmup_pts; ++i) {
        acc += step_fn(i);
    }

    // 1. Per-point latency sample collection (quantiles)
    std::vector<double> samples_ns;
    samples_ns.reserve(measure_pts);
    for (std::size_t i = 0; i < measure_pts; ++i) {
        const auto t0 = Clock::now();
        acc += step_fn(warmup_pts + i);
        const auto t1 = Clock::now();
        const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        samples_ns.push_back(ns);
    }

    // 2. Tight-loop throughput (eliminates per-point clock_gettime overhead for sub-us models)
    const auto tl0 = Clock::now();
    for (std::size_t i = 0; i < measure_pts; ++i) {
        acc += step_fn(warmup_pts + measure_pts + i);
    }
    const auto tl1 = Clock::now();
    const double tl_sec = std::chrono::duration<double>(tl1 - tl0).count();
    g_sink_f64 += acc;

    double sum_ns = 0.0;
    for (double v : samples_ns) {
        sum_ns += v;
    }
    std::sort(samples_ns.begin(), samples_ns.end());

    LatencyStats st;
    st.name = name;
    st.n_pts = measure_pts;
    st.mean_ns = sum_ns / static_cast<double>(measure_pts);
    st.p50_ns = quantile_sorted(samples_ns, 0.50);
    st.p95_ns = quantile_sorted(samples_ns, 0.95);
    st.p99_ns = quantile_sorted(samples_ns, 0.99);
    st.p999_ns = quantile_sorted(samples_ns, 0.999);
    st.tight_loop_ns = (tl_sec * 1e9) / static_cast<double>(measure_pts);
    st.throughput_pts_s = static_cast<double>(measure_pts) / tl_sec;
    return st;
}

void print_slice1_header() {
    std::cout << "\n==============================================================================================================\n";
    std::cout << "SLICE 1: Native C++20 Single-Point fit_score_partial Latency & Throughput\n";
    std::cout << "         SIMD active: " << sad::simd_mode_name(sad::active_simd_mode()) << "\n";
    std::cout << "==============================================================================================================\n";
    std::cout << std::left << std::setw(38) << "Model"
              << std::right << std::setw(10) << "N_pts"
              << std::setw(12) << "p50 (ns)"
              << std::setw(12) << "p95 (ns)"
              << std::setw(12) << "p99 (ns)"
              << std::setw(12) << "p99.9 (ns)"
              << std::setw(12) << "loop (ns)"
              << std::setw(16) << "Throughput/s" << "\n";
    std::cout << std::string(124, '-') << "\n";
}

void print_slice1_row(const LatencyStats& s) {
    std::cout << std::left << std::setw(38) << s.name
              << std::right << std::setw(10) << s.n_pts
              << std::fixed << std::setprecision(1)
              << std::setw(12) << s.p50_ns
              << std::setw(12) << s.p95_ns
              << std::setw(12) << s.p99_ns
              << std::setw(12) << s.p999_ns
              << std::setw(12) << s.tight_loop_ns
              << std::setprecision(0)
              << std::setw(16) << s.throughput_pts_s << "\n";
}

void run_slice1() {
    print_slice1_header();

    // 1. LODA(d=16, cuts=100)
    {
        constexpr std::size_t d = 16;
        constexpr std::size_t warmup = 512;
        constexpr std::size_t n_pts = 5000;
        const auto X = make_gaussian_matrix(warmup + 2 * n_pts, d, 101);
        sad::models::LODA model(/*num_bins=*/10, /*num_random_cuts=*/100, /*window_size=*/256, /*seed=*/42);
        auto st = measure_single_point("LODA(d=16, cuts=100)", warmup, n_pts, [&](std::size_t i) {
            return model.fit_score_partial(std::span<const double>(X.data() + i * d, d));
        });
        print_slice1_row(st);
    }

    // 2. HalfSpaceTrees(d=16, trees=25, depth=15)
    {
        constexpr std::size_t d = 16;
        constexpr std::size_t warmup = 500;
        constexpr std::size_t n_pts = 5000;
        const auto X = make_gaussian_matrix(warmup + 2 * n_pts, d, 102);
        std::vector<double> mins(d, -4.0);
        std::vector<double> maxs(d, 4.0);
        sad::models::HalfSpaceTrees model(mins, maxs, /*window_size=*/250, /*num_trees=*/25, /*max_depth=*/15, true, /*seed=*/42);
        auto st = measure_single_point("HalfSpaceTrees(d=16, T=25, D=15)", warmup, n_pts, [&](std::size_t i) {
            return model.fit_score_partial(std::span<const double>(X.data() + i * d, d));
        });
        print_slice1_row(st);
    }

    // 3. RobustRandomCutForest(d=8, trees=50, size=128)
    {
        constexpr std::size_t d = 8;
        constexpr std::size_t warmup = 300;
        constexpr std::size_t n_pts = 1000;
        const auto X = make_gaussian_matrix(warmup + 2 * n_pts, d, 103);
        sad::models::RobustRandomCutForest model(/*num_trees=*/50, /*shingle_size=*/1, /*tree_size=*/128, /*time_decay=*/0.0, /*seed=*/42);
        auto st = measure_single_point("RRCF(d=8, trees=50, size=128)", warmup, n_pts, [&](std::size_t i) {
            return model.fit_score_partial(std::span<const double>(X.data() + i * d, d));
        });
        print_slice1_row(st);
    }

    // 4. ExactStorm(d=16, window=1000)
    {
        constexpr std::size_t d = 16;
        constexpr std::size_t warmup = 1200;
        constexpr std::size_t n_pts = 2000;
        const auto X = make_gaussian_matrix(warmup + 2 * n_pts, d, 104);
        sad::models::ExactStorm model(/*window_size=*/1000, std::nullopt, /*calibration_size=*/256, /*outlier_fraction=*/0.05);
        auto st = measure_single_point("ExactStorm(d=16, window=1000)", warmup, n_pts, [&](std::size_t i) {
            return model.fit_score_partial(std::span<const double>(X.data() + i * d, d));
        });
        print_slice1_row(st);
    }

    // 5. PEWMA
    {
        constexpr std::size_t warmup = 500;
        constexpr std::size_t n_pts = 50000;
        const auto X = make_gaussian_matrix(warmup + 2 * n_pts, 1, 105);
        sad::models::PEWMA model(/*alpha=*/0.99, /*beta=*/1.0, /*training_period=*/14);
        auto st = measure_single_point("PEWMA(alpha=0.99, beta=1.0)", warmup, n_pts, [&](std::size_t i) {
            return model.fit_score_partial(X[i]);
        });
        print_slice1_row(st);
    }

    // 6. MedianAbsoluteDeviation(window=500)
    {
        constexpr std::size_t warmup = 600;
        constexpr std::size_t n_pts = 5000;
        const auto X = make_gaussian_matrix(warmup + 2 * n_pts, 1, 106);
        sad::models::MedianAbsoluteDeviation model(/*window_size=*/500, /*absolute=*/true, /*b=*/1.4826);
        auto st = measure_single_point("MAD(window=500)", warmup, n_pts, [&](std::size_t i) {
            return model.fit_score_partial(X[i]);
        });
        print_slice1_row(st);
    }
}

void run_slice4() {
    constexpr std::size_t num_streams = 16;
    constexpr std::size_t pts_per_stream = 10000;
    constexpr std::size_t total_pts = num_streams * pts_per_stream;
    constexpr std::size_t d = 16;
    const std::vector<std::size_t> thread_counts = {1, 2, 4, 6, 8};

    std::cout << "\n==============================================================================================================\n";
    std::cout << "SLICE 4: Native C++20 Multi-Stream Concurrent Scaling (16 streams x 10,000 pts = 160,000 pts, d=16)\n";
    std::cout << "         Dynamic Chunk-Stealing ThreadPool (QOS_CLASS_USER_INITIATED)\n";
    std::cout << "==============================================================================================================\n";

    std::vector<std::vector<double>> stream_data(num_streams);
    for (std::size_t s = 0; s < num_streams; ++s) {
        stream_data[s] = make_gaussian_matrix(pts_per_stream, d, 1000 + s);
    }

    // Workload A: LODA(d=16, cuts=100)
    {
        std::cout << "\n--- Workload A: LODA(d=16, cuts=100, bins=10, window=256) ---\n";
        std::cout << std::left << std::setw(10) << "Threads"
                  << std::right << std::setw(14) << "Elapsed (ms)"
                  << std::setw(18) << "Throughput/s"
                  << std::setw(15) << "Speedup vs 1T"
                  << std::setw(16) << "Peak RSS (MiB)" << "\n";
        std::cout << std::string(73, '-') << "\n";

        double base_sec = 0.0;
        for (std::size_t t : thread_counts) {
            sad::ThreadPool pool(t);
            std::vector<double> run_secs;
            constexpr int repeats = 3;
            for (int r = 0; r < repeats; ++r) {
                std::vector<std::unique_ptr<sad::models::LODA>> models;
                models.reserve(num_streams);
                std::vector<std::vector<double>> outputs(num_streams, std::vector<double>(pts_per_stream));
                for (std::size_t s = 0; s < num_streams; ++s) {
                    models.push_back(std::make_unique<sad::models::LODA>(10, 100, 256, 42 + s));
                }

                const auto t0 = Clock::now();
                sad::run_multi_stream(pool, num_streams, [&](std::size_t s) {
                    models[s]->fit_score_batch(stream_data[s].data(), pts_per_stream, d, outputs[s].data());
                });
                const auto t1 = Clock::now();
                run_secs.push_back(std::chrono::duration<double>(t1 - t0).count());

                double chk = 0.0;
                for (std::size_t s = 0; s < num_streams; ++s) {
                    chk += outputs[s][pts_per_stream - 1];
                }
                g_sink_f64 += chk;
            }
            std::sort(run_secs.begin(), run_secs.end());
            const double med_sec = run_secs[run_secs.size() / 2];
            if (t == 1) {
                base_sec = med_sec;
            }
            const double thr = static_cast<double>(total_pts) / med_sec;
            const double speedup = base_sec / med_sec;
            std::cout << std::left << std::setw(10) << t
                      << std::right << std::fixed
                      << std::setprecision(2) << std::setw(14) << (med_sec * 1e3)
                      << std::setprecision(0) << std::setw(18) << thr
                      << std::setprecision(2) << std::setw(14) << speedup << "x"
                      << std::setprecision(2) << std::setw(16) << peak_rss_mib() << "\n";
        }
    }

    // Workload B: HalfSpaceTrees(d=16, trees=25, depth=15)
    {
        std::cout << "\n--- Workload B: HalfSpaceTrees(d=16, trees=25, depth=15, window=250) ---\n";
        std::cout << std::left << std::setw(10) << "Threads"
                  << std::right << std::setw(14) << "Elapsed (ms)"
                  << std::setw(18) << "Throughput/s"
                  << std::setw(15) << "Speedup vs 1T"
                  << std::setw(16) << "Peak RSS (MiB)" << "\n";
        std::cout << std::string(73, '-') << "\n";

        std::vector<double> mins(d, -4.0);
        std::vector<double> maxs(d, 4.0);
        double base_sec = 0.0;
        for (std::size_t t : thread_counts) {
            sad::ThreadPool pool(t);
            std::vector<double> run_secs;
            constexpr int repeats = 3;
            for (int r = 0; r < repeats; ++r) {
                std::vector<std::unique_ptr<sad::models::HalfSpaceTrees>> models;
                models.reserve(num_streams);
                std::vector<std::vector<double>> outputs(num_streams, std::vector<double>(pts_per_stream));
                for (std::size_t s = 0; s < num_streams; ++s) {
                    models.push_back(std::make_unique<sad::models::HalfSpaceTrees>(
                        mins, maxs, 250, 25, 15, true, 42 + s));
                }

                const auto t0 = Clock::now();
                sad::run_multi_stream(pool, num_streams, [&](std::size_t s) {
                    models[s]->fit_score_batch(stream_data[s].data(), pts_per_stream, d, outputs[s].data());
                });
                const auto t1 = Clock::now();
                run_secs.push_back(std::chrono::duration<double>(t1 - t0).count());

                double chk = 0.0;
                for (std::size_t s = 0; s < num_streams; ++s) {
                    chk += outputs[s][pts_per_stream - 1];
                }
                g_sink_f64 += chk;
            }
            std::sort(run_secs.begin(), run_secs.end());
            const double med_sec = run_secs[run_secs.size() / 2];
            if (t == 1) {
                base_sec = med_sec;
            }
            const double thr = static_cast<double>(total_pts) / med_sec;
            const double speedup = base_sec / med_sec;
            std::cout << std::left << std::setw(10) << t
                      << std::right << std::fixed
                      << std::setprecision(2) << std::setw(14) << (med_sec * 1e3)
                      << std::setprecision(0) << std::setw(18) << thr
                      << std::setprecision(2) << std::setw(14) << speedup << "x"
                      << std::setprecision(2) << std::setw(16) << peak_rss_mib() << "\n";
        }
    }
}

template <typename Fn>
double bench_median_us(std::size_t warmup_iters, std::size_t measure_iters, Fn&& fn) {
    for (std::size_t i = 0; i < warmup_iters; ++i) {
        fn();
    }
    std::vector<double> us;
    us.reserve(measure_iters);
    for (std::size_t i = 0; i < measure_iters; ++i) {
        const auto t0 = Clock::now();
        fn();
        const auto t1 = Clock::now();
        us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
}

void run_slice5() {
    auto& metal = sad::MetalBackend::instance();
    const bool has_metal = metal.is_available();
    const auto info = metal.device_info();

    std::cout << "\n==============================================================================================================\n";
    std::cout << "SLICE 5: Hardware Crossover Frontier (Scalar f64 vs NEON f64 vs Accelerate AMX f64 vs Metal f32)\n";
    if (has_metal) {
        std::cout << "         Metal: AVAILABLE (" << info.name
                  << ", unified=" << (info.unified_memory ? "yes" : "no")
                  << ", max_ws=" << (info.recommended_max_working_set_bytes / (1024ULL * 1024ULL)) << " MiB)\n";
    } else {
        std::cout << "         Metal: unavailable (sandbox/headless)\n";
    }
    std::cout << "==============================================================================================================\n";

    // Kernel 1: matmul_nt (LODA projection) M=256, D=128, B in {1, 16, 64, 256, 1024, 4096}
    {
        constexpr std::size_t M = 256;
        constexpr std::size_t D = 128;
        const std::vector<std::size_t> Bs = {1, 16, 64, 256, 1024, 4096};
        const std::size_t max_B = Bs.back();

        const auto X_f64 = make_gaussian_matrix(max_B, D, 201);
        const auto W_f64 = make_gaussian_matrix(M, D, 202);
        std::vector<double> Y_f64(max_B * M, 0.0);

        std::vector<float> X_f32(X_f64.size());
        std::vector<float> W_f32(W_f64.size());
        std::vector<float> Y_f32(max_B * M, 0.0f);
        for (std::size_t i = 0; i < X_f64.size(); ++i) X_f32[i] = static_cast<float>(X_f64[i]);
        for (std::size_t i = 0; i < W_f64.size(); ++i) W_f32[i] = static_cast<float>(W_f64[i]);

        std::cout << "\n--- Kernel 1: matmul_nt (LODA projection, M=256, D=128) ---\n";
        std::cout << std::left << std::setw(8) << "Batch B"
                  << std::right << std::setw(14) << "Scalar (us)"
                  << std::setw(14) << "NEON (us)"
                  << std::setw(16) << "Accel AMX (us)"
                  << std::setw(16) << "Metal f32 (us)"
                  << std::setw(14) << "AMX vs Scal"
                  << std::setw(14) << "Best" << "\n";
        std::cout << std::string(96, '-') << "\n";

        for (std::size_t B : Bs) {
            const std::size_t iters = (B <= 64) ? 51 : (B <= 256 ? 25 : 11);
            const std::size_t warm = (B <= 256) ? 5 : 2;

            double scalar_us = 0.0;
            {
                sad::ScopedSimdMode guard(sad::SimdMode::Scalar);
                scalar_us = bench_median_us(warm, iters, [&]() {
                    sad::matmul_nt_f64(X_f64.data(), W_f64.data(), Y_f64.data(), B, M, D);
                    g_sink_f64 += Y_f64[0];
                });
            }

            double neon_us = 0.0;
            if (sad::is_simd_mode_supported(sad::SimdMode::Neon)) {
                sad::ScopedSimdMode guard(sad::SimdMode::Neon);
                neon_us = bench_median_us(warm, iters, [&]() {
                    sad::matmul_nt_f64(X_f64.data(), W_f64.data(), Y_f64.data(), B, M, D);
                    g_sink_f64 += Y_f64[0];
                });
            }

            double accel_us = 0.0;
            if (sad::is_simd_mode_supported(sad::SimdMode::Accelerate)) {
                sad::ScopedSimdMode guard(sad::SimdMode::Accelerate);
                accel_us = bench_median_us(warm, iters, [&]() {
                    sad::matmul_nt_f64(X_f64.data(), W_f64.data(), Y_f64.data(), B, M, D);
                    g_sink_f64 += Y_f64[0];
                });
            }

            double metal_us = -1.0;
            if (has_metal) {
                sad::MetalConfig cfg{};
                cfg.scrub_buffers = true;
                cfg.allow_cpu_fallback = false;
                sad::MetalExecStats stats{};
                metal_us = bench_median_us(2, (B <= 256) ? 15 : 9, [&]() {
                    bool ok = sad::metal_matmul_nt_f32(X_f32.data(), W_f32.data(), Y_f32.data(), B, M, D, cfg, &stats);
                    g_sink_f64 += static_cast<double>(Y_f32[0]) + (ok ? 1.0 : 0.0);
                });
            }

            std::string best = "Scalar";
            double best_us = scalar_us;
            if (neon_us > 0.0 && neon_us < best_us) { best_us = neon_us; best = "NEON"; }
            if (accel_us > 0.0 && accel_us < best_us) { best_us = accel_us; best = "Accel AMX"; }
            if (metal_us > 0.0 && metal_us < best_us) { best_us = metal_us; best = "Metal f32"; }

            std::cout << std::left << std::setw(8) << B
                      << std::right << std::fixed << std::setprecision(2)
                      << std::setw(14) << scalar_us
                      << std::setw(14) << neon_us
                      << std::setw(16) << accel_us;
            if (metal_us >= 0.0) {
                std::cout << std::setw(16) << metal_us;
            } else {
                std::cout << std::setw(16) << "N/A";
            }
            std::cout << std::setprecision(2) << std::setw(13) << (scalar_us / accel_us) << "x"
                      << std::setw(14) << best << "\n";
        }
    }

    // Kernel 2: cdist_count_le (ExactStorm) W=4096, D=64, B in {1, 16, 64, 256, 1024}
    {
        constexpr std::size_t W = 4096;
        constexpr std::size_t D = 64;
        const std::vector<std::size_t> Bs = {1, 16, 64, 256, 1024};
        const std::size_t max_B = Bs.back();
        const double radius_sq = static_cast<double>(D) * 2.0;

        const auto win_f64 = make_gaussian_matrix(W, D, 301);
        const auto qry_f64 = make_gaussian_matrix(max_B, D, 302);
        std::vector<std::uint32_t> counts(max_B, 0);

        std::vector<float> win_f32(win_f64.size());
        std::vector<float> qry_f32(qry_f64.size());
        for (std::size_t i = 0; i < win_f64.size(); ++i) win_f32[i] = static_cast<float>(win_f64[i]);
        for (std::size_t i = 0; i < qry_f64.size(); ++i) qry_f32[i] = static_cast<float>(qry_f64[i]);

        std::cout << "\n--- Kernel 2: cdist_count_le (ExactStorm, W=4096, D=64) ---\n";
        std::cout << std::left << std::setw(8) << "Batch B"
                  << std::right << std::setw(14) << "Scalar (us)"
                  << std::setw(14) << "NEON (us)"
                  << std::setw(16) << "Accel AMX (us)"
                  << std::setw(16) << "Metal f32 (us)"
                  << std::setw(14) << "AMX vs Scal"
                  << std::setw(14) << "Best" << "\n";
        std::cout << std::string(96, '-') << "\n";

        for (std::size_t B : Bs) {
            const std::size_t iters = (B <= 16) ? 21 : (B <= 256 ? 9 : 5);
            const std::size_t warm = (B <= 64) ? 3 : 1;

            double scalar_us = 0.0;
            {
                sad::ScopedSimdMode guard(sad::SimdMode::Scalar);
                scalar_us = bench_median_us(warm, iters, [&]() {
                    sad::batch_cdist_count_le_f64(win_f64.data(), W, qry_f64.data(), B, D, radius_sq, counts.data());
                    g_sink_u64 += counts[0];
                });
            }

            double neon_us = 0.0;
            if (sad::is_simd_mode_supported(sad::SimdMode::Neon)) {
                sad::ScopedSimdMode guard(sad::SimdMode::Neon);
                neon_us = bench_median_us(warm, iters, [&]() {
                    sad::batch_cdist_count_le_f64(win_f64.data(), W, qry_f64.data(), B, D, radius_sq, counts.data());
                    g_sink_u64 += counts[0];
                });
            }

            double accel_us = 0.0;
            if (sad::is_simd_mode_supported(sad::SimdMode::Accelerate)) {
                sad::ScopedSimdMode guard(sad::SimdMode::Accelerate);
                accel_us = bench_median_us(warm, iters, [&]() {
                    sad::batch_cdist_count_le_f64(win_f64.data(), W, qry_f64.data(), B, D, radius_sq, counts.data());
                    g_sink_u64 += counts[0];
                });
            }

            double metal_us = -1.0;
            if (has_metal) {
                sad::MetalConfig cfg{};
                cfg.scrub_buffers = true;
                cfg.allow_cpu_fallback = false;
                sad::MetalExecStats stats{};
                metal_us = bench_median_us(2, (B <= 64) ? 11 : 7, [&]() {
                    bool ok = sad::metal_cdist_count_le_f32(
                        win_f32.data(), W, qry_f32.data(), B, D,
                        static_cast<float>(radius_sq), counts.data(), cfg, &stats);
                    g_sink_u64 += counts[0] + (ok ? 1ULL : 0ULL);
                });
            }

            std::string best = "Scalar";
            double best_us = scalar_us;
            if (neon_us > 0.0 && neon_us < best_us) { best_us = neon_us; best = "NEON"; }
            if (accel_us > 0.0 && accel_us < best_us) { best_us = accel_us; best = "Accel AMX"; }
            if (metal_us > 0.0 && metal_us < best_us) { best_us = metal_us; best = "Metal f32"; }

            std::cout << std::left << std::setw(8) << B
                      << std::right << std::fixed << std::setprecision(2)
                      << std::setw(14) << scalar_us
                      << std::setw(14) << neon_us
                      << std::setw(16) << accel_us;
            if (metal_us >= 0.0) {
                std::cout << std::setw(16) << metal_us;
            } else {
                std::cout << std::setw(16) << "N/A";
            }
            std::cout << std::setprecision(2) << std::setw(13) << (scalar_us / accel_us) << "x"
                      << std::setw(14) << best << "\n";
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_s1 = false;
    bool do_s4 = false;
    bool do_s5 = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--slice1") {
            do_s1 = true;
        } else if (arg == "--slice4") {
            do_s4 = true;
        } else if (arg == "--slice5") {
            do_s5 = true;
        } else if (arg == "--all") {
            do_s1 = do_s4 = do_s5 = true;
        } else {
            std::cerr << "Usage: bench_native [--slice1] [--slice4] [--slice5] [--all]\n";
            return 2;
        }
    }

    if (!do_s1 && !do_s4 && !do_s5) {
        do_s1 = do_s4 = do_s5 = true;
    }

    if (do_s1) run_slice1();
    if (do_s4) run_slice4();
    if (do_s5) run_slice5();

    return 0;
}
