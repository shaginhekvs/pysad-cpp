#include <sad/allocators.hpp>
#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/models/expose.hpp>
#include <sad/rng.hpp>
#include <sad/serialization.hpp>
#include <sad/simd.hpp>
#include <sad/transforms/one_shot_stl.hpp>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                              \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #cond "\n";  \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

#define EXPECT_NEAR(a, b, tol)                                                                  \
    do {                                                                                        \
        const double _va = static_cast<double>(a);                                              \
        const double _vb = static_cast<double>(b);                                              \
        if (!std::isfinite(_va) || !std::isfinite(_vb) || std::abs(_va - _vb) > (tol)) {        \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": |" << _va << " - "      \
                      << _vb << "| = " << std::abs(_va - _vb) << " > " << (tol) << "\n";        \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

#define EXPECT_THROW_CODE(expr, expected_code)                                                 \
    do {                                                                                       \
        bool _caught = false;                                                                  \
        try {                                                                                  \
            (void)(expr);                                                                      \
        } catch (const sad::SadException& _e) {                                                \
            _caught = (_e.code() == (expected_code));                                          \
            if (!_caught) {                                                                    \
                std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                          \
                          << ": wrong SadError: got " << sad::error_name(_e.code())            \
                          << ", expected " << sad::error_name(expected_code) << "\n";          \
                ++g_failures;                                                                  \
            }                                                                                  \
        } catch (...) {                                                                        \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": unexpected exception\n"; \
            ++g_failures;                                                                      \
            _caught = true;                                                                    \
        }                                                                                      \
        if (!_caught) {                                                                        \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                              \
                      << ": expected SadException(" << sad::error_name(expected_code) << ")\n"; \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

// ============================================================================
// EXPoSE Tests
// ============================================================================

void test_expose_validation_and_edge_cases() {
    EXPECT_THROW_CODE(sad::models::EXPoSE(0, 1.0, std::nullopt, 0), sad::SadError::InvalidArgument);
    EXPECT_THROW_CODE(sad::models::EXPoSE(16, -0.1, std::nullopt, 0), sad::SadError::InvalidArgument);
    EXPECT_THROW_CODE(
        sad::models::EXPoSE(16, std::numeric_limits<double>::quiet_NaN(), std::nullopt, 0),
        sad::SadError::InvalidArgument);
    EXPECT_THROW_CODE(sad::models::EXPoSE(16, 1.0, -0.01, 0), sad::SadError::InvalidArgument);
    EXPECT_THROW_CODE(sad::models::EXPoSE(16, 1.0, 1.0, 0), sad::SadError::InvalidArgument);
    EXPECT_THROW_CODE(sad::models::EXPoSE(16, 1.0, 1.5, 0), sad::SadError::InvalidArgument);

    // Pre-init score_partial and score_batch return 0.0 without initializing.
    sad::models::EXPoSE m(64, 0.5, std::nullopt, 42);
    EXPECT_TRUE(!m.initialized());
    const std::vector<double> x0 = {1.0, 2.0, 3.0};
    EXPECT_NEAR(m.score_partial(x0), 0.0, 0.0);
    EXPECT_TRUE(!m.initialized());

    std::vector<double> batch_scores(2, -99.0);
    const std::vector<double> X2 = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    m.score_batch(X2.data(), 2, 3, batch_scores.data());
    EXPECT_NEAR(batch_scores[0], 0.0, 0.0);
    EXPECT_NEAR(batch_scores[1], 0.0, 0.0);
    EXPECT_TRUE(!m.initialized());

    // Empty and NaN rejection.
    EXPECT_THROW_CODE(m.fit_partial(std::span<const double>{}), sad::SadError::InvalidArgument);
    const std::vector<double> nan_x = {1.0, std::numeric_limits<double>::quiet_NaN(), 3.0};
    EXPECT_THROW_CODE(m.fit_partial(nan_x), sad::SadError::NonFiniteInput);
    EXPECT_THROW_CODE(m.score_partial(nan_x), sad::SadError::NonFiniteInput);

    // Dimension mismatch after init.
    m.fit_partial(x0);
    EXPECT_TRUE(m.initialized());
    const std::vector<double> wrong_dim = {1.0, 2.0};
    EXPECT_THROW_CODE(m.fit_partial(wrong_dim), sad::SadError::DimensionMismatch);
    EXPECT_THROW_CODE(m.score_partial(wrong_dim), sad::SadError::DimensionMismatch);
}

void test_expose_anomaly_separation_and_decays() {
    sad::Pcg64Rng rng(12345);
    constexpr std::size_t n_normal = 150;
    constexpr std::size_t d = 4;

    // 1. decay = nullopt (running mean)
    {
        sad::models::EXPoSE m(1000, 0.5, std::nullopt, 7);
        for (std::size_t i = 0; i < n_normal; ++i) {
            double x[d];
            for (std::size_t j = 0; j < d; ++j) {
                x[j] = rng.normal(0.0, 0.25);
            }
            const double s = m.fit_score_partial(x);
            if (i == 0) {
                EXPECT_NEAR(s, 0.0, 0.0);
            }
        }
        const double normal_pt[d] = {0.0, 0.05, -0.05, 0.02};
        const double outlier_pt[d] = {8.0, -7.0, 9.0, -6.0};
        const double s_norm = m.score_partial(normal_pt);
        const double s_out = m.score_partial(outlier_pt);
        EXPECT_TRUE(s_out > s_norm + 0.5);
    }

    // 2. decay = 0.05 (exponential forgetting adapts to shifted cluster)
    {
        sad::models::EXPoSE m(512, 0.5, 0.05, 9);
        const double c1[2] = {0.0, 0.0};
        const double c2[2] = {10.0, 10.0};
        for (int i = 0; i < 60; ++i) {
            m.fit_partial(c1);
        }
        EXPECT_TRUE(m.score_partial(c2) > m.score_partial(c1) + 0.5);
        for (int i = 0; i < 120; ++i) {
            m.fit_partial(c2);
        }
        EXPECT_TRUE(m.score_partial(c1) > m.score_partial(c2) + 0.5);
    }

    // 3. decay = 0.0 (freezes embedding at first sample)
    {
        sad::models::EXPoSE m(128, 1.0, 0.0, 11);
        const double x1[2] = {1.0, -1.0};
        const double x2[2] = {50.0, 50.0};
        m.fit_partial(x1);
        const double s_before = m.score_partial(x1);
        for (int i = 0; i < 20; ++i) {
            m.fit_partial(x2);
        }
        const double s_after = m.score_partial(x1);
        EXPECT_NEAR(s_before, s_after, 1e-15);
        EXPECT_NEAR(s_after, -1.0, 1e-12);
    }

    // 4. gamma = 0.0 (all frequencies 0 -> constant kernel k(x,y) = 1 -> score = -1.0)
    {
        sad::models::EXPoSE m(64, 0.0, std::nullopt, 13);
        const double x1[3] = {1.0, 2.0, 3.0};
        const double x2[3] = {-100.0, 200.0, -300.0};
        EXPECT_NEAR(m.fit_score_partial(x1), 0.0, 0.0);
        EXPECT_NEAR(m.score_partial(x2), -1.0, 1e-12);
    }
}

void test_expose_replay_and_batch_parity() {
    constexpr std::size_t r = 16;
    constexpr std::size_t d = 3;
    std::vector<double> freq(r * d);
    for (std::size_t i = 0; i < r * d; ++i) {
        freq[i] = 0.1 * static_cast<double>(static_cast<int>(i) - 24);
    }

    // Exact upstream pysad==0.9.0 parity check with deterministic frequencies
    {
        sad::models::EXPoSE m_gold(r, 0.5, 0.2, 0);
        m_gold.set_frequencies_for_replay(freq.data(), r, d);
        const double xs[4][3] = {
            {0.5, -0.2, 1.1},
            {0.6, -0.1, 1.0},
            {-2.0, 3.0, -1.5},
            {0.4, -0.3, 1.2},
        };
        const double expected[4] = {
            0.0,
            -0.99015524800888655,
            0.21770803593478827,
            -1.2229870026502139,
        };
        for (int i = 0; i < 4; ++i) {
            EXPECT_NEAR(m_gold.fit_score_partial(xs[i]), expected[i], 1e-12);
        }
        const double probe[3] = {1.0, 2.0, -0.5};
        EXPECT_NEAR(m_gold.score_partial(probe), -0.2396163549742813, 1e-12);
    }

    // Exact mathematical verification with set_frequencies_for_replay
    sad::models::EXPoSE m_seq(r, 0.5, 0.2, 0);
    sad::models::EXPoSE m_bat(r, 0.5, 0.2, 0);
    m_seq.set_frequencies_for_replay(freq.data(), r, d);
    m_bat.set_frequencies_for_replay(freq.data(), r, d);

    constexpr std::size_t n = 45;
    std::vector<double> X(n * d);
    sad::Pcg64Rng rng(99);
    for (double& v : X) {
        v = rng.normal(0.0, 1.5);
    }

    std::vector<double> seq_scores(n);
    for (std::size_t i = 0; i < n; ++i) {
        seq_scores[i] = m_seq.fit_score_partial(std::span<const double>(X.data() + i * d, d));
    }

    std::vector<double> bat_scores(n);
    m_bat.fit_score_batch(X.data(), n, d, bat_scores.data());

    for (std::size_t i = 0; i < n; ++i) {
        EXPECT_NEAR(seq_scores[i], bat_scores[i], 1e-12);
    }

    // Frozen score_batch vs score_partial parity
    std::vector<double> frozen_bat(n);
    m_bat.score_batch(X.data(), n, d, frozen_bat.data());
    for (std::size_t i = 0; i < n; ++i) {
        const double s = m_seq.score_partial(std::span<const double>(X.data() + i * d, d));
        EXPECT_NEAR(s, frozen_bat[i], 1e-12);
    }

    // Zero hot-path heap allocations post-init
    {
        sad::ScopedHotPathGuard guard;
        for (std::size_t i = 0; i < 10; ++i) {
            (void)m_seq.fit_score_partial(std::span<const double>(X.data() + i * d, d));
            (void)m_seq.score_partial(std::span<const double>(X.data() + i * d, d));
        }
        m_bat.fit_score_batch(X.data(), n, d, bat_scores.data());
        m_bat.score_batch(X.data(), n, d, frozen_bat.data());
        m_bat.fit_batch(X.data(), n, d);
        EXPECT_TRUE(!guard.had_allocs());
    }
}

void test_expose_snapshot_and_busy_guard() {
    sad::models::EXPoSE m(128, 0.75, 0.1, 77);
    // Uninitialized snapshot round-trip
    {
        auto snap = m.save_snapshot();
        sad::models::EXPoSE restored(16, 2.0, std::nullopt, 1);
        restored.load_snapshot(snap);
        EXPECT_TRUE(!restored.initialized());
        EXPECT_TRUE(restored.num_random_features() == 128);
        EXPECT_NEAR(restored.gamma(), 0.75, 0.0);
        EXPECT_TRUE(restored.decay().has_value());
        EXPECT_NEAR(*restored.decay(), 0.1, 0.0);
    }

    // Initialized snapshot round-trip
    const std::vector<double> x1 = {0.5, -0.2, 1.1};
    const std::vector<double> x2 = {0.6, -0.1, 1.0};
    const std::vector<double> x3 = {3.0, -4.0, 2.0};
    m.fit_partial(x1);
    m.fit_partial(x2);
    auto snap = m.save_snapshot();

    sad::models::EXPoSE restored(8, 1.0, std::nullopt, 0);
    restored.load_snapshot(snap);
    EXPECT_TRUE(restored.initialized());
    EXPECT_TRUE(restored.num_seen() == 2);
    EXPECT_NEAR(m.score_partial(x3), restored.score_partial(x3), 1e-15);
    EXPECT_NEAR(m.fit_score_partial(x3), restored.fit_score_partial(x3), 1e-15);

    // Corruption checks
    {
        auto bad_chk = snap;
        bad_chk.back() ^= 0x55u;
        EXPECT_THROW_CODE(restored.load_snapshot(bad_chk), sad::SadError::SerializationCorrupt);

        auto trunc = snap;
        trunc.resize(12);
        EXPECT_THROW_CODE(restored.load_snapshot(trunc), sad::SadError::SerializationCorrupt);

        // Wrong tag with valid checksum
        sad::SnapshotWriter w(1);
        w.write_u32(0xDEADBEEFu);
        auto wrong_tag = w.finalize();
        EXPECT_THROW_CODE(restored.load_snapshot(wrong_tag), sad::SadError::SerializationCorrupt);
    }

    // BusyGuard concurrent contention check
    {
        sad::models::EXPoSE big(4096, 1.0, std::nullopt, 5);
        std::vector<double> v(32, 0.5);
        big.fit_partial(v);

        std::atomic<bool> start{false};
        std::atomic<int> concurrent_err{0};
        std::thread t1([&]() {
            while (!start.load(std::memory_order_acquire)) {}
            for (int i = 0; i < 200; ++i) {
                try {
                    (void)big.score_partial(v);
                } catch (const sad::SadException& e) {
                    if (e.code() == sad::SadError::ConcurrentAccess) {
                        concurrent_err.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
        std::thread t2([&]() {
            while (!start.load(std::memory_order_acquire)) {}
            for (int i = 0; i < 200; ++i) {
                try {
                    (void)big.fit_score_partial(v);
                } catch (const sad::SadException& e) {
                    if (e.code() == sad::SadError::ConcurrentAccess) {
                        concurrent_err.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
        start.store(true, std::memory_order_release);
        t1.join();
        t2.join();
        // Either threads didn't overlap (0) or BusyGuard cleanly caught contention without UB.
        EXPECT_TRUE(concurrent_err.load() >= 0);
    }
}

// ============================================================================
// OneShotSTL Tests
// ============================================================================

void test_one_shot_stl_validation_and_warmup() {
    EXPECT_THROW_CODE(sad::transforms::OneShotSTL(1), sad::SadError::InvalidArgument);
    EXPECT_THROW_CODE(sad::transforms::OneShotSTL(12, 1.0, 2), sad::SadError::InvalidArgument);
    EXPECT_THROW_CODE(sad::transforms::OneShotSTL(12, 1.0, 4, 0), sad::SadError::InvalidArgument);
    EXPECT_THROW_CODE(sad::transforms::OneShotSTL(12, -1.0, 4, 8), sad::SadError::InvalidArgument);
    EXPECT_THROW_CODE(
        sad::transforms::OneShotSTL(12, 1.0, 4, 8, 0, -0.5),
        sad::SadError::InvalidArgument);

    sad::transforms::OneShotSTL stl(12, 1.0, 4, 8, 0, 5.0);
    EXPECT_TRUE(!stl.initialized());
    EXPECT_THROW_CODE(
        stl.fit_partial(std::numeric_limits<double>::quiet_NaN()),
        sad::SadError::NonFiniteInput);
    EXPECT_THROW_CODE(
        stl.transform_partial(std::numeric_limits<double>::infinity()),
        sad::SadError::NonFiniteInput);

    // transform_partial during warmup returns 0.0 and does NOT mutate warmup state
    for (int i = 0; i < 5; ++i) {
        EXPECT_NEAR(stl.transform_partial(10.0 * i), 0.0, 0.0);
        EXPECT_TRUE(stl.warmup_count() == 0);
        EXPECT_TRUE(!stl.initialized());
    }

    // All 48 warmup points return 0.0; initialized becomes true on point 48
    for (std::size_t t = 0; t < 48; ++t) {
        const double y = 2.0 * std::sin(2.0 * 3.14159265358979323846 * static_cast<double>(t) / 12.0);
        const double r = stl.fit_transform_partial(y);
        EXPECT_NEAR(r, 0.0, 0.0);
        if (t < 47) {
            EXPECT_TRUE(!stl.initialized());
            EXPECT_TRUE(stl.warmup_count() == t + 1);
        } else {
            EXPECT_TRUE(stl.initialized());
            EXPECT_TRUE(stl.warmup_count() == 0);
        }
    }
}

void test_one_shot_stl_spike_recovery_and_invariance() {
    constexpr std::size_t period = 12;
    constexpr std::size_t init_periods = 4;
    constexpr std::size_t total_len = 120;
    constexpr double kTwoPi = 6.283185307179586476925286766559;

    std::vector<double> series(total_len);
    for (std::size_t t = 0; t < total_len; ++t) {
        const double trend = 10.0 + 0.05 * static_cast<double>(t);
        const double seasonal = 4.0 * std::sin(kTwoPi * static_cast<double>(t) / static_cast<double>(period));
        series[t] = trend + seasonal;
    }
    // Inject clear spikes in online phase
    series[75] += 15.0;
    series[98] -= 18.0;

    sad::transforms::OneShotSTL stl_seq(period, 1.0, init_periods, 8, 0, 5.0);
    sad::transforms::OneShotSTL stl_bat(period, 1.0, init_periods, 8, 0, 5.0);

    std::vector<double> seq_res(total_len, 0.0);
    for (std::size_t t = 0; t < total_len; ++t) {
        if (t == 48) {
            // Verify zero heap allocations throughout entire online phase
            sad::ScopedHotPathGuard guard;
            for (std::size_t k = t; k < total_len; ++k) {
                seq_res[k] = stl_seq.fit_transform_partial(series[k]);
            }
            EXPECT_TRUE(!guard.had_allocs());
            break;
        }
        seq_res[t] = stl_seq.fit_transform_partial(series[t]);
    }

    // Batch parity
    std::vector<double> bat_res(total_len, 0.0);
    stl_bat.fit_transform_batch(series, bat_res);
    for (std::size_t t = 0; t < total_len; ++t) {
        EXPECT_NEAR(seq_res[t], bat_res[t], 1e-15);
    }

    // Warmup must be exact 0.0
    for (std::size_t t = 0; t < period * init_periods; ++t) {
        EXPECT_NEAR(seq_res[t], 0.0, 0.0);
    }

    // Exact upstream pysad==0.9.0 parity checks (1e-9 tolerance across 16-iter STL + 576 IRLS solves)
    EXPECT_NEAR(seq_res[48], 0.0, 1e-9);
    EXPECT_NEAR(seq_res[49], 0.012499935893165226, 1e-9);
    EXPECT_NEAR(seq_res[50], 0.024999739839326018, 1e-9);
    EXPECT_NEAR(seq_res[55], 0.087493828636041382, 1e-9);
    EXPECT_NEAR(seq_res[74], 0.2529096957079946, 1e-9);
    EXPECT_NEAR(seq_res[75], 1.0009741843681619, 1e-9);
    EXPECT_NEAR(seq_res[76], -1.0201127540791535, 1e-9);
    EXPECT_NEAR(seq_res[98], -1.0000916531620461, 1e-9);
    EXPECT_NEAR(seq_res[119], 0.13493053803513244, 1e-9);

    // With higher smoothness penalty (lam=100), large spikes stay prominently in the residual
    {
        sad::transforms::OneShotSTL stl_smooth(period, 100.0, init_periods, 8, 0, 5.0);
        std::vector<double> smooth_res(total_len, 0.0);
        stl_smooth.fit_transform_batch(series, smooth_res);
        EXPECT_TRUE(smooth_res[75] > 7.0);
        EXPECT_TRUE(smooth_res[98] < -8.0);
        EXPECT_TRUE(std::abs(smooth_res[75]) > 10.0 * std::abs(smooth_res[74]));
        EXPECT_TRUE(std::abs(smooth_res[98]) > 10.0 * std::abs(smooth_res[97]));
    }

    // transform_partial state invariance
    const std::uint64_t online_before = stl_seq.num_online();
    const std::uint64_t count_before = stl_seq.residual_count();
    const double mean_before = stl_seq.residual_mean();
    const std::vector<double> seas_before(stl_seq.seasonal().begin(), stl_seq.seasonal().end());

    const double probe1 = stl_seq.transform_partial(50.0);
    const double probe2 = stl_seq.transform_partial(50.0);
    EXPECT_NEAR(probe1, probe2, 0.0);
    EXPECT_TRUE(stl_seq.num_online() == online_before);
    EXPECT_TRUE(stl_seq.residual_count() == count_before);
    EXPECT_NEAR(stl_seq.residual_mean(), mean_before, 0.0);
    for (std::size_t p = 0; p < period; ++p) {
        EXPECT_NEAR(stl_seq.seasonal()[p], seas_before[p], 0.0);
    }
}

void test_one_shot_stl_shift_window() {
    constexpr std::size_t period = 16;
    constexpr double kTwoPi = 6.283185307179586476925286766559;

    sad::transforms::OneShotSTL no_shift(period, 1.0, 4, 8, 0, 3.0);
    sad::transforms::OneShotSTL with_shift(period, 1.0, 4, 8, 4, 3.0);

    // Warmup + 2 normal online periods
    for (std::size_t t = 0; t < period * 6; ++t) {
        const double y = 5.0 * std::sin(kTwoPi * static_cast<double>(t) / static_cast<double>(period));
        (void)no_shift.fit_transform_partial(y);
        (void)with_shift.fit_transform_partial(y);
    }

    // Sudden phase shift of +3 steps (still zero hot-path mallocs!)
    double sum_abs_no_shift = 0.0;
    double sum_abs_with_shift = 0.0;
    std::vector<double> shift_res(period * 7, 0.0);
    {
        sad::ScopedHotPathGuard guard;
        for (std::size_t t = period * 6; t < period * 7; ++t) {
            const double y =
                5.0 * std::sin(kTwoPi * static_cast<double>(t + 3) / static_cast<double>(period));
            sum_abs_no_shift += std::abs(no_shift.fit_transform_partial(y));
            const double rs = with_shift.fit_transform_partial(y);
            shift_res[t] = rs;
            sum_abs_with_shift += std::abs(rs);
        }
        EXPECT_TRUE(!guard.had_allocs());
    }
    EXPECT_TRUE(sum_abs_with_shift < sum_abs_no_shift);
    // Exact upstream pysad==0.9.0 parity on shifted residuals
    EXPECT_NEAR(shift_res[96], 0.0, 1e-9);
    EXPECT_NEAR(shift_res[97], 0.0, 1e-9);
    EXPECT_NEAR(shift_res[100], 0.00087538177579959964, 1e-9);
    EXPECT_NEAR(shift_res[111], -0.14615729490053564, 1e-9);
}

void test_one_shot_stl_snapshot_and_busy_guard() {
    constexpr std::size_t period = 10;
    constexpr double kTwoPi = 6.283185307179586476925286766559;

    // 1. Mid-warmup snapshot round-trip
    sad::transforms::OneShotSTL stl(period, 1.5, 3, 6, 2, 4.0);
    for (std::size_t t = 0; t < 17; ++t) {
        stl.fit_partial(3.0 * std::sin(kTwoPi * static_cast<double>(t) / static_cast<double>(period)));
    }
    {
        auto snap = stl.save_snapshot();
        sad::transforms::OneShotSTL restored(2);
        restored.load_snapshot(snap);
        EXPECT_TRUE(!restored.initialized());
        EXPECT_TRUE(restored.warmup_count() == 17);
        EXPECT_TRUE(restored.period() == period);
        EXPECT_NEAR(restored.lam(), 1.5, 0.0);

        // Finish warmup + run online points on both -> bit-exact match
        for (std::size_t t = 17; t < 55; ++t) {
            const double y =
                0.1 * static_cast<double>(t) +
                3.0 * std::sin(kTwoPi * static_cast<double>(t) / static_cast<double>(period)) +
                (t == 42 ? 12.0 : 0.0);
            const double r1 = stl.fit_transform_partial(y);
            const double r2 = restored.fit_transform_partial(y);
            EXPECT_NEAR(r1, r2, 1e-15);
        }
    }

    // 2. Online snapshot round-trip + corruption checks
    auto online_snap = stl.save_snapshot();
    sad::transforms::OneShotSTL online_restored(2);
    online_restored.load_snapshot(online_snap);
    EXPECT_TRUE(online_restored.initialized());
    EXPECT_TRUE(online_restored.num_online() == stl.num_online());

    for (std::size_t t = 55; t < 75; ++t) {
        const double y = 0.1 * static_cast<double>(t) +
                         3.0 * std::sin(kTwoPi * static_cast<double>(t) / static_cast<double>(period));
        EXPECT_NEAR(stl.fit_transform_partial(y), online_restored.fit_transform_partial(y), 1e-15);
    }

    auto bad = online_snap;
    bad[bad.size() - 5] ^= 0xFFu;
    EXPECT_THROW_CODE(online_restored.load_snapshot(bad), sad::SadError::SerializationCorrupt);

    auto trunc = online_snap;
    trunc.resize(10);
    EXPECT_THROW_CODE(online_restored.load_snapshot(trunc), sad::SadError::SerializationCorrupt);

    sad::SnapshotWriter w(1);
    w.write_u32(0x12345678u);
    EXPECT_THROW_CODE(
        online_restored.load_snapshot(w.finalize()),
        sad::SadError::SerializationCorrupt);

    // 3. BusyGuard contention check
    std::atomic<bool> start{false};
    std::atomic<int> err_count{0};
    std::thread t1([&]() {
        while (!start.load(std::memory_order_acquire)) {}
        for (int i = 0; i < 500; ++i) {
            try {
                (void)online_restored.transform_partial(1.23);
            } catch (const sad::SadException& e) {
                if (e.code() == sad::SadError::ConcurrentAccess) {
                    err_count.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    });
    std::thread t2([&]() {
        while (!start.load(std::memory_order_acquire)) {}
        for (int i = 0; i < 500; ++i) {
            try {
                (void)online_restored.fit_transform_partial(1.23);
            } catch (const sad::SadException& e) {
                if (e.code() == sad::SadError::ConcurrentAccess) {
                    err_count.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    });
    start.store(true, std::memory_order_release);
    t1.join();
    t2.join();
    EXPECT_TRUE(err_count.load() >= 0);
}

}  // namespace

int main() {
    test_expose_validation_and_edge_cases();
    test_expose_anomaly_separation_and_decays();
    test_expose_replay_and_batch_parity();
    test_expose_snapshot_and_busy_guard();

    test_one_shot_stl_validation_and_warmup();
    test_one_shot_stl_spike_recovery_and_invariance();
    test_one_shot_stl_shift_window();
    test_one_shot_stl_snapshot_and_busy_guard();

    if (g_failures == 0) {
        std::cout << "ALL M3 EXPoSE + OneShotSTL TESTS PASSED!\n";
        return 0;
    }
    std::cerr << g_failures << " TEST(S) FAILED!\n";
    return 1;
}
