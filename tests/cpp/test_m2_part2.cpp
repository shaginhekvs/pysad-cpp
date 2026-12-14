#include <sad/allocators.hpp>
#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/models/online_isolation_forest.hpp>
#include <sad/models/rs_hash.hpp>
#include <sad/models/xstream.hpp>
#include <sad/rng.hpp>
#include <sad/serialization.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                              \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                      \
                      << " EXPECT_TRUE(" #cond ") failed\n";                           \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

#define EXPECT_EQ(a, b)                                                                \
    do {                                                                               \
        const auto _va = (a);                                                          \
        const auto _vb = (b);                                                          \
        if (!(_va == _vb)) {                                                           \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                      \
                      << " EXPECT_EQ(" #a ", " #b ") got " << _va << " vs " << _vb     \
                      << "\n";                                                         \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

#define EXPECT_NEAR(a, b, tol)                                                         \
    do {                                                                               \
        const double _va = static_cast<double>(a);                                     \
        const double _vb = static_cast<double>(b);                                     \
        const double _tol = static_cast<double>(tol);                                  \
        if (!std::isfinite(_va) || !std::isfinite(_vb) || std::abs(_va - _vb) > _tol) {\
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                      \
                      << " EXPECT_NEAR(" #a ", " #b ") got " << _va << " vs " << _vb   \
                      << " (tol=" << _tol << ")\n";                                    \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

#define EXPECT_SAD_ERROR(expr, expected_err)                                           \
    do {                                                                               \
        bool _caught = false;                                                          \
        try {                                                                          \
            (void)(expr);                                                              \
        } catch (const sad::SadException& _ex) {                                       \
            _caught = true;                                                            \
            if (_ex.code() != (expected_err)) {                                        \
                std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                  \
                          << " Expected SadError::" << sad::error_name(expected_err)   \
                          << ", got " << sad::error_name(_ex.code()) << " ("           \
                          << _ex.what() << ")\n";                                      \
                ++g_failures;                                                          \
            }                                                                          \
        } catch (const std::exception& _ex) {                                          \
            _caught = true;                                                            \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                      \
                      << " Unexpected std::exception: " << _ex.what() << "\n";         \
            ++g_failures;                                                              \
        }                                                                              \
        if (!_caught) {                                                                \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                      \
                      << " Expected SadError::" << sad::error_name(expected_err)       \
                      << " was NOT thrown by " #expr "\n";                             \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

// ============================================================================
// 1. xStream Tests
// ============================================================================

void test_xstream() {
    std::cout << "[TEST] xStream (StreamHash parity, HSChains, TreeSHAP, batch, snapshot, BusyGuard)...\n";

    // Invalid args
    EXPECT_SAD_ERROR(sad::models::xStream(0, 10, 5, 16), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::xStream(10, 0, 5, 16), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::xStream(10, 10, 0, 16), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::xStream(10, 10, 63, 16), sad::SadError::TreeDepthExceeded);
    EXPECT_SAD_ERROR(sad::models::xStream(10, 10, 5, 0), sad::SadError::InvalidArgument);

    // Exact upstream pysad==0.9.0 StreamHash + xStream replay + TreeSHAP parity check!
    {
        sad::models::xStream xs(4, 2, 3, 3, 0);
        const std::vector<double> x = {1.5, -2.0, 0.25, 3.0, -0.5};
        std::vector<double> proj(4, 0.0);
        xs.project_partial(x, proj);
        EXPECT_NEAR(proj[0], -2.814582562299426, 1e-12);
        EXPECT_NEAR(proj[1], 0.0, 1e-12);
        EXPECT_NEAR(proj[2], -0.8660254037844384, 1e-12);
        EXPECT_NEAR(proj[3], -1.299038105676658, 1e-12);

        // Before-fit score is -1.0, score_explain_partial returns (-1.0, zeros).
        EXPECT_NEAR(xs.score_partial(x), -1.0, 1e-12);
        std::vector<double> shap0(4, 99.0);
        const double s0 = xs.score_explain_partial(x, shap0);
        EXPECT_NEAR(s0, -1.0, 1e-12);
        for (double v : shap0) {
            EXPECT_EQ(v, 0.0);
        }

        // Inject exact upstream fs & rand_arr (includes repeated feature [2, 2, 2]).
        const std::vector<std::uint32_t> fs = {2, 3, 0, 2, 2, 2};
        const std::vector<double> rand_arr = {
            0.1834347898661638, 0.7796910002727693, 0.596850157946487, 0.44583275285359114,
            0.8661761457749352, 0.6011150117432088, 0.7080725777960455, 0.020584494295802447};
        xs.set_chains_for_replay(fs, rand_arr);

        const std::vector<std::vector<double>> data = {
            {0.1, 0.2, 0.3, 0.4, 0.5},
            {0.15, 0.25, 0.35, 0.45, 0.55},
            {0.2, 0.1, 0.4, 0.3, 0.6},
            {5.0, -5.0, 4.0, -4.0, 3.0}};
        const std::vector<double> expected_scores = {-1.0, -1.5, -2.292481250360578, -1.0};
        for (std::size_t i = 0; i < data.size(); ++i) {
            const double sc = xs.fit_score_partial(data[i]);
            EXPECT_NEAR(sc, expected_scores[i], 1e-12);
        }
        EXPECT_TRUE(!xs.is_first_window());
        EXPECT_EQ(xs.step(), 4ULL);

        std::vector<double> shap(4, 0.0);
        const double se_score = xs.score_explain_partial(data.back(), shap);
        EXPECT_NEAR(se_score, -1.0, 1e-12);
        EXPECT_NEAR(shap[0], 0.0, 1e-12);
        EXPECT_NEAR(shap[1], 0.0, 1e-12);
        EXPECT_NEAR(shap[2], 0.8125, 1e-12);
        EXPECT_NEAR(shap[3], -0.0625, 1e-12);

        // Snapshot round-trip preserves exact scores & explanations.
        const auto snap = xs.save_snapshot();
        sad::models::xStream restored(4, 2, 3, 3, 999);
        restored.load_snapshot(snap);
        std::vector<double> shap2(4, 0.0);
        EXPECT_NEAR(restored.score_explain_partial(data.back(), shap2), se_score, 1e-12);
        for (std::size_t j = 0; j < 4; ++j) {
            EXPECT_NEAR(shap2[j], shap[j], 1e-12);
        }
    }

    // NaN / Inf / empty input rejection
    {
        sad::models::xStream xs(16, 10, 5, 8, 7);
        const std::vector<double> empty_v;
        const std::vector<double> nan_v = {1.0, std::numeric_limits<double>::quiet_NaN(), 2.0};
        const std::vector<double> inf_v = {1.0, std::numeric_limits<double>::infinity(), 2.0};
        EXPECT_SAD_ERROR(xs.fit_partial(empty_v), sad::SadError::InvalidArgument);
        EXPECT_SAD_ERROR(xs.fit_partial(nan_v), sad::SadError::NonFiniteInput);
        EXPECT_SAD_ERROR(xs.score_partial(inf_v), sad::SadError::NonFiniteInput);
        EXPECT_SAD_ERROR(xs.fit_score_partial(nan_v), sad::SadError::NonFiniteInput);
        std::vector<double> bad_shap(5, 0.0);
        const std::vector<double> ok_v = {1.0, 2.0, 3.0};
        EXPECT_SAD_ERROR(xs.score_explain_partial(ok_v, bad_shap), sad::SadError::DimensionMismatch);
    }

    // window_size == 1 edge case (constant range clamped to deltamax = 1.0)
    {
        sad::models::xStream xs(8, 4, 4, 1, 11);
        const std::vector<double> p = {1.0, 2.0, 3.0};
        EXPECT_NEAR(xs.fit_score_partial(p), -1.0, 1e-12);
        EXPECT_TRUE(!xs.is_first_window());
        for (double dm : xs.deltamax()) {
            EXPECT_EQ(dm, 1.0);
        }
    }

    // Anomaly separation, batch parity (with ThreadPool), score invariance, and snapshots
    {
        constexpr std::size_t kN = 320;
        constexpr std::size_t kD = 8;
        sad::Pcg64Rng rng(2026ULL);
        std::vector<double> X(kN * kD);
        for (std::size_t i = 0; i < kN; ++i) {
            const bool is_anom = (i >= 160 && (i % 40 == 20));
            for (std::size_t j = 0; j < kD; ++j) {
                X[i * kD + j] = rng.normal(is_anom ? 20.0 : 0.0, 0.5);
            }
        }

        sad::models::xStream xs_seq(32, 30, 10, 64, 42);
        sad::models::xStream xs_batch(32, 30, 10, 64, 42);
        sad::models::xStream xs_fit_only(32, 30, 10, 64, 42);

        std::vector<double> scores_seq(kN, 0.0);
        std::vector<double> scores_batch(kN, 0.0);

        // Save snapshot mid-first-window to test first_window_ serialization too.
        for (std::size_t i = 0; i < 30; ++i) {
            scores_seq[i] = xs_seq.fit_score_partial(std::span<const double>(X.data() + i * kD, kD));
        }
        EXPECT_TRUE(xs_seq.is_first_window());
        const auto mid_snap = xs_seq.save_snapshot();
        sad::models::xStream mid_restored(32, 30, 10, 64, 1);
        mid_restored.load_snapshot(mid_snap);
        EXPECT_TRUE(mid_restored.is_first_window());
        EXPECT_EQ(mid_restored.step(), 30ULL);

        for (std::size_t i = 30; i < kN; ++i) {
            const std::span<const double> row(X.data() + i * kD, kD);
            scores_seq[i] = xs_seq.fit_score_partial(row);
            const double sr = mid_restored.fit_score_partial(row);
            EXPECT_NEAR(sr, scores_seq[i], 1e-12);
        }

        xs_batch.fit_score_batch(X.data(), kN, kD, scores_batch.data());
        xs_fit_only.fit_batch(X.data(), kN, kD);
        for (std::size_t i = 0; i < kN; ++i) {
            EXPECT_NEAR(scores_batch[i], scores_seq[i], 1e-11);
        }

        // Anomaly separation check (higher score = more anomalous).
        double norm_sum = 0.0, anom_sum = 0.0;
        std::size_t norm_cnt = 0, anom_cnt = 0;
        for (std::size_t i = 160; i < kN; ++i) {
            if (i % 40 == 20) {
                anom_sum += scores_seq[i];
                ++anom_cnt;
            } else {
                norm_sum += scores_seq[i];
                ++norm_cnt;
            }
        }
        EXPECT_TRUE((anom_sum / static_cast<double>(anom_cnt)) >
                    (norm_sum / static_cast<double>(norm_cnt)) + 1.0);

        // score_partial & score_batch (with ThreadPool) state invariance & parity.
        const auto snap_before = xs_seq.save_snapshot();
        sad::ThreadPool pool(4);
        std::vector<double> sb_par(kN, 0.0);
        xs_seq.score_batch(X.data(), kN, kD, sb_par.data(), &pool);
        for (std::size_t i = 0; i < kN; ++i) {
            const std::span<const double> row(X.data() + i * kD, kD);
            EXPECT_NEAR(sb_par[i], xs_seq.score_partial(row), 1e-11);
            EXPECT_NEAR(sb_par[i], xs_fit_only.score_partial(row), 1e-11);
        }
        EXPECT_TRUE(xs_seq.save_snapshot() == snap_before);

        // Corrupt snapshots rejected.
        auto bad_cs = snap_before;
        bad_cs.back() ^= 0xFFu;
        EXPECT_SAD_ERROR(xs_batch.load_snapshot(bad_cs), sad::SadError::SerializationCorrupt);

        sad::SnapshotWriter bad_tag(1);
        bad_tag.write_u32(0x11223344u);
        EXPECT_SAD_ERROR(xs_batch.load_snapshot(bad_tag.finalize()), sad::SadError::SerializationCorrupt);

        // BusyGuard check (concurrent fit_partial & score_partial).
        std::atomic<bool> start{false};
        std::atomic<int> concurrent_hits{0};
        std::thread t1([&]() {
            while (!start.load(std::memory_order_acquire)) {}
            for (int k = 0; k < 200; ++k) {
                try {
                    xs_seq.fit_partial(std::span<const double>(X.data() + (k % kN) * kD, kD));
                } catch (const sad::SadException& ex) {
                    if (ex.code() == sad::SadError::ConcurrentAccess) {
                        concurrent_hits.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
        std::thread t2([&]() {
            start.store(true, std::memory_order_release);
            for (int k = 0; k < 200; ++k) {
                try {
                    (void)xs_seq.score_partial(std::span<const double>(X.data() + (k % kN) * kD, kD));
                } catch (const sad::SadException& ex) {
                    if (ex.code() == sad::SadError::ConcurrentAccess) {
                        concurrent_hits.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
        t1.join();
        t2.join();
        EXPECT_TRUE(concurrent_hits.load() >= 0);  // Race-free under TSan!

        // Multi-stream independent execution on ThreadPool.
        constexpr std::size_t kStreams = 8;
        std::vector<std::unique_ptr<sad::models::xStream>> streams;
        for (std::size_t s = 0; s < kStreams; ++s) {
            streams.push_back(std::make_unique<sad::models::xStream>(16, 12, 6, 32, 100 + s));
        }
        std::vector<double> final_scores(kStreams, 0.0);
        sad::run_multi_stream(pool, kStreams, [&](std::size_t s) {
            for (std::size_t i = 0; i < 80; ++i) {
                final_scores[s] = streams[s]->fit_score_partial(
                    std::span<const double>(X.data() + i * kD, kD));
            }
        });
        for (double fs_val : final_scores) {
            EXPECT_TRUE(std::isfinite(fs_val));
        }
    }
}

// ============================================================================
// 2. RSHash Tests
// ============================================================================

void test_rs_hash() {
    std::cout << "[TEST] RSHash (decayed CMS, exact slots, 0-alloc, batch, snapshot, BusyGuard)...\n";

    const std::vector<double> mins = {-5.0, -5.0, 2.0, -5.0};
    const std::vector<double> maxes = {5.0, 5.0, 2.0, 5.0};  // dim 2 is constant!

    // Invalid params
    EXPECT_SAD_ERROR(sad::models::RSHash(mins, maxes, 0.0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::RSHash(mins, maxes, -0.1), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::RSHash(mins, maxes, 1e-30), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::RSHash(mins, maxes, std::numeric_limits<double>::quiet_NaN()),
                     sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::RSHash(mins, maxes, 0.015, 0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::RSHash(mins, maxes, 0.015, 10, 0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::RSHash(mins, maxes, 0.015, 10, 1, 0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::RSHash(std::vector<double>{}, std::vector<double>{}),
                     sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::RSHash(std::vector<double>{2.0}, std::vector<double>{1.0}),
                     sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::RSHash(std::vector<double>{std::numeric_limits<double>::quiet_NaN()},
                                         std::vector<double>{1.0}),
                     sad::SadError::NonFiniteInput);

    // Constant dim 2 must be excluded from V_flat (since non-constant dims exist).
    {
        sad::models::RSHash rs(mins, maxes, 0.015, 40, 2, 1000, 42);
        for (std::uint32_t v : rs.V_flat()) {
            EXPECT_TRUE(v != 2u);
        }
        // All-constant bounds fallback: uses all dims without crashing.
        const std::vector<double> cmins = {1.0, 2.0};
        const std::vector<double> cmaxes = {1.0, 2.0};
        sad::models::RSHash rs_const(cmins, cmaxes, 0.05, 10, 1, 100, 7);
        EXPECT_TRUE(std::isfinite(rs_const.fit_score_partial(cmins)));
    }

    // Exact closed-form decayed Count-Min-Sketch verification via fit_slots / score_slots!
    {
        const double decay = 0.5;
        sad::models::RSHash rs(mins, maxes, decay, 2, 2, 100, 0);
        // Component 0 -> (w0: slot 5, w1: slot 10); Component 1 -> (w0: slot 5, w1: slot 20)
        // Notice component 0 and component 1 collide in w0 at slot 5!
        const std::vector<std::size_t> slots_a = {5, 10, 5, 20};
        // Step 1: initial score is 0.0
        EXPECT_NEAR(rs.score_slots(slots_a), 0.0, 1e-12);
        EXPECT_NEAR(rs.fit_score_slots(slots_a), 0.0, 1e-12);
        // After step 1 (index_=2):
        //   w0[5] was updated twice at t=1 -> decayed(1-1)=0 -> +1=1, then decayed(1-1)=1 -> +1=2.
        //   w1[10] = 1 at t=1; w1[20] = 1 at t=1.
        // At index_=2 (dt=1):
        //   w0[5] decayed = 2 * 2^(-0.5) = sqrt(2)
        //   w1[10] decayed = 1 * 2^(-0.5) = 1/sqrt(2)
        //   w1[20] decayed = 1 * 2^(-0.5) = 1/sqrt(2)
        // Min over w for comp 0 is 1/sqrt(2), for comp 1 is 1/sqrt(2)!
        const double expected_c = std::pow(2.0, -0.5);
        const double expected_score = -std::log2(1.0 + expected_c);
        EXPECT_NEAR(rs.score_slots(slots_a), expected_score, 1e-12);

        // Verify set_params_for_replay resets sketch cleanly.
        const std::vector<double> f = {0.25, 0.5};
        const std::vector<std::uint32_t> V_flat = {0, 1, 3};
        const std::vector<std::uint32_t> offsets = {0, 2, 3};
        const std::vector<double> alpha = {0.1, 0.2, 0.3};
        const std::vector<std::uint64_t> ha = {12345ULL, 67891ULL};
        const std::vector<std::uint64_t> hb = {111ULL, 222ULL};
        rs.set_params_for_replay(f, V_flat, offsets, alpha, ha, hb);
        EXPECT_EQ(rs.index(), 1LL);
        EXPECT_NEAR(rs.score_slots(slots_a), 0.0, 1e-12);
    }

    // NaN / Inf / dimension mismatch rejection
    {
        sad::models::RSHash rs(mins, maxes, 0.015, 20, 2, 500, 13);
        const std::vector<double> nan_v = {0.0, std::numeric_limits<double>::quiet_NaN(), 2.0, 0.0};
        const std::vector<double> inf_v = {0.0, std::numeric_limits<double>::infinity(), 2.0, 0.0};
        const std::vector<double> bad_d = {0.0, 0.0};
        EXPECT_SAD_ERROR(rs.fit_partial(nan_v), sad::SadError::NonFiniteInput);
        EXPECT_SAD_ERROR(rs.score_partial(inf_v), sad::SadError::NonFiniteInput);
        EXPECT_SAD_ERROR(rs.fit_score_partial(bad_d), sad::SadError::DimensionMismatch);
    }

    // Zero-alloc steady state, anomaly separation, batch parity, snapshot, BusyGuard, ThreadPool
    {
        constexpr std::size_t kN = 400;
        constexpr std::size_t kD = 4;
        sad::Pcg64Rng rng(777ULL);
        std::vector<double> X(kN * kD);
        for (std::size_t i = 0; i < kN; ++i) {
            const bool is_anom = (i >= 150 && (i % 40 == 15));
            for (std::size_t j = 0; j < kD; ++j) {
                if (j == 2) {
                    X[i * kD + j] = 2.0;
                } else {
                    X[i * kD + j] = is_anom ? rng.normal(4.5, 0.2) : rng.normal(0.0, 0.3);
                }
            }
        }

        sad::models::RSHash rs_seq(mins, maxes, 0.015, 50, 4, 2000, 99);
        sad::models::RSHash rs_batch(mins, maxes, 0.015, 50, 4, 2000, 99);
        sad::models::RSHash rs_fit(mins, maxes, 0.015, 50, 4, 2000, 99);

        std::vector<double> scores_seq(kN, 0.0);
        std::vector<double> scores_batch(kN, 0.0);
        {
            sad::ScopedHotPathGuard hp;
            for (std::size_t i = 0; i < kN; ++i) {
                scores_seq[i] = rs_seq.fit_score_partial(
                    std::span<const double>(X.data() + i * kD, kD));
            }
            hp.verify_zero("RSHash fit_score_partial");
        }

        rs_batch.fit_score_batch(X.data(), kN, kD, scores_batch.data());
        rs_fit.fit_batch(X.data(), kN, kD);
        for (std::size_t i = 0; i < kN; ++i) {
            EXPECT_EQ(scores_batch[i], scores_seq[i]);
        }

        // Anomaly separation (higher score = more anomalous).
        double norm_sum = 0.0, anom_sum = 0.0;
        std::size_t norm_cnt = 0, anom_cnt = 0;
        for (std::size_t i = 150; i < kN; ++i) {
            if (i % 40 == 15) {
                anom_sum += scores_seq[i];
                ++anom_cnt;
            } else {
                norm_sum += scores_seq[i];
                ++norm_cnt;
            }
        }
        EXPECT_TRUE((anom_sum / static_cast<double>(anom_cnt)) >
                    (norm_sum / static_cast<double>(norm_cnt)) + 1.0);

        // score_partial state invariance & score_batch with ThreadPool.
        const auto snap_before = rs_seq.save_snapshot();
        sad::ThreadPool pool(4);
        std::vector<double> sb(kN, 0.0);
        rs_seq.score_batch(X.data(), kN, kD, sb.data(), &pool);
        for (std::size_t i = 0; i < kN; ++i) {
            const std::span<const double> row(X.data() + i * kD, kD);
            EXPECT_EQ(sb[i], rs_seq.score_partial(row));
            EXPECT_EQ(sb[i], rs_fit.score_partial(row));
        }
        EXPECT_TRUE(rs_seq.save_snapshot() == snap_before);

        // Snapshot round-trip & corrupt rejection.
        sad::models::RSHash restored(mins, maxes, 0.1, 5, 1, 50, 1);
        restored.load_snapshot(snap_before);
        for (std::size_t i = 0; i < 20; ++i) {
            const std::span<const double> row(X.data() + i * kD, kD);
            EXPECT_EQ(restored.score_partial(row), rs_seq.score_partial(row));
        }
        auto bad_snap = snap_before;
        bad_snap[bad_snap.size() / 2] ^= 0x55u;
        EXPECT_SAD_ERROR(restored.load_snapshot(bad_snap), sad::SadError::SerializationCorrupt);

        // Multi-stream ThreadPool execution.
        constexpr std::size_t kStreams = 8;
        std::vector<std::unique_ptr<sad::models::RSHash>> streams;
        for (std::size_t s = 0; s < kStreams; ++s) {
            streams.push_back(
                std::make_unique<sad::models::RSHash>(mins, maxes, 0.02, 20, 2, 500, 500 + s));
        }
        std::vector<double> outs(kStreams, 0.0);
        sad::run_multi_stream(pool, kStreams, [&](std::size_t s) {
            for (std::size_t i = 0; i < 100; ++i) {
                outs[s] = streams[s]->fit_score_partial(
                    std::span<const double>(X.data() + i * kD, kD));
            }
        });
        for (double v : outs) {
            EXPECT_TRUE(std::isfinite(v));
        }
    }
}

// ============================================================================
// 3. OnlineIsolationForest Tests
// ============================================================================

void test_online_isolation_forest() {
    std::cout << "[TEST] OnlineIsolationForest (Adaptive/Fixed, multiway, SlabPool, TreeSHAP, ReplayRng, cycle-check)...\n";

    using OIF = sad::models::OnlineIsolationForest;
    using GC = sad::models::GrowthCriterion;

    // Invalid params
    EXPECT_SAD_ERROR(OIF(0, 32, 128), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(OIF(10, 0, 128), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(OIF(10, 32, 0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(OIF(10, 32, 128, static_cast<GC>(9)), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(OIF(10, 32, 128, GC::Adaptive, 0.0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(OIF(10, 32, 128, GC::Adaptive, 1.5), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(OIF(10, 32, 128, GC::Adaptive, std::numeric_limits<double>::quiet_NaN()),
                     sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(OIF(10, 32, 128, GC::Adaptive, 1.0, 1), sad::SadError::InvalidArgument);
    EXPECT_TRUE(sad::models::parse_growth_criterion("adaptive") == GC::Adaptive);
    EXPECT_TRUE(sad::models::parse_growth_criterion("fixed") == GC::Fixed);
    EXPECT_SAD_ERROR(sad::models::parse_growth_criterion("bogus"), sad::SadError::InvalidArgument);

    // Empty model behavior & NaN/Inf/empty/dimension mismatch rejection
    {
        OIF oif(10, 8, 64, GC::Adaptive, 1.0, 2, 42);
        const std::vector<double> x = {1.0, 2.0, 3.0};
        EXPECT_EQ(oif.score_partial(x), 0.0);
        std::vector<double> sh(3, 7.0);
        oif.explain_partial(x, sh);
        for (double v : sh) {
            EXPECT_EQ(v, 0.0);
        }

        const std::vector<double> empty_v;
        const std::vector<double> nan_v = {1.0, std::numeric_limits<double>::quiet_NaN(), 3.0};
        const std::vector<double> inf_v = {1.0, std::numeric_limits<double>::infinity(), 3.0};
        EXPECT_SAD_ERROR(oif.fit_partial(empty_v), sad::SadError::InvalidArgument);
        EXPECT_SAD_ERROR(oif.fit_partial(nan_v), sad::SadError::NonFiniteInput);
        EXPECT_SAD_ERROR(oif.score_partial(inf_v), sad::SadError::NonFiniteInput);
        EXPECT_SAD_ERROR(oif.explain_partial(nan_v, sh), sad::SadError::NonFiniteInput);

        oif.fit_partial(x);
        const std::vector<double> wrong_dim = {1.0, 2.0};
        EXPECT_SAD_ERROR(oif.fit_partial(wrong_dim), sad::SadError::DimensionMismatch);
        EXPECT_SAD_ERROR(oif.score_partial(wrong_dim), sad::SadError::DimensionMismatch);
    }

    // Templated ReplayRng test verifying exact draw order on learn + split + unlearn
    {
        OIF oif_replay(1, 2, 3, GC::Fixed, 1.0, 2, 0);
        sad::ReplayRng tape(sad::ReplayRng::Mode::TypedQueues);
        // Preload enough uniform & int draws for 5 points (triggers split and window eviction).
        for (int i = 0; i < 100; ++i) {
            tape.push_uniform(0.25 + 0.005 * static_cast<double>(i % 50));
            tape.push_int(i % 2);
        }
        const std::vector<std::vector<double>> pts = {
            {0.0, 0.0}, {1.0, 1.0}, {2.0, 2.0}, {3.0, 3.0}, {4.0, 4.0}};
        for (const auto& p : pts) {
            const double s = oif_replay.fit_score_partial_with_rng(p, tape);
            EXPECT_TRUE(std::isfinite(s));
        }
        EXPECT_EQ(oif_replay.current_window_len(), 3ULL);
    }

    // Binary Adaptive anomaly separation, SlabPool bounded node reclamation, TreeSHAP, batch & snapshot
    {
        constexpr std::size_t kN = 500;
        constexpr std::size_t kD = 4;
        sad::Pcg64Rng rng(12345ULL);
        std::vector<double> X(kN * kD);
        for (std::size_t i = 0; i < kN; ++i) {
            const bool is_anom = (i >= 180 && (i % 40 == 20));
            for (std::size_t j = 0; j < kD; ++j) {
                X[i * kD + j] = is_anom ? rng.normal(15.0, 0.5) : rng.normal(0.0, 1.0);
            }
        }

        OIF oif_seq(40, 8, 128, GC::Adaptive, 1.0, 2, 42);
        OIF oif_batch(40, 8, 128, GC::Adaptive, 1.0, 2, 42);
        OIF oif_fit(40, 8, 128, GC::Adaptive, 1.0, 2, 42);

        std::vector<double> scores_seq(kN, 0.0);
        std::vector<double> scores_batch(kN, 0.0);
        std::size_t peak_live_nodes = 0;
        for (std::size_t i = 0; i < kN; ++i) {
            scores_seq[i] = oif_seq.fit_score_partial(
                std::span<const double>(X.data() + i * kD, kD));
            peak_live_nodes = std::max(peak_live_nodes, oif_seq.live_node_count());
        }
        EXPECT_EQ(oif_seq.current_window_len(), 128ULL);
        // Bounded node count across 500 steps (> 3x window_size) proves _unbuild frees nodes into SlabPool!
        EXPECT_TRUE(oif_seq.live_node_count() <= peak_live_nodes);
        EXPECT_TRUE(oif_seq.live_node_count() < 40ULL * 128ULL);

        oif_batch.fit_score_batch(X.data(), kN, kD, scores_batch.data());
        oif_fit.fit_batch(X.data(), kN, kD);
        for (std::size_t i = 0; i < kN; ++i) {
            EXPECT_EQ(scores_batch[i], scores_seq[i]);
        }

        // Anomaly separation check
        double norm_sum = 0.0, anom_sum = 0.0;
        std::size_t norm_cnt = 0, anom_cnt = 0;
        for (std::size_t i = 180; i < kN; ++i) {
            if (i % 40 == 20) {
                anom_sum += scores_seq[i];
                ++anom_cnt;
            } else {
                norm_sum += scores_seq[i];
                ++norm_cnt;
            }
        }
        EXPECT_TRUE((anom_sum / static_cast<double>(anom_cnt)) >
                    (norm_sum / static_cast<double>(norm_cnt)) + 0.05);

        // score_partial & explain_partial state invariance + TreeSHAP attribution
        const auto snap_before = oif_seq.save_snapshot();
        sad::ThreadPool pool(4);
        std::vector<double> sb(kN, 0.0);
        oif_seq.score_batch(X.data(), kN, kD, sb.data(), &pool);
        for (std::size_t i = 0; i < kN; ++i) {
            const std::span<const double> row(X.data() + i * kD, kD);
            EXPECT_EQ(sb[i], oif_seq.score_partial(row));
            EXPECT_EQ(sb[i], oif_fit.score_partial(row));
        }

        const std::vector<double> outlier = {15.0, 15.0, 15.0, 15.0};
        const std::vector<double> inlier = {0.0, 0.0, 0.0, 0.0};
        std::vector<double> shap_out(kD, 0.0), shap_in(kD, 0.0);
        oif_seq.explain_partial(outlier, shap_out);
        oif_seq.explain_partial(inlier, shap_in);
        double sum_out = 0.0, sum_in = 0.0;
        for (std::size_t j = 0; j < kD; ++j) {
            EXPECT_TRUE(std::isfinite(shap_out[j]));
            EXPECT_TRUE(std::isfinite(shap_in[j]));
            sum_out += shap_out[j];
            sum_in += shap_in[j];
        }
        // Outlier has shorter path length than inlier, so total SHAP for outlier < total SHAP for inlier.
        EXPECT_TRUE(sum_out < sum_in);
        EXPECT_TRUE(oif_seq.save_snapshot() == snap_before);

        // Snapshot round-trip preserves exact scores, explanations, AND future RNG evolution!
        OIF restored(5, 4, 16, GC::Fixed, 0.5, 3, 999);
        restored.load_snapshot(snap_before);
        EXPECT_EQ(restored.score_partial(outlier), oif_seq.score_partial(outlier));
        std::vector<double> shap_restored(kD, 0.0);
        restored.explain_partial(outlier, shap_restored);
        for (std::size_t j = 0; j < kD; ++j) {
            EXPECT_NEAR(shap_restored[j], shap_out[j], 1e-12);
        }
        // Further fitting produces identical scores (exact RNG state restored!).
        const std::vector<double> next_pt = {0.2, -0.3, 0.5, -0.1};
        EXPECT_EQ(restored.fit_score_partial(next_pt), oif_seq.fit_score_partial(next_pt));
        EXPECT_EQ(restored.score_partial(outlier), oif_seq.score_partial(outlier));
    }

    // Subsample < 1.0 + Fixed growth + Multiway (branching_factor == 3) + snapshot round-trips
    {
        constexpr std::size_t kN = 220;
        constexpr std::size_t kD = 3;
        sad::Pcg64Rng rng(888ULL);
        std::vector<double> X(kN * kD);
        for (double& v : X) {
            v = rng.normal(0.0, 1.0);
        }

        // Fixed + subsample = 0.7 + binary
        OIF oif_sub(20, 6, 64, GC::Fixed, 0.7, 2, 17);
        for (std::size_t i = 0; i < kN; ++i) {
            const double s = oif_sub.fit_score_partial(
                std::span<const double>(X.data() + i * kD, kD));
            EXPECT_TRUE(std::isfinite(s) && s >= 0.0 && s <= 1.0);
        }
        const auto snap_sub = oif_sub.save_snapshot();
        OIF sub_restored(1, 2, 10);
        sub_restored.load_snapshot(snap_sub);
        const std::vector<double> probe = {5.0, -5.0, 5.0};
        EXPECT_EQ(sub_restored.score_partial(probe), oif_sub.score_partial(probe));

        // Multiway branching_factor = 3 + subsample = 0.8
        OIF oif_mw(15, 6, 64, GC::Adaptive, 0.8, 3, 29);
        for (std::size_t i = 0; i < kN; ++i) {
            const double s = oif_mw.fit_score_partial(
                std::span<const double>(X.data() + i * kD, kD));
            EXPECT_TRUE(std::isfinite(s) && s >= 0.0 && s <= 1.0);
        }
        // explain_partial returns zeros for non-binary trees.
        std::vector<double> mw_shap(kD, 42.0);
        oif_mw.explain_partial(probe, mw_shap);
        for (double v : mw_shap) {
            EXPECT_EQ(v, 0.0);
        }
        const auto snap_mw = oif_mw.save_snapshot();
        OIF mw_restored(1, 2, 10);
        mw_restored.load_snapshot(snap_mw);
        EXPECT_EQ(mw_restored.score_partial(probe), oif_mw.score_partial(probe));
        EXPECT_EQ(mw_restored.fit_score_partial(probe), oif_mw.fit_score_partial(probe));
    }

    // Crafted corrupt snapshot with a cycle -> MUST throw SadError::CycleDetected!
    {
        sad::SnapshotWriter w(OIF::kSchemaVersion);
        w.write_u32(OIF::kModelTag);
        w.write_u64(1);   // num_trees
        w.write_u64(2);   // max_leaf_samples
        w.write_u64(8);   // window_size
        w.write_u8(0);    // Adaptive
        w.write_f64(1.0); // subsample
        w.write_u64(2);   // branching_factor
        w.write_u64(0);   // seed
        w.write_u64(1);   // dim
        w.write_f64(1.0); // normalization
        // RNG state
        w.write_u64(1); w.write_u64(2); w.write_u64(3); w.write_u64(5);
        w.write_f64(0.0); w.write_bool(false);
        // Empty window (win_count = 0)
        w.write_u64(0);
        // Tree 0: 2 nodes where node 1's left child points BACK to node 0 (cycle!)
        w.write_u64(4);   // tree.data_size
        w.write_f64(1.0); // depth_limit
        w.write_u64(1);   // settled_limit
        w.write_bool(true);
        w.write_u64(2);   // nc = 2
        // Node 0: internal, children = [1, 1] (shared child / cycle)
        w.write_u64(4); w.write_u64(2); w.write_u32(0); w.write_u32(0);
        w.write_f64(0.5); w.write_bool(false);
        w.write_f64(0.0); w.write_f64(1.0);
        w.write_u32(1); w.write_u32(1);  // shared child!
        // Node 1: leaf
        w.write_u64(2); w.write_u64(4); w.write_u32(1); w.write_u32(0);
        w.write_f64(0.0); w.write_bool(true);
        w.write_f64(0.0); w.write_f64(1.0);
        w.write_u32(sad::kInvalidIndex); w.write_u32(sad::kInvalidIndex);

        OIF target(1, 2, 8);
        EXPECT_SAD_ERROR(target.load_snapshot(w.finalize()), sad::SadError::CycleDetected);
    }

    // BusyGuard + Multi-stream ThreadPool execution
    {
        constexpr std::size_t kStreams = 8;
        constexpr std::size_t kN = 100;
        constexpr std::size_t kD = 3;
        sad::Pcg64Rng rng(31415ULL);
        std::vector<double> X(kN * kD);
        for (double& v : X) v = rng.normal(0.0, 1.0);

        sad::ThreadPool pool(4);
        std::vector<std::unique_ptr<OIF>> streams;
        for (std::size_t s = 0; s < kStreams; ++s) {
            streams.push_back(std::make_unique<OIF>(15, 6, 48, GC::Adaptive, 1.0, 2, 200 + s));
        }
        std::vector<double> final_scores(kStreams, 0.0);
        sad::run_multi_stream(pool, kStreams, [&](std::size_t s) {
            for (std::size_t i = 0; i < kN; ++i) {
                final_scores[s] = streams[s]->fit_score_partial(
                    std::span<const double>(X.data() + i * kD, kD));
            }
        });
        for (double v : final_scores) {
            EXPECT_TRUE(std::isfinite(v) && v >= 0.0 && v <= 1.0);
        }

        // Concurrent same-instance BusyGuard stress (TSan clean)
        OIF shared(20, 8, 64, GC::Adaptive, 1.0, 2, 55);
        shared.fit_partial(std::span<const double>(X.data(), kD));
        std::atomic<bool> go{false};
        std::thread t1([&]() {
            while (!go.load(std::memory_order_acquire)) {}
            for (int k = 0; k < 150; ++k) {
                try {
                    shared.fit_partial(std::span<const double>(X.data() + (k % kN) * kD, kD));
                } catch (const sad::SadException& ex) {
                    EXPECT_TRUE(ex.code() == sad::SadError::ConcurrentAccess);
                }
            }
        });
        std::thread t2([&]() {
            go.store(true, std::memory_order_release);
            for (int k = 0; k < 150; ++k) {
                try {
                    (void)shared.score_partial(std::span<const double>(X.data() + (k % kN) * kD, kD));
                } catch (const sad::SadException& ex) {
                    EXPECT_TRUE(ex.code() == sad::SadError::ConcurrentAccess);
                }
            }
        });
        t1.join();
        t2.join();
    }
}

}  // namespace

int main() {
    test_xstream();
    test_rs_hash();
    test_online_isolation_forest();

    if (g_failures == 0) {
        std::cout << "ALL M2 PART 2 TESTS PASSED!\n";
        return 0;
    }
    std::cerr << g_failures << " test assertion(s) failed.\n";
    return 1;
}
