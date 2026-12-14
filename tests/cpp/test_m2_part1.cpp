#include <sad/allocators.hpp>
#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/models/knn_cad.hpp>
#include <sad/models/stream_km_plusplus.hpp>
#include <sad/models/univariate.hpp>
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
// 1. StandardAbsoluteDeviation Tests
// ============================================================================

void test_standard_absolute_deviation() {
    std::cout << "[TEST] StandardAbsoluteDeviation (Mean/Median, Welford, batch, snapshot, BusyGuard)...\n";

    // Invalid params
    EXPECT_SAD_ERROR(
        sad::models::StandardAbsoluteDeviation(sad::models::SubtractedStat::Mean, true, 0),
        sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(
        sad::models::StandardAbsoluteDeviation(static_cast<sad::models::SubtractedStat>(9), true, 10),
        sad::SadError::InvalidArgument);

    // Empty model returns 0.0
    sad::models::StandardAbsoluteDeviation m_mean(sad::models::SubtractedStat::Mean, true, 50);
    EXPECT_EQ(m_mean.score_partial(42.0), 0.0);

    // Exact closed-form Welford Mean mode (signed & absolute)
    sad::models::StandardAbsoluteDeviation m_signed(sad::models::SubtractedStat::Mean, false, 10);
    const std::vector<double> vals = {10.0, 12.0, 14.0, 16.0, 18.0};
    for (double v : vals) {
        m_mean.fit_partial(v);
        m_signed.fit_partial(v);
    }
    // Mean = 14.0, pop var = (16+4+0+4+16)/5 = 8.0, dev = sqrt(8.0)
    const double expected_dev = std::sqrt(8.0);
    EXPECT_NEAR(m_mean.mean(), 14.0, 1e-12);
    EXPECT_NEAR(m_mean.m2(), 40.0, 1e-12);
    EXPECT_NEAR(m_mean.score_partial(6.0), std::abs((6.0 - 14.0) / (expected_dev + 1e-10)), 1e-12);
    EXPECT_NEAR(m_signed.score_partial(6.0), (6.0 - 14.0) / (expected_dev + 1e-10), 1e-12);
    EXPECT_NEAR(m_signed.score_partial(22.0), (22.0 - 14.0) / (expected_dev + 1e-10), 1e-12);

    // Median mode: variance accumulates over ALL values, median uses sliding window of size 4.
    sad::models::StandardAbsoluteDeviation m_med(sad::models::SubtractedStat::Median, true, 4);
    const std::vector<double> med_stream = {100.0, 1.0, 2.0, 3.0, 4.0, 5.0};
    // After all 6 values:
    //   window = [2, 3, 4, 5] -> even median = 3.5
    //   all values = [100, 1, 2, 3, 4, 5], mean = 115/6
    for (double v : med_stream) {
        m_med.fit_partial(v);
    }
    double all_mean = 115.0 / 6.0;
    double sum_sq = 0.0;
    for (double v : med_stream) {
        sum_sq += (v - all_mean) * (v - all_mean);
    }
    double all_dev = std::sqrt(sum_sq / 6.0);
    EXPECT_EQ(m_med.count(), 6ULL);
    EXPECT_EQ(m_med.win_count(), 4ULL);
    EXPECT_NEAR(m_med.score_partial(10.0), std::abs((10.0 - 3.5) / (all_dev + 1e-10)), 1e-11);

    // Odd window size test
    sad::models::StandardAbsoluteDeviation m_odd(sad::models::SubtractedStat::Median, false, 3);
    m_odd.fit_partial(10.0);
    m_odd.fit_partial(20.0);
    m_odd.fit_partial(30.0);
    m_odd.fit_partial(40.0);  // window = [20, 30, 40], median = 30
    // all values = [10, 20, 30, 40], mean = 25, var = (225+25+25+225)/4 = 125
    EXPECT_NEAR(m_odd.score_partial(20.0), (20.0 - 30.0) / (std::sqrt(125.0) + 1e-10), 1e-12);

    // Anomaly separation & batch parity & 0-alloc steady state
    sad::Pcg64Rng rng(123ULL);
    constexpr std::size_t kN = 400;
    std::vector<double> stream(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        stream[i] = rng.normal(0.0, 1.0);
        if (i >= 150 && (i % 50 == 25)) {
            stream[i] += 15.0;
        }
    }

    sad::models::StandardAbsoluteDeviation s_seq(sad::models::SubtractedStat::Median, true, 64);
    sad::models::StandardAbsoluteDeviation s_batch(sad::models::SubtractedStat::Median, true, 64);
    std::vector<double> out_seq(kN, 0.0), out_batch(kN, 0.0);
    {
        sad::ScopedHotPathGuard hp;
        for (std::size_t i = 0; i < kN; ++i) {
            out_seq[i] = s_seq.fit_score_partial(stream[i]);
        }
        hp.verify_zero("StandardAbsoluteDeviation fit_score_partial");
    }
    s_batch.fit_score_batch(stream.data(), kN, out_batch.data());
    for (std::size_t i = 0; i < kN; ++i) {
        EXPECT_NEAR(out_seq[i], out_batch[i], 1e-12);
    }

    // Score separation
    double norm_sum = 0.0, anom_sum = 0.0;
    std::size_t norm_cnt = 0, anom_cnt = 0;
    for (std::size_t i = 150; i < kN; ++i) {
        if (i % 50 == 25) {
            anom_sum += out_seq[i];
            ++anom_cnt;
        } else {
            norm_sum += out_seq[i];
            ++norm_cnt;
        }
    }
    EXPECT_TRUE((anom_sum / static_cast<double>(anom_cnt)) >
                (norm_sum / static_cast<double>(norm_cnt)) + 5.0);

    // score_partial state invariance & score_batch parity
    const auto snap_before = s_seq.save_snapshot();
    std::vector<double> sb(kN, 0.0);
    s_seq.score_batch(stream.data(), kN, sb.data());
    for (std::size_t i = 0; i < kN; ++i) {
        EXPECT_EQ(sb[i], s_seq.score_partial(stream[i]));
    }
    EXPECT_TRUE(s_seq.save_snapshot() == snap_before);

    // Span overloads & NaN/dim rejection
    const std::vector<double> one = {1.5};
    const std::vector<double> two = {1.5, 2.5};
    const std::vector<double> nan_vec = {std::numeric_limits<double>::quiet_NaN()};
    EXPECT_EQ(s_seq.score_partial(std::span<const double>(one)), s_seq.score_partial(1.5));
    EXPECT_SAD_ERROR(s_seq.fit_partial(std::span<const double>(two)), sad::SadError::DimensionMismatch);
    EXPECT_SAD_ERROR(s_seq.score_partial(std::span<const double>(two)), sad::SadError::DimensionMismatch);
    EXPECT_SAD_ERROR(s_seq.fit_partial(std::numeric_limits<double>::quiet_NaN()), sad::SadError::NonFiniteInput);
    EXPECT_SAD_ERROR(s_seq.score_partial(std::span<const double>(nan_vec)), sad::SadError::NonFiniteInput);

    // Snapshot round-trip (Median and Mean)
    {
        sad::models::StandardAbsoluteDeviation restored;
        restored.load_snapshot(snap_before);
        for (double x : {-10.0, 0.0, 3.5, 25.0}) {
            EXPECT_EQ(restored.score_partial(x), s_seq.score_partial(x));
        }
        EXPECT_EQ(restored.fit_score_partial(7.5), s_seq.fit_score_partial(7.5));
        EXPECT_EQ(restored.score_partial(2.0), s_seq.score_partial(2.0));
    }
    {
        const auto mean_snap = m_mean.save_snapshot();
        sad::models::StandardAbsoluteDeviation restored_mean(sad::models::SubtractedStat::Median, false, 10);
        restored_mean.load_snapshot(mean_snap);
        EXPECT_TRUE(restored_mean.subtracted_statistic() == sad::models::SubtractedStat::Mean);
        EXPECT_EQ(restored_mean.score_partial(20.0), m_mean.score_partial(20.0));
    }

    // Corrupted snapshots rejected
    {
        auto bad_checksum = snap_before;
        bad_checksum.back() ^= 0xFFu;
        sad::models::StandardAbsoluteDeviation dst;
        EXPECT_SAD_ERROR(dst.load_snapshot(bad_checksum), sad::SadError::SerializationCorrupt);

        // Wrong model tag (PEWMA snapshot into SAD)
        sad::models::PEWMA pewma;
        pewma.fit_partial(1.0);
        EXPECT_SAD_ERROR(dst.load_snapshot(pewma.save_snapshot()), sad::SadError::SerializationCorrupt);

        // Truncated snapshot
        auto trunc = snap_before;
        trunc.resize(12);
        EXPECT_SAD_ERROR(dst.load_snapshot(trunc), sad::SadError::SerializationCorrupt);

        // Crafted negative m2 snapshot with valid checksum
        sad::SnapshotWriter w(sad::models::StandardAbsoluteDeviation::kSchemaVersion);
        w.write_u32(sad::models::StandardAbsoluteDeviation::kModelTag);
        w.write_u8(0);
        w.write_bool(true);
        w.write_u64(10);
        w.write_u64(5);
        w.write_f64(1.0);
        w.write_f64(-1.0);  // invalid negative m2
        w.write_vector(std::vector<double>{});
        EXPECT_SAD_ERROR(dst.load_snapshot(w.finalize()), sad::SadError::SerializationCorrupt);
    }

    // Exact upstream pysad==0.9.0 numerical parity check (Mean and Median)
    {
        std::vector<double> ref_stream(40);
        for (std::size_t i = 0; i < 40; ++i) {
            ref_stream[i] = std::sin(0.37 * static_cast<double>(i)) +
                            0.5 * std::cos(1.13 * static_cast<double>(i)) +
                            0.25 * std::sin(2.71 * static_cast<double>(i)) +
                            0.1 * static_cast<double>((i * 7) % 11);
        }
        sad::models::StandardAbsoluteDeviation pm(sad::models::SubtractedStat::Mean, true, 16);
        sad::models::StandardAbsoluteDeviation pd(sad::models::SubtractedStat::Median, false, 16);
        std::vector<double> sm(40), sd(40);
        for (std::size_t i = 0; i < 40; ++i) {
            sm[i] = pm.fit_score_partial(ref_stream[i]);
            sd[i] = pd.fit_score_partial(ref_stream[i]);
        }
        const double exp_m[5] = {0.200754965586, 0.767863730923, 0.758701520474, 1.300050194391, 1.889880950832};
        const double exp_d[5] = {0.206269596737, 0.720453258768, 0.731889206379, 1.293163768656, 1.916112521738};
        for (std::size_t k = 0; k < 5; ++k) {
            EXPECT_NEAR(sm[35 + k], exp_m[k], 1e-11);
            EXPECT_NEAR(sd[35 + k], exp_d[k], 1e-11);
        }
    }

    // fit_batch equivalence
    {
        sad::models::StandardAbsoluteDeviation fb1(sad::models::SubtractedStat::Mean, true, 16);
        sad::models::StandardAbsoluteDeviation fb2(sad::models::SubtractedStat::Mean, true, 16);
        fb1.fit_batch(stream.data(), kN);
        for (double v : stream) {
            fb2.fit_partial(v);
        }
        EXPECT_EQ(fb1.score_partial(9.0), fb2.score_partial(9.0));
    }
}

// ============================================================================
// 2. KNNCAD Tests
// ============================================================================

void test_knn_cad() {
    std::cout << "[TEST] KNNCAD (probation, Gram inv, singular fallback, alarm suppression, snapshot)...\n";

    // Invalid params
    EXPECT_SAD_ERROR(sad::models::KNNCAD(47), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::KNNCAD(0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::KNNCAD(-5), sad::SadError::InvalidArgument);

    // Non-finite & dimension checks
    sad::models::KNNCAD m_chk(48);
    EXPECT_SAD_ERROR(
        m_chk.fit_partial(std::numeric_limits<double>::quiet_NaN()), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(
        m_chk.fit_partial(std::numeric_limits<double>::infinity()), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(
        m_chk.fit_partial(-std::numeric_limits<double>::infinity()), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(
        m_chk.score_partial(std::numeric_limits<double>::quiet_NaN()), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(
        m_chk.score_partial(std::numeric_limits<double>::infinity()), sad::SadError::InvalidArgument);
    const std::vector<double> two = {1.0, 2.0};
    EXPECT_SAD_ERROR(m_chk.fit_partial(std::span<const double>(two)), sad::SadError::DimensionMismatch);
    EXPECT_SAD_ERROR(m_chk.score_partial(std::span<const double>(two)), sad::SadError::DimensionMismatch);

    // Singular Gram matrix fallback on constant stream
    {
        sad::models::KNNCAD m_const(50);
        for (int i = 0; i < 160; ++i) {
            const double s = m_const.fit_score_partial(3.0);
            EXPECT_TRUE(std::isfinite(s));
            if (i < 49) {
                EXPECT_EQ(s, 0.0);
            }
        }
        // Sigma should remain identity I_19 because T^T T is rank-1 singular
        const auto sig = m_const.sigma();
        for (std::size_t r = 0; r < sad::models::KNNCAD::kDim; ++r) {
            for (std::size_t c = 0; c < sad::models::KNNCAD::kDim; ++c) {
                EXPECT_NEAR(sig[r * sad::models::KNNCAD::kDim + c], (r == c) ? 1.0 : 0.0, 1e-12);
            }
        }
    }

    // Exact upstream pysad==0.9.0 numerical parity check (full-rank stream: probation,
    // half-period sigma refresh, rotation at 2*P, alarm suppression, exact fractional p-values)
    {
        std::vector<double> ref_stream(160);
        for (std::size_t i = 0; i < 160; ++i) {
            const double di = static_cast<double>(i);
            ref_stream[i] = std::sin(0.37 * di * di + 0.13 * di) + 0.5 * std::cos(1.13 * di);
        }
        sad::models::KNNCAD ref_knn(60);
        std::vector<double> ref_scores(160);
        for (std::size_t i = 0; i < 160; ++i) {
            ref_scores[i] = ref_knn.fit_score_partial(ref_stream[i]);
        }
        EXPECT_EQ(ref_scores[58], 0.0);
        EXPECT_EQ(ref_scores[59], 1.0);
        for (std::size_t j = 60; j <= 71; ++j) {
            EXPECT_EQ(ref_scores[j], 0.5);
        }
        const double exp_118_126[9] = {
            0.121951219512, 0.170731707317, 0.121951219512,
            0.0,            0.804878048780, 0.951219512195,
            0.073170731707, 0.658536585366, 0.439024390244};
        for (std::size_t k = 0; k < 9; ++k) {
            EXPECT_NEAR(ref_scores[118 + k], exp_118_126[k], 1e-11);
        }
        EXPECT_EQ(ref_knn.score_partial(50.0), 1.0);
    }

    // Synthetic univariate stream with smooth normal data (well-conditioned Gram matrix)
    constexpr int kProb = 60;
    constexpr std::size_t kN = 260;  // crosses 1*P, 1.5*P, 2*P, 2.5*P, 3*P, 4*P!
    sad::Pcg64Rng rng(777ULL);
    std::vector<double> stream(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        stream[i] = std::sin(0.15 * static_cast<double>(i)) + 0.1 * rng.normal(0.0, 1.0);
    }

    sad::models::KNNCAD m_seq(kProb);
    sad::models::KNNCAD m_batch(kProb);
    std::vector<double> s_seq(kN, 0.0), s_batch(kN, 0.0);

    // Verify 0 hot-path heap allocations across entire run!
    {
        sad::ScopedHotPathGuard hp;
        for (std::size_t i = 0; i < kN; ++i) {
            s_seq[i] = m_seq.fit_score_partial(stream[i]);
        }
        hp.verify_zero("KNNCAD full stream fit_score_partial");
    }

    // Batch parity
    m_batch.fit_score_batch(stream.data(), kN, s_batch.data());
    for (std::size_t i = 0; i < kN; ++i) {
        EXPECT_EQ(s_seq[i], s_batch[i]);
    }

    // Warmup scores strictly 0.0 for first kProb - 1 points (indices 0..kProb-2)
    for (int i = 0; i < kProb - 1; ++i) {
        EXPECT_EQ(s_seq[static_cast<std::size_t>(i)], 0.0);
    }
    EXPECT_EQ(m_seq.training_size(), static_cast<std::size_t>(kProb) - sad::models::KNNCAD::kDim);
    EXPECT_EQ(m_seq.calibration_size(), static_cast<std::size_t>(kProb));
    EXPECT_EQ(m_seq.scores_size(), static_cast<std::size_t>(kProb) - sad::models::KNNCAD::kDim);

    // Verify alarm suppression: any score >= 0.9965 suppresses the next kProb / 5 scores to 0.5
    const int suppress_len = kProb / 5;  // 12
    std::size_t alarm_idx = kN;
    for (std::size_t i = static_cast<std::size_t>(kProb); i + static_cast<std::size_t>(suppress_len) < kN; ++i) {
        if (s_seq[i] >= 0.9965) {
            alarm_idx = i;
            break;
        }
    }
    EXPECT_TRUE(alarm_idx < kN);
    if (alarm_idx < kN) {
        for (int j = 1; j <= suppress_len; ++j) {
            EXPECT_EQ(s_seq[alarm_idx + static_cast<std::size_t>(j)], 0.5);
        }
    }

    // Verify score_partial anomaly separation, state invariance & 0-alloc
    const auto snap_before = m_seq.save_snapshot();
    double sp1 = 0.0, sp2 = 0.0;
    double sp_norm = 0.0;
    {
        sad::ScopedHotPathGuard hp;
        sp1 = m_seq.score_partial(80.0);
        sp2 = m_seq.score_partial(80.0);
        sp_norm = m_seq.score_partial(stream.back());
        hp.verify_zero("KNNCAD score_partial");
    }
    EXPECT_EQ(sp1, sp2);
    EXPECT_TRUE(sp1 >= 0.95);
    EXPECT_TRUE(sp1 > sp_norm);
    EXPECT_TRUE(m_seq.save_snapshot() == snap_before);

    // score_batch parity
    std::vector<double> sb(20, 0.0);
    m_seq.score_batch(stream.data() + 140, 20, sb.data());
    for (std::size_t i = 0; i < 20; ++i) {
        EXPECT_EQ(sb[i], m_seq.score_partial(stream[140 + i]));
    }

    // Snapshot round-trip mid-alarm-suppression & continuation parity
    if (alarm_idx + 2 < kN) {
        sad::models::KNNCAD m_a(kProb);
        for (std::size_t i = 0; i <= alarm_idx + 1; ++i) {
            (void)m_a.fit_score_partial(stream[i]);
        }
        EXPECT_TRUE(m_a.pred() > 0);
        const auto snap = m_a.save_snapshot();

        sad::models::KNNCAD m_b(48);  // different initial probationary_period overwritten by snapshot
        m_b.load_snapshot(snap);
        EXPECT_EQ(m_b.probationary_period(), kProb);
        EXPECT_EQ(m_b.pred(), m_a.pred());
        EXPECT_EQ(m_b.record_count(), m_a.record_count());

        for (std::size_t i = alarm_idx + 2; i < kN; ++i) {
            EXPECT_EQ(m_a.fit_score_partial(stream[i]), m_b.fit_score_partial(stream[i]));
        }
    }

    // Corrupted snapshots rejected
    {
        sad::models::KNNCAD dst(48);
        auto bad = snap_before;
        bad[bad.size() - 5] ^= 0x5Au;
        EXPECT_SAD_ERROR(dst.load_snapshot(bad), sad::SadError::SerializationCorrupt);

        sad::models::PEWMA pewma;
        EXPECT_SAD_ERROR(dst.load_snapshot(pewma.save_snapshot()), sad::SadError::SerializationCorrupt);
    }

    // fit_batch parity
    {
        sad::models::KNNCAD fb1(kProb);
        sad::models::KNNCAD fb2(kProb);
        fb1.fit_batch(stream.data(), 140);
        for (std::size_t i = 0; i < 140; ++i) {
            fb2.fit_partial(stream[i]);
        }
        EXPECT_EQ(fb1.score_partial(25.0), fb2.score_partial(25.0));
        EXPECT_TRUE(fb1.save_snapshot() == fb2.save_snapshot());
    }
}

// ============================================================================
// 3. StreamKMPlusPlus Tests
// ============================================================================

void test_stream_km_plusplus() {
    std::cout << "[TEST] StreamKMPlusPlus (coreset tree, merge-reduce, ReplayRng, k-means++, snapshot)...\n";

    // Invalid params
    EXPECT_SAD_ERROR(sad::models::StreamKMPlusPlus(0, 10, 5, 100), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::StreamKMPlusPlus(3, 0, 5, 100), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::StreamKMPlusPlus(3, 10, 0, 100), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::StreamKMPlusPlus(3, 10, 5, 0), sad::SadError::InvalidArgument);

    // Check max_levels computation: max(1, ceil(log2(n_max)))
    EXPECT_EQ(sad::models::StreamKMPlusPlus(2, 10, 5, 1).max_levels(), 1ULL);
    EXPECT_EQ(sad::models::StreamKMPlusPlus(2, 10, 5, 2).max_levels(), 1ULL);
    EXPECT_EQ(sad::models::StreamKMPlusPlus(2, 10, 5, 3).max_levels(), 2ULL);
    EXPECT_EQ(sad::models::StreamKMPlusPlus(2, 10, 5, 4).max_levels(), 2ULL);
    EXPECT_EQ(sad::models::StreamKMPlusPlus(2, 10, 5, 5).max_levels(), 3ULL);
    EXPECT_EQ(sad::models::StreamKMPlusPlus(2, 10, 5, 1000000).max_levels(), 20ULL);

    // Before fit: score_partial == 0.0; Inf skipped without setting dim_
    {
        sad::models::StreamKMPlusPlus m(3, 10, 5, 100, 42ULL);
        const std::vector<double> p = {1.0, 2.0, 3.0};
        EXPECT_EQ(m.score_partial(p), 0.0);

        const std::vector<double> p_inf = {1.0, std::numeric_limits<double>::infinity(), 3.0};
        m.fit_partial(p_inf);
        EXPECT_EQ(m.dim(), 0ULL);
        EXPECT_EQ(m.num_centers(), 0ULL);

        const std::vector<double> p_nan = {1.0, std::numeric_limits<double>::quiet_NaN(), 3.0};
        EXPECT_SAD_ERROR(m.fit_partial(p_nan), sad::SadError::NonFiniteInput);
        EXPECT_SAD_ERROR(m.score_partial(p_nan), sad::SadError::NonFiniteInput);
        EXPECT_SAD_ERROR(m.fit_partial(std::span<const double>{}), sad::SadError::InvalidArgument);

        m.fit_partial(p);
        EXPECT_EQ(m.dim(), 3ULL);
        EXPECT_EQ(m.num_centers(), 1ULL);
        EXPECT_NEAR(m.score_partial(p), 0.0, 1e-12);

        const std::vector<double> wrong_dim = {1.0, 2.0};
        EXPECT_SAD_ERROR(m.fit_partial(wrong_dim), sad::SadError::DimensionMismatch);
        EXPECT_SAD_ERROR(m.score_partial(wrong_dim), sad::SadError::DimensionMismatch);

        // Inf after dim_ is set is silently skipped and leaves snapshot unchanged
        const auto pre_inf = m.save_snapshot();
        m.fit_partial(p_inf);
        EXPECT_TRUE(m.save_snapshot() == pre_inf);
    }

    // Tier-2 ReplayRng structural test:
    // Verify fast path (distinct points, N <= coreset_size) draws ZERO RNG in _coreset,
    // and only consumes 5 * k k-means++ seeding draws!
    {
        sad::models::StreamKMPlusPlus m(2, 4, 5, 16, 0ULL);
        sad::ReplayRng replay(sad::ReplayRng::Mode::TaggedOrder);

        // Point 1: N=1 distinct -> _coreset fast path (0 draws), _kmeans (5 runs * k=1 -> 5 Int64 draws of 0)
        for (int r = 0; r < 5; ++r) {
            replay.push_int(0);
        }
        const std::vector<double> p0 = {0.0, 0.0};
        m.fit_partial_with_rng(p0, replay);
        replay.assert_exhausted();
        EXPECT_EQ(m.num_centers(), 1ULL);
        EXPECT_NEAR(m.score_partial(p0), 0.0, 1e-12);

        // Point 2: N=2 distinct -> _coreset fast path (0 draws), _kmeans (5 runs * k=2 -> 10 Int64 draws)
        for (int r = 0; r < 5; ++r) {
            replay.push_int(0);
            replay.push_int(1);
        }
        const std::vector<double> p1 = {10.0, 0.0};
        const double sc1 = m.fit_score_partial_with_rng(p1, replay);
        replay.assert_exhausted();
        EXPECT_NEAR(sc1, 10.0, 1e-12);
        EXPECT_EQ(m.num_centers(), 2ULL);
        EXPECT_NEAR(m.score_partial(p0), 0.0, 1e-12);
        EXPECT_NEAR(m.score_partial(p1), 0.0, 1e-12);
        EXPECT_NEAR(m.score_partial(std::vector<double>{5.0, 0.0}), 5.0, 1e-12);

        // Point 3: Duplicate of p0! N=3 <= coreset_size=4, NOT distinct -> triggers coreset tree!
        // Coreset tree:
        //   - initial pick: choice(3) -> 1 Int64 (pick 0 = p0)
        //   - split 1 (root is leaf): leaf_dists for [p0, p1, p0] = [0, 100, 0] -> choice(3) -> 1 Int64 (pick 1 = p1)
        //     left has [p0, p0] (cost 0), right has [p1] (cost 0), root cost = 0!
        //   - split 2: root cost <= 0 -> stops early WITHOUT drawing uniform!
        //   - leaves collected (right then left): [p1 (w=1), p0 (w=2)] -> 2 points!
        // Then _kmeans on 2 points, k=2: 5 runs * 2 choices = 10 Int64 draws!
        replay.push_int(0);  // coreset first
        replay.push_int(1);  // coreset split 1
        for (int r = 0; r < 5; ++r) {
            replay.push_int(0);
            replay.push_int(1);
        }
        m.fit_partial_with_rng(p0, replay);
        replay.assert_exhausted();
        EXPECT_NEAR(m.score_partial(p0), 0.0, 1e-12);
        EXPECT_NEAR(m.score_partial(p1), 0.0, 1e-12);
    }

    // Stress binary-counter merge-and-reduce + top-level folding (n_max = 4 -> max_levels = 2, coreset_size = 4)
    {
        sad::models::StreamKMPlusPlus m_fold(2, 4, 5, 4, 99ULL);
        EXPECT_EQ(m_fold.max_levels(), 2ULL);
        sad::Pcg64Rng data_rng(555ULL);
        for (int i = 0; i < 40; ++i) {
            const double cx = (i % 2 == 0) ? -10.0 : 10.0;
            std::vector<double> pt = {cx + 0.1 * data_rng.normal(), 0.1 * data_rng.normal()};
            m_fold.fit_partial(pt);
        }
        EXPECT_EQ(m_fold.num_centers(), 2ULL);
        EXPECT_TRUE(m_fold.score_partial(std::vector<double>{-10.0, 0.0}) < 1.0);
        EXPECT_TRUE(m_fold.score_partial(std::vector<double>{10.0, 0.0}) < 1.0);
        EXPECT_TRUE(m_fold.score_partial(std::vector<double>{0.0, 25.0}) > 20.0);
    }

    // Anomaly separation + batch parity + snapshot round-trip
    constexpr std::size_t kN = 120;
    constexpr std::size_t kD = 4;
    sad::Pcg64Rng gen(2026ULL);
    std::vector<double> X(kN * kD);
    for (std::size_t i = 0; i < kN; ++i) {
        const double center_shift = (i % 2 == 0) ? -6.0 : 6.0;
        for (std::size_t j = 0; j < kD; ++j) {
            X[i * kD + j] = (j == 0 ? center_shift : 0.0) + 0.5 * gen.normal(0.0, 1.0);
        }
        if (i >= 60 && (i % 20 == 10)) {
            X[i * kD + 1] += 25.0;  // strong outlier
        }
    }

    sad::models::StreamKMPlusPlus sk_seq(2, 24, 10, 1024, 42ULL);
    sad::models::StreamKMPlusPlus sk_batch(2, 24, 10, 1024, 42ULL);
    std::vector<double> s_seq(kN, 0.0), s_batch(kN, 0.0);
    for (std::size_t i = 0; i < kN; ++i) {
        s_seq[i] = sk_seq.fit_score_partial(std::span<const double>(X.data() + i * kD, kD));
    }
    sk_batch.fit_score_batch(X.data(), kN, kD, s_batch.data());
    for (std::size_t i = 0; i < kN; ++i) {
        EXPECT_EQ(s_seq[i], s_batch[i]);
    }

    // Clear anomaly separation
    double norm_sum = 0.0, anom_sum = 0.0;
    std::size_t norm_cnt = 0, anom_cnt = 0;
    for (std::size_t i = 60; i < kN; ++i) {
        if (i % 20 == 10) {
            anom_sum += s_seq[i];
            ++anom_cnt;
        } else {
            norm_sum += s_seq[i];
            ++norm_cnt;
        }
    }
    EXPECT_TRUE((anom_sum / static_cast<double>(anom_cnt)) >
                (norm_sum / static_cast<double>(norm_cnt)) + 15.0);

    // score_partial invariance + score_batch parity
    const auto snap_before = sk_seq.save_snapshot();
    std::vector<double> sb(kN, 0.0);
    sk_seq.score_batch(X.data(), kN, kD, sb.data());
    for (std::size_t i = 0; i < kN; ++i) {
        EXPECT_EQ(sb[i], sk_seq.score_partial(std::span<const double>(X.data() + i * kD, kD)));
    }
    EXPECT_TRUE(sk_seq.save_snapshot() == snap_before);

    // Snapshot round-trip + continuation bit-identical
    {
        sad::models::StreamKMPlusPlus restored;
        restored.load_snapshot(snap_before);
        EXPECT_EQ(restored.dim(), sk_seq.dim());
        EXPECT_EQ(restored.num_centers(), sk_seq.num_centers());
        EXPECT_EQ(restored.num_buffered(), sk_seq.num_buffered());
        for (std::size_t i = 0; i < 16; ++i) {
            std::vector<double> next_pt(kD);
            for (std::size_t j = 0; j < kD; ++j) {
                next_pt[j] = gen.normal(0.0, 1.0);
            }
            EXPECT_EQ(sk_seq.fit_score_partial(next_pt), restored.fit_score_partial(next_pt));
        }
    }

    // Corrupted snapshots rejected
    {
        sad::models::StreamKMPlusPlus dst;
        auto bad = snap_before;
        bad[bad.size() - 3] ^= 0xAAu;
        EXPECT_SAD_ERROR(dst.load_snapshot(bad), sad::SadError::SerializationCorrupt);

        sad::models::PEWMA pewma;
        EXPECT_SAD_ERROR(dst.load_snapshot(pewma.save_snapshot()), sad::SadError::SerializationCorrupt);
    }

    // fit_batch parity
    {
        sad::models::StreamKMPlusPlus fb1(2, 16, 5, 256, 7ULL);
        sad::models::StreamKMPlusPlus fb2(2, 16, 5, 256, 7ULL);
        fb1.fit_batch(X.data(), 50, kD);
        for (std::size_t i = 0; i < 50; ++i) {
            fb2.fit_partial(std::span<const double>(X.data() + i * kD, kD));
        }
        EXPECT_TRUE(fb1.save_snapshot() == fb2.save_snapshot());
    }
}

// ============================================================================
// 4. BusyGuard & Multi-Stream ThreadPool Concurrency Tests (TSan)
// ============================================================================

void test_concurrency_and_multistream() {
    std::cout << "[TEST] Multi-stream ThreadPool execution (StreamKM++, KNNCAD, StandardAbsoluteDeviation)...\n";

    constexpr std::size_t kStreams = 8;
    sad::ThreadPool pool(4);

    // Multi-stream StandardAbsoluteDeviation
    {
        std::vector<double> final_scores(kStreams, 0.0);
        sad::run_multi_stream(pool, kStreams, [&](std::size_t s) {
            sad::models::StandardAbsoluteDeviation m(
                (s % 2 == 0) ? sad::models::SubtractedStat::Mean : sad::models::SubtractedStat::Median,
                true,
                32);
            sad::Pcg64Rng rng(1000ULL + s);
            for (int i = 0; i < 200; ++i) {
                (void)m.fit_score_partial(rng.normal(0.0, 1.0));
            }
            final_scores[s] = m.score_partial(15.0);
        });
        for (double sc : final_scores) {
            EXPECT_TRUE(std::isfinite(sc) && sc > 5.0);
        }
    }

    // Multi-stream KNNCAD
    {
        std::vector<double> final_scores(kStreams, 0.0);
        sad::run_multi_stream(pool, kStreams, [&](std::size_t s) {
            sad::models::KNNCAD m(50);
            sad::Pcg64Rng rng(2000ULL + s);
            for (int i = 0; i < 140; ++i) {
                (void)m.fit_score_partial(std::sin(0.2 * i) + 0.1 * rng.normal());
            }
            final_scores[s] = m.score_partial(30.0);
        });
        for (double sc : final_scores) {
            EXPECT_TRUE(std::isfinite(sc) && sc > 0.8);
        }
    }

    // Multi-stream StreamKMPlusPlus
    {
        std::vector<double> final_scores(kStreams, 0.0);
        sad::run_multi_stream(pool, kStreams, [&](std::size_t s) {
            sad::models::StreamKMPlusPlus m(3, 16, 5, 256, 3000ULL + s);
            sad::Pcg64Rng rng(4000ULL + s);
            std::vector<double> pt(3);
            for (int i = 0; i < 60; ++i) {
                for (double& v : pt) {
                    v = rng.normal(0.0, 1.0);
                }
                (void)m.fit_score_partial(pt);
            }
            final_scores[s] = m.score_partial(std::vector<double>{20.0, 0.0, 0.0});
        });
        for (double sc : final_scores) {
            EXPECT_TRUE(std::isfinite(sc) && sc > 10.0);
        }
    }

    // BusyGuard concurrent same-instance access test (must throw ConcurrentAccess, never race)
    {
        sad::models::KNNCAD shared_knn(50);
        for (int i = 0; i < 120; ++i) {
            shared_knn.fit_partial(static_cast<double>(i % 7) + 0.01 * i);
        }
        std::atomic<bool> start{false};
        std::atomic<std::size_t> concurrent_caught{0};
        std::atomic<int> unexpected_errs{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([&]() {
                while (!start.load(std::memory_order_acquire)) {
                }
                for (int it = 0; it < 200; ++it) {
                    try {
                        (void)shared_knn.score_partial(1.23);
                    } catch (const sad::SadException& ex) {
                        if (ex.code() == sad::SadError::ConcurrentAccess) {
                            concurrent_caught.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            unexpected_errs.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
            });
        }
        start.store(true, std::memory_order_release);
        for (auto& th : threads) {
            th.join();
        }
        EXPECT_EQ(unexpected_errs.load(), 0);
        // Under TSan, zero data races is the primary proof; concurrent_caught may be >= 0.
        EXPECT_TRUE(shared_knn.record_count() == 120ULL);
    }

    // BusyGuard test on StreamKMPlusPlus and StandardAbsoluteDeviation
    {
        sad::models::StreamKMPlusPlus shared_sk(2, 10, 5, 64, 1ULL);
        for (int i = 0; i < 12; ++i) {
            shared_sk.fit_partial(std::vector<double>{static_cast<double>(i), 0.5 * i});
        }
        sad::models::StandardAbsoluteDeviation shared_sad(sad::models::SubtractedStat::Median, true, 16);
        for (int i = 0; i < 20; ++i) {
            shared_sad.fit_partial(static_cast<double>(i));
        }

        std::atomic<bool> start{false};
        std::atomic<int> unexpected_errs{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([&]() {
                const std::vector<double> q = {3.0, 1.5};
                while (!start.load(std::memory_order_acquire)) {
                }
                for (int it = 0; it < 200; ++it) {
                    try {
                        (void)shared_sk.score_partial(q);
                    } catch (const sad::SadException& ex) {
                        if (ex.code() != sad::SadError::ConcurrentAccess) {
                            unexpected_errs.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    try {
                        (void)shared_sad.score_partial(5.0);
                    } catch (const sad::SadException& ex) {
                        if (ex.code() != sad::SadError::ConcurrentAccess) {
                            unexpected_errs.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
            });
        }
        start.store(true, std::memory_order_release);
        for (auto& th : threads) {
            th.join();
        }
        EXPECT_EQ(unexpected_errs.load(), 0);
    }
}

}  // namespace

int main() {
    test_standard_absolute_deviation();
    test_knn_cad();
    test_stream_km_plusplus();
    test_concurrency_and_multistream();

    if (g_failures > 0) {
        std::cerr << "\n[FAIL] M2 Part 1 tests failed with " << g_failures << " failure(s).\n";
        return 1;
    }
    std::cout << "\n[PASS] All M2 Part 1 tests passed.\n";
    return 0;
}
