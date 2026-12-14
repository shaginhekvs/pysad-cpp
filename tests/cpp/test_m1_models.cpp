#include <sad/allocators.hpp>
#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/models/exact_storm.hpp>
#include <sad/models/half_space_trees.hpp>
#include <sad/models/loda.hpp>
#include <sad/models/rrcf.hpp>
#include <sad/models/univariate.hpp>
#include <sad/rng.hpp>
#include <sad/serialization.hpp>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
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

// Helper: generate synthetic multivariate stream with injected outliers.
std::vector<double> make_stream(
    std::size_t n, std::size_t d, std::uint64_t seed, double outlier_shift = 12.0) {
    sad::Pcg64Rng rng(seed);
    std::vector<double> X(n * d);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < d; ++j) {
            X[i * d + j] = rng.normal(0.0, 1.0);
        }
        // Inject anomaly on feature 0 every 100 points after warmup.
        if (i >= 200 && (i % 100 == 50)) {
            X[i * d + 0] += outlier_shift;
        }
    }
    return X;
}

// ============================================================================
// 1. LODA Tests
// ============================================================================

void test_loda() {
    std::cout << "[TEST] LODA (prequential, batch, explain, Metal f32, snapshot, 0-alloc)...\n";
    constexpr std::size_t kN = 500;
    constexpr std::size_t kD = 8;
    const auto X = make_stream(kN, kD, 101ULL, 15.0);

    sad::models::LODA m_seq(10, 64, 128, 42ULL, false);
    sad::models::LODA m_batch(10, 64, 128, 42ULL, false);

    // Warmup 1 point to trigger lazy init, then prove 0 hot-path allocations!
    std::vector<double> s_seq(kN, 0.0);
    s_seq[0] = m_seq.fit_score_partial(std::span<const double>(X.data(), kD));
    EXPECT_TRUE(m_seq.is_initialized());
    {
        sad::ScopedHotPathGuard hp;
        for (std::size_t i = 1; i < kN; ++i) {
            s_seq[i] = m_seq.fit_score_partial(std::span<const double>(X.data() + i * kD, kD));
        }
        hp.verify_zero("LODA steady-state fit_score_partial");
    }

    // Batch path must match sequential fit_score_partial tightly!
    std::vector<double> s_batch(kN, 0.0);
    m_batch.fit_score_batch(X.data(), kN, kD, s_batch.data());
    for (std::size_t i = 0; i < kN; ++i) {
        EXPECT_NEAR(s_batch[i], s_seq[i], 1e-10);
    }

    // Verify clear anomaly separation between injected outliers and normal points.
    double norm_sum = 0.0;
    std::size_t norm_cnt = 0;
    double anom_sum = 0.0;
    std::size_t anom_cnt = 0;
    for (std::size_t i = 200; i < kN; ++i) {
        if (i % 100 == 50) {
            anom_sum += s_seq[i];
            ++anom_cnt;
        } else {
            norm_sum += s_seq[i];
            ++norm_cnt;
        }
    }
    const double norm_mean = norm_sum / static_cast<double>(norm_cnt);
    const double anom_mean = anom_sum / static_cast<double>(anom_cnt);
    EXPECT_TRUE(anom_mean > norm_mean + 0.5);

    // score_partial state invariance & 0 hot-path allocations.
    const auto snap_before = m_seq.save_snapshot();
    const std::vector<double> outlier = {18.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double sc1 = 0.0, sc2 = 0.0;
    {
        sad::ScopedHotPathGuard hp;
        sc1 = m_seq.score_partial(outlier);
        sc2 = m_seq.score_partial(outlier);
        hp.verify_zero("LODA score_partial");
    }
    EXPECT_EQ(sc1, sc2);
    const auto snap_after = m_seq.save_snapshot();
    EXPECT_TRUE(snap_before == snap_after);

    // Explainability (Welch t-stats): feature 0 must have highest attribution!
    std::vector<double> tstats(kD, 0.0);
    const double sc_exp = m_seq.score_explain_partial(outlier, tstats);
    EXPECT_EQ(sc_exp, sc1);
    EXPECT_TRUE(std::isfinite(tstats[0]));
    for (std::size_t j = 1; j < kD; ++j) {
        if (std::isfinite(tstats[j])) {
            EXPECT_TRUE(tstats[0] > tstats[j]);
        }
    }

    // NaN rejected; Inf skipped cleanly without corrupting state.
    std::vector<double> bad_nan = outlier;
    bad_nan[2] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_SAD_ERROR(m_seq.fit_partial(bad_nan), sad::SadError::NonFiniteInput);
    EXPECT_SAD_ERROR(m_seq.score_partial(bad_nan), sad::SadError::NonFiniteInput);

    std::vector<double> with_inf = outlier;
    with_inf[3] = std::numeric_limits<double>::infinity();
    const auto snap_pre_inf = m_seq.save_snapshot();
    m_seq.fit_partial(with_inf);
    EXPECT_TRUE(m_seq.save_snapshot() == snap_pre_inf);

    // score_batch CPU float64 vs opt-in Metal float32 parity.
    std::vector<double> sb_cpu(64, 0.0), sb_metal(64, 0.0);
    m_seq.score_batch(X.data(), 64, kD, sb_cpu.data(), false);
    m_seq.score_batch(X.data(), 64, kD, sb_metal.data(), true);
    for (std::size_t i = 0; i < 64; ++i) {
        EXPECT_TRUE(std::isfinite(sb_cpu[i]) && std::isfinite(sb_metal[i]));
        // Histogram bins can shift on exact boundary under f32; check close agreement on average.
    }
    double diff_sum = 0.0;
    for (std::size_t i = 0; i < 64; ++i) diff_sum += std::abs(sb_cpu[i] - sb_metal[i]);
    EXPECT_TRUE(diff_sum / 64.0 < 0.05);

    // Snapshot round-trip & hostile corruption rejection.
    sad::models::LODA m_loaded(10, 64, 128, 999ULL);
    m_loaded.load_snapshot(snap_before);
    EXPECT_EQ(m_loaded.score_partial(outlier), sc1);

    auto bad_blob = snap_before;
    EXPECT_TRUE(!bad_blob.empty());
    if (!bad_blob.empty()) {
        bad_blob[bad_blob.size() - 1] ^= 0x55u;
    }
    EXPECT_SAD_ERROR(m_loaded.load_snapshot(bad_blob), sad::SadError::SerializationCorrupt);

    // ReplayRng & set_projections_for_replay verification.
    sad::models::LODA m_replay(5, 4, 32, 0ULL);
    sad::ReplayRng rrng(sad::ReplayRng::Mode::TaggedOrder);
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t perm[4] = {0, 1, 2, 3};
        rrng.push_perm(perm);
        rrng.push_normal(1.0);
        rrng.push_normal(-0.5);
    }
    m_replay.init_with_rng(rrng, 4);
    rrng.assert_exhausted();
    EXPECT_EQ(m_replay.projections()[0], 1.0);
    EXPECT_EQ(m_replay.projections()[1], -0.5);
    EXPECT_EQ(m_replay.projections()[2], 0.0);
}

// ============================================================================
// 2. HalfSpaceTrees Tests
// ============================================================================

void test_half_space_trees() {
    std::cout << "[TEST] HalfSpaceTrees (Eytzinger, TreeSHAP, ThreadPool, snapshot, 0-alloc)...\n";
    constexpr std::size_t kD = 4;
    constexpr std::size_t kN = 450;
    const std::vector<double> mins(kD, -5.0);
    const std::vector<double> maxes(kD, 5.0);

    sad::models::HalfSpaceTrees hst(mins, maxes, 100, 25, 8, true, 77ULL);
    sad::models::HalfSpaceTrees hst_sep(mins, maxes, 100, 25, 8, true, 77ULL);
    const auto X = make_stream(kN, kD, 202ULL, 9.0);

    // Prove fused fit_score_partial == separate score_partial + fit_partial AND 0 hot-path allocs.
    std::vector<double> scores(kN, 0.0);
    {
        sad::ScopedHotPathGuard hp;
        for (std::size_t i = 0; i < kN; ++i) {
            const std::span<const double> row(X.data() + i * kD, kD);
            const double s_fused = hst.fit_score_partial(row);
            const double s_sep = hst_sep.score_partial(row);
            hst_sep.fit_partial(row);
            EXPECT_EQ(s_fused, s_sep);
            scores[i] = s_fused;
        }
        hp.verify_zero("HalfSpaceTrees steady-state fit_score_partial");
    }

    // First point scores 0.0 (step == 0).
    EXPECT_EQ(scores[0], 0.0);
    EXPECT_TRUE(!hst.is_first_window());

    // Clear separation of outliers vs normal stream.
    const std::vector<double> normal_pt = {0.0, 0.0, 0.0, 0.0};
    const std::vector<double> outlier_pt = {4.8, 0.0, 0.0, 0.0};
    const double s_norm = hst.score_partial(normal_pt);
    const double s_anom = hst.score_partial(outlier_pt);
    EXPECT_TRUE(s_anom > s_norm);

    // score_partial state invariance.
    const auto snap = hst.save_snapshot();
    EXPECT_EQ(hst.score_partial(outlier_pt), s_anom);
    EXPECT_TRUE(hst.save_snapshot() == snap);

    // explain_partial rarity attribution (sums to 1.0, 0 hot-path allocs).
    std::vector<double> imp(kD, 0.0);
    {
        sad::ScopedHotPathGuard hp;
        hst.explain_partial(outlier_pt, imp);
        hp.verify_zero("HalfSpaceTrees explain_partial");
    }
    double imp_sum = 0.0;
    for (double v : imp) {
        EXPECT_TRUE(v >= 0.0);
        imp_sum += v;
    }
    EXPECT_NEAR(imp_sum, 1.0, 1e-12);

    // Deterministic replay test for exact explain_partial & TreeSHAP efficiency identity!
    // Tree depth 2 (3 internal nodes: root splits feat 0 at 0.0; left splits feat 1 at 0.0; right splits feat 1 at 0.0).
    {
        const std::vector<double> m2 = {-1.0, -1.0};
        const std::vector<double> M2 = {1.0, 1.0};
        sad::models::HalfSpaceTrees det_hst(m2, M2, 2, 1, 2, false, 0ULL);
        const std::vector<std::uint32_t> sa = {0u, 1u, 1u};
        const std::vector<double> sv = {0.0, 0.0, 0.0};
        det_hst.set_tree_params_for_replay(sa, sv);

        // Before fitting anything: explain_partial & score_explain_partial return zeros.
        std::vector<double> z_imp(2, 99.0), z_shap(2, 99.0);
        det_hst.explain_partial(std::vector<double>{0.5, 0.5}, z_imp);
        EXPECT_EQ(z_imp[0], 0.0);
        EXPECT_EQ(z_imp[1], 0.0);
        const double z_sc = det_hst.score_explain_partial(std::vector<double>{0.5, 0.5}, z_shap);
        EXPECT_EQ(z_sc, 0.0);
        EXPECT_EQ(z_shap[0], 0.0);
        EXPECT_EQ(z_shap[1], 0.0);

        // Fit 2 points in left-left (-0.5, -0.5) so window swaps: r_mass = [2, 2, 0, 2, 0, 0, 0].
        det_hst.fit_partial(std::vector<double>{-0.5, -0.5});
        det_hst.fit_partial(std::vector<double>{-0.5, -0.5});
        EXPECT_TRUE(!det_hst.is_first_window());

        // Query right-right (0.5, 0.5): path nodes = 0 (mass 2, feat 0), 2 (mass 0, feat 1), 6 (leaf mass 0).
        // Rarest internal node is node 2 (mass 0, feat 1) => imp = [0.0, 1.0].
        det_hst.explain_partial(std::vector<double>{0.5, 0.5}, z_imp);
        EXPECT_NEAR(z_imp[0], 0.0, 1e-12);
        EXPECT_NEAR(z_imp[1], 1.0, 1e-12);

        // Leaf values = [-2 - 2*2 - 2*4 = -14, -2 - 2*2 - 0 = -6, -2 - 0 - 0 = -2, -2 - 0 - 0 = -2].
        // Uniform-0.5 expected value E[f] = (-14 - 6 - 2 - 2) / 4 = -6.0.
        // For x = (0.5, 0.5), f(x) = -2.0, so sum(shap) MUST equal f(x) - E[f] = +4.0!
        const double sc_det = det_hst.score_explain_partial(std::vector<double>{0.5, 0.5}, z_shap);
        EXPECT_NEAR(sc_det, -2.0, 1e-12);
        EXPECT_NEAR(z_shap[0] + z_shap[1], 4.0, 1e-12);
        EXPECT_TRUE(z_shap[0] > z_shap[1]);
    }

    // TreeSHAP Algorithm 2 on depth-4 forest: verify 0 hot-path allocs and finite SHAP values.
    {
        sad::models::HalfSpaceTrees small_hst(mins, maxes, 50, 8, 4, true, 123ULL);
        for (std::size_t i = 0; i < 60; ++i) {
            small_hst.fit_partial(std::span<const double>(X.data() + i * kD, kD));
        }
        std::vector<double> shap(kD, 0.0);
        double sc_sh = 0.0;
        {
            sad::ScopedHotPathGuard hp;
            sc_sh = small_hst.score_explain_partial(outlier_pt, shap);
            hp.verify_zero("HalfSpaceTrees score_explain_partial TreeSHAP");
        }
        EXPECT_EQ(sc_sh, small_hst.score_partial(outlier_pt));
        for (double v : shap) {
            EXPECT_TRUE(std::isfinite(v));
        }
        // Anomalous feature 0 must have the largest SHAP contribution!
        for (std::size_t j = 1; j < kD; ++j) {
            EXPECT_TRUE(shap[0] > shap[j]);
        }
    }

    // Intra-forest ThreadPool parallelism (num_trees = 64) exact parity vs sequential!
    {
        sad::ThreadPool pool(4);
        sad::models::HalfSpaceTrees h_seq(mins, maxes, 100, 64, 6, true, 55ULL);
        sad::models::HalfSpaceTrees h_par(mins, maxes, 100, 64, 6, true, 55ULL);
        std::vector<double> b_seq(120, 0.0), b_par(120, 0.0);
        h_seq.fit_score_batch(X.data(), 120, kD, b_seq.data(), nullptr);
        h_par.fit_score_batch(X.data(), 120, kD, b_par.data(), &pool);
        for (std::size_t i = 0; i < 120; ++i) {
            EXPECT_NEAR(b_par[i], b_seq[i], 1e-12);
        }
        std::vector<double> sb_seq(64, 0.0), sb_par(64, 0.0);
        h_seq.score_batch(X.data(), 64, kD, sb_seq.data(), nullptr);
        h_par.score_batch(X.data(), 64, kD, sb_par.data(), &pool);
        for (std::size_t i = 0; i < 64; ++i) {
            EXPECT_NEAR(sb_par[i], sb_seq[i], 1e-12);
        }
    }

    // Hard depth ceiling & memory budget enforcement.
    EXPECT_SAD_ERROR(
        sad::models::HalfSpaceTrees(mins, maxes, 100, 1, 63),
        sad::SadError::TreeDepthExceeded);
    EXPECT_SAD_ERROR(
        sad::models::HalfSpaceTrees(mins, maxes, 100, 25, 15, true, 0ULL, 1024ULL),
        sad::SadError::OutOfMemory);

    // Snapshot roundtrip & rejection of forged OOB split_att.
    sad::models::HalfSpaceTrees hst_loaded(mins, maxes, 10, 1, 2, false, 1ULL);
    hst_loaded.load_snapshot(snap);
    EXPECT_EQ(hst_loaded.score_partial(outlier_pt), s_anom);
    EXPECT_EQ(hst_loaded.step(), hst.step());

    // Forge snapshot with split_att = 999 (OOB) + valid checksum.
    {
        sad::SnapshotWriter w(1);
        w.write_u32(sad::models::HalfSpaceTrees::kModelTag);
        w.write_u64(10);   // window_size
        w.write_u64(1);    // num_trees
        w.write_u64(2);    // max_depth (3 splits, 7 nodes)
        w.write_bool(false);
        w.write_u64(0);
        w.write_bool(true);
        w.write_u64(0);
        w.write_vector(std::vector<double>{0.0, 0.0});
        w.write_vector(std::vector<double>{1.0, 1.0});
        w.write_vector(std::vector<std::uint32_t>{0u, 999u, 0u});  // OOB split_att!
        w.write_vector(std::vector<double>{0.5, 0.5, 0.5});
        w.write_vector(std::vector<std::uint32_t>(7, 0u));
        w.write_vector(std::vector<std::uint32_t>(7, 0u));
        const auto forged = w.finalize();
        EXPECT_SAD_ERROR(hst_loaded.load_snapshot(forged), sad::SadError::SerializationCorrupt);
    }
}

// ============================================================================
// 3. RobustRandomCutForest Tests
// ============================================================================

void test_rrcf() {
    std::cout << "[TEST] RRCF (SlabPool handles, shingling, eviction, cycle reject, 0-alloc)...\n";
    constexpr std::size_t kD = 3;
    constexpr std::size_t kN = 400;
    const auto X = make_stream(kN, kD, 303ULL, 18.0);

    // Test with shingle_size=4 and time_decay=0.01 + high eviction churn (tree_size=32).
    sad::models::RobustRandomCutForest rrcf(40, 4, 32, 0.01, 1337ULL);

    // Warmup: first shingle_size - 1 = 3 points must score 0.0 and not advance index_!
    for (std::size_t i = 0; i < 3; ++i) {
        const std::span<const double> row(X.data() + i * kD, kD);
        EXPECT_EQ(rrcf.score_partial(row), 0.0);
        rrcf.fit_partial(row);
        EXPECT_EQ(rrcf.index(), 0ULL);
    }

    // Point 3 triggers first full shingle allocation (SlabPool + bboxes).
    const double s3 = rrcf.fit_score_partial(std::span<const double>(X.data() + 3 * kD, kD));
    EXPECT_EQ(s3, 0.0);  // Forest was empty before fitting point 3
    EXPECT_EQ(rrcf.index(), 1ULL);

    // Steady-state high-churn eviction & insertion MUST have ZERO hot-path heap allocations!
    std::vector<double> scores(kN, 0.0);
    {
        sad::ScopedHotPathGuard hp;
        for (std::size_t i = 4; i < kN; ++i) {
            scores[i] = rrcf.fit_score_partial(std::span<const double>(X.data() + i * kD, kD));
        }
        hp.verify_zero("RRCF steady-state eviction & insertion");
    }

    // Verify duplicate point handling & eviction stability.
    const std::vector<double> dup_pt = {0.25, -0.5, 0.75};
    {
        sad::ScopedHotPathGuard hp;
        for (int i = 0; i < 20; ++i) {
            (void)rrcf.fit_score_partial(dup_pt);
        }
        hp.verify_zero("RRCF duplicate insert/evict");
    }

    // Verify outlier scores much higher than normal point.
    const std::vector<double> normal_pt = {0.0, 0.0, 0.0};
    const std::vector<double> outlier_pt = {25.0, -25.0, 25.0};
    const double sn1 = rrcf.score_partial(normal_pt);
    const double sn2 = rrcf.score_partial(normal_pt);
    const double so1 = rrcf.score_partial(outlier_pt);
    const double so2 = rrcf.score_partial(outlier_pt);
    // score_partial MUST restore RNG state so repeated calls are bit-identical!
    EXPECT_EQ(sn1, sn2);
    EXPECT_EQ(so1, so2);
    EXPECT_TRUE(so1 > sn1 + 2.0);

    // Snapshot round-trip preserves exact scores & RNG continuation.
    const auto snap = rrcf.save_snapshot();
    sad::models::RobustRandomCutForest rrcf_loaded(4, 1, 8, 0.0, 99ULL);
    rrcf_loaded.load_snapshot(snap);
    EXPECT_EQ(rrcf_loaded.score_partial(outlier_pt), so1);
    EXPECT_EQ(rrcf_loaded.score_partial(normal_pt), sn1);
    EXPECT_EQ(rrcf_loaded.live_nodes(), rrcf.live_nodes());

    // Hostile snapshot with a 2-cycle (0 -> 1 -> 0) and valid checksum MUST throw CycleDetected!
    {
        sad::SnapshotWriter w(1);
        w.write_u32(sad::models::RobustRandomCutForest::kModelTag);
        w.write_u64(1);     // num_trees
        w.write_u64(1);     // shingle_size
        w.write_u64(4);     // tree_size
        w.write_f64(0.0);   // time_decay
        w.write_u64(0);     // seed
        w.write_u64(2);     // index
        w.write_bool(false);
        w.write_u64(2);     // input_dim
        w.write_u64(2);     // shingle_dim
        w.write_u64(0);     // shingle_count
        w.write_u64(0);     // shingle_head
        w.write_vector(std::vector<double>{});  // shingle_data
        // RNG state
        w.write_u64(0); w.write_u64(1); w.write_u64(0); w.write_u64(1);
        w.write_f64(0.0); w.write_bool(false);
        // 2 nodes forming cycle: 0.left = 1, 1.left = 0!
        w.write_u64(2);
        w.write_vector(std::vector<std::uint32_t>{0u});
        w.write_vector(std::vector<std::uint32_t>{1u, 0u});
        w.write_vector(std::vector<std::uint32_t>{sad::kInvalidIndex, sad::kInvalidIndex});
        w.write_vector(std::vector<std::uint32_t>{sad::kInvalidIndex, 0u});
        w.write_vector(std::vector<std::uint32_t>{sad::kInvalidIndex, sad::kInvalidIndex});
        w.write_vector(std::vector<std::int32_t>{0, 0});
        w.write_vector(std::vector<std::int32_t>{2, 1});
        w.write_vector(std::vector<double>{0.0, 0.0});
        w.write_vector(std::vector<double>{0.0, 0.0, 0.0, 0.0});
        w.write_vector(std::vector<double>{1.0, 1.0, 1.0, 1.0});
        w.write_u64(0);
        const auto cyclic_blob = w.finalize();
        EXPECT_SAD_ERROR(rrcf_loaded.load_snapshot(cyclic_blob), sad::SadError::CycleDetected);
    }

    // Tier-2 ReplayRng structural test on 1-tree RRCF.
    {
        sad::models::RobustRandomCutForest r_rep(1, 1, 8, 0.0, 0ULL);
        sad::ReplayRng tape(sad::ReplayRng::Mode::TaggedOrder);
        // Point 0: [0.0, 0.0] -> 1 gumbel draw (empty root insert, no cut draw)
        tape.push_gumbel(0.5);
        const double p0[2] = {0.0, 0.0};
        r_rep.fit_partial_with_rng(p0, tape);
        // Point 1: [2.0, 0.0] -> 1 gumbel draw + 1 cut uniform (single active tree)
        tape.push_gumbel(0.8);
        tape.push_uniform(0.5);  // r = 0.5 * 2.0 = 1.0 -> dim 0, cut = 1.0
        const double p1[2] = {2.0, 0.0};
        r_rep.fit_partial_with_rng(p1, tape);
        // Score Point 2: [10.0, 0.0] -> cut at root [0, 2] U [10] => span 10, u=0.2 => r=2.0 => cut=8.0 >= 2.0 (stops at root, count=2)
        tape.push_uniform(0.2);
        const double p2[2] = {10.0, 0.0};
        const double sc = r_rep.score_partial_with_rng(p2, tape);
        tape.assert_exhausted();
        EXPECT_EQ(sc, 2.0);
    }
}

// ============================================================================
// 4. ExactStorm Tests
// ============================================================================

void test_exact_storm() {
    std::cout << "[TEST] ExactStorm (auto-calibrator, SIMD/AMX & Metal batch, cap, 0-alloc)...\n";
    constexpr std::size_t kD = 6;
    constexpr std::size_t kN = 400;
    const auto X = make_stream(kN, kD, 404ULL, 15.0);

    sad::models::ExactStorm es_seq(128, std::nullopt, 64, 0.05, 0);
    sad::models::ExactStorm es_batch(128, std::nullopt, 64, 0.05, 0);

    // Run through calibration (first 64 points), then prove 0 hot-path allocations!
    std::vector<double> s_seq(kN, 0.0);
    for (std::size_t i = 0; i < 64; ++i) {
        s_seq[i] = es_seq.fit_score_partial(std::span<const double>(X.data() + i * kD, kD));
    }
    EXPECT_EQ(s_seq[0], 1.0);
    EXPECT_EQ(s_seq[1], 1.0);
    EXPECT_TRUE(es_seq.radius().has_value());

    // Snapshot during & after calibration.
    {
        sad::models::ExactStorm es_mid(128, std::nullopt, 64, 0.05, 0);
        for (std::size_t i = 0; i < 20; ++i) {
            es_mid.fit_partial(std::span<const double>(X.data() + i * kD, kD));
        }
        const auto mid_snap = es_mid.save_snapshot();
        sad::models::ExactStorm es_mid_restored(10, 1.0);
        es_mid_restored.load_snapshot(mid_snap);
        for (std::size_t i = 20; i < 80; ++i) {
            const std::span<const double> row(X.data() + i * kD, kD);
            EXPECT_NEAR(es_mid.fit_score_partial(row), es_mid_restored.fit_score_partial(row), 1e-12);
        }
    }

    {
        sad::ScopedHotPathGuard hp;
        for (std::size_t i = 64; i < kN; ++i) {
            s_seq[i] = es_seq.fit_score_partial(std::span<const double>(X.data() + i * kD, kD));
        }
        hp.verify_zero("ExactStorm post-calibration steady-state");
    }

    // fit_score_batch exact parity!
    std::vector<double> s_batch(kN, 0.0);
    es_batch.fit_score_batch(X.data(), kN, kD, s_batch.data());
    for (std::size_t i = 0; i < kN; ++i) {
        EXPECT_NEAR(s_batch[i], s_seq[i], 1e-12);
    }

    // score_batch CPU float64 vs score_partial exact equality, and Metal f32 parity.
    std::vector<double> sb_cpu(64, 0.0), sb_metal(64, 0.0);
    es_seq.score_batch(X.data(), 64, kD, sb_cpu.data(), false);
    es_seq.score_batch(X.data(), 64, kD, sb_metal.data(), true);
    for (std::size_t i = 0; i < 64; ++i) {
        const double sp = es_seq.score_partial(std::span<const double>(X.data() + i * kD, kD));
        EXPECT_NEAR(sb_cpu[i], sp, 1e-12);
        EXPECT_NEAR(sb_metal[i], sp, 0.02);
    }

    // Outlier gets score ~ 1.0 while normal center gets lower score.
    const std::vector<double> center(kD, 0.0);
    const std::vector<double> far_pt(kD, 20.0);
    EXPECT_TRUE(es_seq.score_partial(far_pt) > es_seq.score_partial(center));
    EXPECT_EQ(es_seq.score_partial(far_pt), 1.0);

    // DoS neighbor cap test.
    sad::models::ExactStorm es_capped(100, 100.0, 10, 0.05, 5);
    for (std::size_t i = 0; i < 50; ++i) {
        es_capped.fit_partial(center);
    }
    // 50 identical points in window, cap = 5 => score = 1.0 - 5/50 = 0.9
    EXPECT_NEAR(es_capped.score_partial(center), 0.9, 1e-12);

    // Snapshot round-trip.
    const auto snap = es_seq.save_snapshot();
    sad::models::ExactStorm es_loaded(16, 1.0);
    es_loaded.load_snapshot(snap);
    EXPECT_EQ(es_loaded.score_partial(center), es_seq.score_partial(center));
    EXPECT_EQ(es_loaded.count(), es_seq.count());
}

// ============================================================================
// 5. PEWMA & MedianAbsoluteDeviation Tests
// ============================================================================

void test_univariate_models() {
    std::cout << "[TEST] PEWMA & MedianAbsoluteDeviation (exact formulas, snapshot, 0-alloc)...\n";

    // --- PEWMA ---
    {
        sad::models::PEWMA pewma(0.99, 1.0, 14);
        EXPECT_EQ(pewma.score_partial(5.0), 0.0);  // Before first value: variance = 0

        sad::Pcg64Rng rng(505ULL);
        std::vector<double> stream(300);
        for (std::size_t i = 0; i < stream.size(); ++i) {
            stream[i] = rng.normal(10.0, 1.0);
        }
        stream[250] = 30.0;  // +20 sigma spike!

        std::vector<double> scores(stream.size(), 0.0);
        {
            sad::ScopedHotPathGuard hp;
            for (std::size_t i = 0; i < stream.size(); ++i) {
                scores[i] = pewma.fit_score_partial(stream[i]);
            }
            hp.verify_zero("PEWMA fit_score_partial");
        }
        EXPECT_TRUE(scores[250] > 10.0);
        EXPECT_TRUE(scores[249] < 5.0);

        // Batch parity.
        sad::models::PEWMA pewma_b(0.99, 1.0, 14);
        std::vector<double> b_scores(stream.size(), 0.0);
        pewma_b.fit_score_batch(stream.data(), stream.size(), b_scores.data());
        for (std::size_t i = 0; i < stream.size(); ++i) {
            EXPECT_EQ(b_scores[i], scores[i]);
        }

        // Snapshot round-trip + NaN rejection + univariate dim check.
        const auto snap = pewma.save_snapshot();
        sad::models::PEWMA pewma_l;
        pewma_l.load_snapshot(snap);
        EXPECT_EQ(pewma_l.score_partial(15.0), pewma.score_partial(15.0));

        EXPECT_SAD_ERROR(
            pewma.fit_partial(std::numeric_limits<double>::quiet_NaN()),
            sad::SadError::NonFiniteInput);
        const double two_d[2] = {1.0, 2.0};
        EXPECT_SAD_ERROR(pewma.fit_partial(two_d), sad::SadError::DimensionMismatch);
    }

    // --- MedianAbsoluteDeviation ---
    {
        // Exact analytical check: window [1, 2, 3, 4, 5] -> median = 3, abs devs = [2, 1, 0, 1, 2] -> MAD = 1.
        sad::models::MedianAbsoluteDeviation mad(5, false, 1.4826);
        EXPECT_EQ(mad.score_partial(10.0), 0.0);  // empty window
        const double vals[5] = {5.0, 1.0, 4.0, 2.0, 3.0};
        for (double v : vals) mad.fit_partial(v);
        EXPECT_NEAR(mad.score_partial(6.0), (6.0 - 3.0) / 1.4826, 1e-12);
        EXPECT_NEAR(mad.score_partial(0.0), (0.0 - 3.0) / 1.4826, 1e-12);

        // Even window check: [1, 2, 4, 10] -> median = 3, abs devs = [2, 1, 1, 7] -> sorted [1, 1, 2, 7] -> MAD = 1.5.
        sad::models::MedianAbsoluteDeviation mad_even(4, true, 1.0);
        for (double v : {10.0, 1.0, 4.0, 2.0}) mad_even.fit_partial(v);
        EXPECT_NEAR(mad_even.score_partial(9.0), (9.0 - 3.0) / 1.5, 1e-12);

        // Constant window check -> MAD = 0 -> divides by 1e-10!
        sad::models::MedianAbsoluteDeviation mad_const(4, true, 1.4826);
        for (int i = 0; i < 4; ++i) mad_const.fit_partial(7.0);
        EXPECT_NEAR(mad_const.score_partial(8.0), 1.0 / 1e-10, 1e-2);

        // Sliding eviction + 0 hot-path allocations + batch parity + snapshot.
        sad::models::MedianAbsoluteDeviation mad_stream(64, true, 1.4826);
        sad::models::MedianAbsoluteDeviation mad_batch(64, true, 1.4826);
        sad::Pcg64Rng rng(606ULL);
        std::vector<double> data(300);
        for (double& v : data) v = rng.normal(0.0, 1.0);
        data[200] = 20.0;

        std::vector<double> s_seq(data.size(), 0.0), s_bat(data.size(), 0.0);
        {
            sad::ScopedHotPathGuard hp;
            for (std::size_t i = 0; i < data.size(); ++i) {
                s_seq[i] = mad_stream.fit_score_partial(data[i]);
            }
            hp.verify_zero("MAD steady-state fit_score_partial");
        }
        mad_batch.fit_score_batch(data.data(), data.size(), s_bat.data());
        for (std::size_t i = 0; i < data.size(); ++i) {
            EXPECT_EQ(s_seq[i], s_bat[i]);
        }
        EXPECT_TRUE(s_seq[200] > 10.0);

        const auto snap = mad_stream.save_snapshot();
        sad::models::MedianAbsoluteDeviation mad_loaded(10);
        mad_loaded.load_snapshot(snap);
        EXPECT_EQ(mad_loaded.score_partial(5.5), mad_stream.score_partial(5.5));
        EXPECT_EQ(mad_loaded.count(), mad_stream.count());
    }
}

// ============================================================================
// 6. Multi-Stream Concurrency (TSan target) & BusyGuard Verification
// ============================================================================

void test_multi_stream_and_concurrency() {
    std::cout << "[TEST] Multi-stream parallel execution (all 6 models) + BusyGuard...\n";

    sad::ThreadPool pool(4);
    constexpr std::size_t kStreams = 8;
    constexpr std::size_t kN = 160;
    constexpr std::size_t kD = 4;

    std::vector<double> seq_checksums(kStreams, 0.0);
    std::vector<double> par_checksums(kStreams, 0.0);

    auto run_stream = [&](std::size_t s) -> double {
        const auto X = make_stream(kN, kD, 9000ULL + s, 10.0);
        const std::vector<double> mins(kD, -5.0);
        const std::vector<double> maxes(kD, 5.0);

        sad::models::LODA loda(8, 24, 64, 100ULL + s);
        sad::models::HalfSpaceTrees hst(mins, maxes, 50, 12, 6, true, 200ULL + s);
        sad::models::RobustRandomCutForest rrcf(16, 2, 24, 0.0, 300ULL + s);
        sad::models::ExactStorm es(64, std::nullopt, 32, 0.05);
        sad::models::PEWMA pewma(0.99, 1.0, 14);
        sad::models::MedianAbsoluteDeviation mad(32, true, 1.4826);

        double acc = 0.0;
        for (std::size_t i = 0; i < kN; ++i) {
            const std::span<const double> row(X.data() + i * kD, kD);
            acc += loda.fit_score_partial(row);
            acc += hst.fit_score_partial(row);
            acc += rrcf.fit_score_partial(row);
            acc += es.fit_score_partial(row);
            acc += pewma.fit_score_partial(row[0]);
            acc += mad.fit_score_partial(row[0]);
        }
        return acc;
    };

    for (std::size_t s = 0; s < kStreams; ++s) {
        seq_checksums[s] = run_stream(s);
    }
    sad::run_multi_stream(pool, kStreams, [&](std::size_t s) {
        par_checksums[s] = run_stream(s);
    });
    for (std::size_t s = 0; s < kStreams; ++s) {
        EXPECT_NEAR(par_checksums[s], seq_checksums[s], 1e-10);
    }

    // BusyGuard concurrent-access rejection test on a live heavy model (HST).
    {
        const std::vector<double> mins(4, -5.0), maxes(4, 5.0);
        sad::models::HalfSpaceTrees shared_hst(mins, maxes, 100, 32, 10, true, 42ULL);
        const auto X = make_stream(400, 4, 707ULL);
        std::vector<double> out(400, 0.0);

        std::atomic<bool> start{false};
        std::atomic<bool> saw_concurrent_err{false};

        std::thread t1([&]() {
            while (!start.load(std::memory_order_acquire)) {}
            for (int r = 0; r < 20; ++r) {
                try {
                    shared_hst.fit_score_batch(X.data(), 400, 4, out.data());
                } catch (const sad::SadException& ex) {
                    if (ex.code() == sad::SadError::ConcurrentAccess) {
                        saw_concurrent_err.store(true, std::memory_order_release);
                    }
                }
            }
        });
        std::thread t2([&]() {
            while (!start.load(std::memory_order_acquire)) {}
            const double pt[4] = {1.0, 2.0, 3.0, 4.0};
            for (int r = 0; r < 2000; ++r) {
                try {
                    (void)shared_hst.score_partial(pt);
                } catch (const sad::SadException& ex) {
                    if (ex.code() == sad::SadError::ConcurrentAccess) {
                        saw_concurrent_err.store(true, std::memory_order_release);
                    }
                }
            }
        });

        start.store(true, std::memory_order_release);
        t1.join();
        t2.join();
        EXPECT_TRUE(saw_concurrent_err.load(std::memory_order_acquire));
    }
}

}  // namespace

int main() {
    test_loda();
    test_half_space_trees();
    test_rrcf();
    test_exact_storm();
    test_univariate_models();
    test_multi_stream_and_concurrency();

    if (g_failures != 0) {
        std::cerr << "\n[SUMMARY] FAILED with " << g_failures << " failure(s).\n";
        return 1;
    }
    std::cout << "\n[SUMMARY] ALL M1 FLAGSHIP MODEL TESTS PASSED!\n";
    return 0;
}
