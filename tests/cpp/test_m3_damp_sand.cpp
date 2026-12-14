#include <sad/fft.hpp>
#include <sad/models/damp.hpp>
#include <sad/models/sand.hpp>
#include <sad/rng.hpp>

#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

template <typename Fn>
void check_throws(Fn&& fn, sad::SadError expected, const char* expr, int line) {
    try {
        fn();
        std::cerr << "FAIL line " << line << ": expected exception (" << sad::error_name(expected)
                  << ") for " << expr << "\n";
        ++g_failures;
    } catch (const sad::SadException& e) {
        if (e.code() != expected) {
            std::cerr << "FAIL line " << line << ": wrong error code " << sad::error_name(e.code())
                      << " (expected " << sad::error_name(expected) << ") for " << expr << "\n";
            ++g_failures;
        }
    } catch (...) {
        std::cerr << "FAIL line " << line << ": unexpected non-SadException for " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK_THROWS(fn, err) check_throws((fn), (err), #fn, __LINE__)

// ============================================================================
// 1. FFT & Symmetric Eigensolver Tests
// ============================================================================

void test_fft_roundtrip_and_parity() {
    sad::Pcg64Rng rng(12345ULL);
    const std::vector<std::size_t> sizes = {1, 2, 4, 8, 16, 64, 256, 1024};

    for (std::size_t n : sizes) {
        std::vector<double> x(n);
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = rng.normal(0.5, 2.0);
        }
        const std::size_t spec_len = (n >> 1u) + 1;
        std::vector<std::complex<double>> spec_fast(spec_len);
        std::vector<std::complex<double>> spec_scalar(spec_len);

        sad::rfft_f64(x.data(), n, spec_fast.data());
        sad::rfft_f64_scalar(x.data(), n, spec_scalar.data());

        double max_spec_err = 0.0;
        for (std::size_t k = 0; k < spec_len; ++k) {
            max_spec_err = std::max(max_spec_err, std::abs(spec_fast[k] - spec_scalar[k]));
        }
        CHECK(max_spec_err < 1e-12);

        std::vector<double> rec_fast(n);
        std::vector<double> rec_scalar(n);
        sad::irfft_f64(spec_fast.data(), n, rec_fast.data());
        sad::irfft_f64_scalar(spec_scalar.data(), n, rec_scalar.data());

        double max_rec_fast = 0.0;
        double max_rec_scalar = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            max_rec_fast = std::max(max_rec_fast, std::abs(rec_fast[i] - x[i]));
            max_rec_scalar = std::max(max_rec_scalar, std::abs(rec_scalar[i] - x[i]));
        }
        CHECK(max_rec_fast < 1e-12);
        CHECK(max_rec_scalar < 1e-12);
    }

    // Cross-correlation parity against naive O(m^2) linear cross-correlation.
    const std::size_t m = 37;
    const std::size_t fft_n = sad::next_pow2(2 * m);
    const std::size_t spec_len = (fft_n >> 1u) + 1;
    std::vector<double> a(m), b(m);
    for (std::size_t i = 0; i < m; ++i) {
        a[i] = rng.normal();
        b[i] = rng.normal();
    }
    std::vector<double> a_pad(fft_n, 0.0), b_pad(fft_n, 0.0);
    std::copy(a.begin(), a.end(), a_pad.begin());
    std::copy(b.begin(), b.end(), b_pad.begin());
    std::vector<std::complex<double>> fa(spec_len), fb(spec_len), prod(spec_len);
    sad::rfft_f64(a_pad.data(), fft_n, fa.data());
    sad::rfft_f64(b_pad.data(), fft_n, fb.data());
    for (std::size_t k = 0; k < spec_len; ++k) {
        prod[k] = fa[k] * std::conj(fb[k]);
    }
    std::vector<double> cc(fft_n);
    sad::irfft_f64(prod.data(), fft_n, cc.data());

    double max_cc_err = 0.0;
    for (std::ptrdiff_t s = -static_cast<std::ptrdiff_t>(m - 1);
         s <= static_cast<std::ptrdiff_t>(m - 1);
         ++s) {
        double exact = 0.0;
        for (std::ptrdiff_t t = 0; t < static_cast<std::ptrdiff_t>(m); ++t) {
            const std::ptrdiff_t idx = t + s;
            if (idx >= 0 && idx < static_cast<std::ptrdiff_t>(m)) {
                exact += a[static_cast<std::size_t>(idx)] * b[static_cast<std::size_t>(t)];
            }
        }
        const std::size_t c_idx = (s < 0)
                                      ? static_cast<std::size_t>(static_cast<std::ptrdiff_t>(fft_n) + s)
                                      : static_cast<std::size_t>(s);
        max_cc_err = std::max(max_cc_err, std::abs(cc[c_idx] - exact));
    }
    CHECK(max_cc_err < 1e-12);
}

void test_largest_eigenvector_sym() {
    sad::Pcg64Rng rng(999ULL);
    const std::vector<std::size_t> dims = {1, 2, 4, 8, 16, 32};

    for (std::size_t m : dims) {
        // Construct random symmetric positive-definite-ish matrix M = A^T A + diag.
        std::vector<double> A(m * m);
        for (double& v : A) {
            v = rng.normal();
        }
        std::vector<double> M(m * m, 0.0);
        for (std::size_t r = 0; r < m; ++r) {
            for (std::size_t c = 0; c < m; ++c) {
                double sum = 0.0;
                for (std::size_t k = 0; k < m; ++k) {
                    sum += A[k * m + r] * A[k * m + c];
                }
                M[r * m + c] = sum;
            }
            M[r * m + r] += static_cast<double>(r + 1) * 0.5;
        }

        std::vector<double> v_fast(m, 0.0);
        std::vector<double> v_jacobi(m, 0.0);
        sad::largest_eigenvector_sym_f64(M.data(), m, v_fast.data());
        sad::largest_eigenvector_sym_f64_jacobi(M.data(), m, v_jacobi.data());

        auto verify_eigenpair = [&](const std::vector<double>& v) -> double {
            double norm_sq = 0.0;
            for (double x : v) norm_sq += x * x;
            CHECK(std::abs(std::sqrt(norm_sq) - 1.0) < 1e-12);

            std::vector<double> mv(m, 0.0);
            double lambda = 0.0;
            for (std::size_t r = 0; r < m; ++r) {
                double s = 0.0;
                for (std::size_t c = 0; c < m; ++c) {
                    s += M[r * m + c] * v[c];
                }
                mv[r] = s;
                lambda += v[r] * s;
            }
            double res_sq = 0.0;
            for (std::size_t r = 0; r < m; ++r) {
                const double d = mv[r] - lambda * v[r];
                res_sq += d * d;
            }
            CHECK(std::sqrt(res_sq) < 1e-11);
            return lambda;
        };

        const double lam_fast = verify_eigenpair(v_fast);
        const double lam_jacobi = verify_eigenpair(v_jacobi);
        CHECK(std::abs(lam_fast - lam_jacobi) < 1e-11);
    }
}

// ============================================================================
// 2. DAMP Tests
// ============================================================================

void test_damp_validation_and_constant_subsequences() {
    using sad::models::DAMP;
    CHECK_THROWS(([&]() { DAMP d(1); }), sad::SadError::InvalidArgument);
    CHECK_THROWS(([&]() { DAMP d(8, 6); }), sad::SadError::InvalidArgument);
    CHECK_THROWS(([&]() { DAMP d(8, 100, 10); }), sad::SadError::InvalidArgument);

    DAMP d(4, 50, 6);
    CHECK(d.window_length() == 4);
    CHECK(d.history_size() == 50);
    CHECK(d.probationary_period() == 6);
    CHECK(d.initial_prefix() == 4);

    CHECK_THROWS(([&]() { d.fit_partial(std::numeric_limits<double>::quiet_NaN()); }),
                 sad::SadError::NonFiniteInput);
    CHECK_THROWS(([&]() { (void)d.score_partial(std::numeric_limits<double>::infinity()); }),
                 sad::SadError::NonFiniteInput);
    const std::vector<double> two_d = {1.0, 2.0};
    CHECK_THROWS(([&]() { d.fit_partial(std::span<const double>(two_d)); }),
                 sad::SadError::DimensionMismatch);

    // Constant stream: warmup returns 0.0, post-warmup constant vs constant returns 0.0.
    for (int i = 0; i < 6; ++i) {
        CHECK(d.fit_score_partial(5.0) == 0.0);
    }
    CHECK(d.fit_score_partial(5.0) == 0.0);
    CHECK(d.fit_score_partial(5.0) == 0.0);

    // Non-constant query against all-constant history -> exact sqrt(window_length) = 2.0.
    const double s_nonconst = d.score_partial(10.0);
    CHECK(std::abs(s_nonconst - std::sqrt(4.0)) < 1e-12);
}

void test_damp_anomaly_fft_and_snapshot() {
    using sad::models::DAMP;

    // Test both small window (SIMD dot path) and larger window (FFT cross-correlation path).
    for (std::size_t wl : {std::size_t{8}, std::size_t{20}}) {
        const std::size_t history = 128;
        DAMP model(wl, history);
        DAMP ref_model(wl, history);

        const std::size_t total = 350;
        const std::size_t anomaly_pos = 240;
        std::vector<double> series(total);
        for (std::size_t t = 0; t < total; ++t) {
            series[t] = std::sin(2.0 * 3.14159265358979323846 * static_cast<double>(t) /
                                 static_cast<double>(wl));
        }
        // Inject sharp shape discord.
        for (std::size_t k = 0; k < wl / 2; ++k) {
            series[anomaly_pos + k] = (k % 2 == 0) ? 4.0 : -4.0;
        }

        double max_normal_score = 0.0;
        double max_anomaly_score = 0.0;
        for (std::size_t t = 0; t < total; ++t) {
            const double s_before = ref_model.score_partial(series[t]);
            ref_model.fit_partial(series[t]);
            const double s_fused = model.fit_score_partial(series[t]);
            CHECK(std::abs(s_before - s_fused) < 1e-12);

            if (t < model.probationary_period()) {
                CHECK(s_fused == 0.0);
            } else if (t >= anomaly_pos && t < anomaly_pos + wl) {
                max_anomaly_score = std::max(max_anomaly_score, s_fused);
            } else if (t > model.probationary_period() + wl && t < anomaly_pos - 1) {
                max_normal_score = std::max(max_normal_score, s_fused);
            }
        }
        CHECK(max_anomaly_score > max_normal_score + 1.0);
        CHECK(model.best_so_far() >= max_anomaly_score - 1e-12);

        // Snapshot round-trip after ring buffer wraparound (total=350 > cap=history+wl-1).
        const auto snap = model.save_snapshot();
        DAMP restored(2, 10);
        restored.load_snapshot(snap);
        CHECK(restored.window_length() == model.window_length());
        CHECK(restored.history_size() == model.history_size());
        CHECK(restored.num_values() == model.num_values());
        CHECK(restored.best_so_far() == model.best_so_far());

        for (std::size_t t = 0; t < 20; ++t) {
            const double v = std::cos(static_cast<double>(t) * 0.37);
            const double s1 = model.fit_score_partial(v);
            const double s2 = restored.fit_score_partial(v);
            CHECK(std::abs(s1 - s2) < 1e-12);
        }

        // Batch API parity.
        std::vector<double> batch_in = {0.1, 0.2, 0.5, -0.3, 1.2};
        std::vector<double> batch_out(batch_in.size(), 0.0);
        model.score_batch(batch_in.data(), batch_in.size(), batch_out.data());
        for (std::size_t i = 0; i < batch_in.size(); ++i) {
            CHECK(std::abs(batch_out[i] - model.score_partial(batch_in[i])) < 1e-12);
        }

        // Snapshot corruption rejection.
        auto bad = snap;
        bad.back() ^= 0xFFu;
        CHECK_THROWS(([&]() { restored.load_snapshot(bad); }), sad::SadError::SerializationCorrupt);
        auto truncated = std::vector<std::uint8_t>(snap.begin(), snap.begin() + 10);
        CHECK_THROWS(([&]() { restored.load_snapshot(truncated); }),
                     sad::SadError::SerializationCorrupt);
    }
}

// ============================================================================
// 3. SAND Tests
// ============================================================================

void test_sand_validation_and_replay_rng() {
    using sad::models::SAND;

    CHECK_THROWS(([&]() { SAND s(1); }), sad::SadError::InvalidArgument);
    CHECK_THROWS(([&]() { SAND s(8, 8); }), sad::SadError::InvalidArgument);
    CHECK_THROWS(([&]() { SAND s(8, 16, 0, 64); }), sad::SadError::InvalidArgument);
    CHECK_THROWS(([&]() { SAND s(8, 16, 4, 18); }), sad::SadError::InvalidArgument);
    CHECK_THROWS(([&]() { SAND s(8, 16, 4, 64, 1.5); }), sad::SadError::InvalidArgument);
    CHECK_THROWS(([&]() { SAND s(8, 16, 4, 64, 0.5, 1.0); }), sad::SadError::InvalidArgument);
    CHECK_THROWS(([&]() { SAND s(8, 16, 4, 64, 0.5, -0.1); }), sad::SadError::InvalidArgument);

    // Tier-2 ReplayRng structural parity: exact randint(k) draw count per batch.
    const std::size_t sl = 6;
    const std::size_t cl = 12;
    const std::size_t k = 3;
    const std::size_t bs = 40;
    const std::size_t n_sub = bs - cl + 1;

    sad::ReplayRng tape1;
    sad::ReplayRng tape2;
    sad::Pcg64Rng gen(777ULL);
    for (std::size_t i = 0; i < n_sub; ++i) {
        const std::int64_t lbl = gen.randint(static_cast<std::int64_t>(k));
        tape1.push_int(lbl);
        tape2.push_int(lbl);
    }

    SAND m1(sl, cl, k, bs, 0.5, std::nullopt, 1);
    SAND m2(sl, cl, k, bs, 0.5, std::nullopt, 999);

    for (std::size_t t = 0; t < bs; ++t) {
        const double v = std::sin(static_cast<double>(t) * 0.4) + 0.05 * static_cast<double>(t % 3);
        const double s1 = m1.fit_score_partial_with_rng(v, tape1);
        const double s2 = m2.fit_score_partial_with_rng(v, tape2);
        CHECK(s1 == 0.0);  // Warmup before first batch completes.
        CHECK(s2 == 0.0);
    }
    tape1.assert_exhausted();
    tape2.assert_exhausted();

    CHECK(m1.num_centroids() >= 1);
    CHECK(m1.num_centroids() == m2.num_centroids());
    CHECK(std::abs(m1.mean() - m2.mean()) < 1e-12);
    CHECK(std::abs(m1.stddev() - m2.stddev()) < 1e-12);

    // Subsequent scores must be bit-identical despite different internal seeds.
    for (std::size_t t = 0; t < 15; ++t) {
        const double v = std::cos(static_cast<double>(t) * 0.5);
        const double s1 = m1.score_partial(v);
        const double s2 = m2.score_partial(v);
        CHECK(std::abs(s1 - s2) < 1e-12);
    }
}

void test_sand_anomaly_pruning_snapshot_and_busy() {
    using sad::models::SAND;

    const std::size_t sl = 8;
    const std::size_t cl = 16;
    const std::size_t k = 3;
    const std::size_t bs = 80;

    SAND model(sl, cl, k, bs, 0.5, std::nullopt, 42ULL);
    SAND pruned(sl, cl, k, bs, 0.5, 0.45, 42ULL);

    // Feed 2 normal periodic batches.
    for (std::size_t t = 0; t < 2 * bs; ++t) {
        const double v = std::sin(2.0 * 3.14159265358979323846 * static_cast<double>(t) / 16.0);
        (void)model.fit_score_partial(v);
        (void)pruned.fit_score_partial(v);
    }

    CHECK(model.num_centroids() >= 1);
    CHECK(pruned.num_centroids() >= 1);
    CHECK(pruned.num_centroids() <= 2);  // min_weight=0.45 keeps at most floor(1/0.45)=2 clusters.

    double w_sum = 0.0;
    for (double w : model.weights()) w_sum += w;
    CHECK(std::abs(w_sum - 1.0) < 1e-12);

    double pw_sum = 0.0;
    for (double w : pruned.weights()) pw_sum += w;
    CHECK(std::abs(pw_sum - 1.0) < 1e-12);

    // Score normal continuation vs sharp shape discord.
    double max_normal = -1e9;
    for (std::size_t t = 2 * bs; t < 2 * bs + 24; ++t) {
        const double v = std::sin(2.0 * 3.14159265358979323846 * static_cast<double>(t) / 16.0);
        max_normal = std::max(max_normal, model.fit_score_partial(v));
    }

    double max_discord = -1e9;
    for (std::size_t t = 0; t < sl; ++t) {
        const double v = (t % 2 == 0) ? 5.0 : -5.0;
        max_discord = std::max(max_discord, model.score_partial(v));
        model.fit_partial(v);
    }
    CHECK(max_discord > max_normal + 1.0);

    // Snapshot round-trip mid-batch.
    const auto snap = model.save_snapshot();
    SAND restored(2, 4, 1, 10);
    restored.load_snapshot(snap);
    CHECK(restored.num_centroids() == model.num_centroids());
    CHECK(restored.time() == model.time());
    CHECK(restored.count() == model.count());
    CHECK(std::abs(restored.mean() - model.mean()) < 1e-12);
    CHECK(std::abs(restored.stddev() - model.stddev()) < 1e-12);

    // Run through another batch boundary on both original and restored.
    for (std::size_t t = 0; t < bs + 10; ++t) {
        const double v = std::sin(static_cast<double>(t) * 0.35);
        const double s1 = model.fit_score_partial(v);
        const double s2 = restored.fit_score_partial(v);
        CHECK(std::abs(s1 - s2) < 1e-12);
    }

    // Batch scoring parity.
    std::vector<double> test_pts = {0.2, -0.4, 1.1, 0.0, -0.9};
    std::vector<double> batch_scores(test_pts.size(), 0.0);
    model.score_batch(test_pts.data(), test_pts.size(), batch_scores.data());
    for (std::size_t i = 0; i < test_pts.size(); ++i) {
        CHECK(std::abs(batch_scores[i] - model.score_partial(test_pts[i])) < 1e-12);
    }

    // Snapshot corruption rejection.
    auto bad = snap;
    bad[bad.size() - 1] ^= 0x55u;
    CHECK_THROWS(([&]() { restored.load_snapshot(bad); }), sad::SadError::SerializationCorrupt);

    // BusyGuard concurrent access check on SAND (separate instances across threads are safe,
    // same-instance concurrent calls either succeed sequentially or throw ConcurrentAccess).
    std::atomic<bool> saw_unexpected_error{false};
    auto worker = [&](int id) {
        for (int i = 0; i < 100; ++i) {
            try {
                (void)model.score_partial(static_cast<double>(id + i) * 0.01);
            } catch (const sad::SadException& e) {
                if (e.code() != sad::SadError::ConcurrentAccess) {
                    saw_unexpected_error.store(true, std::memory_order_relaxed);
                }
            }
        }
    };
    std::thread t1(worker, 1);
    std::thread t2(worker, 2);
    t1.join();
    t2.join();
    CHECK(!saw_unexpected_error.load());
}

}  // namespace

int main() {
    test_fft_roundtrip_and_parity();
    test_largest_eigenvector_sym();
    test_damp_validation_and_constant_subsequences();
    test_damp_anomaly_fft_and_snapshot();
    test_sand_validation_and_replay_rng();
    test_sand_anomaly_pruning_snapshot_and_busy();

    if (g_failures == 0) {
        std::cout << "test_m3_damp_sand: ALL CHECKS PASSED\n";
        return 0;
    }
    std::cerr << "test_m3_damp_sand: " << g_failures << " FAILURE(S)\n";
    return 1;
}
