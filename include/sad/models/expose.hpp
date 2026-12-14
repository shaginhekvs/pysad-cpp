#pragma once

#include <sad/allocators.hpp>
#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/rng.hpp>
#include <sad/serialization.hpp>
#include <sad/simd.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#endif

namespace sad::models {

// ============================================================================
// EXPoSE: Expected Similarity Estimation via Random Fourier Features
// ============================================================================
//
// Exact upstream pysad==0.9.0 models/expose.py semantics:
// - Approximates RBF kernel k(x, y) = exp(-gamma * ||x - y||^2) with r random
//   Fourier features: phi(x) = exp(i * Z * x) / sqrt(r), where Z ~ N(0, 2*gamma)
//   (stddev = sqrt(2 * gamma)) has shape (r, d), lazily initialized on first fit.
// - Split complex kernel mean embedding (emb_re_, emb_im_) in cache-line-aligned
//   SoA buffers for SIMD dot products and vectorized trig (vvsincos on Apple).
// - fit_partial(x): rate = 1 / t if (decay is nullopt || t == 1) else *decay;
//   emb = (1 - rate) * emb + (rate / sqrt(r)) * exp(i * Z * x).
// - score_partial(x): 0.0 before init; else -Re(<phi(x), emb>) / ||emb||^2.
// - fit_score_partial(x): prequential (score then fit), computing Z*x and
//   (cos, sin) ONCE after initialization.
// - Zero hot-path heap allocations post-init.

class EXPoSE {
public:
    static constexpr std::uint32_t kModelTag = 0x4558504Fu;  // 'EXPO'
    static constexpr std::uint32_t kSchemaVersion = 1u;

    explicit EXPoSE(
        std::size_t num_random_features = 2000,
        double gamma = 1.0,
        std::optional<double> decay = std::nullopt,
        std::uint64_t seed = 0,
        std::size_t max_bytes = kDefaultMaxBytes)
        : num_random_features_(validate_num_random_features(num_random_features)),
          gamma_(validate_gamma(gamma)),
          decay_(validate_decay(decay)),
          seed_(seed),
          max_bytes_(max_bytes),
          inv_sqrt_r_(1.0 / std::sqrt(static_cast<double>(num_random_features_))),
          frequencies_(max_bytes),
          emb_re_(max_bytes),
          emb_im_(max_bytes),
          scratch_(initial_scratch_bytes(num_random_features_, max_bytes), max_bytes) {}

    // Explicit Tier-2 RNG-injected initialization drawing Z ~ N(0, sqrt(2*gamma)).
    template <IRng Rng>
    void init_with_rng(Rng& rng, std::size_t num_features) {
        BusyGuard guard(busy_);
        init_with_rng_unlocked(rng, num_features);
    }

    // Direct frequency matrix injection for Tier-2 structural parity proofs.
    void set_frequencies_for_replay(
        const double* freq,
        std::size_t r,
        std::size_t d) {
        BusyGuard guard(busy_);
        if (freq == nullptr) {
            throw SadException(SadError::InvalidArgument, "EXPoSE frequencies pointer is null");
        }
        if (r != num_random_features_) {
            throw SadException(
                SadError::DimensionMismatch,
                "EXPoSE set_frequencies_for_replay num_random_features mismatch");
        }
        if (d == 0) {
            throw SadException(SadError::InvalidArgument, "EXPoSE num_features must be >= 1");
        }
        std::size_t total = 0;
        if (!checked_mul(r, d, total)) {
            throw SadException(SadError::Overflow, "EXPoSE frequencies size overflow");
        }
        validate_finite_span(std::span<const double>(freq, total));

        allocate_state_unlocked(d);
        std::memcpy(frequencies_.data(), freq, total * sizeof(double));
        reset_embedding_unlocked();
        to_init_ = false;
    }

    void fit_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        validate_no_nan_span(x);
        if (x.empty()) {
            throw SadException(SadError::InvalidArgument, "EXPoSE input vector cannot be empty");
        }
        if (to_init_) {
            Pcg64Rng rng(seed_);
            init_with_rng_unlocked(rng, x.size());
        } else if (x.size() != num_features_) {
            throw SadException(
                SadError::DimensionMismatch,
                "EXPoSE input dimension mismatch (expected " + std::to_string(num_features_) +
                    ", got " + std::to_string(x.size()) + ")");
        }

        ScratchArena::ScopedMark mark(scratch_);
        double* theta = scratch_.allocate<double>(num_random_features_);
        double* cos_t = scratch_.allocate<double>(num_random_features_);
        double* sin_t = scratch_.allocate<double>(num_random_features_);

        matvec_f64(frequencies_.data(), x.data(), theta, num_random_features_, num_features_);
        compute_sincos(theta, sin_t, cos_t, num_random_features_);
        update_embedding_unlocked(cos_t, sin_t);
    }

    [[nodiscard]] double score_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        validate_no_nan_span(x);
        if (x.empty()) {
            throw SadException(SadError::InvalidArgument, "EXPoSE input vector cannot be empty");
        }
        if (to_init_) {
            return 0.0;
        }
        if (x.size() != num_features_) {
            throw SadException(
                SadError::DimensionMismatch,
                "EXPoSE input dimension mismatch (expected " + std::to_string(num_features_) +
                    ", got " + std::to_string(x.size()) + ")");
        }
        if (num_seen_ == 0) {
            return 0.0;
        }

        ScratchArena::ScopedMark mark(scratch_);
        double* theta = scratch_.allocate<double>(num_random_features_);
        double* cos_t = scratch_.allocate<double>(num_random_features_);
        double* sin_t = scratch_.allocate<double>(num_random_features_);

        matvec_f64(frequencies_.data(), x.data(), theta, num_random_features_, num_features_);
        compute_sincos(theta, sin_t, cos_t, num_random_features_);
        return score_from_trig_unlocked(cos_t, sin_t);
    }

    [[nodiscard]] double fit_score_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        validate_no_nan_span(x);
        if (x.empty()) {
            throw SadException(SadError::InvalidArgument, "EXPoSE input vector cannot be empty");
        }

        const bool was_uninitialized = to_init_;
        if (to_init_) {
            Pcg64Rng rng(seed_);
            init_with_rng_unlocked(rng, x.size());
        } else if (x.size() != num_features_) {
            throw SadException(
                SadError::DimensionMismatch,
                "EXPoSE input dimension mismatch (expected " + std::to_string(num_features_) +
                    ", got " + std::to_string(x.size()) + ")");
        }

        ScratchArena::ScopedMark mark(scratch_);
        double* theta = scratch_.allocate<double>(num_random_features_);
        double* cos_t = scratch_.allocate<double>(num_random_features_);
        double* sin_t = scratch_.allocate<double>(num_random_features_);

        matvec_f64(frequencies_.data(), x.data(), theta, num_random_features_, num_features_);
        compute_sincos(theta, sin_t, cos_t, num_random_features_);

        const double score =
            (was_uninitialized || num_seen_ == 0) ? 0.0 : score_from_trig_unlocked(cos_t, sin_t);
        update_embedding_unlocked(cos_t, sin_t);
        return score;
    }

    // Chunked GEMM batch fit: Theta = X_chunk @ Z^T via Accelerate AMX / SIMD.
    void fit_batch(const double* X, std::size_t n, std::size_t d) {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        validate_batch_inputs_unlocked(X, n, d, nullptr, false);

        if (to_init_) {
            Pcg64Rng rng(seed_);
            init_with_rng_unlocked(rng, d);
        } else if (d != num_features_) {
            throw SadException(
                SadError::DimensionMismatch,
                "EXPoSE fit_batch dimension mismatch");
        }

        ScratchArena::ScopedMark mark(scratch_);
        double* cos_t = scratch_.allocate<double>(num_random_features_);
        double* sin_t = scratch_.allocate<double>(num_random_features_);
        const std::size_t chunk_cap = compute_chunk_capacity_unlocked();
        double* theta_chunk = scratch_.allocate<double>(chunk_cap * num_random_features_);

        for (std::size_t offset = 0; offset < n; offset += chunk_cap) {
            const std::size_t chunk = std::min(chunk_cap, n - offset);
            matmul_nt_f64(
                X + offset * d,
                frequencies_.data(),
                theta_chunk,
                chunk,
                num_random_features_,
                d);
            for (std::size_t i = 0; i < chunk; ++i) {
                const double* theta_row = theta_chunk + i * num_random_features_;
                compute_sincos(theta_row, sin_t, cos_t, num_random_features_);
                update_embedding_unlocked(cos_t, sin_t);
            }
        }
    }

    // Chunked GEMM batch score against frozen embedding.
    void score_batch(
        const double* X,
        std::size_t n,
        std::size_t d,
        double* out_scores) {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        validate_batch_inputs_unlocked(X, n, d, out_scores, true);

        if (to_init_) {
            std::fill_n(out_scores, n, 0.0);
            return;
        }
        if (d != num_features_) {
            throw SadException(
                SadError::DimensionMismatch,
                "EXPoSE score_batch dimension mismatch");
        }
        if (num_seen_ == 0) {
            std::fill_n(out_scores, n, 0.0);
            return;
        }

        const double norm_sq =
            dot_f64(emb_re_.data(), emb_re_.data(), num_random_features_) +
            dot_f64(emb_im_.data(), emb_im_.data(), num_random_features_);
        if (norm_sq == 0.0) {
            std::fill_n(out_scores, n, 0.0);
            return;
        }

        ScratchArena::ScopedMark mark(scratch_);
        double* cos_t = scratch_.allocate<double>(num_random_features_);
        double* sin_t = scratch_.allocate<double>(num_random_features_);
        const std::size_t chunk_cap = compute_chunk_capacity_unlocked();
        double* theta_chunk = scratch_.allocate<double>(chunk_cap * num_random_features_);

        for (std::size_t offset = 0; offset < n; offset += chunk_cap) {
            const std::size_t chunk = std::min(chunk_cap, n - offset);
            matmul_nt_f64(
                X + offset * d,
                frequencies_.data(),
                theta_chunk,
                chunk,
                num_random_features_,
                d);
            for (std::size_t i = 0; i < chunk; ++i) {
                const double* theta_row = theta_chunk + i * num_random_features_;
                compute_sincos(theta_row, sin_t, cos_t, num_random_features_);
                const double sim =
                    (dot_f64(cos_t, emb_re_.data(), num_random_features_) +
                     dot_f64(sin_t, emb_im_.data(), num_random_features_)) *
                    inv_sqrt_r_;
                out_scores[offset + i] = -(sim / norm_sq);
            }
        }
    }

    // Chunked GEMM prequential batch fit_score (exact parity with fit_score_partial).
    void fit_score_batch(
        const double* X,
        std::size_t n,
        std::size_t d,
        double* out_scores) {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        validate_batch_inputs_unlocked(X, n, d, out_scores, true);

        if (to_init_) {
            Pcg64Rng rng(seed_);
            init_with_rng_unlocked(rng, d);
        } else if (d != num_features_) {
            throw SadException(
                SadError::DimensionMismatch,
                "EXPoSE fit_score_batch dimension mismatch");
        }

        ScratchArena::ScopedMark mark(scratch_);
        double* cos_t = scratch_.allocate<double>(num_random_features_);
        double* sin_t = scratch_.allocate<double>(num_random_features_);
        const std::size_t chunk_cap = compute_chunk_capacity_unlocked();
        double* theta_chunk = scratch_.allocate<double>(chunk_cap * num_random_features_);

        for (std::size_t offset = 0; offset < n; offset += chunk_cap) {
            const std::size_t chunk = std::min(chunk_cap, n - offset);
            matmul_nt_f64(
                X + offset * d,
                frequencies_.data(),
                theta_chunk,
                chunk,
                num_random_features_,
                d);
            for (std::size_t i = 0; i < chunk; ++i) {
                const double* theta_row = theta_chunk + i * num_random_features_;
                compute_sincos(theta_row, sin_t, cos_t, num_random_features_);
                out_scores[offset + i] =
                    (num_seen_ == 0) ? 0.0 : score_from_trig_unlocked(cos_t, sin_t);
                update_embedding_unlocked(cos_t, sin_t);
            }
        }
    }

    // Validated binary snapshot serialization.
    [[nodiscard]] std::vector<std::uint8_t> save_snapshot() const {
        BusyGuard guard(busy_);
        SnapshotWriter w(kSchemaVersion);
        w.write_u32(kModelTag);
        w.write_u64(static_cast<std::uint64_t>(num_random_features_));
        w.write_f64(gamma_);
        w.write_bool(decay_.has_value());
        w.write_f64(decay_.value_or(0.0));
        w.write_u64(seed_);
        w.write_bool(to_init_);
        w.write_u64(static_cast<std::uint64_t>(num_features_));
        w.write_u64(num_seen_);
        if (!to_init_) {
            w.write_vector(frequencies_.span());
            w.write_vector(emb_re_.span());
            w.write_vector(emb_im_.span());
        }
        return w.finalize();
    }

    void load_snapshot(std::span<const std::uint8_t> data) {
        BusyGuard guard(busy_);
        SnapshotReader r(data, kSchemaVersion, kSchemaVersion);
        const std::uint32_t tag = r.read_u32();
        if (tag != kModelTag) {
            throw SadException(SadError::SerializationCorrupt, "EXPoSE snapshot tag mismatch");
        }
        const std::uint64_t num_rf64 = r.read_u64();
        if (num_rf64 == 0 || num_rf64 > static_cast<std::uint64_t>(max_bytes_ / sizeof(double))) {
            throw SadException(
                SadError::SerializationCorrupt,
                "EXPoSE snapshot invalid num_random_features");
        }
        const std::size_t num_rf = static_cast<std::size_t>(num_rf64);
        const double gamma = r.read_f64_finite();
        if (gamma < 0.0) {
            throw SadException(SadError::SerializationCorrupt, "EXPoSE snapshot negative gamma");
        }
        const bool has_decay = r.read_bool();
        const double decay_val = r.read_f64_finite();
        std::optional<double> decay = std::nullopt;
        if (has_decay) {
            if (!(decay_val >= 0.0 && decay_val < 1.0)) {
                throw SadException(SadError::SerializationCorrupt, "EXPoSE snapshot invalid decay");
            }
            decay = decay_val;
        }
        const std::uint64_t seed = r.read_u64();
        const bool to_init = r.read_bool();
        const std::uint64_t num_feat64 = r.read_u64();
        const std::uint64_t num_seen = r.read_u64();

        std::vector<double> freq_vec;
        std::vector<double> re_vec;
        std::vector<double> im_vec;
        std::size_t num_feat = 0;

        if (to_init) {
            if (num_feat64 != 0 || num_seen != 0) {
                throw SadException(
                    SadError::SerializationCorrupt,
                    "EXPoSE uninitialized snapshot has non-zero num_features or num_seen");
            }
        } else {
            if (num_feat64 == 0) {
                throw SadException(
                    SadError::SerializationCorrupt,
                    "EXPoSE initialized snapshot has num_features == 0");
            }
            num_feat = static_cast<std::size_t>(num_feat64);
            std::size_t expected_freq = 0;
            if (!checked_mul(num_rf, num_feat, expected_freq)) {
                throw SadException(SadError::Overflow, "EXPoSE snapshot frequencies size overflow");
            }
            std::size_t freq_bytes = 0;
            if (!checked_mul(expected_freq, sizeof(double), freq_bytes) || freq_bytes > max_bytes_) {
                throw SadException(
                    SadError::SerializationCorrupt,
                    "EXPoSE snapshot frequencies exceed max_bytes");
            }
            freq_vec = r.read_vector<double>(expected_freq);
            re_vec = r.read_vector<double>(num_rf);
            im_vec = r.read_vector<double>(num_rf);
            if (freq_vec.size() != expected_freq || re_vec.size() != num_rf ||
                im_vec.size() != num_rf) {
                throw SadException(
                    SadError::SerializationCorrupt,
                    "EXPoSE snapshot array length mismatch");
            }
            validate_finite_span(freq_vec);
            validate_finite_span(re_vec);
            validate_finite_span(im_vec);
        }
        r.verify_exhausted();

        // Strong exception safety: prepare new buffers before committing.
        AlignedBuffer<double> new_freq(max_bytes_);
        AlignedBuffer<double> new_re(max_bytes_);
        AlignedBuffer<double> new_im(max_bytes_);
        ScratchArena new_scratch(initial_scratch_bytes(num_rf, max_bytes_), max_bytes_);

        if (!to_init) {
            new_freq.resize(freq_vec.size());
            new_re.resize(num_rf);
            new_im.resize(num_rf);
            std::memcpy(new_freq.data(), freq_vec.data(), freq_vec.size() * sizeof(double));
            std::memcpy(new_re.data(), re_vec.data(), num_rf * sizeof(double));
            std::memcpy(new_im.data(), im_vec.data(), num_rf * sizeof(double));
        }

        num_random_features_ = num_rf;
        gamma_ = gamma;
        decay_ = decay;
        seed_ = seed;
        inv_sqrt_r_ = 1.0 / std::sqrt(static_cast<double>(num_rf));
        to_init_ = to_init;
        num_features_ = num_feat;
        num_seen_ = num_seen;
        frequencies_ = std::move(new_freq);
        emb_re_ = std::move(new_re);
        emb_im_ = std::move(new_im);
        scratch_ = std::move(new_scratch);
    }

    // Accessors
    [[nodiscard]] std::size_t num_random_features() const noexcept { return num_random_features_; }
    [[nodiscard]] double gamma() const noexcept { return gamma_; }
    [[nodiscard]] std::optional<double> decay() const noexcept { return decay_; }
    [[nodiscard]] std::uint64_t seed() const noexcept { return seed_; }
    [[nodiscard]] bool initialized() const noexcept { return !to_init_; }
    [[nodiscard]] std::size_t num_features() const noexcept { return num_features_; }
    [[nodiscard]] std::uint64_t num_seen() const noexcept { return num_seen_; }
    [[nodiscard]] std::span<const double> frequencies() const noexcept { return frequencies_.span(); }
    [[nodiscard]] std::span<const double> embedding_real() const noexcept { return emb_re_.span(); }
    [[nodiscard]] std::span<const double> embedding_imag() const noexcept { return emb_im_.span(); }

private:
    static std::size_t validate_num_random_features(std::size_t r) {
        if (r == 0) {
            throw SadException(
                SadError::InvalidArgument,
                "EXPoSE num_random_features must be >= 1");
        }
        return r;
    }

    static double validate_gamma(double gamma) {
        if (!std::isfinite(gamma) || gamma < 0.0) {
            throw SadException(
                SadError::InvalidArgument,
                "EXPoSE gamma must be finite and >= 0.0");
        }
        return gamma;
    }

    static std::optional<double> validate_decay(std::optional<double> decay) {
        if (decay.has_value()) {
            const double v = *decay;
            if (!std::isfinite(v) || v < 0.0 || v >= 1.0) {
                throw SadException(
                    SadError::InvalidArgument,
                    "EXPoSE decay must be in [0.0, 1.0) or nullopt");
            }
        }
        return decay;
    }

    static std::size_t initial_scratch_bytes(std::size_t r, std::size_t max_bytes) {
        std::size_t row_bytes = 0;
        if (!checked_mul(r, sizeof(double), row_bytes)) {
            throw SadException(SadError::Overflow, "EXPoSE scratch row byte overflow");
        }
        std::size_t aligned_row = 0;
        if (!align_up(row_bytes, kCacheLine, aligned_row)) {
            throw SadException(SadError::Overflow, "EXPoSE scratch alignment overflow");
        }
        // Need at least 3 aligned rows (theta, cos, sin) for single-point calls.
        std::size_t min_bytes = 0;
        if (!checked_mul(aligned_row, 3ULL, min_bytes)) {
            throw SadException(SadError::Overflow, "EXPoSE scratch min byte overflow");
        }
        // Target enough space for ~32-row GEMM chunks when memory allows (min 256 KiB).
        std::size_t target = 256ULL * 1024ULL;
        std::size_t ideal = 0;
        if (checked_mul(aligned_row, 34ULL, ideal)) {
            target = std::max(target, std::min<std::size_t>(ideal, 4ULL * 1024ULL * 1024ULL));
        }
        const std::size_t cap = std::max(min_bytes, std::min(target, max_bytes));
        if (cap > max_bytes) {
            throw SadException(SadError::OutOfMemory, "EXPoSE scratch exceeds max_bytes");
        }
        return cap;
    }

    void allocate_state_unlocked(std::size_t num_features) {
        std::size_t total = 0;
        if (!checked_mul(num_random_features_, num_features, total)) {
            throw SadException(SadError::Overflow, "EXPoSE frequencies allocation overflow");
        }
        frequencies_.resize(total);
        emb_re_.resize(num_random_features_);
        emb_im_.resize(num_random_features_);
        num_features_ = num_features;
    }

    void reset_embedding_unlocked() noexcept {
        if (emb_re_.size() > 0) {
            std::memset(emb_re_.data(), 0, emb_re_.size() * sizeof(double));
        }
        if (emb_im_.size() > 0) {
            std::memset(emb_im_.data(), 0, emb_im_.size() * sizeof(double));
        }
        num_seen_ = 0;
    }

    template <IRng Rng>
    void init_with_rng_unlocked(Rng& rng, std::size_t num_features) {
        if (num_features == 0) {
            throw SadException(SadError::InvalidArgument, "EXPoSE num_features must be >= 1");
        }
        allocate_state_unlocked(num_features);
        const double stddev = std::sqrt(2.0 * gamma_);
        const std::size_t total = num_random_features_ * num_features_;
        double* Z = frequencies_.data();
        for (std::size_t i = 0; i < total; ++i) {
            Z[i] = rng.normal(0.0, stddev);
        }
        reset_embedding_unlocked();
        to_init_ = false;
    }

    static void compute_sincos(
        const double* theta,
        double* sin_out,
        double* cos_out,
        std::size_t n) noexcept {
#if defined(__APPLE__)
        std::size_t offset = 0;
        while (offset < n) {
            const int chunk = static_cast<int>(
                std::min<std::size_t>(
                    n - offset, static_cast<std::size_t>(std::numeric_limits<int>::max())));
            vvsincos(sin_out + offset, cos_out + offset, theta + offset, &chunk);
            offset += static_cast<std::size_t>(chunk);
        }
#else
        for (std::size_t k = 0; k < n; ++k) {
            sin_out[k] = std::sin(theta[k]);
            cos_out[k] = std::cos(theta[k]);
        }
#endif
    }

    void update_embedding_unlocked(const double* cos_t, const double* sin_t) noexcept {
        ++num_seen_;
        const double rate = (!decay_.has_value() || num_seen_ == 1)
                                ? (1.0 / static_cast<double>(num_seen_))
                                : *decay_;
        const double keep = 1.0 - rate;
        const double scale = rate * inv_sqrt_r_;
        double* re = emb_re_.data();
        double* im = emb_im_.data();
        const std::size_t r = num_random_features_;
        for (std::size_t k = 0; k < r; ++k) {
            re[k] = keep * re[k] + scale * cos_t[k];
            im[k] = keep * im[k] + scale * sin_t[k];
        }
    }

    [[nodiscard]] double score_from_trig_unlocked(
        const double* cos_t,
        const double* sin_t) const noexcept {
        const std::size_t r = num_random_features_;
        const double norm_sq =
            dot_f64(emb_re_.data(), emb_re_.data(), r) +
            dot_f64(emb_im_.data(), emb_im_.data(), r);
        if (norm_sq == 0.0) {
            return 0.0;
        }
        const double sim =
            (dot_f64(cos_t, emb_re_.data(), r) + dot_f64(sin_t, emb_im_.data(), r)) *
            inv_sqrt_r_;
        return -(sim / norm_sq);
    }

    void validate_batch_inputs_unlocked(
        const double* X,
        std::size_t n,
        std::size_t d,
        const double* out_scores,
        bool require_out) const {
        if (X == nullptr || (require_out && out_scores == nullptr)) {
            throw SadException(SadError::InvalidArgument, "EXPoSE batch null pointer");
        }
        if (d == 0) {
            throw SadException(SadError::InvalidArgument, "EXPoSE input dimension must be >= 1");
        }
        std::size_t total_elems = 0;
        if (!checked_mul(n, d, total_elems)) {
            throw SadException(SadError::Overflow, "EXPoSE batch size overflow");
        }
        validate_no_nan_span(std::span<const double>(X, total_elems));
    }

    [[nodiscard]] std::size_t compute_chunk_capacity_unlocked() const noexcept {
        const std::size_t bytes_per_row = num_random_features_ * sizeof(double);
        const std::size_t avail = scratch_.capacity_bytes() - scratch_.used_bytes();
        const std::size_t usable = avail > kCacheLine ? (avail - kCacheLine) : bytes_per_row;
        const std::size_t max_rows = usable / std::max<std::size_t>(1ULL, bytes_per_row);
        return std::clamp<std::size_t>(max_rows, 1ULL, 64ULL);
    }

    std::size_t num_random_features_;
    double gamma_;
    std::optional<double> decay_;
    std::uint64_t seed_;
    std::size_t max_bytes_;
    double inv_sqrt_r_;

    bool to_init_ = true;
    std::size_t num_features_ = 0;
    std::uint64_t num_seen_ = 0;

    AlignedBuffer<double> frequencies_;
    AlignedBuffer<double> emb_re_;
    AlignedBuffer<double> emb_im_;
    ScratchArena scratch_;
    mutable BusyFlag busy_;
};

}  // namespace sad::models
