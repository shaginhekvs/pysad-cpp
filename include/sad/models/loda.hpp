#pragma once

#include <sad/allocators.hpp>
#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/metal_backend.hpp>
#include <sad/rng.hpp>
#include <sad/serialization.hpp>
#include <sad/simd.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace sad::models {

class LODA {
public:
    static constexpr std::uint32_t kModelTag = 0x4C4F4441u;  // 'LODA'
    static constexpr std::uint32_t kSchemaVersion = 1u;

    explicit LODA(
        std::size_t num_bins = 10,
        std::size_t num_random_cuts = 100,
        std::size_t window_size = 256,
        std::uint64_t seed = 0,
        bool use_metal_f32 = false,
        std::size_t max_bytes = kDefaultMaxBytes)
        : num_bins_(num_bins),
          num_random_cuts_(num_random_cuts),
          window_size_(window_size),
          seed_(seed),
          use_metal_f32_(use_metal_f32),
          max_bytes_(max_bytes),
          projections_(max_bytes),
          projections_f32_(max_bytes),
          histograms_{AlignedBuffer<double>(max_bytes), AlignedBuffer<double>(max_bytes)},
          bin_lows_{AlignedBuffer<double>(max_bytes), AlignedBuffer<double>(max_bytes)},
          bin_widths_{AlignedBuffer<double>(max_bytes), AlignedBuffer<double>(max_bytes)},
          scratch_(initial_scratch_bytes(num_bins, num_random_cuts, max_bytes), max_bytes) {
        if (num_bins_ == 0) {
            throw SadException(SadError::InvalidArgument, "LODA num_bins must be >= 1");
        }
        if (num_random_cuts_ == 0) {
            throw SadException(SadError::InvalidArgument, "LODA num_random_cuts must be >= 1");
        }
        if (window_size_ == 0) {
            throw SadException(SadError::InvalidArgument, "LODA window_size must be >= 1");
        }
    }

    // Explicit Tier-2 RNG-injected initialization matching pysad==0.9.0 exactly:
    // For i in [0, num_random_cuts):
    //   perm = rng.permutation(d)[:n_nonzero]
    //   projections[i, perm] = rng.normal()
    template <IRng Rng>
    void init_with_rng(Rng& rng, std::size_t num_features) {
        BusyGuard guard(busy_);
        init_with_rng_unlocked(rng, num_features);
    }

    // Direct projection injection for Tier-2 structural parity proofs.
    void set_projections_for_replay(
        const double* proj,
        std::size_t num_cuts,
        std::size_t num_features) {
        BusyGuard guard(busy_);
        if (proj == nullptr) {
            throw SadException(SadError::InvalidArgument, "LODA projections pointer is null");
        }
        if (num_cuts != num_random_cuts_) {
            throw SadException(
                SadError::DimensionMismatch,
                "LODA set_projections_for_replay num_cuts mismatch");
        }
        if (num_features == 0) {
            throw SadException(SadError::InvalidArgument, "LODA num_features must be >= 1");
        }
        std::size_t total_proj = 0;
        if (!checked_mul(num_cuts, num_features, total_proj)) {
            throw SadException(SadError::Overflow, "LODA projections size overflow");
        }
        validate_finite_span(std::span<const double>(proj, total_proj));

        allocate_state_unlocked(num_features);
        std::memcpy(projections_.data(), proj, total_proj * sizeof(double));
        projections_f32_.clear();
        reset_all_histograms_unlocked();
        initialized_ = true;
    }

    void fit_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        validate_no_nan_span(x);
        if (x.empty()) {
            throw SadException(SadError::InvalidArgument, "LODA input vector cannot be empty");
        }
        ensure_initialized_unlocked(x.size());

        // Match upstream pysad==0.9.0: non-finite (Inf) inputs are silently skipped during fit.
        if (!is_all_finite(x)) {
            return;
        }

        ScratchArena::ScopedMark mark(scratch_);
        double* projected = scratch_.allocate<double>(num_random_cuts_);
        double* padded = scratch_.allocate<double>(2 * num_bins_);
        matvec_f64(projections_.data(), x.data(), projected, num_random_cuts_, num_features_);

        fit_projected_unlocked(projected, active_idx_, padded);
        maybe_swap_histograms_unlocked();
    }

    [[nodiscard]] double score_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        validate_no_nan_span(x);
        if (x.empty()) {
            throw SadException(SadError::InvalidArgument, "LODA input vector cannot be empty");
        }
        ensure_initialized_unlocked(x.size());

        ScratchArena::ScopedMark mark(scratch_);
        double* projected = scratch_.allocate<double>(num_random_cuts_);
        matvec_f64(projections_.data(), x.data(), projected, num_random_cuts_, num_features_);

        return score_projected_unlocked(projected, scoring_idx_unlocked(), nullptr);
    }

    [[nodiscard]] double fit_score_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        validate_no_nan_span(x);
        if (x.empty()) {
            throw SadException(SadError::InvalidArgument, "LODA input vector cannot be empty");
        }
        ensure_initialized_unlocked(x.size());

        ScratchArena::ScopedMark mark(scratch_);
        double* projected = scratch_.allocate<double>(num_random_cuts_);
        double* padded = scratch_.allocate<double>(2 * num_bins_);
        matvec_f64(projections_.data(), x.data(), projected, num_random_cuts_, num_features_);

        const double score = score_projected_unlocked(projected, scoring_idx_unlocked(), nullptr);
        if (is_all_finite(x)) {
            fit_projected_unlocked(projected, active_idx_, padded);
            maybe_swap_histograms_unlocked();
        }
        return score;
    }

    void explain_partial(std::span<const double> x, std::span<double> out_tstats) {
        BusyGuard guard(busy_);
        (void)score_explain_unlocked(x, out_tstats);
    }

    [[nodiscard]] double score_explain_partial(
        std::span<const double> x,
        std::span<double> out_tstats) {
        BusyGuard guard(busy_);
        return score_explain_unlocked(x, out_tstats);
    }

    // Chunked GEMM projection + exact sequential prequential histogram updates.
    // Projections are static after init, so projecting chunks Y = X @ P^T via Accelerate AMX / NEON
    // is mathematically identical to point-by-point fit_score_partial with zero hot-path mallocs.
    void fit_score_batch(
        const double* X,
        std::size_t n,
        std::size_t d,
        double* out_scores) {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (X == nullptr || out_scores == nullptr) {
            throw SadException(SadError::InvalidArgument, "LODA fit_score_batch null pointer");
        }
        if (d == 0) {
            throw SadException(SadError::InvalidArgument, "LODA input dimension must be >= 1");
        }
        std::size_t total_elems = 0;
        if (!checked_mul(n, d, total_elems)) {
            throw SadException(SadError::Overflow, "LODA batch size overflow");
        }
        validate_no_nan_span(std::span<const double>(X, total_elems));
        ensure_initialized_unlocked(d);

        ScratchArena::ScopedMark mark(scratch_);
        double* padded = scratch_.allocate<double>(2 * num_bins_);

        const std::size_t bytes_per_row = num_random_cuts_ * sizeof(double);
        const std::size_t avail = scratch_.capacity_bytes() - scratch_.used_bytes();
        const std::size_t max_chunk =
            avail > kCacheLine ? ((avail - kCacheLine) / std::max<std::size_t>(1, bytes_per_row)) : 1ULL;
        const std::size_t chunk_n = std::min<std::size_t>(n, std::max<std::size_t>(1ULL, std::min<std::size_t>(max_chunk, 256ULL)));
        double* y_chunk = scratch_.allocate<double>(chunk_n * num_random_cuts_);

        for (std::size_t i0 = 0; i0 < n; i0 += chunk_n) {
            const std::size_t bc = std::min(chunk_n, n - i0);
            matmul_nt_f64(X + i0 * d, projections_.data(), y_chunk, bc, num_random_cuts_, d);
            for (std::size_t b = 0; b < bc; ++b) {
                const double* proj = y_chunk + b * num_random_cuts_;
                out_scores[i0 + b] = score_projected_unlocked(proj, scoring_idx_unlocked(), nullptr);
                if (is_all_finite(std::span<const double>(X + (i0 + b) * d, d))) {
                    fit_projected_unlocked(proj, active_idx_, padded);
                    maybe_swap_histograms_unlocked();
                }
            }
        }
    }

    void score_batch(
        const double* X,
        std::size_t n,
        std::size_t d,
        double* out_scores,
        bool opt_in_metal_f32 = false) {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (X == nullptr || out_scores == nullptr) {
            throw SadException(SadError::InvalidArgument, "LODA score_batch null pointer");
        }
        if (d == 0) {
            throw SadException(SadError::InvalidArgument, "LODA input dimension must be >= 1");
        }
        std::size_t total_elems = 0;
        if (!checked_mul(n, d, total_elems)) {
            throw SadException(SadError::Overflow, "LODA batch size overflow");
        }
        validate_no_nan_span(std::span<const double>(X, total_elems));
        ensure_initialized_unlocked(d);

        const std::size_t scoring_h = scoring_idx_unlocked();
        const bool use_metal = opt_in_metal_f32 || use_metal_f32_;

        if (use_metal) {
            ensure_projections_f32_unlocked();
            ScratchArena::ScopedMark mark(scratch_);
            const std::size_t bytes_per_row =
                (d + num_random_cuts_) * sizeof(float) + num_random_cuts_ * sizeof(double);
            const std::size_t avail = scratch_.capacity_bytes() - scratch_.used_bytes();
            const std::size_t max_chunk =
                avail > 3 * kCacheLine
                    ? ((avail - 3 * kCacheLine) / std::max<std::size_t>(1, bytes_per_row))
                    : 1ULL;
            const std::size_t chunk_n = std::min<std::size_t>(n, std::max<std::size_t>(1ULL, max_chunk));

            // If a single row exceeds ScratchArena capacity, fall back to a temporary aligned buffer.
            if (max_chunk >= 1 && (chunk_n * (d + num_random_cuts_) * sizeof(float) +
                                   num_random_cuts_ * sizeof(double) + 3 * kCacheLine <=
                               avail)) {
                float* x_f32 = scratch_.allocate<float>(chunk_n * d);
                float* y_f32 = scratch_.allocate<float>(chunk_n * num_random_cuts_);
                double* proj_f64 = scratch_.allocate<double>(num_random_cuts_);

                for (std::size_t i0 = 0; i0 < n; i0 += chunk_n) {
                    const std::size_t bc = std::min(chunk_n, n - i0);
                    const double* src = X + i0 * d;
                    for (std::size_t k = 0; k < bc * d; ++k) {
                        x_f32[k] = static_cast<float>(src[k]);
                    }
                    (void)metal_matmul_nt_f32(
                        x_f32, projections_f32_.data(), y_f32, bc, num_random_cuts_, d);
                    for (std::size_t b = 0; b < bc; ++b) {
                        const float* yr = y_f32 + b * num_random_cuts_;
                        for (std::size_t c = 0; c < num_random_cuts_; ++c) {
                            proj_f64[c] = static_cast<double>(yr[c]);
                        }
                        out_scores[i0 + b] = score_projected_unlocked(proj_f64, scoring_h, nullptr);
                    }
                }
                return;
            }

            AlignedBuffer<float> x_f32(n * d, max_bytes_);
            AlignedBuffer<float> y_f32(n * num_random_cuts_, max_bytes_);
            AlignedBuffer<double> proj_f64(num_random_cuts_, max_bytes_);
            for (std::size_t k = 0; k < n * d; ++k) {
                x_f32[k] = static_cast<float>(X[k]);
            }
            (void)metal_matmul_nt_f32(
                x_f32.data(), projections_f32_.data(), y_f32.data(), n, num_random_cuts_, d);
            for (std::size_t b = 0; b < n; ++b) {
                const float* yr = y_f32.data() + b * num_random_cuts_;
                for (std::size_t c = 0; c < num_random_cuts_; ++c) {
                    proj_f64[c] = static_cast<double>(yr[c]);
                }
                out_scores[b] = score_projected_unlocked(proj_f64.data(), scoring_h, nullptr);
            }
            return;
        }

        ScratchArena::ScopedMark mark(scratch_);
        const std::size_t bytes_per_row = num_random_cuts_ * sizeof(double);
        const std::size_t avail = scratch_.capacity_bytes() - scratch_.used_bytes();
        const std::size_t max_chunk =
            avail > kCacheLine ? ((avail - kCacheLine) / std::max<std::size_t>(1, bytes_per_row)) : 1ULL;
        const std::size_t chunk_n = std::min<std::size_t>(n, std::max<std::size_t>(1ULL, std::min<std::size_t>(max_chunk, 256ULL)));
        double* y_chunk = scratch_.allocate<double>(chunk_n * num_random_cuts_);

        for (std::size_t i0 = 0; i0 < n; i0 += chunk_n) {
            const std::size_t bc = std::min(chunk_n, n - i0);
            matmul_nt_f64(X + i0 * d, projections_.data(), y_chunk, bc, num_random_cuts_, d);
            for (std::size_t b = 0; b < bc; ++b) {
                out_scores[i0 + b] =
                    score_projected_unlocked(y_chunk + b * num_random_cuts_, scoring_h, nullptr);
            }
        }
    }

    [[nodiscard]] std::vector<std::uint8_t> save_snapshot() const {
        BusyGuard guard(busy_);
        SnapshotWriter writer(kSchemaVersion);
        writer.write_u32(kModelTag);
        writer.write_u64(static_cast<std::uint64_t>(num_bins_));
        writer.write_u64(static_cast<std::uint64_t>(num_random_cuts_));
        writer.write_u64(static_cast<std::uint64_t>(window_size_));
        writer.write_u64(seed_);
        writer.write_bool(use_metal_f32_);
        writer.write_bool(initialized_);
        writer.write_u64(static_cast<std::uint64_t>(num_features_));
        writer.write_u64(static_cast<std::uint64_t>(active_idx_));
        writer.write_u64(static_cast<std::uint64_t>(points_in_active_));
        writer.write_i64(num_seen_[0]);
        writer.write_i64(num_seen_[1]);

        if (initialized_) {
            writer.write_vector(projections_.span());
            for (std::size_t h = 0; h < 2; ++h) {
                writer.write_vector(histograms_[h].span());
                writer.write_vector(bin_lows_[h].span());
                writer.write_vector(bin_widths_[h].span());
            }
        }
        return writer.finalize();
    }

    void load_snapshot(std::span<const std::uint8_t> blob) {
        BusyGuard guard(busy_);
        SnapshotReader reader(blob, kSchemaVersion, kSchemaVersion);
        const std::uint32_t tag = reader.read_u32();
        if (tag != kModelTag) {
            throw SadException(SadError::SerializationCorrupt, "Snapshot model tag is not LODA");
        }

        const std::uint64_t num_bins64 = reader.read_u64();
        const std::uint64_t num_cuts64 = reader.read_u64();
        const std::uint64_t window_size64 = reader.read_u64();
        const std::uint64_t seed = reader.read_u64();
        const bool use_metal = reader.read_bool();
        const bool init = reader.read_bool();
        const std::uint64_t num_features64 = reader.read_u64();
        const std::uint64_t active_idx64 = reader.read_u64();
        const std::uint64_t points_in_active64 = reader.read_u64();
        const std::int64_t num_seen0 = reader.read_i64();
        const std::int64_t num_seen1 = reader.read_i64();

        if (num_bins64 == 0 || num_cuts64 == 0 || window_size64 == 0) {
            throw SadException(SadError::SerializationCorrupt, "LODA snapshot has zero parameter");
        }
        if (active_idx64 > 1 || points_in_active64 >= window_size64) {
            throw SadException(SadError::SerializationCorrupt, "LODA snapshot window indices invalid");
        }
        if (num_seen0 < 0 || num_seen1 < 0) {
            throw SadException(SadError::SerializationCorrupt, "LODA snapshot negative num_seen");
        }

        const std::size_t nb = static_cast<std::size_t>(num_bins64);
        const std::size_t nc = static_cast<std::size_t>(num_cuts64);
        const std::size_t ws = static_cast<std::size_t>(window_size64);
        const std::size_t nf = static_cast<std::size_t>(num_features64);

        LODA tmp(nb, nc, ws, seed, use_metal, max_bytes_);
        tmp.active_idx_ = static_cast<std::size_t>(active_idx64);
        tmp.points_in_active_ = static_cast<std::size_t>(points_in_active64);
        tmp.num_seen_[0] = num_seen0;
        tmp.num_seen_[1] = num_seen1;

        if (init) {
            if (nf == 0) {
                throw SadException(SadError::SerializationCorrupt, "LODA initialized snapshot has d=0");
            }
            std::size_t expected_proj = 0;
            std::size_t expected_hist = 0;
            if (!checked_mul(nc, nf, expected_proj) || !checked_mul(nc, nb, expected_hist)) {
                throw SadException(SadError::Overflow, "LODA snapshot dimension overflow");
            }
            const auto proj = reader.read_vector<double>(expected_proj);
            if (proj.size() != expected_proj) {
                throw SadException(SadError::SerializationCorrupt, "LODA projections length mismatch");
            }
            validate_finite_span(proj);

            tmp.allocate_state_unlocked(nf);
            std::memcpy(tmp.projections_.data(), proj.data(), expected_proj * sizeof(double));

            for (std::size_t h = 0; h < 2; ++h) {
                const auto hist = reader.read_vector<double>(expected_hist);
                const auto lows = reader.read_vector<double>(nc);
                const auto widths = reader.read_vector<double>(nc);
                if (hist.size() != expected_hist || lows.size() != nc || widths.size() != nc) {
                    throw SadException(SadError::SerializationCorrupt, "LODA histogram length mismatch");
                }
                for (double v : hist) {
                    if (!std::isfinite(v) || v < 0.0) {
                        throw SadException(SadError::SerializationCorrupt, "LODA invalid histogram bin count");
                    }
                }
                validate_finite_span(lows);
                for (double w : widths) {
                    if (!std::isfinite(w) || w < 0.0) {
                        throw SadException(SadError::SerializationCorrupt, "LODA invalid bin width");
                    }
                }
                std::memcpy(tmp.histograms_[h].data(), hist.data(), expected_hist * sizeof(double));
                std::memcpy(tmp.bin_lows_[h].data(), lows.data(), nc * sizeof(double));
                std::memcpy(tmp.bin_widths_[h].data(), widths.data(), nc * sizeof(double));
            }
            tmp.initialized_ = true;
        } else if (nf != 0 || num_seen0 != 0 || num_seen1 != 0) {
            throw SadException(
                SadError::SerializationCorrupt, "LODA uninitialized snapshot has non-zero state");
        }

        reader.verify_exhausted();
        commit_from_unlocked(std::move(tmp));
    }

    [[nodiscard]] std::size_t num_bins() const noexcept { return num_bins_; }
    [[nodiscard]] std::size_t num_random_cuts() const noexcept { return num_random_cuts_; }
    [[nodiscard]] std::size_t window_size() const noexcept { return window_size_; }
    [[nodiscard]] std::size_t num_features() const noexcept { return num_features_; }
    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] std::size_t active_idx() const noexcept { return active_idx_; }
    [[nodiscard]] std::size_t points_in_active() const noexcept { return points_in_active_; }
    [[nodiscard]] std::span<const double> projections() const noexcept { return projections_.span(); }

private:
    static std::size_t initial_scratch_bytes(
        std::size_t num_bins, std::size_t num_cuts, std::size_t max_bytes) {
        std::size_t b1 = 0;
        std::size_t b2 = 0;
        std::size_t min_needed = 256ULL * 1024ULL;
        if (checked_mul(2 * num_bins, sizeof(double), b1) &&
            checked_mul(num_cuts, 32ULL * sizeof(double), b2)) {
            std::size_t sum = 0;
            if (checked_add(b1, b2, sum) && checked_add(sum, 4 * kCacheLine, sum)) {
                min_needed = std::max(min_needed, sum);
            }
        }
        return std::min(min_needed, max_bytes);
    }

    void commit_from_unlocked(LODA&& other) noexcept {
        num_bins_ = other.num_bins_;
        num_random_cuts_ = other.num_random_cuts_;
        window_size_ = other.window_size_;
        num_features_ = other.num_features_;
        seed_ = other.seed_;
        use_metal_f32_ = other.use_metal_f32_;
        initialized_ = other.initialized_;
        max_bytes_ = other.max_bytes_;
        projections_ = std::move(other.projections_);
        projections_f32_ = std::move(other.projections_f32_);
        histograms_[0] = std::move(other.histograms_[0]);
        histograms_[1] = std::move(other.histograms_[1]);
        bin_lows_[0] = std::move(other.bin_lows_[0]);
        bin_lows_[1] = std::move(other.bin_lows_[1]);
        bin_widths_[0] = std::move(other.bin_widths_[0]);
        bin_widths_[1] = std::move(other.bin_widths_[1]);
        num_seen_[0] = other.num_seen_[0];
        num_seen_[1] = other.num_seen_[1];
        active_idx_ = other.active_idx_;
        points_in_active_ = other.points_in_active_;
        scratch_ = std::move(other.scratch_);
    }

    void allocate_state_unlocked(std::size_t num_features) {
        std::size_t proj_elems = 0;
        std::size_t hist_elems = 0;
        std::size_t proj_bytes = 0;
        std::size_t hist_bytes = 0;
        std::size_t aux_bytes = 0;
        if (!checked_mul(num_random_cuts_, num_features, proj_elems) ||
            !checked_mul(num_random_cuts_, num_bins_, hist_elems) ||
            !checked_mul(proj_elems, sizeof(double), proj_bytes) ||
            !checked_mul(hist_elems, 2 * sizeof(double), hist_bytes) ||
            !checked_mul(num_random_cuts_, 4 * sizeof(double), aux_bytes)) {
            throw SadException(SadError::Overflow, "LODA allocation byte overflow");
        }
        std::size_t total_bytes = 0;
        if (!checked_add(proj_bytes, hist_bytes, total_bytes) ||
            !checked_add(total_bytes, aux_bytes, total_bytes)) {
            throw SadException(SadError::Overflow, "LODA total byte overflow");
        }
        if (total_bytes > max_bytes_) {
            throw SadException(SadError::OutOfMemory, "LODA state exceeds max_bytes ceiling");
        }

        num_features_ = num_features;
        projections_.resize(proj_elems);
        for (std::size_t h = 0; h < 2; ++h) {
            histograms_[h].resize(hist_elems);
            bin_lows_[h].resize(num_random_cuts_);
            bin_widths_[h].resize(num_random_cuts_);
        }
    }

    void reset_histogram_unlocked(std::size_t h) noexcept {
        if (histograms_[h].size() > 0) {
            std::memset(histograms_[h].data(), 0, histograms_[h].size() * sizeof(double));
        }
        if (bin_lows_[h].size() > 0) {
            std::memset(bin_lows_[h].data(), 0, bin_lows_[h].size() * sizeof(double));
        }
        if (bin_widths_[h].size() > 0) {
            std::memset(bin_widths_[h].data(), 0, bin_widths_[h].size() * sizeof(double));
        }
        num_seen_[h] = 0;
    }

    void reset_all_histograms_unlocked() noexcept {
        reset_histogram_unlocked(0);
        reset_histogram_unlocked(1);
        active_idx_ = 0;
        points_in_active_ = 0;
    }

    template <IRng Rng>
    void init_with_rng_unlocked(Rng& rng, std::size_t num_features) {
        if (num_features == 0) {
            throw SadException(SadError::InvalidArgument, "LODA num_features must be >= 1");
        }
        if (num_features > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
            throw SadException(SadError::Overflow, "LODA num_features exceeds uint32_t range");
        }

        allocate_state_unlocked(num_features);
        std::memset(projections_.data(), 0, projections_.size() * sizeof(double));
        projections_f32_.clear();

        const std::size_t n_nonzero = std::max<std::size_t>(
            1ULL,
            static_cast<std::size_t>(std::floor(std::sqrt(static_cast<double>(num_features)))));

        for (std::size_t i = 0; i < num_random_cuts_; ++i) {
            const auto perm = rng.permutation(static_cast<std::uint32_t>(num_features));
            double* row = projections_.data() + i * num_features;
            for (std::size_t k = 0; k < n_nonzero; ++k) {
                row[perm[k]] = rng.normal();
            }
        }

        reset_all_histograms_unlocked();
        initialized_ = true;
    }

    void ensure_initialized_unlocked(std::size_t d) {
        if (!initialized_) {
            Pcg64Rng rng(seed_);
            init_with_rng_unlocked(rng, d);
        } else if (d != num_features_) {
            throw SadException(
                SadError::DimensionMismatch,
                "LODA expected " + std::to_string(num_features_) +
                    " features, got " + std::to_string(d));
        }
    }

    void ensure_projections_f32_unlocked() {
        if (projections_f32_.size() == projections_.size()) {
            return;
        }
        projections_f32_.resize(projections_.size());
        for (std::size_t i = 0; i < projections_.size(); ++i) {
            projections_f32_[i] = static_cast<float>(projections_[i]);
        }
    }

    [[nodiscard]] std::size_t scoring_idx_unlocked() const noexcept {
        const std::size_t scoring = 1ULL - active_idx_;
        return (num_seen_[scoring] == 0) ? active_idx_ : scoring;
    }

    std::size_t extend_bin_unlocked(
        std::size_t h,
        std::size_t i,
        double value,
        double* padded) noexcept {
        double* hist = histograms_[h].data() + i * num_bins_;
        double& low = bin_lows_[h][i];
        double& width = bin_widths_[h][i];
        const double nb_d = static_cast<double>(num_bins_);

        for (int iter = 0; iter < 2100; ++iter) {
            const double ind = std::floor((value - low) / width);
            if (ind >= 0.0 && ind < nb_d) {
                return static_cast<std::size_t>(ind);
            }
            if (!std::isfinite(ind) || !std::isfinite(width)) {
                return (value < low) ? 0ULL : (num_bins_ - 1ULL);
            }
            std::memset(padded, 0, 2 * num_bins_ * sizeof(double));
            if (ind < 0.0) {
                std::memcpy(padded + num_bins_, hist, num_bins_ * sizeof(double));
                low -= nb_d * width;
            } else {
                std::memcpy(padded, hist, num_bins_ * sizeof(double));
            }
            for (std::size_t b = 0; b < num_bins_; ++b) {
                hist[b] = padded[2 * b] + padded[2 * b + 1];
            }
            width *= 2.0;
        }
        return (value < low) ? 0ULL : (num_bins_ - 1ULL);
    }

    void fit_projected_unlocked(
        const double* projected,
        std::size_t h,
        double* padded) noexcept {
        if (num_seen_[h] == 0) {
            std::memcpy(bin_lows_[h].data(), projected, num_random_cuts_ * sizeof(double));
            for (std::size_t i = 0; i < num_random_cuts_; ++i) {
                histograms_[h][i * num_bins_] = 1.0;
            }
            num_seen_[h] = 1;
            return;
        }

        const double nb_d = static_cast<double>(num_bins_);
        const double denom_bins = nb_d - 0.5;
        for (std::size_t i = 0; i < num_random_cuts_; ++i) {
            const double p = projected[i];
            const double w = bin_widths_[h][i];
            double* hist = histograms_[h].data() + i * num_bins_;

            if (w > 0.0) {
                const double ind = std::floor((p - bin_lows_[h][i]) / w);
                if (ind >= 0.0 && ind < nb_d) {
                    hist[static_cast<std::size_t>(ind)] += 1.0;
                } else {
                    const std::size_t idx = extend_bin_unlocked(h, i, p, padded);
                    hist[idx] += 1.0;
                }
            } else {
                const double seen = bin_lows_[h][i];
                if (p == seen) {
                    hist[0] += 1.0;
                    continue;
                }
                const double width = std::abs(p - seen) / denom_bins;
                if (width == 0.0 || !std::isfinite(width)) {
                    hist[0] += 1.0;
                    continue;
                }
                bin_widths_[h][i] = width;
                bin_lows_[h][i] = std::min(p, seen);
                const double count = hist[0];
                hist[0] = 0.0;
                const std::size_t seen_idx = extend_bin_unlocked(h, i, seen, padded);
                hist[seen_idx] = count;
                const std::size_t p_idx = extend_bin_unlocked(h, i, p, padded);
                hist[p_idx] += 1.0;
            }
        }
        num_seen_[h] += 1;
    }

    void maybe_swap_histograms_unlocked() noexcept {
        points_in_active_ += 1;
        if (points_in_active_ >= window_size_) {
            active_idx_ = 1ULL - active_idx_;
            points_in_active_ = 0;
            reset_histogram_unlocked(active_idx_);
        }
    }

    [[nodiscard]] double score_projected_unlocked(
        const double* projected,
        std::size_t h,
        double* out_nld) const noexcept {
        const double nb_d = static_cast<double>(num_bins_);
        const double norm_base = static_cast<double>(num_seen_[h]) + nb_d;
        double sum = 0.0;
        for (std::size_t i = 0; i < num_random_cuts_; ++i) {
            const double w = bin_widths_[h][i];
            double nld = 0.0;
            if (w > 0.0) {
                const double ind = std::floor((projected[i] - bin_lows_[h][i]) / w);
                double count = 0.0;
                if (ind >= 0.0 && ind < nb_d) {
                    count = histograms_[h][i * num_bins_ + static_cast<std::size_t>(ind)];
                }
                nld = -std::log((count + 1.0) / (norm_base * w));
            }
            if (out_nld != nullptr) {
                out_nld[i] = nld;
            }
            sum += nld;
        }
        return sum / static_cast<double>(num_random_cuts_);
    }

    [[nodiscard]] double score_explain_unlocked(
        std::span<const double> x,
        std::span<double> out_tstats) {
        validate_no_nan_span(x);
        if (x.empty()) {
            throw SadException(SadError::InvalidArgument, "LODA input vector cannot be empty");
        }
        ensure_initialized_unlocked(x.size());
        if (out_tstats.size() != num_features_) {
            throw SadException(
                SadError::DimensionMismatch,
                "LODA explain output size mismatch");
        }

        ScratchArena::ScopedMark mark(scratch_);
        double* projected = scratch_.allocate<double>(num_random_cuts_);
        double* nld = scratch_.allocate<double>(num_random_cuts_);
        matvec_f64(projections_.data(), x.data(), projected, num_random_cuts_, num_features_);
        const double score = score_projected_unlocked(projected, scoring_idx_unlocked(), nld);

        const double nan_val = std::numeric_limits<double>::quiet_NaN();
        for (std::size_t j = 0; j < num_features_; ++j) {
            std::size_t n_with = 0;
            double sum_with = 0.0;
            double sum_without = 0.0;
            for (std::size_t i = 0; i < num_random_cuts_; ++i) {
                if (projections_[i * num_features_ + j] != 0.0) {
                    ++n_with;
                    sum_with += nld[i];
                } else {
                    sum_without += nld[i];
                }
            }
            const std::size_t n_without = num_random_cuts_ - n_with;
            if (n_with < 2 || n_without < 2) {
                out_tstats[j] = nan_val;
                continue;
            }
            const double mean_with = sum_with / static_cast<double>(n_with);
            const double mean_without = sum_without / static_cast<double>(n_without);

            double sq_with = 0.0;
            double sq_without = 0.0;
            for (std::size_t i = 0; i < num_random_cuts_; ++i) {
                if (projections_[i * num_features_ + j] != 0.0) {
                    const double diff = nld[i] - mean_with;
                    sq_with += diff * diff;
                } else {
                    const double diff = nld[i] - mean_without;
                    sq_without += diff * diff;
                }
            }
            const double var_with = sq_with / static_cast<double>(n_with - 1);
            const double var_without = sq_without / static_cast<double>(n_without - 1);
            const double denom = std::sqrt(
                var_with / static_cast<double>(n_with) +
                var_without / static_cast<double>(n_without));
            out_tstats[j] = (mean_with - mean_without) / denom;
        }
        return score;
    }

    std::size_t num_bins_;
    std::size_t num_random_cuts_;
    std::size_t window_size_;
    std::size_t num_features_ = 0;
    std::uint64_t seed_;
    bool use_metal_f32_;
    bool initialized_ = false;
    std::size_t max_bytes_;

    AlignedBuffer<double> projections_;
    AlignedBuffer<float> projections_f32_;
    AlignedBuffer<double> histograms_[2];
    AlignedBuffer<double> bin_lows_[2];
    AlignedBuffer<double> bin_widths_[2];
    std::int64_t num_seen_[2] = {0, 0};
    std::size_t active_idx_ = 0;
    std::size_t points_in_active_ = 0;

    mutable ScratchArena scratch_;
    mutable BusyFlag busy_;
};

}  // namespace sad::models
