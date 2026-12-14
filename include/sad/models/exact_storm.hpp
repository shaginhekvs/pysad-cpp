#pragma once

#include <sad/allocators.hpp>
#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/metal_backend.hpp>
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

namespace sad::models {

class ExactStorm {
public:
    static constexpr std::uint32_t kModelTag = 0x4553544Du;  // 'ESTM'
    static constexpr std::uint32_t kSchemaVersion = 1u;

    explicit ExactStorm(
        std::size_t window_size = 10000,
        std::optional<double> max_radius = std::nullopt,
        std::size_t calibration_size = 256,
        double outlier_fraction = 0.05,
        std::size_t max_neighbors_cap = 0,
        std::size_t max_bytes = kDefaultMaxBytes)
        : window_size_(window_size),
          max_radius_(max_radius),
          calibration_size_(calibration_size),
          outlier_fraction_(outlier_fraction),
          max_neighbors_cap_(max_neighbors_cap),
          max_bytes_(max_bytes),
          radius_(max_radius),
          ring_(max_bytes),
          cal_points_(max_bytes),
          cal_nearest_(max_bytes),
          scratch_(initial_scratch_bytes(calibration_size, max_bytes), max_bytes) {
        validate_params(window_size_, max_radius_, calibration_size_, outlier_fraction_);
    }

    void fit_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        validate_no_nan_span(x);
        if (x.empty()) {
            throw SadException(SadError::InvalidArgument, "ExactStorm input vector cannot be empty");
        }
        fit_partial_unlocked(x);
    }

    [[nodiscard]] double score_partial(std::span<const double> x) const {
        BusyGuard guard(busy_);
        validate_no_nan_span(x);
        if (x.empty()) {
            throw SadException(SadError::InvalidArgument, "ExactStorm input vector cannot be empty");
        }
        if (dim_ != 0 && x.size() != dim_) {
            throw SadException(
                SadError::DimensionMismatch,
                "ExactStorm expected " + std::to_string(dim_) +
                    " features, got " + std::to_string(x.size()));
        }
        return score_partial_unlocked(x.data());
    }

    [[nodiscard]] double fit_score_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        validate_no_nan_span(x);
        if (x.empty()) {
            throw SadException(SadError::InvalidArgument, "ExactStorm input vector cannot be empty");
        }
        if (dim_ != 0 && x.size() != dim_) {
            throw SadException(
                SadError::DimensionMismatch,
                "ExactStorm expected " + std::to_string(dim_) +
                    " features, got " + std::to_string(x.size()));
        }
        const double score = score_partial_unlocked(x.data());
        fit_partial_unlocked(x);
        return score;
    }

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
            throw SadException(SadError::InvalidArgument, "ExactStorm fit_score_batch null pointer");
        }
        if (d == 0) {
            throw SadException(SadError::InvalidArgument, "ExactStorm input dimension must be >= 1");
        }
        if (dim_ != 0 && d != dim_) {
            throw SadException(SadError::DimensionMismatch, "ExactStorm batch dimension mismatch");
        }
        std::size_t total_elems = 0;
        if (!checked_mul(n, d, total_elems)) {
            throw SadException(SadError::Overflow, "ExactStorm batch size overflow");
        }
        validate_no_nan_span(std::span<const double>(X, total_elems));

        for (std::size_t i = 0; i < n; ++i) {
            const double* row = X + i * d;
            out_scores[i] = score_partial_unlocked(row);
            fit_partial_unlocked(std::span<const double>(row, d));
        }
    }

    void score_batch(
        const double* X,
        std::size_t n,
        std::size_t d,
        double* out_scores,
        bool opt_in_metal_f32 = false) const {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (X == nullptr || out_scores == nullptr) {
            throw SadException(SadError::InvalidArgument, "ExactStorm score_batch null pointer");
        }
        if (d == 0) {
            throw SadException(SadError::InvalidArgument, "ExactStorm input dimension must be >= 1");
        }
        if (dim_ != 0 && d != dim_) {
            throw SadException(SadError::DimensionMismatch, "ExactStorm batch dimension mismatch");
        }
        std::size_t total_elems = 0;
        if (!checked_mul(n, d, total_elems)) {
            throw SadException(SadError::Overflow, "ExactStorm batch size overflow");
        }
        validate_no_nan_span(std::span<const double>(X, total_elems));

        const ActiveSlices slices = active_slices_unlocked();
        if (slices.num_window == 0 || !radius_.has_value()) {
            for (std::size_t i = 0; i < n; ++i) {
                out_scores[i] = 1.0;
            }
            return;
        }

        const double r = *radius_;
        const double r_sq = r * r;
        const double inv_num_window = 1.0 / static_cast<double>(slices.num_window);

        if (opt_in_metal_f32) {
            const float r_sq_f32 = static_cast<float>(r_sq);
            // Prepare contiguous active window in float32.
            AlignedBuffer<float> win_f32(slices.num_window * d, max_bytes_);
            std::size_t dst_off = 0;
            if (slices.first_len > 0) {
                const std::size_t elems = slices.first_len * d;
                for (std::size_t k = 0; k < elems; ++k) {
                    win_f32[dst_off + k] = static_cast<float>(slices.first[k]);
                }
                dst_off += elems;
            }
            if (slices.second_len > 0) {
                const std::size_t elems = slices.second_len * d;
                for (std::size_t k = 0; k < elems; ++k) {
                    win_f32[dst_off + k] = static_cast<float>(slices.second[k]);
                }
            }

            AlignedBuffer<float> q_f32(n * d, max_bytes_);
            for (std::size_t k = 0; k < n * d; ++k) {
                q_f32[k] = static_cast<float>(X[k]);
            }
            AlignedBuffer<std::uint32_t> counts(n, max_bytes_);
            (void)metal_cdist_count_le_f32(
                win_f32.data(), slices.num_window, q_f32.data(), n, d, r_sq_f32, counts.data());
            for (std::size_t i = 0; i < n; ++i) {
                std::size_t cnt = counts[i];
                if (max_neighbors_cap_ > 0 && cnt > max_neighbors_cap_) {
                    cnt = max_neighbors_cap_;
                }
                out_scores[i] = 1.0 - static_cast<double>(cnt) * inv_num_window;
            }
            return;
        }

        // Strict float64 SIMD / Accelerate AMX path using ScratchArena chunking (zero hot-path allocs).
        ScratchArena::ScopedMark mark(scratch_);
        const std::size_t avail = scratch_.capacity_bytes() - scratch_.used_bytes();
        const std::size_t max_chunk =
            avail > 2 * kCacheLine ? ((avail - 2 * kCacheLine) / (2 * sizeof(std::uint32_t))) : 1ULL;
        const std::size_t chunk_n =
            std::min<std::size_t>(n, std::max<std::size_t>(1ULL, std::min<std::size_t>(max_chunk, 1024ULL)));
        std::uint32_t* cnt1 = scratch_.allocate<std::uint32_t>(chunk_n);
        std::uint32_t* cnt2 = scratch_.allocate<std::uint32_t>(chunk_n);

        for (std::size_t i0 = 0; i0 < n; i0 += chunk_n) {
            const std::size_t bc = std::min(chunk_n, n - i0);
            if (slices.first_len > 0) {
                batch_cdist_count_le_f64(
                    slices.first, slices.first_len, X + i0 * d, bc, d, r_sq, cnt1);
            } else {
                std::memset(cnt1, 0, bc * sizeof(std::uint32_t));
            }
            if (slices.second_len > 0) {
                batch_cdist_count_le_f64(
                    slices.second, slices.second_len, X + i0 * d, bc, d, r_sq, cnt2);
                for (std::size_t b = 0; b < bc; ++b) {
                    cnt1[b] += cnt2[b];
                }
            }
            for (std::size_t b = 0; b < bc; ++b) {
                std::size_t cnt = cnt1[b];
                if (max_neighbors_cap_ > 0 && cnt > max_neighbors_cap_) {
                    cnt = max_neighbors_cap_;
                }
                out_scores[i0 + b] = 1.0 - static_cast<double>(cnt) * inv_num_window;
            }
        }
    }

    [[nodiscard]] std::vector<std::uint8_t> save_snapshot() const {
        BusyGuard guard(busy_);
        SnapshotWriter writer(kSchemaVersion);
        writer.write_u32(kModelTag);
        writer.write_u64(static_cast<std::uint64_t>(window_size_));
        writer.write_bool(max_radius_.has_value());
        writer.write_f64(max_radius_.value_or(0.0));
        writer.write_u64(static_cast<std::uint64_t>(calibration_size_));
        writer.write_f64(outlier_fraction_);
        writer.write_u64(static_cast<std::uint64_t>(max_neighbors_cap_));

        writer.write_bool(radius_.has_value());
        writer.write_f64(radius_.value_or(0.0));
        writer.write_u64(static_cast<std::uint64_t>(dim_));
        writer.write_u64(static_cast<std::uint64_t>(count_));
        writer.write_u64(static_cast<std::uint64_t>(next_slot_));

        // Write active ring rows (count_ * dim_).
        const std::size_t stored_elems = count_ * dim_;
        writer.write_vector(std::span<const double>(ring_.data(), stored_elems));

        // Calibrator state.
        writer.write_u64(static_cast<std::uint64_t>(cal_count_));
        const bool cal_active = is_calibrating_unlocked();
        writer.write_bool(cal_active);
        if (cal_active && cal_count_ > 0) {
            writer.write_vector(std::span<const double>(cal_points_.data(), cal_count_ * dim_));
            writer.write_vector(std::span<const double>(cal_nearest_.data(), cal_count_));
        }

        return writer.finalize();
    }

    void load_snapshot(std::span<const std::uint8_t> blob) {
        BusyGuard guard(busy_);
        SnapshotReader reader(blob, kSchemaVersion, kSchemaVersion);
        if (reader.read_u32() != kModelTag) {
            throw SadException(SadError::SerializationCorrupt, "Snapshot model tag is not ExactStorm");
        }

        const std::uint64_t ws64 = reader.read_u64();
        const bool has_max_r = reader.read_bool();
        const double max_r_val = reader.read_f64();
        const std::uint64_t cal_sz64 = reader.read_u64();
        const double out_frac = reader.read_f64_finite();
        const std::uint64_t cap64 = reader.read_u64();

        std::optional<double> max_r = std::nullopt;
        if (has_max_r) {
            if (!std::isfinite(max_r_val) || max_r_val < 0.0) {
                throw SadException(SadError::SerializationCorrupt, "ExactStorm snapshot invalid max_radius");
            }
            max_r = max_r_val;
        }
        const std::size_t ws = static_cast<std::size_t>(ws64);
        const std::size_t cal_sz = static_cast<std::size_t>(cal_sz64);
        validate_params(ws, max_r, cal_sz, out_frac);

        const bool has_r = reader.read_bool();
        const double r_val = reader.read_f64();
        std::optional<double> r_opt = std::nullopt;
        if (has_r) {
            if (!std::isfinite(r_val) || r_val < 0.0) {
                throw SadException(SadError::SerializationCorrupt, "ExactStorm snapshot invalid radius");
            }
            r_opt = r_val;
        }

        const std::uint64_t dim64 = reader.read_u64();
        const std::uint64_t cnt64 = reader.read_u64();
        const std::uint64_t next64 = reader.read_u64();
        if (cnt64 > ws64 || next64 >= ws64) {
            throw SadException(SadError::SerializationCorrupt, "ExactStorm snapshot ring indices invalid");
        }
        if (cnt64 > 0 && dim64 == 0) {
            throw SadException(SadError::SerializationCorrupt, "ExactStorm snapshot non-empty with d=0");
        }

        const std::size_t d = static_cast<std::size_t>(dim64);
        const std::size_t cnt = static_cast<std::size_t>(cnt64);
        std::size_t stored_elems = 0;
        if (!checked_mul(cnt, d, stored_elems)) {
            throw SadException(SadError::Overflow, "ExactStorm snapshot ring size overflow");
        }
        const auto ring_data = reader.read_vector<double>(stored_elems);
        if (ring_data.size() != stored_elems) {
            throw SadException(SadError::SerializationCorrupt, "ExactStorm snapshot ring length mismatch");
        }
        validate_no_nan_span(ring_data);

        const std::uint64_t cal_cnt64 = reader.read_u64();
        const bool cal_active = reader.read_bool();
        if (cal_cnt64 > cal_sz64) {
            throw SadException(SadError::SerializationCorrupt, "ExactStorm snapshot cal_count > calibration_size");
        }
        const std::size_t cal_cnt = static_cast<std::size_t>(cal_cnt64);

        ExactStorm tmp(ws, max_r, cal_sz, out_frac, static_cast<std::size_t>(cap64), max_bytes_);
        tmp.radius_ = r_opt;
        tmp.count_ = cnt;
        tmp.next_slot_ = static_cast<std::size_t>(next64);
        tmp.cal_count_ = cal_cnt;

        if (d > 0) {
            tmp.allocate_ring_unlocked(d);
            if (stored_elems > 0) {
                std::memcpy(tmp.ring_.data(), ring_data.data(), stored_elems * sizeof(double));
            }
        }

        if (cal_active && cal_cnt > 0) {
            if (d == 0) {
                throw SadException(SadError::SerializationCorrupt, "ExactStorm snapshot calibrating with d=0");
            }
            std::size_t cal_elems = 0;
            if (!checked_mul(cal_cnt, d, cal_elems)) {
                throw SadException(SadError::Overflow, "ExactStorm snapshot calibrator overflow");
            }
            const auto cp = reader.read_vector<double>(cal_elems);
            const auto cn = reader.read_vector<double>(cal_cnt);
            if (cp.size() != cal_elems || cn.size() != cal_cnt) {
                throw SadException(SadError::SerializationCorrupt, "ExactStorm snapshot calibrator length mismatch");
            }
            validate_no_nan_span(cp);
            validate_no_nan_span(cn);

            tmp.allocate_calibrator_unlocked(d);
            std::memcpy(tmp.cal_points_.data(), cp.data(), cal_elems * sizeof(double));
            std::memcpy(tmp.cal_nearest_.data(), cn.data(), cal_cnt * sizeof(double));
        }

        reader.verify_exhausted();
        commit_from_unlocked(std::move(tmp));
    }

    [[nodiscard]] std::size_t window_size() const noexcept { return window_size_; }
    [[nodiscard]] std::size_t count() const noexcept { return count_; }
    [[nodiscard]] std::size_t num_features() const noexcept { return dim_; }
    [[nodiscard]] std::optional<double> radius() const noexcept { return radius_; }
    [[nodiscard]] std::size_t max_neighbors_cap() const noexcept { return max_neighbors_cap_; }

private:
    struct ActiveSlices {
        const double* first = nullptr;
        std::size_t first_len = 0;
        const double* second = nullptr;
        std::size_t second_len = 0;
        std::size_t num_window = 0;
    };

    static std::size_t initial_scratch_bytes(std::size_t cal_size, std::size_t max_bytes) {
        std::size_t cal_bytes = 0;
        std::size_t need = 128ULL * 1024ULL;
        if (checked_mul(cal_size, sizeof(double), cal_bytes)) {
            need = std::max(need, cal_bytes + 4 * kCacheLine);
        }
        return std::min(need, max_bytes);
    }

    static void validate_params(
        std::size_t window_size,
        std::optional<double> max_radius,
        std::size_t calibration_size,
        double outlier_fraction) {
        if (window_size == 0) {
            throw SadException(SadError::InvalidArgument, "ExactStorm window_size must be >= 1");
        }
        if (max_radius.has_value() && (!std::isfinite(*max_radius) || *max_radius < 0.0)) {
            throw SadException(SadError::InvalidArgument, "ExactStorm max_radius must be finite and >= 0");
        }
        if (calibration_size == 0) {
            throw SadException(SadError::InvalidArgument, "ExactStorm calibration_size must be >= 1");
        }
        if (!std::isfinite(outlier_fraction) || outlier_fraction < 0.0 || outlier_fraction > 1.0) {
            throw SadException(SadError::InvalidArgument, "ExactStorm outlier_fraction must be in [0, 1]");
        }
    }

    [[nodiscard]] bool is_calibrating_unlocked() const noexcept {
        return !max_radius_.has_value() && cal_count_ < calibration_size_;
    }

    void allocate_ring_unlocked(std::size_t d) {
        std::size_t ring_elems = 0;
        std::size_t ring_bytes = 0;
        if (!checked_mul(window_size_, d, ring_elems) ||
            !checked_mul(ring_elems, sizeof(double), ring_bytes)) {
            throw SadException(SadError::Overflow, "ExactStorm ring allocation overflow");
        }
        if (ring_bytes > max_bytes_) {
            throw SadException(SadError::OutOfMemory, "ExactStorm ring exceeds max_bytes ceiling");
        }
        dim_ = d;
        ring_.resize(ring_elems);
    }

    void allocate_calibrator_unlocked(std::size_t d) {
        std::size_t cal_elems = 0;
        std::size_t cal_bytes = 0;
        if (!checked_mul(calibration_size_, d, cal_elems) ||
            !checked_mul(cal_elems, sizeof(double), cal_bytes)) {
            throw SadException(SadError::Overflow, "ExactStorm calibrator allocation overflow");
        }
        if (cal_bytes > max_bytes_) {
            throw SadException(SadError::OutOfMemory, "ExactStorm calibrator exceeds max_bytes ceiling");
        }
        cal_points_.resize(cal_elems);
        cal_nearest_.resize(calibration_size_);
        for (std::size_t i = 0; i < calibration_size_; ++i) {
            cal_nearest_[i] = std::numeric_limits<double>::infinity();
        }
    }

    [[nodiscard]] ActiveSlices active_slices_unlocked() const noexcept {
        if (count_ == 0 || dim_ == 0) {
            return ActiveSlices{};
        }
        if (count_ < window_size_) {
            return ActiveSlices{ring_.data(), count_, nullptr, 0, count_};
        }
        const std::size_t slot = next_slot_;
        const std::size_t second_len = window_size_ - slot - 1;
        return ActiveSlices{
            ring_.data(),
            slot,
            ring_.data() + (slot + 1) * dim_,
            second_len,
            window_size_ - 1};
    }

    [[nodiscard]] double numpy_linear_quantile_unlocked(
        const double* values, std::size_t m, double q) const {
        ScratchArena::ScopedMark mark(scratch_);
        double* tmp = scratch_.allocate<double>(m);
        std::memcpy(tmp, values, m * sizeof(double));
        std::sort(tmp, tmp + m);

        const double h = q * static_cast<double>(m - 1);
        const std::size_t lo = static_cast<std::size_t>(std::floor(h));
        const std::size_t hi = std::min<std::size_t>(
            m - 1, static_cast<std::size_t>(std::ceil(h)));
        if (lo == hi) {
            return tmp[lo];
        }
        const double frac = h - static_cast<double>(lo);
        return tmp[lo] + frac * (tmp[hi] - tmp[lo]);
    }

    void update_calibrator_unlocked(std::span<const double> x) {
        if (cal_count_ == 0) {
            allocate_calibrator_unlocked(x.size());
        } else {
            double min_dist = std::numeric_limits<double>::infinity();
            for (std::size_t i = 0; i < cal_count_; ++i) {
                const double d = std::sqrt(
                    l2_sq_f64(cal_points_.data() + i * dim_, x.data(), dim_));
                if (d < cal_nearest_[i]) {
                    cal_nearest_[i] = d;
                }
                if (d < min_dist) {
                    min_dist = d;
                }
            }
            cal_nearest_[cal_count_] = min_dist;
        }

        std::memcpy(cal_points_.data() + cal_count_ * dim_, x.data(), dim_ * sizeof(double));
        cal_count_ += 1;

        if (cal_count_ >= 2) {
            radius_ = numpy_linear_quantile_unlocked(
                cal_nearest_.data(), cal_count_, 1.0 - outlier_fraction_);
        }
        if (cal_count_ == calibration_size_) {
            // Release calibration buffers once calibration completes.
            cal_points_ = AlignedBuffer<double>(max_bytes_);
            cal_nearest_ = AlignedBuffer<double>(max_bytes_);
        }
    }

    void fit_partial_unlocked(std::span<const double> x) {
        if (dim_ == 0) {
            allocate_ring_unlocked(x.size());
        } else if (x.size() != dim_) {
            throw SadException(
                SadError::DimensionMismatch,
                "ExactStorm expected " + std::to_string(dim_) +
                    " features, got " + std::to_string(x.size()));
        }

        std::memcpy(ring_.data() + next_slot_ * dim_, x.data(), dim_ * sizeof(double));
        next_slot_ = (next_slot_ + 1) % window_size_;
        if (count_ < window_size_) {
            count_ += 1;
        }

        if (is_calibrating_unlocked()) {
            update_calibrator_unlocked(x);
        }
    }

    [[nodiscard]] double score_partial_unlocked(const double* query) const noexcept {
        const ActiveSlices slices = active_slices_unlocked();
        if (slices.num_window == 0 || !radius_.has_value()) {
            return 1.0;
        }

        const double r = *radius_;
        const double r_sq = r * r;
        const bool use_sq = std::isfinite(r_sq) && (r == 0.0 || r_sq > 0.0);

        std::size_t neighbors = 0;
        auto scan_slice = [&](const double* base, std::size_t len) {
            for (std::size_t i = 0; i < len; ++i) {
                const double dsq = l2_sq_f64(base + i * dim_, query, dim_);
                const bool within = use_sq ? (dsq <= r_sq) : (std::sqrt(dsq) <= r);
                if (within) {
                    ++neighbors;
                    if (max_neighbors_cap_ > 0 && neighbors >= max_neighbors_cap_) {
                        return;
                    }
                }
            }
        };

        if (slices.first_len > 0) {
            scan_slice(slices.first, slices.first_len);
        }
        if (slices.second_len > 0 &&
            (max_neighbors_cap_ == 0 || neighbors < max_neighbors_cap_)) {
            scan_slice(slices.second, slices.second_len);
        }

        return 1.0 - static_cast<double>(neighbors) / static_cast<double>(slices.num_window);
    }

    void commit_from_unlocked(ExactStorm&& other) noexcept {
        window_size_ = other.window_size_;
        max_radius_ = other.max_radius_;
        calibration_size_ = other.calibration_size_;
        outlier_fraction_ = other.outlier_fraction_;
        max_neighbors_cap_ = other.max_neighbors_cap_;
        max_bytes_ = other.max_bytes_;
        radius_ = other.radius_;
        dim_ = other.dim_;
        count_ = other.count_;
        next_slot_ = other.next_slot_;
        cal_count_ = other.cal_count_;
        ring_ = std::move(other.ring_);
        cal_points_ = std::move(other.cal_points_);
        cal_nearest_ = std::move(other.cal_nearest_);
        scratch_ = std::move(other.scratch_);
    }

    std::size_t window_size_;
    std::optional<double> max_radius_;
    std::size_t calibration_size_;
    double outlier_fraction_;
    std::size_t max_neighbors_cap_;
    std::size_t max_bytes_;

    std::optional<double> radius_;
    std::size_t dim_ = 0;
    std::size_t count_ = 0;
    std::size_t next_slot_ = 0;
    std::size_t cal_count_ = 0;

    AlignedBuffer<double> ring_;
    AlignedBuffer<double> cal_points_;
    AlignedBuffer<double> cal_nearest_;

    mutable ScratchArena scratch_;
    mutable BusyFlag busy_;
};

}  // namespace sad::models
