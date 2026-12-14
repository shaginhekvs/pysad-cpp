#pragma once

#include <sad/allocators.hpp>
#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/serialization.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace sad::models {

// ============================================================================
// PEWMA: Probabilistic Exponentially Weighted Moving Average
// ============================================================================

class PEWMA {
public:
    static constexpr std::uint32_t kModelTag = 0x5045574Du;  // 'PEWM'
    static constexpr std::uint32_t kSchemaVersion = 1u;

    explicit PEWMA(
        double alpha = 0.99,
        double beta = 1.0,
        std::size_t training_period = 14)
        : alpha_(alpha),
          beta_(beta),
          training_period_(training_period) {
        validate_params(alpha_, beta_, training_period_);
    }

    void fit_partial(double x) {
        BusyGuard guard(busy_);
        validate_no_nan_scalar(x);
        fit_partial_unlocked(x);
    }

    void fit_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        const double v = extract_univariate(x, "PEWMA");
        fit_partial_unlocked(v);
    }

    [[nodiscard]] double score_partial(double x) const {
        BusyGuard guard(busy_);
        validate_no_nan_scalar(x);
        return score_partial_unlocked(x);
    }

    [[nodiscard]] double score_partial(std::span<const double> x) const {
        BusyGuard guard(busy_);
        const double v = extract_univariate(x, "PEWMA");
        return score_partial_unlocked(v);
    }

    [[nodiscard]] double fit_score_partial(double x) {
        BusyGuard guard(busy_);
        validate_no_nan_scalar(x);
        const double score = score_partial_unlocked(x);
        fit_partial_unlocked(x);
        return score;
    }

    [[nodiscard]] double fit_score_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        const double v = extract_univariate(x, "PEWMA");
        const double score = score_partial_unlocked(v);
        fit_partial_unlocked(v);
        return score;
    }

    void fit_score_batch(const double* X, std::size_t n, double* out_scores) {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (X == nullptr || out_scores == nullptr) {
            throw SadException(SadError::InvalidArgument, "PEWMA fit_score_batch null pointer");
        }
        validate_no_nan_span(std::span<const double>(X, n));
        for (std::size_t i = 0; i < n; ++i) {
            const double v = X[i];
            out_scores[i] = score_partial_unlocked(v);
            fit_partial_unlocked(v);
        }
    }

    void score_batch(const double* X, std::size_t n, double* out_scores) const {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (X == nullptr || out_scores == nullptr) {
            throw SadException(SadError::InvalidArgument, "PEWMA score_batch null pointer");
        }
        validate_no_nan_span(std::span<const double>(X, n));
        for (std::size_t i = 0; i < n; ++i) {
            out_scores[i] = score_partial_unlocked(X[i]);
        }
    }

    [[nodiscard]] std::vector<std::uint8_t> save_snapshot() const {
        BusyGuard guard(busy_);
        SnapshotWriter writer(kSchemaVersion);
        writer.write_u32(kModelTag);
        writer.write_f64(alpha_);
        writer.write_f64(beta_);
        writer.write_u64(static_cast<std::uint64_t>(training_period_));
        writer.write_u64(count_);
        writer.write_f64(s1_);
        writer.write_f64(s2_);
        return writer.finalize();
    }

    void load_snapshot(std::span<const std::uint8_t> blob) {
        BusyGuard guard(busy_);
        SnapshotReader reader(blob, kSchemaVersion, kSchemaVersion);
        if (reader.read_u32() != kModelTag) {
            throw SadException(SadError::SerializationCorrupt, "Snapshot model tag is not PEWMA");
        }
        const double alpha = reader.read_f64_finite();
        const double beta = reader.read_f64_finite();
        const std::uint64_t tp64 = reader.read_u64();
        const std::uint64_t cnt = reader.read_u64();
        const double s1 = reader.read_f64();
        const double s2 = reader.read_f64();
        reader.verify_exhausted();

        validate_params(alpha, beta, static_cast<std::size_t>(tp64));
        if (std::isnan(s1) || std::isnan(s2)) {
            throw SadException(SadError::SerializationCorrupt, "PEWMA snapshot contains NaN state");
        }

        alpha_ = alpha;
        beta_ = beta;
        training_period_ = static_cast<std::size_t>(tp64);
        count_ = cnt;
        s1_ = s1;
        s2_ = s2;
    }

    [[nodiscard]] double alpha() const noexcept { return alpha_; }
    [[nodiscard]] double beta() const noexcept { return beta_; }
    [[nodiscard]] std::size_t training_period() const noexcept { return training_period_; }
    [[nodiscard]] std::uint64_t count() const noexcept { return count_; }
    [[nodiscard]] double s1() const noexcept { return s1_; }
    [[nodiscard]] double s2() const noexcept { return s2_; }

private:
    static constexpr double kSqrt2Pi = 2.506628274631000502415765284811;  // sqrt(2 * pi)

    static void validate_params(double alpha, double beta, std::size_t training_period) {
        if (!std::isfinite(alpha) || alpha < 0.0 || alpha > 1.0) {
            throw SadException(SadError::InvalidArgument, "PEWMA alpha must be in [0, 1]");
        }
        if (!std::isfinite(beta) || beta < 0.0 || beta > 1.0) {
            throw SadException(SadError::InvalidArgument, "PEWMA beta must be in [0, 1]");
        }
        if (training_period < 1) {
            throw SadException(SadError::InvalidArgument, "PEWMA training_period must be >= 1");
        }
    }

    static void validate_no_nan_scalar(double x) {
        if (std::isnan(x)) {
            throw SadException(SadError::NonFiniteInput, "PEWMA does not accept NaN values");
        }
    }

    static double extract_univariate(std::span<const double> x, const char* name) {
        if (x.size() != 1) {
            throw SadException(
                SadError::DimensionMismatch,
                std::string(name) + " is univariate: expected 1 feature, got " +
                    std::to_string(x.size()));
        }
        if (std::isnan(x[0])) {
            throw SadException(
                SadError::NonFiniteInput,
                std::string(name) + " does not accept NaN values");
        }
        return x[0];
    }

    [[nodiscard]] double z_score_unlocked(double x) const noexcept {
        const double variance = s2_ - s1_ * s1_;
        return (variance > 0.0) ? ((x - s1_) / std::sqrt(variance)) : 0.0;
    }

    [[nodiscard]] double score_partial_unlocked(double x) const noexcept {
        return std::abs(z_score_unlocked(x));
    }

    void fit_partial_unlocked(double x) noexcept {
        count_ += 1;
        double weight = 0.0;
        if (count_ <= static_cast<std::uint64_t>(training_period_)) {
            weight = 1.0 - 1.0 / static_cast<double>(count_);
        } else {
            const double z = z_score_unlocked(x);
            const double p = std::exp(-(z * z) / 2.0) / kSqrt2Pi;
            weight = (1.0 - beta_ * p) * alpha_;
        }
        s1_ = weight * s1_ + (1.0 - weight) * x;
        s2_ = weight * s2_ + (1.0 - weight) * (x * x);
    }

    double alpha_;
    double beta_;
    std::size_t training_period_;
    std::uint64_t count_ = 0;
    double s1_ = 0.0;
    double s2_ = 0.0;
    mutable BusyFlag busy_;
};

// ============================================================================
// MedianAbsoluteDeviation: Exact Sliding-Window Median + O(log m) MAD
// ============================================================================

class MedianAbsoluteDeviation {
public:
    static constexpr std::uint32_t kModelTag = 0x4D414431u;  // 'MAD1'
    static constexpr std::uint32_t kSchemaVersion = 1u;

    explicit MedianAbsoluteDeviation(
        std::size_t window_size = 500,
        bool absolute = true,
        double b = 1.4826,
        std::size_t max_bytes = kDefaultMaxBytes)
        : window_size_(window_size),
          absolute_(absolute),
          b_(b),
          max_bytes_(max_bytes),
          ring_(max_bytes),
          sorted_(max_bytes) {
        validate_params(window_size_, b_);
        std::size_t buf_bytes = 0;
        if (!checked_mul(window_size_, 2 * sizeof(double), buf_bytes)) {
            throw SadException(SadError::Overflow, "MAD buffer size overflow");
        }
        if (buf_bytes > max_bytes_) {
            throw SadException(SadError::OutOfMemory, "MAD window exceeds max_bytes ceiling");
        }
        ring_.resize(window_size_);
        sorted_.resize(window_size_);
    }

    void fit_partial(double x) {
        BusyGuard guard(busy_);
        validate_no_nan_scalar(x);
        fit_partial_unlocked(x);
    }

    void fit_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        const double v = extract_univariate(x);
        fit_partial_unlocked(v);
    }

    [[nodiscard]] double score_partial(double x) const {
        BusyGuard guard(busy_);
        validate_no_nan_scalar(x);
        return score_partial_unlocked(x);
    }

    [[nodiscard]] double score_partial(std::span<const double> x) const {
        BusyGuard guard(busy_);
        const double v = extract_univariate(x);
        return score_partial_unlocked(v);
    }

    [[nodiscard]] double fit_score_partial(double x) {
        BusyGuard guard(busy_);
        validate_no_nan_scalar(x);
        const double score = score_partial_unlocked(x);
        fit_partial_unlocked(x);
        return score;
    }

    [[nodiscard]] double fit_score_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        const double v = extract_univariate(x);
        const double score = score_partial_unlocked(v);
        fit_partial_unlocked(v);
        return score;
    }

    void fit_score_batch(const double* X, std::size_t n, double* out_scores) {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (X == nullptr || out_scores == nullptr) {
            throw SadException(SadError::InvalidArgument, "MAD fit_score_batch null pointer");
        }
        validate_no_nan_span(std::span<const double>(X, n));
        for (std::size_t i = 0; i < n; ++i) {
            const double v = X[i];
            out_scores[i] = score_partial_unlocked(v);
            fit_partial_unlocked(v);
        }
    }

    void score_batch(const double* X, std::size_t n, double* out_scores) const {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (X == nullptr || out_scores == nullptr) {
            throw SadException(SadError::InvalidArgument, "MAD score_batch null pointer");
        }
        validate_no_nan_span(std::span<const double>(X, n));
        for (std::size_t i = 0; i < n; ++i) {
            out_scores[i] = score_partial_unlocked(X[i]);
        }
    }

    [[nodiscard]] std::vector<std::uint8_t> save_snapshot() const {
        BusyGuard guard(busy_);
        SnapshotWriter writer(kSchemaVersion);
        writer.write_u32(kModelTag);
        writer.write_u64(static_cast<std::uint64_t>(window_size_));
        writer.write_bool(absolute_);
        writer.write_f64(b_);

        // Serialize FIFO window in chronological oldest-first order.
        std::vector<double> ordered;
        ordered.reserve(count_);
        const std::size_t start = (count_ < window_size_) ? 0ULL : head_;
        for (std::size_t i = 0; i < count_; ++i) {
            ordered.push_back(ring_[(start + i) % window_size_]);
        }
        writer.write_vector(ordered);
        return writer.finalize();
    }

    void load_snapshot(std::span<const std::uint8_t> blob) {
        BusyGuard guard(busy_);
        SnapshotReader reader(blob, kSchemaVersion, kSchemaVersion);
        if (reader.read_u32() != kModelTag) {
            throw SadException(SadError::SerializationCorrupt, "Snapshot model tag is not MAD");
        }
        const std::uint64_t ws64 = reader.read_u64();
        const bool abs_flag = reader.read_bool();
        const double b_val = reader.read_f64_finite();
        if (ws64 == 0) {
            throw SadException(SadError::SerializationCorrupt, "MAD snapshot window_size is 0");
        }
        const std::size_t ws = static_cast<std::size_t>(ws64);
        validate_params(ws, b_val);

        const auto ordered = reader.read_vector<double>(ws);
        if (ordered.size() > ws) {
            throw SadException(SadError::SerializationCorrupt, "MAD snapshot count exceeds window_size");
        }
        validate_no_nan_span(ordered);
        reader.verify_exhausted();

        MedianAbsoluteDeviation tmp(ws, abs_flag, b_val, max_bytes_);
        tmp.count_ = ordered.size();
        tmp.head_ = 0;
        if (!ordered.empty()) {
            std::memcpy(tmp.ring_.data(), ordered.data(), ordered.size() * sizeof(double));
            std::memcpy(tmp.sorted_.data(), ordered.data(), ordered.size() * sizeof(double));
            std::sort(tmp.sorted_.data(), tmp.sorted_.data() + ordered.size());
        }

        commit_from_unlocked(std::move(tmp));
    }

    [[nodiscard]] std::size_t window_size() const noexcept { return window_size_; }
    [[nodiscard]] std::size_t count() const noexcept { return count_; }
    [[nodiscard]] bool absolute() const noexcept { return absolute_; }
    [[nodiscard]] double b() const noexcept { return b_; }

private:
    static void validate_params(std::size_t window_size, double b) {
        if (window_size < 1) {
            throw SadException(SadError::InvalidArgument, "MAD window_size must be >= 1");
        }
        if (!std::isfinite(b)) {
            throw SadException(SadError::InvalidArgument, "MAD scale factor b must be finite");
        }
    }

    static void validate_no_nan_scalar(double x) {
        if (std::isnan(x)) {
            throw SadException(
                SadError::NonFiniteInput,
                "MedianAbsoluteDeviation does not accept NaN values");
        }
    }

    static double extract_univariate(std::span<const double> x) {
        if (x.size() != 1) {
            throw SadException(
                SadError::DimensionMismatch,
                "MedianAbsoluteDeviation is univariate: expected 1 feature, got " +
                    std::to_string(x.size()));
        }
        validate_no_nan_scalar(x[0]);
        return x[0];
    }

    // Exact O(log m) two-pointer binary search matching upstream pysad/utils/window.py::_kth_abs_dev.
    [[nodiscard]] static double kth_abs_dev(
        const double* sub,
        std::size_t m,
        double center,
        std::size_t h,
        std::size_t k) noexcept {
        const std::size_t left_len = h;
        const std::size_t right_len = m - h;
        std::size_t low = (k > right_len) ? (k - right_len) : 0ULL;
        std::size_t high = std::min(k, left_len);
        while (low < high) {
            const std::size_t i = (low + high) >> 1u;
            const std::size_t j = k - i;
            if (sub[h + j - 1] - center > center - sub[h - 1 - i]) {
                low = i + 1;
            } else {
                high = i;
            }
        }
        const std::size_t i = low;
        const std::size_t j = k - i;
        if (i == left_len) {
            return sub[h + j] - center;
        }
        if (j == right_len) {
            return center - sub[h - 1 - i];
        }
        const double a_val = center - sub[h - 1 - i];
        const double b_val = sub[h + j] - center;
        return (a_val <= b_val) ? a_val : b_val;
    }

    void fit_partial_unlocked(double val) noexcept {
        double* sdata = sorted_.data();
        std::size_t cur_len = count_;

        if (count_ == window_size_) {
            const double old = ring_[head_];
            ring_[head_] = val;
            head_ = (head_ + 1) % window_size_;

            double* pos = std::lower_bound(sdata, sdata + cur_len, old);
            const std::size_t idx = static_cast<std::size_t>(pos - sdata);
            if (idx < cur_len) {
                const std::size_t tail = cur_len - idx - 1;
                if (tail > 0) {
                    std::memmove(sdata + idx, sdata + idx + 1, tail * sizeof(double));
                }
                cur_len -= 1;
            }
        } else {
            ring_[count_] = val;
            count_ += 1;
        }

        double* ins = std::upper_bound(sdata, sdata + cur_len, val);
        const std::size_t ins_idx = static_cast<std::size_t>(ins - sdata);
        const std::size_t move_cnt = cur_len - ins_idx;
        if (move_cnt > 0) {
            std::memmove(sdata + ins_idx + 1, sdata + ins_idx, move_cnt * sizeof(double));
        }
        sdata[ins_idx] = val;
    }

    [[nodiscard]] double score_partial_unlocked(double val) const noexcept {
        if (count_ == 0) {
            return 0.0;
        }
        const double* sdata = sorted_.data();
        const std::size_t m = count_;
        const std::size_t h = m >> 1u;
        const double median =
            (m & 1u) ? sdata[h] : (0.5 * (sdata[h - 1] + sdata[h]));
        const double mad =
            (m & 1u)
                ? kth_abs_dev(sdata, m, median, h, h)
                : (0.5 * (kth_abs_dev(sdata, m, median, h, h - 1) +
                          kth_abs_dev(sdata, m, median, h, h)));
        const double scale = b_ * mad;
        const double score = (val - median) / (scale > 0.0 ? scale : 1e-10);
        return absolute_ ? std::abs(score) : score;
    }

    void commit_from_unlocked(MedianAbsoluteDeviation&& other) noexcept {
        window_size_ = other.window_size_;
        absolute_ = other.absolute_;
        b_ = other.b_;
        max_bytes_ = other.max_bytes_;
        count_ = other.count_;
        head_ = other.head_;
        ring_ = std::move(other.ring_);
        sorted_ = std::move(other.sorted_);
    }

    std::size_t window_size_;
    bool absolute_;
    double b_;
    std::size_t max_bytes_;
    std::size_t count_ = 0;
    std::size_t head_ = 0;

    AlignedBuffer<double> ring_;
    AlignedBuffer<double> sorted_;
    mutable BusyFlag busy_;
};

// ============================================================================
// StandardAbsoluteDeviation: Online Welford Variance + Mean / Sliding Median
// ============================================================================

enum class SubtractedStat : std::uint8_t {
    Mean = 0,
    Median = 1
};

class StandardAbsoluteDeviation {
public:
    static constexpr std::uint32_t kModelTag = 0x53414431u;  // 'SAD1'
    static constexpr std::uint32_t kSchemaVersion = 1u;

    explicit StandardAbsoluteDeviation(
        SubtractedStat subtracted_statistic = SubtractedStat::Mean,
        bool absolute = true,
        std::size_t window_size = 500,
        std::size_t max_bytes = kDefaultMaxBytes)
        : subtracted_statistic_(subtracted_statistic),
          absolute_(absolute),
          window_size_(window_size),
          max_bytes_(max_bytes),
          ring_(max_bytes),
          sorted_(max_bytes) {
        validate_params(subtracted_statistic_, window_size_);
        if (subtracted_statistic_ == SubtractedStat::Median) {
            std::size_t buf_bytes = 0;
            if (!checked_mul(window_size_, 2 * sizeof(double), buf_bytes)) {
                throw SadException(SadError::Overflow, "StandardAbsoluteDeviation buffer size overflow");
            }
            if (buf_bytes > max_bytes_) {
                throw SadException(
                    SadError::OutOfMemory,
                    "StandardAbsoluteDeviation window exceeds max_bytes ceiling");
            }
            ring_.resize(window_size_);
            sorted_.resize(window_size_);
        }
    }

    void fit_partial(double x) {
        BusyGuard guard(busy_);
        validate_no_nan_scalar(x);
        fit_partial_unlocked(x);
    }

    void fit_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        const double v = extract_univariate(x);
        fit_partial_unlocked(v);
    }

    [[nodiscard]] double score_partial(double x) const {
        BusyGuard guard(busy_);
        validate_no_nan_scalar(x);
        return score_partial_unlocked(x);
    }

    [[nodiscard]] double score_partial(std::span<const double> x) const {
        BusyGuard guard(busy_);
        const double v = extract_univariate(x);
        return score_partial_unlocked(v);
    }

    [[nodiscard]] double fit_score_partial(double x) {
        BusyGuard guard(busy_);
        validate_no_nan_scalar(x);
        const double score = score_partial_unlocked(x);
        fit_partial_unlocked(x);
        return score;
    }

    [[nodiscard]] double fit_score_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        const double v = extract_univariate(x);
        const double score = score_partial_unlocked(v);
        fit_partial_unlocked(v);
        return score;
    }

    void fit_batch(const double* X, std::size_t n) {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (X == nullptr) {
            throw SadException(
                SadError::InvalidArgument, "StandardAbsoluteDeviation fit_batch null pointer");
        }
        validate_no_nan_span(std::span<const double>(X, n));
        for (std::size_t i = 0; i < n; ++i) {
            fit_partial_unlocked(X[i]);
        }
    }

    void fit_score_batch(const double* X, std::size_t n, double* out_scores) {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (X == nullptr || out_scores == nullptr) {
            throw SadException(
                SadError::InvalidArgument, "StandardAbsoluteDeviation fit_score_batch null pointer");
        }
        validate_no_nan_span(std::span<const double>(X, n));
        for (std::size_t i = 0; i < n; ++i) {
            const double v = X[i];
            out_scores[i] = score_partial_unlocked(v);
            fit_partial_unlocked(v);
        }
    }

    void score_batch(const double* X, std::size_t n, double* out_scores) const {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (X == nullptr || out_scores == nullptr) {
            throw SadException(
                SadError::InvalidArgument, "StandardAbsoluteDeviation score_batch null pointer");
        }
        validate_no_nan_span(std::span<const double>(X, n));
        for (std::size_t i = 0; i < n; ++i) {
            out_scores[i] = score_partial_unlocked(X[i]);
        }
    }

    [[nodiscard]] std::vector<std::uint8_t> save_snapshot() const {
        BusyGuard guard(busy_);
        SnapshotWriter writer(kSchemaVersion);
        writer.write_u32(kModelTag);
        writer.write_u8(static_cast<std::uint8_t>(subtracted_statistic_));
        writer.write_bool(absolute_);
        writer.write_u64(static_cast<std::uint64_t>(window_size_));
        writer.write_u64(count_);
        writer.write_f64(mean_);
        writer.write_f64(m2_);

        std::vector<double> ordered;
        if (subtracted_statistic_ == SubtractedStat::Median) {
            ordered.reserve(win_count_);
            const std::size_t start = (win_count_ < window_size_) ? 0ULL : win_head_;
            for (std::size_t i = 0; i < win_count_; ++i) {
                ordered.push_back(ring_[(start + i) % window_size_]);
            }
        }
        writer.write_vector(ordered);
        return writer.finalize();
    }

    void load_snapshot(std::span<const std::uint8_t> blob) {
        BusyGuard guard(busy_);
        SnapshotReader reader(blob, kSchemaVersion, kSchemaVersion);
        if (reader.read_u32() != kModelTag) {
            throw SadException(
                SadError::SerializationCorrupt,
                "Snapshot model tag is not StandardAbsoluteDeviation");
        }
        const std::uint8_t stat_raw = reader.read_u8();
        if (stat_raw > static_cast<std::uint8_t>(SubtractedStat::Median)) {
            throw SadException(
                SadError::SerializationCorrupt,
                "Invalid subtracted_statistic enum in StandardAbsoluteDeviation snapshot");
        }
        const auto stat = static_cast<SubtractedStat>(stat_raw);
        const bool abs_flag = reader.read_bool();
        const std::uint64_t ws64 = reader.read_u64();
        const std::uint64_t cnt = reader.read_u64();
        const double mean = reader.read_f64();
        const double m2 = reader.read_f64();

        if (ws64 == 0) {
            throw SadException(
                SadError::SerializationCorrupt,
                "StandardAbsoluteDeviation snapshot window_size is 0");
        }
        const std::size_t ws = static_cast<std::size_t>(ws64);
        validate_params(stat, ws);

        if (std::isnan(mean) || std::isnan(m2) || m2 < 0.0) {
            throw SadException(
                SadError::SerializationCorrupt,
                "StandardAbsoluteDeviation snapshot contains invalid Welford state");
        }

        const std::size_t max_win = (stat == SubtractedStat::Median) ? ws : 0ULL;
        const auto ordered = reader.read_vector<double>(max_win);
        reader.verify_exhausted();

        if (stat == SubtractedStat::Mean && !ordered.empty()) {
            throw SadException(
                SadError::SerializationCorrupt,
                "StandardAbsoluteDeviation Mean snapshot should have empty window");
        }
        if (stat == SubtractedStat::Median) {
            const std::uint64_t expected_win = std::min<std::uint64_t>(cnt, ws64);
            if (static_cast<std::uint64_t>(ordered.size()) != expected_win) {
                throw SadException(
                    SadError::SerializationCorrupt,
                    "StandardAbsoluteDeviation Median snapshot window size mismatch");
            }
            validate_no_nan_span(ordered);
        }

        StandardAbsoluteDeviation tmp(stat, abs_flag, ws, max_bytes_);
        tmp.count_ = cnt;
        tmp.mean_ = mean;
        tmp.m2_ = m2;
        if (stat == SubtractedStat::Median && !ordered.empty()) {
            tmp.win_count_ = ordered.size();
            tmp.win_head_ = 0;
            std::memcpy(tmp.ring_.data(), ordered.data(), ordered.size() * sizeof(double));
            std::memcpy(tmp.sorted_.data(), ordered.data(), ordered.size() * sizeof(double));
            std::sort(tmp.sorted_.data(), tmp.sorted_.data() + ordered.size());
        }

        commit_from_unlocked(std::move(tmp));
    }

    [[nodiscard]] SubtractedStat subtracted_statistic() const noexcept {
        return subtracted_statistic_;
    }
    [[nodiscard]] bool absolute() const noexcept { return absolute_; }
    [[nodiscard]] std::size_t window_size() const noexcept { return window_size_; }
    [[nodiscard]] std::uint64_t count() const noexcept { return count_; }
    [[nodiscard]] double mean() const noexcept { return mean_; }
    [[nodiscard]] double m2() const noexcept { return m2_; }
    [[nodiscard]] std::size_t win_count() const noexcept { return win_count_; }

private:
    static void validate_params(SubtractedStat stat, std::size_t window_size) {
        if (stat != SubtractedStat::Mean && stat != SubtractedStat::Median) {
            throw SadException(
                SadError::InvalidArgument,
                "StandardAbsoluteDeviation subtracted_statistic must be Mean or Median");
        }
        if (window_size < 1) {
            throw SadException(
                SadError::InvalidArgument,
                "StandardAbsoluteDeviation window_size must be >= 1");
        }
    }

    static void validate_no_nan_scalar(double x) {
        if (std::isnan(x)) {
            throw SadException(
                SadError::NonFiniteInput,
                "StandardAbsoluteDeviation does not accept NaN values");
        }
    }

    static double extract_univariate(std::span<const double> x) {
        if (x.size() != 1) {
            throw SadException(
                SadError::DimensionMismatch,
                "StandardAbsoluteDeviation is univariate: expected 1 feature, got " +
                    std::to_string(x.size()));
        }
        validate_no_nan_scalar(x[0]);
        return x[0];
    }

    void fit_partial_unlocked(double val) noexcept {
        // Exact Welford online population variance (never evicts).
        count_ += 1;
        const double delta = val - mean_;
        mean_ = mean_ + delta / static_cast<double>(count_);
        m2_ = m2_ + delta * (val - mean_);

        if (subtracted_statistic_ == SubtractedStat::Median) {
            double* sdata = sorted_.data();
            std::size_t cur_len = win_count_;

            if (win_count_ == window_size_) {
                const double old = ring_[win_head_];
                ring_[win_head_] = val;
                win_head_ = (win_head_ + 1) % window_size_;

                double* pos = std::lower_bound(sdata, sdata + cur_len, old);
                const std::size_t idx = static_cast<std::size_t>(pos - sdata);
                if (idx < cur_len) {
                    const std::size_t tail = cur_len - idx - 1;
                    if (tail > 0) {
                        std::memmove(sdata + idx, sdata + idx + 1, tail * sizeof(double));
                    }
                    cur_len -= 1;
                }
            } else {
                ring_[win_count_] = val;
                win_count_ += 1;
            }

            double* ins = std::upper_bound(sdata, sdata + cur_len, val);
            const std::size_t ins_idx = static_cast<std::size_t>(ins - sdata);
            const std::size_t move_cnt = cur_len - ins_idx;
            if (move_cnt > 0) {
                std::memmove(sdata + ins_idx + 1, sdata + ins_idx, move_cnt * sizeof(double));
            }
            sdata[ins_idx] = val;
        }
    }

    [[nodiscard]] double score_partial_unlocked(double val) const noexcept {
        if (count_ == 0) {
            return 0.0;
        }
        double sub = mean_;
        if (subtracted_statistic_ == SubtractedStat::Median) {
            const double* sdata = sorted_.data();
            const std::size_t m = win_count_;
            const std::size_t h = m >> 1u;
            sub = (m & 1u) ? sdata[h] : (0.5 * (sdata[h - 1] + sdata[h]));
        }
        const double dev = std::sqrt(std::max(0.0, m2_ / static_cast<double>(count_)));
        const double score = (val - sub) / (dev + 1e-10);
        return absolute_ ? std::abs(score) : score;
    }

    void commit_from_unlocked(StandardAbsoluteDeviation&& other) noexcept {
        subtracted_statistic_ = other.subtracted_statistic_;
        absolute_ = other.absolute_;
        window_size_ = other.window_size_;
        max_bytes_ = other.max_bytes_;
        count_ = other.count_;
        mean_ = other.mean_;
        m2_ = other.m2_;
        win_count_ = other.win_count_;
        win_head_ = other.win_head_;
        ring_ = std::move(other.ring_);
        sorted_ = std::move(other.sorted_);
    }

    SubtractedStat subtracted_statistic_;
    bool absolute_;
    std::size_t window_size_;
    std::size_t max_bytes_;
    std::uint64_t count_ = 0;
    double mean_ = 0.0;
    double m2_ = 0.0;

    std::size_t win_count_ = 0;
    std::size_t win_head_ = 0;
    AlignedBuffer<double> ring_;
    AlignedBuffer<double> sorted_;
    mutable BusyFlag busy_;
};

}  // namespace sad::models
