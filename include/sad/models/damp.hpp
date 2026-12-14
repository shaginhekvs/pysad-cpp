#pragma once

#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/fft.hpp>
#include <sad/serialization.hpp>
#include <sad/simd.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace sad::models {

// ============================================================================
// DAMP: Discord Aware Matrix Profile (Online X-Lag-Amnesic DAMP)
// 100% deterministic (zero RNG), strict IEEE-754 float64.
// ============================================================================

class DAMP {
public:
    static constexpr std::uint32_t kModelTag = 0x44414D50u;  // 'DAMP'
    static constexpr std::uint32_t kSchemaVersion = 1u;

    explicit DAMP(
        std::size_t window_length,
        std::size_t history_size = 10000,
        std::optional<std::size_t> probationary_period = std::nullopt) {
        init_from_params(window_length, history_size, probationary_period);
    }

    void fit_partial(double x) {
        BusyGuard guard(busy_);
        validate_finite_scalar(x);
        const double score = backward_processing_unlocked(x);
        learn_unlocked(x, score);
    }

    void fit_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        const double v = extract_univariate(x);
        const double score = backward_processing_unlocked(v);
        learn_unlocked(v, score);
    }

    [[nodiscard]] double score_partial(double x) const {
        BusyGuard guard(busy_);
        validate_finite_scalar(x);
        return backward_processing_unlocked(x);
    }

    [[nodiscard]] double score_partial(std::span<const double> x) const {
        BusyGuard guard(busy_);
        const double v = extract_univariate(x);
        return backward_processing_unlocked(v);
    }

    [[nodiscard]] double fit_score_partial(double x) {
        BusyGuard guard(busy_);
        validate_finite_scalar(x);
        const double score = backward_processing_unlocked(x);
        learn_unlocked(x, score);
        return score;
    }

    [[nodiscard]] double fit_score_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        const double v = extract_univariate(x);
        const double score = backward_processing_unlocked(v);
        learn_unlocked(v, score);
        return score;
    }

    void fit_score_batch(const double* X, std::size_t n, double* out_scores) {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (X == nullptr || out_scores == nullptr) {
            throw SadException(SadError::InvalidArgument, "DAMP fit_score_batch null pointer");
        }
        validate_finite_span(std::span<const double>(X, n));
        for (std::size_t i = 0; i < n; ++i) {
            const double v = X[i];
            const double score = backward_processing_unlocked(v);
            learn_unlocked(v, score);
            out_scores[i] = score;
        }
    }

    void score_batch(const double* X, std::size_t n, double* out_scores) const {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (X == nullptr || out_scores == nullptr) {
            throw SadException(SadError::InvalidArgument, "DAMP score_batch null pointer");
        }
        validate_finite_span(std::span<const double>(X, n));
        for (std::size_t i = 0; i < n; ++i) {
            out_scores[i] = backward_processing_unlocked(X[i]);
        }
    }

    [[nodiscard]] std::vector<std::uint8_t> save_snapshot() const {
        BusyGuard guard(busy_);
        SnapshotWriter writer(kSchemaVersion);
        writer.write_u32(kModelTag);
        writer.write_u64(static_cast<std::uint64_t>(window_length_));
        writer.write_u64(static_cast<std::uint64_t>(history_size_));
        writer.write_u64(static_cast<std::uint64_t>(probationary_period_));
        writer.write_u64(static_cast<std::uint64_t>(num_values_));
        writer.write_f64(best_so_far_);

        const std::size_t stored = std::min(num_values_, cap_);
        writer.write_vector(std::span<const double>(values_data(), stored));
        return writer.finalize();
    }

    void load_snapshot(std::span<const std::uint8_t> data) {
        BusyGuard guard(busy_);
        SnapshotReader reader(data, kSchemaVersion, kSchemaVersion);
        const std::uint32_t tag = reader.read_u32();
        if (tag != kModelTag) {
            throw SadException(SadError::SerializationCorrupt, "DAMP snapshot tag mismatch");
        }
        const std::size_t wl = static_cast<std::size_t>(reader.read_u64());
        const std::size_t hs = static_cast<std::size_t>(reader.read_u64());
        const std::size_t pp = static_cast<std::size_t>(reader.read_u64());
        const std::size_t nv = static_cast<std::size_t>(reader.read_u64());
        const double bsf = reader.read_f64_finite();
        if (bsf < 0.0) {
            throw SadException(SadError::SerializationCorrupt, "DAMP negative best_so_far");
        }

        // Validate parameters before reading variable-length vector.
        std::size_t cap = 0;
        std::size_t init_prefix = 0;
        validate_and_compute_params(wl, hs, pp, cap, init_prefix);

        const std::size_t expected_stored = std::min(nv, cap);
        const std::vector<double> vals = reader.read_vector<double>(cap);
        reader.verify_exhausted();

        if (vals.size() != expected_stored) {
            throw SadException(
                SadError::SerializationCorrupt,
                "DAMP snapshot stored values count mismatch");
        }
        for (double v : vals) {
            if (!std::isfinite(v)) {
                throw SadException(SadError::SerializationCorrupt, "DAMP snapshot non-finite value");
            }
        }

        std::size_t buf_len = 0;
        if (!checked_mul(cap, 2u, buf_len)) {
            throw SadException(SadError::Overflow, "DAMP ring buffer size overflow");
        }

        window_length_ = wl;
        history_size_ = hs;
        probationary_period_ = pp;
        cap_ = cap;
        initial_prefix_ = init_prefix;
        num_values_ = nv;
        best_so_far_ = bsf;
        head_ = 0;
        buf_.assign(buf_len, 0.0);
        for (std::size_t i = 0; i < vals.size(); ++i) {
            buf_[i] = vals[i];
            buf_[i + cap_] = vals[i];
        }
    }

    [[nodiscard]] std::size_t window_length() const noexcept { return window_length_; }
    [[nodiscard]] std::size_t history_size() const noexcept { return history_size_; }
    [[nodiscard]] std::size_t probationary_period() const noexcept { return probationary_period_; }
    [[nodiscard]] std::size_t initial_prefix() const noexcept { return initial_prefix_; }
    [[nodiscard]] std::size_t num_values() const noexcept { return num_values_; }
    [[nodiscard]] double best_so_far() const noexcept { return best_so_far_; }

private:
    static void validate_finite_scalar(double x) {
        if (!std::isfinite(x)) {
            throw SadException(SadError::NonFiniteInput, "DAMP requires finite scalar input");
        }
    }

    static double extract_univariate(std::span<const double> x) {
        if (x.size() != 1) {
            throw SadException(
                SadError::DimensionMismatch,
                "DAMP is univariate; expected 1 feature, got " + std::to_string(x.size()));
        }
        validate_finite_scalar(x[0]);
        return x[0];
    }

    static void validate_and_compute_params(
        std::size_t wl,
        std::size_t hs,
        std::size_t pp,
        std::size_t& out_cap,
        std::size_t& out_initial_prefix) {
        if (wl < 2) {
            throw SadException(SadError::InvalidArgument, "DAMP window_length must be >= 2");
        }
        if (hs < wl - 1) {
            throw SadException(
                SadError::InvalidArgument,
                "DAMP history_size must be >= window_length - 1");
        }
        std::size_t two_wl = 0;
        if (!checked_mul(wl, 2u, two_wl) || two_wl < 2) {
            throw SadException(SadError::Overflow, "DAMP window_length overflow");
        }
        if (pp < two_wl - 2) {
            throw SadException(
                SadError::InvalidArgument,
                "DAMP probationary_period must be >= 2 * window_length - 2");
        }
        if (!checked_add(hs, wl - 1, out_cap)) {
            throw SadException(SadError::Overflow, "DAMP buffer capacity overflow");
        }
        const unsigned int bw = static_cast<unsigned int>(std::bit_width(wl - 1));
        if (bw >= 63u) {
            throw SadException(SadError::Overflow, "DAMP initial_prefix overflow");
        }
        out_initial_prefix = std::size_t{1} << bw;
    }

    void init_from_params(
        std::size_t wl,
        std::size_t hs,
        std::optional<std::size_t> probationary_period) {
        std::size_t pp = 0;
        if (probationary_period.has_value()) {
            pp = *probationary_period;
        } else {
            if (!checked_mul(wl, 4u, pp)) {
                throw SadException(SadError::Overflow, "DAMP default probationary_period overflow");
            }
        }
        std::size_t cap = 0;
        std::size_t init_prefix = 0;
        validate_and_compute_params(wl, hs, pp, cap, init_prefix);

        std::size_t buf_len = 0;
        if (!checked_mul(cap, 2u, buf_len)) {
            throw SadException(SadError::Overflow, "DAMP ring buffer size overflow");
        }

        window_length_ = wl;
        history_size_ = hs;
        probationary_period_ = pp;
        cap_ = cap;
        initial_prefix_ = init_prefix;
        buf_.assign(buf_len, 0.0);
        head_ = 0;
        num_values_ = 0;
        best_so_far_ = 0.0;
    }

    [[nodiscard]] const double* values_data() const noexcept {
        return buf_.data() + head_;
    }

    [[nodiscard]] double nearest_distance_unlocked(
        const double* series,
        std::size_t series_len,
        const double* query) const {
        const std::size_t m = window_length_;
        const std::size_t num_neighbors = series_len - m + 1;

        // Query statistics (population std, exact min/max).
        double q_sum = 0.0;
        double q_min = query[0];
        double q_max = query[0];
        for (std::size_t j = 0; j < m; ++j) {
            const double v = query[j];
            q_sum += v;
            if (v < q_min) q_min = v;
            if (v > q_max) q_max = v;
        }
        const double query_mean = q_sum / static_cast<double>(m);

        ws_centered_query_.resize(m);
        double q_var_sum = 0.0;
        for (std::size_t j = 0; j < m; ++j) {
            const double d = query[j] - query_mean;
            ws_centered_query_[j] = d;
            q_var_sum += d * d;
        }
        const double query_std = std::sqrt(q_var_sum / static_cast<double>(m));
        const bool query_constant = (q_max == q_min) || (query_std == 0.0);

        // Shift series by query_mean and compute prefix sums & constant-run lengths.
        ws_shifted_.resize(series_len);
        ws_ps1_.resize(series_len + 1);
        ws_ps2_.resize(series_len + 1);
        ws_eq_run_.resize(series_len);
        ws_ps1_[0] = 0.0;
        ws_ps2_[0] = 0.0;
        for (std::size_t t = 0; t < series_len; ++t) {
            const double s = series[t] - query_mean;
            ws_shifted_[t] = s;
            ws_ps1_[t + 1] = ws_ps1_[t] + s;
            ws_ps2_[t + 1] = ws_ps2_[t] + s * s;
            ws_eq_run_[t] = (t > 0 && series[t] == series[t - 1]) ? (ws_eq_run_[t - 1] + 1) : 1;
        }

        // Cross-correlations: dots[i] = sum_{j=0}^{m-1} shifted[i + j] * centered_query[j].
        ws_dots_.resize(num_neighbors);
        if (series_len >= 4 * m && m >= 16) {
            const std::size_t fft_n = next_pow2(series_len);
            const std::size_t spec_len = (fft_n >> 1u) + 1;
            ws_fft_a_.assign(fft_n, 0.0);
            ws_fft_b_.assign(fft_n, 0.0);
            std::copy_n(ws_shifted_.data(), series_len, ws_fft_a_.data());
            for (std::size_t j = 0; j < m; ++j) {
                ws_fft_b_[j] = ws_centered_query_[m - 1 - j];
            }
            ws_spec_a_.resize(spec_len);
            ws_spec_b_.resize(spec_len);
            rfft_f64(ws_fft_a_.data(), fft_n, ws_spec_a_.data());
            rfft_f64(ws_fft_b_.data(), fft_n, ws_spec_b_.data());
            for (std::size_t k = 0; k < spec_len; ++k) {
                ws_spec_a_[k] *= ws_spec_b_[k];
            }
            ws_fft_out_.resize(fft_n);
            irfft_f64(ws_spec_a_.data(), fft_n, ws_fft_out_.data());
            for (std::size_t i = 0; i < num_neighbors; ++i) {
                ws_dots_[i] = ws_fft_out_[i + m - 1];
            }
        } else {
            for (std::size_t i = 0; i < num_neighbors; ++i) {
                ws_dots_[i] = dot_f64(ws_shifted_.data() + i, ws_centered_query_.data(), m);
            }
        }

        const double m_f64 = static_cast<double>(m);
        double min_sq = std::numeric_limits<double>::infinity();

        for (std::size_t i = 0; i < num_neighbors; ++i) {
            const bool eq_const = (ws_eq_run_[i + m - 1] >= m);
            double std_i = 0.0;
            if (!eq_const) {
                const double mean_s = (ws_ps1_[i + m] - ws_ps1_[i]) / m_f64;
                const double ex2 = (ws_ps2_[i + m] - ws_ps2_[i]) / m_f64;
                double var_i = ex2 - mean_s * mean_s;
                if (m <= 32 || var_i <= 1e-8 * ex2) {
                    // Exact centered variance fallback to prevent catastrophic cancellation.
                    double s_sum = 0.0;
                    for (std::size_t j = 0; j < m; ++j) {
                        s_sum += series[i + j];
                    }
                    const double exact_mean = s_sum / m_f64;
                    double acc = 0.0;
                    for (std::size_t j = 0; j < m; ++j) {
                        const double d = series[i + j] - exact_mean;
                        acc += d * d;
                    }
                    var_i = acc / m_f64;
                }
                std_i = std::sqrt(std::max(0.0, var_i));
            }

            const bool is_const = eq_const || (std_i == 0.0);
            double sq = 0.0;
            if (is_const && query_constant) {
                sq = 0.0;
            } else if (is_const || query_constant) {
                sq = m_f64;
            } else {
                const double denom = m_f64 * std_i * query_std;
                double corr = (denom > 0.0) ? (ws_dots_[i] / denom) : 0.0;
                if (!std::isfinite(corr)) {
                    corr = 0.0;
                }
                if (corr > 1.0) {
                    corr = 1.0;
                }
                sq = 2.0 * m_f64 * (1.0 - corr);
            }
            if (sq < min_sq) {
                min_sq = sq;
            }
        }

        return std::sqrt(std::max(0.0, min_sq));
    }

    [[nodiscard]] double backward_processing_unlocked(double value) const {
        if (num_values_ < probationary_period_) {
            return 0.0;
        }

        const std::size_t n = std::min(num_values_, cap_);
        const std::size_t end = n + 2 - window_length_;
        const double* vals = values_data();

        ws_query_.resize(window_length_);
        for (std::size_t j = 0; j < window_length_ - 1; ++j) {
            ws_query_[j] = vals[end - 1 + j];
        }
        ws_query_[window_length_ - 1] = value;

        std::size_t prefix = initial_prefix_;
        while (end > prefix) {
            const double dist = nearest_distance_unlocked(vals + (end - prefix), prefix, ws_query_.data());
            if (dist < best_so_far_) {
                return dist;
            }
            if (prefix > (std::numeric_limits<std::size_t>::max() >> 1u)) {
                break;
            }
            prefix <<= 1u;
        }

        return nearest_distance_unlocked(vals, end, ws_query_.data());
    }

    void learn_unlocked(double value, double score) noexcept {
        if (score > best_so_far_) {
            best_so_far_ = score;
        }
        if (num_values_ < cap_) {
            buf_[num_values_] = value;
            buf_[num_values_ + cap_] = value;
        } else {
            buf_[head_] = value;
            buf_[head_ + cap_] = value;
            head_ = (head_ + 1 == cap_) ? 0 : (head_ + 1);
        }
        ++num_values_;
    }

    std::size_t window_length_ = 2;
    std::size_t history_size_ = 10000;
    std::size_t probationary_period_ = 8;
    std::size_t cap_ = 10001;
    std::size_t initial_prefix_ = 2;

    // Double-buffered ring of size 2 * cap_ for O(1) append and contiguous history slices.
    std::vector<double> buf_;
    std::size_t head_ = 0;
    std::size_t num_values_ = 0;
    double best_so_far_ = 0.0;

    // Reusable scratch workspaces (protected by BusyGuard).
    mutable std::vector<double> ws_query_;
    mutable std::vector<double> ws_centered_query_;
    mutable std::vector<double> ws_shifted_;
    mutable std::vector<double> ws_ps1_;
    mutable std::vector<double> ws_ps2_;
    mutable std::vector<std::size_t> ws_eq_run_;
    mutable std::vector<double> ws_dots_;
    mutable std::vector<double> ws_fft_a_;
    mutable std::vector<double> ws_fft_b_;
    mutable std::vector<double> ws_fft_out_;
    mutable std::vector<std::complex<double>> ws_spec_a_;
    mutable std::vector<std::complex<double>> ws_spec_b_;

    mutable BusyFlag busy_;
};

}  // namespace sad::models
