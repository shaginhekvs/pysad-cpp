#pragma once

#include <sad/allocators.hpp>
#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/serialization.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace sad::transforms {

// ============================================================================
// OneShotSTL: Online Seasonal-Trend-Residual Decomposition (100% Deterministic)
// ============================================================================
//
// Exact upstream pysad==0.9.0 transform/preprocessing/one_shot_stl.py semantics:
// - Warmup (first num_init_periods * period points):
//   * fit_partial / fit_transform_partial buffer values and return 0.0.
//   * On the (num_init_periods * period)-th point, runs exact robust periodic
//     STL (_periodic_stl_seasonal, matching R's stl(s.window="periodic",
//     robust=TRUE) and modified_stl_residual.py:184-240), extracts the periodic
//     seasonal template seasonal_[0..period-1], clears init_values_, and enters
//     the online phase.
//   * transform_partial during warmup returns 0.0 without mutating state.
// - Online phase (zero heap allocations per point):
//   * Solves JointSTL via num_iterations IRLS iterations with an exact 10x10
//     banded symmetric Doolittle (LDL) update (half-bandwidth 4) on fixed stack
//     arrays.
//   * Optional seasonality-shift search over [-shift_window, shift_window] \ {0}
//     when shift_window > 0 && meter.count > 0 &&
//     |unshifted - meter.mean| > shift_threshold * sqrt(meter.var()).
//   * Returns residual = y - trend - seasonal.

class OneShotSTL {
public:
    static constexpr std::uint32_t kModelTag = 0x4F53544Cu;  // 'OSTL'
    static constexpr std::uint32_t kSchemaVersion = 1u;
    static constexpr double kIrlsEps = 1e-5;

    explicit OneShotSTL(
        std::size_t period,
        double lam = 1.0,
        std::size_t num_init_periods = 4,
        std::size_t num_iterations = 8,
        std::size_t shift_window = 0,
        double shift_threshold = 5.0)
        : period_(validate_period(period)),
          lam_(validate_lam(lam)),
          num_init_periods_(validate_num_init_periods(num_init_periods)),
          num_iterations_(validate_num_iterations(num_iterations)),
          shift_window_(shift_window),
          shift_threshold_(validate_shift_threshold(shift_threshold)),
          init_len_(compute_init_len(period_, num_init_periods_)),
          seasonal_(period_, 0.0),
          state_(num_iterations_),
          best_state_(num_iterations_),
          cand_state_(num_iterations_) {
        init_values_.reserve(init_len_);
    }

    void fit_partial(double y) {
        BusyGuard guard(busy_);
        (void)step_unlocked(y, true);
    }

    [[nodiscard]] double transform_partial(double y) const {
        BusyGuard guard(busy_);
        return step_const_unlocked(y);
    }

    [[nodiscard]] double fit_transform_partial(double y) {
        BusyGuard guard(busy_);
        return step_unlocked(y, true);
    }

    void fit_batch(const double* y, std::size_t n) {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (y == nullptr) {
            throw SadException(SadError::InvalidArgument, "OneShotSTL fit_batch null pointer");
        }
        validate_finite_span(std::span<const double>(y, n));
        for (std::size_t i = 0; i < n; ++i) {
            (void)step_unlocked(y[i], true);
        }
    }

    void fit_batch(std::span<const double> y) {
        fit_batch(y.data(), y.size());
    }

    void transform_batch(const double* y, std::size_t n, double* out) const {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (y == nullptr || out == nullptr) {
            throw SadException(
                SadError::InvalidArgument,
                "OneShotSTL transform_batch null pointer");
        }
        validate_finite_span(std::span<const double>(y, n));
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = step_const_unlocked(y[i]);
        }
    }

    void transform_batch(std::span<const double> y, std::span<double> out) const {
        if (y.size() != out.size()) {
            throw SadException(
                SadError::DimensionMismatch,
                "OneShotSTL transform_batch input/output size mismatch");
        }
        transform_batch(y.data(), y.size(), out.data());
    }

    void fit_transform_batch(const double* y, std::size_t n, double* out) {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (y == nullptr || out == nullptr) {
            throw SadException(
                SadError::InvalidArgument,
                "OneShotSTL fit_transform_batch null pointer");
        }
        validate_finite_span(std::span<const double>(y, n));
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = step_unlocked(y[i], true);
        }
    }

    void fit_transform_batch(std::span<const double> y, std::span<double> out) {
        if (y.size() != out.size()) {
            throw SadException(
                SadError::DimensionMismatch,
                "OneShotSTL fit_transform_batch input/output size mismatch");
        }
        fit_transform_batch(y.data(), y.size(), out.data());
    }

    // Validated binary snapshot serialization.
    [[nodiscard]] std::vector<std::uint8_t> save_snapshot() const {
        BusyGuard guard(busy_);
        SnapshotWriter w(kSchemaVersion);
        w.write_u32(kModelTag);
        w.write_u64(static_cast<std::uint64_t>(period_));
        w.write_f64(lam_);
        w.write_u64(static_cast<std::uint64_t>(num_init_periods_));
        w.write_u64(static_cast<std::uint64_t>(num_iterations_));
        w.write_u64(static_cast<std::uint64_t>(shift_window_));
        w.write_f64(shift_threshold_);
        w.write_bool(initialized_);
        w.write_u64(num_online_);
        w.write_u64(residual_meter_.count);
        w.write_f64(residual_meter_.mean);
        w.write_f64(residual_meter_.m2);
        w.write_vector(init_values_);
        w.write_vector(seasonal_);
        w.write_vector(state_.L);
        w.write_vector(state_.D);
        w.write_vector(state_.z);
        w.write_vector(state_.p);
        w.write_vector(state_.q);
        for (double v : state_.rhs) {
            w.write_f64(v);
        }
        return w.finalize();
    }

    void load_snapshot(std::span<const std::uint8_t> data) {
        BusyGuard guard(busy_);
        SnapshotReader r(data, kSchemaVersion, kSchemaVersion);
        const std::uint32_t tag = r.read_u32();
        if (tag != kModelTag) {
            throw SadException(SadError::SerializationCorrupt, "OneShotSTL snapshot tag mismatch");
        }

        const std::uint64_t period64 = r.read_u64();
        const double lam = r.read_f64_finite();
        const std::uint64_t init_periods64 = r.read_u64();
        const std::uint64_t num_iters64 = r.read_u64();
        const std::uint64_t shift_win64 = r.read_u64();
        const double shift_thresh = r.read_f64_finite();
        const bool initialized = r.read_bool();
        const std::uint64_t num_online = r.read_u64();
        const std::uint64_t meter_count = r.read_u64();
        const double meter_mean = r.read_f64_finite();
        const double meter_m2 = r.read_f64_finite();

        if (period64 < 2 || init_periods64 < 3 || num_iters64 < 1) {
            throw SadException(SadError::SerializationCorrupt, "OneShotSTL snapshot invalid params");
        }
        if (lam < 0.0 || shift_thresh < 0.0 || meter_m2 < 0.0) {
            throw SadException(
                SadError::SerializationCorrupt,
                "OneShotSTL snapshot negative parameter or m2");
        }
        if (meter_count == 0 && (meter_mean != 0.0 || meter_m2 != 0.0)) {
            throw SadException(
                SadError::SerializationCorrupt,
                "OneShotSTL snapshot inconsistent empty VarianceMeter");
        }

        const std::size_t period = static_cast<std::size_t>(period64);
        const std::size_t num_init_periods = static_cast<std::size_t>(init_periods64);
        const std::size_t num_iterations = static_cast<std::size_t>(num_iters64);
        const std::size_t shift_window = static_cast<std::size_t>(shift_win64);
        const std::size_t init_len = compute_init_len(period, num_init_periods);

        std::size_t expected_L = 0;
        std::size_t expected_D = 0;
        std::size_t expected_p = 0;
        if (!checked_mul(num_iterations, 32ULL, expected_L) ||
            !checked_mul(num_iterations, 4ULL, expected_D) ||
            !checked_mul(num_iterations, 2ULL, expected_p)) {
            throw SadException(SadError::Overflow, "OneShotSTL snapshot state size overflow");
        }
        if (expected_L * sizeof(double) > kDefaultMaxBytes) {
            throw SadException(
                SadError::SerializationCorrupt,
                "OneShotSTL snapshot state exceeds max_bytes");
        }

        std::vector<double> init_vals = r.read_vector<double>(init_len);
        std::vector<double> seasonal = r.read_vector<double>(period);
        std::vector<double> L_vec = r.read_vector<double>(expected_L);
        std::vector<double> D_vec = r.read_vector<double>(expected_D);
        std::vector<double> z_vec = r.read_vector<double>(expected_D);
        std::vector<double> p_vec = r.read_vector<double>(expected_p);
        std::vector<double> q_vec = r.read_vector<double>(expected_p);
        std::array<double, 4> rhs{};
        for (double& v : rhs) {
            v = r.read_f64_finite();
        }
        r.verify_exhausted();

        if (seasonal.size() != period || L_vec.size() != expected_L ||
            D_vec.size() != expected_D || z_vec.size() != expected_D ||
            p_vec.size() != expected_p || q_vec.size() != expected_p) {
            throw SadException(
                SadError::SerializationCorrupt,
                "OneShotSTL snapshot array length mismatch");
        }
        if (initialized) {
            if (!init_vals.empty()) {
                throw SadException(
                    SadError::SerializationCorrupt,
                    "OneShotSTL initialized snapshot has non-empty init_values");
            }
        } else {
            if (init_vals.size() >= init_len || num_online != 0) {
                throw SadException(
                    SadError::SerializationCorrupt,
                    "OneShotSTL uninitialized snapshot has invalid warmup state");
            }
        }
        validate_finite_span(init_vals);
        validate_finite_span(seasonal);
        validate_finite_span(L_vec);
        validate_finite_span(D_vec);
        validate_finite_span(z_vec);
        validate_finite_span(p_vec);
        validate_finite_span(q_vec);

        // Strong exception safety: build scratch states before committing.
        OnlineState new_state(num_iterations);
        new_state.L = std::move(L_vec);
        new_state.D = std::move(D_vec);
        new_state.z = std::move(z_vec);
        new_state.p = std::move(p_vec);
        new_state.q = std::move(q_vec);
        new_state.rhs = rhs;
        OnlineState new_best(num_iterations);
        OnlineState new_cand(num_iterations);

        period_ = period;
        lam_ = lam;
        num_init_periods_ = num_init_periods;
        num_iterations_ = num_iterations;
        shift_window_ = shift_window;
        shift_threshold_ = shift_thresh;
        init_len_ = init_len;
        initialized_ = initialized;
        num_online_ = num_online;
        residual_meter_.count = meter_count;
        residual_meter_.mean = meter_mean;
        residual_meter_.m2 = meter_m2;
        init_values_ = std::move(init_vals);
        if (!initialized_) {
            init_values_.reserve(init_len_);
        }
        seasonal_ = std::move(seasonal);
        state_ = std::move(new_state);
        best_state_ = std::move(new_best);
        cand_state_ = std::move(new_cand);
    }

    // Accessors
    [[nodiscard]] std::size_t period() const noexcept { return period_; }
    [[nodiscard]] double lam() const noexcept { return lam_; }
    [[nodiscard]] std::size_t num_init_periods() const noexcept { return num_init_periods_; }
    [[nodiscard]] std::size_t num_iterations() const noexcept { return num_iterations_; }
    [[nodiscard]] std::size_t shift_window() const noexcept { return shift_window_; }
    [[nodiscard]] double shift_threshold() const noexcept { return shift_threshold_; }
    [[nodiscard]] bool initialized() const noexcept { return initialized_; }
    [[nodiscard]] std::uint64_t num_online() const noexcept { return num_online_; }
    [[nodiscard]] std::size_t warmup_count() const noexcept { return init_values_.size(); }
    [[nodiscard]] std::span<const double> seasonal() const noexcept { return seasonal_; }
    [[nodiscard]] std::uint64_t residual_count() const noexcept { return residual_meter_.count; }
    [[nodiscard]] double residual_mean() const noexcept { return residual_meter_.mean; }
    [[nodiscard]] double residual_variance() const noexcept { return residual_meter_.var(); }

private:
    struct WelfordVarianceMeter {
        std::uint64_t count = 0;
        double mean = 0.0;
        double m2 = 0.0;

        void update(double x) noexcept {
            ++count;
            const double delta = x - mean;
            mean += delta / static_cast<double>(count);
            m2 += delta * (x - mean);
        }

        [[nodiscard]] double var() const noexcept {
            return count > 0 ? (m2 / static_cast<double>(count)) : 0.0;
        }
    };

    struct OnlineState {
        std::vector<double> L;       // (num_iterations, 8, 4) -> 32 per iter
        std::vector<double> D;       // (num_iterations, 4)
        std::vector<double> z;       // (num_iterations, 4)
        std::vector<double> p;       // (num_iterations, 2)
        std::vector<double> q;       // (num_iterations, 2)
        std::array<double, 4> rhs{}; // (2, 2)

        explicit OnlineState(std::size_t num_iters)
            : L(num_iters * 32ULL, 0.0),
              D(num_iters * 4ULL, 1.0),
              z(num_iters * 4ULL, 0.0),
              p(num_iters * 2ULL, 0.0),
              q(num_iters * 2ULL, 0.0) {}
    };

    struct DecomposeResult {
        double trend = 0.0;
        double seasonal = 0.0;
    };

    static std::size_t validate_period(std::size_t period) {
        if (period < 2) {
            throw SadException(SadError::InvalidArgument, "OneShotSTL period must be >= 2");
        }
        return period;
    }

    static double validate_lam(double lam) {
        if (!std::isfinite(lam) || lam < 0.0) {
            throw SadException(SadError::InvalidArgument, "OneShotSTL lam must be finite and >= 0");
        }
        return lam;
    }

    static std::size_t validate_num_init_periods(std::size_t num_init_periods) {
        if (num_init_periods < 3) {
            throw SadException(
                SadError::InvalidArgument,
                "OneShotSTL num_init_periods must be >= 3");
        }
        return num_init_periods;
    }

    static std::size_t validate_num_iterations(std::size_t num_iterations) {
        if (num_iterations < 1) {
            throw SadException(
                SadError::InvalidArgument,
                "OneShotSTL num_iterations must be >= 1");
        }
        std::size_t check = 0;
        if (!checked_mul(num_iterations, 32ULL * sizeof(double), check) ||
            check > kDefaultMaxBytes) {
            throw SadException(
                SadError::OutOfMemory,
                "OneShotSTL num_iterations exceeds memory ceiling");
        }
        return num_iterations;
    }

    static double validate_shift_threshold(double shift_threshold) {
        if (!std::isfinite(shift_threshold) || shift_threshold < 0.0) {
            throw SadException(
                SadError::InvalidArgument,
                "OneShotSTL shift_threshold must be finite and >= 0");
        }
        return shift_threshold;
    }

    static std::size_t compute_init_len(std::size_t period, std::size_t num_init_periods) {
        std::size_t len = 0;
        if (!checked_mul(period, num_init_periods, len)) {
            throw SadException(SadError::Overflow, "OneShotSTL init window length overflow");
        }
        std::size_t bytes = 0;
        if (!checked_mul(len, sizeof(double), bytes) || bytes > kDefaultMaxBytes) {
            throw SadException(
                SadError::OutOfMemory,
                "OneShotSTL init window exceeds max_bytes ceiling");
        }
        return len;
    }

    // ========================================================================
    // Exact R stl(s.window = "periodic", robust = true) Warmup Port
    // Matches pysad/transform/preprocessing/modified_stl_residual.py:21-240
    // ========================================================================

    [[nodiscard]] static double tricube_weight(double r, double h) noexcept {
        if (r > 0.999 * h) {
            return 0.0;
        }
        if (r <= 0.001 * h) {
            return 1.0;
        }
        const double u = r / h;
        const double t = 1.0 - u * u * u;
        return t * t * t;
    }

    static void moving_average(
        std::span<const double> x,
        std::size_t length,
        std::vector<double>& out) {
        const std::size_t m = x.size();
        const std::size_t out_n = m - length + 1;
        out.resize(out_n);
        const double x0 = x[0];
        std::vector<double> cs(m + 1, 0.0);
        double acc = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
            acc += (x[i] - x0);
            cs[i + 1] = acc;
        }
        const double inv_len = 1.0 / static_cast<double>(length);
        for (std::size_t i = 0; i < out_n; ++i) {
            out[i] = x0 + (cs[i + length] - cs[i]) * inv_len;
        }
    }

    static void loess_smooth(
        std::span<const double> y,
        std::size_t length,
        int degree,
        std::size_t jump,
        const std::vector<double>* rw,
        std::vector<double>& out) {
        const std::size_t n = y.size();
        const std::size_t width = std::min(length, n);
        const std::size_t step = std::min(jump, n - 1);

        std::vector<std::size_t> fit;
        fit.reserve(n / step + 2);
        for (std::size_t i = 0; i < n; i += step) {
            fit.push_back(i);
        }
        if (fit.back() != n - 1) {
            fit.push_back(n - 1);
        }

        const std::size_t num_fits = fit.size();
        std::vector<double> ys(num_fits, 0.0);
        std::vector<double> w(width, 0.0);
        const double rng = static_cast<double>(n - 1);
        const std::size_t half_extra = (length > n ? (length - n) : 0) / 2;
        const std::ptrdiff_t half_len = static_cast<std::ptrdiff_t>((length + 1) / 2);
        const std::ptrdiff_t max_left = static_cast<std::ptrdiff_t>(n - width);

        for (std::size_t fi = 0; fi < num_fits; ++fi) {
            const std::size_t f_idx = fit[fi];
            const std::ptrdiff_t raw_left = static_cast<std::ptrdiff_t>(f_idx) + 1 - half_len;
            const std::size_t nleft = static_cast<std::size_t>(
                std::clamp<std::ptrdiff_t>(raw_left, 0, max_left));
            const double xs = static_cast<double>(f_idx) + 1.0;
            const double h =
                std::max(xs - static_cast<double>(nleft + 1),
                         static_cast<double>(nleft + width) - xs) +
                static_cast<double>(half_extra);

            double total = 0.0;
            for (std::size_t j = 0; j < width; ++j) {
                const std::size_t idx = nleft + j;
                const double J = static_cast<double>(idx) + 1.0;
                double wj = tricube_weight(std::abs(J - xs), h);
                if (rw != nullptr) {
                    wj *= (*rw)[idx];
                }
                w[j] = wj;
                total += wj;
            }

            if (!(total > 0.0)) {
                ys[fi] = y[f_idx];
                continue;
            }

            const double inv_total = 1.0 / total;
            for (std::size_t j = 0; j < width; ++j) {
                w[j] *= inv_total;
            }

            if (degree > 0) {
                double center = 0.0;
                for (std::size_t j = 0; j < width; ++j) {
                    const double J = static_cast<double>(nleft + j) + 1.0;
                    center += w[j] * J;
                }
                double c = 0.0;
                for (std::size_t j = 0; j < width; ++j) {
                    const double d = (static_cast<double>(nleft + j) + 1.0) - center;
                    c += w[j] * d * d;
                }
                if (h > 0.0 && std::sqrt(c) > 0.001 * rng) {
                    const double slope = (xs - center) / c;
                    for (std::size_t j = 0; j < width; ++j) {
                        const double d = (static_cast<double>(nleft + j) + 1.0) - center;
                        w[j] *= (slope * d + 1.0);
                    }
                }
            }

            double val = 0.0;
            for (std::size_t j = 0; j < width; ++j) {
                val += w[j] * y[nleft + j];
            }
            ys[fi] = std::isnan(val) ? y[f_idx] : val;
        }

        if (num_fits == n) {
            out = std::move(ys);
            return;
        }

        out.resize(n);
        for (std::size_t fi = 0; fi + 1 < num_fits; ++fi) {
            const std::size_t a = fit[fi];
            const std::size_t b = fit[fi + 1];
            const double ya = ys[fi];
            const double yb = ys[fi + 1];
            const double inv_span = 1.0 / static_cast<double>(b - a);
            out[a] = ya;
            for (std::size_t p = a + 1; p < b; ++p) {
                const double t = static_cast<double>(p - a) * inv_span;
                out[p] = ya + t * (yb - ya);
            }
        }
        out[fit.back()] = ys.back();
    }

    static std::vector<double> periodic_stl_seasonal_template(
        std::span<const double> y,
        std::size_t period,
        bool robust) {
        const std::size_t n = y.size();
        const std::size_t seasonal_length = 10 * n + 1;
        std::size_t trend_length = static_cast<std::size_t>(std::ceil(
            1.5 * static_cast<double>(period) /
            (1.0 - 1.5 / static_cast<double>(seasonal_length))));
        if ((trend_length % 2) == 0) {
            ++trend_length;
        }
        const std::size_t low_pass_length = period + ((period % 2) == 0 ? 1 : 0);
        const std::size_t low_pass_jump = (low_pass_length + 9) / 10;
        const std::size_t trend_jump = (trend_length + 9) / 10;
        const int num_inner = robust ? 1 : 2;
        const int num_outer = robust ? 15 : 0;

        const std::size_t num_cycles = (n + period - 1) / period;
        std::vector<std::size_t> k_per_phase(period, 0);
        // Precompute tricube weights base4[p][f][c] for f in [0, 4), c in [0, k_p).
        std::vector<double> base4(period * 4ULL * num_cycles, 0.0);
        for (std::size_t p = 0; p < period; ++p) {
            const std::size_t kp = (n - 1 - p) / period + 1;
            k_per_phase[p] = kp;
            const std::array<double, 4> xs4 = {
                0.0, 1.0, static_cast<double>(kp), static_cast<double>(kp) + 1.0};
            const double extra = static_cast<double>((seasonal_length - kp) / 2);
            for (std::size_t f = 0; f < 4; ++f) {
                const double h =
                    std::max(xs4[f] - 1.0, static_cast<double>(kp) - xs4[f]) + extra;
                for (std::size_t c = 0; c < kp; ++c) {
                    const double J = static_cast<double>(c + 1);
                    base4[(p * 4ULL + f) * num_cycles + c] =
                        tricube_weight(std::abs(J - xs4[f]), h);
                }
            }
        }

        std::vector<double> trend(n, 0.0);
        std::vector<double> season(n, 0.0);
        std::vector<double> extended(n + 2 * period, 0.0);
        std::vector<double> ma1;
        std::vector<double> ma2;
        std::vector<double> ma3;
        std::vector<double> low_pass;
        std::vector<double> deseasoned(n, 0.0);
        std::vector<double> residual(n, 0.0);
        std::vector<double> rw(n, 1.0);
        bool has_rw = false;

        for (int outer = 0; outer <= num_outer; ++outer) {
            for (int inner = 0; inner < num_inner; ++inner) {
                for (std::size_t p = 0; p < period; ++p) {
                    const std::size_t kp = k_per_phase[p];
                    std::array<double, 4> fits{};
                    for (std::size_t f = 0; f < 4; ++f) {
                        double numer = 0.0;
                        double total = 0.0;
                        const double* b_row = &base4[(p * 4ULL + f) * num_cycles];
                        for (std::size_t c = 0; c < kp; ++c) {
                            const std::size_t idx = p + c * period;
                            const double w = has_rw ? (b_row[c] * rw[idx]) : b_row[c];
                            total += w;
                            numer += w * (y[idx] - trend[idx]);
                        }
                        fits[f] = (total > 0.0) ? (numer / total)
                                                : std::numeric_limits<double>::quiet_NaN();
                    }

                    const double y_first = y[p] - trend[p];
                    const double y_last = y[p + (kp - 1) * period] - trend[p + (kp - 1) * period];
                    const double first = std::isnan(fits[1]) ? y_first : fits[1];
                    const double last = std::isnan(fits[2]) ? y_last : fits[2];
                    const double c0 = std::isnan(fits[0]) ? first : fits[0];
                    const double c_end = std::isnan(fits[3]) ? last : fits[3];

                    extended[p] = c0;
                    const double delta = (last - first) / static_cast<double>(kp - 1);
                    for (std::size_t c = 0; c < kp; ++c) {
                        extended[p + (c + 1) * period] = first + delta * static_cast<double>(c);
                    }
                    extended[p + kp * period] = last;
                    extended[p + (kp + 1) * period] = c_end;
                }

                moving_average(extended, period, ma1);
                moving_average(ma1, period, ma2);
                moving_average(ma2, 3, ma3);
                loess_smooth(ma3, low_pass_length, 1, low_pass_jump, nullptr, low_pass);

                for (std::size_t i = 0; i < n; ++i) {
                    season[i] = extended[period + i] - low_pass[i];
                    deseasoned[i] = y[i] - season[i];
                }
                loess_smooth(
                    deseasoned, trend_length, 1, trend_jump, has_rw ? &rw : nullptr, trend);
            }

            if (outer == num_outer) {
                break;
            }

            // Bisquare robustness weights with 6 * median(|residual|).
            for (std::size_t i = 0; i < n; ++i) {
                residual[i] = std::abs(y[i] - (trend[i] + season[i]));
            }
            std::vector<double> tmp = residual;
            const std::size_t idx_hi = n / 2;
            const std::size_t idx_lo = n - idx_hi - 1;
            std::nth_element(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(idx_hi), tmp.end());
            const double mid_hi = tmp[idx_hi];
            double mid_lo = mid_hi;
            if (idx_lo != idx_hi) {
                std::nth_element(
                    tmp.begin(),
                    tmp.begin() + static_cast<std::ptrdiff_t>(idx_lo),
                    tmp.begin() + static_cast<std::ptrdiff_t>(idx_hi));
                mid_lo = tmp[idx_lo];
            }
            const double cmad = 3.0 * (mid_hi + mid_lo);

            for (std::size_t i = 0; i < n; ++i) {
                const double res = residual[i];
                if (res <= 0.001 * cmad) {
                    rw[i] = 1.0;
                } else if (res <= 0.999 * cmad) {
                    const double u = res / cmad;
                    const double t = 1.0 - u * u;
                    rw[i] = t * t;
                } else {
                    rw[i] = 0.0;
                }
            }
            has_rw = true;
        }

        // Periodic seasonal template: mean of each phase across cycles.
        std::vector<double> tmpl(period, 0.0);
        for (std::size_t p = 0; p < period; ++p) {
            const std::size_t kp = k_per_phase[p];
            double sum = 0.0;
            for (std::size_t c = 0; c < kp; ++c) {
                sum += season[p + c * period];
            }
            tmpl[p] = sum / static_cast<double>(kp);
        }
        return tmpl;
    }

    // ========================================================================
    // Online Banded Symmetric Doolittle (LDL) Update (Zero Heap Allocations)
    // ========================================================================

    static void online_doolittle(
        const double (&A)[6][6],
        const double (&b)[6],
        const double* L_old,  // 8 x 4 row-major
        const double* D_old,  // 4
        const double* z_old,  // 4
        double (&tau_out)[3],
        double& s_out,
        double* L_new,        // 8 x 4 row-major
        double* D_new,        // 4
        double* z_new) noexcept {
        double L[10][10] = {};
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 4; ++c) {
                L[r][c] = L_old[r * 4 + c];
            }
        }
        double D[10];
        double z[10];
        for (int i = 0; i < 4; ++i) {
            D[i] = D_old[i];
            z[i] = z_old[i];
        }
        for (int i = 0; i < 6; ++i) {
            D[4 + i] = 0.0;
            z[4 + i] = b[i];
        }

        for (int k = 4; k < 10; ++k) {
            double dl[4];
            double dl_dot_lk = 0.0;
            double lk_dot_z = 0.0;
            for (int t = 0; t < 4; ++t) {
                const double lk_t = L[k][k - 4 + t];
                dl[t] = D[k - 4 + t] * lk_t;
                dl_dot_lk += dl[t] * lk_t;
                lk_dot_z += lk_t * z[k - 4 + t];
            }
            D[k] = A[k - 4][k - 4] - dl_dot_lk;
            z[k] -= lk_dot_z;

            const int r_end = std::min(10, k + 5);
            const double Dk = D[k];
            for (int r = k + 1; r < r_end; ++r) {
                double acc = 0.0;
                for (int t = 0; t < 4; ++t) {
                    acc += L[r][k - 4 + t] * dl[t];
                }
                L[r][k] = (A[r - 4][k - 4] - acc) / Dk;
            }
        }

        double x[6];
        for (int i = 0; i < 6; ++i) {
            x[i] = z[4 + i] / D[4 + i];
        }
        for (int j = 4; j >= 0; --j) {
            const int m_end = std::min(6, j + 5);
            double acc = 0.0;
            for (int m = j + 1; m < m_end; ++m) {
                acc += L[m + 4][j + 4] * x[m];
            }
            x[j] -= acc;
        }

        tau_out[0] = x[0];
        tau_out[1] = x[2];
        tau_out[2] = x[4];
        s_out = x[5];

        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 4; ++c) {
                L_new[r * 4 + c] = L[r + 2][c + 2];
            }
        }
        for (int i = 0; i < 4; ++i) {
            D_new[i] = D[2 + i];
            z_new[i] = z[2 + i];
        }
    }

    DecomposeResult decompose_unlocked(double y, double v, OnlineState& out_state) const noexcept {
        double A_base[6][6] = {};
        for (int k = 0; k < 3; ++k) {
            if (num_online_ + static_cast<std::uint64_t>(k) >= 2ULL) {
                A_base[2 * k][2 * k] = 1.0;
                A_base[2 * k][2 * k + 1] = 1.0;
                A_base[2 * k + 1][2 * k] = 1.0;
                A_base[2 * k + 1][2 * k + 1] = 2.0;
            } else {
                A_base[2 * k][2 * k] = 1.0;
                A_base[2 * k + 1][2 * k + 1] = 1.0;
            }
        }

        const double b[6] = {
            state_.rhs[0], state_.rhs[1], state_.rhs[2], state_.rhs[3], y, y + v};

        double p_new = 1.0;
        double q_new = 1.0;
        double tau[3] = {0.0, 0.0, 0.0};
        double s = 0.0;

        for (std::size_t i = 0; i < num_iterations_; ++i) {
            const double p0 = state_.p[i * 2ULL];
            const double p1 = state_.p[i * 2ULL + 1ULL];
            const double p2 = (num_online_ >= 1ULL) ? p_new : 0.0;
            const double q0 = state_.q[i * 2ULL];
            const double q1 = state_.q[i * 2ULL + 1ULL];
            const double q2 = (num_online_ >= 2ULL) ? q_new : 0.0;

            double A_i[6][6];
            std::memcpy(A_i, A_base, sizeof(A_i));

            const double P00 = p0 + p1 + q0 + 4.0 * q1 + q2;
            const double P01 = -p1 - 2.0 * q1 - 2.0 * q2;
            const double P02 = q2;
            const double P11 = p1 + p2 + q1 + 4.0 * q2;
            const double P12 = -p2 - 2.0 * q2;
            const double P22 = p2 + q2;

            A_i[0][0] += lam_ * P00;
            A_i[0][2] += lam_ * P01;
            A_i[0][4] += lam_ * P02;
            A_i[2][0] += lam_ * P01;
            A_i[2][2] += lam_ * P11;
            A_i[2][4] += lam_ * P12;
            A_i[4][0] += lam_ * P02;
            A_i[4][2] += lam_ * P12;
            A_i[4][4] += lam_ * P22;

            online_doolittle(
                A_i,
                b,
                state_.L.data() + i * 32ULL,
                state_.D.data() + i * 4ULL,
                state_.z.data() + i * 4ULL,
                tau,
                s,
                out_state.L.data() + i * 32ULL,
                out_state.D.data() + i * 4ULL,
                out_state.z.data() + i * 4ULL);

            out_state.p[i * 2ULL] = p1;
            out_state.p[i * 2ULL + 1ULL] = p2;
            out_state.q[i * 2ULL] = q1;
            out_state.q[i * 2ULL + 1ULL] = q2;

            p_new = 0.5 / (std::abs(tau[2] - tau[1]) + kIrlsEps);
            q_new = 0.5 / (std::abs(tau[2] - 2.0 * tau[1] + tau[0]) + kIrlsEps);
        }

        out_state.rhs = {b[2], b[3], b[4], b[5]};
        return DecomposeResult{tau[2], s};
    }

    [[nodiscard]] double step_unlocked(double y, bool update) {
        if (!std::isfinite(y)) {
            throw SadException(SadError::NonFiniteInput, "OneShotSTL received non-finite input");
        }
        if (!initialized_) {
            if (update) {
                init_values_.push_back(y);
                if (init_values_.size() == init_len_) {
                    seasonal_ = periodic_stl_seasonal_template(init_values_, period_, true);
                    init_values_.clear();
                    init_values_.shrink_to_fit();
                    initialized_ = true;
                }
            }
            return 0.0;
        }

        const std::size_t phase = static_cast<std::size_t>(num_online_ % period_);
        DecomposeResult best = decompose_unlocked(y, seasonal_[phase], best_state_);
        const double unshifted = y - best.trend - best.seasonal;
        double residual = unshifted;

        if (shift_window_ > 0 && residual_meter_.count > 0 &&
            std::abs(unshifted - residual_meter_.mean) >
                shift_threshold_ * std::sqrt(residual_meter_.var())) {
            const std::int64_t p_i64 = static_cast<std::int64_t>(period_);
            const std::int64_t win = static_cast<std::int64_t>(shift_window_);
            for (std::int64_t shift = -win; shift <= win; ++shift) {
                if (shift == 0) {
                    continue;
                }
                std::int64_t s_idx = (static_cast<std::int64_t>(phase) + shift) % p_i64;
                if (s_idx < 0) {
                    s_idx += p_i64;
                }
                const DecomposeResult cand =
                    decompose_unlocked(y, seasonal_[static_cast<std::size_t>(s_idx)], cand_state_);
                const double cand_res = y - cand.trend - cand.seasonal;
                if (std::abs(cand_res) < std::abs(residual)) {
                    best = cand;
                    residual = cand_res;
                    std::swap(best_state_, cand_state_);
                }
            }
        }

        if (update) {
            std::swap(state_, best_state_);
            seasonal_[phase] = best.seasonal;
            residual_meter_.update(unshifted);
            ++num_online_;
        }
        return residual;
    }

    [[nodiscard]] double step_const_unlocked(double y) const {
        if (!std::isfinite(y)) {
            throw SadException(SadError::NonFiniteInput, "OneShotSTL received non-finite input");
        }
        if (!initialized_) {
            return 0.0;
        }
        const std::size_t phase = static_cast<std::size_t>(num_online_ % period_);
        DecomposeResult best = decompose_unlocked(y, seasonal_[phase], best_state_);
        const double unshifted = y - best.trend - best.seasonal;
        double residual = unshifted;

        if (shift_window_ > 0 && residual_meter_.count > 0 &&
            std::abs(unshifted - residual_meter_.mean) >
                shift_threshold_ * std::sqrt(residual_meter_.var())) {
            const std::int64_t p_i64 = static_cast<std::int64_t>(period_);
            const std::int64_t win = static_cast<std::int64_t>(shift_window_);
            for (std::int64_t shift = -win; shift <= win; ++shift) {
                if (shift == 0) {
                    continue;
                }
                std::int64_t s_idx = (static_cast<std::int64_t>(phase) + shift) % p_i64;
                if (s_idx < 0) {
                    s_idx += p_i64;
                }
                const DecomposeResult cand =
                    decompose_unlocked(y, seasonal_[static_cast<std::size_t>(s_idx)], cand_state_);
                const double cand_res = y - cand.trend - cand.seasonal;
                if (std::abs(cand_res) < std::abs(residual)) {
                    best = cand;
                    residual = cand_res;
                }
            }
        }
        return residual;
    }

    std::size_t period_;
    double lam_;
    std::size_t num_init_periods_;
    std::size_t num_iterations_;
    std::size_t shift_window_;
    double shift_threshold_;
    std::size_t init_len_;

    bool initialized_ = false;
    std::uint64_t num_online_ = 0;
    WelfordVarianceMeter residual_meter_;

    std::vector<double> init_values_;
    std::vector<double> seasonal_;
    OnlineState state_;
    mutable OnlineState best_state_;
    mutable OnlineState cand_state_;
    mutable BusyFlag busy_;
};

}  // namespace sad::transforms
