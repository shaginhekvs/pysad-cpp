#pragma once

#include <sad/allocators.hpp>
#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/serialization.hpp>
#include <sad/simd.hpp>

#include <algorithm>
#include <array>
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

// ============================================================================
// KNNCAD: Conformalized k-Nearest-Neighbor Anomaly Detector (NAB / pysad==0.9.0)
// 100% deterministic (zero RNG). Univariate with hardcoded kDim = 19, kK = 27.
// ============================================================================

class KNNCAD {
public:
    static constexpr std::uint32_t kModelTag = 0x4B4E4344u;  // 'KNCD'
    static constexpr std::uint32_t kSchemaVersion = 1u;
    static constexpr std::size_t kDim = 19;
    static constexpr std::size_t kK = 27;
    static constexpr int kMinProbationaryPeriod = static_cast<int>(kDim + kK + 2);  // 48

    explicit KNNCAD(
        int probationary_period = 150,
        std::size_t max_bytes = kDefaultMaxBytes)
        : probationary_period_(probationary_period),
          max_bytes_(max_bytes),
          train_buf_(max_bytes),
          cal_buf_(max_bytes),
          scores_buf_(max_bytes),
          ncm_buf_(max_bytes),
          cal_scores_scratch_(max_bytes) {
        validate_params(probationary_period_);
        max_train_ = static_cast<std::size_t>(probationary_period_) - kDim;
        max_cal_ = static_cast<std::size_t>(probationary_period_);

        std::size_t train_elems = 0;
        std::size_t cal_elems = 0;
        std::size_t total_elems = 0;
        std::size_t total_bytes = 0;
        if (!checked_mul(max_train_, kDim, train_elems) ||
            !checked_mul(max_cal_, kDim, cal_elems) ||
            !checked_add(train_elems, cal_elems, total_elems) ||
            !checked_add(total_elems, 3 * max_train_, total_elems) ||
            !checked_mul(total_elems, sizeof(double), total_bytes)) {
            throw SadException(SadError::Overflow, "KNNCAD buffer size overflow");
        }
        if (total_bytes > max_bytes_) {
            throw SadException(SadError::OutOfMemory, "KNNCAD buffers exceed max_bytes ceiling");
        }

        train_buf_.resize(train_elems);
        cal_buf_.resize(cal_elems);
        scores_buf_.resize(max_train_);
        ncm_buf_.resize(max_train_);
        cal_scores_scratch_.resize(max_train_);

        set_identity(sigma_);
    }

    void fit_partial(double x) {
        BusyGuard guard(busy_);
        validate_finite_scalar(x);
        fit_partial_unlocked(x, nullptr);
    }

    void fit_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        const double v = extract_univariate(x);
        fit_partial_unlocked(v, nullptr);
    }

    [[nodiscard]] double score_partial(double x) const {
        BusyGuard guard(busy_);
        validate_finite_scalar(x);
        PrecomputedStep unused{};
        return score_partial_unlocked(x, unused);
    }

    [[nodiscard]] double score_partial(std::span<const double> x) const {
        BusyGuard guard(busy_);
        const double v = extract_univariate(x);
        PrecomputedStep unused{};
        return score_partial_unlocked(v, unused);
    }

    [[nodiscard]] double fit_score_partial(double x) {
        BusyGuard guard(busy_);
        validate_finite_scalar(x);
        return fit_score_partial_unlocked(x);
    }

    [[nodiscard]] double fit_score_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        const double v = extract_univariate(x);
        return fit_score_partial_unlocked(v);
    }

    void fit_batch(const double* X, std::size_t n) {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (X == nullptr) {
            throw SadException(SadError::InvalidArgument, "KNNCAD fit_batch null pointer");
        }
        for (std::size_t i = 0; i < n; ++i) {
            validate_finite_scalar(X[i]);
        }
        for (std::size_t i = 0; i < n; ++i) {
            fit_partial_unlocked(X[i], nullptr);
        }
    }

    void score_batch(const double* X, std::size_t n, double* out_scores) const {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (X == nullptr || out_scores == nullptr) {
            throw SadException(SadError::InvalidArgument, "KNNCAD score_batch null pointer");
        }
        for (std::size_t i = 0; i < n; ++i) {
            validate_finite_scalar(X[i]);
        }
        PrecomputedStep unused{};
        for (std::size_t i = 0; i < n; ++i) {
            out_scores[i] = score_partial_unlocked(X[i], unused);
        }
    }

    void fit_score_batch(const double* X, std::size_t n, double* out_scores) {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (X == nullptr || out_scores == nullptr) {
            throw SadException(SadError::InvalidArgument, "KNNCAD fit_score_batch null pointer");
        }
        for (std::size_t i = 0; i < n; ++i) {
            validate_finite_scalar(X[i]);
        }
        for (std::size_t i = 0; i < n; ++i) {
            out_scores[i] = fit_score_partial_unlocked(X[i]);
        }
    }

    [[nodiscard]] std::vector<std::uint8_t> save_snapshot() const {
        BusyGuard guard(busy_);
        SnapshotWriter writer(kSchemaVersion);
        writer.write_u32(kModelTag);
        writer.write_i32(static_cast<std::int32_t>(probationary_period_));
        writer.write_bool(to_init_);
        writer.write_u64(record_count_);
        writer.write_i64(pred_);

        // Shingle buffer in chronological oldest-first order.
        std::vector<double> shingle_vec;
        shingle_vec.reserve(shingle_count_);
        const std::size_t sh_start = (shingle_count_ < kDim - 1) ? 0ULL : shingle_head_;
        for (std::size_t i = 0; i < shingle_count_; ++i) {
            shingle_vec.push_back(shingle_buf_[(sh_start + i) % (kDim - 1)]);
        }
        writer.write_vector(shingle_vec);

        // 19x19 sigma matrix.
        writer.write_vector(std::span<const double>(sigma_.data(), sigma_.size()));

        // Training windows in chronological oldest-first order.
        std::vector<double> train_vec;
        train_vec.reserve(train_size_ * kDim);
        for (std::size_t i = 0; i < train_size_; ++i) {
            const double* row = train_row_unlocked(i);
            train_vec.insert(train_vec.end(), row, row + kDim);
        }
        writer.write_vector(train_vec);

        // Calibration windows in chronological oldest-first order.
        std::vector<double> cal_vec;
        cal_vec.reserve(cal_size_ * kDim);
        for (std::size_t i = 0; i < cal_size_; ++i) {
            const double* row = cal_row_unlocked(i);
            cal_vec.insert(cal_vec.end(), row, row + kDim);
        }
        writer.write_vector(cal_vec);

        // Calibration scores in chronological oldest-first order.
        std::vector<double> scores_vec;
        scores_vec.reserve(scores_size_);
        for (std::size_t i = 0; i < scores_size_; ++i) {
            scores_vec.push_back(scores_buf_[(scores_head_ + i) % max_train_]);
        }
        writer.write_vector(scores_vec);

        return writer.finalize();
    }

    void load_snapshot(std::span<const std::uint8_t> blob) {
        BusyGuard guard(busy_);
        SnapshotReader reader(blob, kSchemaVersion, kSchemaVersion);
        if (reader.read_u32() != kModelTag) {
            throw SadException(SadError::SerializationCorrupt, "Snapshot model tag is not KNNCAD");
        }
        const int prob_period = static_cast<int>(reader.read_i32());
        validate_params(prob_period);
        const bool to_init = reader.read_bool();
        const std::uint64_t rec_cnt = reader.read_u64();
        const std::int64_t pred = reader.read_i64();

        const std::size_t max_train = static_cast<std::size_t>(prob_period) - kDim;
        const std::size_t max_cal = static_cast<std::size_t>(prob_period);

        std::size_t max_train_elems = 0;
        std::size_t max_cal_elems = 0;
        if (!checked_mul(max_train, kDim, max_train_elems) ||
            !checked_mul(max_cal, kDim, max_cal_elems)) {
            throw SadException(SadError::Overflow, "KNNCAD snapshot size overflow");
        }

        const auto shingle_vec = reader.read_vector<double>(kDim - 1);
        const auto sigma_vec = reader.read_vector<double>(kDim * kDim);
        const auto train_vec = reader.read_vector<double>(max_train_elems);
        const auto cal_vec = reader.read_vector<double>(max_cal_elems);
        const auto scores_vec = reader.read_vector<double>(max_train);
        reader.verify_exhausted();

        if (sigma_vec.size() != kDim * kDim) {
            throw SadException(SadError::SerializationCorrupt, "KNNCAD snapshot sigma size mismatch");
        }
        if ((train_vec.size() % kDim) != 0 || (cal_vec.size() % kDim) != 0) {
            throw SadException(
                SadError::SerializationCorrupt, "KNNCAD snapshot matrix length not multiple of 19");
        }
        if (!is_all_finite(shingle_vec) || !is_all_finite(sigma_vec) ||
            !is_all_finite(train_vec) || !is_all_finite(cal_vec) ||
            !is_all_finite(scores_vec)) {
            throw SadException(
                SadError::SerializationCorrupt, "KNNCAD snapshot contains non-finite values");
        }

        KNNCAD tmp(prob_period, max_bytes_);
        tmp.to_init_ = to_init;
        tmp.record_count_ = rec_cnt;
        tmp.pred_ = pred;

        tmp.shingle_count_ = shingle_vec.size();
        tmp.shingle_head_ = 0;
        for (std::size_t i = 0; i < shingle_vec.size(); ++i) {
            tmp.shingle_buf_[i] = shingle_vec[i];
        }

        std::memcpy(tmp.sigma_.data(), sigma_vec.data(), sigma_vec.size() * sizeof(double));

        tmp.train_size_ = train_vec.size() / kDim;
        tmp.train_head_ = 0;
        if (!train_vec.empty()) {
            std::memcpy(tmp.train_buf_.data(), train_vec.data(), train_vec.size() * sizeof(double));
        }

        tmp.cal_size_ = cal_vec.size() / kDim;
        tmp.cal_head_ = 0;
        if (!cal_vec.empty()) {
            std::memcpy(tmp.cal_buf_.data(), cal_vec.data(), cal_vec.size() * sizeof(double));
        }

        tmp.scores_size_ = scores_vec.size();
        tmp.scores_head_ = 0;
        if (!scores_vec.empty()) {
            std::memcpy(tmp.scores_buf_.data(), scores_vec.data(), scores_vec.size() * sizeof(double));
        }

        commit_from_unlocked(std::move(tmp));
    }

    [[nodiscard]] int probationary_period() const noexcept { return probationary_period_; }
    [[nodiscard]] std::uint64_t record_count() const noexcept { return record_count_; }
    [[nodiscard]] std::int64_t pred() const noexcept { return pred_; }
    [[nodiscard]] bool to_init() const noexcept { return to_init_; }
    [[nodiscard]] std::size_t training_size() const noexcept { return train_size_; }
    [[nodiscard]] std::size_t calibration_size() const noexcept { return cal_size_; }
    [[nodiscard]] std::size_t scores_size() const noexcept { return scores_size_; }
    [[nodiscard]] std::span<const double> sigma() const noexcept { return sigma_; }

private:
    struct PrecomputedStep {
        bool valid = false;
        bool has_cal_scores = false;
        double new_score = 0.0;
        std::array<double, kDim * kDim> sigma{};
    };

    static void validate_params(int probationary_period) {
        if (probationary_period < kMinProbationaryPeriod) {
            throw SadException(
                SadError::InvalidArgument,
                "KNNCAD probationary_period must be >= 48 (got " +
                    std::to_string(probationary_period) + ")");
        }
    }

    static void validate_finite_scalar(double x) {
        if (!std::isfinite(x)) {
            throw SadException(
                SadError::InvalidArgument,
                "KNNCAD does not accept non-finite (NaN/Inf) values");
        }
    }

    static double extract_univariate(std::span<const double> x) {
        if (x.size() != 1) {
            throw SadException(
                SadError::DimensionMismatch,
                "KNNCAD is univariate: expected 1 feature, got " +
                    std::to_string(x.size()));
        }
        validate_finite_scalar(x[0]);
        return x[0];
    }

    static void set_identity(std::array<double, kDim * kDim>& mat) noexcept {
        mat.fill(0.0);
        for (std::size_t i = 0; i < kDim; ++i) {
            mat[i * kDim + i] = 1.0;
        }
    }

    // Invert a kDim x kDim matrix via Gaussian elimination with partial pivoting.
    // Returns false if singular (pivot < 1e-12 or non-finite).
    [[nodiscard]] static bool invert_matrix_19(
        const std::array<double, kDim * kDim>& src,
        std::array<double, kDim * kDim>& inv_out) noexcept {
        std::array<double, kDim * kDim> A = src;
        set_identity(inv_out);

        for (std::size_t col = 0; col < kDim; ++col) {
            std::size_t piv = col;
            double max_abs = std::abs(A[col * kDim + col]);
            for (std::size_t r = col + 1; r < kDim; ++r) {
                const double v = std::abs(A[r * kDim + col]);
                if (v > max_abs) {
                    max_abs = v;
                    piv = r;
                }
            }
            if (!std::isfinite(max_abs) || max_abs < 1e-12) {
                return false;
            }
            if (piv != col) {
                for (std::size_t c = 0; c < kDim; ++c) {
                    std::swap(A[col * kDim + c], A[piv * kDim + c]);
                    std::swap(inv_out[col * kDim + c], inv_out[piv * kDim + c]);
                }
            }

            const double diag = A[col * kDim + col];
            if (!std::isfinite(diag) || std::abs(diag) < 1e-12) {
                return false;
            }
            const double inv_diag = 1.0 / diag;
            for (std::size_t c = 0; c < kDim; ++c) {
                A[col * kDim + c] *= inv_diag;
                inv_out[col * kDim + c] *= inv_diag;
            }

            for (std::size_t r = 0; r < kDim; ++r) {
                if (r == col) {
                    continue;
                }
                const double factor = A[r * kDim + col];
                if (factor == 0.0) {
                    continue;
                }
                for (std::size_t c = 0; c < kDim; ++c) {
                    A[r * kDim + c] -= factor * A[col * kDim + c];
                    inv_out[r * kDim + c] -= factor * inv_out[col * kDim + c];
                }
            }
        }

        for (double v : inv_out) {
            if (!std::isfinite(v)) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] const double* train_row_unlocked(std::size_t logical_idx) const noexcept {
        const std::size_t phys = (train_head_ + logical_idx) % max_train_;
        return train_buf_.data() + phys * kDim;
    }

    [[nodiscard]] const double* cal_row_unlocked(std::size_t logical_idx) const noexcept {
        const std::size_t phys = (cal_head_ + logical_idx) % max_cal_;
        return cal_buf_.data() + phys * kDim;
    }

    void push_train_unlocked(const double* item) noexcept {
        if (train_size_ == max_train_) {
            std::memcpy(train_buf_.data() + train_head_ * kDim, item, kDim * sizeof(double));
            train_head_ = (train_head_ + 1) % max_train_;
        } else {
            const std::size_t phys = (train_head_ + train_size_) % max_train_;
            std::memcpy(train_buf_.data() + phys * kDim, item, kDim * sizeof(double));
            train_size_ += 1;
        }
    }

    void pop_train_front_unlocked() noexcept {
        if (train_size_ > 0) {
            train_head_ = (train_head_ + 1) % max_train_;
            train_size_ -= 1;
        }
    }

    void push_cal_unlocked(const double* item) noexcept {
        if (cal_size_ == max_cal_) {
            std::memcpy(cal_buf_.data() + cal_head_ * kDim, item, kDim * sizeof(double));
            cal_head_ = (cal_head_ + 1) % max_cal_;
        } else {
            const std::size_t phys = (cal_head_ + cal_size_) % max_cal_;
            std::memcpy(cal_buf_.data() + phys * kDim, item, kDim * sizeof(double));
            cal_size_ += 1;
        }
    }

    void pop_cal_front_unlocked(double* out_item) noexcept {
        if (cal_size_ > 0) {
            std::memcpy(out_item, cal_buf_.data() + cal_head_ * kDim, kDim * sizeof(double));
            cal_head_ = (cal_head_ + 1) % max_cal_;
            cal_size_ -= 1;
        }
    }

    void push_scores_unlocked(double s) noexcept {
        if (scores_size_ == max_train_) {
            scores_buf_[scores_head_] = s;
            scores_head_ = (scores_head_ + 1) % max_train_;
        } else {
            const std::size_t phys = (scores_head_ + scores_size_) % max_train_;
            scores_buf_[phys] = s;
            scores_size_ += 1;
        }
    }

    void pop_scores_front_unlocked() noexcept {
        if (scores_size_ > 0) {
            scores_head_ = (scores_head_ + 1) % max_train_;
            scores_size_ -= 1;
        }
    }

    void build_shingle_unlocked(double x, double* out) const noexcept {
        const std::size_t start = (shingle_count_ < kDim - 1) ? 0ULL : shingle_head_;
        for (std::size_t i = 0; i < kDim - 1; ++i) {
            out[i] = shingle_buf_[(start + i) % (kDim - 1)];
        }
        out[kDim - 1] = x;
    }

    void push_shingle_unlocked(double x) noexcept {
        if (shingle_count_ < kDim - 1) {
            shingle_buf_[shingle_count_++] = x;
        } else {
            shingle_buf_[shingle_head_] = x;
            shingle_head_ = (shingle_head_ + 1) % (kDim - 1);
        }
    }

    // Compute sigma at record_count: refreshes inv(T^T @ T) every half probationary_period,
    // falling back to existing sigma_ on singular or non-finite Gram matrix.
    void sigma_at_unlocked(
        std::uint64_t rc,
        std::array<double, kDim * kDim>& out_sigma) const noexcept {
        const std::uint64_t pp = static_cast<std::uint64_t>(probationary_period_);
        const std::uint64_t ost = rc % pp;
        if (ost == 0 || ost == (pp / 2)) {
            std::array<double, kDim * kDim> gram{};
            for (std::size_t i = 0; i < train_size_; ++i) {
                const double* x = train_row_unlocked(i);
                for (std::size_t r = 0; r < kDim; ++r) {
                    const double xr = x[r];
                    double* gr = gram.data() + r * kDim;
                    for (std::size_t c = r; c < kDim; ++c) {
                        gr[c] += xr * x[c];
                    }
                }
            }
            for (std::size_t r = 0; r < kDim; ++r) {
                for (std::size_t c = 0; c < r; ++c) {
                    gram[r * kDim + c] = gram[c * kDim + r];
                }
            }
            std::array<double, kDim * kDim> inv{};
            if (invert_matrix_19(gram, inv)) {
                out_sigma = inv;
                return;
            }
        }
        out_sigma = sigma_;
    }

    // Exact nonconformity measure: sum of smallest k + (item_in_array ? 1 : 0)
    // quadratic forms (x - item) @ sigma @ (x - item)^T over all x in training_.
    [[nodiscard]] double ncm_unlocked(
        const double* item,
        const double* sigma_mat,
        bool item_in_array) const noexcept {
        const std::size_t m = train_size_;
        if (m == 0) {
            return 0.0;
        }
        double* dists = ncm_buf_.data();
        alignas(64) double diff[kDim];
        alignas(64) double tmp[kDim];

        for (std::size_t i = 0; i < m; ++i) {
            const double* x = train_row_unlocked(i);
            for (std::size_t j = 0; j < kDim; ++j) {
                diff[j] = x[j] - item[j];
            }
            matvec_f64(sigma_mat, diff, tmp, kDim, kDim);
            const double d = dot_f64(diff, tmp, kDim);
            dists[i] = std::isnan(d) ? std::numeric_limits<double>::infinity() : d;
        }

        const std::size_t take = std::min<std::size_t>(kK + (item_in_array ? 1ULL : 0ULL), m);
        if (take < m) {
            std::nth_element(dists, dists + take, dists + m);
        }
        double sum = 0.0;
        for (std::size_t i = 0; i < take; ++i) {
            sum += dists[i];
        }
        return sum;
    }

    void compute_calibration_scores_unlocked(
        const double* sigma_mat,
        double* out_scores) const noexcept {
        for (std::size_t i = 0; i < train_size_; ++i) {
            out_scores[i] = ncm_unlocked(train_row_unlocked(i), sigma_mat, true);
        }
    }

    [[nodiscard]] double score_partial_unlocked(
        double x,
        PrecomputedStep& out_step) const noexcept {
        out_step.valid = false;
        out_step.has_cal_scores = false;

        if (to_init_ || shingle_count_ < kDim - 1) {
            return 0.0;
        }
        const std::uint64_t next_rc = record_count_ + 1;
        if (next_rc < static_cast<std::uint64_t>(probationary_period_)) {
            return 0.0;
        }

        alignas(64) double new_item[kDim];
        build_shingle_unlocked(x, new_item);

        sigma_at_unlocked(next_rc, out_step.sigma);

        const double new_score = ncm_unlocked(new_item, out_step.sigma.data(), false);
        out_step.new_score = new_score;
        out_step.valid = true;

        std::size_t less_cnt = 0;
        std::size_t total_cnt = 0;
        if (scores_size_ == 0) {
            compute_calibration_scores_unlocked(out_step.sigma.data(), cal_scores_scratch_.data());
            out_step.has_cal_scores = true;
            total_cnt = train_size_;
            for (std::size_t i = 0; i < total_cnt; ++i) {
                if (cal_scores_scratch_[i] < new_score) {
                    ++less_cnt;
                }
            }
        } else {
            total_cnt = scores_size_;
            for (std::size_t i = 0; i < total_cnt; ++i) {
                if (scores_buf_[(scores_head_ + i) % max_train_] < new_score) {
                    ++less_cnt;
                }
            }
        }

        return (total_cnt == 0)
                   ? 0.0
                   : (static_cast<double>(less_cnt) / static_cast<double>(total_cnt));
    }

    void fit_partial_unlocked(double x, const PrecomputedStep* pre) noexcept {
        if (to_init_) {
            set_identity(sigma_);
            to_init_ = false;
        }

        const bool full = (shingle_count_ == kDim - 1);
        alignas(64) double new_item[kDim];
        if (full) {
            build_shingle_unlocked(x, new_item);
        }
        push_shingle_unlocked(x);
        record_count_ += 1;

        if (!full) {
            return;
        }

        if (record_count_ < static_cast<std::uint64_t>(probationary_period_)) {
            push_train_unlocked(new_item);
            return;
        }

        if (pre != nullptr && pre->valid) {
            sigma_ = pre->sigma;
        } else {
            std::array<double, kDim * kDim> cand{};
            sigma_at_unlocked(record_count_, cand);
            sigma_ = cand;
        }

        if (scores_size_ == 0) {
            if (pre != nullptr && pre->valid && pre->has_cal_scores) {
                std::memcpy(
                    scores_buf_.data(),
                    cal_scores_scratch_.data(),
                    train_size_ * sizeof(double));
            } else {
                compute_calibration_scores_unlocked(sigma_.data(), scores_buf_.data());
            }
            scores_head_ = 0;
            scores_size_ = train_size_;
        }

        const double new_score = (pre != nullptr && pre->valid)
                                     ? pre->new_score
                                     : ncm_unlocked(new_item, sigma_.data(), false);

        if (record_count_ >= 2ULL * static_cast<std::uint64_t>(probationary_period_)) {
            if (cal_size_ > 0) {
                alignas(64) double cal_front[kDim];
                pop_cal_front_unlocked(cal_front);
                pop_train_front_unlocked();
                push_train_unlocked(cal_front);
            }
        }

        pop_scores_front_unlocked();
        push_cal_unlocked(new_item);
        push_scores_unlocked(new_score);
    }

    [[nodiscard]] double fit_score_partial_unlocked(double x) noexcept {
        PrecomputedStep step{};
        const double score = score_partial_unlocked(x, step);
        fit_partial_unlocked(x, step.valid ? &step : nullptr);

        if (pred_ > 0) {
            --pred_;
            return 0.5;
        }
        if (score >= 0.9965) {
            pred_ = static_cast<std::int64_t>(probationary_period_ / 5);
        }
        return score;
    }

    void commit_from_unlocked(KNNCAD&& other) noexcept {
        probationary_period_ = other.probationary_period_;
        max_bytes_ = other.max_bytes_;
        max_train_ = other.max_train_;
        max_cal_ = other.max_cal_;
        to_init_ = other.to_init_;
        record_count_ = other.record_count_;
        pred_ = other.pred_;
        shingle_buf_ = other.shingle_buf_;
        shingle_count_ = other.shingle_count_;
        shingle_head_ = other.shingle_head_;
        sigma_ = other.sigma_;
        train_head_ = other.train_head_;
        train_size_ = other.train_size_;
        cal_head_ = other.cal_head_;
        cal_size_ = other.cal_size_;
        scores_head_ = other.scores_head_;
        scores_size_ = other.scores_size_;
        train_buf_ = std::move(other.train_buf_);
        cal_buf_ = std::move(other.cal_buf_);
        scores_buf_ = std::move(other.scores_buf_);
        ncm_buf_ = std::move(other.ncm_buf_);
        cal_scores_scratch_ = std::move(other.cal_scores_scratch_);
    }

    int probationary_period_;
    std::size_t max_bytes_;
    std::size_t max_train_ = 0;
    std::size_t max_cal_ = 0;

    bool to_init_ = true;
    std::uint64_t record_count_ = 0;
    std::int64_t pred_ = -1;

    std::array<double, kDim - 1> shingle_buf_{};
    std::size_t shingle_count_ = 0;
    std::size_t shingle_head_ = 0;

    alignas(64) std::array<double, kDim * kDim> sigma_{};

    std::size_t train_head_ = 0;
    std::size_t train_size_ = 0;
    std::size_t cal_head_ = 0;
    std::size_t cal_size_ = 0;
    std::size_t scores_head_ = 0;
    std::size_t scores_size_ = 0;

    AlignedBuffer<double> train_buf_;
    AlignedBuffer<double> cal_buf_;
    AlignedBuffer<double> scores_buf_;
    mutable AlignedBuffer<double> ncm_buf_;
    mutable AlignedBuffer<double> cal_scores_scratch_;
    mutable BusyFlag busy_;
};

}  // namespace sad::models
