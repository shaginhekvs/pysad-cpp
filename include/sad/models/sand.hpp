#pragma once

#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/fft.hpp>
#include <sad/rng.hpp>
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
#include <unordered_map>
#include <utility>
#include <vector>

namespace sad::models {

// ============================================================================
// SAND: Streaming Subsequence Anomaly Detection (k-Shape + SBD + Decay)
// ============================================================================

class SAND {
public:
    static constexpr std::uint32_t kModelTag = 0x53414E44u;  // 'SAND'
    static constexpr std::uint32_t kSchemaVersion = 1u;
    static constexpr std::size_t kKShapeMaxIter = 100;

    explicit SAND(
        std::size_t subsequence_length,
        std::optional<std::size_t> centroid_length = std::nullopt,
        std::size_t num_clusters = 6,
        std::size_t batch_size = 5000,
        double alpha = 0.5,
        std::optional<double> min_weight = std::nullopt,
        std::uint64_t seed = 0)
        : rng_(seed) {
        init_from_params(
            subsequence_length, centroid_length, num_clusters, batch_size, alpha, min_weight);
    }

    void fit_partial(double x) {
        BusyGuard guard(busy_);
        validate_finite_scalar(x);
        fit_partial_unlocked(x, rng_);
    }

    void fit_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        const double v = extract_univariate(x);
        fit_partial_unlocked(v, rng_);
    }

    template <IRng Rng>
    void fit_partial_with_rng(double x, Rng& rng) {
        BusyGuard guard(busy_);
        validate_finite_scalar(x);
        fit_partial_unlocked(x, rng);
    }

    template <IRng Rng>
    void fit_partial_with_rng(std::span<const double> x, Rng& rng) {
        BusyGuard guard(busy_);
        const double v = extract_univariate(x);
        fit_partial_unlocked(v, rng);
    }

    [[nodiscard]] double score_partial(double x) const {
        BusyGuard guard(busy_);
        validate_finite_scalar(x);
        return score_partial_unlocked(x);
    }

    [[nodiscard]] double score_partial(std::span<const double> x) const {
        BusyGuard guard(busy_);
        const double v = extract_univariate(x);
        return score_partial_unlocked(v);
    }

    [[nodiscard]] double fit_score_partial(double x) {
        BusyGuard guard(busy_);
        validate_finite_scalar(x);
        const double score = score_partial_unlocked(x);
        fit_partial_unlocked(x, rng_);
        return score;
    }

    [[nodiscard]] double fit_score_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        const double v = extract_univariate(x);
        const double score = score_partial_unlocked(v);
        fit_partial_unlocked(v, rng_);
        return score;
    }

    template <IRng Rng>
    [[nodiscard]] double fit_score_partial_with_rng(double x, Rng& rng) {
        BusyGuard guard(busy_);
        validate_finite_scalar(x);
        const double score = score_partial_unlocked(x);
        fit_partial_unlocked(x, rng);
        return score;
    }

    void fit_score_batch(const double* X, std::size_t n, double* out_scores) {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (X == nullptr || out_scores == nullptr) {
            throw SadException(SadError::InvalidArgument, "SAND fit_score_batch null pointer");
        }
        validate_finite_span(std::span<const double>(X, n));
        for (std::size_t i = 0; i < n; ++i) {
            const double v = X[i];
            out_scores[i] = score_partial_unlocked(v);
            fit_partial_unlocked(v, rng_);
        }
    }

    void score_batch(const double* X, std::size_t n, double* out_scores) const {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (X == nullptr || out_scores == nullptr) {
            throw SadException(SadError::InvalidArgument, "SAND score_batch null pointer");
        }
        validate_finite_span(std::span<const double>(X, n));
        for (std::size_t i = 0; i < n; ++i) {
            out_scores[i] = score_partial_unlocked(X[i]);
        }
    }

    [[nodiscard]] std::vector<std::uint8_t> save_snapshot() const {
        BusyGuard guard(busy_);
        SnapshotWriter writer(kSchemaVersion);
        writer.write_u32(kModelTag);
        writer.write_u64(static_cast<std::uint64_t>(subsequence_length_));
        writer.write_u64(static_cast<std::uint64_t>(centroid_length_));
        writer.write_u64(static_cast<std::uint64_t>(num_clusters_));
        writer.write_u64(static_cast<std::uint64_t>(batch_size_));
        writer.write_f64(alpha_);
        writer.write_bool(min_weight_.has_value());
        writer.write_f64(min_weight_.value_or(0.0));

        const Pcg64Rng::State rs = rng_.save_state();
        writer.write_u64(rs.state_hi);
        writer.write_u64(rs.state_lo);
        writer.write_u64(rs.inc_hi);
        writer.write_u64(rs.inc_lo);
        writer.write_f64(rs.spare);
        writer.write_bool(rs.has_spare);

        writer.write_u64(static_cast<std::uint64_t>(count_));
        writer.write_u64(static_cast<std::uint64_t>(time_));
        writer.write_f64(mean_);
        writer.write_f64(std_);
        writer.write_vector(buffer_);

        writer.write_u64(static_cast<std::uint64_t>(num_centroids_));
        writer.write_vector(centroids_);
        writer.write_vector(matrices_);
        writer.write_vector(distances_);
        writer.write_vector(sizes_);
        writer.write_vector(last_);
        writer.write_vector(weights_);

        return writer.finalize();
    }

    void load_snapshot(std::span<const std::uint8_t> data) {
        BusyGuard guard(busy_);
        SnapshotReader reader(data, kSchemaVersion, kSchemaVersion);
        const std::uint32_t tag = reader.read_u32();
        if (tag != kModelTag) {
            throw SadException(SadError::SerializationCorrupt, "SAND snapshot tag mismatch");
        }

        const std::size_t sl = static_cast<std::size_t>(reader.read_u64());
        const std::size_t cl = static_cast<std::size_t>(reader.read_u64());
        const std::size_t nc = static_cast<std::size_t>(reader.read_u64());
        const std::size_t bs = static_cast<std::size_t>(reader.read_u64());
        const double alpha = reader.read_f64_finite();
        const bool has_mw = reader.read_bool();
        const double mw_val = reader.read_f64_finite();
        std::optional<double> mw = has_mw ? std::optional<double>(mw_val) : std::nullopt;

        validate_params(sl, cl, nc, bs, alpha, mw);

        Pcg64Rng::State rs{};
        rs.state_hi = reader.read_u64();
        rs.state_lo = reader.read_u64();
        rs.inc_hi = reader.read_u64();
        rs.inc_lo = reader.read_u64();
        rs.spare = reader.read_f64();
        rs.has_spare = reader.read_bool();
        if (rs.has_spare && !std::isfinite(rs.spare)) {
            throw SadException(SadError::SerializationCorrupt, "SAND non-finite RNG spare");
        }

        const std::size_t count = static_cast<std::size_t>(reader.read_u64());
        const std::size_t time = static_cast<std::size_t>(reader.read_u64());
        const double mean = reader.read_f64_finite();
        const double stddev = reader.read_f64_finite();
        if (count >= bs) {
            throw SadException(SadError::SerializationCorrupt, "SAND count >= batch_size");
        }
        if (stddev < 0.0) {
            throw SadException(SadError::SerializationCorrupt, "SAND negative std");
        }

        std::size_t expected_buf = 0;
        if (!checked_add(sl - 1, bs, expected_buf)) {
            throw SadException(SadError::Overflow, "SAND buffer length overflow");
        }
        std::vector<double> buf = reader.read_vector<double>(expected_buf);
        if (buf.size() != expected_buf) {
            throw SadException(SadError::SerializationCorrupt, "SAND buffer size mismatch");
        }
        for (double v : buf) {
            if (!std::isfinite(v)) {
                throw SadException(SadError::SerializationCorrupt, "SAND non-finite buffer entry");
            }
        }

        const std::size_t num_c = static_cast<std::size_t>(reader.read_u64());
        std::size_t c_elems = 0;
        std::size_t m_elems = 0;
        if (!checked_mul(num_c, cl, c_elems) || !checked_mul3(num_c, cl, cl, m_elems)) {
            throw SadException(SadError::Overflow, "SAND cluster array size overflow");
        }

        std::vector<double> centroids = reader.read_vector<double>(c_elems);
        std::vector<double> matrices = reader.read_vector<double>(m_elems);
        std::vector<double> distances = reader.read_vector<double>(num_c);
        std::vector<double> sizes = reader.read_vector<double>(num_c);
        std::vector<double> last = reader.read_vector<double>(num_c);
        std::vector<double> weights = reader.read_vector<double>(num_c);
        reader.verify_exhausted();

        if (centroids.size() != c_elems || matrices.size() != m_elems ||
            distances.size() != num_c || sizes.size() != num_c ||
            last.size() != num_c || weights.size() != num_c) {
            throw SadException(SadError::SerializationCorrupt, "SAND cluster array length mismatch");
        }

        auto check_finite_vec = [](const std::vector<double>& v, const char* name) {
            for (double x : v) {
                if (!std::isfinite(x)) {
                    throw SadException(
                        SadError::SerializationCorrupt,
                        std::string("SAND non-finite value in ") + name);
                }
            }
        };
        check_finite_vec(centroids, "centroids");
        check_finite_vec(matrices, "matrices");
        check_finite_vec(distances, "distances");
        check_finite_vec(sizes, "sizes");
        check_finite_vec(last, "last");
        check_finite_vec(weights, "weights");
        for (double w : weights) {
            if (w < 0.0) {
                throw SadException(SadError::SerializationCorrupt, "SAND negative cluster weight");
            }
        }

        // Commit state atomically.
        subsequence_length_ = sl;
        centroid_length_ = cl;
        num_clusters_ = nc;
        batch_size_ = bs;
        alpha_ = alpha;
        min_weight_ = mw;
        rng_.restore_state(rs);
        count_ = count;
        time_ = time;
        mean_ = mean;
        std_ = stddev;
        buffer_ = std::move(buf);
        num_centroids_ = num_c;
        centroids_ = std::move(centroids);
        matrices_ = std::move(matrices);
        distances_ = std::move(distances);
        sizes_ = std::move(sizes);
        last_ = std::move(last);
        weights_ = std::move(weights);
        rebuild_windows_unlocked();
    }

    [[nodiscard]] std::size_t subsequence_length() const noexcept { return subsequence_length_; }
    [[nodiscard]] std::size_t centroid_length() const noexcept { return centroid_length_; }
    [[nodiscard]] std::size_t num_clusters() const noexcept { return num_clusters_; }
    [[nodiscard]] std::size_t batch_size() const noexcept { return batch_size_; }
    [[nodiscard]] double alpha() const noexcept { return alpha_; }
    [[nodiscard]] std::optional<double> min_weight() const noexcept { return min_weight_; }
    [[nodiscard]] std::size_t num_centroids() const noexcept { return num_centroids_; }
    [[nodiscard]] std::size_t time() const noexcept { return time_; }
    [[nodiscard]] std::size_t count() const noexcept { return count_; }
    [[nodiscard]] double mean() const noexcept { return mean_; }
    [[nodiscard]] double stddev() const noexcept { return std_; }
    [[nodiscard]] const std::vector<double>& weights() const noexcept { return weights_; }

private:
    static void validate_finite_scalar(double x) {
        if (!std::isfinite(x)) {
            throw SadException(SadError::NonFiniteInput, "SAND requires finite scalar input");
        }
    }

    static double extract_univariate(std::span<const double> x) {
        if (x.size() != 1) {
            throw SadException(
                SadError::DimensionMismatch,
                "SAND is univariate; expected 1 feature, got " + std::to_string(x.size()));
        }
        validate_finite_scalar(x[0]);
        return x[0];
    }

    static void validate_params(
        std::size_t sl,
        std::size_t cl,
        std::size_t nc,
        std::size_t bs,
        double alpha,
        std::optional<double> mw) {
        if (sl < 2) {
            throw SadException(SadError::InvalidArgument, "SAND subsequence_length must be >= 2");
        }
        if (cl < sl + 1) {
            throw SadException(
                SadError::InvalidArgument,
                "SAND centroid_length must be >= subsequence_length + 1");
        }
        if (nc < 1) {
            throw SadException(SadError::InvalidArgument, "SAND num_clusters must be >= 1");
        }
        std::size_t min_bs = 0;
        if (!checked_add(cl, nc - 1, min_bs)) {
            throw SadException(SadError::Overflow, "SAND min batch_size overflow");
        }
        if (bs < min_bs) {
            throw SadException(
                SadError::InvalidArgument,
                "SAND batch_size must be >= centroid_length + num_clusters - 1");
        }
        if (!std::isfinite(alpha) || alpha < 0.0 || alpha > 1.0) {
            throw SadException(SadError::InvalidArgument, "SAND alpha must be in [0, 1]");
        }
        if (mw.has_value()) {
            if (!std::isfinite(*mw) || *mw < 0.0 || *mw >= 1.0) {
                throw SadException(SadError::InvalidArgument, "SAND min_weight must be in [0, 1)");
            }
        }
    }

    void init_from_params(
        std::size_t sl,
        std::optional<std::size_t> cl_opt,
        std::size_t nc,
        std::size_t bs,
        double alpha,
        std::optional<double> mw) {
        std::size_t cl = 0;
        if (cl_opt.has_value()) {
            cl = *cl_opt;
        } else {
            if (!checked_mul(sl, 4u, cl)) {
                throw SadException(SadError::Overflow, "SAND default centroid_length overflow");
            }
        }
        validate_params(sl, cl, nc, bs, alpha, mw);

        std::size_t buf_len = 0;
        if (!checked_add(sl - 1, bs, buf_len)) {
            throw SadException(SadError::Overflow, "SAND buffer length overflow");
        }

        subsequence_length_ = sl;
        centroid_length_ = cl;
        num_clusters_ = nc;
        batch_size_ = bs;
        alpha_ = alpha;
        min_weight_ = mw;
        buffer_.assign(buf_len, 0.0);
        count_ = 0;
        time_ = 0;
        num_centroids_ = 0;
        centroids_.clear();
        matrices_.clear();
        distances_.clear();
        sizes_.clear();
        last_.clear();
        weights_.clear();
        windows_.clear();
        window_sq_.clear();
        mean_ = 0.0;
        std_ = 0.0;
    }

    // Z-normalize a single row of length m (constant threshold: std <= 1e-10 * |mean|).
    static void znorm_row(const double* in, double* out, std::size_t m) noexcept {
        double sum = 0.0;
        for (std::size_t j = 0; j < m; ++j) {
            sum += in[j];
        }
        const double mean = sum / static_cast<double>(m);
        double var_sum = 0.0;
        for (std::size_t j = 0; j < m; ++j) {
            const double d = in[j] - mean;
            var_sum += d * d;
        }
        const double sd = std::sqrt(var_sum / static_cast<double>(m));
        if (sd <= 1e-10 * std::abs(mean)) {
            std::fill_n(out, m, 0.0);
            return;
        }
        const double inv_sd = 1.0 / sd;
        for (std::size_t j = 0; j < m; ++j) {
            out[j] = (in[j] - mean) * inv_sd;
        }
    }

    // FFT size matching Python `1 << (2 * m - 1).bit_length()`.
    [[nodiscard]] static std::size_t sbd_fft_size(std::size_t m) noexcept {
        const std::size_t span = 2 * m - 1;
        return std::size_t{1} << static_cast<unsigned int>(std::bit_width(span));
    }

    // Computes conjugate rfft of each row of X (n x m), zero-padded to fft_size.
    static void compute_spectrum(
        const double* X,
        std::size_t n,
        std::size_t m,
        std::size_t fft_size,
        std::vector<std::complex<double>>& out_spec) {
        const std::size_t spec_len = (fft_size >> 1u) + 1;
        out_spec.resize(n * spec_len);
        std::vector<double> padded(fft_size, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            std::copy_n(X + i * m, m, padded.data());
            std::fill(padded.begin() + static_cast<std::ptrdiff_t>(m), padded.end(), 0.0);
            std::complex<double>* dst = out_spec.data() + i * spec_len;
            rfft_f64(padded.data(), fft_size, dst);
            for (std::size_t k = 0; k < spec_len; ++k) {
                dst[k] = std::conj(dst[k]);
            }
        }
    }

    // Shape-based distance of each row of X (n x m) to c (m,).
    // If precomp_spec is non-null, it holds conjugate rfft of X with length n * (fft_size/2 + 1).
    static void sbd_batch(
        const double* X,
        std::size_t n,
        std::size_t m,
        const double* c,
        const std::complex<double>* precomp_spec,
        std::size_t fft_size,
        double* out_dist,
        std::ptrdiff_t* out_shift) {
        const double c_norm = std::sqrt(dot_f64(c, c, m));
        if (c_norm == 0.0) {
            std::fill_n(out_dist, n, 1.0);
            if (out_shift != nullptr) {
                std::fill_n(out_shift, n, std::ptrdiff_t{0});
            }
            return;
        }

        std::vector<std::complex<double>> local_spec;
        if (precomp_spec == nullptr) {
            fft_size = sbd_fft_size(m);
            compute_spectrum(X, n, m, fft_size, local_spec);
            precomp_spec = local_spec.data();
        }

        const std::size_t spec_len = (fft_size >> 1u) + 1;
        std::vector<double> c_pad(fft_size, 0.0);
        std::copy_n(c, m, c_pad.data());
        std::vector<std::complex<double>> c_fft(spec_len);
        rfft_f64(c_pad.data(), fft_size, c_fft.data());

        std::vector<std::complex<double>> prod(spec_len);
        std::vector<double> cc_buf(fft_size);
        const std::size_t cc_len = 2 * m - 1;
        const std::size_t neg_len = m - 1;

        for (std::size_t i = 0; i < n; ++i) {
            const double* xi = X + i * m;
            const double x_norm = std::sqrt(dot_f64(xi, xi, m));
            const double den = c_norm * x_norm;
            if (!(den > 0.0)) {
                out_dist[i] = 1.0;
                if (out_shift != nullptr) {
                    out_shift[i] = -static_cast<std::ptrdiff_t>(neg_len);
                }
                continue;
            }

            const std::complex<double>* spec_i = precomp_spec + i * spec_len;
            for (std::size_t k = 0; k < spec_len; ++k) {
                prod[k] = c_fft[k] * spec_i[k];
            }
            irfft_f64(prod.data(), fft_size, cc_buf.data());

            const double inv_den = 1.0 / den;
            double best_val = -std::numeric_limits<double>::infinity();
            std::size_t best_idx = 0;
            for (std::size_t s = 0; s < cc_len; ++s) {
                const double raw =
                    (s < neg_len) ? cc_buf[fft_size - neg_len + s] : cc_buf[s - neg_len];
                const double ncc = raw * inv_den;
                if (ncc > best_val) {
                    best_val = ncc;
                    best_idx = s;
                }
            }
            out_dist[i] = 1.0 - best_val;
            if (out_shift != nullptr) {
                out_shift[i] = static_cast<std::ptrdiff_t>(best_idx) -
                               static_cast<std::ptrdiff_t>(neg_len);
            }
        }
    }

    static void align_rows(
        const double* X,
        std::size_t n,
        std::size_t m,
        const std::ptrdiff_t* shifts,
        double* out) noexcept {
        const std::ptrdiff_t m_signed = static_cast<std::ptrdiff_t>(m);
        for (std::size_t i = 0; i < n; ++i) {
            const double* src_row = X + i * m;
            double* dst_row = out + i * m;
            const std::ptrdiff_t sh = shifts[i];
            for (std::size_t t = 0; t < m; ++t) {
                const std::ptrdiff_t src_idx = static_cast<std::ptrdiff_t>(t) - sh;
                dst_row[t] =
                    (src_idx >= 0 && src_idx < m_signed) ? src_row[src_idx] : 0.0;
            }
        }
    }

    // Computes S = aligned^T * aligned (m x m) using SIMD/Accelerate matmul_nt_f64.
    static void compute_gram(
        const double* aligned,
        std::size_t n,
        std::size_t m,
        double* out_S) {
        std::vector<double> aligned_T(m * n);
        for (std::size_t i = 0; i < n; ++i) {
            const double* row = aligned + i * m;
            for (std::size_t c = 0; c < m; ++c) {
                aligned_T[c * n + i] = row[c];
            }
        }
        matmul_nt_f64(aligned_T.data(), aligned_T.data(), out_S, m, m, n);
    }

    static void shape_centroid(
        const double* S,
        const double* aligned,
        std::size_t n_aligned,
        std::size_t m,
        double* out_mu) {
        const double inv_m = 1.0 / static_cast<double>(m);
        std::vector<double> row_mean(m, 0.0);
        std::vector<double> col_mean(m, 0.0);
        double grand_sum = 0.0;
        for (std::size_t r = 0; r < m; ++r) {
            double rs = 0.0;
            for (std::size_t c = 0; c < m; ++c) {
                const double v = S[r * m + c];
                rs += v;
                col_mean[c] += v;
            }
            row_mean[r] = rs * inv_m;
            grand_sum += rs;
        }
        for (std::size_t c = 0; c < m; ++c) {
            col_mean[c] *= inv_m;
        }
        const double grand_mean = grand_sum * inv_m * inv_m;

        std::vector<double> M(m * m);
        for (std::size_t r = 0; r < m; ++r) {
            for (std::size_t c = 0; c < m; ++c) {
                M[r * m + c] = S[r * m + c] - col_mean[c] - row_mean[r] + grand_mean;
            }
        }

        std::vector<double> mu(m, 0.0);
        largest_eigenvector_sym_f64(M.data(), m, mu.data());

        double sum_plus = 0.0;
        double sum_minus = 0.0;
        for (std::size_t i = 0; i < n_aligned; ++i) {
            const double* row = aligned + i * m;
            double sp = 0.0;
            double sm = 0.0;
            for (std::size_t t = 0; t < m; ++t) {
                const double dp = row[t] + mu[t];
                const double dm = row[t] - mu[t];
                sp += dp * dp;
                sm += dm * dm;
            }
            sum_plus += std::sqrt(sp);
            sum_minus += std::sqrt(sm);
        }
        if (sum_plus < sum_minus) {
            for (std::size_t t = 0; t < m; ++t) {
                mu[t] = -mu[t];
            }
        }
        znorm_row(mu.data(), out_mu, m);
    }

    template <IRng Rng>
    static void kshape_cluster(
        const double* X,
        std::size_t n,
        std::size_t m,
        std::size_t k,
        Rng& rng,
        std::vector<std::size_t>& labels,
        std::vector<double>& centroids) {
        labels.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            labels[i] = static_cast<std::size_t>(rng.randint(static_cast<std::int64_t>(k)));
        }
        centroids.assign(k * m, 0.0);

        const std::size_t fft_size = sbd_fft_size(m);
        const std::size_t spec_len = (fft_size >> 1u) + 1;
        std::vector<std::complex<double>> spectrum;
        compute_spectrum(X, n, m, fft_size, spectrum);

        std::vector<std::size_t> member_idx;
        std::vector<double> members;
        std::vector<std::complex<double>> member_spec;
        std::vector<double> member_dists;
        std::vector<std::ptrdiff_t> member_shifts;
        std::vector<double> aligned;
        std::vector<double> S(m * m);

        std::vector<double> all_dists(k * n);
        std::vector<std::size_t> new_labels(n);

        for (std::size_t iter = 0; iter < kKShapeMaxIter; ++iter) {
            for (std::size_t j = 0; j < k; ++j) {
                member_idx.clear();
                for (std::size_t i = 0; i < n; ++i) {
                    if (labels[i] == j) {
                        member_idx.push_back(i);
                    }
                }
                if (member_idx.empty()) {
                    continue;
                }
                const std::size_t nm = member_idx.size();
                members.resize(nm * m);
                member_spec.resize(nm * spec_len);
                for (std::size_t idx = 0; idx < nm; ++idx) {
                    const std::size_t r = member_idx[idx];
                    std::copy_n(X + r * m, m, members.data() + idx * m);
                    std::copy_n(
                        spectrum.data() + r * spec_len,
                        spec_len,
                        member_spec.data() + idx * spec_len);
                }
                member_dists.resize(nm);
                member_shifts.resize(nm);
                sbd_batch(
                    members.data(),
                    nm,
                    m,
                    centroids.data() + j * m,
                    member_spec.data(),
                    fft_size,
                    member_dists.data(),
                    member_shifts.data());

                aligned.resize(nm * m);
                align_rows(members.data(), nm, m, member_shifts.data(), aligned.data());
                compute_gram(aligned.data(), nm, m, S.data());
                shape_centroid(S.data(), aligned.data(), nm, m, centroids.data() + j * m);
            }

            for (std::size_t j = 0; j < k; ++j) {
                sbd_batch(
                    X,
                    n,
                    m,
                    centroids.data() + j * m,
                    spectrum.data(),
                    fft_size,
                    all_dists.data() + j * n,
                    nullptr);
            }

            bool changed = false;
            for (std::size_t i = 0; i < n; ++i) {
                std::size_t best_j = 0;
                double best_d = all_dists[i];
                for (std::size_t j = 1; j < k; ++j) {
                    const double d = all_dists[j * n + i];
                    if (d < best_d) {
                        best_d = d;
                        best_j = j;
                    }
                }
                new_labels[i] = best_j;
                if (best_j != labels[i]) {
                    changed = true;
                }
            }
            if (!changed) {
                break;
            }
            labels.swap(new_labels);
        }
    }

    [[nodiscard]] std::optional<std::size_t> match_cluster_unlocked(
        const std::vector<double>& centroids,
        std::size_t num_old,
        const double* centroid) const {
        if (num_old == 0) {
            return std::nullopt;
        }
        std::vector<double> dists(num_old);
        sbd_batch(
            centroids.data(),
            num_old,
            centroid_length_,
            centroid,
            nullptr,
            0,
            dists.data(),
            nullptr);

        std::optional<std::size_t> best;
        double best_dist = std::numeric_limits<double>::infinity();
        for (std::size_t c = 0; c < num_old; ++c) {
            if (dists[c] < distances_[c] && dists[c] < best_dist) {
                best_dist = dists[c];
                best = c;
            }
        }
        return best;
    }

    void rebuild_windows_unlocked() {
        const std::size_t num_win = centroid_length_ - subsequence_length_ + 1;
        windows_.resize(num_centroids_ * num_win * subsequence_length_);
        window_sq_.resize(num_centroids_ * num_win);

        for (std::size_t c = 0; c < num_centroids_; ++c) {
            const double* cent = centroids_.data() + c * centroid_length_;
            for (std::size_t w = 0; w < num_win; ++w) {
                double* dst = windows_.data() + (c * num_win + w) * subsequence_length_;
                znorm_row(cent + w, dst, subsequence_length_);
                window_sq_[c * num_win + w] = dot_f64(dst, dst, subsequence_length_);
            }
        }
    }

    // Computes SAND distance d (Eq. 5) for each row of raw_subseqs (n x subsequence_length_).
    void distances_batch_unlocked(
        const double* raw_subseqs,
        std::size_t n,
        double* out_d) const {
        const std::size_t l = subsequence_length_;
        const std::size_t num_win = centroid_length_ - l + 1;

        std::vector<double> Q(n * l);
        std::vector<double> q_sq(n);
        for (std::size_t i = 0; i < n; ++i) {
            double* qi = Q.data() + i * l;
            znorm_row(raw_subseqs + i * l, qi, l);
            q_sq[i] = dot_f64(qi, qi, l);
        }

        std::fill_n(out_d, n, 0.0);
        std::vector<double> dots(n * num_win);

        for (std::size_t c = 0; c < num_centroids_; ++c) {
            const double w_c = weights_[c];
            const double* P = windows_.data() + c * num_win * l;
            const double* p_sq = window_sq_.data() + c * num_win;

            matmul_nt_f64(Q.data(), P, dots.data(), n, num_win, l);

            for (std::size_t i = 0; i < n; ++i) {
                const double qsq_i = q_sq[i];
                const double* dot_row = dots.data() + i * num_win;
                double min_sq = std::numeric_limits<double>::infinity();
                for (std::size_t w = 0; w < num_win; ++w) {
                    const double sq = qsq_i + p_sq[w] - 2.0 * dot_row[w];
                    if (sq < min_sq) {
                        min_sq = sq;
                    }
                }
                out_d[i] += w_c * std::sqrt(std::max(0.0, min_sq));
            }
        }
    }

    [[nodiscard]] double score_partial_unlocked(double value) const {
        if (num_centroids_ == 0) {
            return 0.0;
        }
        const std::size_t l = subsequence_length_;
        ws_query_.resize(l);
        for (std::size_t j = 0; j < l - 1; ++j) {
            ws_query_[j] = buffer_[count_ + j];
        }
        ws_query_[l - 1] = value;

        // Fast single-query path reusing precomputed windows_.
        ws_q_norm_.resize(l);
        znorm_row(ws_query_.data(), ws_q_norm_.data(), l);
        const double q_sq = dot_f64(ws_q_norm_.data(), ws_q_norm_.data(), l);
        const std::size_t num_win = centroid_length_ - l + 1;
        ws_dots_.resize(num_win);

        double d = 0.0;
        for (std::size_t c = 0; c < num_centroids_; ++c) {
            const double* P = windows_.data() + c * num_win * l;
            const double* p_sq = window_sq_.data() + c * num_win;
            matvec_f64(P, ws_q_norm_.data(), ws_dots_.data(), num_win, l);

            double min_sq = std::numeric_limits<double>::infinity();
            for (std::size_t w = 0; w < num_win; ++w) {
                const double sq = q_sq + p_sq[w] - 2.0 * ws_dots_[w];
                if (sq < min_sq) {
                    min_sq = sq;
                }
            }
            d += weights_[c] * std::sqrt(std::max(0.0, min_sq));
        }

        return (std_ > 0.0) ? ((d - mean_) / std_) : (d - mean_);
    }

    template <IRng Rng>
    void fit_partial_unlocked(double value, Rng& rng) {
        buffer_[subsequence_length_ - 1 + count_] = value;
        ++count_;
        ++time_;
        if (count_ == batch_size_) {
            update_unlocked(buffer_.data() + (subsequence_length_ - 1), rng);
            const std::size_t overlap = subsequence_length_ - 1;
            const std::size_t tail_start = buffer_.size() - overlap;
            for (std::size_t i = 0; i < overlap; ++i) {
                buffer_[i] = buffer_[tail_start + i];
            }
            count_ = 0;
        }
    }

    template <IRng Rng>
    void update_unlocked(const double* batch, Rng& rng) {
        const std::size_t cl = centroid_length_;
        const std::size_t n_sub = batch_size_ - cl + 1;

        std::vector<double> Z(n_sub * cl);
        for (std::size_t i = 0; i < n_sub; ++i) {
            znorm_row(batch + i, Z.data() + i * cl, cl);
        }

        std::vector<std::size_t> labels;
        std::vector<double> kshape_centroids;
        kshape_cluster(Z.data(), n_sub, cl, num_clusters_, rng, labels, kshape_centroids);

        const std::size_t start = time_ - batch_size_;
        const std::size_t num_old = num_centroids_;

        std::vector<double> centroids = centroids_;
        std::vector<double> matrices = matrices_;
        std::vector<double> distances = distances_;
        std::vector<double> sizes = sizes_;
        std::vector<double> last = last_;
        std::size_t total_c = num_old;

        struct MergeInfo {
            std::size_t count;
            double dist;
            double latest;
        };
        std::unordered_map<std::size_t, std::vector<MergeInfo>> merges;

        std::vector<std::size_t> indices;
        std::vector<double> members;
        std::vector<double> mem_dists;
        std::vector<std::ptrdiff_t> mem_shifts;
        std::vector<double> aligned;
        std::vector<double> S_tmp(cl * cl);

        for (std::size_t j = 0; j < num_clusters_; ++j) {
            indices.clear();
            for (std::size_t i = 0; i < n_sub; ++i) {
                if (labels[i] == j) {
                    indices.push_back(i);
                }
            }
            if (indices.empty()) {
                continue;
            }
            const std::size_t nm = indices.size();
            members.resize(nm * cl);
            for (std::size_t idx = 0; idx < nm; ++idx) {
                std::copy_n(Z.data() + indices[idx] * cl, cl, members.data() + idx * cl);
            }
            const double* cent = kshape_centroids.data() + j * cl;

            mem_dists.resize(nm);
            mem_shifts.resize(nm);
            sbd_batch(members.data(), nm, cl, cent, nullptr, 0, mem_dists.data(), mem_shifts.data());
            double dist_sum = 0.0;
            for (double d : mem_dists) {
                dist_sum += d;
            }
            const double mean_dist = dist_sum / static_cast<double>(nm);
            const double latest = static_cast<double>(start + indices.back());

            const auto match = match_cluster_unlocked(centroids, num_old, cent);
            if (match.has_value()) {
                const std::size_t m_idx = *match;
                sbd_batch(
                    members.data(),
                    nm,
                    cl,
                    centroids.data() + m_idx * cl,
                    nullptr,
                    0,
                    mem_dists.data(),
                    mem_shifts.data());
                aligned.resize(nm * cl);
                align_rows(members.data(), nm, cl, mem_shifts.data(), aligned.data());
                compute_gram(aligned.data(), nm, cl, S_tmp.data());

                double* mat_dst = matrices.data() + m_idx * cl * cl;
                for (std::size_t k = 0; k < cl * cl; ++k) {
                    mat_dst[k] += S_tmp[k];
                }
                shape_centroid(
                    mat_dst, aligned.data(), nm, cl, centroids.data() + m_idx * cl);
                merges[m_idx].push_back(MergeInfo{nm, mean_dist, latest});
                continue;
            }

            aligned.resize(nm * cl);
            align_rows(members.data(), nm, cl, mem_shifts.data(), aligned.data());
            compute_gram(aligned.data(), nm, cl, S_tmp.data());

            centroids.insert(centroids.end(), cent, cent + cl);
            matrices.insert(matrices.end(), S_tmp.begin(), S_tmp.end());
            distances.push_back(mean_dist);
            sizes.push_back(static_cast<double>(nm));
            last.push_back(latest);
            ++total_c;
        }

        for (const auto& [m_idx, merged_list] : merges) {
            double add_n = 0.0;
            double add_nd = 0.0;
            double max_latest = last[m_idx];
            for (const MergeInfo& info : merged_list) {
                const double n_f = static_cast<double>(info.count);
                add_n += n_f;
                add_nd += n_f * info.dist;
                if (info.latest > max_latest) {
                    max_latest = info.latest;
                }
            }
            const double total_sz = sizes[m_idx] + add_n;
            distances[m_idx] = (sizes[m_idx] * distances[m_idx] + add_nd) / total_sz;
            sizes[m_idx] = total_sz;
            last[m_idx] = max_latest;
        }

        // Centrality and decay weight update (Algorithm 3).
        const double eps = std::numeric_limits<double>::epsilon();
        std::vector<double> current(total_c, 0.0);
        std::vector<double> c_dists(total_c);
        double cur_sum = 0.0;
        for (std::size_t c = 0; c < total_c; ++c) {
            sbd_batch(
                centroids.data(),
                total_c,
                cl,
                centroids.data() + c * cl,
                nullptr,
                0,
                c_dists.data(),
                nullptr);
            double cent_sum = 0.0;
            for (double v : c_dists) {
                cent_sum += v;
            }
            current[c] = (sizes[c] * sizes[c]) / std::max(cent_sum, eps);
            cur_sum += current[c];
        }
        if (cur_sum > 0.0) {
            const double inv_cur = 1.0 / cur_sum;
            for (double& v : current) {
                v *= inv_cur;
            }
        }

        std::vector<double> weights = current;
        for (std::size_t c = 0; c < num_old; ++c) {
            const double decay = std::max(
                1.0,
                static_cast<double>(time_) - last[c] - static_cast<double>(batch_size_));
            weights[c] = (1.0 - alpha_) * weights_[c] + alpha_ * current[c] / decay;
        }
        double w_sum = 0.0;
        for (double w : weights) {
            w_sum += w;
        }
        if (w_sum > 0.0) {
            const double inv_w = 1.0 / w_sum;
            for (double& w : weights) {
                w *= inv_w;
            }
        }

        // Optional min_weight pruning (always keeping argmax(weights)).
        if (min_weight_.has_value()) {
            std::size_t heaviest = 0;
            for (std::size_t c = 1; c < total_c; ++c) {
                if (weights[c] > weights[heaviest]) {
                    heaviest = c;
                }
            }
            std::vector<double> f_centroids;
            std::vector<double> f_matrices;
            std::vector<double> f_distances;
            std::vector<double> f_sizes;
            std::vector<double> f_last;
            std::vector<double> f_weights;
            double kept_w_sum = 0.0;
            std::size_t kept_count = 0;

            for (std::size_t c = 0; c < total_c; ++c) {
                if (c == heaviest || weights[c] >= *min_weight_) {
                    f_centroids.insert(
                        f_centroids.end(),
                        centroids.begin() + static_cast<std::ptrdiff_t>(c * cl),
                        centroids.begin() + static_cast<std::ptrdiff_t>((c + 1) * cl));
                    f_matrices.insert(
                        f_matrices.end(),
                        matrices.begin() + static_cast<std::ptrdiff_t>(c * cl * cl),
                        matrices.begin() + static_cast<std::ptrdiff_t>((c + 1) * cl * cl));
                    f_distances.push_back(distances[c]);
                    f_sizes.push_back(sizes[c]);
                    f_last.push_back(last[c]);
                    f_weights.push_back(weights[c]);
                    kept_w_sum += weights[c];
                    ++kept_count;
                }
            }
            if (kept_w_sum > 0.0) {
                const double inv_kw = 1.0 / kept_w_sum;
                for (double& w : f_weights) {
                    w *= inv_kw;
                }
            }
            num_centroids_ = kept_count;
            centroids_ = std::move(f_centroids);
            matrices_ = std::move(f_matrices);
            distances_ = std::move(f_distances);
            sizes_ = std::move(f_sizes);
            last_ = std::move(f_last);
            weights_ = std::move(f_weights);
        } else {
            num_centroids_ = total_c;
            centroids_ = std::move(centroids);
            matrices_ = std::move(matrices);
            distances_ = std::move(distances);
            sizes_ = std::move(sizes);
            last_ = std::move(last);
            weights_ = std::move(weights);
        }

        rebuild_windows_unlocked();

        // Algorithm 4: update mean_ and std_ over sliding windows of batch.
        const std::size_t l = subsequence_length_;
        const std::size_t n_win_batch = batch_size_ - l + 1;
        std::vector<double> batch_subseqs(n_win_batch * l);
        for (std::size_t i = 0; i < n_win_batch; ++i) {
            std::copy_n(batch + i, l, batch_subseqs.data() + i * l);
        }
        std::vector<double> batch_d(n_win_batch);
        distances_batch_unlocked(batch_subseqs.data(), n_win_batch, batch_d.data());

        double d_sum = 0.0;
        for (double v : batch_d) {
            d_sum += v;
        }
        const double b_mean = d_sum / static_cast<double>(n_win_batch);
        double var_sum = 0.0;
        for (double v : batch_d) {
            const double diff = v - b_mean;
            var_sum += diff * diff;
        }
        const double b_std = std::sqrt(var_sum / static_cast<double>(n_win_batch));

        if (num_old == 0) {
            mean_ = b_mean;
            std_ = b_std;
        } else {
            mean_ = alpha_ * b_mean + (1.0 - alpha_) * mean_;
            std_ = alpha_ * b_std + (1.0 - alpha_) * std_;
        }
    }

    std::size_t subsequence_length_ = 2;
    std::size_t centroid_length_ = 8;
    std::size_t num_clusters_ = 6;
    std::size_t batch_size_ = 5000;
    double alpha_ = 0.5;
    std::optional<double> min_weight_;
    Pcg64Rng rng_;

    std::vector<double> buffer_;
    std::size_t count_ = 0;
    std::size_t time_ = 0;

    std::size_t num_centroids_ = 0;
    std::vector<double> centroids_;  // (num_centroids_, centroid_length_)
    std::vector<double> matrices_;   // (num_centroids_, centroid_length_, centroid_length_)
    std::vector<double> distances_;  // (num_centroids_,)
    std::vector<double> sizes_;      // (num_centroids_,)
    std::vector<double> last_;       // (num_centroids_,)
    std::vector<double> weights_;    // (num_centroids_,)

    // Precomputed z-normalized windows of each centroid and their squared norms.
    std::vector<double> windows_;    // (num_centroids_, num_win, subsequence_length_)
    std::vector<double> window_sq_;  // (num_centroids_, num_win)

    double mean_ = 0.0;
    double std_ = 0.0;

    // Reusable scratch workspaces for score_partial (protected by BusyGuard).
    mutable std::vector<double> ws_query_;
    mutable std::vector<double> ws_q_norm_;
    mutable std::vector<double> ws_dots_;

    mutable BusyFlag busy_;
};

}  // namespace sad::models
