#pragma once

#include <sad/allocators.hpp>
#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/rng.hpp>
#include <sad/serialization.hpp>
#include <sad/simd.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace sad::models {

// ============================================================================
// StreamKMPlusPlus: Streaming Coreset k-Means++ Anomaly Detector (pysad==0.9.0)
// ============================================================================

class StreamKMPlusPlus {
public:
    static constexpr std::uint32_t kModelTag = 0x534B4D50u;  // 'SKMP'
    static constexpr std::uint32_t kSchemaVersion = 1u;

    explicit StreamKMPlusPlus(
        std::size_t num_clusters = 5,
        std::size_t coreset_size = 200,
        std::size_t num_iterations = 10,
        std::size_t n_max = 1000000,
        std::uint64_t seed = 0,
        std::size_t max_bytes = kDefaultMaxBytes)
        : num_clusters_(num_clusters),
          coreset_size_(coreset_size),
          num_iterations_(num_iterations),
          n_max_(n_max),
          seed_(seed),
          max_bytes_(max_bytes),
          max_levels_(compute_max_levels(n_max)),
          levels_(max_levels_),
          buffer_(max_bytes),
          centers_(max_bytes),
          rng_(seed),
          scratch_(initial_scratch_bytes(coreset_size, num_clusters, max_levels_, max_bytes), max_bytes) {
        validate_params(num_clusters_, coreset_size_, num_iterations_, n_max_);
    }

    void fit_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        fit_partial_with_rng_unlocked(x, rng_);
    }

    template <IRng Rng>
    void fit_partial_with_rng(std::span<const double> x, Rng& rng) {
        BusyGuard guard(busy_);
        fit_partial_with_rng_unlocked(x, rng);
    }

    [[nodiscard]] double score_partial(std::span<const double> x) const {
        BusyGuard guard(busy_);
        validate_no_nan_span(x);
        if (x.empty()) {
            throw SadException(SadError::InvalidArgument, "StreamKMPlusPlus input vector cannot be empty");
        }
        if (dim_ != 0 && x.size() != dim_) {
            throw SadException(
                SadError::DimensionMismatch,
                "StreamKMPlusPlus expected " + std::to_string(dim_) +
                    " features, got " + std::to_string(x.size()));
        }
        return score_partial_unlocked(x.data());
    }

    [[nodiscard]] double fit_score_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        return fit_score_partial_with_rng_unlocked(x, rng_);
    }

    template <IRng Rng>
    [[nodiscard]] double fit_score_partial_with_rng(std::span<const double> x, Rng& rng) {
        BusyGuard guard(busy_);
        return fit_score_partial_with_rng_unlocked(x, rng);
    }

    void fit_batch(const double* X, std::size_t n, std::size_t d) {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        validate_batch_args(X, n, d, "fit_batch");
        for (std::size_t i = 0; i < n; ++i) {
            fit_partial_with_rng_unlocked(std::span<const double>(X + i * d, d), rng_);
        }
    }

    void score_batch(
        const double* X,
        std::size_t n,
        std::size_t d,
        double* out_scores) const {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (out_scores == nullptr) {
            throw SadException(SadError::InvalidArgument, "StreamKMPlusPlus score_batch null out_scores");
        }
        validate_batch_args(X, n, d, "score_batch");
        if (num_centers_ == 0) {
            std::memset(out_scores, 0, n * sizeof(double));
            return;
        }
        for (std::size_t i = 0; i < n; ++i) {
            out_scores[i] = score_partial_unlocked(X + i * d);
        }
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
        if (out_scores == nullptr) {
            throw SadException(SadError::InvalidArgument, "StreamKMPlusPlus fit_score_batch null out_scores");
        }
        validate_batch_args(X, n, d, "fit_score_batch");
        for (std::size_t i = 0; i < n; ++i) {
            out_scores[i] = fit_score_partial_with_rng_unlocked(
                std::span<const double>(X + i * d, d), rng_);
        }
    }

    [[nodiscard]] std::vector<std::uint8_t> save_snapshot() const {
        BusyGuard guard(busy_);
        SnapshotWriter writer(kSchemaVersion);
        writer.write_u32(kModelTag);
        writer.write_u64(static_cast<std::uint64_t>(num_clusters_));
        writer.write_u64(static_cast<std::uint64_t>(coreset_size_));
        writer.write_u64(static_cast<std::uint64_t>(num_iterations_));
        writer.write_u64(static_cast<std::uint64_t>(n_max_));
        writer.write_u64(seed_);

        writer.write_u64(static_cast<std::uint64_t>(dim_));
        writer.write_u64(static_cast<std::uint64_t>(num_buffered_));
        writer.write_u64(static_cast<std::uint64_t>(num_centers_));

        const std::size_t buf_elems = num_buffered_ * dim_;
        writer.write_vector(std::span<const double>(buffer_.data(), buf_elems));

        const std::size_t ctr_elems = num_centers_ * dim_;
        writer.write_vector(std::span<const double>(centers_.data(), ctr_elems));

        writer.write_u64(static_cast<std::uint64_t>(levels_.size()));
        for (const auto& lvl : levels_) {
            writer.write_bool(lvl.has_value());
            if (lvl.has_value()) {
                writer.write_u64(static_cast<std::uint64_t>(lvl->count));
                writer.write_vector(lvl->points);
                writer.write_vector(lvl->weights);
            }
        }

        const auto rs = rng_.save_state();
        writer.write_u64(rs.state_hi);
        writer.write_u64(rs.state_lo);
        writer.write_u64(rs.inc_hi);
        writer.write_u64(rs.inc_lo);
        writer.write_f64(rs.spare);
        writer.write_bool(rs.has_spare);

        return writer.finalize();
    }

    void load_snapshot(std::span<const std::uint8_t> blob) {
        BusyGuard guard(busy_);
        SnapshotReader reader(blob, kSchemaVersion, kSchemaVersion);
        if (reader.read_u32() != kModelTag) {
            throw SadException(SadError::SerializationCorrupt, "Snapshot model tag is not StreamKMPlusPlus");
        }
        const std::uint64_t nc64 = reader.read_u64();
        const std::uint64_t cs64 = reader.read_u64();
        const std::uint64_t ni64 = reader.read_u64();
        const std::uint64_t nm64 = reader.read_u64();
        const std::uint64_t seed = reader.read_u64();

        const std::size_t nc = static_cast<std::size_t>(nc64);
        const std::size_t cs = static_cast<std::size_t>(cs64);
        const std::size_t ni = static_cast<std::size_t>(ni64);
        const std::size_t nm = static_cast<std::size_t>(nm64);
        validate_params(nc, cs, ni, nm);

        const std::size_t dim = static_cast<std::size_t>(reader.read_u64());
        const std::size_t num_buf = static_cast<std::size_t>(reader.read_u64());
        const std::size_t num_ctr = static_cast<std::size_t>(reader.read_u64());

        if (num_buf > cs) {
            throw SadException(SadError::SerializationCorrupt, "StreamKMPlusPlus num_buffered exceeds coreset_size");
        }
        if (num_ctr > nc) {
            throw SadException(SadError::SerializationCorrupt, "StreamKMPlusPlus num_centers exceeds num_clusters");
        }
        if (dim == 0 && (num_buf != 0 || num_ctr != 0)) {
            throw SadException(SadError::SerializationCorrupt, "StreamKMPlusPlus non-empty state with dim=0");
        }

        std::size_t expected_buf_elems = 0;
        std::size_t expected_ctr_elems = 0;
        if (!checked_mul(num_buf, dim, expected_buf_elems) ||
            !checked_mul(num_ctr, dim, expected_ctr_elems)) {
            throw SadException(SadError::Overflow, "StreamKMPlusPlus snapshot buffer size overflow");
        }

        const auto buf_vec = reader.read_vector<double>(expected_buf_elems);
        const auto ctr_vec = reader.read_vector<double>(expected_ctr_elems);
        if (buf_vec.size() != expected_buf_elems || ctr_vec.size() != expected_ctr_elems) {
            throw SadException(SadError::SerializationCorrupt, "StreamKMPlusPlus buffer/centers length mismatch");
        }
        if (!is_all_finite(buf_vec) || !is_all_finite(ctr_vec)) {
            throw SadException(SadError::SerializationCorrupt, "StreamKMPlusPlus buffer/centers contain non-finite");
        }

        const std::size_t expected_levels = compute_max_levels(nm);
        const std::uint64_t lvl_cnt = reader.read_u64();
        if (lvl_cnt != static_cast<std::uint64_t>(expected_levels)) {
            throw SadException(SadError::SerializationCorrupt, "StreamKMPlusPlus max_levels mismatch");
        }

        std::vector<std::optional<WeightedPointSet>> loaded_levels(expected_levels);
        for (std::size_t l = 0; l < expected_levels; ++l) {
            const bool present = reader.read_bool();
            if (!present) {
                continue;
            }
            if (dim == 0) {
                throw SadException(SadError::SerializationCorrupt, "StreamKMPlusPlus level present with dim=0");
            }
            const std::size_t cnt = static_cast<std::size_t>(reader.read_u64());
            if (cnt == 0 || cnt > cs) {
                throw SadException(SadError::SerializationCorrupt, "StreamKMPlusPlus invalid level point count");
            }
            std::size_t pts_elems = 0;
            if (!checked_mul(cnt, dim, pts_elems)) {
                throw SadException(SadError::Overflow, "StreamKMPlusPlus level size overflow");
            }
            auto pts = reader.read_vector<double>(pts_elems);
            auto wts = reader.read_vector<double>(cnt);
            if (pts.size() != pts_elems || wts.size() != cnt) {
                throw SadException(SadError::SerializationCorrupt, "StreamKMPlusPlus level vector size mismatch");
            }
            if (!is_all_finite(pts) || !is_all_finite(wts)) {
                throw SadException(SadError::SerializationCorrupt, "StreamKMPlusPlus level contains non-finite");
            }
            for (double w : wts) {
                if (w < 0.0) {
                    throw SadException(SadError::SerializationCorrupt, "StreamKMPlusPlus negative coreset weight");
                }
            }
            WeightedPointSet wps;
            wps.points = std::move(pts);
            wps.weights = std::move(wts);
            wps.count = cnt;
            loaded_levels[l] = std::move(wps);
        }

        Pcg64Rng::State rs{};
        rs.state_hi = reader.read_u64();
        rs.state_lo = reader.read_u64();
        rs.inc_hi = reader.read_u64();
        rs.inc_lo = reader.read_u64();
        rs.spare = reader.read_f64();
        rs.has_spare = reader.read_bool();
        reader.verify_exhausted();

        StreamKMPlusPlus tmp(nc, cs, ni, nm, seed, max_bytes_);
        tmp.rng_.restore_state(rs);
        if (dim > 0) {
            tmp.init_dim_unlocked(dim);
            tmp.num_buffered_ = num_buf;
            if (!buf_vec.empty()) {
                std::memcpy(tmp.buffer_.data(), buf_vec.data(), buf_vec.size() * sizeof(double));
            }
            tmp.num_centers_ = num_ctr;
            if (!ctr_vec.empty()) {
                std::memcpy(tmp.centers_.data(), ctr_vec.data(), ctr_vec.size() * sizeof(double));
            }
            tmp.levels_ = std::move(loaded_levels);
        }

        commit_from_unlocked(std::move(tmp));
    }

    [[nodiscard]] std::size_t num_clusters() const noexcept { return num_clusters_; }
    [[nodiscard]] std::size_t coreset_size() const noexcept { return coreset_size_; }
    [[nodiscard]] std::size_t num_iterations() const noexcept { return num_iterations_; }
    [[nodiscard]] std::size_t n_max() const noexcept { return n_max_; }
    [[nodiscard]] std::size_t max_levels() const noexcept { return max_levels_; }
    [[nodiscard]] std::uint64_t seed() const noexcept { return seed_; }
    [[nodiscard]] std::size_t dim() const noexcept { return dim_; }
    [[nodiscard]] std::size_t num_buffered() const noexcept { return num_buffered_; }
    [[nodiscard]] std::size_t num_centers() const noexcept { return num_centers_; }
    [[nodiscard]] std::span<const double> centers() const noexcept {
        return std::span<const double>(centers_.data(), num_centers_ * dim_);
    }

private:
    struct WeightedPointSet {
        std::vector<double> points;
        std::vector<double> weights;
        std::size_t count = 0;
    };

    struct CoresetNode {
        std::vector<std::uint32_t> indices;
        std::uint32_t rep_idx = 0;
        double size = 0.0;
        double cost = 0.0;
        std::uint32_t left = kInvalidIndex;
        std::uint32_t right = kInvalidIndex;
    };

    static constexpr std::size_t compute_max_levels(std::size_t n_max) noexcept {
        if (n_max <= 1) {
            return 1;
        }
        return static_cast<std::size_t>(std::bit_width(n_max - 1));
    }

    static void validate_params(
        std::size_t num_clusters,
        std::size_t coreset_size,
        std::size_t num_iterations,
        std::size_t n_max) {
        if (num_clusters < 1) {
            throw SadException(SadError::InvalidArgument, "StreamKMPlusPlus num_clusters must be >= 1");
        }
        if (coreset_size < 1) {
            throw SadException(SadError::InvalidArgument, "StreamKMPlusPlus coreset_size must be >= 1");
        }
        if (num_iterations < 1) {
            throw SadException(SadError::InvalidArgument, "StreamKMPlusPlus num_iterations must be >= 1");
        }
        if (n_max < 1) {
            throw SadException(SadError::InvalidArgument, "StreamKMPlusPlus n_max must be >= 1");
        }
    }

    static std::size_t initial_scratch_bytes(
        std::size_t coreset_size,
        std::size_t num_clusters,
        std::size_t max_levels,
        std::size_t max_bytes) {
        std::size_t max_union = 0;
        if (!checked_mul(max_levels + 1, coreset_size, max_union)) {
            return std::min<std::size_t>(256ULL * 1024ULL, max_bytes);
        }
        std::size_t est = 0;
        std::size_t union_bytes = 0;
        std::size_t km_bytes = 0;
        if (!checked_mul(max_union, 4 * sizeof(double) + sizeof(std::uint32_t), union_bytes) ||
            !checked_mul3(coreset_size, num_clusters, sizeof(double), km_bytes) ||
            !checked_add(union_bytes, km_bytes, est) ||
            !checked_add(est, 64ULL * 1024ULL, est)) {
            return std::min<std::size_t>(256ULL * 1024ULL, max_bytes);
        }
        est = std::max<std::size_t>(est, 64ULL * 1024ULL);
        return std::min<std::size_t>(est, max_bytes);
    }

    void ensure_scratch_for_dim_unlocked(std::size_t dim) {
        std::size_t max_union = 0;
        std::size_t coreset_work = 0;
        std::size_t wp_bytes = 0;
        std::size_t gram_bytes = 0;
        std::size_t ctrs_bytes = 0;
        std::size_t misc_bytes = 0;
        std::size_t needed = 0;
        if (!checked_mul(max_levels_ + 1, coreset_size_, max_union) ||
            !checked_mul(max_union, 4 * sizeof(double) + sizeof(std::uint32_t), coreset_work) ||
            !checked_mul3(coreset_size_, dim, sizeof(double), wp_bytes) ||
            !checked_mul3(coreset_size_, num_clusters_, sizeof(double), gram_bytes) ||
            !checked_mul3(4 * num_clusters_, dim, sizeof(double), ctrs_bytes) ||
            !checked_mul(4 * coreset_size_ + 4 * num_clusters_, sizeof(double), misc_bytes) ||
            !checked_add(coreset_work, wp_bytes, needed) ||
            !checked_add(needed, gram_bytes, needed) ||
            !checked_add(needed, ctrs_bytes, needed) ||
            !checked_add(needed, misc_bytes, needed) ||
            !checked_add(needed, 32 * kCacheLine, needed)) {
            throw SadException(SadError::Overflow, "StreamKMPlusPlus scratch size overflow");
        }
        if (needed > max_bytes_) {
            throw SadException(SadError::OutOfMemory, "StreamKMPlusPlus scratch exceeds max_bytes");
        }
        if (needed > scratch_.capacity_bytes()) {
            scratch_ = ScratchArena(needed, max_bytes_);
        }
    }

    void init_dim_unlocked(std::size_t dim) {
        std::size_t buf_elems = 0;
        std::size_t ctr_elems = 0;
        std::size_t buf_bytes = 0;
        std::size_t ctr_bytes = 0;
        std::size_t total_bytes = 0;
        if (!checked_mul(coreset_size_, dim, buf_elems) ||
            !checked_mul(num_clusters_, dim, ctr_elems) ||
            !checked_mul(buf_elems, sizeof(double), buf_bytes) ||
            !checked_mul(ctr_elems, sizeof(double), ctr_bytes) ||
            !checked_add(buf_bytes, ctr_bytes, total_bytes)) {
            throw SadException(SadError::Overflow, "StreamKMPlusPlus buffer allocation overflow");
        }
        if (total_bytes > max_bytes_) {
            throw SadException(SadError::OutOfMemory, "StreamKMPlusPlus exceeds max_bytes ceiling");
        }
        ensure_scratch_for_dim_unlocked(dim);
        buffer_.resize(buf_elems);
        centers_.resize(ctr_elems);
        dim_ = dim;
        num_buffered_ = 0;
        num_centers_ = 0;
    }

    void validate_batch_args(
        const double* X,
        std::size_t n,
        std::size_t d,
        const char* fn_name) const {
        if (X == nullptr) {
            throw SadException(
                SadError::InvalidArgument,
                std::string("StreamKMPlusPlus ") + fn_name + " null X pointer");
        }
        if (d == 0) {
            throw SadException(
                SadError::InvalidArgument,
                std::string("StreamKMPlusPlus ") + fn_name + " dimension must be >= 1");
        }
        if (dim_ != 0 && d != dim_) {
            throw SadException(
                SadError::DimensionMismatch,
                std::string("StreamKMPlusPlus ") + fn_name + " dimension mismatch");
        }
        std::size_t total_elems = 0;
        if (!checked_mul(n, d, total_elems)) {
            throw SadException(
                SadError::Overflow,
                std::string("StreamKMPlusPlus ") + fn_name + " size overflow");
        }
        validate_no_nan_span(std::span<const double>(X, total_elems));
    }

    [[nodiscard]] bool all_rows_unique_unlocked(
        const double* points,
        std::size_t n) const {
        if (n <= 1) {
            return true;
        }
        ScratchArena::ScopedMark mark(scratch_);
        std::uint32_t* order = scratch_.allocate<std::uint32_t>(n);
        for (std::size_t i = 0; i < n; ++i) {
            order[i] = static_cast<std::uint32_t>(i);
        }
        const std::size_t d = dim_;
        std::sort(order, order + n, [points, d](std::uint32_t a, std::uint32_t b) noexcept {
            const double* pa = points + static_cast<std::size_t>(a) * d;
            const double* pb = points + static_cast<std::size_t>(b) * d;
            for (std::size_t k = 0; k < d; ++k) {
                if (pa[k] < pb[k]) return true;
                if (pb[k] < pa[k]) return false;
            }
            return false;
        });
        for (std::size_t i = 1; i < n; ++i) {
            const double* pa = points + static_cast<std::size_t>(order[i - 1]) * d;
            const double* pb = points + static_cast<std::size_t>(order[i]) * d;
            bool equal = true;
            for (std::size_t k = 0; k < d; ++k) {
                if (pa[k] != pb[k]) {
                    equal = false;
                    break;
                }
            }
            if (equal) {
                return false;
            }
        }
        return true;
    }

    template <IRng Rng>
    [[nodiscard]] WeightedPointSet coreset_unlocked(
        const double* points,
        const double* weights,
        std::size_t n,
        Rng& rng) {
        const std::size_t d = dim_;
        const std::size_t num_sampled = std::min(coreset_size_, n);

        // Exact upstream fast path: when num_sampled == n and all rows are distinct,
        // return a copy without consuming any RNG draws.
        if (num_sampled == n && all_rows_unique_unlocked(points, n)) {
            WeightedPointSet out;
            out.count = n;
            out.points.assign(points, points + n * d);
            out.weights.assign(weights, weights + n);
            return out;
        }

        ScratchArena::ScopedMark mark(scratch_);
        double* probs = scratch_.allocate<double>(n);
        double* leaf_dists = scratch_.allocate<double>(n);
        double* new_dists = scratch_.allocate<double>(n);

        // Build initial single-leaf coreset tree.
        double total_weight = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            total_weight += weights[i];
        }
        if (!std::isfinite(total_weight) || total_weight <= 0.0) {
            const double inv_n = 1.0 / static_cast<double>(n);
            for (std::size_t i = 0; i < n; ++i) {
                probs[i] = inv_n;
            }
        } else {
            const double inv_tw = 1.0 / total_weight;
            for (std::size_t i = 0; i < n; ++i) {
                probs[i] = weights[i] * inv_tw;
            }
        }
        const std::uint32_t first = static_cast<std::uint32_t>(
            rng.choice(std::span<const double>(probs, n)));

        const double* first_pt = points + static_cast<std::size_t>(first) * d;
        double root_cost = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double dsq = l2_sq_f64(points + i * d, first_pt, d);
            root_cost += weights[i] * dsq;
        }

        std::vector<CoresetNode> nodes;
        nodes.reserve(2 * num_sampled);
        CoresetNode root;
        root.rep_idx = first;
        root.size = total_weight;
        root.cost = root_cost;
        root.indices.resize(n);
        std::iota(root.indices.begin(), root.indices.end(), 0u);
        nodes.push_back(std::move(root));

        std::vector<std::uint32_t> path;
        path.reserve(num_sampled);

        // Perform up to num_sampled - 1 splits.
        std::size_t splits_left = num_sampled - 1;
        while (splits_left > 0) {
            // Descend from root to a leaf, choosing children proportional to cost.
            path.clear();
            std::uint32_t cur = 0;
            path.push_back(cur);
            bool stopped = false;
            while (nodes[cur].left != kInvalidIndex && nodes[cur].right != kInvalidIndex) {
                if (!std::isfinite(nodes[cur].cost) || nodes[cur].cost <= 0.0) {
                    stopped = true;
                    break;
                }
                const std::uint32_t left_id = nodes[cur].left;
                const std::uint32_t right_id = nodes[cur].right;
                const double u = rng.uniform();
                if (u < nodes[left_id].cost / nodes[cur].cost) {
                    cur = left_id;
                } else {
                    cur = right_id;
                }
                path.push_back(cur);
            }
            if (stopped) {
                break;
            }

            // Split the selected leaf.
            const std::uint32_t leaf_id = cur;
            const std::size_t m = nodes[leaf_id].indices.size();
            if (m == 0) {
                break;
            }
            const std::uint32_t old_rep = nodes[leaf_id].rep_idx;
            const double* old_rep_pt = points + static_cast<std::size_t>(old_rep) * d;

            double leaf_total = 0.0;
            for (std::size_t i = 0; i < m; ++i) {
                const std::uint32_t idx = nodes[leaf_id].indices[i];
                const double dsq = l2_sq_f64(points + static_cast<std::size_t>(idx) * d, old_rep_pt, d);
                leaf_dists[i] = dsq;
                const double p = weights[idx] * dsq;
                probs[i] = p;
                leaf_total += p;
            }
            if (!std::isfinite(leaf_total) || leaf_total <= 0.0) {
                break;
            }
            const double inv_lt = 1.0 / leaf_total;
            for (std::size_t i = 0; i < m; ++i) {
                probs[i] *= inv_lt;
            }

            const std::size_t pick = rng.choice(std::span<const double>(probs, m));
            const std::uint32_t new_rep = nodes[leaf_id].indices[pick];
            const double* new_rep_pt = points + static_cast<std::size_t>(new_rep) * d;

            for (std::size_t i = 0; i < m; ++i) {
                const std::uint32_t idx = nodes[leaf_id].indices[i];
                new_dists[i] = l2_sq_f64(points + static_cast<std::size_t>(idx) * d, new_rep_pt, d);
            }

            // Strict partition: leaf_dists < new_dists goes left; ties go right!
            CoresetNode left_node;
            left_node.rep_idx = old_rep;
            CoresetNode right_node;
            right_node.rep_idx = new_rep;
            left_node.indices.reserve(m);
            right_node.indices.reserve(m);

            for (std::size_t i = 0; i < m; ++i) {
                const std::uint32_t idx = nodes[leaf_id].indices[i];
                const double w = weights[idx];
                if (leaf_dists[i] < new_dists[i]) {
                    left_node.indices.push_back(idx);
                    left_node.size += w;
                    left_node.cost += w * leaf_dists[i];
                } else {
                    right_node.indices.push_back(idx);
                    right_node.size += w;
                    right_node.cost += w * new_dists[i];
                }
            }

            const std::uint32_t left_id = static_cast<std::uint32_t>(nodes.size());
            nodes.push_back(std::move(left_node));
            const std::uint32_t right_id = static_cast<std::uint32_t>(nodes.size());
            nodes.push_back(std::move(right_node));

            nodes[leaf_id].left = left_id;
            nodes[leaf_id].right = right_id;
            nodes[leaf_id].indices.clear();
            nodes[leaf_id].indices.shrink_to_fit();
            nodes[leaf_id].cost = nodes[left_id].cost + nodes[right_id].cost;

            // Update ancestor costs bottom-up.
            for (std::size_t p = path.size() - 1; p > 0; --p) {
                const std::uint32_t anc = path[p - 1];
                nodes[anc].cost = nodes[nodes[anc].left].cost + nodes[nodes[anc].right].cost;
            }

            --splits_left;
        }

        // Collect leaves via iterative DFS pushing left then right (so right is popped first,
        // matching upstream pysad==0.9.0 exactly).
        std::vector<std::uint32_t> stack;
        stack.reserve(num_sampled);
        stack.push_back(0u);

        WeightedPointSet out;
        out.points.reserve(num_sampled * d);
        out.weights.reserve(num_sampled);

        while (!stack.empty()) {
            const std::uint32_t cur = stack.back();
            stack.pop_back();
            if (nodes[cur].left != kInvalidIndex && nodes[cur].right != kInvalidIndex) {
                stack.push_back(nodes[cur].left);
                stack.push_back(nodes[cur].right);
            } else {
                const double* rep_pt = points + static_cast<std::size_t>(nodes[cur].rep_idx) * d;
                out.points.insert(out.points.end(), rep_pt, rep_pt + d);
                out.weights.push_back(nodes[cur].size);
                out.count += 1;
            }
        }

        return out;
    }

    static WeightedPointSet concat_point_sets(
        const WeightedPointSet& a,
        const WeightedPointSet& b) {
        WeightedPointSet out;
        out.count = a.count + b.count;
        out.points.reserve(a.points.size() + b.points.size());
        out.points.insert(out.points.end(), a.points.begin(), a.points.end());
        out.points.insert(out.points.end(), b.points.begin(), b.points.end());
        out.weights.reserve(a.weights.size() + b.weights.size());
        out.weights.insert(out.weights.end(), a.weights.begin(), a.weights.end());
        out.weights.insert(out.weights.end(), b.weights.begin(), b.weights.end());
        return out;
    }

    template <IRng Rng>
    void insert_unlocked(WeightedPointSet current, Rng& rng) {
        std::size_t level = 0;
        for (;;) {
            if (level >= max_levels_) {
                auto& top = levels_.back();
                if (!top.has_value()) {
                    top = std::move(current);
                    return;
                }
                WeightedPointSet merged = concat_point_sets(*top, current);
                top = coreset_unlocked(
                    merged.points.data(), merged.weights.data(), merged.count, rng);
                return;
            }
            if (!levels_[level].has_value()) {
                levels_[level] = std::move(current);
                return;
            }
            WeightedPointSet merged = concat_point_sets(*levels_[level], current);
            levels_[level].reset();
            current = coreset_unlocked(
                merged.points.data(), merged.weights.data(), merged.count, rng);
            ++level;
        }
    }

    [[nodiscard]] WeightedPointSet union_unlocked() const {
        const std::size_t d = dim_;
        std::size_t total_count = num_buffered_;
        for (const auto& lvl : levels_) {
            if (lvl.has_value()) {
                total_count += lvl->count;
            }
        }
        WeightedPointSet out;
        out.count = total_count;
        out.points.reserve(total_count * d);
        out.weights.reserve(total_count);
        if (num_buffered_ > 0) {
            out.points.insert(
                out.points.end(), buffer_.data(), buffer_.data() + num_buffered_ * d);
            out.weights.insert(out.weights.end(), num_buffered_, 1.0);
        }
        for (const auto& lvl : levels_) {
            if (lvl.has_value()) {
                out.points.insert(out.points.end(), lvl->points.begin(), lvl->points.end());
                out.weights.insert(out.weights.end(), lvl->weights.begin(), lvl->weights.end());
            }
        }
        return out;
    }

    [[nodiscard]] double weighted_cost_unlocked(
        const double* points,
        const double* weights,
        const double* sq_norms,
        std::size_t n,
        const double* centers,
        std::size_t k,
        double* gram,
        double* c_sq_norms) const noexcept {
        const std::size_t d = dim_;
        for (std::size_t c = 0; c < k; ++c) {
            const double* cp = centers + c * d;
            c_sq_norms[c] = dot_f64(cp, cp, d);
        }
        matmul_nt_f64(points, centers, gram, n, k, d);
        double total = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double xi_norm = sq_norms[i];
            const double* grow = gram + i * k;
            double best = std::numeric_limits<double>::infinity();
            for (std::size_t c = 0; c < k; ++c) {
                const double dist = std::max(xi_norm - 2.0 * grow[c] + c_sq_norms[c], 0.0);
                if (dist < best) {
                    best = dist;
                }
            }
            total += weights[i] * best;
        }
        return total;
    }

    template <IRng Rng>
    void kmeans_once_unlocked(
        const double* points,
        const double* weights,
        const double* sq_norms,
        const double* weighted_points,
        std::size_t n,
        std::size_t k,
        double* out_centers,
        double* min_dists,
        double* probs,
        double* gram,
        double* c_sq_norms,
        double* sums,
        double* counts,
        double* new_centers,
        Rng& rng) {
        const std::size_t d = dim_;

        // Initialize all k centers to points[0] and min_dists to +inf.
        for (std::size_t c = 0; c < k; ++c) {
            std::memcpy(out_centers + c * d, points, d * sizeof(double));
        }
        for (std::size_t i = 0; i < n; ++i) {
            min_dists[i] = std::numeric_limits<double>::infinity();
        }

        // k-means++ seeding.
        for (std::size_t j = 0; j < k; ++j) {
            if (j == 0) {
                std::size_t non_dummy = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    if (weights[i] > 0.0) {
                        ++non_dummy;
                    }
                }
                if (non_dummy == 0) {
                    const double inv_n = 1.0 / static_cast<double>(n);
                    for (std::size_t i = 0; i < n; ++i) {
                        probs[i] = inv_n;
                    }
                } else {
                    const double inv_nd = 1.0 / static_cast<double>(non_dummy);
                    for (std::size_t i = 0; i < n; ++i) {
                        probs[i] = (weights[i] > 0.0) ? inv_nd : 0.0;
                    }
                }
            } else {
                double total = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    const double p = weights[i] * min_dists[i];
                    probs[i] = p;
                    total += p;
                }
                if (!std::isfinite(total) || total <= 0.0) {
                    break;
                }
                const double inv_total = 1.0 / total;
                for (std::size_t i = 0; i < n; ++i) {
                    probs[i] *= inv_total;
                }
            }

            const std::size_t idx = rng.choice(std::span<const double>(probs, n));
            const double* picked = points + idx * d;
            std::memcpy(out_centers + j * d, picked, d * sizeof(double));

            for (std::size_t i = 0; i < n; ++i) {
                const double dsq = std::max(l2_sq_f64(points + i * d, picked, d), 0.0);
                if (dsq < min_dists[i]) {
                    min_dists[i] = dsq;
                }
            }
        }

        // Lloyd iterations.
        for (std::size_t iter = 0; iter < num_iterations_; ++iter) {
            for (std::size_t c = 0; c < k; ++c) {
                const double* cp = out_centers + c * d;
                c_sq_norms[c] = dot_f64(cp, cp, d);
            }
            matmul_nt_f64(points, out_centers, gram, n, k, d);

            std::memset(sums, 0, k * d * sizeof(double));
            std::memset(counts, 0, k * sizeof(double));

            for (std::size_t i = 0; i < n; ++i) {
                const double xi_norm = sq_norms[i];
                const double* grow = gram + i * k;
                std::size_t best_c = 0;
                double best_d = std::max(xi_norm - 2.0 * grow[0] + c_sq_norms[0], 0.0);
                for (std::size_t c = 1; c < k; ++c) {
                    const double dist = std::max(xi_norm - 2.0 * grow[c] + c_sq_norms[c], 0.0);
                    if (dist < best_d) {
                        best_d = dist;
                        best_c = c;
                    }
                }
                const double* wp = weighted_points + i * d;
                double* sc = sums + best_c * d;
                for (std::size_t f = 0; f < d; ++f) {
                    sc[f] += wp[f];
                }
                counts[best_c] += weights[i];
            }

            bool unchanged = true;
            for (std::size_t c = 0; c < k; ++c) {
                double* nc = new_centers + c * d;
                const double* oc = out_centers + c * d;
                if (counts[c] > 0.0) {
                    const double inv_cnt = 1.0 / counts[c];
                    const double* sc = sums + c * d;
                    for (std::size_t f = 0; f < d; ++f) {
                        nc[f] = sc[f] * inv_cnt;
                        if (nc[f] != oc[f]) {
                            unchanged = false;
                        }
                    }
                } else {
                    std::memcpy(nc, oc, d * sizeof(double));
                }
            }
            if (unchanged) {
                break;
            }
            std::memcpy(out_centers, new_centers, k * d * sizeof(double));
        }
    }

    template <IRng Rng>
    void kmeans_unlocked(
        const double* points,
        const double* weights,
        std::size_t n,
        Rng& rng) {
        if (n == 0) {
            num_centers_ = 0;
            return;
        }
        const std::size_t d = dim_;
        const std::size_t k = std::min(num_clusters_, n);

        ScratchArena::ScopedMark mark(scratch_);
        double* sq_norms = scratch_.allocate<double>(n);
        double* min_dists = scratch_.allocate<double>(n);
        double* probs = scratch_.allocate<double>(n);
        double* weighted_points = scratch_.allocate<double>(n * d);
        double* gram = scratch_.allocate<double>(n * k);
        double* c_sq_norms = scratch_.allocate<double>(k);
        double* sums = scratch_.allocate<double>(k * d);
        double* counts = scratch_.allocate<double>(k);
        double* cur_centers = scratch_.allocate<double>(k * d);
        double* new_centers = scratch_.allocate<double>(k * d);
        double* best_centers = scratch_.allocate<double>(k * d);

        for (std::size_t i = 0; i < n; ++i) {
            const double* pi = points + i * d;
            sq_norms[i] = dot_f64(pi, pi, d);
            const double wi = weights[i];
            double* wpi = weighted_points + i * d;
            for (std::size_t f = 0; f < d; ++f) {
                wpi[f] = pi[f] * wi;
            }
        }

        // Run weighted k-means++ + Lloyd 5 times independently, keeping strictly lowest cost.
        kmeans_once_unlocked(
            points, weights, sq_norms, weighted_points, n, k,
            best_centers, min_dists, probs, gram, c_sq_norms, sums, counts, new_centers, rng);
        double best_cost = weighted_cost_unlocked(
            points, weights, sq_norms, n, best_centers, k, gram, c_sq_norms);

        for (int run = 0; run < 4; ++run) {
            kmeans_once_unlocked(
                points, weights, sq_norms, weighted_points, n, k,
                cur_centers, min_dists, probs, gram, c_sq_norms, sums, counts, new_centers, rng);
            const double cost = weighted_cost_unlocked(
                points, weights, sq_norms, n, cur_centers, k, gram, c_sq_norms);
            if (cost < best_cost) {
                best_cost = cost;
                std::memcpy(best_centers, cur_centers, k * d * sizeof(double));
            }
        }

        std::memcpy(centers_.data(), best_centers, k * d * sizeof(double));
        num_centers_ = k;
    }

    template <IRng Rng>
    void fit_partial_with_rng_unlocked(std::span<const double> x, Rng& rng) {
        validate_no_nan_span(x);
        if (x.empty()) {
            throw SadException(SadError::InvalidArgument, "StreamKMPlusPlus input vector cannot be empty");
        }
        if (dim_ != 0 && x.size() != dim_) {
            throw SadException(
                SadError::DimensionMismatch,
                "StreamKMPlusPlus expected " + std::to_string(dim_) +
                    " features, got " + std::to_string(x.size()));
        }
        // Match upstream pysad==0.9.0 L424-426: silently skip Inf inputs.
        if (!is_all_finite(x)) {
            return;
        }
        if (dim_ == 0) {
            init_dim_unlocked(x.size());
        }

        std::memcpy(buffer_.data() + num_buffered_ * dim_, x.data(), dim_ * sizeof(double));
        num_buffered_ += 1;

        if (num_buffered_ == coreset_size_) {
            std::vector<double> ones(coreset_size_, 1.0);
            auto cs = coreset_unlocked(buffer_.data(), ones.data(), coreset_size_, rng);
            insert_unlocked(std::move(cs), rng);
            num_buffered_ = 0;
        }

        auto uni = union_unlocked();
        auto final_cs = coreset_unlocked(uni.points.data(), uni.weights.data(), uni.count, rng);
        kmeans_unlocked(final_cs.points.data(), final_cs.weights.data(), final_cs.count, rng);
    }

    [[nodiscard]] double score_partial_unlocked(const double* x) const noexcept {
        if (num_centers_ == 0) {
            return 0.0;
        }
        double min_sq = std::numeric_limits<double>::infinity();
        for (std::size_t c = 0; c < num_centers_; ++c) {
            const double dsq = l2_sq_f64(centers_.data() + c * dim_, x, dim_);
            if (dsq < min_sq) {
                min_sq = dsq;
            }
        }
        return std::sqrt(std::max(0.0, min_sq));
    }

    template <IRng Rng>
    [[nodiscard]] double fit_score_partial_with_rng_unlocked(std::span<const double> x, Rng& rng) {
        validate_no_nan_span(x);
        if (x.empty()) {
            throw SadException(SadError::InvalidArgument, "StreamKMPlusPlus input vector cannot be empty");
        }
        if (dim_ != 0 && x.size() != dim_) {
            throw SadException(
                SadError::DimensionMismatch,
                "StreamKMPlusPlus expected " + std::to_string(dim_) +
                    " features, got " + std::to_string(x.size()));
        }
        const double score = score_partial_unlocked(x.data());
        fit_partial_with_rng_unlocked(x, rng);
        return score;
    }

    void commit_from_unlocked(StreamKMPlusPlus&& other) noexcept {
        num_clusters_ = other.num_clusters_;
        coreset_size_ = other.coreset_size_;
        num_iterations_ = other.num_iterations_;
        n_max_ = other.n_max_;
        seed_ = other.seed_;
        max_bytes_ = other.max_bytes_;
        max_levels_ = other.max_levels_;
        dim_ = other.dim_;
        num_buffered_ = other.num_buffered_;
        num_centers_ = other.num_centers_;
        levels_ = std::move(other.levels_);
        buffer_ = std::move(other.buffer_);
        centers_ = std::move(other.centers_);
        rng_ = other.rng_;
        scratch_ = std::move(other.scratch_);
    }

    std::size_t num_clusters_;
    std::size_t coreset_size_;
    std::size_t num_iterations_;
    std::size_t n_max_;
    std::uint64_t seed_;
    std::size_t max_bytes_;
    std::size_t max_levels_;

    std::size_t dim_ = 0;
    std::size_t num_buffered_ = 0;
    std::size_t num_centers_ = 0;

    std::vector<std::optional<WeightedPointSet>> levels_;
    AlignedBuffer<double> buffer_;
    AlignedBuffer<double> centers_;
    Pcg64Rng rng_;
    mutable ScratchArena scratch_;
    mutable BusyFlag busy_;
};

}  // namespace sad::models
