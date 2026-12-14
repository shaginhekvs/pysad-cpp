#pragma once

#include <sad/allocators.hpp>
#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/rng.hpp>
#include <sad/serialization.hpp>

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

class HalfSpaceTrees {
public:
    static constexpr std::uint32_t kModelTag = 0x48535431u;  // 'HST1'
    static constexpr std::uint32_t kSchemaVersion = 1u;

    HalfSpaceTrees(
        std::span<const double> feature_mins,
        std::span<const double> feature_maxes,
        std::size_t window_size = 250,
        std::size_t num_trees = 25,
        std::size_t max_depth = 15,
        bool random_work_space = true,
        std::uint64_t seed = 0,
        std::size_t max_bytes = kDefaultMaxBytes)
        : window_size_(window_size),
          num_trees_(num_trees),
          max_depth_(max_depth),
          random_work_space_(random_work_space),
          seed_(seed),
          max_bytes_(max_bytes),
          feature_mins_(max_bytes),
          feature_maxes_(max_bytes),
          split_atts_(max_bytes),
          split_values_(max_bytes),
          l_mass_(max_bytes),
          r_mass_(max_bytes),
          depth_weights_(max_bytes),
          scratch_(initial_scratch_bytes(max_depth, num_trees, feature_mins.size(), max_bytes), max_bytes) {
        validate_params(feature_mins, feature_maxes, window_size_, num_trees_, max_depth_);
        num_dimensions_ = feature_mins.size();
        allocate_arrays_unlocked(feature_mins, feature_maxes);

        Pcg64Rng rng(seed_);
        init_with_rng_unlocked(rng);
    }

    // Rebuilds all trees using an injected IRng (e.g., ReplayRng for Tier-2 structural proofs)
    // and resets masses & step counter.
    template <IRng Rng>
    void init_with_rng(Rng& rng) {
        BusyGuard guard(busy_);
        init_with_rng_unlocked(rng);
    }

    // Direct split-array injection for Tier-2 structural parity proofs.
    // split_atts and split_values must have shape (num_trees * (2^max_depth - 1)) in heap order.
    void set_tree_params_for_replay(
        std::span<const std::uint32_t> split_atts,
        std::span<const double> split_values) {
        BusyGuard guard(busy_);
        const std::size_t expected = num_trees_ * num_splits_;
        if (split_atts.size() != expected || split_values.size() != expected) {
            throw SadException(
                SadError::DimensionMismatch,
                "HalfSpaceTrees set_tree_params_for_replay array size mismatch");
        }
        for (std::uint32_t att : split_atts) {
            if (static_cast<std::size_t>(att) >= num_dimensions_) {
                throw SadException(
                    SadError::InvalidArgument,
                    "HalfSpaceTrees split attribute index out of bounds");
            }
        }
        validate_finite_span(split_values);

        std::memcpy(split_atts_.data(), split_atts.data(), expected * sizeof(std::uint32_t));
        std::memcpy(split_values_.data(), split_values.data(), expected * sizeof(double));
        reset_masses_unlocked();
    }

    void fit_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        validate_input_unlocked(x);

        const double* xp = x.data();
        const std::uint32_t* all_atts = split_atts_.data();
        const double* all_vals = split_values_.data();
        std::uint32_t* all_l = l_mass_.data();

        for (std::size_t t = 0; t < num_trees_; ++t) {
            const std::uint32_t* atts = all_atts + t * num_splits_;
            const double* vals = all_vals + t * num_splits_;
            std::uint32_t* lm = all_l + t * num_nodes_;

            std::size_t u = 1;
            lm[0] += 1u;
            for (std::size_t k = 0; k < max_depth_; ++k) {
                const std::size_t sidx = u - 1;
                const std::size_t goes_right = (xp[atts[sidx]] > vals[sidx]) ? 1ULL : 0ULL;
                u = (u << 1u) + goes_right;
                lm[u - 1] += 1u;
            }
        }
        advance_step_unlocked();
    }

    [[nodiscard]] double score_partial(std::span<const double> x) const {
        BusyGuard guard(busy_);
        validate_input_unlocked(x);
        return score_partial_unlocked(x.data());
    }

    // Fused single-pass route: scores against current reference profile and updates l_mass_
    // along the exact same Eytzinger path (zero redundant tree traversals, zero heap allocs).
    [[nodiscard]] double fit_score_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        validate_input_unlocked(x);
        return fit_score_single_unlocked(x.data(), nullptr);
    }

    void fit_score_batch(
        const double* X,
        std::size_t n,
        std::size_t d,
        double* out_scores,
        ThreadPool* pool = nullptr) {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (X == nullptr || out_scores == nullptr) {
            throw SadException(SadError::InvalidArgument, "HalfSpaceTrees fit_score_batch null pointer");
        }
        if (d != num_dimensions_) {
            throw SadException(SadError::DimensionMismatch, "HalfSpaceTrees batch dimension mismatch");
        }
        std::size_t total_elems = 0;
        if (!checked_mul(n, d, total_elems)) {
            throw SadException(SadError::Overflow, "HalfSpaceTrees batch size overflow");
        }
        validate_no_nan_span(std::span<const double>(X, total_elems));

        ThreadPool* active_pool = (pool != nullptr && num_trees_ >= 64) ? pool : nullptr;
        for (std::size_t i = 0; i < n; ++i) {
            out_scores[i] = fit_score_single_unlocked(X + i * d, active_pool);
        }
    }

    void score_batch(
        const double* X,
        std::size_t n,
        std::size_t d,
        double* out_scores,
        ThreadPool* pool = nullptr) const {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (X == nullptr || out_scores == nullptr) {
            throw SadException(SadError::InvalidArgument, "HalfSpaceTrees score_batch null pointer");
        }
        if (d != num_dimensions_) {
            throw SadException(SadError::DimensionMismatch, "HalfSpaceTrees batch dimension mismatch");
        }
        std::size_t total_elems = 0;
        if (!checked_mul(n, d, total_elems)) {
            throw SadException(SadError::Overflow, "HalfSpaceTrees batch size overflow");
        }
        validate_no_nan_span(std::span<const double>(X, total_elems));

        if (pool != nullptr && (n >= 16 || num_trees_ >= 64)) {
            if (n >= 16) {
                pool->parallel_for(0, n, 8, [&](std::size_t i) {
                    out_scores[i] = score_partial_unlocked(X + i * d);
                });
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    out_scores[i] = score_partial_parallel_trees_unlocked(X + i * d, *pool);
                }
            }
            return;
        }

        for (std::size_t i = 0; i < n; ++i) {
            out_scores[i] = score_partial_unlocked(X + i * d);
        }
    }

    // Exact upstream rarity attribution:
    // Each tree blames the split feature of its rarest internal node (shallowest argmin(mass))
    // with weight 2^depth / (mass + 1.0), normalized across features to sum to 1.
    void explain_partial(std::span<const double> x, std::span<double> out_imp) const {
        BusyGuard guard(busy_);
        validate_input_unlocked(x);
        if (out_imp.size() != num_dimensions_) {
            throw SadException(SadError::DimensionMismatch, "HalfSpaceTrees explain output size mismatch");
        }
        std::fill(out_imp.begin(), out_imp.end(), 0.0);
        if (step_ == 0) {
            return;
        }

        const double* xp = x.data();
        const std::uint32_t* all_atts = split_atts_.data();
        const double* all_vals = split_values_.data();
        const std::uint32_t* all_ref = is_first_window_ ? l_mass_.data() : r_mass_.data();
        const double* dw = depth_weights_.data();

        for (std::size_t t = 0; t < num_trees_; ++t) {
            const std::uint32_t* atts = all_atts + t * num_splits_;
            const double* vals = all_vals + t * num_splits_;
            const std::uint32_t* ref = all_ref + t * num_nodes_;

            std::size_t u = 1;
            std::uint32_t best_mass = std::numeric_limits<std::uint32_t>::max();
            std::size_t best_depth = 0;
            std::uint32_t best_feat = 0;

            for (std::size_t k = 0; k < max_depth_; ++k) {
                const std::size_t node_idx = u - 1;
                const std::uint32_t m = ref[node_idx];
                const std::uint32_t feat = atts[node_idx];
                if (m < best_mass) {
                    best_mass = m;
                    best_depth = k;
                    best_feat = feat;
                }
                const std::size_t goes_right = (xp[feat] > vals[node_idx]) ? 1ULL : 0ULL;
                u = (u << 1u) + goes_right;
            }
            out_imp[best_feat] += dw[best_depth] / (static_cast<double>(best_mass) + 1.0);
        }

        double total = 0.0;
        for (double v : out_imp) {
            total += v;
        }
        if (total > 0.0) {
            for (double& v : out_imp) {
                v /= total;
            }
        }
    }

    // Exact TreeSHAP Algorithm 2 matching pysad/explainability/treeshap.py + half_space_trees.py.
    [[nodiscard]] double score_explain_partial(
        std::span<const double> x,
        std::span<double> out_shap) const {
        BusyGuard guard(busy_);
        validate_input_unlocked(x);
        if (out_shap.size() != num_dimensions_) {
            throw SadException(SadError::DimensionMismatch, "HalfSpaceTrees SHAP output size mismatch");
        }
        const double score = score_partial_unlocked(x.data());
        std::fill(out_shap.begin(), out_shap.end(), 0.0);
        if (step_ == 0) {
            return score;
        }

        const std::size_t path_cap = max_depth_ + 2;
        ScratchArena::ScopedMark mark(scratch_);

        // Current active path polynomial buffers.
        std::int32_t* feat_idx = scratch_.allocate<std::int32_t>(path_cap);
        double* zero_frac = scratch_.allocate<double>(path_cap);
        double* one_frac = scratch_.allocate<double>(path_cap);
        double* weight = scratch_.allocate<double>(path_cap);

        // Pre-allocated recursion save buffers: at tree depth d < max_depth_, save at most path_cap entries.
        const std::size_t save_total = max_depth_ * path_cap;
        std::int32_t* saved_feat = scratch_.allocate<std::int32_t>(save_total);
        double* saved_zero = scratch_.allocate<double>(save_total);
        double* saved_one = scratch_.allocate<double>(save_total);
        double* saved_weight = scratch_.allocate<double>(save_total);

        TreeShapWorkspace ws{
            x.data(),
            out_shap.data(),
            depth_weights_.data(),
            max_depth_,
            num_splits_,
            path_cap,
            feat_idx,
            zero_frac,
            one_frac,
            weight,
            saved_feat,
            saved_zero,
            saved_one,
            saved_weight};

        const std::uint32_t* all_atts = split_atts_.data();
        const double* all_vals = split_values_.data();
        const std::uint32_t* all_ref = is_first_window_ ? l_mass_.data() : r_mass_.data();

        for (std::size_t t = 0; t < num_trees_; ++t) {
            ws.atts = all_atts + t * num_splits_;
            ws.vals = all_vals + t * num_splits_;
            ws.ref_mass = all_ref + t * num_nodes_;

            ws.extend(0, 1.0, 1.0, -1);
            ws.recurse(0, 0, 0, 0.0);
        }

        const double inv_trees = 1.0 / static_cast<double>(num_trees_);
        for (double& v : out_shap) {
            v *= inv_trees;
        }
        return score;
    }

    [[nodiscard]] std::vector<std::uint8_t> save_snapshot() const {
        BusyGuard guard(busy_);
        SnapshotWriter writer(kSchemaVersion);
        writer.write_u32(kModelTag);
        writer.write_u64(static_cast<std::uint64_t>(window_size_));
        writer.write_u64(static_cast<std::uint64_t>(num_trees_));
        writer.write_u64(static_cast<std::uint64_t>(max_depth_));
        writer.write_bool(random_work_space_);
        writer.write_u64(seed_);
        writer.write_bool(is_first_window_);
        writer.write_u64(step_);
        writer.write_vector(feature_mins_.span());
        writer.write_vector(feature_maxes_.span());
        writer.write_vector(split_atts_.span());
        writer.write_vector(split_values_.span());
        writer.write_vector(l_mass_.span());
        writer.write_vector(r_mass_.span());
        return writer.finalize();
    }

    void load_snapshot(std::span<const std::uint8_t> blob) {
        BusyGuard guard(busy_);
        SnapshotReader reader(blob, kSchemaVersion, kSchemaVersion);
        if (reader.read_u32() != kModelTag) {
            throw SadException(SadError::SerializationCorrupt, "Snapshot model tag is not HalfSpaceTrees");
        }

        const std::uint64_t ws64 = reader.read_u64();
        const std::uint64_t nt64 = reader.read_u64();
        const std::uint64_t md64 = reader.read_u64();
        const bool rws = reader.read_bool();
        const std::uint64_t seed = reader.read_u64();
        const bool first_win = reader.read_bool();
        const std::uint64_t step = reader.read_u64();

        if (md64 > kMaxTreeDepth) {
            throw SadException(SadError::TreeDepthExceeded, "HalfSpaceTrees snapshot max_depth exceeds limit");
        }
        if (ws64 == 0 || nt64 == 0 || md64 == 0) {
            throw SadException(SadError::SerializationCorrupt, "HalfSpaceTrees snapshot has zero parameter");
        }

        const auto mins = reader.read_vector<double>(1ULL << 20);
        const auto maxes = reader.read_vector<double>(1ULL << 20);
        const std::size_t ws = static_cast<std::size_t>(ws64);
        const std::size_t nt = static_cast<std::size_t>(nt64);
        const std::size_t md = static_cast<std::size_t>(md64);
        validate_params(mins, maxes, ws, nt, md);

        const std::size_t num_splits = (1ULL << md) - 1ULL;
        const std::size_t num_nodes = (1ULL << (md + 1ULL)) - 1ULL;
        std::size_t expected_splits = 0;
        std::size_t expected_nodes = 0;
        if (!checked_mul(nt, num_splits, expected_splits) ||
            !checked_mul(nt, num_nodes, expected_nodes)) {
            throw SadException(SadError::Overflow, "HalfSpaceTrees snapshot size overflow");
        }

        // Enforce byte budget before reading massive arrays.
        check_memory_budget(expected_splits, expected_nodes, max_bytes_);

        const auto sa = reader.read_vector<std::uint32_t>(expected_splits);
        const auto sv = reader.read_vector<double>(expected_splits);
        const auto lm = reader.read_vector<std::uint32_t>(expected_nodes);
        const auto rm = reader.read_vector<std::uint32_t>(expected_nodes);
        if (sa.size() != expected_splits || sv.size() != expected_splits ||
            lm.size() != expected_nodes || rm.size() != expected_nodes) {
            throw SadException(SadError::SerializationCorrupt, "HalfSpaceTrees snapshot array length mismatch");
        }
        for (std::uint32_t att : sa) {
            if (static_cast<std::size_t>(att) >= mins.size()) {
                throw SadException(SadError::SerializationCorrupt, "HalfSpaceTrees snapshot split_att OOB");
            }
        }
        validate_finite_span(sv);
        reader.verify_exhausted();

        HalfSpaceTrees tmp(mins, maxes, ws, nt, md, rws, seed, max_bytes_);
        std::memcpy(tmp.split_atts_.data(), sa.data(), expected_splits * sizeof(std::uint32_t));
        std::memcpy(tmp.split_values_.data(), sv.data(), expected_splits * sizeof(double));
        std::memcpy(tmp.l_mass_.data(), lm.data(), expected_nodes * sizeof(std::uint32_t));
        std::memcpy(tmp.r_mass_.data(), rm.data(), expected_nodes * sizeof(std::uint32_t));
        tmp.is_first_window_ = first_win;
        tmp.step_ = step;

        commit_from_unlocked(std::move(tmp));
    }

    [[nodiscard]] std::size_t window_size() const noexcept { return window_size_; }
    [[nodiscard]] std::size_t num_trees() const noexcept { return num_trees_; }
    [[nodiscard]] std::size_t max_depth() const noexcept { return max_depth_; }
    [[nodiscard]] std::size_t num_dimensions() const noexcept { return num_dimensions_; }
    [[nodiscard]] std::size_t num_splits_per_tree() const noexcept { return num_splits_; }
    [[nodiscard]] std::size_t num_nodes_per_tree() const noexcept { return num_nodes_; }
    [[nodiscard]] std::uint64_t step() const noexcept { return step_; }
    [[nodiscard]] bool is_first_window() const noexcept { return is_first_window_; }
    [[nodiscard]] std::span<const std::uint32_t> split_atts() const noexcept { return split_atts_.span(); }
    [[nodiscard]] std::span<const double> split_values() const noexcept { return split_values_.span(); }

private:
    struct TreeShapWorkspace {
        const double* x = nullptr;
        double* phi = nullptr;
        const double* depth_weights = nullptr;
        std::size_t max_depth = 0;
        std::size_t num_splits = 0;
        std::size_t path_cap = 0;

        std::int32_t* feature_index = nullptr;
        double* zero_fraction = nullptr;
        double* one_fraction = nullptr;
        double* weight = nullptr;

        std::int32_t* saved_feat = nullptr;
        double* saved_zero = nullptr;
        double* saved_one = nullptr;
        double* saved_weight = nullptr;

        const std::uint32_t* atts = nullptr;
        const double* vals = nullptr;
        const std::uint32_t* ref_mass = nullptr;

        void extend(
            std::size_t unique_depth,
            double zf,
            double of,
            std::int32_t feat) noexcept {
            feature_index[unique_depth] = feat;
            zero_fraction[unique_depth] = zf;
            one_fraction[unique_depth] = of;
            weight[unique_depth] = (unique_depth == 0) ? 1.0 : 0.0;

            const double denom = static_cast<double>(unique_depth + 1);
            for (std::size_t idx = unique_depth; idx > 0; --idx) {
                const std::size_t i = idx - 1;
                weight[i + 1] += of * weight[i] * static_cast<double>(i + 1) / denom;
                weight[i] = zf * weight[i] * static_cast<double>(unique_depth - i) / denom;
            }
        }

        void unwind(std::size_t unique_depth, std::size_t path_index) noexcept {
            const double of = one_fraction[path_index];
            const double zf = zero_fraction[path_index];
            const double ud_plus_1 = static_cast<double>(unique_depth + 1);

            if (of > 0.0) {
                double next_one = weight[unique_depth];
                for (std::size_t idx = unique_depth; idx > 0; --idx) {
                    const std::size_t i = idx - 1;
                    const double orig_w = weight[i];
                    const double unwound_w =
                        next_one * ud_plus_1 / (of * static_cast<double>(i + 1));
                    weight[i] = unwound_w;
                    next_one = orig_w -
                               unwound_w * zf * static_cast<double>(unique_depth - i) / ud_plus_1;
                }
            } else {
                for (std::size_t idx = unique_depth; idx > 0; --idx) {
                    const std::size_t i = idx - 1;
                    weight[i] =
                        weight[i] * ud_plus_1 / (zf * static_cast<double>(unique_depth - i));
                }
            }

            for (std::size_t i = path_index; i < unique_depth; ++i) {
                feature_index[i] = feature_index[i + 1];
                zero_fraction[i] = zero_fraction[i + 1];
                one_fraction[i] = one_fraction[i + 1];
            }
        }

        [[nodiscard]] double unwound_sum(
            std::size_t unique_depth, std::size_t path_index) const noexcept {
            const double of = one_fraction[path_index];
            const double zf = zero_fraction[path_index];
            const double ud_plus_1 = static_cast<double>(unique_depth + 1);
            double total = 0.0;

            if (of > 0.0) {
                double next_one = weight[unique_depth];
                for (std::size_t idx = unique_depth; idx > 0; --idx) {
                    const std::size_t i = idx - 1;
                    const double unwound_w =
                        next_one * ud_plus_1 / (of * static_cast<double>(i + 1));
                    total += unwound_w;
                    next_one = weight[i] -
                               unwound_w * zf * static_cast<double>(unique_depth - i) / ud_plus_1;
                }
                return total;
            }

            for (std::size_t idx = unique_depth; idx > 0; --idx) {
                const std::size_t i = idx - 1;
                total += weight[i] * ud_plus_1 / (zf * static_cast<double>(unique_depth - i));
            }
            return total;
        }

        [[nodiscard]] std::int32_t find_feature(
            std::int32_t split_index, std::size_t unique_depth) const noexcept {
            for (std::size_t k = 1; k <= unique_depth; ++k) {
                if (feature_index[k] == split_index) {
                    return static_cast<std::int32_t>(k);
                }
            }
            return -1;
        }

        void recurse(
            std::size_t node,
            std::size_t tree_depth,
            std::size_t unique_depth,
            double parent_val) noexcept {
            const double cur_val =
                parent_val - static_cast<double>(ref_mass[node]) * depth_weights[tree_depth];

            if (node >= num_splits) {
                for (std::size_t i = 1; i <= unique_depth; ++i) {
                    const double w = unwound_sum(unique_depth, i);
                    phi[feature_index[i]] += w * (one_fraction[i] - zero_fraction[i]) * cur_val;
                }
                return;
            }

            const std::int32_t split_index = static_cast<std::int32_t>(atts[node]);
            const double thresh = vals[node];
            const bool go_left = x[split_index] < thresh;
            const std::size_t left_child = 2 * node + 1;
            const std::size_t right_child = 2 * node + 2;
            const std::size_t hot_child = go_left ? left_child : right_child;
            const std::size_t cold_child = go_left ? right_child : left_child;

            double hot_zero = 0.5;
            double cold_zero = 0.5;
            double hot_one = 1.0;

            std::size_t incoming_depth = unique_depth;
            const std::int32_t incoming_index = find_feature(split_index, unique_depth);
            if (incoming_index >= 0) {
                const std::size_t idx = static_cast<std::size_t>(incoming_index);
                hot_zero *= zero_fraction[idx];
                hot_one *= one_fraction[idx];
                cold_zero *= zero_fraction[idx];
                unwind(unique_depth, idx);
                incoming_depth -= 1;
            }

            const bool visit_hot = (hot_zero > 0.0) || (hot_one > 0.0);
            const bool visit_cold = cold_zero > 0.0;
            const std::size_t next_depth = incoming_depth + 1;

            if (visit_hot && visit_cold) {
                const std::size_t off = tree_depth * path_cap;
                std::memcpy(saved_feat + off, feature_index, next_depth * sizeof(std::int32_t));
                std::memcpy(saved_zero + off, zero_fraction, next_depth * sizeof(double));
                std::memcpy(saved_one + off, one_fraction, next_depth * sizeof(double));
                std::memcpy(saved_weight + off, weight, next_depth * sizeof(double));

                extend(next_depth, hot_zero, hot_one, split_index);
                recurse(hot_child, tree_depth + 1, next_depth, cur_val);

                std::memcpy(feature_index, saved_feat + off, next_depth * sizeof(std::int32_t));
                std::memcpy(zero_fraction, saved_zero + off, next_depth * sizeof(double));
                std::memcpy(one_fraction, saved_one + off, next_depth * sizeof(double));
                std::memcpy(weight, saved_weight + off, next_depth * sizeof(double));

                extend(next_depth, cold_zero, 0.0, split_index);
                recurse(cold_child, tree_depth + 1, next_depth, cur_val);
            } else if (visit_hot) {
                extend(next_depth, hot_zero, hot_one, split_index);
                recurse(hot_child, tree_depth + 1, next_depth, cur_val);
            } else if (visit_cold) {
                extend(next_depth, cold_zero, 0.0, split_index);
                recurse(cold_child, tree_depth + 1, next_depth, cur_val);
            }
        }
    };

    static std::size_t initial_scratch_bytes(
        std::size_t max_depth,
        std::size_t num_trees,
        std::size_t num_dims,
        std::size_t max_bytes) {
        const std::size_t safe_d = std::min<std::size_t>(max_depth, 30ULL);
        const std::size_t path_cap = safe_d + 2;
        const std::size_t shap_bytes =
            (safe_d + 1) * path_cap * (sizeof(std::int32_t) + 3 * sizeof(double)) + 8 * kCacheLine;
        const std::size_t tree_bytes = num_trees * sizeof(double) + 2 * num_dims * sizeof(double);
        const std::size_t desired = std::max<std::size_t>(64ULL * 1024ULL, shap_bytes + tree_bytes + 4 * kCacheLine);
        return std::min(desired, max_bytes);
    }

    static void validate_params(
        std::span<const double> mins,
        std::span<const double> maxes,
        std::size_t window_size,
        std::size_t num_trees,
        std::size_t max_depth) {
        if (window_size == 0) {
            throw SadException(SadError::InvalidArgument, "HalfSpaceTrees window_size must be >= 1");
        }
        if (num_trees == 0) {
            throw SadException(SadError::InvalidArgument, "HalfSpaceTrees num_trees must be >= 1");
        }
        if (max_depth == 0) {
            throw SadException(SadError::InvalidArgument, "HalfSpaceTrees max_depth must be >= 1");
        }
        if (max_depth > kMaxTreeDepth) {
            throw SadException(
                SadError::TreeDepthExceeded,
                "HalfSpaceTrees max_depth exceeds hard limit kMaxTreeDepth (62)");
        }
        if (mins.empty() || mins.size() != maxes.size()) {
            throw SadException(
                SadError::InvalidArgument,
                "HalfSpaceTrees feature_mins and feature_maxes must be non-empty and equal length");
        }
        for (std::size_t j = 0; j < mins.size(); ++j) {
            if (!std::isfinite(mins[j]) || !std::isfinite(maxes[j])) {
                throw SadException(
                    SadError::NonFiniteInput,
                    "HalfSpaceTrees feature bounds must be finite");
            }
            if (mins[j] > maxes[j]) {
                throw SadException(
                    SadError::InvalidArgument,
                    "HalfSpaceTrees feature_mins[j] must be <= feature_maxes[j]");
            }
        }
    }

    static void check_memory_budget(
        std::size_t total_splits,
        std::size_t total_nodes,
        std::size_t max_bytes) {
        std::size_t b_atts = 0;
        std::size_t b_vals = 0;
        std::size_t b_mass = 0;
        if (!checked_mul(total_splits, sizeof(std::uint32_t), b_atts) ||
            !checked_mul(total_splits, sizeof(double), b_vals) ||
            !checked_mul(total_nodes, 2 * sizeof(std::uint32_t), b_mass)) {
            throw SadException(SadError::Overflow, "HalfSpaceTrees allocation size overflow");
        }
        std::size_t total_bytes = 0;
        if (!checked_add(b_atts, b_vals, total_bytes) ||
            !checked_add(total_bytes, b_mass, total_bytes)) {
            throw SadException(SadError::Overflow, "HalfSpaceTrees total bytes overflow");
        }
        if (total_bytes > max_bytes) {
            throw SadException(
                SadError::OutOfMemory,
                "HalfSpaceTrees allocation exceeds max_bytes ceiling");
        }
    }

    void allocate_arrays_unlocked(
        std::span<const double> mins,
        std::span<const double> maxes) {
        num_splits_ = (1ULL << max_depth_) - 1ULL;
        num_nodes_ = (1ULL << (max_depth_ + 1ULL)) - 1ULL;

        std::size_t total_splits = 0;
        std::size_t total_nodes = 0;
        if (!checked_mul(num_trees_, num_splits_, total_splits) ||
            !checked_mul(num_trees_, num_nodes_, total_nodes)) {
            throw SadException(SadError::Overflow, "HalfSpaceTrees tree array count overflow");
        }
        check_memory_budget(total_splits, total_nodes, max_bytes_);

        feature_mins_.resize(num_dimensions_);
        feature_maxes_.resize(num_dimensions_);
        std::memcpy(feature_mins_.data(), mins.data(), num_dimensions_ * sizeof(double));
        std::memcpy(feature_maxes_.data(), maxes.data(), num_dimensions_ * sizeof(double));

        split_atts_.resize(total_splits);
        split_values_.resize(total_splits);
        l_mass_.resize(total_nodes);
        r_mass_.resize(total_nodes);
        depth_weights_.resize(max_depth_ + 1);
        for (std::size_t k = 0; k <= max_depth_; ++k) {
            depth_weights_[k] = static_cast<double>(1ULL << k);
        }
    }

    void reset_masses_unlocked() noexcept {
        if (l_mass_.size() > 0) {
            std::memset(l_mass_.data(), 0, l_mass_.size() * sizeof(std::uint32_t));
        }
        if (r_mass_.size() > 0) {
            std::memset(r_mass_.data(), 0, r_mass_.size() * sizeof(std::uint32_t));
        }
        is_first_window_ = true;
        step_ = 0;
    }

    // Builds all trees using exact upstream depth-first RNG draw order mapped to Eytzinger heap order.
    template <IRng Rng>
    void init_with_rng_unlocked(Rng& rng) {
        std::vector<double> ws_min(num_dimensions_);
        std::vector<double> ws_max(num_dimensions_);
        std::vector<std::uint32_t> df_atts(num_splits_);

        for (std::size_t t = 0; t < num_trees_; ++t) {
            if (random_work_space_) {
                for (std::size_t j = 0; j < num_dimensions_; ++j) {
                    const double lo = feature_mins_[j];
                    const double hi = feature_maxes_[j];
                    const double s = rng.uniform(lo, hi);
                    const double hw = 2.0 * std::max(s - lo, hi - s);
                    ws_min[j] = s - hw;
                    ws_max[j] = s + hw;
                }
            } else {
                std::memcpy(ws_min.data(), feature_mins_.data(), num_dimensions_ * sizeof(double));
                std::memcpy(ws_max.data(), feature_maxes_.data(), num_dimensions_ * sizeof(double));
            }

            // Draw split attributes in depth-first pre-order (exact match to upstream _build_tree).
            for (std::size_t i = 0; i < num_splits_; ++i) {
                df_atts[i] = static_cast<std::uint32_t>(
                    rng.randint(static_cast<std::int64_t>(num_dimensions_)));
            }

            std::uint32_t* atts_out = split_atts_.data() + t * num_splits_;
            double* vals_out = split_values_.data() + t * num_splits_;

            // Populate Eytzinger heap order via DFS traversal while halving [ws_min[q], ws_max[q]].
            std::size_t df_cursor = 0;
            populate_tree_dfs(0, 0, df_cursor, df_atts.data(), ws_min.data(), ws_max.data(), atts_out, vals_out);
        }

        reset_masses_unlocked();
    }

    void populate_tree_dfs(
        std::size_t heap_idx,
        std::size_t depth,
        std::size_t& df_cursor,
        const std::uint32_t* df_atts,
        double* cur_min,
        double* cur_max,
        std::uint32_t* atts_out,
        double* vals_out) const noexcept {
        const std::uint32_t q = df_atts[df_cursor++];
        const double lo = cur_min[q];
        const double hi = cur_max[q];
        const double mid = (hi + lo) / 2.0;

        atts_out[heap_idx] = q;
        vals_out[heap_idx] = mid;

        if (depth + 1 < max_depth_) {
            cur_max[q] = mid;
            populate_tree_dfs(
                2 * heap_idx + 1, depth + 1, df_cursor, df_atts, cur_min, cur_max, atts_out, vals_out);
            cur_max[q] = hi;

            cur_min[q] = mid;
            populate_tree_dfs(
                2 * heap_idx + 2, depth + 1, df_cursor, df_atts, cur_min, cur_max, atts_out, vals_out);
            cur_min[q] = lo;
        }
    }

    void validate_input_unlocked(std::span<const double> x) const {
        validate_no_nan_span(x);
        if (x.size() != num_dimensions_) {
            throw SadException(
                SadError::DimensionMismatch,
                "HalfSpaceTrees expected " + std::to_string(num_dimensions_) +
                    " features, got " + std::to_string(x.size()));
        }
    }

    void advance_step_unlocked() noexcept {
        step_ += 1;
        if (step_ % window_size_ == 0) {
            std::swap(r_mass_, l_mass_);
            std::memset(l_mass_.data(), 0, l_mass_.size() * sizeof(std::uint32_t));
            is_first_window_ = false;
        }
    }

    [[nodiscard]] double score_tree_unlocked(const double* xp, std::size_t t) const noexcept {
        const std::uint32_t* atts = split_atts_.data() + t * num_splits_;
        const double* vals = split_values_.data() + t * num_splits_;
        const std::uint32_t* ref = (is_first_window_ ? l_mass_.data() : r_mass_.data()) + t * num_nodes_;
        const double* dw = depth_weights_.data();

        std::size_t u = 1;
        double s = static_cast<double>(ref[0]);
        for (std::size_t k = 0; k < max_depth_; ++k) {
            const std::size_t sidx = u - 1;
            const std::size_t goes_right = (xp[atts[sidx]] > vals[sidx]) ? 1ULL : 0ULL;
            u = (u << 1u) + goes_right;
            s += static_cast<double>(ref[u - 1]) * dw[k + 1];
        }
        return s;
    }

    [[nodiscard]] double score_partial_unlocked(const double* xp) const noexcept {
        double total_s = 0.0;
        for (std::size_t t = 0; t < num_trees_; ++t) {
            total_s += score_tree_unlocked(xp, t);
        }
        if (is_first_window_ && step_ > 0) {
            total_s *= static_cast<double>(window_size_) / static_cast<double>(step_);
        }
        return 0.0 - total_s;
    }

    [[nodiscard]] double score_partial_parallel_trees_unlocked(
        const double* xp, ThreadPool& pool) const {
        ScratchArena::ScopedMark mark(scratch_);
        double* partial = scratch_.allocate<double>(num_trees_);
        pool.parallel_for(0, num_trees_, 8, [&](std::size_t t) {
            partial[t] = score_tree_unlocked(xp, t);
        });
        double total_s = 0.0;
        for (std::size_t t = 0; t < num_trees_; ++t) {
            total_s += partial[t];
        }
        if (is_first_window_ && step_ > 0) {
            total_s *= static_cast<double>(window_size_) / static_cast<double>(step_);
        }
        return 0.0 - total_s;
    }

    [[nodiscard]] double fit_score_single_unlocked(const double* xp, ThreadPool* pool) {
        const std::uint32_t* all_atts = split_atts_.data();
        const double* all_vals = split_values_.data();
        std::uint32_t* all_l = l_mass_.data();
        const std::uint32_t* all_ref = is_first_window_ ? l_mass_.data() : r_mass_.data();
        const double* dw = depth_weights_.data();

        double total_s = 0.0;
        if (pool != nullptr && num_trees_ >= 64) {
            ScratchArena::ScopedMark mark(scratch_);
            double* partial = scratch_.allocate<double>(num_trees_);
            pool->parallel_for(0, num_trees_, 8, [&](std::size_t t) {
                const std::uint32_t* atts = all_atts + t * num_splits_;
                const double* vals = all_vals + t * num_splits_;
                std::uint32_t* lm = all_l + t * num_nodes_;
                const std::uint32_t* ref = all_ref + t * num_nodes_;

                std::size_t u = 1;
                double s = static_cast<double>(ref[0]);
                lm[0] += 1u;
                for (std::size_t k = 0; k < max_depth_; ++k) {
                    const std::size_t sidx = u - 1;
                    const std::size_t goes_right = (xp[atts[sidx]] > vals[sidx]) ? 1ULL : 0ULL;
                    u = (u << 1u) + goes_right;
                    const std::size_t nidx = u - 1;
                    s += static_cast<double>(ref[nidx]) * dw[k + 1];
                    lm[nidx] += 1u;
                }
                partial[t] = s;
            });
            for (std::size_t t = 0; t < num_trees_; ++t) {
                total_s += partial[t];
            }
        } else {
            for (std::size_t t = 0; t < num_trees_; ++t) {
                const std::uint32_t* atts = all_atts + t * num_splits_;
                const double* vals = all_vals + t * num_splits_;
                std::uint32_t* lm = all_l + t * num_nodes_;
                const std::uint32_t* ref = all_ref + t * num_nodes_;

                std::size_t u = 1;
                double s = static_cast<double>(ref[0]);
                lm[0] += 1u;
                for (std::size_t k = 0; k < max_depth_; ++k) {
                    const std::size_t sidx = u - 1;
                    const std::size_t goes_right = (xp[atts[sidx]] > vals[sidx]) ? 1ULL : 0ULL;
                    u = (u << 1u) + goes_right;
                    const std::size_t nidx = u - 1;
                    s += static_cast<double>(ref[nidx]) * dw[k + 1];
                    lm[nidx] += 1u;
                }
                total_s += s;
            }
        }

        if (is_first_window_ && step_ > 0) {
            total_s *= static_cast<double>(window_size_) / static_cast<double>(step_);
        }
        advance_step_unlocked();
        return 0.0 - total_s;
    }

    void commit_from_unlocked(HalfSpaceTrees&& other) noexcept {
        window_size_ = other.window_size_;
        num_trees_ = other.num_trees_;
        max_depth_ = other.max_depth_;
        num_dimensions_ = other.num_dimensions_;
        num_splits_ = other.num_splits_;
        num_nodes_ = other.num_nodes_;
        random_work_space_ = other.random_work_space_;
        seed_ = other.seed_;
        is_first_window_ = other.is_first_window_;
        step_ = other.step_;
        max_bytes_ = other.max_bytes_;
        feature_mins_ = std::move(other.feature_mins_);
        feature_maxes_ = std::move(other.feature_maxes_);
        split_atts_ = std::move(other.split_atts_);
        split_values_ = std::move(other.split_values_);
        l_mass_ = std::move(other.l_mass_);
        r_mass_ = std::move(other.r_mass_);
        depth_weights_ = std::move(other.depth_weights_);
        scratch_ = std::move(other.scratch_);
    }

    std::size_t window_size_;
    std::size_t num_trees_;
    std::size_t max_depth_;
    std::size_t num_dimensions_ = 0;
    std::size_t num_splits_ = 0;
    std::size_t num_nodes_ = 0;
    bool random_work_space_;
    std::uint64_t seed_;
    bool is_first_window_ = true;
    std::uint64_t step_ = 0;
    std::size_t max_bytes_;

    AlignedBuffer<double> feature_mins_;
    AlignedBuffer<double> feature_maxes_;
    AlignedBuffer<std::uint32_t> split_atts_;
    AlignedBuffer<double> split_values_;
    AlignedBuffer<std::uint32_t> l_mass_;
    AlignedBuffer<std::uint32_t> r_mass_;
    AlignedBuffer<double> depth_weights_;

    mutable ScratchArena scratch_;
    mutable BusyFlag busy_;
};

}  // namespace sad::models
