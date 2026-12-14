#pragma once

#include <sad/allocators.hpp>
#include <sad/config.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace sad::detail {

// Flat packed binary tree view for Lundberg et al. (2020) TreeSHAP Algorithm 2.
// Routing matches upstream pysad/explainability/treeshap.py:
//   x[feature] < threshold  -> left
//   x[feature] >= threshold -> right
// Leaf nodes are marked with features[node] < 0.
struct PackedBinaryTreeView {
    const std::int32_t* features = nullptr;
    const double* thresholds = nullptr;
    const std::int32_t* left = nullptr;
    const std::int32_t* right = nullptr;
    const double* values = nullptr;
    const double* left_fractions = nullptr;  // nullptr defaults to 0.5 at every split
    std::size_t num_nodes = 0;
};

struct TreeShapRunner {
    const double* x = nullptr;
    const PackedBinaryTreeView* tree = nullptr;
    double* phi = nullptr;
    std::size_t path_cap = 0;

    std::int32_t* feature_index = nullptr;
    double* zero_fraction = nullptr;
    double* one_fraction = nullptr;
    double* weight = nullptr;

    std::int32_t* saved_feat = nullptr;
    double* saved_zero = nullptr;
    double* saved_one = nullptr;
    double* saved_weight = nullptr;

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

    void accumulate_leaf(std::size_t unique_depth, double leaf_value) noexcept {
        for (std::size_t i = 1; i <= unique_depth; ++i) {
            const double w = unwound_sum(unique_depth, i);
            phi[feature_index[i]] += w * (one_fraction[i] - zero_fraction[i]) * leaf_value;
        }
    }

    void recurse(std::int32_t node, std::size_t rec_depth, std::size_t unique_depth) noexcept {
        const std::int32_t split_index = tree->features[node];
        if (split_index < 0) {
            accumulate_leaf(unique_depth, tree->values[node]);
            return;
        }

        const double left_frac =
            (tree->left_fractions != nullptr) ? tree->left_fractions[node] : 0.5;
        const bool go_left = x[split_index] < tree->thresholds[node];
        const std::int32_t hot_child = go_left ? tree->left[node] : tree->right[node];
        const std::int32_t cold_child = go_left ? tree->right[node] : tree->left[node];
        double hot_zero = go_left ? left_frac : (1.0 - left_frac);
        double cold_zero = go_left ? (1.0 - left_frac) : left_frac;

        double hot_one = 1.0;
        std::size_t incoming_depth = unique_depth;
        const std::int32_t incoming_idx = find_feature(split_index, unique_depth);
        if (incoming_idx >= 0) {
            const std::size_t idx = static_cast<std::size_t>(incoming_idx);
            hot_zero *= zero_fraction[idx];
            hot_one *= one_fraction[idx];
            cold_zero *= zero_fraction[idx];
            unwind(unique_depth, idx);
            --incoming_depth;
        }

        const bool visit_hot = (hot_zero > 0.0) || (hot_one > 0.0);
        const bool visit_cold = cold_zero > 0.0;
        const std::size_t next_depth = incoming_depth + 1;

        if (visit_hot && visit_cold) {
            const std::size_t save_off = rec_depth * path_cap;
            std::memcpy(saved_feat + save_off, feature_index, next_depth * sizeof(std::int32_t));
            std::memcpy(saved_zero + save_off, zero_fraction, next_depth * sizeof(double));
            std::memcpy(saved_one + save_off, one_fraction, next_depth * sizeof(double));
            std::memcpy(saved_weight + save_off, weight, next_depth * sizeof(double));

            extend(next_depth, hot_zero, hot_one, split_index);
            recurse(hot_child, rec_depth + 1, next_depth);

            std::memcpy(feature_index, saved_feat + save_off, next_depth * sizeof(std::int32_t));
            std::memcpy(zero_fraction, saved_zero + save_off, next_depth * sizeof(double));
            std::memcpy(one_fraction, saved_one + save_off, next_depth * sizeof(double));
            std::memcpy(weight, saved_weight + save_off, next_depth * sizeof(double));

            extend(next_depth, cold_zero, 0.0, split_index);
            recurse(cold_child, rec_depth + 1, next_depth);
        } else if (visit_hot) {
            extend(next_depth, hot_zero, hot_one, split_index);
            recurse(hot_child, rec_depth + 1, next_depth);
        } else if (visit_cold) {
            extend(next_depth, cold_zero, 0.0, split_index);
            recurse(cold_child, rec_depth + 1, next_depth);
        }
    }
};

// Computes required ScratchArena bytes for one TreeSHAP call with given max_tree_depth and num_features.
[[nodiscard]] inline std::size_t treeshap_scratch_bytes(
    std::size_t max_tree_depth, std::size_t num_features) noexcept {
    const std::size_t path_cap = std::min(max_tree_depth, num_features) + 2;
    const std::size_t save_total = max_tree_depth * path_cap;
    const std::size_t total_elems = path_cap + save_total;
    // 1x int32 + 3x double plus 8 cache-line alignment cushions.
    return total_elems * (sizeof(std::int32_t) + 3 * sizeof(double)) + 16 * kCacheLine;
}

// Accumulates exact TreeSHAP values for a single packed binary tree into out_phi[0..num_features-1].
// Caller must ensure `scratch` has at least `treeshap_scratch_bytes(max_tree_depth, num_features)` free.
inline void treeshap_accumulate_tree(
    const double* x,
    const PackedBinaryTreeView& tree,
    std::size_t num_features,
    std::size_t max_tree_depth,
    double* out_phi,
    ScratchArena& scratch) {
    if (tree.num_nodes == 0 || max_tree_depth == 0 || num_features == 0) {
        return;
    }
    const std::size_t path_cap = std::min(max_tree_depth, num_features) + 2;
    const std::size_t save_total = max_tree_depth * path_cap;

    ScratchArena::ScopedMark mark(scratch);
    TreeShapRunner runner{};
    runner.x = x;
    runner.tree = &tree;
    runner.phi = out_phi;
    runner.path_cap = path_cap;

    runner.feature_index = scratch.allocate<std::int32_t>(path_cap);
    runner.zero_fraction = scratch.allocate<double>(path_cap);
    runner.one_fraction = scratch.allocate<double>(path_cap);
    runner.weight = scratch.allocate<double>(path_cap);

    runner.saved_feat = scratch.allocate<std::int32_t>(save_total);
    runner.saved_zero = scratch.allocate<double>(save_total);
    runner.saved_one = scratch.allocate<double>(save_total);
    runner.saved_weight = scratch.allocate<double>(save_total);

    runner.extend(0, 1.0, 1.0, -1);
    runner.recurse(0, 0, 0);
}

}  // namespace sad::detail
