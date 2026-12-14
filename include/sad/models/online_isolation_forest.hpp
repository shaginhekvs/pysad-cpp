#pragma once

#include <sad/allocators.hpp>
#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/rng.hpp>
#include <sad/serialization.hpp>
#include <sad/treeshap.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sad::models {

enum class GrowthCriterion : std::uint8_t {
    Adaptive = 0,
    Fixed = 1
};

[[nodiscard]] inline GrowthCriterion parse_growth_criterion(std::string_view s) {
    if (s == "adaptive") {
        return GrowthCriterion::Adaptive;
    }
    if (s == "fixed") {
        return GrowthCriterion::Fixed;
    }
    throw SadException(
        SadError::InvalidArgument,
        "OnlineIsolationForest growth_criterion must be 'adaptive' or 'fixed'");
}

class OnlineIsolationForest {
public:
    static constexpr std::uint32_t kModelTag = 0x4F494631u;  // 'OIF1'
    static constexpr std::uint32_t kSchemaVersion = 1u;

    explicit OnlineIsolationForest(
        std::size_t num_trees = 100,
        std::size_t max_leaf_samples = 32,
        std::size_t window_size = 2048,
        GrowthCriterion growth_criterion = GrowthCriterion::Adaptive,
        double subsample = 1.0,
        std::size_t branching_factor = 2,
        std::uint64_t seed = 0,
        std::size_t max_bytes = kDefaultMaxBytes)
        : num_trees_(num_trees),
          max_leaf_samples_(max_leaf_samples),
          window_size_(window_size),
          growth_criterion_(growth_criterion),
          subsample_(subsample),
          branching_factor_(branching_factor),
          seed_(seed),
          max_bytes_(max_bytes),
          rng_(seed),
          pool_(std::make_unique<SlabPool<Node>>(kSlabSlots, max_bytes)),
          bbox_min_(max_bytes),
          bbox_max_(max_bytes),
          multi_children_(max_bytes),
          multi_splits_(max_bytes),
          window_data_(max_bytes),
          window_selected_(max_bytes),
          scratch_(64ULL * 1024ULL, max_bytes) {
        validate_params(
            num_trees_, max_leaf_samples_, window_size_, growth_criterion_, subsample_, branching_factor_);
        inv_log_ = 1.0 / std::log(2.0 * static_cast<double>(branching_factor_));
        trees_.resize(num_trees_);
        if (branching_factor_ == 2) {
            packed_trees_.resize(num_trees_);
        }
        if (subsample_ < 1.0) {
            std::size_t sel_elems = 0;
            if (!checked_mul(window_size_ + 1, num_trees_, sel_elems)) {
                throw SadException(SadError::Overflow, "OnlineIsolationForest selection buffer overflow");
            }
            window_selected_.resize(sel_elems);
        }
    }

    // Templated fit using an injected IRng (e.g., ReplayRng for Tier-2 structural parity proofs).
    template <IRng Rng>
    void fit_partial_with_rng(std::span<const double> x, Rng& rng) {
        BusyGuard guard(busy_);
        pool_->adopt_owner_thread();
        fit_partial_unlocked(x, rng);
    }

    template <IRng Rng>
    [[nodiscard]] double fit_score_partial_with_rng(std::span<const double> x, Rng& rng) {
        BusyGuard guard(busy_);
        pool_->adopt_owner_thread();
        const double score = score_partial_checked_unlocked(x);
        fit_partial_unlocked(x, rng);
        return score;
    }

    void fit_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        pool_->adopt_owner_thread();
        fit_partial_unlocked(x, rng_);
    }

    [[nodiscard]] double score_partial(std::span<const double> x) const {
        BusyGuard guard(busy_);
        return score_partial_checked_unlocked(x);
    }

    [[nodiscard]] double fit_score_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        pool_->adopt_owner_thread();
        const double score = score_partial_checked_unlocked(x);
        fit_partial_unlocked(x, rng_);
        return score;
    }

    // Exact TreeSHAP over average path length for binary trees (branching_factor == 2).
    // Uses live empirical left_fraction = left.data_size / (left.data_size + right.data_size).
    void explain_partial(std::span<const double> x, std::span<double> out_shap) const {
        BusyGuard guard(busy_);
        if (x.empty()) {
            throw SadException(SadError::InvalidArgument, "OnlineIsolationForest input cannot be empty");
        }
        validate_finite_span(x);
        if (out_shap.size() != x.size()) {
            throw SadException(
                SadError::DimensionMismatch,
                "OnlineIsolationForest explain_partial output size mismatch");
        }
        if (dim_ != 0 && x.size() != dim_) {
            throw SadException(
                SadError::DimensionMismatch,
                "OnlineIsolationForest explain_partial input dimension mismatch");
        }

        std::fill(out_shap.begin(), out_shap.end(), 0.0);
        if (win_count_ == 0 || branching_factor_ != 2) {
            return;
        }

        std::size_t global_max_depth = 0;
        std::size_t global_max_nodes = 0;
        for (const TreeState& t : trees_) {
            if (t.max_depth > global_max_depth) global_max_depth = t.max_depth;
            if (t.node_count > global_max_nodes) global_max_nodes = t.node_count;
        }
        if (global_max_depth == 0) {
            return;
        }

        const std::size_t needed_scratch =
            detail::treeshap_scratch_bytes(global_max_depth, dim_) +
            global_max_nodes * sizeof(double) + 16 * kCacheLine;
        if (needed_scratch > scratch_.capacity_bytes()) {
            if (needed_scratch > max_bytes_) {
                throw SadException(SadError::OutOfMemory, "OnlineIsolationForest explain scratch exceeds max_bytes");
            }
            scratch_ = ScratchArena(needed_scratch, max_bytes_);
        }

        ScratchArena::ScopedMark mark(scratch_);
        double* left_fracs = scratch_.allocate<double>(global_max_nodes);
        std::vector<Handle> dfs_stack;
        dfs_stack.reserve(global_max_depth + 4);

        for (std::size_t t = 0; t < num_trees_; ++t) {
            const TreeState& tree = trees_[t];
            if (!tree.root.valid() || tree.max_depth == 0) {
                continue;
            }
            const PackedTree& pt = packed_trees_[t];
            const std::size_t nc = tree.node_count;
            std::fill_n(left_fracs, nc, 0.5);

            dfs_stack.clear();
            dfs_stack.push_back(tree.root);
            while (!dfs_stack.empty()) {
                const Handle h = dfs_stack.back();
                dfs_stack.pop_back();
                const Node& u = pool_->get(h);
                if (u.is_leaf) {
                    continue;
                }
                const Node& lc = pool_->get(u.left_child);
                const Node& rc = pool_->get(u.right_child);
                const std::size_t total = lc.data_size + rc.data_size;
                if (total > 0) {
                    left_fracs[u.slot] =
                        static_cast<double>(lc.data_size) / static_cast<double>(total);
                }
                dfs_stack.push_back(u.right_child);
                dfs_stack.push_back(u.left_child);
            }

            detail::PackedBinaryTreeView view{
                pt.features.data(),
                pt.thresholds.data(),
                pt.left.data(),
                pt.right.data(),
                pt.leaf_pl.data(),
                left_fracs,
                nc};
            detail::treeshap_accumulate_tree(
                x.data(), view, dim_, tree.max_depth, out_shap.data(), scratch_);
        }

        const double inv_trees = 1.0 / static_cast<double>(num_trees_);
        for (double& v : out_shap) {
            v *= inv_trees;
        }
    }

    void fit_batch(const double* X, std::size_t n, std::size_t d) {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        validate_batch_args(X, n, d);
        pool_->adopt_owner_thread();
        for (std::size_t i = 0; i < n; ++i) {
            fit_partial_unlocked(std::span<const double>(X + i * d, d), rng_);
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
        if (out_scores == nullptr) {
            throw SadException(SadError::InvalidArgument, "OnlineIsolationForest score_batch null out_scores");
        }
        validate_batch_args(X, n, d);

        if (win_count_ == 0) {
            std::fill_n(out_scores, n, 0.0);
            return;
        }

        if (pool != nullptr && n >= 16) {
            pool->parallel_for(0, n, 8, [&](std::size_t i) {
                out_scores[i] = score_point_threadsafe_unlocked(X + i * d);
            });
            return;
        }
        for (std::size_t i = 0; i < n; ++i) {
            out_scores[i] = score_point_threadsafe_unlocked(X + i * d);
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
            throw SadException(SadError::InvalidArgument, "OnlineIsolationForest fit_score_batch null out_scores");
        }
        validate_batch_args(X, n, d);
        pool_->adopt_owner_thread();
        for (std::size_t i = 0; i < n; ++i) {
            const std::span<const double> row(X + i * d, d);
            out_scores[i] = score_partial_checked_unlocked(row);
            fit_partial_unlocked(row, rng_);
        }
    }

    [[nodiscard]] std::vector<std::uint8_t> save_snapshot() const {
        BusyGuard guard(busy_);
        SnapshotWriter writer(kSchemaVersion);
        writer.write_u32(kModelTag);
        writer.write_u64(static_cast<std::uint64_t>(num_trees_));
        writer.write_u64(static_cast<std::uint64_t>(max_leaf_samples_));
        writer.write_u64(static_cast<std::uint64_t>(window_size_));
        writer.write_u8(static_cast<std::uint8_t>(growth_criterion_));
        writer.write_f64(subsample_);
        writer.write_u64(static_cast<std::uint64_t>(branching_factor_));
        writer.write_u64(seed_);
        writer.write_u64(static_cast<std::uint64_t>(dim_));
        writer.write_f64(normalization_);

        // RNG state
        const Pcg64Rng::State rs = rng_.save_state();
        writer.write_u64(rs.state_hi);
        writer.write_u64(rs.state_lo);
        writer.write_u64(rs.inc_hi);
        writer.write_u64(rs.inc_lo);
        writer.write_f64(rs.spare);
        writer.write_bool(rs.has_spare);

        // Window ring buffer in logical FIFO order.
        writer.write_u64(static_cast<std::uint64_t>(win_count_));
        const std::size_t win_cap = window_size_ + 1;
        if (win_count_ > 0) {
            std::vector<double> flat_win(win_count_ * dim_);
            for (std::size_t i = 0; i < win_count_; ++i) {
                const std::size_t slot = (win_head_ + i) % win_cap;
                std::memcpy(
                    flat_win.data() + i * dim_,
                    window_data_.data() + slot * dim_,
                    dim_ * sizeof(double));
            }
            writer.write_vector(flat_win);

            if (subsample_ < 1.0) {
                std::vector<std::uint8_t> flat_sel(win_count_ * num_trees_);
                for (std::size_t i = 0; i < win_count_; ++i) {
                    const std::size_t slot = (win_head_ + i) % win_cap;
                    std::memcpy(
                        flat_sel.data() + i * num_trees_,
                        window_selected_.data() + slot * num_trees_,
                        num_trees_ * sizeof(std::uint8_t));
                }
                writer.write_vector(flat_sel);
            }
        }

        // Per-tree compact serialized node tables.
        for (std::size_t t = 0; t < num_trees_; ++t) {
            const TreeState& tree = trees_[t];
            writer.write_u64(static_cast<std::uint64_t>(tree.data_size));
            writer.write_f64(tree.depth_limit);
            writer.write_u64(static_cast<std::uint64_t>(tree.settled_limit));
            writer.write_bool(tree.root.valid());
            if (!tree.root.valid()) {
                continue;
            }

            // Collect reachable nodes in BFS order and assign dense indices 0..nc-1.
            std::vector<Handle> order;
            order.push_back(tree.root);
            std::vector<std::uint32_t> child_ids;
            std::size_t head = 0;
            while (head < order.size()) {
                const Handle h = order[head++];
                const Node& u = pool_->get(h);
                if (u.is_leaf) {
                    for (std::size_t b = 0; b < branching_factor_; ++b) {
                        child_ids.push_back(kInvalidIndex);
                    }
                } else if (branching_factor_ == 2) {
                    const std::uint32_t lid = static_cast<std::uint32_t>(order.size());
                    order.push_back(u.left_child);
                    const std::uint32_t rid = static_cast<std::uint32_t>(order.size());
                    order.push_back(u.right_child);
                    child_ids.push_back(lid);
                    child_ids.push_back(rid);
                } else {
                    const Handle* ch_ptr = multi_children_ptr(h);
                    for (std::size_t b = 0; b < branching_factor_; ++b) {
                        const std::uint32_t cid = static_cast<std::uint32_t>(order.size());
                        order.push_back(ch_ptr[b]);
                        child_ids.push_back(cid);
                    }
                }
            }

            const std::size_t nc = order.size();
            writer.write_u64(static_cast<std::uint64_t>(nc));
            for (std::size_t i = 0; i < nc; ++i) {
                const Handle h = order[i];
                const Node& u = pool_->get(h);
                writer.write_u64(static_cast<std::uint64_t>(u.data_size));
                writer.write_u64(static_cast<std::uint64_t>(u.threshold));
                writer.write_u32(u.depth);
                writer.write_u32(u.dim);
                writer.write_f64(u.split_val);
                writer.write_bool(u.is_leaf);
                const double* mn = bbox_min_ptr(h);
                const double* mx = bbox_max_ptr(h);
                for (std::size_t j = 0; j < dim_; ++j) {
                    writer.write_f64(mn[j]);
                    writer.write_f64(mx[j]);
                }
                for (std::size_t b = 0; b < branching_factor_; ++b) {
                    writer.write_u32(child_ids[i * branching_factor_ + b]);
                }
                if (branching_factor_ > 2 && !u.is_leaf) {
                    const double* sp = multi_splits_ptr(h);
                    for (std::size_t b = 0; b + 1 < branching_factor_; ++b) {
                        writer.write_f64(sp[b]);
                    }
                }
            }
        }

        return writer.finalize();
    }

    void load_snapshot(std::span<const std::uint8_t> blob) {
        BusyGuard guard(busy_);
        SnapshotReader reader(blob, kSchemaVersion, kSchemaVersion);
        if (reader.read_u32() != kModelTag) {
            throw SadException(SadError::SerializationCorrupt, "Snapshot model tag is not OnlineIsolationForest");
        }

        const std::uint64_t nt64 = reader.read_u64();
        const std::uint64_t mls64 = reader.read_u64();
        const std::uint64_t ws64 = reader.read_u64();
        const std::uint8_t gc_raw = reader.read_u8();
        const double sub = reader.read_f64();
        const std::uint64_t bf64 = reader.read_u64();
        const std::uint64_t seed = reader.read_u64();
        const std::uint64_t dim64 = reader.read_u64();
        const double norm = reader.read_f64_finite();

        if (gc_raw > 1u) {
            throw SadException(SadError::SerializationCorrupt, "OIF snapshot invalid growth_criterion");
        }
        const auto gc = static_cast<GrowthCriterion>(gc_raw);
        const std::size_t nt = static_cast<std::size_t>(nt64);
        const std::size_t mls = static_cast<std::size_t>(mls64);
        const std::size_t ws = static_cast<std::size_t>(ws64);
        const std::size_t bf = static_cast<std::size_t>(bf64);
        const std::size_t dim = static_cast<std::size_t>(dim64);
        validate_params(nt, mls, ws, gc, sub, bf);
        if (norm < 0.0) {
            throw SadException(SadError::SerializationCorrupt, "OIF snapshot negative normalization");
        }

        Pcg64Rng::State rs{};
        rs.state_hi = reader.read_u64();
        rs.state_lo = reader.read_u64();
        rs.inc_hi = reader.read_u64();
        rs.inc_lo = reader.read_u64();
        rs.spare = reader.read_f64();
        rs.has_spare = reader.read_bool();

        const std::uint64_t wc64 = reader.read_u64();
        if (wc64 > ws64) {
            throw SadException(SadError::SerializationCorrupt, "OIF snapshot win_count > window_size");
        }
        if (wc64 > 0 && dim == 0) {
            throw SadException(SadError::SerializationCorrupt, "OIF snapshot non-empty window with dim == 0");
        }

        OnlineIsolationForest tmp(nt, mls, ws, gc, sub, bf, seed, max_bytes_);
        tmp.rng_.restore_state(rs);
        tmp.normalization_ = norm;
        if (dim > 0) {
            tmp.init_dimension_unlocked(dim);
        }

        const std::size_t wc = static_cast<std::size_t>(wc64);
        if (wc > 0) {
            std::size_t expected_win = 0;
            if (!checked_mul(wc, dim, expected_win)) {
                throw SadException(SadError::Overflow, "OIF snapshot window size overflow");
            }
            const auto flat_win = reader.read_vector<double>(expected_win);
            if (flat_win.size() != expected_win) {
                throw SadException(SadError::SerializationCorrupt, "OIF snapshot window data length mismatch");
            }
            validate_finite_span(flat_win);
            std::memcpy(tmp.window_data_.data(), flat_win.data(), expected_win * sizeof(double));

            if (sub < 1.0) {
                std::size_t expected_sel = 0;
                if (!checked_mul(wc, nt, expected_sel)) {
                    throw SadException(SadError::Overflow, "OIF snapshot selection size overflow");
                }
                const auto flat_sel = reader.read_vector<std::uint8_t>(expected_sel);
                if (flat_sel.size() != expected_sel) {
                    throw SadException(SadError::SerializationCorrupt, "OIF snapshot selection length mismatch");
                }
                for (std::uint8_t b : flat_sel) {
                    if (b > 1u) {
                        throw SadException(SadError::SerializationCorrupt, "OIF snapshot invalid selection flag");
                    }
                }
                std::memcpy(tmp.window_selected_.data(), flat_sel.data(), expected_sel * sizeof(std::uint8_t));
            }
            tmp.win_head_ = 0;
            tmp.win_count_ = wc;
        }

        // Decode and structurally validate every tree (bounds + O(N) iterative DFS cycle/depth check).
        struct RawNode {
            std::size_t data_size = 0;
            std::size_t threshold = 0;
            std::uint32_t depth = 0;
            std::uint32_t dim = 0;
            double split_val = 0.0;
            bool is_leaf = true;
            std::vector<double> mn;
            std::vector<double> mx;
            std::vector<std::uint32_t> children;
            std::vector<double> splits;
        };

        for (std::size_t t = 0; t < nt; ++t) {
            TreeState& tree = tmp.trees_[t];
            tree.data_size = static_cast<std::size_t>(reader.read_u64());
            tree.depth_limit = reader.read_f64_finite();
            if (tree.depth_limit < 0.0) {
                throw SadException(SadError::SerializationCorrupt, "OIF snapshot negative depth_limit");
            }
            tree.settled_limit = static_cast<std::size_t>(reader.read_u64());
            const bool has_root = reader.read_bool();
            if (!has_root) {
                continue;
            }
            if (dim == 0) {
                throw SadException(SadError::SerializationCorrupt, "OIF snapshot tree exists with dim == 0");
            }
            const std::uint64_t nc64 = reader.read_u64();
            if (nc64 == 0 || nc64 > (1ULL << 22)) {
                throw SadException(SadError::SerializationCorrupt, "OIF snapshot invalid tree node count");
            }
            const std::size_t nc = static_cast<std::size_t>(nc64);
            std::vector<RawNode> raw(nc);

            for (std::size_t i = 0; i < nc; ++i) {
                RawNode& rn = raw[i];
                rn.data_size = static_cast<std::size_t>(reader.read_u64());
                rn.threshold = static_cast<std::size_t>(reader.read_u64());
                rn.depth = reader.read_u32();
                rn.dim = reader.read_u32();
                rn.split_val = reader.read_f64_finite();
                rn.is_leaf = reader.read_bool();
                if (rn.depth > kMaxTreeDepth) {
                    throw SadException(SadError::TreeDepthExceeded, "OIF snapshot node depth > kMaxTreeDepth");
                }
                if (!rn.is_leaf && static_cast<std::size_t>(rn.dim) >= dim) {
                    throw SadException(SadError::SerializationCorrupt, "OIF snapshot split dim OOB");
                }
                rn.mn.resize(dim);
                rn.mx.resize(dim);
                for (std::size_t j = 0; j < dim; ++j) {
                    const double lo = reader.read_f64();
                    const double hi = reader.read_f64();
                    if (std::isnan(lo) || std::isnan(hi) ||
                        lo == -std::numeric_limits<double>::infinity() ||
                        hi == std::numeric_limits<double>::infinity()) {
                        throw SadException(SadError::SerializationCorrupt, "OIF snapshot invalid node bounds");
                    }
                    if (std::isfinite(lo) && std::isfinite(hi) && lo > hi) {
                        throw SadException(SadError::SerializationCorrupt, "OIF snapshot node min > max");
                    }
                    rn.mn[j] = lo;
                    rn.mx[j] = hi;
                }
                rn.children.resize(bf);
                for (std::size_t b = 0; b < bf; ++b) {
                    rn.children[b] = reader.read_u32();
                    if (rn.is_leaf) {
                        if (rn.children[b] != kInvalidIndex) {
                            throw SadException(SadError::SerializationCorrupt, "OIF snapshot leaf has child");
                        }
                    } else if (rn.children[b] == kInvalidIndex ||
                               static_cast<std::size_t>(rn.children[b]) >= nc) {
                        throw SadException(SadError::SerializationCorrupt, "OIF snapshot child index OOB");
                    }
                }
                if (bf > 2 && !rn.is_leaf) {
                    rn.splits.resize(bf - 1);
                    for (std::size_t b = 0; b + 1 < bf; ++b) {
                        rn.splits[b] = reader.read_f64_finite();
                        if (b > 0 && rn.splits[b] < rn.splits[b - 1]) {
                            throw SadException(
                                SadError::SerializationCorrupt,
                                "OIF snapshot multiway splits not sorted");
                        }
                    }
                }
            }

            // O(N) iterative DFS acyclicity, shared-child, and depth check.
            if (bf == 2) {
                std::vector<std::uint32_t> lvec(nc), rvec(nc);
                for (std::size_t i = 0; i < nc; ++i) {
                    lvec[i] = raw[i].children[0];
                    rvec[i] = raw[i].children[1];
                }
                const std::size_t reachable =
                    validate_binary_tree_acyclic(lvec, rvec, 0u, kMaxTreeDepth);
                if (reachable != nc) {
                    throw SadException(
                        SadError::SerializationCorrupt,
                        "OIF snapshot contains unreachable orphan nodes");
                }
            } else {
                std::vector<std::uint8_t> visited(nc, 0u);
                std::vector<std::pair<std::uint32_t, std::size_t>> stack;
                stack.reserve(std::min<std::size_t>(nc, kMaxTreeDepth + 2));
                visited[0] = 1u;
                stack.emplace_back(0u, 0ULL);
                std::size_t reachable = 0;
                while (!stack.empty()) {
                    const auto [u, d] = stack.back();
                    stack.pop_back();
                    ++reachable;
                    if (static_cast<std::size_t>(raw[u].depth) != d) {
                        throw SadException(
                            SadError::SerializationCorrupt,
                            "OIF snapshot multiway node depth mismatch");
                    }
                    if (raw[u].is_leaf) {
                        continue;
                    }
                    for (std::uint32_t c : raw[u].children) {
                        if (d + 1 > kMaxTreeDepth) {
                            throw SadException(SadError::TreeDepthExceeded, "OIF snapshot tree exceeds kMaxTreeDepth");
                        }
                        if (visited[c] != 0u) {
                            throw SadException(
                                SadError::CycleDetected,
                                "OIF snapshot multiway tree contains a cycle or shared child");
                        }
                        visited[c] = 1u;
                        stack.emplace_back(c, d + 1);
                    }
                }
                if (reachable != nc) {
                    throw SadException(
                        SadError::SerializationCorrupt,
                        "OIF snapshot multiway tree contains unreachable orphan nodes");
                }
            }

            // Materialize validated tree into SlabPool.
            std::vector<Handle> handles(nc);
            for (std::size_t i = 0; i < nc; ++i) {
                handles[i] = tmp.allocate_node_unlocked();
            }
            for (std::size_t i = 0; i < nc; ++i) {
                const RawNode& rn = raw[i];
                const Handle h = handles[i];
                Node& u = tmp.pool_->get(h);
                u.data_size = rn.data_size;
                u.threshold = rn.threshold;
                u.depth = rn.depth;
                u.dim = rn.dim;
                u.split_val = rn.split_val;
                u.is_leaf = rn.is_leaf;
                std::memcpy(tmp.bbox_min_ptr(h), rn.mn.data(), dim * sizeof(double));
                std::memcpy(tmp.bbox_max_ptr(h), rn.mx.data(), dim * sizeof(double));
                if (!rn.is_leaf) {
                    if (bf == 2) {
                        u.left_child = handles[rn.children[0]];
                        u.right_child = handles[rn.children[1]];
                    } else {
                        Handle* ch_ptr = tmp.multi_children_ptr(h);
                        for (std::size_t b = 0; b < bf; ++b) {
                            ch_ptr[b] = handles[rn.children[b]];
                        }
                        std::memcpy(
                            tmp.multi_splits_ptr(h),
                            rn.splits.data(),
                            (bf - 1) * sizeof(double));
                    }
                }
            }
            tree.root = handles[0];
            if (bf == 2) {
                tmp.pack_tree_unlocked(t);
            }
        }

        reader.verify_exhausted();
        commit_from_unlocked(std::move(tmp));
    }

    [[nodiscard]] std::size_t num_trees() const noexcept { return num_trees_; }
    [[nodiscard]] std::size_t max_leaf_samples() const noexcept { return max_leaf_samples_; }
    [[nodiscard]] std::size_t window_size() const noexcept { return window_size_; }
    [[nodiscard]] GrowthCriterion growth_criterion() const noexcept { return growth_criterion_; }
    [[nodiscard]] double subsample() const noexcept { return subsample_; }
    [[nodiscard]] std::size_t branching_factor() const noexcept { return branching_factor_; }
    [[nodiscard]] std::size_t num_dimensions() const noexcept { return dim_; }
    [[nodiscard]] std::size_t current_window_len() const noexcept { return win_count_; }
    [[nodiscard]] double normalization() const noexcept { return normalization_; }
    [[nodiscard]] std::size_t live_node_count() const noexcept { return pool_->live_count(); }

private:
    static constexpr std::size_t kSlabSlots = 1024;

    struct Node {
        std::size_t data_size = 0;
        std::size_t threshold = 0;
        std::uint32_t depth = 0;
        std::uint32_t dim = 0;
        double split_val = 0.0;
        std::uint32_t slot = 0;
        bool is_leaf = true;
        Handle left_child{};
        Handle right_child{};
    };

    struct TreeState {
        std::size_t data_size = 0;
        double depth_limit = 0.0;
        std::size_t settled_limit = 0;
        Handle root{};
        std::size_t max_depth = 0;
        std::size_t node_count = 0;
    };

    struct PackedTree {
        std::vector<std::int32_t> features;
        std::vector<double> thresholds;
        std::vector<std::int32_t> left;
        std::vector<std::int32_t> right;
        std::vector<double> leaf_pl;
    };

    static void validate_params(
        std::size_t num_trees,
        std::size_t max_leaf_samples,
        std::size_t window_size,
        GrowthCriterion growth_criterion,
        double subsample,
        std::size_t branching_factor) {
        if (num_trees == 0) {
            throw SadException(SadError::InvalidArgument, "OnlineIsolationForest num_trees must be >= 1");
        }
        if (max_leaf_samples == 0) {
            throw SadException(SadError::InvalidArgument, "OnlineIsolationForest max_leaf_samples must be >= 1");
        }
        if (window_size == 0) {
            throw SadException(SadError::InvalidArgument, "OnlineIsolationForest window_size must be >= 1");
        }
        if (growth_criterion != GrowthCriterion::Adaptive &&
            growth_criterion != GrowthCriterion::Fixed) {
            throw SadException(SadError::InvalidArgument, "OnlineIsolationForest invalid growth_criterion");
        }
        if (!std::isfinite(subsample) || !(subsample > 0.0) || subsample > 1.0) {
            throw SadException(SadError::InvalidArgument, "OnlineIsolationForest subsample must be in (0, 1]");
        }
        if (branching_factor < 2) {
            throw SadException(SadError::InvalidArgument, "OnlineIsolationForest branching_factor must be >= 2");
        }
    }

    [[nodiscard]] static inline double path_length(
        double num_samples, std::size_t mls, double inv_log) noexcept {
        if (num_samples <= static_cast<double>(mls)) {
            return 0.0;
        }
        return std::log(num_samples / static_cast<double>(mls)) * inv_log;
    }

    [[nodiscard]] inline std::size_t node_threshold(std::uint32_t depth) const noexcept {
        if (growth_criterion_ == GrowthCriterion::Fixed) {
            return max_leaf_samples_;
        }
        const std::uint32_t shift = std::min<std::uint32_t>(depth, 30u);
        const std::size_t max_val = std::numeric_limits<std::size_t>::max();
        if (max_leaf_samples_ > (max_val >> shift)) {
            return max_val;
        }
        return max_leaf_samples_ << shift;
    }

    void init_dimension_unlocked(std::size_t d) {
        dim_ = d;
        std::size_t win_elems = 0;
        if (!checked_mul(window_size_ + 1, dim_, win_elems)) {
            throw SadException(SadError::Overflow, "OnlineIsolationForest window buffer overflow");
        }
        window_data_.resize(win_elems);
    }

    void ensure_arena_companion_capacity_unlocked() {
        const std::size_t cap = pool_->capacity();
        if (cap <= companion_cap_) {
            return;
        }
        std::size_t bbox_elems = 0;
        if (!checked_mul(cap, dim_, bbox_elems)) {
            throw SadException(SadError::Overflow, "OnlineIsolationForest bbox arena overflow");
        }
        bbox_min_.resize(bbox_elems);
        bbox_max_.resize(bbox_elems);

        if (branching_factor_ > 2) {
            std::size_t ch_elems = 0;
            std::size_t sp_elems = 0;
            if (!checked_mul(cap, branching_factor_, ch_elems) ||
                !checked_mul(cap, branching_factor_ - 1, sp_elems)) {
                throw SadException(SadError::Overflow, "OnlineIsolationForest multiway arena overflow");
            }
            multi_children_.resize(ch_elems);
            multi_splits_.resize(sp_elems);
        }
        companion_cap_ = cap;
    }

    [[nodiscard]] Handle allocate_node_unlocked() {
        Handle h = pool_->allocate();
        ensure_arena_companion_capacity_unlocked();
        return h;
    }

    [[nodiscard]] double* bbox_min_ptr(Handle h) noexcept {
        return bbox_min_.data() + static_cast<std::size_t>(h.idx) * dim_;
    }
    [[nodiscard]] const double* bbox_min_ptr(Handle h) const noexcept {
        return bbox_min_.data() + static_cast<std::size_t>(h.idx) * dim_;
    }
    [[nodiscard]] double* bbox_max_ptr(Handle h) noexcept {
        return bbox_max_.data() + static_cast<std::size_t>(h.idx) * dim_;
    }
    [[nodiscard]] const double* bbox_max_ptr(Handle h) const noexcept {
        return bbox_max_.data() + static_cast<std::size_t>(h.idx) * dim_;
    }
    [[nodiscard]] Handle* multi_children_ptr(Handle h) noexcept {
        return multi_children_.data() + static_cast<std::size_t>(h.idx) * branching_factor_;
    }
    [[nodiscard]] const Handle* multi_children_ptr(Handle h) const noexcept {
        return multi_children_.data() + static_cast<std::size_t>(h.idx) * branching_factor_;
    }
    [[nodiscard]] double* multi_splits_ptr(Handle h) noexcept {
        return multi_splits_.data() + static_cast<std::size_t>(h.idx) * (branching_factor_ - 1);
    }
    [[nodiscard]] const double* multi_splits_ptr(Handle h) const noexcept {
        return multi_splits_.data() + static_cast<std::size_t>(h.idx) * (branching_factor_ - 1);
    }

    [[nodiscard]] inline std::size_t route_child_index(
        const Node& u, Handle h, const double* xp) const noexcept {
        if (branching_factor_ == 2) {
            return (xp[u.dim] >= u.split_val) ? 1ULL : 0ULL;
        }
        const double* splits = multi_splits_ptr(h);
        const std::size_t num_splits = branching_factor_ - 1;
        // Exact match to np.searchsorted(splits, x[dim], side="right"): std::upper_bound.
        return static_cast<std::size_t>(
            std::upper_bound(splits, splits + num_splits, xp[u.dim]) - splits);
    }

    [[nodiscard]] inline Handle child_at(const Node& u, Handle h, std::size_t idx) const noexcept {
        if (branching_factor_ == 2) {
            return (idx == 0) ? u.left_child : u.right_child;
        }
        return multi_children_ptr(h)[idx];
    }

    inline void set_child_at(Node& u, Handle h, std::size_t idx, Handle child) noexcept {
        if (branching_factor_ == 2) {
            if (idx == 0) u.left_child = child;
            else u.right_child = child;
        } else {
            multi_children_ptr(h)[idx] = child;
        }
    }

    template <IRng Rng>
    [[nodiscard]] Handle build_subtree_unlocked(
        const TreeState& tree,
        const double* samples,
        std::size_t n_samples,
        std::uint32_t depth,
        Rng& rng) {
        const Handle h = allocate_node_unlocked();
        const std::size_t thresh = node_threshold(depth);
        {
            Node& u = pool_->get(h);
            u.data_size = n_samples;
            u.depth = depth;
            u.threshold = thresh;
            u.dim = 0;
            u.split_val = 0.0;
            u.is_leaf = true;
            u.left_child = Handle{};
            u.right_child = Handle{};
        }

        double* mn = bbox_min_ptr(h);
        double* mx = bbox_max_ptr(h);
        constexpr double kPosInf = std::numeric_limits<double>::infinity();
        constexpr double kNegInf = -std::numeric_limits<double>::infinity();
        std::fill_n(mn, dim_, kPosInf);
        std::fill_n(mx, dim_, kNegInf);

        for (std::size_t i = 0; i < n_samples; ++i) {
            const double* row = samples + i * dim_;
            for (std::size_t j = 0; j < dim_; ++j) {
                if (row[j] < mn[j]) mn[j] = row[j];
                if (row[j] > mx[j]) mx[j] = row[j];
            }
        }

        if (n_samples < thresh ||
            static_cast<double>(depth) >= tree.depth_limit ||
            depth >= kMaxTreeDepth) {
            return h;
        }

        const std::uint32_t split_dim =
            static_cast<std::uint32_t>(rng.randint(static_cast<std::int64_t>(dim_)));
        const double lo = mn[split_dim];
        const double hi = mx[split_dim];

        if (branching_factor_ == 2) {
            const double val = rng.uniform(lo, hi);
            std::vector<double> left_buf;
            std::vector<double> right_buf;
            left_buf.reserve(n_samples * dim_);
            right_buf.reserve(n_samples * dim_);
            std::size_t n_left = 0;
            std::size_t n_right = 0;

            for (std::size_t i = 0; i < n_samples; ++i) {
                const double* row = samples + i * dim_;
                if (row[split_dim] >= val) {
                    right_buf.insert(right_buf.end(), row, row + dim_);
                    ++n_right;
                } else {
                    left_buf.insert(left_buf.end(), row, row + dim_);
                    ++n_left;
                }
            }

            const Handle lh = build_subtree_unlocked(tree, left_buf.data(), n_left, depth + 1, rng);
            const Handle rh = build_subtree_unlocked(tree, right_buf.data(), n_right, depth + 1, rng);

            Node& u = pool_->get(h);
            u.dim = split_dim;
            u.split_val = val;
            u.is_leaf = false;
            u.left_child = lh;
            u.right_child = rh;
            return h;
        }

        // Multiway split (branching_factor > 2).
        const std::size_t num_splits = branching_factor_ - 1;
        std::vector<double> splits(num_splits);
        for (std::size_t b = 0; b < num_splits; ++b) {
            splits[b] = rng.uniform(lo, hi);
        }
        std::sort(splits.begin(), splits.end());

        std::vector<std::vector<double>> buckets(branching_factor_);
        std::vector<std::size_t> counts(branching_factor_, 0);
        for (std::size_t i = 0; i < n_samples; ++i) {
            const double* row = samples + i * dim_;
            const std::size_t b = static_cast<std::size_t>(
                std::upper_bound(splits.begin(), splits.end(), row[split_dim]) - splits.begin());
            buckets[b].insert(buckets[b].end(), row, row + dim_);
            ++counts[b];
        }

        std::vector<Handle> child_handles(branching_factor_);
        for (std::size_t b = 0; b < branching_factor_; ++b) {
            child_handles[b] = build_subtree_unlocked(
                tree, buckets[b].data(), counts[b], depth + 1, rng);
        }

        Node& u = pool_->get(h);
        u.dim = split_dim;
        u.split_val = splits[0];
        u.is_leaf = false;
        std::memcpy(multi_splits_ptr(h), splits.data(), num_splits * sizeof(double));
        std::memcpy(multi_children_ptr(h), child_handles.data(), branching_factor_ * sizeof(Handle));
        return h;
    }

    template <IRng Rng>
    [[nodiscard]] Handle rebuild_leaf_unlocked(
        const TreeState& tree, Handle leaf_h, Rng& rng) {
        const Node& leaf = pool_->get(leaf_h);
        const std::size_t n_samples = leaf.data_size;
        const std::uint32_t depth = leaf.depth;

        std::vector<double> samples(n_samples * dim_);
        const double* mn = bbox_min_ptr(leaf_h);
        const double* mx = bbox_max_ptr(leaf_h);
        for (std::size_t i = 0; i < n_samples; ++i) {
            double* row = samples.data() + i * dim_;
            for (std::size_t j = 0; j < dim_; ++j) {
                row[j] = rng.uniform(mn[j], mx[j]);
            }
        }

        (void)pool_->deallocate(leaf_h);
        return build_subtree_unlocked(tree, samples.data(), n_samples, depth, rng);
    }

    struct LearnResult {
        bool selected = false;
        bool changed = false;
        Handle touched_leaf{};
    };

    template <IRng Rng>
    std::pair<Handle, bool> learn_all_unlocked(
        const TreeState& tree, Handle node_h, const double* xp, Rng& rng) {
        Node& u = pool_->get(node_h);
        if (xp != nullptr) {
            u.data_size += 1;
        }
        if (u.is_leaf) {
            if (xp != nullptr) {
                double* mn = bbox_min_ptr(node_h);
                double* mx = bbox_max_ptr(node_h);
                for (std::size_t j = 0; j < dim_; ++j) {
                    if (xp[j] < mn[j]) mn[j] = xp[j];
                    if (xp[j] > mx[j]) mx[j] = xp[j];
                }
            }
            if (u.data_size >= u.threshold &&
                static_cast<double>(u.depth) < tree.depth_limit &&
                u.depth < kMaxTreeDepth) {
                return {rebuild_leaf_unlocked(tree, node_h, rng), true};
            }
            return {node_h, false};
        }

        const std::size_t target_idx =
            (xp != nullptr) ? route_child_index(u, node_h, xp) : branching_factor_;
        bool changed = false;
        for (std::size_t b = 0; b < branching_factor_; ++b) {
            const Handle old_child = child_at(pool_->get(node_h), node_h, b);
            const auto [new_child, child_changed] =
                learn_all_unlocked(tree, old_child, (b == target_idx) ? xp : nullptr, rng);
            set_child_at(pool_->get(node_h), node_h, b, new_child);
            if (child_changed) {
                changed = true;
            }
        }
        return {node_h, changed};
    }

    template <IRng Rng>
    LearnResult learn_path_unlocked(TreeState& tree, const double* xp, Rng& rng) {
        Handle curr_h = tree.root;
        Handle parent_h{};
        std::size_t parent_child_idx = 0;

        for (;;) {
            Node& u = pool_->get(curr_h);
            u.data_size += 1;
            if (u.is_leaf) {
                double* mn = bbox_min_ptr(curr_h);
                double* mx = bbox_max_ptr(curr_h);
                for (std::size_t j = 0; j < dim_; ++j) {
                    if (xp[j] < mn[j]) mn[j] = xp[j];
                    if (xp[j] > mx[j]) mx[j] = xp[j];
                }
                if (u.data_size < u.threshold ||
                    static_cast<double>(u.depth) >= tree.depth_limit ||
                    u.depth >= kMaxTreeDepth) {
                    return {true, false, curr_h};
                }
                const Handle rebuilt = rebuild_leaf_unlocked(tree, curr_h, rng);
                if (!parent_h.valid()) {
                    tree.root = rebuilt;
                } else {
                    set_child_at(pool_->get(parent_h), parent_h, parent_child_idx, rebuilt);
                }
                return {true, true, Handle{}};
            }
            parent_h = curr_h;
            parent_child_idx = route_child_index(u, curr_h, xp);
            curr_h = child_at(u, curr_h, parent_child_idx);
        }
    }

    template <IRng Rng>
    LearnResult learn_one_tree_unlocked(TreeState& tree, const double* xp, Rng& rng) {
        if (rng.uniform() >= subsample_) {
            return {false, false, Handle{}};
        }
        tree.data_size += 1;
        tree.depth_limit = path_length(static_cast<double>(tree.data_size), max_leaf_samples_, inv_log_);
        const std::size_t ceil_limit = static_cast<std::size_t>(std::ceil(tree.depth_limit));

        if (!tree.root.valid()) {
            tree.root = build_subtree_unlocked(tree, xp, 1, 0, rng);
            tree.settled_limit = ceil_limit;
            return {true, true, Handle{}};
        }

        if (ceil_limit > tree.settled_limit) {
            const auto [new_root, changed] = learn_all_unlocked(tree, tree.root, xp, rng);
            tree.root = new_root;
            tree.settled_limit = ceil_limit;
            if (changed) {
                return {true, true, Handle{}};
            }
            // Locate leaf reached by xp to refresh its packed leaf_pl.
            Handle curr_h = tree.root;
            for (;;) {
                const Node& u = pool_->get(curr_h);
                if (u.is_leaf) {
                    return {true, false, curr_h};
                }
                curr_h = child_at(u, curr_h, route_child_index(u, curr_h, xp));
            }
        }

        return learn_path_unlocked(tree, xp, rng);
    }

    void unbuild_subtree_unlocked(Handle node_h) noexcept {
        Node& u = pool_->get(node_h);
        if (u.is_leaf) {
            return;
        }
        // Snapshot child handles before recursing and freeing descendants.
        if (branching_factor_ == 2) {
            const Handle lh = u.left_child;
            const Handle rh = u.right_child;
            unbuild_subtree_unlocked(lh);
            unbuild_subtree_unlocked(rh);

            double* mn = bbox_min_ptr(node_h);
            double* mx = bbox_max_ptr(node_h);
            const double* lmn = bbox_min_ptr(lh);
            const double* lmx = bbox_max_ptr(lh);
            const double* rmn = bbox_min_ptr(rh);
            const double* rmx = bbox_max_ptr(rh);
            for (std::size_t j = 0; j < dim_; ++j) {
                mn[j] = std::min(lmn[j], rmn[j]);
                mx[j] = std::max(lmx[j], rmx[j]);
            }
            (void)pool_->deallocate(lh);
            (void)pool_->deallocate(rh);
            Node& node_ref = pool_->get(node_h);
            node_ref.left_child = Handle{};
            node_ref.right_child = Handle{};
            node_ref.is_leaf = true;
            return;
        }

        std::vector<Handle> children(branching_factor_);
        std::memcpy(
            children.data(), multi_children_ptr(node_h), branching_factor_ * sizeof(Handle));
        for (Handle ch : children) {
            unbuild_subtree_unlocked(ch);
        }

        double* mn = bbox_min_ptr(node_h);
        double* mx = bbox_max_ptr(node_h);
        constexpr double kPosInf = std::numeric_limits<double>::infinity();
        constexpr double kNegInf = -std::numeric_limits<double>::infinity();
        std::fill_n(mn, dim_, kPosInf);
        std::fill_n(mx, dim_, kNegInf);
        for (Handle ch : children) {
            const double* cmn = bbox_min_ptr(ch);
            const double* cmx = bbox_max_ptr(ch);
            for (std::size_t j = 0; j < dim_; ++j) {
                if (cmn[j] < mn[j]) mn[j] = cmn[j];
                if (cmx[j] > mx[j]) mx[j] = cmx[j];
            }
        }
        for (Handle ch : children) {
            (void)pool_->deallocate(ch);
        }
        Node& node_ref = pool_->get(node_h);
        node_ref.is_leaf = true;
    }

    template <IRng Rng>
    std::pair<bool, Handle> unlearn_one_tree_unlocked(
        TreeState& tree, const double* xp, Rng& rng, bool selected) {
        // Preserve upstream RNG draw-order parity even when not selected.
        (void)rng.uniform();
        if (!selected) {
            return {false, Handle{}};
        }
        if (tree.data_size > 0) {
            tree.data_size -= 1;
        }
        tree.depth_limit = path_length(static_cast<double>(tree.data_size), max_leaf_samples_, inv_log_);
        tree.settled_limit = std::min(
            tree.settled_limit, static_cast<std::size_t>(std::ceil(tree.depth_limit)));

        Handle curr_h = tree.root;
        if (!curr_h.valid()) {
            return {false, Handle{}};
        }
        for (;;) {
            Node& u = pool_->get(curr_h);
            if (u.data_size > 0) {
                u.data_size -= 1;
            }
            if (u.is_leaf) {
                return {false, curr_h};
            }
            if (u.data_size < u.threshold) {
                unbuild_subtree_unlocked(curr_h);
                return {true, Handle{}};
            }
            curr_h = child_at(u, curr_h, route_child_index(u, curr_h, xp));
        }
    }

    void pack_tree_unlocked(std::size_t t_idx) {
        TreeState& tree = trees_[t_idx];
        PackedTree& pt = packed_trees_[t_idx];
        if (!tree.root.valid()) {
            tree.max_depth = 0;
            tree.node_count = 0;
            pt.features.assign(1, -1);
            pt.thresholds.assign(1, 0.0);
            pt.left.assign(1, 0);
            pt.right.assign(1, 0);
            pt.leaf_pl.assign(1, 0.0);
            return;
        }

        std::vector<Handle> nodes;
        std::vector<Handle> stack;
        stack.push_back(tree.root);
        std::size_t max_d = 0;
        while (!stack.empty()) {
            const Handle h = stack.back();
            stack.pop_back();
            Node& u = pool_->get(h);
            u.slot = static_cast<std::uint32_t>(nodes.size());
            nodes.push_back(h);
            if (u.depth > max_d) {
                max_d = u.depth;
            }
            if (!u.is_leaf) {
                stack.push_back(u.right_child);
                stack.push_back(u.left_child);
            }
        }

        const std::size_t nc = nodes.size();
        tree.max_depth = max_d;
        tree.node_count = nc;
        pt.features.resize(nc);
        pt.thresholds.resize(nc);
        pt.left.resize(nc);
        pt.right.resize(nc);
        pt.leaf_pl.resize(nc);

        for (std::size_t s = 0; s < nc; ++s) {
            const Node& u = pool_->get(nodes[s]);
            if (u.is_leaf) {
                pt.features[s] = -1;
                pt.thresholds[s] = 0.0;
                pt.left[s] = static_cast<std::int32_t>(s);
                pt.right[s] = static_cast<std::int32_t>(s);
                pt.leaf_pl[s] =
                    static_cast<double>(u.depth) +
                    path_length(static_cast<double>(u.data_size), max_leaf_samples_, inv_log_);
            } else {
                pt.features[s] = static_cast<std::int32_t>(u.dim);
                pt.thresholds[s] = u.split_val;
                pt.left[s] = static_cast<std::int32_t>(pool_->get(u.left_child).slot);
                pt.right[s] = static_cast<std::int32_t>(pool_->get(u.right_child).slot);
                pt.leaf_pl[s] = 0.0;
            }
        }
    }

    void update_packed_leaf_unlocked(std::size_t t_idx, bool changed, Handle leaf_h) {
        if (changed) {
            pack_tree_unlocked(t_idx);
            return;
        }
        if (leaf_h.valid()) {
            const Node& leaf = pool_->get(leaf_h);
            packed_trees_[t_idx].leaf_pl[leaf.slot] =
                static_cast<double>(leaf.depth) +
                path_length(static_cast<double>(leaf.data_size), max_leaf_samples_, inv_log_);
        }
    }

    template <IRng Rng>
    void fit_partial_unlocked(std::span<const double> x, Rng& rng) {
        if (x.empty()) {
            throw SadException(SadError::InvalidArgument, "OnlineIsolationForest input cannot be empty");
        }
        validate_finite_span(x);
        if (dim_ == 0) {
            init_dimension_unlocked(x.size());
        } else if (x.size() != dim_) {
            throw SadException(SadError::DimensionMismatch, "OnlineIsolationForest input dimension mismatch");
        }

        const std::size_t win_cap = window_size_ + 1;
        const std::size_t write_slot = (win_head_ + win_count_) % win_cap;
        double* dst_x = window_data_.data() + write_slot * dim_;
        std::memcpy(dst_x, x.data(), dim_ * sizeof(double));
        std::uint8_t* dst_sel =
            (subsample_ < 1.0) ? (window_selected_.data() + write_slot * num_trees_) : nullptr;

        const bool binary = (branching_factor_ == 2);
        for (std::size_t t = 0; t < num_trees_; ++t) {
            const LearnResult lr = learn_one_tree_unlocked(trees_[t], dst_x, rng);
            if (dst_sel != nullptr) {
                dst_sel[t] = lr.selected ? 1u : 0u;
            }
            if (binary && lr.selected) {
                update_packed_leaf_unlocked(t, lr.changed, lr.touched_leaf);
            }
        }
        ++win_count_;

        if (win_count_ > window_size_) {
            const std::size_t old_slot = win_head_;
            const double* old_x = window_data_.data() + old_slot * dim_;
            const std::uint8_t* old_sel =
                (subsample_ < 1.0) ? (window_selected_.data() + old_slot * num_trees_) : nullptr;
            win_head_ = (win_head_ + 1) % win_cap;
            --win_count_;

            for (std::size_t t = 0; t < num_trees_; ++t) {
                const bool was_sel = (old_sel != nullptr) ? (old_sel[t] != 0u) : true;
                const auto [changed, leaf] =
                    unlearn_one_tree_unlocked(trees_[t], old_x, rng, was_sel);
                if (binary && was_sel) {
                    update_packed_leaf_unlocked(t, changed, leaf);
                }
            }
        }

        normalization_ = path_length(
            static_cast<double>(win_count_) * subsample_, max_leaf_samples_, inv_log_);
    }

    [[nodiscard]] double score_partial_checked_unlocked(std::span<const double> x) const {
        if (x.empty()) {
            throw SadException(SadError::InvalidArgument, "OnlineIsolationForest input cannot be empty");
        }
        validate_finite_span(x);
        if (dim_ != 0 && x.size() != dim_) {
            throw SadException(SadError::DimensionMismatch, "OnlineIsolationForest input dimension mismatch");
        }
        if (win_count_ == 0) {
            return 0.0;
        }
        return score_point_threadsafe_unlocked(x.data());
    }

    [[nodiscard]] double score_point_threadsafe_unlocked(const double* xp) const noexcept {
        double depth_sum = 0.0;
        if (branching_factor_ == 2) {
            for (std::size_t t = 0; t < num_trees_; ++t) {
                const TreeState& tree = trees_[t];
                if (!tree.root.valid()) {
                    continue;
                }
                const PackedTree& pt = packed_trees_[t];
                std::int32_t s = 0;
                for (;;) {
                    const std::int32_t feat = pt.features[static_cast<std::size_t>(s)];
                    if (feat < 0) {
                        depth_sum += pt.leaf_pl[static_cast<std::size_t>(s)];
                        break;
                    }
                    s = (xp[feat] >= pt.thresholds[static_cast<std::size_t>(s)])
                            ? pt.right[static_cast<std::size_t>(s)]
                            : pt.left[static_cast<std::size_t>(s)];
                }
            }
        } else {
            for (std::size_t t = 0; t < num_trees_; ++t) {
                Handle curr_h = trees_[t].root;
                if (!curr_h.valid()) {
                    continue;
                }
                for (;;) {
                    const Node& u = pool_->get(curr_h);
                    if (u.is_leaf) {
                        depth_sum +=
                            static_cast<double>(u.depth) +
                            path_length(static_cast<double>(u.data_size), max_leaf_samples_, inv_log_);
                        break;
                    }
                    curr_h = child_at(u, curr_h, route_child_index(u, curr_h, xp));
                }
            }
        }

        const double avg_depth = depth_sum / static_cast<double>(num_trees_);
        constexpr double eps = std::numeric_limits<double>::epsilon();
        return std::pow(2.0, -avg_depth / (normalization_ + eps));
    }

    void validate_batch_args(const double* X, std::size_t n, std::size_t d) const {
        if (X == nullptr) {
            throw SadException(SadError::InvalidArgument, "OnlineIsolationForest batch input pointer is null");
        }
        if (d == 0) {
            throw SadException(SadError::InvalidArgument, "OnlineIsolationForest batch dimension must be >= 1");
        }
        if (dim_ != 0 && d != dim_) {
            throw SadException(SadError::DimensionMismatch, "OnlineIsolationForest batch dimension mismatch");
        }
        std::size_t total = 0;
        if (!checked_mul(n, d, total)) {
            throw SadException(SadError::Overflow, "OnlineIsolationForest batch size overflow");
        }
        validate_finite_span(std::span<const double>(X, total));
    }

    void commit_from_unlocked(OnlineIsolationForest&& other) noexcept {
        num_trees_ = other.num_trees_;
        max_leaf_samples_ = other.max_leaf_samples_;
        window_size_ = other.window_size_;
        growth_criterion_ = other.growth_criterion_;
        subsample_ = other.subsample_;
        branching_factor_ = other.branching_factor_;
        seed_ = other.seed_;
        max_bytes_ = other.max_bytes_;
        inv_log_ = other.inv_log_;
        dim_ = other.dim_;
        normalization_ = other.normalization_;
        rng_ = other.rng_;

        pool_ = std::move(other.pool_);
        companion_cap_ = other.companion_cap_;
        bbox_min_ = std::move(other.bbox_min_);
        bbox_max_ = std::move(other.bbox_max_);
        multi_children_ = std::move(other.multi_children_);
        multi_splits_ = std::move(other.multi_splits_);

        trees_ = std::move(other.trees_);
        packed_trees_ = std::move(other.packed_trees_);

        window_data_ = std::move(other.window_data_);
        window_selected_ = std::move(other.window_selected_);
        win_head_ = other.win_head_;
        win_count_ = other.win_count_;

        scratch_ = std::move(other.scratch_);
    }

    std::size_t num_trees_ = 100;
    std::size_t max_leaf_samples_ = 32;
    std::size_t window_size_ = 2048;
    GrowthCriterion growth_criterion_ = GrowthCriterion::Adaptive;
    double subsample_ = 1.0;
    std::size_t branching_factor_ = 2;
    std::uint64_t seed_ = 0;
    std::size_t max_bytes_ = kDefaultMaxBytes;
    double inv_log_ = 0.0;

    std::size_t dim_ = 0;
    double normalization_ = 0.0;
    Pcg64Rng rng_;

    std::unique_ptr<SlabPool<Node>> pool_;
    std::size_t companion_cap_ = 0;
    AlignedBuffer<double> bbox_min_;
    AlignedBuffer<double> bbox_max_;
    AlignedBuffer<Handle> multi_children_;
    AlignedBuffer<double> multi_splits_;

    std::vector<TreeState> trees_;
    std::vector<PackedTree> packed_trees_;

    AlignedBuffer<double> window_data_;
    AlignedBuffer<std::uint8_t> window_selected_;
    std::size_t win_head_ = 0;
    std::size_t win_count_ = 0;

    mutable ScratchArena scratch_;
    mutable BusyFlag busy_;
};

}  // namespace sad::models
