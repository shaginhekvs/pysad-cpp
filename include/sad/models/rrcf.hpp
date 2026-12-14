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
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace sad::models {

class RobustRandomCutForest {
public:
    static constexpr std::uint32_t kModelTag = 0x52524346u;  // 'RRCF'
    static constexpr std::uint32_t kSchemaVersion = 1u;

    struct Node {
        Handle left{};
        Handle right{};
        Handle parent{};
        Handle sibling{};
        std::int32_t dim = -1;
        std::int32_t count = 0;
        double cut = 0.0;
    };

    struct HeapEntry {
        double key = 0.0;
        std::uint64_t idx = 0;
        Handle leaf{};
    };

    explicit RobustRandomCutForest(
        std::size_t num_trees = 100,
        std::size_t shingle_size = 1,
        std::size_t tree_size = 256,
        double time_decay = 0.0,
        std::uint64_t seed = 0,
        std::size_t max_bytes = kDefaultMaxBytes)
        : num_trees_(num_trees),
          shingle_size_(shingle_size),
          tree_size_(tree_size),
          time_decay_(time_decay),
          seed_(seed),
          max_bytes_(max_bytes),
          rng_(seed),
          pool_(std::make_unique<SlabPool<Node>>(1024, max_bytes)),
          roots_(max_bytes),
          bbox_low_(max_bytes),
          bbox_high_(max_bytes),
          heaps_(max_bytes),
          heap_sizes_(max_bytes),
          min_keys_(max_bytes),
          shingle_ring_(max_bytes),
          scratch_(initial_scratch_bytes(num_trees, max_bytes), max_bytes) {
        if (num_trees_ == 0) {
            throw SadException(SadError::InvalidArgument, "RRCF num_trees must be >= 1");
        }
        if (shingle_size_ == 0) {
            throw SadException(SadError::InvalidArgument, "RRCF shingle_size must be >= 1");
        }
        if (tree_size_ == 0) {
            throw SadException(SadError::InvalidArgument, "RRCF tree_size must be >= 1");
        }
        if (!std::isfinite(time_decay_)) {
            throw SadException(SadError::InvalidArgument, "RRCF time_decay must be finite");
        }

        std::size_t total_heap = 0;
        std::size_t heap_bytes = 0;
        if (!checked_mul(num_trees_, tree_size_, total_heap) ||
            !checked_mul(total_heap, sizeof(HeapEntry), heap_bytes)) {
            throw SadException(SadError::Overflow, "RRCF heap allocation overflow");
        }
        if (heap_bytes > max_bytes_) {
            throw SadException(SadError::OutOfMemory, "RRCF heaps exceed max_bytes ceiling");
        }

        roots_.resize(num_trees_);
        for (std::size_t t = 0; t < num_trees_; ++t) {
            roots_[t] = Handle{};
        }
        heaps_.resize(total_heap);
        heap_sizes_.resize(num_trees_);
        min_keys_.resize(num_trees_);
        for (std::size_t t = 0; t < num_trees_; ++t) {
            heap_sizes_[t] = 0;
            min_keys_[t] = -std::numeric_limits<double>::infinity();
        }
    }

    template <IRng Rng>
    void fit_partial_with_rng(std::span<const double> x, Rng& rng) {
        BusyGuard guard(busy_);
        fit_partial_unlocked(x, rng);
    }

    template <IRng Rng>
    [[nodiscard]] double score_partial_with_rng(std::span<const double> x, Rng& rng) const {
        BusyGuard guard(busy_);
        return score_partial_unlocked(x, rng);
    }

    void fit_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        fit_partial_unlocked(x, rng_);
    }

    // Scores without mutating trees or advancing the internal RNG state.
    [[nodiscard]] double score_partial(std::span<const double> x) const {
        BusyGuard guard(busy_);
        struct RngRestore {
            Pcg64Rng& r;
            Pcg64Rng::State saved;
            ~RngRestore() noexcept {
                try {
                    r.restore_state(saved);
                } catch (...) {
                }
            }
        } restore_guard{rng_, rng_.save_state()};
        return score_partial_unlocked(x, rng_);
    }

    [[nodiscard]] double fit_score_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        double score = 0.0;
        {
            const auto saved = rng_.save_state();
            try {
                score = score_partial_unlocked(x, rng_);
            } catch (...) {
                rng_.restore_state(saved);
                throw;
            }
            rng_.restore_state(saved);
        }
        fit_partial_unlocked(x, rng_);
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
            throw SadException(SadError::InvalidArgument, "RRCF fit_score_batch null pointer");
        }
        if (d == 0) {
            throw SadException(SadError::InvalidArgument, "RRCF input dimension must be >= 1");
        }
        std::size_t total_elems = 0;
        if (!checked_mul(n, d, total_elems)) {
            throw SadException(SadError::Overflow, "RRCF batch size overflow");
        }
        validate_finite_span(std::span<const double>(X, total_elems));

        for (std::size_t i = 0; i < n; ++i) {
            const std::span<const double> row(X + i * d, d);
            const auto saved = rng_.save_state();
            try {
                out_scores[i] = score_partial_unlocked(row, rng_);
            } catch (...) {
                rng_.restore_state(saved);
                throw;
            }
            rng_.restore_state(saved);
            fit_partial_unlocked(row, rng_);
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
        if (X == nullptr || out_scores == nullptr) {
            throw SadException(SadError::InvalidArgument, "RRCF score_batch null pointer");
        }
        if (d == 0) {
            throw SadException(SadError::InvalidArgument, "RRCF input dimension must be >= 1");
        }
        std::size_t total_elems = 0;
        if (!checked_mul(n, d, total_elems)) {
            throw SadException(SadError::Overflow, "RRCF batch size overflow");
        }
        validate_finite_span(std::span<const double>(X, total_elems));

        const auto saved = rng_.save_state();
        try {
            for (std::size_t i = 0; i < n; ++i) {
                rng_.restore_state(saved);
                out_scores[i] = score_partial_unlocked(std::span<const double>(X + i * d, d), rng_);
            }
        } catch (...) {
            rng_.restore_state(saved);
            throw;
        }
        rng_.restore_state(saved);
    }

    [[nodiscard]] std::vector<std::uint8_t> save_snapshot() const {
        BusyGuard guard(busy_);
        SnapshotWriter writer(kSchemaVersion);
        writer.write_u32(kModelTag);
        writer.write_u64(static_cast<std::uint64_t>(num_trees_));
        writer.write_u64(static_cast<std::uint64_t>(shingle_size_));
        writer.write_u64(static_cast<std::uint64_t>(tree_size_));
        writer.write_f64(time_decay_);
        writer.write_u64(seed_);
        writer.write_u64(index_);
        writer.write_bool(all_heaps_full_);
        writer.write_u64(static_cast<std::uint64_t>(input_dim_));
        writer.write_u64(static_cast<std::uint64_t>(shingle_dim_));
        writer.write_u64(static_cast<std::uint64_t>(shingle_count_));
        writer.write_u64(static_cast<std::uint64_t>(shingle_head_));

        // Shingler ring buffer in chronological oldest-first order.
        std::vector<double> shingle_data;
        if (shingle_size_ > 1 && shingle_count_ > 0) {
            shingle_data.reserve(shingle_count_ * input_dim_);
            const std::size_t cap = shingle_size_ - 1;
            const std::size_t start = (shingle_count_ < cap) ? 0ULL : shingle_head_;
            for (std::size_t i = 0; i < shingle_count_; ++i) {
                const std::size_t slot = (start + i) % cap;
                const double* p = shingle_ring_.data() + slot * input_dim_;
                shingle_data.insert(shingle_data.end(), p, p + input_dim_);
            }
        }
        writer.write_vector(shingle_data);

        // RNG state.
        const auto st = rng_.save_state();
        writer.write_u64(st.state_hi);
        writer.write_u64(st.state_lo);
        writer.write_u64(st.inc_hi);
        writer.write_u64(st.inc_lo);
        writer.write_f64(st.spare);
        writer.write_bool(st.has_spare);

        // Assign dense node IDs 0..N-1 to all reachable nodes across trees.
        const std::size_t pool_cap = pool_->capacity();
        std::vector<std::uint32_t> slot_to_dense(pool_cap, kInvalidIndex);
        std::vector<Handle> dense_handles;
        dense_handles.reserve(pool_->live_count());

        std::vector<std::uint32_t> root_dense(num_trees_, kInvalidIndex);
        std::vector<Handle> stack;
        stack.reserve(128);

        for (std::size_t t = 0; t < num_trees_; ++t) {
            if (!roots_[t].valid()) {
                continue;
            }
            stack.push_back(roots_[t]);
            while (!stack.empty()) {
                const Handle h = stack.back();
                stack.pop_back();
                if (slot_to_dense[h.idx] != kInvalidIndex) {
                    continue;
                }
                const std::uint32_t did = static_cast<std::uint32_t>(dense_handles.size());
                slot_to_dense[h.idx] = did;
                dense_handles.push_back(h);
                const Node& nd = pool_->get(h);
                if (nd.right.valid()) stack.push_back(nd.right);
                if (nd.left.valid()) stack.push_back(nd.left);
            }
            root_dense[t] = slot_to_dense[roots_[t].idx];
        }

        const std::size_t n_nodes = dense_handles.size();
        writer.write_u64(static_cast<std::uint64_t>(n_nodes));
        writer.write_vector(root_dense);

        std::vector<std::uint32_t> left(n_nodes, kInvalidIndex);
        std::vector<std::uint32_t> right(n_nodes, kInvalidIndex);
        std::vector<std::uint32_t> parent(n_nodes, kInvalidIndex);
        std::vector<std::uint32_t> sibling(n_nodes, kInvalidIndex);
        std::vector<std::int32_t> dim(n_nodes, -1);
        std::vector<std::int32_t> count(n_nodes, 0);
        std::vector<double> cut(n_nodes, 0.0);
        std::vector<double> b_lo(n_nodes * shingle_dim_, 0.0);
        std::vector<double> b_hi(n_nodes * shingle_dim_, 0.0);

        for (std::size_t i = 0; i < n_nodes; ++i) {
            const Handle h = dense_handles[i];
            const Node& nd = pool_->get(h);
            left[i] = nd.left.valid() ? slot_to_dense[nd.left.idx] : kInvalidIndex;
            right[i] = nd.right.valid() ? slot_to_dense[nd.right.idx] : kInvalidIndex;
            parent[i] = nd.parent.valid() ? slot_to_dense[nd.parent.idx] : kInvalidIndex;
            sibling[i] = nd.sibling.valid() ? slot_to_dense[nd.sibling.idx] : kInvalidIndex;
            dim[i] = nd.dim;
            count[i] = nd.count;
            cut[i] = nd.cut;
            if (shingle_dim_ > 0) {
                std::memcpy(
                    b_lo.data() + i * shingle_dim_,
                    bbox_low_ptr(h.idx),
                    shingle_dim_ * sizeof(double));
                std::memcpy(
                    b_hi.data() + i * shingle_dim_,
                    bbox_high_ptr(h.idx),
                    shingle_dim_ * sizeof(double));
            }
        }

        writer.write_vector(left);
        writer.write_vector(right);
        writer.write_vector(parent);
        writer.write_vector(sibling);
        writer.write_vector(dim);
        writer.write_vector(count);
        writer.write_vector(cut);
        writer.write_vector(b_lo);
        writer.write_vector(b_hi);

        // Per-tree heaps.
        for (std::size_t t = 0; t < num_trees_; ++t) {
            const std::size_t hs = heap_sizes_[t];
            writer.write_u64(static_cast<std::uint64_t>(hs));
            const HeapEntry* hbase = heaps_.data() + t * tree_size_;
            for (std::size_t k = 0; k < hs; ++k) {
                writer.write_f64(hbase[k].key);
                writer.write_u64(hbase[k].idx);
                const std::uint32_t leaf_d =
                    hbase[k].leaf.valid() ? slot_to_dense[hbase[k].leaf.idx] : kInvalidIndex;
                writer.write_u32(leaf_d);
            }
        }

        return writer.finalize();
    }

    void load_snapshot(std::span<const std::uint8_t> blob) {
        BusyGuard guard(busy_);
        SnapshotReader reader(blob, kSchemaVersion, kSchemaVersion);
        if (reader.read_u32() != kModelTag) {
            throw SadException(SadError::SerializationCorrupt, "Snapshot model tag is not RRCF");
        }

        const std::uint64_t nt64 = reader.read_u64();
        const std::uint64_t ss64 = reader.read_u64();
        const std::uint64_t ts64 = reader.read_u64();
        const double td = reader.read_f64_finite();
        const std::uint64_t seed = reader.read_u64();
        const std::uint64_t idx = reader.read_u64();
        const bool all_full = reader.read_bool();
        const std::uint64_t in_dim64 = reader.read_u64();
        const std::uint64_t sh_dim64 = reader.read_u64();
        const std::uint64_t sh_cnt64 = reader.read_u64();
        const std::uint64_t sh_head64 = reader.read_u64();

        if (nt64 == 0 || ss64 == 0 || ts64 == 0) {
            throw SadException(SadError::SerializationCorrupt, "RRCF snapshot has zero parameter");
        }
        const std::size_t nt = static_cast<std::size_t>(nt64);
        const std::size_t ss = static_cast<std::size_t>(ss64);
        const std::size_t ts = static_cast<std::size_t>(ts64);
        const std::size_t in_dim = static_cast<std::size_t>(in_dim64);
        const std::size_t sh_dim = static_cast<std::size_t>(sh_dim64);
        const std::size_t sh_cnt = static_cast<std::size_t>(sh_cnt64);

        if (sh_cnt > ss - 1) {
            throw SadException(SadError::SerializationCorrupt, "RRCF snapshot shingle_count out of range");
        }
        if (ss > 1 && sh_head64 >= ss - 1) {
            throw SadException(SadError::SerializationCorrupt, "RRCF snapshot shingle_head out of range");
        }
        if (sh_dim != 0) {
            std::size_t expected_sh = 0;
            if (!checked_mul(ss, in_dim, expected_sh) || expected_sh != sh_dim) {
                throw SadException(SadError::SerializationCorrupt, "RRCF snapshot shingle_dim mismatch");
            }
        }

        const auto shingle_data = reader.read_vector<double>(16ULL * 1024ULL * 1024ULL);
        std::size_t expected_sh_data = 0;
        if (!checked_mul(sh_cnt, in_dim, expected_sh_data) ||
            shingle_data.size() != expected_sh_data) {
            throw SadException(SadError::SerializationCorrupt, "RRCF snapshot shingle data length mismatch");
        }
        validate_finite_span(shingle_data);

        Pcg64Rng::State rng_st{};
        rng_st.state_hi = reader.read_u64();
        rng_st.state_lo = reader.read_u64();
        rng_st.inc_hi = reader.read_u64();
        rng_st.inc_lo = reader.read_u64();
        rng_st.spare = reader.read_f64();
        rng_st.has_spare = reader.read_bool();
        if (rng_st.has_spare && !std::isfinite(rng_st.spare)) {
            throw SadException(SadError::SerializationCorrupt, "RRCF snapshot non-finite RNG spare");
        }

        const std::uint64_t n_nodes64 = reader.read_u64();
        std::size_t max_allowed_nodes = 0;
        if (!checked_mul(nt, 2 * ts + 2, max_allowed_nodes) ||
            n_nodes64 > static_cast<std::uint64_t>(max_allowed_nodes)) {
            throw SadException(SadError::SerializationCorrupt, "RRCF snapshot node count exceeds tree_size bound");
        }
        const std::size_t n_nodes = static_cast<std::size_t>(n_nodes64);

        const auto root_dense = reader.read_vector<std::uint32_t>(nt);
        if (root_dense.size() != nt) {
            throw SadException(SadError::SerializationCorrupt, "RRCF snapshot roots length mismatch");
        }

        const auto left = reader.read_vector<std::uint32_t>(n_nodes);
        const auto right = reader.read_vector<std::uint32_t>(n_nodes);
        const auto parent = reader.read_vector<std::uint32_t>(n_nodes);
        const auto sibling = reader.read_vector<std::uint32_t>(n_nodes);
        const auto dim = reader.read_vector<std::int32_t>(n_nodes);
        const auto count = reader.read_vector<std::int32_t>(n_nodes);
        const auto cut = reader.read_vector<double>(n_nodes);

        std::size_t bbox_elems = 0;
        if (!checked_mul(n_nodes, sh_dim, bbox_elems)) {
            throw SadException(SadError::Overflow, "RRCF snapshot bbox size overflow");
        }
        const auto b_lo = reader.read_vector<double>(bbox_elems);
        const auto b_hi = reader.read_vector<double>(bbox_elems);

        if (left.size() != n_nodes || right.size() != n_nodes || parent.size() != n_nodes ||
            sibling.size() != n_nodes || dim.size() != n_nodes || count.size() != n_nodes ||
            cut.size() != n_nodes || b_lo.size() != bbox_elems || b_hi.size() != bbox_elems) {
            throw SadException(SadError::SerializationCorrupt, "RRCF snapshot node array length mismatch");
        }
        if (n_nodes > 0 && sh_dim == 0) {
            throw SadException(SadError::SerializationCorrupt, "RRCF snapshot has nodes with shingle_dim=0");
        }
        validate_finite_span(cut);
        validate_finite_span(b_lo);
        validate_finite_span(b_hi);

        // Validate every tree with O(N) iterative DFS (bounds + acyclicity + depth <= kMaxTreeDepth)
        // AND prove disjoint ownership across trees!
        std::vector<std::int32_t> owner_tree(n_nodes, -1);
        std::size_t total_reachable = 0;
        for (std::size_t t = 0; t < nt; ++t) {
            const std::size_t reach =
                validate_binary_tree_acyclic(left, right, root_dense[t], kMaxTreeDepth);
            total_reachable += reach;
            if (root_dense[t] == kInvalidIndex) {
                continue;
            }
            if (parent[root_dense[t]] != kInvalidIndex || sibling[root_dense[t]] != kInvalidIndex) {
                throw SadException(SadError::SerializationCorrupt, "RRCF root has invalid parent/sibling");
            }
            std::vector<std::uint32_t> stk;
            stk.push_back(root_dense[t]);
            while (!stk.empty()) {
                const std::uint32_t u = stk.back();
                stk.pop_back();
                if (owner_tree[u] != -1) {
                    throw SadException(SadError::CycleDetected, "RRCF node shared across trees");
                }
                owner_tree[u] = static_cast<std::int32_t>(t);
                const std::uint32_t lc = left[u];
                const std::uint32_t rc = right[u];
                const bool has_l = (lc != kInvalidIndex);
                const bool has_r = (rc != kInvalidIndex);
                if (has_l != has_r) {
                    throw SadException(SadError::SerializationCorrupt, "RRCF node has only one child");
                }
                if (has_l) {
                    if (dim[u] < 0 || static_cast<std::size_t>(dim[u]) >= sh_dim) {
                        throw SadException(SadError::SerializationCorrupt, "RRCF internal node dim OOB");
                    }
                    if (parent[lc] != u || parent[rc] != u || sibling[lc] != rc || sibling[rc] != lc) {
                        throw SadException(SadError::SerializationCorrupt, "RRCF broken parent/sibling link");
                    }
                    if (count[u] <= 0 || count[lc] <= 0 || count[rc] <= 0 ||
                        count[u] != count[lc] + count[rc]) {
                        throw SadException(SadError::SerializationCorrupt, "RRCF invalid internal count");
                    }
                    stk.push_back(lc);
                    stk.push_back(rc);
                } else {
                    if (dim[u] != -1 || count[u] <= 0) {
                        throw SadException(SadError::SerializationCorrupt, "RRCF invalid leaf metadata");
                    }
                }
                for (std::size_t j = 0; j < sh_dim; ++j) {
                    if (b_lo[static_cast<std::size_t>(u) * sh_dim + j] >
                        b_hi[static_cast<std::size_t>(u) * sh_dim + j]) {
                        throw SadException(SadError::SerializationCorrupt, "RRCF inverted bounding box");
                    }
                }
            }
        }
        if (total_reachable != n_nodes) {
            throw SadException(SadError::SerializationCorrupt, "RRCF snapshot has unreachable orphan nodes");
        }

        // Build validated temporary model before committing.
        RobustRandomCutForest tmp(nt, ss, ts, td, seed, max_bytes_);
        tmp.index_ = idx;
        tmp.all_heaps_full_ = all_full;
        tmp.rng_.restore_state(rng_st);

        if (in_dim > 0) {
            tmp.init_shingler_unlocked(in_dim);
            if (ss > 1 && sh_cnt > 0) {
                std::memcpy(
                    tmp.shingle_ring_.data(),
                    shingle_data.data(),
                    sh_cnt * in_dim * sizeof(double));
                tmp.shingle_count_ = sh_cnt;
                tmp.shingle_head_ = (sh_cnt < ss - 1) ? sh_cnt : 0ULL;
            }
        }
        if (sh_dim > 0) {
            tmp.ensure_forest_allocated_unlocked(sh_dim);
        }

        // Allocate nodes in tmp.pool_ and map dense ID -> Handle.
        std::vector<Handle> dense_to_handle(n_nodes);
        for (std::size_t i = 0; i < n_nodes; ++i) {
            dense_to_handle[i] = tmp.pool_->allocate();
        }
        for (std::size_t i = 0; i < n_nodes; ++i) {
            Node& nd = tmp.pool_->get(dense_to_handle[i]);
            nd.left = (left[i] != kInvalidIndex) ? dense_to_handle[left[i]] : Handle{};
            nd.right = (right[i] != kInvalidIndex) ? dense_to_handle[right[i]] : Handle{};
            nd.parent = (parent[i] != kInvalidIndex) ? dense_to_handle[parent[i]] : Handle{};
            nd.sibling = (sibling[i] != kInvalidIndex) ? dense_to_handle[sibling[i]] : Handle{};
            nd.dim = dim[i];
            nd.count = count[i];
            nd.cut = cut[i];
            if (sh_dim > 0) {
                std::memcpy(
                    tmp.bbox_low_ptr(dense_to_handle[i].idx),
                    b_lo.data() + i * sh_dim,
                    sh_dim * sizeof(double));
                std::memcpy(
                    tmp.bbox_high_ptr(dense_to_handle[i].idx),
                    b_hi.data() + i * sh_dim,
                    sh_dim * sizeof(double));
            }
        }
        for (std::size_t t = 0; t < nt; ++t) {
            tmp.roots_[t] = (root_dense[t] != kInvalidIndex) ? dense_to_handle[root_dense[t]] : Handle{};
        }

        // Read and validate per-tree heaps.
        for (std::size_t t = 0; t < nt; ++t) {
            const std::uint64_t hs64 = reader.read_u64();
            if (hs64 > static_cast<std::uint64_t>(ts)) {
                throw SadException(SadError::SerializationCorrupt, "RRCF snapshot heap size exceeds tree_size");
            }
            const std::size_t hs = static_cast<std::size_t>(hs64);
            tmp.heap_sizes_[t] = hs;
            HeapEntry* hbase = tmp.heaps_.data() + t * ts;
            for (std::size_t k = 0; k < hs; ++k) {
                const double key = reader.read_f64_finite();
                const std::uint64_t eidx = reader.read_u64();
                const std::uint32_t leaf_d = reader.read_u32();
                if (leaf_d >= n_nodes ||
                    owner_tree[leaf_d] != static_cast<std::int32_t>(t) ||
                    left[leaf_d] != kInvalidIndex || right[leaf_d] != kInvalidIndex) {
                    throw SadException(
                        SadError::SerializationCorrupt,
                        "RRCF snapshot heap leaf reference invalid");
                }
                hbase[k] = HeapEntry{key, eidx, dense_to_handle[leaf_d]};
            }
            if (hs == ts) {
                tmp.min_keys_[t] = hbase[0].key;
            }
        }

        reader.verify_exhausted();
        commit_from_unlocked(std::move(tmp));
    }

    [[nodiscard]] std::size_t num_trees() const noexcept { return num_trees_; }
    [[nodiscard]] std::size_t shingle_size() const noexcept { return shingle_size_; }
    [[nodiscard]] std::size_t tree_size() const noexcept { return tree_size_; }
    [[nodiscard]] double time_decay() const noexcept { return time_decay_; }
    [[nodiscard]] std::uint64_t index() const noexcept { return index_; }
    [[nodiscard]] std::size_t live_nodes() const noexcept { return pool_->live_count(); }

private:
    static std::size_t initial_scratch_bytes(std::size_t num_trees, std::size_t max_bytes) {
        std::size_t need = 256ULL * 1024ULL;
        const std::size_t per_tree = 12 * sizeof(Handle) + 8 * sizeof(std::uint32_t) + 4 * sizeof(double);
        std::size_t scaled = 0;
        if (checked_mul(num_trees, per_tree, scaled)) {
            std::size_t with_pad = 0;
            if (checked_add(scaled, static_cast<std::size_t>(64ULL * 1024ULL), with_pad)) {
                need = std::max<std::size_t>(need, with_pad);
            }
        }
        return std::min(need, max_bytes);
    }

    static bool heap_less(const HeapEntry& a, const HeapEntry& b) noexcept {
        return (a.key < b.key) || (a.key == b.key && a.idx < b.idx);
    }

    void heap_sift_up(std::size_t t, std::size_t pos) noexcept {
        HeapEntry* h = heaps_.data() + t * tree_size_;
        while (pos > 0) {
            const std::size_t parent = (pos - 1) >> 1u;
            if (heap_less(h[pos], h[parent])) {
                std::swap(h[pos], h[parent]);
                pos = parent;
            } else {
                break;
            }
        }
    }

    void heap_sift_down(std::size_t t, std::size_t pos, std::size_t size) noexcept {
        HeapEntry* h = heaps_.data() + t * tree_size_;
        for (;;) {
            const std::size_t lc = 2 * pos + 1;
            const std::size_t rc = lc + 1;
            std::size_t smallest = pos;
            if (lc < size && heap_less(h[lc], h[smallest])) {
                smallest = lc;
            }
            if (rc < size && heap_less(h[rc], h[smallest])) {
                smallest = rc;
            }
            if (smallest == pos) {
                break;
            }
            std::swap(h[pos], h[smallest]);
            pos = smallest;
        }
    }

    void heap_push(std::size_t t, const HeapEntry& entry) noexcept {
        HeapEntry* h = heaps_.data() + t * tree_size_;
        const std::size_t pos = heap_sizes_[t];
        h[pos] = entry;
        heap_sizes_[t] = pos + 1;
        heap_sift_up(t, pos);
    }

    void heap_replace_root(std::size_t t, const HeapEntry& entry) noexcept {
        HeapEntry* h = heaps_.data() + t * tree_size_;
        h[0] = entry;
        heap_sift_down(t, 0, heap_sizes_[t]);
    }

    [[nodiscard]] double* bbox_low_ptr(std::uint32_t slot_idx) noexcept {
        return bbox_low_.data() + static_cast<std::size_t>(slot_idx) * shingle_dim_;
    }

    [[nodiscard]] const double* bbox_low_ptr(std::uint32_t slot_idx) const noexcept {
        return bbox_low_.data() + static_cast<std::size_t>(slot_idx) * shingle_dim_;
    }

    [[nodiscard]] double* bbox_high_ptr(std::uint32_t slot_idx) noexcept {
        return bbox_high_.data() + static_cast<std::size_t>(slot_idx) * shingle_dim_;
    }

    [[nodiscard]] const double* bbox_high_ptr(std::uint32_t slot_idx) const noexcept {
        return bbox_high_.data() + static_cast<std::size_t>(slot_idx) * shingle_dim_;
    }

    void init_shingler_unlocked(std::size_t d) {
        if (input_dim_ == 0) {
            input_dim_ = d;
            if (shingle_size_ > 1) {
                std::size_t ring_elems = 0;
                if (!checked_mul(shingle_size_ - 1, d, ring_elems)) {
                    throw SadException(SadError::Overflow, "RRCF shingle ring overflow");
                }
                shingle_ring_.resize(ring_elems);
            }
        } else if (input_dim_ != d) {
            throw SadException(
                SadError::DimensionMismatch,
                "RRCF expected " + std::to_string(input_dim_) +
                    " features, got " + std::to_string(d));
        }
    }

    void ensure_forest_allocated_unlocked(std::size_t sh_dim) {
        if (shingle_dim_ != 0) {
            return;
        }
        shingle_dim_ = sh_dim;

        std::size_t max_nodes = 0;
        if (!checked_mul(num_trees_, 2 * tree_size_ + 2, max_nodes)) {
            throw SadException(SadError::Overflow, "RRCF node capacity overflow");
        }
        pool_->reserve_slots(max_nodes);
        const std::size_t cap = pool_->capacity();

        std::size_t bbox_elems = 0;
        std::size_t bbox_bytes = 0;
        if (!checked_mul(cap, shingle_dim_, bbox_elems) ||
            !checked_mul(bbox_elems, 2 * sizeof(double), bbox_bytes)) {
            throw SadException(SadError::Overflow, "RRCF bbox allocation overflow");
        }
        if (bbox_bytes + pool_->bytes_allocated() > max_bytes_) {
            throw SadException(SadError::OutOfMemory, "RRCF forest exceeds max_bytes ceiling");
        }

        bbox_low_.resize(bbox_elems);
        bbox_high_.resize(bbox_elems);

        // Ensure scratch arena can hold shingle + span buffers + cut arrays without hot-path growth.
        const std::size_t needed_scratch =
            4 * shingle_dim_ * sizeof(double) +
            num_trees_ * (4 * sizeof(Handle) + 4 * sizeof(std::uint32_t) + 4 * sizeof(double)) +
            16 * kCacheLine;
        if (needed_scratch > scratch_.capacity_bytes()) {
            scratch_ = ScratchArena(needed_scratch, max_bytes_);
        }
    }

    [[nodiscard]] bool build_shingle_into_unlocked(
        std::span<const double> x, double* out_shingle) const {
        validate_finite_span(x);
        if (x.empty()) {
            throw SadException(SadError::InvalidArgument, "RRCF input vector cannot be empty");
        }
        if (input_dim_ != 0 && x.size() != input_dim_) {
            throw SadException(
                SadError::DimensionMismatch,
                "RRCF expected " + std::to_string(input_dim_) +
                    " features, got " + std::to_string(x.size()));
        }
        if (shingle_size_ == 1) {
            std::memcpy(out_shingle, x.data(), x.size() * sizeof(double));
            return true;
        }
        const std::size_t hist_cap = shingle_size_ - 1;
        if (shingle_count_ < hist_cap) {
            return false;
        }
        const std::size_t d = input_dim_;
        for (std::size_t i = 0; i < hist_cap; ++i) {
            const std::size_t slot = (shingle_head_ + i) % hist_cap;
            std::memcpy(
                out_shingle + i * d,
                shingle_ring_.data() + slot * d,
                d * sizeof(double));
        }
        std::memcpy(out_shingle + hist_cap * d, x.data(), d * sizeof(double));
        return true;
    }

    void push_shingle_unlocked(std::span<const double> x) {
        init_shingler_unlocked(x.size());
        if (shingle_size_ == 1) {
            return;
        }
        const std::size_t hist_cap = shingle_size_ - 1;
        const std::size_t d = input_dim_;
        if (shingle_count_ < hist_cap) {
            std::memcpy(shingle_ring_.data() + shingle_count_ * d, x.data(), d * sizeof(double));
            shingle_count_ += 1;
            if (shingle_count_ == hist_cap) {
                shingle_head_ = 0;
            }
        } else {
            std::memcpy(shingle_ring_.data() + shingle_head_ * d, x.data(), d * sizeof(double));
            shingle_head_ = (shingle_head_ + 1) % hist_cap;
        }
    }

    [[nodiscard]] Handle route_to_leaf_unlocked(Handle root, const double* point) const {
        Handle cur = root;
        for (;;) {
            const Node& nd = pool_->get(cur);
            if (nd.dim < 0) {
                return cur;
            }
            cur = (point[nd.dim] <= nd.cut) ? nd.left : nd.right;
        }
    }

    [[nodiscard]] bool is_exact_point_unlocked(Handle leaf, const double* point) const noexcept {
        const double* lo = bbox_low_ptr(leaf.idx);
        for (std::size_t j = 0; j < shingle_dim_; ++j) {
            if (lo[j] != point[j]) {
                return false;
            }
        }
        return true;
    }

    void update_counts_unlocked(Handle start, std::int32_t delta) {
        Handle cur = start;
        while (cur.valid()) {
            Node& nd = pool_->get(cur);
            nd.count += delta;
            cur = nd.parent;
        }
    }

    void forget_leaf_unlocked(std::size_t t, Handle leaf, double* evicted_pt_buf) {
        Node& lf = pool_->get(leaf);
        if (lf.count > 1) {
            update_counts_unlocked(leaf, -1);
            return;
        }

        // Copy point before deallocating leaf handle (no read-after-free).
        std::memcpy(evicted_pt_buf, bbox_low_ptr(leaf.idx), shingle_dim_ * sizeof(double));

        if (leaf == roots_[t]) {
            roots_[t] = Handle{};
            (void)pool_->deallocate(leaf);
            return;
        }

        const Handle p = lf.parent;
        const Handle sib = lf.sibling;
        if (p == roots_[t]) {
            Node& s_nd = pool_->get(sib);
            s_nd.parent = Handle{};
            s_nd.sibling = Handle{};
            roots_[t] = sib;
            (void)pool_->deallocate(leaf);
            (void)pool_->deallocate(p);
            return;
        }

        const Node& p_nd = pool_->get(p);
        const Handle gp = p_nd.parent;
        const Handle psib = p_nd.sibling;

        Node& s_nd = pool_->get(sib);
        s_nd.parent = gp;
        s_nd.sibling = psib;
        pool_->get(psib).sibling = sib;

        Node& gp_nd = pool_->get(gp);
        if (gp_nd.left == p) {
            gp_nd.left = sib;
        } else {
            gp_nd.right = sib;
        }

        (void)pool_->deallocate(leaf);
        (void)pool_->deallocate(p);

        update_counts_unlocked(gp, -1);

        // Bottom-up bounding-box shrinking.
        Handle cur = gp;
        while (cur.valid()) {
            double* lo = bbox_low_ptr(cur.idx);
            double* hi = bbox_high_ptr(cur.idx);
            bool on_bound = false;
            for (std::size_t j = 0; j < shingle_dim_; ++j) {
                if (lo[j] == evicted_pt_buf[j] || hi[j] == evicted_pt_buf[j]) {
                    on_bound = true;
                    break;
                }
            }
            if (!on_bound) {
                break;
            }
            const Node& nd = pool_->get(cur);
            const double* l_lo = bbox_low_ptr(nd.left.idx);
            const double* l_hi = bbox_high_ptr(nd.left.idx);
            const double* r_lo = bbox_low_ptr(nd.right.idx);
            const double* r_hi = bbox_high_ptr(nd.right.idx);
            for (std::size_t j = 0; j < shingle_dim_; ++j) {
                lo[j] = std::min(l_lo[j], r_lo[j]);
                hi[j] = std::max(l_hi[j], r_hi[j]);
            }
            cur = nd.parent;
        }
    }

    struct CutResult {
        std::int32_t dim = 0;
        double cut = 0.0;
        bool stopped = true;
    };

    template <IRng Rng>
    CutResult draw_cut_for_slot(
        const double* point,
        Handle slot,
        Rng& rng,
        bool single_active,
        double* span_cs) const {
        const double* low = bbox_low_ptr(slot.idx);
        const double* high = bbox_high_ptr(slot.idx);

        double span_sum = 0.0;
        for (std::size_t j = 0; j < shingle_dim_; ++j) {
            const double lo = std::min(low[j], point[j]);
            const double hi = std::max(high[j], point[j]);
            span_sum += (hi - lo);
            span_cs[j] = span_sum;
        }

        const double r = single_active ? rng.uniform(0.0, span_sum) : (rng.uniform() * span_sum);
        if (!(span_sum > 0.0)) {
            return CutResult{0, std::min(low[0], point[0]), true};
        }

        std::size_t d = 0;
        bool found = false;
        for (std::size_t j = 0; j < shingle_dim_; ++j) {
            if (span_cs[j] >= r) {
                d = j;
                found = true;
                break;
            }
        }
        if (!found) {
            d = 0;
        }

        const double lo_d = std::min(low[d], point[d]);
        const double c_val = lo_d + span_cs[d] - r;
        const bool is_leaf = (pool_->get(slot).dim < 0);
        const bool stopped = is_leaf || (c_val <= low[d]) || (c_val >= high[d]);
        return CutResult{static_cast<std::int32_t>(d), c_val, stopped};
    }

    [[nodiscard]] double compute_codisp_unlocked(Handle slot, std::int32_t init_count) const {
        double best = static_cast<double>(init_count);
        Handle cur = slot;
        for (;;) {
            const Node& nd = pool_->get(cur);
            if (!nd.parent.valid()) {
                break;
            }
            const Node& sib = pool_->get(nd.sibling);
            const double ratio =
                static_cast<double>(sib.count) / static_cast<double>(nd.count + 1);
            if (ratio > best) {
                best = ratio;
            }
            cur = nd.parent;
        }
        return best;
    }

    template <IRng Rng>
    void fit_partial_unlocked(std::span<const double> x, Rng& rng) {
        validate_finite_span(x);
        if (x.empty()) {
            throw SadException(SadError::InvalidArgument, "RRCF input vector cannot be empty");
        }
        if (input_dim_ == 0) {
            init_shingler_unlocked(x.size());
        } else if (x.size() != input_dim_) {
            throw SadException(
                SadError::DimensionMismatch,
                "RRCF expected " + std::to_string(input_dim_) +
                    " features, got " + std::to_string(x.size()));
        }

        const std::size_t sh_dim = shingle_size_ * input_dim_;
        if (shingle_size_ > 1 && shingle_count_ < shingle_size_ - 1) {
            push_shingle_unlocked(x);
            return;
        }

        ensure_forest_allocated_unlocked(sh_dim);

        ScratchArena::ScopedMark mark(scratch_);
        double* point = scratch_.allocate<double>(shingle_dim_);
        const bool ready = build_shingle_into_unlocked(x, point);
        push_shingle_unlocked(x);
        if (!ready) {
            return;
        }

        const std::uint64_t idx = index_;
        double* keys = scratch_.allocate<double>(num_trees_);
        for (std::size_t t = 0; t < num_trees_; ++t) {
            keys[t] = time_decay_ * static_cast<double>(idx) + rng.gumbel();
        }

        std::uint32_t* insert_tids = scratch_.allocate<std::uint32_t>(num_trees_);
        std::uint8_t* was_evicted = scratch_.allocate<std::uint8_t>(num_trees_);
        Handle* new_leaves = scratch_.allocate<Handle>(num_trees_);
        double* evicted_pt_buf = scratch_.allocate<double>(shingle_dim_);

        std::size_t n_insert = 0;
        if (!all_heaps_full_) {
            bool all_full = true;
            for (std::size_t t = 0; t < num_trees_; ++t) {
                const std::size_t hs = heap_sizes_[t];
                const HeapEntry cand{keys[t], idx, Handle{}};
                if (hs < tree_size_) {
                    insert_tids[n_insert] = static_cast<std::uint32_t>(t);
                    was_evicted[n_insert] = 0u;
                    ++n_insert;
                    if (hs + 1 < tree_size_) {
                        all_full = false;
                    }
                } else {
                    const HeapEntry& root_e = heaps_[t * tree_size_];
                    if (heap_less(root_e, cand)) {
                        forget_leaf_unlocked(t, root_e.leaf, evicted_pt_buf);
                        insert_tids[n_insert] = static_cast<std::uint32_t>(t);
                        was_evicted[n_insert] = 1u;
                        ++n_insert;
                    }
                }
            }
            if (all_full && tree_size_ > 0) {
                all_heaps_full_ = true;
            }
        } else {
            for (std::size_t t = 0; t < num_trees_; ++t) {
                if (keys[t] > min_keys_[t]) {
                    const HeapEntry& root_e = heaps_[t * tree_size_];
                    forget_leaf_unlocked(t, root_e.leaf, evicted_pt_buf);
                    insert_tids[n_insert] = static_cast<std::uint32_t>(t);
                    was_evicted[n_insert] = 1u;
                    ++n_insert;
                }
            }
        }

        if (n_insert > 0) {
            // Map tid -> position in insert_tids for fast leaf writeback.
            std::uint32_t* active_tids = scratch_.allocate<std::uint32_t>(n_insert);
            std::uint32_t* active_pos = scratch_.allocate<std::uint32_t>(n_insert);
            Handle* active_nodes = scratch_.allocate<Handle>(n_insert);
            Handle* active_parents = scratch_.allocate<Handle>(n_insert);
            std::size_t n_active = 0;

            // Phase 1: empty roots & duplicates.
            for (std::size_t k = 0; k < n_insert; ++k) {
                const std::size_t t = insert_tids[k];
                const Handle rt = roots_[t];
                if (!rt.valid()) {
                    const Handle lf = pool_->allocate();
                    Node& nd = pool_->get(lf);
                    nd.left = Handle{};
                    nd.right = Handle{};
                    nd.parent = Handle{};
                    nd.sibling = Handle{};
                    nd.dim = -1;
                    nd.count = 1;
                    nd.cut = 0.0;
                    std::memcpy(bbox_low_ptr(lf.idx), point, shingle_dim_ * sizeof(double));
                    std::memcpy(bbox_high_ptr(lf.idx), point, shingle_dim_ * sizeof(double));
                    roots_[t] = lf;
                    new_leaves[k] = lf;
                    continue;
                }

                const Handle cand_leaf = route_to_leaf_unlocked(rt, point);
                if (is_exact_point_unlocked(cand_leaf, point)) {
                    update_counts_unlocked(cand_leaf, 1);
                    new_leaves[k] = cand_leaf;
                } else {
                    active_tids[n_active] = static_cast<std::uint32_t>(t);
                    active_pos[n_active] = static_cast<std::uint32_t>(k);
                    active_nodes[n_active] = rt;
                    active_parents[n_active] = Handle{};
                    ++n_active;
                }
            }

            // Phase 2: level-by-level random cut search matching exact upstream RNG draw order!
            if (n_active > 0) {
                std::uint32_t* done_tids = scratch_.allocate<std::uint32_t>(n_active);
                std::uint32_t* done_pos = scratch_.allocate<std::uint32_t>(n_active);
                Handle* done_nodes = scratch_.allocate<Handle>(n_active);
                Handle* done_parents = scratch_.allocate<Handle>(n_active);
                std::int32_t* done_dims = scratch_.allocate<std::int32_t>(n_active);
                double* done_cuts = scratch_.allocate<double>(n_active);
                double* span_cs = scratch_.allocate<double>(shingle_dim_);
                std::size_t n_done = 0;

                while (n_active > 0) {
                    const bool single = (n_active == 1);
                    std::size_t next_active = 0;
                    for (std::size_t i = 0; i < n_active; ++i) {
                        const Handle slot = active_nodes[i];
                        const CutResult cr =
                            draw_cut_for_slot(point, slot, rng, single, span_cs);
                        if (cr.stopped) {
                            done_tids[n_done] = active_tids[i];
                            done_pos[n_done] = active_pos[i];
                            done_nodes[n_done] = slot;
                            done_parents[n_done] = active_parents[i];
                            done_dims[n_done] = cr.dim;
                            done_cuts[n_done] = cr.cut;
                            ++n_done;
                        } else {
                            const Node& nd = pool_->get(slot);
                            const Handle child =
                                (point[nd.dim] <= nd.cut) ? nd.left : nd.right;
                            active_tids[next_active] = active_tids[i];
                            active_pos[next_active] = active_pos[i];
                            active_parents[next_active] = slot;
                            active_nodes[next_active] = child;
                            ++next_active;
                        }
                    }
                    n_active = next_active;
                }

                // Phase 3: attach new leaf & branch for every stopped tree.
                for (std::size_t i = 0; i < n_done; ++i) {
                    const std::size_t t = done_tids[i];
                    const Handle d_node = done_nodes[i];
                    const Handle d_parent = done_parents[i];
                    const std::int32_t d_dim = done_dims[i];
                    const double d_cut = done_cuts[i];

                    const Handle leaf_h = pool_->allocate();
                    const Handle branch_h = pool_->allocate();

                    Node& lf = pool_->get(leaf_h);
                    lf.left = Handle{};
                    lf.right = Handle{};
                    lf.dim = -1;
                    lf.count = 1;
                    lf.cut = 0.0;
                    lf.parent = branch_h;
                    lf.sibling = d_node;
                    std::memcpy(bbox_low_ptr(leaf_h.idx), point, shingle_dim_ * sizeof(double));
                    std::memcpy(bbox_high_ptr(leaf_h.idx), point, shingle_dim_ * sizeof(double));

                    const double* dn_lo = bbox_low_ptr(d_node.idx);
                    const double* dn_hi = bbox_high_ptr(d_node.idx);
                    double* br_lo = bbox_low_ptr(branch_h.idx);
                    double* br_hi = bbox_high_ptr(branch_h.idx);
                    for (std::size_t j = 0; j < shingle_dim_; ++j) {
                        br_lo[j] = std::min(dn_lo[j], point[j]);
                        br_hi[j] = std::max(dn_hi[j], point[j]);
                    }

                    Node& dn = pool_->get(d_node);
                    const Handle old_sib = dn.sibling;
                    const bool go_left = (d_cut <= dn_lo[d_dim]);

                    Node& br = pool_->get(branch_h);
                    br.left = go_left ? leaf_h : d_node;
                    br.right = go_left ? d_node : leaf_h;
                    br.dim = d_dim;
                    br.cut = d_cut;
                    br.count = 1 + dn.count;
                    br.parent = d_parent;

                    dn.parent = branch_h;
                    dn.sibling = leaf_h;

                    if (!d_parent.valid()) {
                        br.sibling = Handle{};
                        roots_[t] = branch_h;
                    } else {
                        br.sibling = old_sib;
                        pool_->get(old_sib).sibling = branch_h;
                        Node& p_nd = pool_->get(d_parent);
                        if (p_nd.left == d_node) {
                            p_nd.left = branch_h;
                        } else {
                            p_nd.right = branch_h;
                        }

                        update_counts_unlocked(d_parent, 1);

                        // Expand ancestor bounding boxes while point lies outside.
                        Handle cur = d_parent;
                        while (cur.valid()) {
                            double* lo = bbox_low_ptr(cur.idx);
                            double* hi = bbox_high_ptr(cur.idx);
                            bool changed = false;
                            for (std::size_t j = 0; j < shingle_dim_; ++j) {
                                if (point[j] < lo[j]) {
                                    lo[j] = point[j];
                                    changed = true;
                                }
                                if (point[j] > hi[j]) {
                                    hi[j] = point[j];
                                    changed = true;
                                }
                            }
                            if (!changed) {
                                break;
                            }
                            cur = pool_->get(cur).parent;
                        }
                    }

                    new_leaves[done_pos[i]] = leaf_h;
                }
            }

            // Phase 4: update reservoir heaps with newly attached leaves.
            for (std::size_t k = 0; k < n_insert; ++k) {
                const std::size_t t = insert_tids[k];
                const HeapEntry entry{keys[t], idx, new_leaves[k]};
                if (was_evicted[k] != 0u) {
                    heap_replace_root(t, entry);
                    min_keys_[t] = heaps_[t * tree_size_].key;
                } else {
                    heap_push(t, entry);
                    if (heap_sizes_[t] == tree_size_) {
                        min_keys_[t] = heaps_[t * tree_size_].key;
                    }
                }
            }
        }

        index_ = idx + 1;
    }

    template <IRng Rng>
    [[nodiscard]] double score_partial_unlocked(std::span<const double> x, Rng& rng) const {
        validate_finite_span(x);
        if (x.empty()) {
            throw SadException(SadError::InvalidArgument, "RRCF input vector cannot be empty");
        }
        if (input_dim_ != 0 && x.size() != input_dim_) {
            throw SadException(
                SadError::DimensionMismatch,
                "RRCF expected " + std::to_string(input_dim_) +
                    " features, got " + std::to_string(x.size()));
        }
        if (shingle_dim_ == 0) {
            return 0.0;
        }
        if (shingle_size_ > 1 && shingle_count_ < shingle_size_ - 1) {
            return 0.0;
        }

        ScratchArena::ScopedMark mark(scratch_);
        double* point = scratch_.allocate<double>(shingle_dim_);
        if (!build_shingle_into_unlocked(x, point)) {
            return 0.0;
        }

        Handle* active = scratch_.allocate<Handle>(num_trees_);
        Handle* final_slots = scratch_.allocate<Handle>(num_trees_);
        std::int32_t* init_counts = scratch_.allocate<std::int32_t>(num_trees_);
        double* span_cs = scratch_.allocate<double>(shingle_dim_);

        std::size_t n_done = 0;
        std::size_t n_active = 0;
        for (std::size_t t = 0; t < num_trees_; ++t) {
            const Handle rt = roots_[t];
            if (!rt.valid()) {
                continue;
            }
            const Handle cand_leaf = route_to_leaf_unlocked(rt, point);
            if (is_exact_point_unlocked(cand_leaf, point)) {
                final_slots[n_done] = cand_leaf;
                init_counts[n_done] = 0;
                ++n_done;
            } else {
                active[n_active++] = rt;
            }
        }

        if (n_done == 0 && n_active == 0) {
            return 0.0;
        }

        while (n_active > 0) {
            const bool single = (n_active == 1);
            std::size_t next_active = 0;
            for (std::size_t i = 0; i < n_active; ++i) {
                const Handle slot = active[i];
                const CutResult cr = draw_cut_for_slot(point, slot, rng, single, span_cs);
                if (cr.stopped) {
                    final_slots[n_done] = slot;
                    init_counts[n_done] = pool_->get(slot).count;
                    ++n_done;
                } else {
                    const Node& nd = pool_->get(slot);
                    active[next_active++] = (point[nd.dim] <= nd.cut) ? nd.left : nd.right;
                }
            }
            n_active = next_active;
        }

        double codisp_sum = 0.0;
        for (std::size_t i = 0; i < n_done; ++i) {
            codisp_sum += compute_codisp_unlocked(final_slots[i], init_counts[i]);
        }
        return codisp_sum / static_cast<double>(num_trees_);
    }

    void commit_from_unlocked(RobustRandomCutForest&& other) noexcept {
        num_trees_ = other.num_trees_;
        shingle_size_ = other.shingle_size_;
        tree_size_ = other.tree_size_;
        time_decay_ = other.time_decay_;
        seed_ = other.seed_;
        index_ = other.index_;
        all_heaps_full_ = other.all_heaps_full_;
        input_dim_ = other.input_dim_;
        shingle_dim_ = other.shingle_dim_;
        shingle_count_ = other.shingle_count_;
        shingle_head_ = other.shingle_head_;
        max_bytes_ = other.max_bytes_;
        rng_ = other.rng_;
        pool_ = std::move(other.pool_);
        roots_ = std::move(other.roots_);
        bbox_low_ = std::move(other.bbox_low_);
        bbox_high_ = std::move(other.bbox_high_);
        heaps_ = std::move(other.heaps_);
        heap_sizes_ = std::move(other.heap_sizes_);
        min_keys_ = std::move(other.min_keys_);
        shingle_ring_ = std::move(other.shingle_ring_);
        scratch_ = std::move(other.scratch_);
    }

    std::size_t num_trees_;
    std::size_t shingle_size_;
    std::size_t tree_size_;
    double time_decay_;
    std::uint64_t seed_;
    std::uint64_t index_ = 0;
    bool all_heaps_full_ = false;
    std::size_t input_dim_ = 0;
    std::size_t shingle_dim_ = 0;
    std::size_t shingle_count_ = 0;
    std::size_t shingle_head_ = 0;
    std::size_t max_bytes_;

    mutable Pcg64Rng rng_;
    std::unique_ptr<SlabPool<Node>> pool_;
    AlignedBuffer<Handle> roots_;
    AlignedBuffer<double> bbox_low_;
    AlignedBuffer<double> bbox_high_;
    AlignedBuffer<HeapEntry> heaps_;
    AlignedBuffer<std::size_t> heap_sizes_;
    AlignedBuffer<double> min_keys_;
    AlignedBuffer<double> shingle_ring_;

    mutable ScratchArena scratch_;
    mutable BusyFlag busy_;
};

}  // namespace sad::models
