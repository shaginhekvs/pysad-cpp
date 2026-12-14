#pragma once

#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/serialization.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sad::transforms {

// ============================================================================
// DrainLogParser (100% Deterministic, Zero Regex, Linear-Time, DoS-Hardened)
// ============================================================================
//
// Exact upstream pysad==0.9.0 drain.py semantics with security-hardened DoS bounds:
// - Pure linear-time UTF-8 whitespace tokenizer matching Python `str.split()` (ZERO std::regex).
// - Fixed-depth prefix tree: root (level 0) -> length layer (level 1) -> `depth - 2` token
//   layers (levels 2..depth-1).
// - `_token_key(token)`: missing token -> dedicated missing-child sentinel; token containing
//   any ASCII digit ('0'..'9') -> "*"; otherwise exact token.
// - `_search(tokens)`: walks shallowest-to-deepest along the path, scans each node's clusters
//   in insertion order, keeps strictly best similarity >= st (first cluster wins ties), and
//   returns the shallowest node match.
// - `_insert(cluster, tokens)`: if a child is missing and `child_count >= max_child`, attaches
//   the cluster to that node and stops.
// - `_merge(template, tokens)`: keeps matching / wildcard positions, replaces differing positions
//   with "*", and preserves any longer tail.
// - Security hardening:
//   * `max_tokens` (default 4096) and `max_token_len` (default 1024) cap tokenization work/RAM.
//   * `max_clusters` (default 100000) enforces FIFO eviction + empty-branch pruning so live
//     clusters <= max_clusters and live nodes <= 1 + (depth - 1) * max_clusters under any
//     adversarial high-entropy stream.
//   * Validated binary snapshot (`DRN1`) with O(N) iterative DFS acyclicity & bounds proofs.

class DrainLogParser {
public:
    static constexpr std::uint32_t kModelTag = 0x44524E31u;  // 'DRN1'
    static constexpr std::uint32_t kSchemaVersion = 1u;
    static constexpr std::string_view kWildcard = "*";

    explicit DrainLogParser(
        int depth = 4,
        double st = 0.4,
        std::size_t max_child = 100,
        std::size_t max_clusters = 100000,
        std::size_t max_tokens = 4096,
        std::size_t max_token_len = 1024)
        : depth_(depth),
          st_(st),
          max_child_(max_child),
          max_clusters_(max_clusters),
          max_tokens_(max_tokens),
          max_token_len_(max_token_len) {
        validate_params(depth_, st_, max_child_, max_clusters_, max_tokens_, max_token_len_);
        init_root();
    }

    void fit_partial(std::string_view line) {
        BusyGuard guard(busy_);
        TokenBuffer tokens;
        tokenize(line, tokens);
        (void)find_or_create_unlocked(tokens.span());
    }

    [[nodiscard]] double transform_partial(std::string_view line) const {
        BusyGuard guard(busy_);
        TokenBuffer tokens;
        tokenize(line, tokens);
        const std::uint32_t cid = search_unlocked(tokens.span());
        if (cid == kInvalidIndex) {
            return -1.0;
        }
        return static_cast<double>(clusters_[cid].event_id);
    }

    [[nodiscard]] double fit_transform_partial(std::string_view line) {
        BusyGuard guard(busy_);
        TokenBuffer tokens;
        tokenize(line, tokens);
        const std::uint32_t cid = find_or_create_unlocked(tokens.span());
        return static_cast<double>(clusters_[cid].event_id);
    }

    // Batch API over std::span<const std::string> and std::span<const std::string_view>.
    void fit_batch(std::span<const std::string> lines) {
        BusyGuard guard(busy_);
        TokenBuffer tokens;
        for (const std::string& line : lines) {
            tokens.clear();
            tokenize(line, tokens);
            (void)find_or_create_unlocked(tokens.span());
        }
    }

    void fit_batch(std::span<const std::string_view> lines) {
        BusyGuard guard(busy_);
        TokenBuffer tokens;
        for (std::string_view line : lines) {
            tokens.clear();
            tokenize(line, tokens);
            (void)find_or_create_unlocked(tokens.span());
        }
    }

    void transform_batch(std::span<const std::string> lines, std::span<double> out) const {
        BusyGuard guard(busy_);
        if (lines.size() != out.size()) {
            throw SadException(
                SadError::DimensionMismatch,
                "DrainLogParser transform_batch input/output size mismatch");
        }
        TokenBuffer tokens;
        for (std::size_t i = 0; i < lines.size(); ++i) {
            tokens.clear();
            tokenize(lines[i], tokens);
            const std::uint32_t cid = search_unlocked(tokens.span());
            out[i] = cid == kInvalidIndex ? -1.0 : static_cast<double>(clusters_[cid].event_id);
        }
    }

    void transform_batch(std::span<const std::string_view> lines, std::span<double> out) const {
        BusyGuard guard(busy_);
        if (lines.size() != out.size()) {
            throw SadException(
                SadError::DimensionMismatch,
                "DrainLogParser transform_batch input/output size mismatch");
        }
        TokenBuffer tokens;
        for (std::size_t i = 0; i < lines.size(); ++i) {
            tokens.clear();
            tokenize(lines[i], tokens);
            const std::uint32_t cid = search_unlocked(tokens.span());
            out[i] = cid == kInvalidIndex ? -1.0 : static_cast<double>(clusters_[cid].event_id);
        }
    }

    [[nodiscard]] std::vector<double> transform_batch(std::span<const std::string> lines) const {
        std::vector<double> out(lines.size(), -1.0);
        transform_batch(lines, std::span<double>(out.data(), out.size()));
        return out;
    }

    [[nodiscard]] std::vector<double> transform_batch(
        std::span<const std::string_view> lines) const {
        std::vector<double> out(lines.size(), -1.0);
        transform_batch(lines, std::span<double>(out.data(), out.size()));
        return out;
    }

    void fit_transform_batch(std::span<const std::string> lines, std::span<double> out) {
        BusyGuard guard(busy_);
        if (lines.size() != out.size()) {
            throw SadException(
                SadError::DimensionMismatch,
                "DrainLogParser fit_transform_batch input/output size mismatch");
        }
        TokenBuffer tokens;
        for (std::size_t i = 0; i < lines.size(); ++i) {
            tokens.clear();
            tokenize(lines[i], tokens);
            const std::uint32_t cid = find_or_create_unlocked(tokens.span());
            out[i] = static_cast<double>(clusters_[cid].event_id);
        }
    }

    void fit_transform_batch(std::span<const std::string_view> lines, std::span<double> out) {
        BusyGuard guard(busy_);
        if (lines.size() != out.size()) {
            throw SadException(
                SadError::DimensionMismatch,
                "DrainLogParser fit_transform_batch input/output size mismatch");
        }
        TokenBuffer tokens;
        for (std::size_t i = 0; i < lines.size(); ++i) {
            tokens.clear();
            tokenize(lines[i], tokens);
            const std::uint32_t cid = find_or_create_unlocked(tokens.span());
            out[i] = static_cast<double>(clusters_[cid].event_id);
        }
    }

    [[nodiscard]] std::vector<double> fit_transform_batch(std::span<const std::string> lines) {
        std::vector<double> out(lines.size(), -1.0);
        fit_transform_batch(lines, std::span<double>(out.data(), out.size()));
        return out;
    }

    [[nodiscard]] std::vector<double> fit_transform_batch(
        std::span<const std::string_view> lines) {
        std::vector<double> out(lines.size(), -1.0);
        fit_transform_batch(lines, std::span<double>(out.data(), out.size()));
        return out;
    }

    void reset() {
        BusyGuard guard(busy_);
        nodes_.clear();
        free_node_slots_.clear();
        clusters_.clear();
        free_cluster_slots_.clear();
        fifo_order_.clear();
        active_nodes_ = 0;
        active_clusters_ = 0;
        next_id_ = 1;
        init_root();
    }

    [[nodiscard]] std::optional<std::vector<std::string>> template_for_event(
        std::uint64_t event_id) const {
        BusyGuard guard(busy_);
        for (const LogCluster& c : clusters_) {
            if (c.alive && c.event_id == event_id) {
                return c.tmpl;
            }
        }
        return std::nullopt;
    }

    [[nodiscard]] std::vector<std::uint8_t> save_snapshot() const {
        BusyGuard guard(busy_);

        // Build dense node mapping via deterministic BFS/DFS from root 0.
        std::vector<std::uint32_t> old_to_dense_node(nodes_.size(), kInvalidIndex);
        std::vector<std::uint32_t> dense_to_old_node;
        dense_to_old_node.reserve(active_nodes_);

        auto assign_dense_node = [&](std::uint32_t old_idx) {
            if (old_to_dense_node[old_idx] == kInvalidIndex) {
                const auto dense_idx = static_cast<std::uint32_t>(dense_to_old_node.size());
                old_to_dense_node[old_idx] = dense_idx;
                dense_to_old_node.push_back(old_idx);
            }
        };

        assign_dense_node(0u);
        for (std::size_t q = 0; q < dense_to_old_node.size(); ++q) {
            const TreeNode& node = nodes_[dense_to_old_node[q]];
            if (node.level == 0) {
                std::vector<std::pair<std::size_t, std::uint32_t>> edges(
                    node.length_children.begin(), node.length_children.end());
                std::sort(
                    edges.begin(),
                    edges.end(),
                    [](const auto& a, const auto& b) { return a.first < b.first; });
                for (const auto& [len_k, child] : edges) {
                    (void)len_k;
                    assign_dense_node(child);
                }
            } else {
                if (node.missing_child != kInvalidIndex) {
                    assign_dense_node(node.missing_child);
                }
                std::vector<std::pair<std::string_view, std::uint32_t>> edges;
                edges.reserve(node.token_children.size());
                for (const auto& [tok_k, child] : node.token_children) {
                    edges.emplace_back(tok_k, child);
                }
                std::sort(
                    edges.begin(),
                    edges.end(),
                    [](const auto& a, const auto& b) { return a.first < b.first; });
                for (const auto& [tok_k, child] : edges) {
                    (void)tok_k;
                    assign_dense_node(child);
                }
            }
        }

        // Build dense cluster mapping in FIFO order so eviction order round-trips identically.
        std::vector<std::uint32_t> old_to_dense_cluster(clusters_.size(), kInvalidIndex);
        std::vector<std::uint32_t> dense_to_old_cluster;
        dense_to_old_cluster.reserve(active_clusters_);
        for (std::uint32_t old_cid : fifo_order_) {
            if (old_cid < clusters_.size() && clusters_[old_cid].alive &&
                old_to_dense_cluster[old_cid] == kInvalidIndex) {
                const auto dense_cid = static_cast<std::uint32_t>(dense_to_old_cluster.size());
                old_to_dense_cluster[old_cid] = dense_cid;
                dense_to_old_cluster.push_back(old_cid);
            }
        }

        SnapshotWriter writer(kSchemaVersion);
        writer.write_u32(kModelTag);
        writer.write_i32(static_cast<std::int32_t>(depth_));
        writer.write_f64(st_);
        writer.write_u64(static_cast<std::uint64_t>(max_child_));
        writer.write_u64(static_cast<std::uint64_t>(max_clusters_));
        writer.write_u64(static_cast<std::uint64_t>(max_tokens_));
        writer.write_u64(static_cast<std::uint64_t>(max_token_len_));
        writer.write_u64(next_id_);
        writer.write_u64(static_cast<std::uint64_t>(dense_to_old_node.size()));
        writer.write_u64(static_cast<std::uint64_t>(dense_to_old_cluster.size()));

        for (std::uint32_t old_cid : dense_to_old_cluster) {
            const LogCluster& c = clusters_[old_cid];
            writer.write_u64(c.event_id);
            writer.write_u64(c.size);
            writer.write_u32(old_to_dense_node[c.owner_node]);
            writer.write_u64(static_cast<std::uint64_t>(c.tmpl.size()));
            for (const std::string& tok : c.tmpl) {
                writer.write_string(tok);
            }
        }

        for (std::uint32_t old_nid : dense_to_old_node) {
            const TreeNode& node = nodes_[old_nid];
            writer.write_u32(node.level);
            writer.write_u64(static_cast<std::uint64_t>(node.child_count()));
            if (node.level == 0) {
                std::vector<std::pair<std::size_t, std::uint32_t>> edges(
                    node.length_children.begin(), node.length_children.end());
                std::sort(
                    edges.begin(),
                    edges.end(),
                    [](const auto& a, const auto& b) { return a.first < b.first; });
                for (const auto& [len_k, child] : edges) {
                    writer.write_u8(static_cast<std::uint8_t>(EdgeKind::Length));
                    writer.write_u64(static_cast<std::uint64_t>(len_k));
                    writer.write_u32(old_to_dense_node[child]);
                }
            } else {
                if (node.missing_child != kInvalidIndex) {
                    writer.write_u8(static_cast<std::uint8_t>(EdgeKind::Missing));
                    writer.write_u32(old_to_dense_node[node.missing_child]);
                }
                std::vector<std::pair<std::string_view, std::uint32_t>> edges;
                edges.reserve(node.token_children.size());
                for (const auto& [tok_k, child] : node.token_children) {
                    edges.emplace_back(tok_k, child);
                }
                std::sort(
                    edges.begin(),
                    edges.end(),
                    [](const auto& a, const auto& b) { return a.first < b.first; });
                for (const auto& [tok_k, child] : edges) {
                    writer.write_u8(static_cast<std::uint8_t>(EdgeKind::Token));
                    writer.write_string(std::string(tok_k));
                    writer.write_u32(old_to_dense_node[child]);
                }
            }

            writer.write_u64(static_cast<std::uint64_t>(node.cluster_ids.size()));
            for (std::uint32_t old_cid : node.cluster_ids) {
                writer.write_u32(old_to_dense_cluster[old_cid]);
            }
        }

        return writer.finalize();
    }

    void load_snapshot(std::span<const std::uint8_t> blob) {
        BusyGuard guard(busy_);
        SnapshotReader reader(blob, kSchemaVersion, kSchemaVersion);
        if (reader.read_u32() != kModelTag) {
            throw SadException(
                SadError::SerializationCorrupt,
                "Snapshot model tag is not DrainLogParser ('DRN1')");
        }

        const std::int32_t depth_i32 = reader.read_i32();
        const double st = reader.read_f64_finite();
        const std::uint64_t max_child64 = reader.read_u64();
        const std::uint64_t max_clusters64 = reader.read_u64();
        const std::uint64_t max_tokens64 = reader.read_u64();
        const std::uint64_t max_token_len64 = reader.read_u64();
        const std::uint64_t next_id = reader.read_u64();
        const std::uint64_t num_nodes64 = reader.read_u64();
        const std::uint64_t num_clusters64 = reader.read_u64();

        if (depth_i32 < 2) {
            throw SadException(
                SadError::SerializationCorrupt,
                "DrainLogParser snapshot depth must be >= 2");
        }
        if (static_cast<std::size_t>(depth_i32) > kMaxTreeDepth) {
            throw SadException(
                SadError::TreeDepthExceeded,
                "DrainLogParser snapshot depth exceeds kMaxTreeDepth (62)");
        }
        if (st < 0.0 || st > 1.0) {
            throw SadException(
                SadError::SerializationCorrupt,
                "DrainLogParser snapshot st must be in [0, 1]");
        }
        if (max_child64 < 1 || max_clusters64 < 1 || max_tokens64 < 1 || max_token_len64 < 1) {
            throw SadException(
                SadError::SerializationCorrupt,
                "DrainLogParser snapshot capacity/bound parameter must be >= 1");
        }
        if (next_id < 1) {
            throw SadException(
                SadError::SerializationCorrupt,
                "DrainLogParser snapshot next_id must be >= 1");
        }
        if (num_nodes64 == 0) {
            throw SadException(
                SadError::SerializationCorrupt,
                "DrainLogParser snapshot must contain at least root node");
        }
        if (num_clusters64 > max_clusters64) {
            throw SadException(
                SadError::SerializationCorrupt,
                "DrainLogParser snapshot num_clusters exceeds max_clusters");
        }

        // Prevent allocation bombs BEFORE allocating vectors:
        // Each cluster requires >= 28 bytes (u64+u64+u32+u64); each node >= 20 bytes (u32+u64+u64).
        constexpr std::size_t kMinClusterBytes = 28;
        constexpr std::size_t kMinNodeBytes = 20;
        if (num_clusters64 > reader.remaining() / kMinClusterBytes) {
            throw SadException(
                SadError::SerializationCorrupt,
                "DrainLogParser snapshot num_clusters exceeds payload capacity");
        }
        if (num_nodes64 > reader.remaining() / kMinNodeBytes) {
            throw SadException(
                SadError::SerializationCorrupt,
                "DrainLogParser snapshot num_nodes exceeds payload capacity");
        }
        if (num_nodes64 >= static_cast<std::uint64_t>(kInvalidIndex) ||
            num_clusters64 >= static_cast<std::uint64_t>(kInvalidIndex)) {
            throw SadException(
                SadError::Overflow,
                "DrainLogParser snapshot node/cluster count overflows uint32_t");
        }

        const auto depth = static_cast<int>(depth_i32);
        const auto max_child = static_cast<std::size_t>(max_child64);
        const auto max_clusters = static_cast<std::size_t>(max_clusters64);
        const auto max_tokens = static_cast<std::size_t>(max_tokens64);
        const auto max_token_len = static_cast<std::size_t>(max_token_len64);
        const auto num_nodes = static_cast<std::size_t>(num_nodes64);
        const auto num_clusters = static_cast<std::size_t>(num_clusters64);

        // Read clusters.
        std::vector<LogCluster> new_clusters(num_clusters);
        std::unordered_set<std::uint64_t> seen_event_ids;
        seen_event_ids.reserve(num_clusters);
        for (std::size_t c = 0; c < num_clusters; ++c) {
            const std::uint64_t ev_id = reader.read_u64();
            const std::uint64_t sz = reader.read_u64();
            const std::uint32_t owner = reader.read_u32();
            const std::uint64_t ntok64 = reader.read_u64();

            if (ev_id == 0 || ev_id >= next_id) {
                throw SadException(
                    SadError::SerializationCorrupt,
                    "DrainLogParser snapshot cluster event_id out of range");
            }
            if (!seen_event_ids.insert(ev_id).second) {
                throw SadException(
                    SadError::SerializationCorrupt,
                    "DrainLogParser snapshot duplicate cluster event_id");
            }
            if (sz == 0) {
                throw SadException(
                    SadError::SerializationCorrupt,
                    "DrainLogParser snapshot cluster size must be >= 1");
            }
            if (static_cast<std::size_t>(owner) >= num_nodes) {
                throw SadException(
                    SadError::SerializationCorrupt,
                    "DrainLogParser snapshot cluster owner_node out of bounds");
            }
            if (ntok64 > max_tokens64 || ntok64 > reader.remaining() / 8ULL) {
                throw SadException(
                    SadError::SerializationCorrupt,
                    "DrainLogParser snapshot cluster token count out of bounds");
            }

            LogCluster cl;
            cl.event_id = ev_id;
            cl.size = sz;
            cl.owner_node = owner;
            cl.alive = true;
            cl.tmpl.reserve(static_cast<std::size_t>(ntok64));
            for (std::uint64_t t = 0; t < ntok64; ++t) {
                std::string tok = reader.read_string(max_token_len);
                if (tok.empty()) {
                    throw SadException(
                        SadError::SerializationCorrupt,
                        "DrainLogParser snapshot contains empty template token");
                }
                cl.tmpl.push_back(std::move(tok));
            }
            new_clusters[c] = std::move(cl);
        }

        // Read nodes and raw adjacency list for O(N) iterative DFS validation.
        struct RawEdge {
            EdgeKind kind = EdgeKind::Root;
            std::size_t len_key = 0;
            std::string tok_key;
            std::uint32_t child = kInvalidIndex;
        };

        std::vector<TreeNode> new_nodes(num_nodes);
        std::vector<std::vector<RawEdge>> raw_edges(num_nodes);

        for (std::size_t u = 0; u < num_nodes; ++u) {
            const std::uint32_t level = reader.read_u32();
            const std::uint64_t nchildren64 = reader.read_u64();

            if (level >= static_cast<std::uint32_t>(depth)) {
                throw SadException(
                    SadError::TreeDepthExceeded,
                    "DrainLogParser snapshot node level >= depth");
            }
            if (nchildren64 > max_child64) {
                throw SadException(
                    SadError::SerializationCorrupt,
                    "DrainLogParser snapshot node child count exceeds max_child");
            }
            if (level == static_cast<std::uint32_t>(depth - 1) && nchildren64 != 0) {
                throw SadException(
                    SadError::TreeDepthExceeded,
                    "DrainLogParser snapshot leaf node has children");
            }
            if (nchildren64 > reader.remaining() / 5ULL) {
                throw SadException(
                    SadError::SerializationCorrupt,
                    "DrainLogParser snapshot child count exceeds payload capacity");
            }

            TreeNode& node = new_nodes[u];
            node.level = level;
            node.alive = true;
            raw_edges[u].reserve(static_cast<std::size_t>(nchildren64));

            for (std::uint64_t e = 0; e < nchildren64; ++e) {
                const std::uint8_t kind_u8 = reader.read_u8();
                if (level == 0) {
                    if (kind_u8 != static_cast<std::uint8_t>(EdgeKind::Length)) {
                        throw SadException(
                            SadError::SerializationCorrupt,
                            "DrainLogParser snapshot root edge must be Length kind");
                    }
                    const std::uint64_t lk64 = reader.read_u64();
                    const std::uint32_t child = reader.read_u32();
                    if (static_cast<std::size_t>(child) >= num_nodes) {
                        throw SadException(
                            SadError::SerializationCorrupt,
                            "DrainLogParser snapshot child node index out of bounds");
                    }
                    const auto lk = static_cast<std::size_t>(lk64);
                    if (!node.length_children.emplace(lk, child).second) {
                        throw SadException(
                            SadError::SerializationCorrupt,
                            "DrainLogParser snapshot duplicate length edge key");
                    }
                    raw_edges[u].push_back(RawEdge{EdgeKind::Length, lk, {}, child});
                } else {
                    if (kind_u8 == static_cast<std::uint8_t>(EdgeKind::Missing)) {
                        const std::uint32_t child = reader.read_u32();
                        if (static_cast<std::size_t>(child) >= num_nodes) {
                            throw SadException(
                                SadError::SerializationCorrupt,
                                "DrainLogParser snapshot child node index out of bounds");
                        }
                        if (node.missing_child != kInvalidIndex) {
                            throw SadException(
                                SadError::SerializationCorrupt,
                                "DrainLogParser snapshot duplicate Missing edge");
                        }
                        node.missing_child = child;
                        raw_edges[u].push_back(RawEdge{EdgeKind::Missing, 0, {}, child});
                    } else if (kind_u8 == static_cast<std::uint8_t>(EdgeKind::Token)) {
                        std::string tk = reader.read_string(max_token_len);
                        const std::uint32_t child = reader.read_u32();
                        if (tk.empty()) {
                            throw SadException(
                                SadError::SerializationCorrupt,
                                "DrainLogParser snapshot empty Token edge key");
                        }
                        if (static_cast<std::size_t>(child) >= num_nodes) {
                            throw SadException(
                                SadError::SerializationCorrupt,
                                "DrainLogParser snapshot child node index out of bounds");
                        }
                        if (!node.token_children.emplace(tk, child).second) {
                            throw SadException(
                                SadError::SerializationCorrupt,
                                "DrainLogParser snapshot duplicate Token edge key");
                        }
                        raw_edges[u].push_back(
                            RawEdge{EdgeKind::Token, 0, std::move(tk), child});
                    } else {
                        throw SadException(
                            SadError::SerializationCorrupt,
                            "DrainLogParser snapshot invalid edge kind at token level");
                    }
                }
            }

            const std::uint64_t ncl64 = reader.read_u64();
            if (ncl64 > num_clusters64 || ncl64 > reader.remaining() / 4ULL) {
                throw SadException(
                    SadError::SerializationCorrupt,
                    "DrainLogParser snapshot node cluster list count out of bounds");
            }
            node.cluster_ids.reserve(static_cast<std::size_t>(ncl64));
            for (std::uint64_t k = 0; k < ncl64; ++k) {
                const std::uint32_t cid = reader.read_u32();
                if (static_cast<std::size_t>(cid) >= num_clusters) {
                    throw SadException(
                        SadError::SerializationCorrupt,
                        "DrainLogParser snapshot node cluster index out of bounds");
                }
                node.cluster_ids.push_back(cid);
            }
        }

        reader.verify_exhausted();

        // O(N) iterative DFS from root 0: proves tree acyclicity, no shared children (no DAG),
        // exact level progression, and sets parent back-links for pruning.
        if (new_nodes[0].level != 0) {
            throw SadException(
                SadError::SerializationCorrupt,
                "DrainLogParser snapshot root node must have level 0");
        }
        std::vector<std::uint8_t> visited(num_nodes, 0u);
        std::vector<std::pair<std::uint32_t, std::uint32_t>> stack;
        stack.reserve(std::min<std::size_t>(num_nodes, static_cast<std::size_t>(depth) + 2));

        visited[0] = 1u;
        stack.emplace_back(0u, 0u);
        std::size_t reachable = 0;

        while (!stack.empty()) {
            const auto [u, expected_level] = stack.back();
            stack.pop_back();
            ++reachable;

            for (const RawEdge& edge : raw_edges[u]) {
                const std::uint32_t v = edge.child;
                if (expected_level + 1u >= static_cast<std::uint32_t>(depth)) {
                    throw SadException(
                        SadError::TreeDepthExceeded,
                        "DrainLogParser snapshot edge exceeds tree depth");
                }
                if (visited[v] != 0u) {
                    throw SadException(
                        SadError::CycleDetected,
                        "DrainLogParser snapshot contains cycle or shared child node");
                }
                if (new_nodes[v].level != expected_level + 1u) {
                    throw SadException(
                        SadError::SerializationCorrupt,
                        "DrainLogParser snapshot child level mismatch");
                }
                visited[v] = 1u;
                new_nodes[v].parent = u;
                new_nodes[v].parent_edge_kind = edge.kind;
                new_nodes[v].parent_length_key = edge.len_key;
                new_nodes[v].parent_token_key = edge.tok_key;
                stack.emplace_back(v, expected_level + 1u);
            }
        }

        if (reachable != num_nodes) {
            // Check whether unvisited subgraph contains a cycle (3-color iterative DFS) so
            // disconnected cycles still report CycleDetected reliably.
            std::vector<std::uint8_t> color(num_nodes, 0u);  // 0=white, 1=gray, 2=black
            std::vector<std::pair<std::uint32_t, std::size_t>> cyc_stack;
            for (std::size_t start = 0; start < num_nodes; ++start) {
                if (visited[start] != 0u || color[start] != 0u) {
                    continue;
                }
                color[start] = 1u;
                cyc_stack.emplace_back(static_cast<std::uint32_t>(start), 0ULL);
                while (!cyc_stack.empty()) {
                    auto& [u, ei] = cyc_stack.back();
                    if (ei < raw_edges[u].size()) {
                        const std::uint32_t v = raw_edges[u][ei++].child;
                        if (color[v] == 1u) {
                            throw SadException(
                                SadError::CycleDetected,
                                "DrainLogParser snapshot contains disconnected cycle");
                        }
                        if (visited[v] == 0u && color[v] == 0u) {
                            color[v] = 1u;
                            cyc_stack.emplace_back(v, 0ULL);
                        }
                    } else {
                        color[u] = 2u;
                        cyc_stack.pop_back();
                    }
                }
            }
            throw SadException(
                SadError::SerializationCorrupt,
                "DrainLogParser snapshot contains unreachable orphan nodes");
        }

        // Verify bijective ownership between nodes[*].cluster_ids and clusters[*].owner_node.
        std::vector<std::uint8_t> cluster_seen(num_clusters, 0u);
        for (std::size_t u = 0; u < num_nodes; ++u) {
            for (std::uint32_t cid : new_nodes[u].cluster_ids) {
                if (cluster_seen[cid] != 0u) {
                    throw SadException(
                        SadError::SerializationCorrupt,
                        "DrainLogParser snapshot cluster referenced by multiple nodes");
                }
                if (new_clusters[cid].owner_node != static_cast<std::uint32_t>(u)) {
                    throw SadException(
                        SadError::SerializationCorrupt,
                        "DrainLogParser snapshot cluster owner_node mismatch");
                }
                cluster_seen[cid] = 1u;
            }
        }
        for (std::size_t c = 0; c < num_clusters; ++c) {
            if (cluster_seen[c] == 0u) {
                throw SadException(
                    SadError::SerializationCorrupt,
                    "DrainLogParser snapshot orphan cluster not attached to any node");
            }
        }

        std::deque<std::uint32_t> new_fifo;
        for (std::size_t c = 0; c < num_clusters; ++c) {
            new_fifo.push_back(static_cast<std::uint32_t>(c));
        }

        // Commit validated state atomically (strong exception safety).
        depth_ = depth;
        st_ = st;
        max_child_ = max_child;
        max_clusters_ = max_clusters;
        max_tokens_ = max_tokens;
        max_token_len_ = max_token_len;
        next_id_ = next_id;
        nodes_ = std::move(new_nodes);
        free_node_slots_.clear();
        clusters_ = std::move(new_clusters);
        free_cluster_slots_.clear();
        fifo_order_ = std::move(new_fifo);
        active_nodes_ = num_nodes;
        active_clusters_ = num_clusters;
    }

    [[nodiscard]] int depth() const noexcept { return depth_; }
    [[nodiscard]] double st() const noexcept { return st_; }
    [[nodiscard]] std::size_t max_child() const noexcept { return max_child_; }
    [[nodiscard]] std::size_t max_clusters() const noexcept { return max_clusters_; }
    [[nodiscard]] std::size_t max_tokens() const noexcept { return max_tokens_; }
    [[nodiscard]] std::size_t max_token_len() const noexcept { return max_token_len_; }
    [[nodiscard]] std::size_t cluster_count() const noexcept { return active_clusters_; }
    [[nodiscard]] std::size_t node_count() const noexcept { return active_nodes_; }
    [[nodiscard]] std::uint64_t next_event_id() const noexcept { return next_id_; }

private:
    enum class EdgeKind : std::uint8_t {
        Root = 0,
        Length = 1,
        Missing = 2,
        Token = 3
    };

    struct TransparentStringHash {
        using is_transparent = void;

        [[nodiscard]] std::size_t operator()(std::string_view sv) const noexcept {
            return std::hash<std::string_view>{}(sv);
        }

        [[nodiscard]] std::size_t operator()(const std::string& s) const noexcept {
            return std::hash<std::string_view>{}(s);
        }
    };

    struct TransparentStringEqual {
        using is_transparent = void;

        [[nodiscard]] bool operator()(std::string_view a, std::string_view b) const noexcept {
            return a == b;
        }
    };

    // Inline stack buffer for <= 64 tokens (zero heap allocations for normal log lines).
    struct TokenBuffer {
        static constexpr std::size_t kInlineCap = 64;

        std::array<std::string_view, kInlineCap> inline_buf{};
        std::size_t count = 0;
        std::vector<std::string_view> heap_buf;
        bool using_heap = false;

        void clear() noexcept {
            count = 0;
            heap_buf.clear();
            using_heap = false;
        }

        [[nodiscard]] std::size_t size() const noexcept {
            return using_heap ? heap_buf.size() : count;
        }

        void push_back(std::string_view sv) {
            if (!using_heap) {
                if (count < kInlineCap) {
                    inline_buf[count++] = sv;
                    return;
                }
                heap_buf.reserve(kInlineCap * 2);
                heap_buf.assign(inline_buf.begin(), inline_buf.end());
                using_heap = true;
            }
            heap_buf.push_back(sv);
        }

        [[nodiscard]] std::span<const std::string_view> span() const noexcept {
            if (using_heap) {
                return {heap_buf.data(), heap_buf.size()};
            }
            return {inline_buf.data(), count};
        }
    };

    struct LogCluster {
        std::vector<std::string> tmpl;
        std::uint64_t event_id = 0;
        std::uint64_t size = 1;
        std::uint32_t owner_node = kInvalidIndex;
        bool alive = false;
    };

    struct TreeNode {
        std::uint32_t level = 0;
        std::uint32_t parent = kInvalidIndex;
        EdgeKind parent_edge_kind = EdgeKind::Root;
        std::size_t parent_length_key = 0;
        std::string parent_token_key;
        bool alive = false;

        std::unordered_map<std::size_t, std::uint32_t> length_children;
        std::uint32_t missing_child = kInvalidIndex;
        std::unordered_map<
            std::string,
            std::uint32_t,
            TransparentStringHash,
            TransparentStringEqual>
            token_children;
        std::vector<std::uint32_t> cluster_ids;

        [[nodiscard]] std::size_t child_count() const noexcept {
            if (level == 0) {
                return length_children.size();
            }
            return token_children.size() + (missing_child != kInvalidIndex ? 1ULL : 0ULL);
        }

        void reset_storage() noexcept {
            level = 0;
            parent = kInvalidIndex;
            parent_edge_kind = EdgeKind::Root;
            parent_length_key = 0;
            parent_token_key.clear();
            parent_token_key.shrink_to_fit();
            alive = false;
            length_children.clear();
            missing_child = kInvalidIndex;
            token_children.clear();
            cluster_ids.clear();
        }
    };

    static void validate_params(
        int depth,
        double st,
        std::size_t max_child,
        std::size_t max_clusters,
        std::size_t max_tokens,
        std::size_t max_token_len) {
        if (depth < 2) {
            throw SadException(SadError::InvalidArgument, "DrainLogParser depth must be >= 2");
        }
        if (static_cast<std::size_t>(depth) > kMaxTreeDepth) {
            throw SadException(
                SadError::TreeDepthExceeded,
                "DrainLogParser depth exceeds hard limit kMaxTreeDepth (62)");
        }
        if (!std::isfinite(st) || st < 0.0 || st > 1.0) {
            throw SadException(
                SadError::InvalidArgument,
                "DrainLogParser st must be finite and in [0.0, 1.0]");
        }
        if (max_child < 1) {
            throw SadException(SadError::InvalidArgument, "DrainLogParser max_child must be >= 1");
        }
        if (max_clusters < 1) {
            throw SadException(
                SadError::InvalidArgument, "DrainLogParser max_clusters must be >= 1");
        }
        if (max_tokens < 1) {
            throw SadException(SadError::InvalidArgument, "DrainLogParser max_tokens must be >= 1");
        }
        if (max_token_len < 1) {
            throw SadException(
                SadError::InvalidArgument, "DrainLogParser max_token_len must be >= 1");
        }
    }

    void init_root() {
        TreeNode root;
        root.level = 0;
        root.parent = kInvalidIndex;
        root.parent_edge_kind = EdgeKind::Root;
        root.alive = true;
        nodes_.push_back(std::move(root));
        active_nodes_ = 1;
    }

    // Returns byte length of UTF-8 whitespace codepoint at s[i] (matching Python str.isspace()),
    // or 0 if s[i] does not start a whitespace codepoint. Strictly O(1), zero regex.
    [[nodiscard]] static std::size_t whitespace_len(
        std::string_view s, std::size_t i) noexcept {
        const auto b0 = static_cast<unsigned char>(s[i]);
        if (b0 < 0x80u) {
            if (b0 == 0x20u || (b0 >= 0x09u && b0 <= 0x0Du) || (b0 >= 0x1Cu && b0 <= 0x1Fu)) {
                return 1;
            }
            return 0;
        }
        const std::size_t rem = s.size() - i;
        if (b0 == 0xC2u && rem >= 2) {
            const auto b1 = static_cast<unsigned char>(s[i + 1]);
            if (b1 == 0x85u || b1 == 0xA0u) {
                return 2;  // U+0085 NEL, U+00A0 NBSP
            }
            return 0;
        }
        if (rem >= 3) {
            const auto b1 = static_cast<unsigned char>(s[i + 1]);
            const auto b2 = static_cast<unsigned char>(s[i + 2]);
            if (b0 == 0xE1u && b1 == 0x9Au && b2 == 0x80u) {
                return 3;  // U+1680 OGHAM SPACE MARK
            }
            if (b0 == 0xE2u) {
                if (b1 == 0x80u &&
                    ((b2 >= 0x80u && b2 <= 0x8Au) || b2 == 0xA8u || b2 == 0xA9u ||
                     b2 == 0xAFu)) {
                    return 3;  // U+2000..U+200A, U+2028, U+2029, U+202F
                }
                if (b1 == 0x81u && b2 == 0x9Fu) {
                    return 3;  // U+205F MEDIUM MATHEMATICAL SPACE
                }
                return 0;
            }
            if (b0 == 0xE3u && b1 == 0x80u && b2 == 0x80u) {
                return 3;  // U+3000 IDEOGRAPHIC SPACE
            }
        }
        return 0;
    }

    // Strictly linear-time single-pass whitespace tokenizer with max_tokens & max_token_len caps.
    void tokenize(std::string_view line, TokenBuffer& out) const {
        std::size_t i = 0;
        const std::size_t n = line.size();
        while (i < n && out.size() < max_tokens_) {
            while (i < n) {
                const std::size_t ws = whitespace_len(line, i);
                if (ws == 0) {
                    break;
                }
                i += ws;
            }
            if (i >= n) {
                break;
            }
            const std::size_t start = i;
            while (i < n) {
                const std::size_t ws = whitespace_len(line, i);
                if (ws != 0) {
                    break;
                }
                ++i;
            }
            const std::size_t tok_len = std::min(i - start, max_token_len_);
            out.push_back(line.substr(start, tok_len));
        }
    }

    [[nodiscard]] static bool has_ascii_digit(std::string_view token) noexcept {
        for (char c : token) {
            if (c >= '0' && c <= '9') {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] static std::string_view token_key(std::string_view token) noexcept {
        return has_ascii_digit(token) ? kWildcard : token;
    }

    [[nodiscard]] static double similarity(
        const std::vector<std::string>& tmpl,
        std::span<const std::string_view> tokens) noexcept {
        const std::size_t max_len = std::max(tmpl.size(), tokens.size());
        if (max_len == 0) {
            return 1.0;
        }
        const std::size_t min_len = std::min(tmpl.size(), tokens.size());
        std::size_t matches = 0;
        for (std::size_t i = 0; i < min_len; ++i) {
            if (tmpl[i] == kWildcard || tmpl[i] == tokens[i]) {
                ++matches;
            }
        }
        return static_cast<double>(matches) / static_cast<double>(max_len);
    }

    static void merge_in_place(
        std::vector<std::string>& tmpl, std::span<const std::string_view> tokens) {
        const std::size_t min_len = std::min(tmpl.size(), tokens.size());
        for (std::size_t i = 0; i < min_len; ++i) {
            if (tmpl[i] != kWildcard && tmpl[i] != tokens[i]) {
                tmpl[i] = "*";
            }
        }
        if (tokens.size() > tmpl.size()) {
            tmpl.reserve(tokens.size());
            for (std::size_t i = tmpl.size(); i < tokens.size(); ++i) {
                tmpl.emplace_back(tokens[i]);
            }
        }
    }

    [[nodiscard]] std::uint32_t best_match_unlocked(
        const std::vector<std::uint32_t>& cluster_ids,
        std::span<const std::string_view> tokens) const noexcept {
        std::uint32_t best = kInvalidIndex;
        double best_sim = st_;
        for (std::uint32_t cid : cluster_ids) {
            const double sim = similarity(clusters_[cid].tmpl, tokens);
            if (sim < st_) {
                continue;
            }
            if (best == kInvalidIndex || sim > best_sim) {
                best = cid;
                best_sim = sim;
            }
        }
        return best;
    }

    [[nodiscard]] std::uint32_t search_unlocked(
        std::span<const std::string_view> tokens) const noexcept {
        std::uint32_t node_idx = 0;
        if (const std::uint32_t m = best_match_unlocked(nodes_[node_idx].cluster_ids, tokens);
            m != kInvalidIndex) {
            return m;
        }

        const auto len_it = nodes_[node_idx].length_children.find(tokens.size());
        if (len_it == nodes_[node_idx].length_children.end()) {
            return kInvalidIndex;
        }
        node_idx = len_it->second;
        if (const std::uint32_t m = best_match_unlocked(nodes_[node_idx].cluster_ids, tokens);
            m != kInvalidIndex) {
            return m;
        }

        const int token_layers = depth_ - 2;
        for (int level = 0; level < token_layers; ++level) {
            std::uint32_t child_idx = kInvalidIndex;
            const auto pos = static_cast<std::size_t>(level);
            if (pos >= tokens.size()) {
                child_idx = nodes_[node_idx].missing_child;
            } else {
                const std::string_view key = token_key(tokens[pos]);
                const auto tok_it = nodes_[node_idx].token_children.find(key);
                if (tok_it != nodes_[node_idx].token_children.end()) {
                    child_idx = tok_it->second;
                }
            }
            if (child_idx == kInvalidIndex) {
                return kInvalidIndex;
            }
            node_idx = child_idx;
            if (const std::uint32_t m = best_match_unlocked(nodes_[node_idx].cluster_ids, tokens);
                m != kInvalidIndex) {
                return m;
            }
        }
        return kInvalidIndex;
    }

    [[nodiscard]] std::uint32_t alloc_node(
        std::uint32_t level,
        std::uint32_t parent,
        EdgeKind edge_kind,
        std::size_t len_key,
        std::string tok_key) {
        std::uint32_t idx = kInvalidIndex;
        if (!free_node_slots_.empty()) {
            idx = free_node_slots_.back();
            free_node_slots_.pop_back();
            TreeNode& node = nodes_[idx];
            node.reset_storage();
            node.level = level;
            node.parent = parent;
            node.parent_edge_kind = edge_kind;
            node.parent_length_key = len_key;
            node.parent_token_key = std::move(tok_key);
            node.alive = true;
        } else {
            if (nodes_.size() >= static_cast<std::size_t>(kInvalidIndex)) {
                throw SadException(SadError::Overflow, "DrainLogParser node table overflow");
            }
            idx = static_cast<std::uint32_t>(nodes_.size());
            TreeNode node;
            node.level = level;
            node.parent = parent;
            node.parent_edge_kind = edge_kind;
            node.parent_length_key = len_key;
            node.parent_token_key = std::move(tok_key);
            node.alive = true;
            nodes_.push_back(std::move(node));
        }
        ++active_nodes_;
        return idx;
    }

    [[nodiscard]] std::uint32_t alloc_cluster(
        std::span<const std::string_view> tokens, std::uint64_t event_id) {
        std::uint32_t cid = kInvalidIndex;
        if (!free_cluster_slots_.empty()) {
            cid = free_cluster_slots_.back();
            free_cluster_slots_.pop_back();
            LogCluster& cl = clusters_[cid];
            cl.tmpl.clear();
            cl.tmpl.reserve(tokens.size());
            for (std::string_view tok : tokens) {
                cl.tmpl.emplace_back(tok);
            }
            cl.event_id = event_id;
            cl.size = 1;
            cl.owner_node = kInvalidIndex;
            cl.alive = true;
        } else {
            if (clusters_.size() >= static_cast<std::size_t>(kInvalidIndex)) {
                throw SadException(SadError::Overflow, "DrainLogParser cluster table overflow");
            }
            cid = static_cast<std::uint32_t>(clusters_.size());
            LogCluster cl;
            cl.tmpl.reserve(tokens.size());
            for (std::string_view tok : tokens) {
                cl.tmpl.emplace_back(tok);
            }
            cl.event_id = event_id;
            cl.size = 1;
            cl.owner_node = kInvalidIndex;
            cl.alive = true;
            clusters_.push_back(std::move(cl));
        }
        ++active_clusters_;
        fifo_order_.push_back(cid);
        return cid;
    }

    void evict_oldest_cluster_unlocked() {
        while (!fifo_order_.empty()) {
            const std::uint32_t victim = fifo_order_.front();
            fifo_order_.pop_front();
            if (victim >= clusters_.size() || !clusters_[victim].alive) {
                continue;
            }
            const std::uint32_t owner = clusters_[victim].owner_node;
            if (owner != kInvalidIndex && owner < nodes_.size() && nodes_[owner].alive) {
                auto& cids = nodes_[owner].cluster_ids;
                auto it = std::find(cids.begin(), cids.end(), victim);
                if (it != cids.end()) {
                    cids.erase(it);
                }
            }
            std::vector<std::string>().swap(clusters_[victim].tmpl);
            clusters_[victim].event_id = 0;
            clusters_[victim].size = 0;
            clusters_[victim].owner_node = kInvalidIndex;
            clusters_[victim].alive = false;
            free_cluster_slots_.push_back(victim);
            --active_clusters_;

            // Prune emptied branch upward (never pruning root node 0) so live nodes remain
            // strictly bounded by 1 + (depth - 1) * max_clusters under adversarial streams.
            std::uint32_t cur = owner;
            while (cur != 0 && cur != kInvalidIndex && nodes_[cur].alive &&
                   nodes_[cur].cluster_ids.empty() && nodes_[cur].child_count() == 0) {
                const std::uint32_t p = nodes_[cur].parent;
                const EdgeKind kind = nodes_[cur].parent_edge_kind;
                const std::size_t len_k = nodes_[cur].parent_length_key;
                std::string tok_k = std::move(nodes_[cur].parent_token_key);
                if (p != kInvalidIndex && p < nodes_.size() && nodes_[p].alive) {
                    if (kind == EdgeKind::Length) {
                        nodes_[p].length_children.erase(len_k);
                    } else if (kind == EdgeKind::Missing) {
                        if (nodes_[p].missing_child == cur) {
                            nodes_[p].missing_child = kInvalidIndex;
                        }
                    } else if (kind == EdgeKind::Token) {
                        nodes_[p].token_children.erase(tok_k);
                    }
                }
                nodes_[cur].reset_storage();
                free_node_slots_.push_back(cur);
                --active_nodes_;
                cur = p;
            }
            return;
        }
    }

    void insert_unlocked(std::uint32_t cluster_idx, std::span<const std::string_view> tokens) {
        std::uint32_t node_idx = 0;
        const std::size_t len = tokens.size();

        auto len_it = nodes_[node_idx].length_children.find(len);
        if (len_it == nodes_[node_idx].length_children.end()) {
            if (nodes_[node_idx].child_count() >= max_child_) {
                nodes_[node_idx].cluster_ids.push_back(cluster_idx);
                clusters_[cluster_idx].owner_node = node_idx;
                return;
            }
            const std::uint32_t child_idx =
                alloc_node(1u, node_idx, EdgeKind::Length, len, {});
            nodes_[node_idx].length_children.emplace(len, child_idx);
            node_idx = child_idx;
        } else {
            node_idx = len_it->second;
        }

        const int token_layers = depth_ - 2;
        for (int level = 0; level < token_layers; ++level) {
            const auto pos = static_cast<std::size_t>(level);
            if (pos >= tokens.size()) {
                if (nodes_[node_idx].missing_child == kInvalidIndex) {
                    if (nodes_[node_idx].child_count() >= max_child_) {
                        nodes_[node_idx].cluster_ids.push_back(cluster_idx);
                        clusters_[cluster_idx].owner_node = node_idx;
                        return;
                    }
                    const std::uint32_t child_idx = alloc_node(
                        static_cast<std::uint32_t>(level + 2),
                        node_idx,
                        EdgeKind::Missing,
                        0,
                        {});
                    nodes_[node_idx].missing_child = child_idx;
                    node_idx = child_idx;
                } else {
                    node_idx = nodes_[node_idx].missing_child;
                }
            } else {
                const std::string_view key = token_key(tokens[pos]);
                auto tok_it = nodes_[node_idx].token_children.find(key);
                if (tok_it == nodes_[node_idx].token_children.end()) {
                    if (nodes_[node_idx].child_count() >= max_child_) {
                        nodes_[node_idx].cluster_ids.push_back(cluster_idx);
                        clusters_[cluster_idx].owner_node = node_idx;
                        return;
                    }
                    std::string key_str(key);
                    const std::uint32_t child_idx = alloc_node(
                        static_cast<std::uint32_t>(level + 2),
                        node_idx,
                        EdgeKind::Token,
                        0,
                        key_str);
                    nodes_[node_idx].token_children.emplace(std::move(key_str), child_idx);
                    node_idx = child_idx;
                } else {
                    node_idx = tok_it->second;
                }
            }
        }

        nodes_[node_idx].cluster_ids.push_back(cluster_idx);
        clusters_[cluster_idx].owner_node = node_idx;
    }

    [[nodiscard]] std::uint32_t find_or_create_unlocked(
        std::span<const std::string_view> tokens) {
        const std::uint32_t found = search_unlocked(tokens);
        if (found != kInvalidIndex) {
            ++clusters_[found].size;
            merge_in_place(clusters_[found].tmpl, tokens);
            return found;
        }
        while (active_clusters_ >= max_clusters_) {
            evict_oldest_cluster_unlocked();
        }
        const std::uint64_t ev_id = next_id_++;
        const std::uint32_t cid = alloc_cluster(tokens, ev_id);
        insert_unlocked(cid, tokens);
        return cid;
    }

    int depth_ = 4;
    double st_ = 0.4;
    std::size_t max_child_ = 100;
    std::size_t max_clusters_ = 100000;
    std::size_t max_tokens_ = 4096;
    std::size_t max_token_len_ = 1024;
    std::uint64_t next_id_ = 1;

    std::vector<TreeNode> nodes_;
    std::vector<std::uint32_t> free_node_slots_;
    std::vector<LogCluster> clusters_;
    std::vector<std::uint32_t> free_cluster_slots_;
    std::deque<std::uint32_t> fifo_order_;
    std::size_t active_nodes_ = 0;
    std::size_t active_clusters_ = 0;

    mutable BusyFlag busy_;
};

}  // namespace sad::transforms
