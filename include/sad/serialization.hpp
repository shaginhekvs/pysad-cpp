#pragma once

#include <sad/config.hpp>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace sad {

inline constexpr std::array<std::uint8_t, 4> kSnapshotMagic = {'S', 'A', 'D', '1'};
inline constexpr std::size_t kSnapshotHeaderSize = 24;  // 4 magic + 4 version + 8 payload_size + 8 checksum

// FNV-1a 64-bit checksum for binary snapshot integrity verification.
[[nodiscard]] inline constexpr std::uint64_t fnv1a_64_update(
    std::uint64_t hash, std::span<const std::uint8_t> data) noexcept {
    constexpr std::uint64_t kPrime = 1099511628211ULL;
    for (std::uint8_t b : data) {
        hash ^= static_cast<std::uint64_t>(b);
        hash *= kPrime;
    }
    return hash;
}

[[nodiscard]] inline constexpr std::uint64_t fnv1a_64(
    std::span<const std::uint8_t> data) noexcept {
    constexpr std::uint64_t kOffsetBasis = 14695981039346656037ULL;
    return fnv1a_64_update(kOffsetBasis, data);
}

namespace detail {

inline void append_le_u32(std::vector<std::uint8_t>& buf, std::uint32_t v) {
    buf.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<std::uint8_t>((v >> 8u) & 0xFFu));
    buf.push_back(static_cast<std::uint8_t>((v >> 16u) & 0xFFu));
    buf.push_back(static_cast<std::uint8_t>((v >> 24u) & 0xFFu));
}

inline void append_le_u64(std::vector<std::uint8_t>& buf, std::uint64_t v) {
    for (unsigned int shift = 0; shift < 64u; shift += 8u) {
        buf.push_back(static_cast<std::uint8_t>((v >> shift) & 0xFFu));
    }
}

[[nodiscard]] inline std::uint32_t load_le_u32(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8u) |
           (static_cast<std::uint32_t>(p[2]) << 16u) |
           (static_cast<std::uint32_t>(p[3]) << 24u);
}

[[nodiscard]] inline std::uint64_t load_le_u64(const std::uint8_t* p) noexcept {
    std::uint64_t v = 0;
    for (unsigned int i = 0; i < 8u; ++i) {
        v |= (static_cast<std::uint64_t>(p[i]) << (i * 8u));
    }
    return v;
}

}  // namespace detail

class SnapshotWriter {
public:
    explicit SnapshotWriter(std::uint32_t schema_version = 1)
        : schema_version_(schema_version) {
        payload_.reserve(256);
    }

    void write_u8(std::uint8_t v) { payload_.push_back(v); }
    void write_bool(bool v) { payload_.push_back(v ? 1u : 0u); }
    void write_u32(std::uint32_t v) { detail::append_le_u32(payload_, v); }
    void write_i32(std::int32_t v) { write_u32(static_cast<std::uint32_t>(v)); }
    void write_u64(std::uint64_t v) { detail::append_le_u64(payload_, v); }
    void write_i64(std::int64_t v) { write_u64(static_cast<std::uint64_t>(v)); }

    void write_f32(float v) {
        write_u32(std::bit_cast<std::uint32_t>(v));
    }

    void write_f64(double v) {
        write_u64(std::bit_cast<std::uint64_t>(v));
    }

    void write_bytes(std::span<const std::uint8_t> bytes) {
        write_u64(static_cast<std::uint64_t>(bytes.size()));
        payload_.insert(payload_.end(), bytes.begin(), bytes.end());
    }

    void write_string(const std::string& s) {
        write_u64(static_cast<std::uint64_t>(s.size()));
        payload_.insert(
            payload_.end(),
            reinterpret_cast<const std::uint8_t*>(s.data()),
            reinterpret_cast<const std::uint8_t*>(s.data() + s.size()));
    }

    template <typename T>
    void write_vector(std::span<const T> vec) {
        static_assert(
            std::is_same_v<T, std::uint8_t> || std::is_same_v<T, std::uint32_t> ||
                std::is_same_v<T, std::int32_t> || std::is_same_v<T, std::uint64_t> ||
                std::is_same_v<T, std::int64_t> || std::is_same_v<T, float> ||
                std::is_same_v<T, double>,
            "Unsupported vector element type in SnapshotWriter");
        write_u64(static_cast<std::uint64_t>(vec.size()));
        for (const T& v : vec) {
            if constexpr (std::is_same_v<T, std::uint8_t>) write_u8(v);
            else if constexpr (std::is_same_v<T, std::uint32_t>) write_u32(v);
            else if constexpr (std::is_same_v<T, std::int32_t>) write_i32(v);
            else if constexpr (std::is_same_v<T, std::uint64_t>) write_u64(v);
            else if constexpr (std::is_same_v<T, std::int64_t>) write_i64(v);
            else if constexpr (std::is_same_v<T, float>) write_f32(v);
            else if constexpr (std::is_same_v<T, double>) write_f64(v);
        }
    }

    template <typename T>
    void write_vector(const std::vector<T>& vec) {
        write_vector(std::span<const T>(vec.data(), vec.size()));
    }

    [[nodiscard]] std::vector<std::uint8_t> finalize() const {
        std::vector<std::uint8_t> out;
        out.reserve(kSnapshotHeaderSize + payload_.size());
        out.insert(out.end(), kSnapshotMagic.begin(), kSnapshotMagic.end());
        detail::append_le_u32(out, schema_version_);
        detail::append_le_u64(out, static_cast<std::uint64_t>(payload_.size()));

        // Checksum covers header prefix (magic + version + payload_size) + payload bytes.
        std::uint64_t checksum = fnv1a_64(std::span<const std::uint8_t>(out.data(), out.size()));
        checksum = fnv1a_64_update(checksum, std::span<const std::uint8_t>(payload_.data(), payload_.size()));
        detail::append_le_u64(out, checksum);
        out.insert(out.end(), payload_.begin(), payload_.end());
        return out;
    }

    [[nodiscard]] std::size_t payload_size() const noexcept { return payload_.size(); }

private:
    std::uint32_t schema_version_;
    std::vector<std::uint8_t> payload_;
};

class SnapshotReader {
public:
    SnapshotReader(
        std::span<const std::uint8_t> data,
        std::uint32_t min_version = 1,
        std::uint32_t max_version = 1) {
        if (data.size() < kSnapshotHeaderSize) {
            throw SadException(SadError::SerializationCorrupt, "Snapshot shorter than header");
        }
        if (std::memcmp(data.data(), kSnapshotMagic.data(), kSnapshotMagic.size()) != 0) {
            throw SadException(SadError::SerializationCorrupt, "Invalid snapshot magic header");
        }
        schema_version_ = detail::load_le_u32(data.data() + 4);
        if (schema_version_ < min_version || schema_version_ > max_version) {
            throw SadException(
                SadError::SerializationVersionMismatch,
                "Snapshot schema version " + std::to_string(schema_version_) +
                    " not in [" + std::to_string(min_version) + ", " +
                    std::to_string(max_version) + "]");
        }
        const std::uint64_t declared_payload = detail::load_le_u64(data.data() + 8);
        const std::uint64_t stored_checksum = detail::load_le_u64(data.data() + 16);
        const std::size_t actual_payload = data.size() - kSnapshotHeaderSize;
        if (declared_payload != static_cast<std::uint64_t>(actual_payload)) {
            throw SadException(
                SadError::SerializationCorrupt,
                "Snapshot payload length mismatch (declared=" + std::to_string(declared_payload) +
                    ", actual=" + std::to_string(actual_payload) + ")");
        }

        std::uint64_t computed = fnv1a_64(data.subspan(0, 16));
        computed = fnv1a_64_update(computed, data.subspan(kSnapshotHeaderSize));
        if (computed != stored_checksum) {
            throw SadException(SadError::SerializationCorrupt, "Snapshot checksum mismatch");
        }

        payload_ = data.subspan(kSnapshotHeaderSize);
        offset_ = 0;
    }

    [[nodiscard]] std::uint32_t schema_version() const noexcept { return schema_version_; }
    [[nodiscard]] std::size_t remaining() const noexcept { return payload_.size() - offset_; }

    void verify_exhausted() const {
        if (remaining() != 0) {
            throw SadException(
                SadError::SerializationCorrupt,
                "Snapshot has " + std::to_string(remaining()) + " trailing unconsumed bytes");
        }
    }

    [[nodiscard]] std::uint8_t read_u8() {
        require_bytes(1);
        return payload_[offset_++];
    }

    [[nodiscard]] bool read_bool() {
        const std::uint8_t b = read_u8();
        if (b > 1u) {
            throw SadException(SadError::SerializationCorrupt, "Invalid boolean byte in snapshot");
        }
        return b == 1u;
    }

    [[nodiscard]] std::uint32_t read_u32() {
        require_bytes(4);
        const std::uint32_t v = detail::load_le_u32(payload_.data() + offset_);
        offset_ += 4;
        return v;
    }

    [[nodiscard]] std::int32_t read_i32() {
        return static_cast<std::int32_t>(read_u32());
    }

    [[nodiscard]] std::uint64_t read_u64() {
        require_bytes(8);
        const std::uint64_t v = detail::load_le_u64(payload_.data() + offset_);
        offset_ += 8;
        return v;
    }

    [[nodiscard]] std::int64_t read_i64() {
        return static_cast<std::int64_t>(read_u64());
    }

    [[nodiscard]] float read_f32() {
        return std::bit_cast<float>(read_u32());
    }

    [[nodiscard]] float read_f32_finite() {
        const float v = read_f32();
        if (!std::isfinite(v)) {
            throw SadException(SadError::SerializationCorrupt, "Non-finite float32 in snapshot");
        }
        return v;
    }

    [[nodiscard]] double read_f64() {
        return std::bit_cast<double>(read_u64());
    }

    [[nodiscard]] double read_f64_finite() {
        const double v = read_f64();
        if (!std::isfinite(v)) {
            throw SadException(SadError::SerializationCorrupt, "Non-finite float64 in snapshot");
        }
        return v;
    }

    [[nodiscard]] std::string read_string(std::size_t max_len = 1ULL * 1024ULL * 1024ULL) {
        const std::uint64_t len64 = read_u64();
        if (len64 > static_cast<std::uint64_t>(max_len)) {
            throw SadException(SadError::SerializationCorrupt, "Snapshot string exceeds max_len");
        }
        const std::size_t len = static_cast<std::size_t>(len64);
        require_bytes(len);
        std::string s(reinterpret_cast<const char*>(payload_.data() + offset_), len);
        offset_ += len;
        return s;
    }

    template <typename T>
    [[nodiscard]] std::vector<T> read_vector(std::size_t max_count = 16ULL * 1024ULL * 1024ULL) {
        static_assert(
            std::is_same_v<T, std::uint8_t> || std::is_same_v<T, std::uint32_t> ||
                std::is_same_v<T, std::int32_t> || std::is_same_v<T, std::uint64_t> ||
                std::is_same_v<T, std::int64_t> || std::is_same_v<T, float> ||
                std::is_same_v<T, double>,
            "Unsupported vector element type in SnapshotReader");
        const std::uint64_t count64 = read_u64();
        if (count64 > static_cast<std::uint64_t>(max_count)) {
            throw SadException(SadError::SerializationCorrupt, "Snapshot vector count exceeds max_count");
        }
        const std::size_t count = static_cast<std::size_t>(count64);
        std::size_t needed_bytes = 0;
        if (!checked_mul(count, sizeof(T), needed_bytes)) {
            throw SadException(SadError::Overflow, "Snapshot vector byte size overflow");
        }
        require_bytes(needed_bytes);

        std::vector<T> out;
        out.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            if constexpr (std::is_same_v<T, std::uint8_t>) out.push_back(read_u8());
            else if constexpr (std::is_same_v<T, std::uint32_t>) out.push_back(read_u32());
            else if constexpr (std::is_same_v<T, std::int32_t>) out.push_back(read_i32());
            else if constexpr (std::is_same_v<T, std::uint64_t>) out.push_back(read_u64());
            else if constexpr (std::is_same_v<T, std::int64_t>) out.push_back(read_i64());
            else if constexpr (std::is_same_v<T, float>) out.push_back(read_f32());
            else if constexpr (std::is_same_v<T, double>) out.push_back(read_f64());
        }
        return out;
    }

private:
    void require_bytes(std::size_t n) const {
        if (n > remaining()) {
            throw SadException(
                SadError::SerializationCorrupt,
                "Unexpected EOF in snapshot (needed " + std::to_string(n) +
                    " bytes, remaining " + std::to_string(remaining()) + ")");
        }
    }

    std::uint32_t schema_version_ = 0;
    std::span<const std::uint8_t> payload_;
    std::size_t offset_ = 0;
};

// O(N) iterative DFS binary tree validator:
// Proves all reachable child indices are in bounds, graph has no cycles or shared-child DAGs,
// and every node satisfies depth <= max_depth (hard capped at kMaxTreeDepth = 62, i.e., depth < 63).
// Returns the number of reachable nodes from `root`.
inline std::size_t validate_binary_tree_acyclic(
    std::span<const std::uint32_t> left,
    std::span<const std::uint32_t> right,
    std::uint32_t root,
    std::size_t max_depth = kMaxTreeDepth) {
    if (left.size() != right.size()) {
        throw SadException(
            SadError::SerializationCorrupt,
            "Binary tree left/right array size mismatch");
    }
    if (max_depth > kMaxTreeDepth) {
        throw SadException(
            SadError::TreeDepthExceeded,
            "Requested max_depth exceeds kMaxTreeDepth (62)");
    }
    if (root == kInvalidIndex) {
        return 0;
    }

    const std::size_t n = left.size();
    if (static_cast<std::size_t>(root) >= n) {
        throw SadException(
            SadError::SerializationCorrupt,
            "Binary tree root index out of bounds");
    }

    std::vector<std::uint8_t> visited(n, 0u);
    std::vector<std::pair<std::uint32_t, std::size_t>> stack;
    stack.reserve(std::min<std::size_t>(n, max_depth + 2));

    visited[root] = 1u;
    stack.emplace_back(root, 0ULL);
    std::size_t reachable = 0;

    while (!stack.empty()) {
        const auto [node, depth] = stack.back();
        stack.pop_back();
        ++reachable;

        const std::array<std::uint32_t, 2> children = {left[node], right[node]};
        for (std::uint32_t child : children) {
            if (child == kInvalidIndex) {
                continue;
            }
            if (static_cast<std::size_t>(child) >= n) {
                throw SadException(
                    SadError::SerializationCorrupt,
                    "Binary tree child index " + std::to_string(child) +
                        " out of bounds (n=" + std::to_string(n) + ")");
            }
            if (depth + 1 > max_depth) {
                throw SadException(
                    SadError::TreeDepthExceeded,
                    "Binary tree exceeds max_depth " + std::to_string(max_depth));
            }
            if (visited[child] != 0u) {
                throw SadException(
                    SadError::CycleDetected,
                    "Binary tree contains a cycle or shared child at node " +
                        std::to_string(child));
            }
            visited[child] = 1u;
            stack.emplace_back(child, depth + 1);
        }
    }

    return reachable;
}

}  // namespace sad
