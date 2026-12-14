#pragma once

#include <sad/allocators.hpp>
#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/rng.hpp>
#include <sad/serialization.hpp>
#include <sad/simd.hpp>
#include <sad/treeshap.hpp>

#include <algorithm>
#include <array>
#include <bit>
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

namespace xstream_detail {

// Exact unsigned 32-bit MurmurHash3 (x86_32), matching upstream StreamhashProjector._murmurhash3_x86_32
// and mmh3.hash(s, signed=False, seed=k).
[[nodiscard]] inline std::uint32_t murmurhash3_x86_32(
    const std::uint8_t* data, std::size_t len, std::uint32_t seed) noexcept {
    constexpr std::uint32_t c1 = 0xCC9E2D51u;
    constexpr std::uint32_t c2 = 0x1B873593u;

    std::uint32_t h1 = seed;
    const std::size_t nblocks = len >> 2u;

    for (std::size_t b = 0; b < nblocks; ++b) {
        const std::size_t off = b << 2u;
        std::uint32_t k1 =
            static_cast<std::uint32_t>(data[off]) |
            (static_cast<std::uint32_t>(data[off + 1]) << 8u) |
            (static_cast<std::uint32_t>(data[off + 2]) << 16u) |
            (static_cast<std::uint32_t>(data[off + 3]) << 24u);
        k1 *= c1;
        k1 = std::rotl(k1, 15);
        k1 *= c2;

        h1 ^= k1;
        h1 = std::rotl(h1, 13);
        h1 = h1 * 5u + 0xE6546B64u;
    }

    const std::size_t tail_off = nblocks << 2u;
    const std::size_t tail_size = len & 3u;
    if (tail_size != 0) {
        std::uint32_t k1 = 0u;
        if (tail_size >= 3u) {
            k1 ^= static_cast<std::uint32_t>(data[tail_off + 2]) << 16u;
        }
        if (tail_size >= 2u) {
            k1 ^= static_cast<std::uint32_t>(data[tail_off + 1]) << 8u;
        }
        k1 ^= static_cast<std::uint32_t>(data[tail_off]);
        k1 *= c1;
        k1 = std::rotl(k1, 15);
        k1 *= c2;
        h1 ^= k1;
    }

    h1 ^= static_cast<std::uint32_t>(len);
    h1 ^= (h1 >> 16u);
    h1 *= 0x85EBCA6Bu;
    h1 ^= (h1 >> 13u);
    h1 *= 0xC2B2AE35u;
    h1 ^= (h1 >> 16u);
    return h1;
}

[[nodiscard]] inline std::uint64_t hash_i32_key(
    const std::int32_t* key, std::size_t key_len) noexcept {
    // Fast 64-bit SplitMix/FNV avalanche over int32 words (zero UB).
    std::uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<std::uint64_t>(key_len) * 0xBF58476D1CE4E5B9ULL);
    for (std::size_t i = 0; i < key_len; ++i) {
        std::uint64_t w = static_cast<std::uint64_t>(static_cast<std::uint32_t>(key[i]));
        w = (w ^ (w >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        h ^= w + 0x9E3779B97F4A7C15ULL + (h << 6u) + (h >> 2u);
    }
    h ^= h >> 30u;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27u;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31u;
    return h;
}

[[nodiscard]] inline std::int32_t floor_to_i32(double v) noexcept {
    const double fl = std::floor(v);
    if (fl >= 2147483647.0) {
        return std::numeric_limits<std::int32_t>::max();
    }
    if (fl <= -2147483648.0) {
        return std::numeric_limits<std::int32_t>::min();
    }
    return static_cast<std::int32_t>(fl);
}

// Flat open-addressing hash table mapping fixed-length int32_t bin keys -> uint32_t counts.
// Retains allocated arena & bucket buffers across window clears for zero steady-state fragmentation.
class BinCountTable {
public:
    BinCountTable(std::size_t key_len, std::size_t max_bytes)
        : key_len_(key_len), max_bytes_(max_bytes) {}

    void reset_key_len(std::size_t key_len) {
        key_len_ = key_len;
        buckets_.clear();
        key_storage_.clear();
        hashes_.clear();
        counts_.clear();
    }

    void clear() noexcept {
        if (!buckets_.empty()) {
            std::fill(buckets_.begin(), buckets_.end(), kInvalidIndex);
        }
        key_storage_.clear();
        hashes_.clear();
        counts_.clear();
    }

    void swap(BinCountTable& other) noexcept {
        std::swap(key_len_, other.key_len_);
        std::swap(max_bytes_, other.max_bytes_);
        buckets_.swap(other.buckets_);
        key_storage_.swap(other.key_storage_);
        hashes_.swap(other.hashes_);
        counts_.swap(other.counts_);
    }

    [[nodiscard]] std::size_t size() const noexcept { return counts_.size(); }
    [[nodiscard]] bool empty() const noexcept { return counts_.empty(); }
    [[nodiscard]] std::size_t key_len() const noexcept { return key_len_; }

    [[nodiscard]] std::uint32_t get(const std::int32_t* key, std::uint64_t h) const noexcept {
        if (buckets_.empty()) {
            return 0u;
        }
        const std::size_t mask = buckets_.size() - 1;
        std::size_t idx = static_cast<std::size_t>(h) & mask;
        const std::size_t key_bytes = key_len_ * sizeof(std::int32_t);
        for (;;) {
            const std::uint32_t entry = buckets_[idx];
            if (entry == kInvalidIndex) {
                return 0u;
            }
            if (hashes_[entry] == h &&
                std::memcmp(
                    key_storage_.data() + static_cast<std::size_t>(entry) * key_len_,
                    key,
                    key_bytes) == 0) {
                return counts_[entry];
            }
            idx = (idx + 1) & mask;
        }
    }

    void increment(const std::int32_t* key, std::uint64_t h, std::uint32_t delta = 1u) {
        if (buckets_.empty() || (counts_.size() + 1) * 10 >= buckets_.size() * 7) {
            rehash(buckets_.empty() ? 1024ULL : (buckets_.size() * 2ULL));
        }
        const std::size_t mask = buckets_.size() - 1;
        std::size_t idx = static_cast<std::size_t>(h) & mask;
        const std::size_t key_bytes = key_len_ * sizeof(std::int32_t);
        for (;;) {
            const std::uint32_t entry = buckets_[idx];
            if (entry == kInvalidIndex) {
                const std::size_t new_entry = counts_.size();
                if (new_entry >= static_cast<std::size_t>(kInvalidIndex)) {
                    throw SadException(SadError::Overflow, "xStream BinCountTable entry limit exceeded");
                }
                check_growth_budget(new_entry + 1, buckets_.size());
                buckets_[idx] = static_cast<std::uint32_t>(new_entry);
                key_storage_.insert(key_storage_.end(), key, key + key_len_);
                hashes_.push_back(h);
                counts_.push_back(delta);
                return;
            }
            if (hashes_[entry] == h &&
                std::memcmp(
                    key_storage_.data() + static_cast<std::size_t>(entry) * key_len_,
                    key,
                    key_bytes) == 0) {
                counts_[entry] += delta;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    void write_to(SnapshotWriter& writer) const {
        writer.write_u64(static_cast<std::uint64_t>(counts_.size()));
        writer.write_vector(key_storage_);
        writer.write_vector(counts_);
    }

    void read_from(SnapshotReader& reader, std::size_t expected_key_len, std::size_t max_bytes) {
        const std::uint64_t num_entries64 = reader.read_u64();
        std::size_t expected_keys = 0;
        if (num_entries64 > static_cast<std::uint64_t>(kInvalidIndex - 1u) ||
            !checked_mul(static_cast<std::size_t>(num_entries64), expected_key_len, expected_keys)) {
            throw SadException(SadError::SerializationCorrupt, "xStream snapshot BinCountTable size overflow");
        }
        const std::size_t num_entries = static_cast<std::size_t>(num_entries64);

        // Enforce byte budget before decoding arrays.
        std::size_t b_keys = 0, b_meta = 0, b_tot = 0;
        if (!checked_mul(expected_keys, sizeof(std::int32_t), b_keys) ||
            !checked_mul(num_entries, sizeof(std::uint32_t) + sizeof(std::uint64_t), b_meta) ||
            !checked_add(b_keys, b_meta, b_tot) ||
            b_tot > max_bytes) {
            throw SadException(SadError::OutOfMemory, "xStream snapshot BinCountTable exceeds max_bytes");
        }

        auto keys = reader.read_vector<std::int32_t>(expected_keys);
        auto cnts = reader.read_vector<std::uint32_t>(num_entries);
        if (keys.size() != expected_keys || cnts.size() != num_entries) {
            throw SadException(SadError::SerializationCorrupt, "xStream snapshot BinCountTable length mismatch");
        }

        BinCountTable rebuilt(expected_key_len, max_bytes);
        if (num_entries > 0) {
            std::size_t cap = 1024ULL;
            while (cap * 7 < (num_entries + 1) * 10) {
                if (!checked_mul(cap, 2ULL, cap)) {
                    throw SadException(SadError::Overflow, "xStream snapshot bucket size overflow");
                }
            }
            rebuilt.rehash(cap);
            rebuilt.key_storage_.reserve(expected_keys);
            rebuilt.hashes_.reserve(num_entries);
            rebuilt.counts_.reserve(num_entries);
            for (std::size_t e = 0; e < num_entries; ++e) {
                const std::int32_t* kptr = keys.data() + e * expected_key_len;
                const std::uint64_t h = hash_i32_key(kptr, expected_key_len);
                rebuilt.increment(kptr, h, cnts[e]);
            }
        }
        swap(rebuilt);
    }

private:
    void check_growth_budget(std::size_t entries, std::size_t num_buckets) const {
        std::size_t key_bytes = 0;
        std::size_t entry_meta = 0;
        std::size_t bucket_bytes = 0;
        std::size_t total = 0;
        if (!checked_mul3(entries, key_len_, sizeof(std::int32_t), key_bytes) ||
            !checked_mul(entries, sizeof(std::uint64_t) + sizeof(std::uint32_t), entry_meta) ||
            !checked_mul(num_buckets, sizeof(std::uint32_t), bucket_bytes) ||
            !checked_add(key_bytes, entry_meta, total) ||
            !checked_add(total, bucket_bytes, total)) {
            throw SadException(SadError::Overflow, "xStream BinCountTable byte size overflow");
        }
        if (total > max_bytes_) {
            throw SadException(SadError::OutOfMemory, "xStream BinCountTable exceeds max_bytes ceiling");
        }
    }

    void rehash(std::size_t new_cap) {
        check_growth_budget(counts_.size() + 1, new_cap);
        std::vector<std::uint32_t> next_buckets(new_cap, kInvalidIndex);
        const std::size_t mask = new_cap - 1;
        for (std::size_t e = 0; e < counts_.size(); ++e) {
            std::size_t idx = static_cast<std::size_t>(hashes_[e]) & mask;
            while (next_buckets[idx] != kInvalidIndex) {
                idx = (idx + 1) & mask;
            }
            next_buckets[idx] = static_cast<std::uint32_t>(e);
        }
        buckets_.swap(next_buckets);
    }

    std::size_t key_len_ = 0;
    std::size_t max_bytes_ = kDefaultMaxBytes;
    std::vector<std::uint32_t> buckets_;
    std::vector<std::int32_t> key_storage_;
    std::vector<std::uint64_t> hashes_;
    std::vector<std::uint32_t> counts_;
};

}  // namespace xstream_detail

class xStream {
public:
    static constexpr std::uint32_t kModelTag = 0x58535452u;  // 'XSTR'
    static constexpr std::uint32_t kSchemaVersion = 1u;
    static constexpr double kDensity = 1.0 / 3.0;

    explicit xStream(
        std::size_t num_components = 100,
        std::size_t n_chains = 100,
        std::size_t depth = 15,
        std::size_t window_size = 256,
        std::uint64_t seed = 0,
        std::size_t max_bytes = kDefaultMaxBytes)
        : num_components_(num_components),
          n_chains_(n_chains),
          depth_(depth),
          window_size_(window_size),
          seed_(seed),
          max_bytes_(max_bytes),
          R_(max_bytes),
          fs_(max_bytes),
          rand_arr_(max_bytes),
          deltamax_(max_bytes),
          shift_by_depth_(max_bytes),
          deltamax_by_depth_(max_bytes),
          shift_over_deltamax_(max_bytes),
          slots_(max_bytes),
          first_split_(max_bytes),
          chain_depth_ids_(max_bytes),
          first_window_(max_bytes),
          counts_(depth + 1, max_bytes),
          counts_cur_(depth + 1, max_bytes),
          scratch_(initial_scratch_bytes(num_components, depth, max_bytes), max_bytes) {
        validate_params(num_components_, n_chains_, depth_, window_size_);
        constant_ = std::sqrt(1.0 / kDensity) / std::sqrt(static_cast<double>(num_components_));
        allocate_chain_arrays_unlocked();

        Pcg64Rng rng(seed_);
        init_chains_with_rng_unlocked(rng);
    }

    // Re-initializes half-space chains with an injected IRng (e.g., ReplayRng) and resets stream state.
    template <IRng Rng>
    void init_with_rng(Rng& rng) {
        BusyGuard guard(busy_);
        init_chains_with_rng_unlocked(rng);
    }

    // Direct chain parameter injection for Tier-2 structural parity proofs against Python pysad.
    // fs: flat (n_chains * depth) feature indices in [0, num_components).
    // rand_arr: flat (n_chains * num_components) uniform shifts in [0, 1].
    void set_chains_for_replay(
        std::span<const std::uint32_t> fs,
        std::span<const double> rand_arr) {
        BusyGuard guard(busy_);
        const std::size_t expected_fs = n_chains_ * depth_;
        const std::size_t expected_rand = n_chains_ * num_components_;
        if (fs.size() != expected_fs || rand_arr.size() != expected_rand) {
            throw SadException(
                SadError::DimensionMismatch,
                "xStream set_chains_for_replay array size mismatch");
        }
        for (std::uint32_t f : fs) {
            if (static_cast<std::size_t>(f) >= num_components_) {
                throw SadException(
                    SadError::InvalidArgument,
                    "xStream replay fs index out of bounds");
            }
        }
        validate_finite_span(rand_arr);

        std::memcpy(fs_.data(), fs.data(), expected_fs * sizeof(std::uint32_t));
        std::memcpy(rand_arr_.data(), rand_arr.data(), expected_rand * sizeof(double));
        rebuild_chain_metadata_unlocked();
        reset_window_state_unlocked();
    }

    // Projects a single input vector using exact StreamHash (density = 1/3).
    void project_partial(std::span<const double> x, std::span<double> out_proj) const {
        BusyGuard guard(busy_);
        validate_input_span(x);
        if (out_proj.size() != num_components_) {
            throw SadException(SadError::DimensionMismatch, "xStream project_partial output size mismatch");
        }
        ensure_projection_matrix_unlocked(x.size());
        matvec_f64(R_.data(), x.data(), out_proj.data(), num_components_, x.size());
    }

    void fit_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        validate_input_span(x);
        ensure_projection_matrix_unlocked(x.size());

        ScratchArena::ScopedMark mark(scratch_);
        double* proj = scratch_.allocate<double>(num_components_);
        matvec_f64(R_.data(), x.data(), proj, num_components_, x.size());
        fit_projected_unlocked(proj);
    }

    [[nodiscard]] double score_partial(std::span<const double> x) const {
        BusyGuard guard(busy_);
        validate_input_span(x);
        ensure_projection_matrix_unlocked(x.size());

        ScratchArena::ScopedMark mark(scratch_);
        double* proj = scratch_.allocate<double>(num_components_);
        matvec_f64(R_.data(), x.data(), proj, num_components_, x.size());
        return score_projected_threadsafe_unlocked(proj);
    }

    // Projects once, computes each (chain, depth) bin key once, scores against the reference
    // window BEFORE inserting into counts_cur_, then advances window state.
    [[nodiscard]] double fit_score_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        validate_input_span(x);
        ensure_projection_matrix_unlocked(x.size());

        ScratchArena::ScopedMark mark(scratch_);
        double* proj = scratch_.allocate<double>(num_components_);
        matvec_f64(R_.data(), x.data(), proj, num_components_, x.size());
        return fit_score_projected_unlocked(proj);
    }

    // Exact surrogate (2*depth + 1)-node binary TreeSHAP per chain matching upstream xStream.
    // Returns anomaly score and writes SHAP attributions into out_shap (length num_components).
    [[nodiscard]] double score_explain_partial(
        std::span<const double> x,
        std::span<double> out_shap) const {
        BusyGuard guard(busy_);
        validate_input_span(x);
        if (out_shap.size() != num_components_) {
            throw SadException(
                SadError::DimensionMismatch,
                "xStream score_explain_partial out_shap size must equal num_components");
        }
        ensure_projection_matrix_unlocked(x.size());

        ScratchArena::ScopedMark mark(scratch_);
        double* proj = scratch_.allocate<double>(num_components_);
        matvec_f64(R_.data(), x.data(), proj, num_components_, x.size());

        std::fill(out_shap.begin(), out_shap.end(), 0.0);
        if (step_ == 0) {
            return score_projected_threadsafe_unlocked(proj);
        }

        const xstream_detail::BinCountTable& ref = is_first_window_ ? counts_cur_ : counts_;
        const std::size_t num_nodes = 2 * depth_ + 1;
        std::int32_t* features = scratch_.allocate<std::int32_t>(num_nodes);
        double* thresholds = scratch_.allocate<double>(num_nodes);
        std::int32_t* left = scratch_.allocate<std::int32_t>(num_nodes);
        std::int32_t* right = scratch_.allocate<std::int32_t>(num_nodes);
        double* values = scratch_.allocate<double>(num_nodes);

        std::array<double, kMaxTreeDepth> prebins{};
        std::array<std::int32_t, kMaxTreeDepth + 1> key{};
        std::array<double, kMaxTreeDepth> score_contribs{};

        double total_score = 0.0;
        for (std::size_t c = 0; c < n_chains_; ++c) {
            const std::size_t base = c * depth_;
            std::fill_n(prebins.data(), depth_, 0.0);
            std::fill_n(key.data() + 1, depth_, std::int32_t{0});

            double min_val = std::numeric_limits<double>::infinity();
            for (std::size_t d = 0; d < depth_; ++d) {
                const std::size_t idx = base + d;
                const std::uint32_t slot = slots_[idx];
                const double updated = first_split_[idx]
                                           ? (proj[fs_[idx]] + shift_by_depth_[idx]) / deltamax_by_depth_[idx]
                                           : (2.0 * prebins[slot] - shift_over_deltamax_[idx]);
                prebins[slot] = updated;
                key[0] = chain_depth_ids_[idx];
                key[1 + slot] = xstream_detail::floor_to_i32(updated);
                const std::uint64_t h = xstream_detail::hash_i32_key(key.data(), depth_ + 1);
                const std::uint32_t cnt = ref.get(key.data(), h);
                const double v = std::log2(1.0 + static_cast<double>(cnt)) + static_cast<double>(d + 1);
                if (v < min_val) {
                    min_val = v;
                }
                score_contribs[d] = -v;
            }
            total_score += -min_val;

            // Build surrogate (2*depth + 1)-node chain tree matching upstream _collect_chain_structure.
            for (std::size_t n = 0; n < num_nodes; ++n) {
                features[n] = -1;
                thresholds[n] = 0.0;
                left[n] = -1;
                right[n] = -1;
                values[n] = 0.0;
            }
            for (std::size_t d = 0; d < depth_; ++d) {
                const std::size_t idx = base + d;
                const std::uint32_t feat = fs_[idx];
                const double sh = shift_by_depth_[idx];
                const double dm = deltamax_by_depth_[idx];
                const double bin_val = std::floor((proj[feat] + sh) / dm);
                features[d] = static_cast<std::int32_t>(feat);
                thresholds[d] = (bin_val + 0.5) * dm - sh;
                left[d] = (d + 1 < depth_) ? static_cast<std::int32_t>(d + 1)
                                           : static_cast<std::int32_t>(depth_);
                right[d] = static_cast<std::int32_t>(depth_ + 1 + d);
            }
            values[depth_] = score_contribs[depth_ - 1];
            for (std::size_t d = 0; d < depth_; ++d) {
                values[depth_ + 1 + d] = score_contribs[d];
            }

            detail::PackedBinaryTreeView view{
                features,
                thresholds,
                left,
                right,
                values,
                nullptr,  // left_fractions == 0.5 at every split
                num_nodes};
            detail::treeshap_accumulate_tree(
                proj, view, num_components_, depth_, out_shap.data(), scratch_);
        }

        const double inv_chains = 1.0 / static_cast<double>(n_chains_);
        for (double& v : out_shap) {
            v *= inv_chains;
        }
        return total_score * inv_chains;
    }

    void fit_batch(const double* X, std::size_t n, std::size_t d) {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        validate_batch_args(X, n, d);
        ensure_projection_matrix_unlocked(d);

        constexpr std::size_t kChunk = 256;
        std::vector<double> proj_chunk(std::min(n, kChunk) * num_components_);
        for (std::size_t base = 0; base < n; base += kChunk) {
            const std::size_t chunk_n = std::min(kChunk, n - base);
            matmul_nt_f64(
                X + base * d, R_.data(), proj_chunk.data(), chunk_n, num_components_, d);
            for (std::size_t i = 0; i < chunk_n; ++i) {
                fit_projected_unlocked(proj_chunk.data() + i * num_components_);
            }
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
            throw SadException(SadError::InvalidArgument, "xStream score_batch null out_scores");
        }
        validate_batch_args(X, n, d);
        ensure_projection_matrix_unlocked(d);

        constexpr std::size_t kChunk = 256;
        std::vector<double> proj_chunk(std::min(n, kChunk) * num_components_);
        for (std::size_t base = 0; base < n; base += kChunk) {
            const std::size_t chunk_n = std::min(kChunk, n - base);
            matmul_nt_f64(
                X + base * d, R_.data(), proj_chunk.data(), chunk_n, num_components_, d);
            if (pool != nullptr && chunk_n >= 16) {
                pool->parallel_for(0, chunk_n, 4, [&](std::size_t i) {
                    out_scores[base + i] =
                        score_projected_threadsafe_unlocked(proj_chunk.data() + i * num_components_);
                });
            } else {
                for (std::size_t i = 0; i < chunk_n; ++i) {
                    out_scores[base + i] =
                        score_projected_threadsafe_unlocked(proj_chunk.data() + i * num_components_);
                }
            }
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
            throw SadException(SadError::InvalidArgument, "xStream fit_score_batch null out_scores");
        }
        validate_batch_args(X, n, d);
        ensure_projection_matrix_unlocked(d);

        constexpr std::size_t kChunk = 256;
        std::vector<double> proj_chunk(std::min(n, kChunk) * num_components_);
        for (std::size_t base = 0; base < n; base += kChunk) {
            const std::size_t chunk_n = std::min(kChunk, n - base);
            matmul_nt_f64(
                X + base * d, R_.data(), proj_chunk.data(), chunk_n, num_components_, d);
            for (std::size_t i = 0; i < chunk_n; ++i) {
                out_scores[base + i] =
                    fit_score_projected_unlocked(proj_chunk.data() + i * num_components_);
            }
        }
    }

    [[nodiscard]] std::vector<std::uint8_t> save_snapshot() const {
        BusyGuard guard(busy_);
        SnapshotWriter writer(kSchemaVersion);
        writer.write_u32(kModelTag);
        writer.write_u64(static_cast<std::uint64_t>(num_components_));
        writer.write_u64(static_cast<std::uint64_t>(n_chains_));
        writer.write_u64(static_cast<std::uint64_t>(depth_));
        writer.write_u64(static_cast<std::uint64_t>(window_size_));
        writer.write_u64(seed_);
        writer.write_u64(step_);
        writer.write_bool(is_first_window_);
        writer.write_u64(static_cast<std::uint64_t>(first_window_count_));

        writer.write_vector(fs_.span());
        writer.write_vector(rand_arr_.span());
        writer.write_vector(deltamax_.span());
        const std::size_t fw_elems = is_first_window_ ? (first_window_count_ * num_components_) : 0ULL;
        writer.write_vector(std::span<const double>(first_window_.data(), fw_elems));
        counts_.write_to(writer);
        counts_cur_.write_to(writer);
        return writer.finalize();
    }

    void load_snapshot(std::span<const std::uint8_t> blob) {
        BusyGuard guard(busy_);
        SnapshotReader reader(blob, kSchemaVersion, kSchemaVersion);
        if (reader.read_u32() != kModelTag) {
            throw SadException(SadError::SerializationCorrupt, "Snapshot model tag is not xStream");
        }
        const std::uint64_t nc64 = reader.read_u64();
        const std::uint64_t ch64 = reader.read_u64();
        const std::uint64_t d64 = reader.read_u64();
        const std::uint64_t ws64 = reader.read_u64();
        const std::uint64_t seed = reader.read_u64();
        const std::uint64_t step = reader.read_u64();
        const bool is_first = reader.read_bool();
        const std::uint64_t fw_cnt64 = reader.read_u64();

        const std::size_t nc = static_cast<std::size_t>(nc64);
        const std::size_t ch = static_cast<std::size_t>(ch64);
        const std::size_t d = static_cast<std::size_t>(d64);
        const std::size_t ws = static_cast<std::size_t>(ws64);
        validate_params(nc, ch, d, ws);

        if (is_first) {
            if (fw_cnt64 >= ws64) {
                throw SadException(
                    SadError::SerializationCorrupt,
                    "xStream snapshot first_window_count >= window_size while is_first_window");
            }
        } else if (fw_cnt64 != 0) {
            throw SadException(
                SadError::SerializationCorrupt,
                "xStream snapshot non-zero first_window_count after first window");
        }

        std::size_t expected_fs = 0;
        std::size_t expected_rand = 0;
        std::size_t expected_fw = 0;
        if (!checked_mul(ch, d, expected_fs) ||
            !checked_mul(ch, nc, expected_rand) ||
            !checked_mul(static_cast<std::size_t>(fw_cnt64), nc, expected_fw)) {
            throw SadException(SadError::Overflow, "xStream snapshot size overflow");
        }

        const auto fs_vec = reader.read_vector<std::uint32_t>(expected_fs);
        const auto rand_vec = reader.read_vector<double>(expected_rand);
        const auto dm_vec = reader.read_vector<double>(nc);
        const auto fw_vec = reader.read_vector<double>(expected_fw);
        if (fs_vec.size() != expected_fs || rand_vec.size() != expected_rand ||
            dm_vec.size() != nc || fw_vec.size() != expected_fw) {
            throw SadException(SadError::SerializationCorrupt, "xStream snapshot vector length mismatch");
        }

        for (std::uint32_t f : fs_vec) {
            if (static_cast<std::size_t>(f) >= nc) {
                throw SadException(SadError::SerializationCorrupt, "xStream snapshot fs index OOB");
            }
        }
        validate_finite_span(rand_vec);
        validate_finite_span(dm_vec);
        for (double dm : dm_vec) {
            if (!(dm > 0.0)) {
                throw SadException(SadError::SerializationCorrupt, "xStream snapshot deltamax must be > 0");
            }
        }
        validate_finite_span(fw_vec);

        xStream tmp(nc, ch, d, ws, seed, max_bytes_);
        std::memcpy(tmp.fs_.data(), fs_vec.data(), expected_fs * sizeof(std::uint32_t));
        std::memcpy(tmp.rand_arr_.data(), rand_vec.data(), expected_rand * sizeof(double));
        tmp.rebuild_chain_metadata_unlocked();
        tmp.set_deltamax_unlocked(dm_vec);
        tmp.step_ = step;
        tmp.is_first_window_ = is_first;
        tmp.first_window_count_ = static_cast<std::size_t>(fw_cnt64);
        if (is_first && expected_fw > 0) {
            std::memcpy(tmp.first_window_.data(), fw_vec.data(), expected_fw * sizeof(double));
        } else if (!is_first) {
            tmp.first_window_.clear();
        }
        tmp.counts_.read_from(reader, d + 1, max_bytes_);
        tmp.counts_cur_.read_from(reader, d + 1, max_bytes_);
        reader.verify_exhausted();

        commit_from_unlocked(std::move(tmp));
    }

    [[nodiscard]] std::size_t num_components() const noexcept { return num_components_; }
    [[nodiscard]] std::size_t n_chains() const noexcept { return n_chains_; }
    [[nodiscard]] std::size_t depth() const noexcept { return depth_; }
    [[nodiscard]] std::size_t window_size() const noexcept { return window_size_; }
    [[nodiscard]] std::uint64_t step() const noexcept { return step_; }
    [[nodiscard]] bool is_first_window() const noexcept { return is_first_window_; }
    [[nodiscard]] std::span<const std::uint32_t> fs() const noexcept { return fs_.span(); }
    [[nodiscard]] std::span<const double> rand_arr() const noexcept { return rand_arr_.span(); }
    [[nodiscard]] std::span<const double> deltamax() const noexcept { return deltamax_.span(); }

private:
    static void validate_params(
        std::size_t num_components,
        std::size_t n_chains,
        std::size_t depth,
        std::size_t window_size) {
        if (num_components == 0) {
            throw SadException(SadError::InvalidArgument, "xStream num_components must be >= 1");
        }
        if (n_chains == 0) {
            throw SadException(SadError::InvalidArgument, "xStream n_chains must be >= 1");
        }
        if (depth == 0) {
            throw SadException(SadError::InvalidArgument, "xStream depth must be >= 1");
        }
        if (depth > kMaxTreeDepth) {
            throw SadException(SadError::TreeDepthExceeded, "xStream depth exceeds kMaxTreeDepth (62)");
        }
        if (window_size == 0) {
            throw SadException(SadError::InvalidArgument, "xStream window_size must be >= 1");
        }
        std::size_t cd = 0;
        if (!checked_mul(n_chains, depth, cd) ||
            cd > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            throw SadException(SadError::Overflow, "xStream n_chains * depth exceeds int32 limit");
        }
    }

    static std::size_t initial_scratch_bytes(
        std::size_t num_components, std::size_t depth, std::size_t max_bytes) {
        const std::size_t proj_bytes = num_components * sizeof(double) + 4 * kCacheLine;
        const std::size_t num_nodes = 2 * depth + 1;
        const std::size_t tree_bytes =
            num_nodes * (3 * sizeof(std::int32_t) + 2 * sizeof(double)) + 8 * kCacheLine;
        const std::size_t shap_bytes = detail::treeshap_scratch_bytes(depth, num_components);
        const std::size_t needed = proj_bytes + tree_bytes + shap_bytes + 4096;
        return std::min(std::max<std::size_t>(needed, 64ULL * 1024ULL), max_bytes);
    }

    static void validate_input_span(std::span<const double> x) {
        if (x.empty()) {
            throw SadException(SadError::InvalidArgument, "xStream input vector cannot be empty");
        }
        validate_finite_span(x);
    }

    static void validate_batch_args(const double* X, std::size_t n, std::size_t d) {
        if (X == nullptr) {
            throw SadException(SadError::InvalidArgument, "xStream batch input pointer is null");
        }
        if (d == 0) {
            throw SadException(SadError::InvalidArgument, "xStream batch dimension must be >= 1");
        }
        std::size_t total = 0;
        if (!checked_mul(n, d, total)) {
            throw SadException(SadError::Overflow, "xStream batch size overflow");
        }
        validate_finite_span(std::span<const double>(X, total));
    }

    void allocate_chain_arrays_unlocked() {
        const std::size_t cd = n_chains_ * depth_;
        std::size_t ck = 0;
        std::size_t wk = 0;
        if (!checked_mul(n_chains_, num_components_, ck) ||
            !checked_mul(window_size_, num_components_, wk)) {
            throw SadException(SadError::Overflow, "xStream chain array size overflow");
        }

        fs_.resize(cd);
        rand_arr_.resize(ck);
        deltamax_.resize(num_components_);
        shift_by_depth_.resize(cd);
        deltamax_by_depth_.resize(cd);
        shift_over_deltamax_.resize(cd);
        slots_.resize(cd);
        first_split_.resize(cd);
        chain_depth_ids_.resize(cd);
        first_window_.resize(wk);

        for (std::size_t c = 0; c < n_chains_; ++c) {
            for (std::size_t d = 0; d < depth_; ++d) {
                chain_depth_ids_[c * depth_ + d] = static_cast<std::int32_t>(c * depth_ + d);
            }
        }
    }

    template <IRng Rng>
    void init_chains_with_rng_unlocked(Rng& rng) {
        for (std::size_t c = 0; c < n_chains_; ++c) {
            for (std::size_t d = 0; d < depth_; ++d) {
                fs_[c * depth_ + d] = static_cast<std::uint32_t>(
                    rng.randint(static_cast<std::int64_t>(num_components_)));
            }
            for (std::size_t j = 0; j < num_components_; ++j) {
                rand_arr_[c * num_components_ + j] = rng.uniform();
            }
        }
        rebuild_chain_metadata_unlocked();
        reset_window_state_unlocked();
    }

    void rebuild_chain_metadata_unlocked() noexcept {
        for (std::size_t c = 0; c < n_chains_; ++c) {
            const std::size_t base = c * depth_;
            for (std::size_t d = 0; d < depth_; ++d) {
                const std::uint32_t f = fs_[base + d];
                std::uint32_t first_d = static_cast<std::uint32_t>(d);
                for (std::size_t prev = 0; prev < d; ++prev) {
                    if (fs_[base + prev] == f) {
                        first_d = static_cast<std::uint32_t>(prev);
                        break;
                    }
                }
                slots_[base + d] = first_d;
                first_split_[base + d] = (first_d == static_cast<std::uint32_t>(d)) ? 1u : 0u;
            }
        }
    }

    void reset_window_state_unlocked() {
        std::vector<double> init_dm(num_components_, 0.5);
        set_deltamax_unlocked(init_dm);
        step_ = 0;
        is_first_window_ = true;
        first_window_count_ = 0;
        first_window_.resize(window_size_ * num_components_);
        counts_.clear();
        counts_cur_.clear();
    }

    void set_deltamax_unlocked(std::span<const double> dm) noexcept {
        std::memcpy(deltamax_.data(), dm.data(), num_components_ * sizeof(double));
        for (std::size_t c = 0; c < n_chains_; ++c) {
            const std::size_t base_d = c * depth_;
            const std::size_t base_k = c * num_components_;
            for (std::size_t d = 0; d < depth_; ++d) {
                const std::uint32_t f = fs_[base_d + d];
                const double dm_val = deltamax_[f];
                const double sh_val = rand_arr_[base_k + f] * dm_val;
                deltamax_by_depth_[base_d + d] = dm_val;
                shift_by_depth_[base_d + d] = sh_val;
                shift_over_deltamax_[base_d + d] = sh_val / dm_val;
            }
        }
    }

    void ensure_projection_matrix_unlocked(std::size_t ndim) const {
        if (cached_ndim_ == ndim && R_.size() == num_components_ * ndim) {
            return;
        }
        std::size_t total = 0;
        if (!checked_mul(num_components_, ndim, total)) {
            throw SadException(SadError::Overflow, "xStream projection matrix size overflow");
        }
        R_.resize(total);

        constexpr double kInvMaxU32 = 1.0 / 4294967295.0;  // 1 / (2^32 - 1)
        constexpr double kHalfDensity = kDensity / 2.0;

        for (std::size_t j = 0; j < ndim; ++j) {
            const std::string key = std::to_string(j);
            const auto* bytes = reinterpret_cast<const std::uint8_t*>(key.data());
            const std::size_t len = key.size();
            for (std::size_t c = 0; c < num_components_; ++c) {
                const std::uint32_t h =
                    xstream_detail::murmurhash3_x86_32(bytes, len, static_cast<std::uint32_t>(c));
                const double hv = static_cast<double>(h) * kInvMaxU32;
                double val = 0.0;
                if (hv <= kHalfDensity) {
                    val = -constant_;
                } else if (hv <= kDensity) {
                    val = constant_;
                }
                R_[c * ndim + j] = val;
            }
        }
        cached_ndim_ = ndim;
    }

    void insert_projected_into_table_unlocked(
        const double* proj, xstream_detail::BinCountTable& table) const {
        std::array<double, kMaxTreeDepth> prebins{};
        std::array<std::int32_t, kMaxTreeDepth + 1> key{};

        for (std::size_t c = 0; c < n_chains_; ++c) {
            const std::size_t base = c * depth_;
            std::fill_n(prebins.data(), depth_, 0.0);
            std::fill_n(key.data() + 1, depth_, std::int32_t{0});

            for (std::size_t d = 0; d < depth_; ++d) {
                const std::size_t idx = base + d;
                const std::uint32_t slot = slots_[idx];
                const double updated = first_split_[idx]
                                           ? (proj[fs_[idx]] + shift_by_depth_[idx]) / deltamax_by_depth_[idx]
                                           : (2.0 * prebins[slot] - shift_over_deltamax_[idx]);
                prebins[slot] = updated;
                key[0] = chain_depth_ids_[idx];
                key[1 + slot] = xstream_detail::floor_to_i32(updated);
                const std::uint64_t h = xstream_detail::hash_i32_key(key.data(), depth_ + 1);
                table.increment(key.data(), h);
            }
        }
    }

    [[nodiscard]] double score_projected_threadsafe_unlocked(const double* proj) const noexcept {
        const xstream_detail::BinCountTable& ref = is_first_window_ ? counts_cur_ : counts_;
        std::array<double, kMaxTreeDepth> prebins{};
        std::array<std::int32_t, kMaxTreeDepth + 1> key{};

        double total_score = 0.0;
        for (std::size_t c = 0; c < n_chains_; ++c) {
            const std::size_t base = c * depth_;
            std::fill_n(prebins.data(), depth_, 0.0);
            std::fill_n(key.data() + 1, depth_, std::int32_t{0});

            double min_val = std::numeric_limits<double>::infinity();
            for (std::size_t d = 0; d < depth_; ++d) {
                const std::size_t idx = base + d;
                const std::uint32_t slot = slots_[idx];
                const double updated = first_split_[idx]
                                           ? (proj[fs_[idx]] + shift_by_depth_[idx]) / deltamax_by_depth_[idx]
                                           : (2.0 * prebins[slot] - shift_over_deltamax_[idx]);
                prebins[slot] = updated;
                key[0] = chain_depth_ids_[idx];
                key[1 + slot] = xstream_detail::floor_to_i32(updated);
                const std::uint64_t h = xstream_detail::hash_i32_key(key.data(), depth_ + 1);
                const std::uint32_t cnt = ref.get(key.data(), h);
                const double v = std::log2(1.0 + static_cast<double>(cnt)) + static_cast<double>(d + 1);
                if (v < min_val) {
                    min_val = v;
                }
            }
            total_score += -min_val;
        }
        return total_score / static_cast<double>(n_chains_);
    }

    void fit_projected_unlocked(const double* proj) {
        ++step_;
        if (is_first_window_) {
            std::memcpy(
                first_window_.data() + first_window_count_ * num_components_,
                proj,
                num_components_ * sizeof(double));
            ++first_window_count_;
        }
        insert_projected_into_table_unlocked(proj, counts_cur_);
        maybe_advance_window_unlocked();
    }

    [[nodiscard]] double fit_score_projected_unlocked(const double* proj) {
        // Because key[0] = c * depth_ + d is strictly unique per (c, d) within a single sample,
        // looking up ref before incrementing counts_cur_ for each (c, d) is exact even during
        // is_first_window_ when ref aliases counts_cur_, and avoids double key computation.
        const xstream_detail::BinCountTable& ref = is_first_window_ ? counts_cur_ : counts_;
        std::array<double, kMaxTreeDepth> prebins{};
        std::array<std::int32_t, kMaxTreeDepth + 1> key{};

        double total_score = 0.0;
        for (std::size_t c = 0; c < n_chains_; ++c) {
            const std::size_t base = c * depth_;
            std::fill_n(prebins.data(), depth_, 0.0);
            std::fill_n(key.data() + 1, depth_, std::int32_t{0});

            double min_val = std::numeric_limits<double>::infinity();
            for (std::size_t d = 0; d < depth_; ++d) {
                const std::size_t idx = base + d;
                const std::uint32_t slot = slots_[idx];
                const double updated = first_split_[idx]
                                           ? (proj[fs_[idx]] + shift_by_depth_[idx]) / deltamax_by_depth_[idx]
                                           : (2.0 * prebins[slot] - shift_over_deltamax_[idx]);
                prebins[slot] = updated;
                key[0] = chain_depth_ids_[idx];
                key[1 + slot] = xstream_detail::floor_to_i32(updated);
                const std::uint64_t h = xstream_detail::hash_i32_key(key.data(), depth_ + 1);
                const std::uint32_t cnt = ref.get(key.data(), h);
                const double v = std::log2(1.0 + static_cast<double>(cnt)) + static_cast<double>(d + 1);
                if (v < min_val) {
                    min_val = v;
                }
                counts_cur_.increment(key.data(), h);
            }
            total_score += -min_val;
        }

        ++step_;
        if (is_first_window_) {
            std::memcpy(
                first_window_.data() + first_window_count_ * num_components_,
                proj,
                num_components_ * sizeof(double));
            ++first_window_count_;
        }
        maybe_advance_window_unlocked();
        return total_score / static_cast<double>(n_chains_);
    }

    void maybe_advance_window_unlocked() {
        if ((step_ % window_size_) != 0) {
            return;
        }
        if (is_first_window_) {
            std::vector<double> mn(num_components_, std::numeric_limits<double>::infinity());
            std::vector<double> mx(num_components_, -std::numeric_limits<double>::infinity());
            for (std::size_t r = 0; r < first_window_count_; ++r) {
                const double* row = first_window_.data() + r * num_components_;
                for (std::size_t j = 0; j < num_components_; ++j) {
                    if (row[j] < mn[j]) mn[j] = row[j];
                    if (row[j] > mx[j]) mx[j] = row[j];
                }
            }
            std::vector<double> dm(num_components_);
            for (std::size_t j = 0; j < num_components_; ++j) {
                double d = (mx[j] - mn[j]) / 2.0;
                if (std::abs(d) <= 0.0001) {
                    d = 1.0;
                }
                dm[j] = d;
            }
            set_deltamax_unlocked(dm);

            // Re-bin the entire first window into reference counts_ and clear counts_cur_.
            counts_.clear();
            for (std::size_t r = 0; r < first_window_count_; ++r) {
                insert_projected_into_table_unlocked(
                    first_window_.data() + r * num_components_, counts_);
            }
            counts_cur_.clear();
            first_window_.clear();
            first_window_count_ = 0;
            is_first_window_ = false;
        } else {
            counts_.swap(counts_cur_);
            counts_cur_.clear();
        }
    }

    void commit_from_unlocked(xStream&& other) noexcept {
        num_components_ = other.num_components_;
        n_chains_ = other.n_chains_;
        depth_ = other.depth_;
        window_size_ = other.window_size_;
        seed_ = other.seed_;
        max_bytes_ = other.max_bytes_;
        constant_ = other.constant_;
        step_ = other.step_;
        is_first_window_ = other.is_first_window_;
        first_window_count_ = other.first_window_count_;
        cached_ndim_ = other.cached_ndim_;

        R_ = std::move(other.R_);
        fs_ = std::move(other.fs_);
        rand_arr_ = std::move(other.rand_arr_);
        deltamax_ = std::move(other.deltamax_);
        shift_by_depth_ = std::move(other.shift_by_depth_);
        deltamax_by_depth_ = std::move(other.deltamax_by_depth_);
        shift_over_deltamax_ = std::move(other.shift_over_deltamax_);
        slots_ = std::move(other.slots_);
        first_split_ = std::move(other.first_split_);
        chain_depth_ids_ = std::move(other.chain_depth_ids_);
        first_window_ = std::move(other.first_window_);
        counts_.swap(other.counts_);
        counts_cur_.swap(other.counts_cur_);
        scratch_ = std::move(other.scratch_);
    }

    std::size_t num_components_ = 100;
    std::size_t n_chains_ = 100;
    std::size_t depth_ = 15;
    std::size_t window_size_ = 256;
    std::uint64_t seed_ = 0;
    std::size_t max_bytes_ = kDefaultMaxBytes;
    double constant_ = 0.0;

    std::uint64_t step_ = 0;
    bool is_first_window_ = true;
    std::size_t first_window_count_ = 0;

    mutable std::size_t cached_ndim_ = 0;
    mutable AlignedBuffer<double> R_;

    AlignedBuffer<std::uint32_t> fs_;
    AlignedBuffer<double> rand_arr_;
    AlignedBuffer<double> deltamax_;
    AlignedBuffer<double> shift_by_depth_;
    AlignedBuffer<double> deltamax_by_depth_;
    AlignedBuffer<double> shift_over_deltamax_;
    AlignedBuffer<std::uint32_t> slots_;
    AlignedBuffer<std::uint8_t> first_split_;
    AlignedBuffer<std::int32_t> chain_depth_ids_;
    AlignedBuffer<double> first_window_;

    xstream_detail::BinCountTable counts_;
    xstream_detail::BinCountTable counts_cur_;

    mutable ScratchArena scratch_;
    mutable BusyFlag busy_;
};

}  // namespace sad::models
