#pragma once

#include <sad/allocators.hpp>
#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/rng.hpp>
#include <sad/serialization.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace sad::models {

class RSHash {
public:
    static constexpr std::uint32_t kModelTag = 0x52534853u;  // 'RSHS'
    static constexpr std::uint32_t kSchemaVersion = 1u;
    static constexpr std::uint64_t kPrimeM61 = (1ULL << 61u) - 1ULL;

    RSHash(
        std::span<const double> feature_mins,
        std::span<const double> feature_maxes,
        double decay = 0.015,
        std::size_t num_components = 100,
        std::size_t num_hash_fns = 1,
        std::size_t hash_range = 10000,
        std::uint64_t seed = 0,
        std::size_t max_bytes = kDefaultMaxBytes)
        : decay_(decay),
          num_components_(num_components),
          num_hash_fns_(num_hash_fns),
          hash_range_(hash_range),
          seed_(seed),
          max_bytes_(max_bytes),
          minimum_(max_bytes),
          maximum_(max_bytes),
          range_(max_bytes),
          f_(max_bytes),
          V_flat_(max_bytes),
          alpha_flat_(max_bytes),
          f_flat_(max_bytes),
          comp_offsets_(max_bytes),
          hash_a_(max_bytes),
          hash_b_(max_bytes),
          sketch_timestamps_(max_bytes),
          sketch_counts_(max_bytes),
          scratch_(initial_scratch_bytes(num_components, max_bytes), max_bytes) {
        validate_params(feature_mins, feature_maxes, decay_, num_components_, num_hash_fns_, hash_range_);
        dim_ = feature_mins.size();

        const double pow_neg_decay = std::pow(2.0, -decay_);
        effS_ = std::max(1000.0, 1.0 / (1.0 - pow_neg_decay));

        allocate_base_arrays_unlocked(feature_mins, feature_maxes);

        Pcg64Rng rng(seed_);
        init_with_rng_unlocked(rng);
    }

    // Re-samples grid sizes, subspaces, shifts, and universal hash parameters with an injected IRng.
    template <IRng Rng>
    void init_with_rng(Rng& rng) {
        BusyGuard guard(busy_);
        init_with_rng_unlocked(rng);
    }

    // Direct parameter injection for Tier-2 structural parity proofs.
    void set_params_for_replay(
        std::span<const double> f,
        std::span<const std::uint32_t> V_flat,
        std::span<const std::uint32_t> comp_offsets,
        std::span<const double> alpha_flat,
        std::span<const std::uint64_t> hash_a,
        std::span<const std::uint64_t> hash_b) {
        BusyGuard guard(busy_);
        validate_replay_params(
            dim_, num_components_, num_hash_fns_, f, V_flat, comp_offsets, alpha_flat, hash_a, hash_b);

        f_.resize(num_components_);
        std::memcpy(f_.data(), f.data(), num_components_ * sizeof(double));

        V_flat_.resize(V_flat.size());
        if (!V_flat.empty()) {
            std::memcpy(V_flat_.data(), V_flat.data(), V_flat.size() * sizeof(std::uint32_t));
        }

        alpha_flat_.resize(alpha_flat.size());
        if (!alpha_flat.empty()) {
            std::memcpy(alpha_flat_.data(), alpha_flat.data(), alpha_flat.size() * sizeof(double));
        }

        comp_offsets_.resize(comp_offsets.size());
        std::memcpy(comp_offsets_.data(), comp_offsets.data(), comp_offsets.size() * sizeof(std::uint32_t));

        f_flat_.resize(V_flat.size());
        for (std::size_t r = 0; r < num_components_; ++r) {
            for (std::size_t k = comp_offsets_[r]; k < comp_offsets_[r + 1]; ++k) {
                f_flat_[k] = f_[r];
            }
        }

        std::memcpy(hash_a_.data(), hash_a.data(), num_hash_fns_ * sizeof(std::uint64_t));
        std::memcpy(hash_b_.data(), hash_b.data(), num_hash_fns_ * sizeof(std::uint64_t));

        reset_sketch_unlocked();
    }

    // Deterministic tuple hash helper (zigzag-encoded grid coords -> 64-bit mix mod M61).
    [[nodiscard]] std::uint64_t hash_component_cell(
        std::size_t comp_idx, std::span<const double> x) const {
        BusyGuard guard(busy_);
        validate_input_unlocked(x);
        if (comp_idx >= num_components_) {
            throw SadException(SadError::InvalidArgument, "RSHash component index out of bounds");
        }
        return component_hash_unlocked(comp_idx, x.data());
    }

    // Exact-slots hooks (flat shape num_components * num_hash_fns) for Tier-2 sketch parity
    // independent of CPython's randomized PYTHONHASHSEED.
    void fit_slots(std::span<const std::size_t> slots) {
        BusyGuard guard(busy_);
        validate_slots_unlocked(slots);
        fit_slots_unlocked(slots.data());
    }

    [[nodiscard]] double score_slots(std::span<const std::size_t> slots) const {
        BusyGuard guard(busy_);
        validate_slots_unlocked(slots);
        return score_slots_unlocked(slots.data());
    }

    [[nodiscard]] double fit_score_slots(std::span<const std::size_t> slots) {
        BusyGuard guard(busy_);
        validate_slots_unlocked(slots);
        const double s = score_slots_unlocked(slots.data());
        fit_slots_unlocked(slots.data());
        return s;
    }

    void fit_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        validate_input_unlocked(x);
        fit_partial_unlocked(x.data());
    }

    [[nodiscard]] double score_partial(std::span<const double> x) const {
        BusyGuard guard(busy_);
        validate_input_unlocked(x);
        return score_partial_threadsafe_unlocked(x.data());
    }

    [[nodiscard]] double fit_score_partial(std::span<const double> x) {
        BusyGuard guard(busy_);
        validate_input_unlocked(x);
        return fit_score_partial_unlocked(x.data());
    }

    void fit_batch(const double* X, std::size_t n, std::size_t d) {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        validate_batch_args(X, n, d);
        for (std::size_t i = 0; i < n; ++i) {
            fit_partial_unlocked(X + i * d);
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
            throw SadException(SadError::InvalidArgument, "RSHash score_batch null out_scores");
        }
        validate_batch_args(X, n, d);

        if (pool != nullptr && n >= 16) {
            pool->parallel_for(0, n, 8, [&](std::size_t i) {
                out_scores[i] = score_partial_threadsafe_unlocked(X + i * d);
            });
            return;
        }
        for (std::size_t i = 0; i < n; ++i) {
            out_scores[i] = score_partial_threadsafe_unlocked(X + i * d);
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
            throw SadException(SadError::InvalidArgument, "RSHash fit_score_batch null out_scores");
        }
        validate_batch_args(X, n, d);
        for (std::size_t i = 0; i < n; ++i) {
            out_scores[i] = fit_score_partial_unlocked(X + i * d);
        }
    }

    [[nodiscard]] std::vector<std::uint8_t> save_snapshot() const {
        BusyGuard guard(busy_);
        SnapshotWriter writer(kSchemaVersion);
        writer.write_u32(kModelTag);
        writer.write_f64(decay_);
        writer.write_u64(static_cast<std::uint64_t>(num_components_));
        writer.write_u64(static_cast<std::uint64_t>(num_hash_fns_));
        writer.write_u64(static_cast<std::uint64_t>(hash_range_));
        writer.write_u64(seed_);
        writer.write_i64(index_);

        writer.write_vector(minimum_.span());
        writer.write_vector(maximum_.span());
        writer.write_vector(f_.span());
        writer.write_vector(V_flat_.span());
        writer.write_vector(comp_offsets_.span());
        writer.write_vector(alpha_flat_.span());
        writer.write_vector(hash_a_.span());
        writer.write_vector(hash_b_.span());
        writer.write_vector(sketch_timestamps_.span());
        writer.write_vector(sketch_counts_.span());
        return writer.finalize();
    }

    void load_snapshot(std::span<const std::uint8_t> blob) {
        BusyGuard guard(busy_);
        SnapshotReader reader(blob, kSchemaVersion, kSchemaVersion);
        if (reader.read_u32() != kModelTag) {
            throw SadException(SadError::SerializationCorrupt, "Snapshot model tag is not RSHash");
        }

        const double decay = reader.read_f64();
        const std::uint64_t nc64 = reader.read_u64();
        const std::uint64_t nh64 = reader.read_u64();
        const std::uint64_t hr64 = reader.read_u64();
        const std::uint64_t seed = reader.read_u64();
        const std::int64_t idx = reader.read_i64();

        if (idx < 1) {
            throw SadException(SadError::SerializationCorrupt, "RSHash snapshot index must be >= 1");
        }

        const auto mins = reader.read_vector<double>(1ULL << 20);
        const auto maxes = reader.read_vector<double>(1ULL << 20);
        const std::size_t nc = static_cast<std::size_t>(nc64);
        const std::size_t nh = static_cast<std::size_t>(nh64);
        const std::size_t hr = static_cast<std::size_t>(hr64);
        validate_params(mins, maxes, decay, nc, nh, hr);

        std::size_t sketch_elems = 0;
        if (!checked_mul(nh, hr, sketch_elems)) {
            throw SadException(SadError::Overflow, "RSHash snapshot sketch size overflow");
        }
        check_sketch_budget(sketch_elems, max_bytes_);

        const auto f_vec = reader.read_vector<double>(nc);
        const auto v_vec = reader.read_vector<std::uint32_t>(16ULL * 1024ULL * 1024ULL);
        const auto off_vec = reader.read_vector<std::uint32_t>(nc + 1);
        const auto alpha_vec = reader.read_vector<double>(v_vec.size());
        const auto ha_vec = reader.read_vector<std::uint64_t>(nh);
        const auto hb_vec = reader.read_vector<std::uint64_t>(nh);
        const auto ts_vec = reader.read_vector<std::int64_t>(sketch_elems);
        const auto cnt_vec = reader.read_vector<double>(sketch_elems);
        reader.verify_exhausted();

        validate_replay_params(
            mins.size(), nc, nh, f_vec, v_vec, off_vec, alpha_vec, ha_vec, hb_vec);
        if (ts_vec.size() != sketch_elems || cnt_vec.size() != sketch_elems) {
            throw SadException(SadError::SerializationCorrupt, "RSHash snapshot sketch length mismatch");
        }
        for (std::size_t i = 0; i < sketch_elems; ++i) {
            if (ts_vec[i] < 0 || ts_vec[i] > idx) {
                throw SadException(SadError::SerializationCorrupt, "RSHash snapshot timestamp out of bounds");
            }
            if (!std::isfinite(cnt_vec[i]) || cnt_vec[i] < 0.0) {
                throw SadException(SadError::SerializationCorrupt, "RSHash snapshot count invalid");
            }
        }

        RSHash tmp(mins, maxes, decay, nc, nh, hr, seed, max_bytes_);
        tmp.set_params_for_replay(f_vec, v_vec, off_vec, alpha_vec, ha_vec, hb_vec);
        tmp.index_ = idx;
        std::memcpy(tmp.sketch_timestamps_.data(), ts_vec.data(), sketch_elems * sizeof(std::int64_t));
        std::memcpy(tmp.sketch_counts_.data(), cnt_vec.data(), sketch_elems * sizeof(double));

        commit_from_unlocked(std::move(tmp));
    }

    [[nodiscard]] double decay() const noexcept { return decay_; }
    [[nodiscard]] double effS() const noexcept { return effS_; }
    [[nodiscard]] std::size_t num_components() const noexcept { return num_components_; }
    [[nodiscard]] std::size_t num_hash_fns() const noexcept { return num_hash_fns_; }
    [[nodiscard]] std::size_t hash_range() const noexcept { return hash_range_; }
    [[nodiscard]] std::size_t num_dimensions() const noexcept { return dim_; }
    [[nodiscard]] std::int64_t index() const noexcept { return index_; }
    [[nodiscard]] std::span<const double> f() const noexcept { return f_.span(); }
    [[nodiscard]] std::span<const std::uint32_t> V_flat() const noexcept { return V_flat_.span(); }
    [[nodiscard]] std::span<const std::uint32_t> comp_offsets() const noexcept { return comp_offsets_.span(); }
    [[nodiscard]] std::span<const double> alpha_flat() const noexcept { return alpha_flat_.span(); }
    [[nodiscard]] std::span<const std::uint64_t> hash_a() const noexcept { return hash_a_.span(); }
    [[nodiscard]] std::span<const std::uint64_t> hash_b() const noexcept { return hash_b_.span(); }

private:
#if defined(__SIZEOF_INT128__)
    __extension__ using u128 = unsigned __int128;
#endif

    [[nodiscard]] static inline std::uint64_t mul_add_mod_m61(
        std::uint64_t a,
        std::uint64_t h,
        std::uint64_t b) noexcept {
#if defined(__SIZEOF_INT128__)
        const u128 prod = static_cast<u128>(a) * static_cast<u128>(h) + static_cast<u128>(b);
        return static_cast<std::uint64_t>(prod % static_cast<u128>(kPrimeM61));
#else
        // Exact 64x64->128-bit multiply + add modulo Mersenne prime M61 = 2^61 - 1.
        const std::uint64_t a0 = a & 0xFFFFFFFFULL;
        const std::uint64_t a1 = a >> 32u;
        const std::uint64_t h0 = h & 0xFFFFFFFFULL;
        const std::uint64_t h1 = h >> 32u;
        const std::uint64_t p00 = a0 * h0;
        const std::uint64_t p01 = a0 * h1;
        const std::uint64_t p10 = a1 * h0;
        const std::uint64_t p11 = a1 * h1;
        const std::uint64_t mid = (p00 >> 32u) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
        std::uint64_t lo = (p00 & 0xFFFFFFFFULL) | (mid << 32u);
        std::uint64_t hi = p11 + (mid >> 32u) + (p01 >> 32u) + (p10 >> 32u);
        const std::uint64_t lo_sum = lo + b;
        if (lo_sum < lo) {
            ++hi;
        }
        lo = lo_sum;
        // 2^61 == 1 (mod M61), so 2^64 == 8 (mod M61).
        std::uint64_t s = (lo & kPrimeM61) + (lo >> 61u) + (hi << 3u);
        s = (s & kPrimeM61) + (s >> 61u);
        if (s >= kPrimeM61) {
            s -= kPrimeM61;
        }
        return s;
#endif
    }

    static void validate_params(
        std::span<const double> feature_mins,
        std::span<const double> feature_maxes,
        double decay,
        std::size_t num_components,
        std::size_t num_hash_fns,
        std::size_t hash_range) {
        if (!std::isfinite(decay) || decay <= 0.0 || std::pow(2.0, -decay) == 1.0) {
            throw SadException(SadError::InvalidArgument, "RSHash decay must be positive and effective");
        }
        if (num_components == 0) {
            throw SadException(SadError::InvalidArgument, "RSHash num_components must be >= 1");
        }
        if (num_hash_fns == 0) {
            throw SadException(SadError::InvalidArgument, "RSHash num_hash_fns must be >= 1");
        }
        if (hash_range == 0) {
            throw SadException(SadError::InvalidArgument, "RSHash hash_range must be >= 1");
        }
        if (feature_mins.empty() || feature_mins.size() != feature_maxes.size()) {
            throw SadException(
                SadError::InvalidArgument,
                "RSHash feature_mins and feature_maxes must be non-empty and equal length");
        }
        for (std::size_t j = 0; j < feature_mins.size(); ++j) {
            if (!std::isfinite(feature_mins[j]) || !std::isfinite(feature_maxes[j])) {
                throw SadException(SadError::NonFiniteInput, "RSHash feature bounds must be finite");
            }
            if (feature_mins[j] > feature_maxes[j]) {
                throw SadException(
                    SadError::InvalidArgument,
                    "RSHash feature_mins must be <= feature_maxes at index " + std::to_string(j));
            }
        }
    }

    static void check_sketch_budget(std::size_t sketch_elems, std::size_t max_bytes) {
        std::size_t ts_bytes = 0;
        std::size_t cnt_bytes = 0;
        std::size_t total = 0;
        if (!checked_mul(sketch_elems, sizeof(std::int64_t), ts_bytes) ||
            !checked_mul(sketch_elems, sizeof(double), cnt_bytes) ||
            !checked_add(ts_bytes, cnt_bytes, total)) {
            throw SadException(SadError::Overflow, "RSHash sketch byte size overflow");
        }
        if (total > max_bytes) {
            throw SadException(SadError::OutOfMemory, "RSHash sketch exceeds max_bytes ceiling");
        }
    }

    static void validate_replay_params(
        std::size_t dim,
        std::size_t num_components,
        std::size_t num_hash_fns,
        std::span<const double> f,
        std::span<const std::uint32_t> V_flat,
        std::span<const std::uint32_t> comp_offsets,
        std::span<const double> alpha_flat,
        std::span<const std::uint64_t> hash_a,
        std::span<const std::uint64_t> hash_b) {
        if (f.size() != num_components || comp_offsets.size() != num_components + 1 ||
            alpha_flat.size() != V_flat.size() || hash_a.size() != num_hash_fns ||
            hash_b.size() != num_hash_fns) {
            throw SadException(SadError::DimensionMismatch, "RSHash replay parameter size mismatch");
        }
        for (double fv : f) {
            if (!std::isfinite(fv) || !(fv > 0.0)) {
                throw SadException(SadError::InvalidArgument, "RSHash f values must be finite and > 0");
            }
        }
        if (comp_offsets[0] != 0u ||
            static_cast<std::size_t>(comp_offsets[num_components]) != V_flat.size()) {
            throw SadException(SadError::SerializationCorrupt, "RSHash comp_offsets endpoints invalid");
        }
        for (std::size_t r = 0; r < num_components; ++r) {
            if (comp_offsets[r + 1] <= comp_offsets[r]) {
                throw SadException(SadError::SerializationCorrupt, "RSHash component subspace cannot be empty");
            }
        }
        for (std::uint32_t v : V_flat) {
            if (static_cast<std::size_t>(v) >= dim) {
                throw SadException(SadError::SerializationCorrupt, "RSHash V_flat feature index OOB");
            }
        }
        validate_finite_span(alpha_flat);
        for (std::size_t w = 0; w < num_hash_fns; ++w) {
            if (hash_a[w] == 0ULL || hash_a[w] >= kPrimeM61 || hash_b[w] >= kPrimeM61) {
                throw SadException(SadError::SerializationCorrupt, "RSHash universal hash params out of range");
            }
        }
    }

    static std::size_t initial_scratch_bytes(std::size_t num_components, std::size_t max_bytes) {
        const std::size_t needed = num_components * sizeof(std::uint64_t) + 8 * kCacheLine;
        return std::min(std::max<std::size_t>(needed, 16ULL * 1024ULL), max_bytes);
    }

    void allocate_base_arrays_unlocked(
        std::span<const double> feature_mins, std::span<const double> feature_maxes) {
        std::size_t sketch_elems = 0;
        if (!checked_mul(num_hash_fns_, hash_range_, sketch_elems)) {
            throw SadException(SadError::Overflow, "RSHash sketch table size overflow");
        }
        check_sketch_budget(sketch_elems, max_bytes_);

        minimum_.resize(dim_);
        maximum_.resize(dim_);
        range_.resize(dim_);
        for (std::size_t j = 0; j < dim_; ++j) {
            minimum_[j] = feature_mins[j];
            maximum_[j] = feature_maxes[j];
            const double r = feature_maxes[j] - feature_mins[j];
            range_[j] = (r == 0.0) ? 1.0 : r;
        }

        f_.resize(num_components_);
        comp_offsets_.resize(num_components_ + 1);
        hash_a_.resize(num_hash_fns_);
        hash_b_.resize(num_hash_fns_);
        sketch_timestamps_.resize(sketch_elems);
        sketch_counts_.resize(sketch_elems);
    }

    template <IRng Rng>
    void init_with_rng_unlocked(Rng& rng) {
        const double lo_f = 1.0 / std::sqrt(effS_);
        const double hi_f = 1.0 - lo_f;
        for (std::size_t r = 0; r < num_components_; ++r) {
            f_[r] = rng.uniform(lo_f, hi_f);
        }

        // Candidate subspace features: drop constant dims unless all dims are constant.
        std::vector<std::uint32_t> choice_feats;
        choice_feats.reserve(dim_);
        for (std::size_t j = 0; j < dim_; ++j) {
            if (minimum_[j] != maximum_[j]) {
                choice_feats.push_back(static_cast<std::uint32_t>(j));
            }
        }
        if (choice_feats.empty()) {
            choice_feats.resize(dim_);
            std::iota(choice_feats.begin(), choice_feats.end(), 0u);
        }

        std::vector<std::uint32_t> v_tmp;
        std::vector<std::uint32_t> pool = choice_feats;
        comp_offsets_[0] = 0u;

        const double log_effS = std::log(effS_);
        for (std::size_t r = 0; r < num_components_; ++r) {
            const double max_term = std::max(2.0, 1.0 / f_[r]);
            const double common_term = log_effS / std::log(max_term);
            const std::int64_t high_val = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::floor(common_term)));
            const std::int64_t low_val = std::clamp<std::int64_t>(
                static_cast<std::int64_t>(std::ceil(1.0 + 0.5 * common_term)), 1, high_val);

            const std::int64_t span = high_val - low_val + 1;
            const std::int64_t sampled_r = low_val + rng.randint(span);
            const std::size_t sub_size = std::min<std::size_t>(
                static_cast<std::size_t>(sampled_r), choice_feats.size());

            // Partial Fisher-Yates without replacement from choice_feats.
            std::memcpy(pool.data(), choice_feats.data(), choice_feats.size() * sizeof(std::uint32_t));
            for (std::size_t i = 0; i < sub_size; ++i) {
                const std::size_t rem = choice_feats.size() - i;
                const std::size_t pick = i + static_cast<std::size_t>(rng.randint(static_cast<std::int64_t>(rem)));
                std::swap(pool[i], pool[pick]);
                v_tmp.push_back(pool[i]);
            }
            comp_offsets_[r + 1] = static_cast<std::uint32_t>(v_tmp.size());
        }

        V_flat_.resize(v_tmp.size());
        std::memcpy(V_flat_.data(), v_tmp.data(), v_tmp.size() * sizeof(std::uint32_t));

        alpha_flat_.resize(v_tmp.size());
        f_flat_.resize(v_tmp.size());
        for (std::size_t r = 0; r < num_components_; ++r) {
            for (std::size_t k = comp_offsets_[r]; k < comp_offsets_[r + 1]; ++k) {
                alpha_flat_[k] = rng.uniform(0.0, f_[r]);
                f_flat_[k] = f_[r];
            }
        }

        // Universal hash parameters (a, b) mod M61 = 2^61 - 1.
        for (std::size_t w = 0; w < num_hash_fns_; ++w) {
            hash_a_[w] = 1ULL + static_cast<std::uint64_t>(rng.randint(static_cast<std::int64_t>(kPrimeM61 - 1ULL)));
            hash_b_[w] = static_cast<std::uint64_t>(rng.randint(static_cast<std::int64_t>(kPrimeM61)));
        }

        reset_sketch_unlocked();
    }

    void reset_sketch_unlocked() noexcept {
        std::memset(sketch_timestamps_.data(), 0, sketch_timestamps_.size() * sizeof(std::int64_t));
        std::memset(sketch_counts_.data(), 0, sketch_counts_.size() * sizeof(double));
        index_ = 1;
    }

    void validate_input_unlocked(std::span<const double> x) const {
        if (x.size() != dim_) {
            throw SadException(SadError::DimensionMismatch, "RSHash input dimension mismatch");
        }
        validate_finite_span(x);
    }

    void validate_batch_args(const double* X, std::size_t n, std::size_t d) const {
        if (X == nullptr) {
            throw SadException(SadError::InvalidArgument, "RSHash batch input pointer is null");
        }
        if (d != dim_) {
            throw SadException(SadError::DimensionMismatch, "RSHash batch dimension mismatch");
        }
        std::size_t total = 0;
        if (!checked_mul(n, d, total)) {
            throw SadException(SadError::Overflow, "RSHash batch size overflow");
        }
        validate_finite_span(std::span<const double>(X, total));
    }

    void validate_slots_unlocked(std::span<const std::size_t> slots) const {
        std::size_t expected = 0;
        if (!checked_mul(num_components_, num_hash_fns_, expected) || slots.size() != expected) {
            throw SadException(SadError::DimensionMismatch, "RSHash slots size must equal num_components * num_hash_fns");
        }
        for (std::size_t s : slots) {
            if (s >= hash_range_) {
                throw SadException(SadError::InvalidArgument, "RSHash slot index >= hash_range");
            }
        }
    }

    [[nodiscard]] static inline std::uint64_t splitmix64(std::uint64_t x) noexcept {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31u);
    }

    [[nodiscard]] static inline std::uint64_t encode_grid_coord(double floored) noexcept {
        // Exact zigzag encoding for all integer grid coordinates within safe int64 range,
        // and deterministic IEEE-754 bit encoding for extreme out-of-range magnitudes (zero UB).
        constexpr double kSafeLimit = 4611686018427387904.0;  // 2^62
        if (floored > -kSafeLimit && floored < kSafeLimit) {
            const std::int64_t y = static_cast<std::int64_t>(floored);
            if (y >= 0) {
                return static_cast<std::uint64_t>(y) << 1u;
            }
            // -2*y - 1 without signed overflow: (-(y + 1)) * 2 + 1
            return (static_cast<std::uint64_t>(-(y + 1)) << 1u) | 1ULL;
        }
        return std::bit_cast<std::uint64_t>(floored) ^ 0xA5A5A5A5A5A5A5A5ULL;
    }

    [[nodiscard]] std::uint64_t component_hash_unlocked(std::size_t r, const double* xp) const noexcept {
        std::uint64_t acc = splitmix64(static_cast<std::uint64_t>(r) ^ 0xD1B54A32D192ED03ULL);
        const std::uint32_t start = comp_offsets_[r];
        const std::uint32_t end = comp_offsets_[r + 1];
        for (std::uint32_t k = start; k < end; ++k) {
            const std::uint32_t feat = V_flat_[k];
            const double x_norm = (xp[feat] - minimum_[feat]) / range_[feat];
            const double floored = std::floor((x_norm + alpha_flat_[k]) / f_flat_[k]);
            const std::uint64_t zz = encode_grid_coord(floored);
            acc = splitmix64(acc ^ splitmix64(zz + static_cast<std::uint64_t>(k - start) * 0x9E3779B97F4A7C15ULL));
        }
        return acc % kPrimeM61;
    }

    [[nodiscard]] inline std::size_t slot_for_hash_unlocked(std::size_t w, std::uint64_t h) const noexcept {
        const std::uint64_t reduced = mul_add_mod_m61(hash_a_[w], h, hash_b_[w]);
        return static_cast<std::size_t>(reduced % static_cast<std::uint64_t>(hash_range_));
    }

    [[nodiscard]] inline double decayed_count_unlocked(std::size_t w, std::size_t slot) const noexcept {
        const std::size_t idx = w * hash_range_ + slot;
        const double wt = sketch_counts_[idx];
        if (wt == 0.0) {
            return 0.0;
        }
        const std::int64_t dt = index_ - sketch_timestamps_[idx];
        return wt * std::pow(2.0, -decay_ * static_cast<double>(dt));
    }

    void fit_slots_unlocked(const std::size_t* slots) noexcept {
        for (std::size_t r = 0; r < num_components_; ++r) {
            const std::size_t base = r * num_hash_fns_;
            for (std::size_t w = 0; w < num_hash_fns_; ++w) {
                const std::size_t slot = slots[base + w];
                const double decayed = decayed_count_unlocked(w, slot);
                const std::size_t idx = w * hash_range_ + slot;
                sketch_timestamps_[idx] = index_;
                sketch_counts_[idx] = decayed + 1.0;
            }
        }
        ++index_;
    }

    [[nodiscard]] double score_slots_unlocked(const std::size_t* slots) const noexcept {
        double score_sum = 0.0;
        for (std::size_t r = 0; r < num_components_; ++r) {
            const std::size_t base = r * num_hash_fns_;
            double min_c = std::numeric_limits<double>::infinity();
            for (std::size_t w = 0; w < num_hash_fns_; ++w) {
                const double c = decayed_count_unlocked(w, slots[base + w]);
                if (c < min_c) {
                    min_c = c;
                }
            }
            score_sum += std::log2(1.0 + min_c);
        }
        return -score_sum / static_cast<double>(num_components_);
    }

    void fit_partial_unlocked(const double* xp) noexcept {
        for (std::size_t r = 0; r < num_components_; ++r) {
            const std::uint64_t h = component_hash_unlocked(r, xp);
            for (std::size_t w = 0; w < num_hash_fns_; ++w) {
                const std::size_t slot = slot_for_hash_unlocked(w, h);
                const double decayed = decayed_count_unlocked(w, slot);
                const std::size_t idx = w * hash_range_ + slot;
                sketch_timestamps_[idx] = index_;
                sketch_counts_[idx] = decayed + 1.0;
            }
        }
        ++index_;
    }

    [[nodiscard]] double score_partial_threadsafe_unlocked(const double* xp) const noexcept {
        double score_sum = 0.0;
        for (std::size_t r = 0; r < num_components_; ++r) {
            const std::uint64_t h = component_hash_unlocked(r, xp);
            double min_c = std::numeric_limits<double>::infinity();
            for (std::size_t w = 0; w < num_hash_fns_; ++w) {
                const std::size_t slot = slot_for_hash_unlocked(w, h);
                const double c = decayed_count_unlocked(w, slot);
                if (c < min_c) {
                    min_c = c;
                }
            }
            score_sum += std::log2(1.0 + min_c);
        }
        return -score_sum / static_cast<double>(num_components_);
    }

    [[nodiscard]] double fit_score_partial_unlocked(const double* xp) {
        ScratchArena::ScopedMark mark(scratch_);
        std::uint64_t* hashes = scratch_.allocate<std::uint64_t>(num_components_);

        double score_sum = 0.0;
        for (std::size_t r = 0; r < num_components_; ++r) {
            const std::uint64_t h = component_hash_unlocked(r, xp);
            hashes[r] = h;
            double min_c = std::numeric_limits<double>::infinity();
            for (std::size_t w = 0; w < num_hash_fns_; ++w) {
                const std::size_t slot = slot_for_hash_unlocked(w, h);
                const double c = decayed_count_unlocked(w, slot);
                if (c < min_c) {
                    min_c = c;
                }
            }
            score_sum += std::log2(1.0 + min_c);
        }

        for (std::size_t r = 0; r < num_components_; ++r) {
            const std::uint64_t h = hashes[r];
            for (std::size_t w = 0; w < num_hash_fns_; ++w) {
                const std::size_t slot = slot_for_hash_unlocked(w, h);
                const double decayed = decayed_count_unlocked(w, slot);
                const std::size_t idx = w * hash_range_ + slot;
                sketch_timestamps_[idx] = index_;
                sketch_counts_[idx] = decayed + 1.0;
            }
        }
        ++index_;
        return -score_sum / static_cast<double>(num_components_);
    }

    void commit_from_unlocked(RSHash&& other) noexcept {
        decay_ = other.decay_;
        effS_ = other.effS_;
        num_components_ = other.num_components_;
        num_hash_fns_ = other.num_hash_fns_;
        hash_range_ = other.hash_range_;
        dim_ = other.dim_;
        seed_ = other.seed_;
        max_bytes_ = other.max_bytes_;
        index_ = other.index_;

        minimum_ = std::move(other.minimum_);
        maximum_ = std::move(other.maximum_);
        range_ = std::move(other.range_);
        f_ = std::move(other.f_);
        V_flat_ = std::move(other.V_flat_);
        alpha_flat_ = std::move(other.alpha_flat_);
        f_flat_ = std::move(other.f_flat_);
        comp_offsets_ = std::move(other.comp_offsets_);
        hash_a_ = std::move(other.hash_a_);
        hash_b_ = std::move(other.hash_b_);
        sketch_timestamps_ = std::move(other.sketch_timestamps_);
        sketch_counts_ = std::move(other.sketch_counts_);
        scratch_ = std::move(other.scratch_);
    }

    double decay_ = 0.015;
    double effS_ = 1000.0;
    std::size_t num_components_ = 100;
    std::size_t num_hash_fns_ = 1;
    std::size_t hash_range_ = 10000;
    std::size_t dim_ = 0;
    std::uint64_t seed_ = 0;
    std::size_t max_bytes_ = kDefaultMaxBytes;
    std::int64_t index_ = 1;

    AlignedBuffer<double> minimum_;
    AlignedBuffer<double> maximum_;
    AlignedBuffer<double> range_;
    AlignedBuffer<double> f_;
    AlignedBuffer<std::uint32_t> V_flat_;
    AlignedBuffer<double> alpha_flat_;
    AlignedBuffer<double> f_flat_;
    AlignedBuffer<std::uint32_t> comp_offsets_;
    AlignedBuffer<std::uint64_t> hash_a_;
    AlignedBuffer<std::uint64_t> hash_b_;
    AlignedBuffer<std::int64_t> sketch_timestamps_;
    AlignedBuffer<double> sketch_counts_;

    mutable ScratchArena scratch_;
    mutable BusyFlag busy_;
};

}  // namespace sad::models
