#pragma once

#include <sad/config.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <vector>

namespace sad {

// Zero-overhead RNG concept policy for all stochastic C++ detectors.
template <typename R>
concept IRng = requires(R& r, double a, double b, std::int64_t bound, std::span<const double> probs) {
    { r.next_u64() } -> std::same_as<std::uint64_t>;
    { r.uniform() } -> std::same_as<double>;
    { r.uniform(a, b) } -> std::same_as<double>;
    { r.normal() } -> std::same_as<double>;
    { r.normal(a, b) } -> std::same_as<double>;
    { r.gumbel() } -> std::same_as<double>;
    { r.gumbel(a, b) } -> std::same_as<double>;
    { r.randint(bound) } -> std::same_as<std::int64_t>;
    { r.choice(probs) } -> std::same_as<std::size_t>;
};

// ============================================================================
// Production Deterministic Fast RNG: PCG64 (PCG-XSL-RR-128/64)
// ============================================================================

class Pcg64Rng {
public:
    explicit Pcg64Rng(std::uint64_t seed = 42ULL, std::uint64_t stream = 0xDA3E39CB94B95BDBULL) noexcept {
        reseed(seed, stream);
    }

    void reseed(std::uint64_t seed, std::uint64_t stream = 0xDA3E39CB94B95BDBULL) noexcept {
        const std::uint64_t s1 = splitmix64(seed);
        const std::uint64_t s2 = splitmix64(s1);
        const std::uint64_t inc_lo = splitmix64(stream);
        const std::uint64_t inc_hi = splitmix64(inc_lo);
        inc_ = (make_u128(inc_hi, inc_lo) << 1u) | static_cast<u128>(1u);
        state_ = 0;
        (void)next_u64();
        state_ += make_u128(s2, s1);
        (void)next_u64();
        has_spare_ = false;
        spare_ = 0.0;
    }

    [[nodiscard]] std::uint64_t next_u64() noexcept {
        state_ = state_ * multiplier() + inc_;
        const std::uint64_t hi = static_cast<std::uint64_t>(state_ >> 64u);
        const std::uint64_t lo = static_cast<std::uint64_t>(state_);
        const std::uint64_t xorshifted = hi ^ lo;
        const unsigned int rot = static_cast<unsigned int>(state_ >> 122u);
        return std::rotr(xorshifted, static_cast<int>(rot));
    }

    // Exact 53-bit IEEE-754 float64 uniform in [0.0, 1.0).
    [[nodiscard]] double uniform() noexcept {
        constexpr double kScale = 1.0 / 9007199254740992.0;  // 2^-53
        return static_cast<double>(next_u64() >> 11u) * kScale;
    }

    [[nodiscard]] double uniform(double lo, double hi) {
        if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi) {
            throw SadException(SadError::InvalidArgument, "Pcg64Rng::uniform invalid [lo, hi]");
        }
        if (lo == hi) {
            return lo;
        }
        return lo + uniform() * (hi - lo);
    }

    [[nodiscard]] double normal(double mean = 0.0, double stddev = 1.0) {
        if (!std::isfinite(mean) || !std::isfinite(stddev) || stddev < 0.0) {
            throw SadException(SadError::InvalidArgument, "Pcg64Rng::normal invalid parameters");
        }
        if (stddev == 0.0) {
            return mean;
        }
        if (has_spare_) {
            has_spare_ = false;
            return mean + stddev * spare_;
        }
        // Box-Muller with strict (0, 1] clamp so log(u1) is always finite.
        double u1 = uniform();
        while (u1 <= 0.0) {
            u1 = uniform();
        }
        const double u2 = uniform();
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double theta = kTwoPi * u2;
        spare_ = r * std::sin(theta);
        has_spare_ = true;
        return mean + stddev * (r * std::cos(theta));
    }

    [[nodiscard]] double gumbel(double loc = 0.0, double scale = 1.0) {
        if (!std::isfinite(loc) || !std::isfinite(scale) || scale < 0.0) {
            throw SadException(SadError::InvalidArgument, "Pcg64Rng::gumbel invalid parameters");
        }
        if (scale == 0.0) {
            return loc;
        }
        double u = uniform();
        while (u <= 0.0 || u >= 1.0) {
            u = uniform();
        }
        return loc - scale * std::log(-std::log(u));
    }

    // Unbiased integer in [0, bound).
    [[nodiscard]] std::int64_t randint(std::int64_t bound) {
        if (bound <= 0) {
            throw SadException(SadError::InvalidArgument, "Pcg64Rng::randint bound must be > 0");
        }
        const std::uint64_t range = static_cast<std::uint64_t>(bound);
        const std::uint64_t threshold = (0ULL - range) % range;
        for (;;) {
            const std::uint64_t r = next_u64();
            if (r >= threshold) {
                return static_cast<std::int64_t>(r % range);
            }
        }
    }

    [[nodiscard]] std::int64_t randint(std::int64_t lo, std::int64_t hi) {
        if (lo >= hi) {
            throw SadException(SadError::InvalidArgument, "Pcg64Rng::randint requires lo < hi");
        }
        const std::uint64_t span =
            static_cast<std::uint64_t>(hi) - static_cast<std::uint64_t>(lo);
        const std::uint64_t threshold = (0ULL - span) % span;
        for (;;) {
            const std::uint64_t r = next_u64();
            if (r >= threshold) {
                return static_cast<std::int64_t>(static_cast<std::uint64_t>(lo) + (r % span));
            }
        }
    }

    [[nodiscard]] std::size_t choice(std::span<const double> probs) {
        if (probs.empty()) {
            throw SadException(SadError::InvalidArgument, "Pcg64Rng::choice empty probabilities");
        }
        double total = 0.0;
        for (double p : probs) {
            if (!std::isfinite(p) || p < 0.0) {
                throw SadException(SadError::InvalidArgument, "Pcg64Rng::choice invalid probability");
            }
            total += p;
        }
        if (!(total > 0.0) || !std::isfinite(total)) {
            throw SadException(SadError::InvalidArgument, "Pcg64Rng::choice probability sum must be > 0");
        }
        const double target = uniform() * total;
        double acc = 0.0;
        std::size_t last_positive = probs.size() - 1;
        for (std::size_t i = 0; i < probs.size(); ++i) {
            if (probs[i] > 0.0) {
                last_positive = i;
            }
            acc += probs[i];
            if (target < acc) {
                return i;
            }
        }
        return last_positive;
    }

    [[nodiscard]] std::vector<std::uint32_t> permutation(std::uint32_t n) {
        std::vector<std::uint32_t> perm(n);
        std::iota(perm.begin(), perm.end(), 0u);
        for (std::uint32_t i = n; i > 1; --i) {
            const std::uint32_t j = static_cast<std::uint32_t>(randint(static_cast<std::int64_t>(i)));
            std::swap(perm[i - 1], perm[j]);
        }
        return perm;
    }

    // Serialization accessors for exact checkpoint/restore.
    struct State {
        std::uint64_t state_hi = 0;
        std::uint64_t state_lo = 0;
        std::uint64_t inc_hi = 0;
        std::uint64_t inc_lo = 1;
        double spare = 0.0;
        bool has_spare = false;
    };

    [[nodiscard]] State save_state() const noexcept {
        return State{
            static_cast<std::uint64_t>(state_ >> 64u),
            static_cast<std::uint64_t>(state_),
            static_cast<std::uint64_t>(inc_ >> 64u),
            static_cast<std::uint64_t>(inc_),
            spare_,
            has_spare_};
    }

    void restore_state(const State& s) {
        if (s.has_spare && !std::isfinite(s.spare)) {
            throw SadException(SadError::SerializationCorrupt, "Non-finite RNG spare normal");
        }
        state_ = make_u128(s.state_hi, s.state_lo);
        inc_ = make_u128(s.inc_hi, s.inc_lo) | static_cast<u128>(1u);
        spare_ = s.spare;
        has_spare_ = s.has_spare;
    }

private:
#if defined(__SIZEOF_INT128__)
    __extension__ using u128 = unsigned __int128;

    static constexpr u128 make_u128(std::uint64_t hi, std::uint64_t lo) noexcept {
        return (static_cast<u128>(hi) << 64u) | static_cast<u128>(lo);
    }

    static constexpr u128 multiplier() noexcept {
        return (static_cast<u128>(2549297995355413924ULL) << 64u) |
               static_cast<u128>(4865540595714422341ULL);
    }
#else
    struct u128 {
        std::uint64_t hi = 0;
        std::uint64_t lo = 0;

        constexpr u128() noexcept = default;
        constexpr u128(std::uint64_t v) noexcept : hi(0), lo(v) {}
        constexpr u128(std::uint64_t h, std::uint64_t l) noexcept : hi(h), lo(l) {}

        constexpr explicit operator std::uint64_t() const noexcept { return lo; }
        constexpr explicit operator unsigned int() const noexcept { return static_cast<unsigned int>(lo); }

        constexpr u128 operator|(const u128& o) const noexcept { return u128{hi | o.hi, lo | o.lo}; }
        constexpr u128 operator+(const u128& o) const noexcept {
            const std::uint64_t l = lo + o.lo;
            const std::uint64_t carry = (l < lo) ? 1ULL : 0ULL;
            return u128{hi + o.hi + carry, l};
        }
        constexpr u128& operator+=(const u128& o) noexcept {
            *this = *this + o;
            return *this;
        }
        constexpr u128 operator<<(unsigned int s) const noexcept {
            if (s == 0u) return *this;
            if (s >= 64u) return u128{lo << (s - 64u), 0ULL};
            return u128{(hi << s) | (lo >> (64u - s)), lo << s};
        }
        constexpr u128 operator>>(unsigned int s) const noexcept {
            if (s == 0u) return *this;
            if (s >= 64u) return u128{0ULL, hi >> (s - 64u)};
            return u128{hi >> s, (lo >> s) | (hi << (64u - s))};
        }
        constexpr u128 operator*(const u128& o) const noexcept {
            const std::uint64_t a0 = lo & 0xFFFFFFFFULL;
            const std::uint64_t a1 = lo >> 32u;
            const std::uint64_t b0 = o.lo & 0xFFFFFFFFULL;
            const std::uint64_t b1 = o.lo >> 32u;
            const std::uint64_t p00 = a0 * b0;
            const std::uint64_t p01 = a0 * b1;
            const std::uint64_t p10 = a1 * b0;
            const std::uint64_t p11 = a1 * b1;
            const std::uint64_t mid = (p00 >> 32u) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
            const std::uint64_t res_lo = (p00 & 0xFFFFFFFFULL) | (mid << 32u);
            const std::uint64_t carry = (mid >> 32u) + (p01 >> 32u) + (p10 >> 32u);
            const std::uint64_t res_hi = p11 + carry + hi * o.lo + lo * o.hi;
            return u128{res_hi, res_lo};
        }
    };

    static constexpr u128 make_u128(std::uint64_t hi, std::uint64_t lo) noexcept {
        return u128{hi, lo};
    }

    static constexpr u128 multiplier() noexcept {
        return u128{2549297995355413924ULL, 4865540595714422341ULL};
    }
#endif

    static constexpr std::uint64_t splitmix64(std::uint64_t x) noexcept {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31u);
    }

    u128 state_ = 0;
    u128 inc_ = 1;
    double spare_ = 0.0;
    bool has_spare_ = false;
};

static_assert(IRng<Pcg64Rng>, "Pcg64Rng must satisfy IRng");

// ============================================================================
// Tape-Backed ReplayRng for Tier-2 Structural Correctness Proofs
// ============================================================================

class ReplayRng {
public:
    enum class Mode : std::uint8_t {
        TaggedOrder = 0,  // Single chronological tagged tape (strictest: catches cross-type drift)
        TypedQueues = 1   // Separate typed queues per draw type
    };

    enum class Tag : std::uint8_t {
        U64 = 0,
        Uniform = 1,
        UniformRange = 2,
        Normal = 3,
        Gumbel = 4,
        Int64 = 5,
        PermElem = 6
    };

    static constexpr const char* tag_name(Tag t) noexcept {
        switch (t) {
            case Tag::U64: return "U64";
            case Tag::Uniform: return "Uniform";
            case Tag::UniformRange: return "UniformRange";
            case Tag::Normal: return "Normal";
            case Tag::Gumbel: return "Gumbel";
            case Tag::Int64: return "Int64";
            case Tag::PermElem: return "PermElem";
        }
        return "UnknownTag";
    }

    explicit ReplayRng(Mode mode = Mode::TaggedOrder) noexcept : mode_(mode) {}

    // Tape population APIs (compatible with both TaggedOrder and TypedQueues modes).
    void push_u64(std::uint64_t v) {
        if (mode_ == Mode::TaggedOrder) {
            Entry e{};
            e.tag = Tag::U64;
            e.u64 = v;
            tape_.push_back(e);
        } else {
            u64_vals_.push_back(v);
        }
    }

    void push_uniform(double v) {
        if (mode_ == Mode::TaggedOrder) {
            Entry e{};
            e.tag = Tag::Uniform;
            e.f64 = v;
            tape_.push_back(e);
        } else {
            f64_uniforms_.push_back(v);
        }
    }

    void push_uniform_range(double v) {
        if (mode_ == Mode::TaggedOrder) {
            Entry e{};
            e.tag = Tag::UniformRange;
            e.f64 = v;
            tape_.push_back(e);
        } else {
            f64_uniforms_.push_back(v);
        }
    }

    void push_normal(double v) {
        if (mode_ == Mode::TaggedOrder) {
            Entry e{};
            e.tag = Tag::Normal;
            e.f64 = v;
            tape_.push_back(e);
        } else {
            f64_normals_.push_back(v);
        }
    }

    void push_gumbel(double v) {
        if (mode_ == Mode::TaggedOrder) {
            Entry e{};
            e.tag = Tag::Gumbel;
            e.f64 = v;
            tape_.push_back(e);
        } else {
            f64_gumbels_.push_back(v);
        }
    }

    void push_int(std::int64_t v) {
        if (mode_ == Mode::TaggedOrder) {
            Entry e{};
            e.tag = Tag::Int64;
            e.i64 = v;
            tape_.push_back(e);
        } else {
            i64_ints_.push_back(v);
        }
    }

    void push_perm(std::span<const std::uint32_t> perm) {
        for (std::uint32_t v : perm) {
            if (mode_ == Mode::TaggedOrder) {
                Entry e{};
                e.tag = Tag::PermElem;
                e.u32 = v;
                tape_.push_back(e);
            } else {
                u32_perms_.push_back(v);
            }
        }
    }

    void push_uniforms(std::span<const double> vals) {
        for (double v : vals) push_uniform(v);
    }

    void push_normals(std::span<const double> vals) {
        for (double v : vals) push_normal(v);
    }

    void push_gumbels(std::span<const double> vals) {
        for (double v : vals) push_gumbel(v);
    }

    void push_ints(std::span<const std::int64_t> vals) {
        for (std::int64_t v : vals) push_int(v);
    }

    // IRng draw interface.
    [[nodiscard]] std::uint64_t next_u64() {
        if (mode_ == Mode::TaggedOrder) {
            return pop_tagged(Tag::U64).u64;
        }
        return pop_queue(u64_vals_, "u64");
    }

    [[nodiscard]] double uniform() {
        if (mode_ == Mode::TaggedOrder) {
            return pop_tagged(Tag::Uniform).f64;
        }
        return pop_queue(f64_uniforms_, "f64_uniform");
    }

    [[nodiscard]] double uniform(double lo, double hi) {
        if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi) {
            throw SadException(SadError::InvalidArgument, "ReplayRng::uniform invalid [lo, hi]");
        }
        if (mode_ == Mode::TaggedOrder) {
            if (tape_.empty()) {
                throw SadException(SadError::RngTapeExhausted, "ReplayRng tape exhausted on uniform(lo, hi)");
            }
            const Entry e = tape_.front();
            if (e.tag == Tag::UniformRange) {
                tape_.pop_front();
                return e.f64;
            }
            if (e.tag == Tag::Uniform) {
                tape_.pop_front();
                return lo + e.f64 * (hi - lo);
            }
            throw SadException(
                SadError::RngTapeMismatch,
                std::string("ReplayRng expected Uniform/UniformRange, got ") + tag_name(e.tag));
        }
        const double u = pop_queue(f64_uniforms_, "f64_uniform");
        return lo + u * (hi - lo);
    }

    [[nodiscard]] double normal(double mean = 0.0, double stddev = 1.0) {
        double z = 0.0;
        if (mode_ == Mode::TaggedOrder) {
            z = pop_tagged(Tag::Normal).f64;
        } else {
            z = pop_queue(f64_normals_, "f64_normal");
        }
        return (mean == 0.0 && stddev == 1.0) ? z : (mean + stddev * z);
    }

    [[nodiscard]] double gumbel(double loc = 0.0, double scale = 1.0) {
        double g = 0.0;
        if (mode_ == Mode::TaggedOrder) {
            g = pop_tagged(Tag::Gumbel).f64;
        } else {
            g = pop_queue(f64_gumbels_, "f64_gumbel");
        }
        return (loc == 0.0 && scale == 1.0) ? g : (loc + scale * g);
    }

    [[nodiscard]] std::int64_t randint(std::int64_t bound) {
        if (bound <= 0) {
            throw SadException(SadError::InvalidArgument, "ReplayRng::randint bound must be > 0");
        }
        const std::int64_t v = (mode_ == Mode::TaggedOrder)
                                   ? pop_tagged(Tag::Int64).i64
                                   : pop_queue(i64_ints_, "i64_int");
        if (v < 0 || v >= bound) {
            throw SadException(
                SadError::RngTapeMismatch,
                "ReplayRng randint value " + std::to_string(v) +
                    " out of [0, " + std::to_string(bound) + ")");
        }
        return v;
    }

    [[nodiscard]] std::size_t choice(std::span<const double> probs) {
        if (probs.empty()) {
            throw SadException(SadError::InvalidArgument, "ReplayRng::choice empty probabilities");
        }
        if (mode_ == Mode::TaggedOrder) {
            if (tape_.empty()) {
                throw SadException(SadError::RngTapeExhausted, "ReplayRng tape exhausted on choice");
            }
            const Entry e = tape_.front();
            if (e.tag == Tag::Int64) {
                tape_.pop_front();
                if (e.i64 < 0 || static_cast<std::size_t>(e.i64) >= probs.size()) {
                    throw SadException(SadError::RngTapeMismatch, "ReplayRng choice index out of bounds");
                }
                return static_cast<std::size_t>(e.i64);
            }
            if (e.tag == Tag::Uniform) {
                tape_.pop_front();
                return select_from_uniform(e.f64, probs);
            }
            throw SadException(
                SadError::RngTapeMismatch,
                std::string("ReplayRng expected Int64/Uniform for choice, got ") + tag_name(e.tag));
        }
        if (!i64_ints_.empty()) {
            const std::int64_t idx = pop_queue(i64_ints_, "i64_int");
            if (idx < 0 || static_cast<std::size_t>(idx) >= probs.size()) {
                throw SadException(SadError::RngTapeMismatch, "ReplayRng choice index out of bounds");
            }
            return static_cast<std::size_t>(idx);
        }
        return select_from_uniform(pop_queue(f64_uniforms_, "f64_uniform"), probs);
    }

    [[nodiscard]] std::vector<std::uint32_t> permutation(std::uint32_t n) {
        std::vector<std::uint32_t> out;
        out.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            const std::uint32_t v = (mode_ == Mode::TaggedOrder)
                                        ? pop_tagged(Tag::PermElem).u32
                                        : pop_queue(u32_perms_, "u32_perm");
            if (v >= n) {
                throw SadException(SadError::RngTapeMismatch, "ReplayRng perm element out of range");
            }
            out.push_back(v);
        }
        return out;
    }

    [[nodiscard]] std::size_t remaining() const noexcept {
        if (mode_ == Mode::TaggedOrder) {
            return tape_.size();
        }
        return u64_vals_.size() + f64_uniforms_.size() + f64_normals_.size() +
               f64_gumbels_.size() + i64_ints_.size() + u32_perms_.size();
    }

    [[nodiscard]] bool empty() const noexcept { return remaining() == 0; }

    void assert_exhausted() const {
        if (!empty()) {
            throw SadException(
                SadError::RngTapeMismatch,
                "ReplayRng still has " + std::to_string(remaining()) + " unconsumed draws");
        }
    }

private:
    struct Entry {
        Tag tag = Tag::U64;
        union {
            std::uint64_t u64;
            std::int64_t i64;
            std::uint32_t u32;
            double f64;
        };
    };

    Entry pop_tagged(Tag expected) {
        if (tape_.empty()) {
            throw SadException(
                SadError::RngTapeExhausted,
                std::string("ReplayRng tape exhausted while expecting ") + tag_name(expected));
        }
        const Entry e = tape_.front();
        if (e.tag != expected) {
            throw SadException(
                SadError::RngTapeMismatch,
                std::string("ReplayRng tag mismatch: expected ") + tag_name(expected) +
                    ", got " + tag_name(e.tag));
        }
        tape_.pop_front();
        return e;
    }

    template <typename T>
    static T pop_queue(std::deque<T>& q, const char* name) {
        if (q.empty()) {
            throw SadException(
                SadError::RngTapeExhausted,
                std::string("ReplayRng queue exhausted: ") + name);
        }
        T v = q.front();
        q.pop_front();
        return v;
    }

    static std::size_t select_from_uniform(double u, std::span<const double> probs) {
        double total = 0.0;
        for (double p : probs) {
            if (!std::isfinite(p) || p < 0.0) {
                throw SadException(SadError::InvalidArgument, "ReplayRng::choice invalid probability");
            }
            total += p;
        }
        if (!(total > 0.0)) {
            throw SadException(SadError::InvalidArgument, "ReplayRng::choice probability sum must be > 0");
        }
        const double target = u * total;
        double acc = 0.0;
        std::size_t last_pos = probs.size() - 1;
        for (std::size_t i = 0; i < probs.size(); ++i) {
            if (probs[i] > 0.0) last_pos = i;
            acc += probs[i];
            if (target < acc) return i;
        }
        return last_pos;
    }

    Mode mode_;
    std::deque<Entry> tape_;
    std::deque<std::uint64_t> u64_vals_;
    std::deque<double> f64_uniforms_;
    std::deque<double> f64_normals_;
    std::deque<double> f64_gumbels_;
    std::deque<std::int64_t> i64_ints_;
    std::deque<std::uint32_t> u32_perms_;
};

static_assert(IRng<ReplayRng>, "ReplayRng must satisfy IRng");

}  // namespace sad
