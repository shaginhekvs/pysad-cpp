#include <sad/allocators.hpp>
#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/models/exact_storm.hpp>
#include <sad/models/half_space_trees.hpp>
#include <sad/models/loda.hpp>
#include <sad/models/rrcf.hpp>
#include <sad/models/univariate.hpp>
#include <sad/rng.hpp>
#include <sad/serialization.hpp>
#include <sad/simd.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                              \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                      \
                      << " EXPECT_TRUE(" #cond ") failed\n";                           \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

#define EXPECT_EQ(a, b)                                                                \
    do {                                                                               \
        const auto _va = (a);                                                          \
        const auto _vb = (b);                                                          \
        if (!(_va == _vb)) {                                                           \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                      \
                      << " EXPECT_EQ(" #a ", " #b ") got " << _va << " vs " << _vb     \
                      << "\n";                                                         \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

#define EXPECT_NEAR(a, b, tol)                                                         \
    do {                                                                               \
        const double _va = static_cast<double>(a);                                     \
        const double _vb = static_cast<double>(b);                                     \
        const double _tol = static_cast<double>(tol);                                  \
        if (!std::isfinite(_va) || !std::isfinite(_vb) || std::abs(_va - _vb) > _tol) {\
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                      \
                      << " EXPECT_NEAR(" #a ", " #b ") got " << _va << " vs " << _vb   \
                      << " (tol=" << _tol << ")\n";                                    \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

#define EXPECT_SAD_ERROR(expr, expected_err)                                           \
    do {                                                                               \
        bool _caught = false;                                                          \
        try {                                                                          \
            (void)(expr);                                                              \
        } catch (const sad::SadException& _ex) {                                       \
            _caught = true;                                                            \
            if (_ex.code() != (expected_err)) {                                        \
                std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                  \
                          << " Expected SadError::" << sad::error_name(expected_err)   \
                          << ", got " << sad::error_name(_ex.code()) << " ("           \
                          << _ex.what() << ")\n";                                      \
                ++g_failures;                                                          \
            }                                                                          \
        } catch (const std::exception& _ex) {                                          \
            _caught = true;                                                            \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                      \
                      << " Unexpected std::exception: " << _ex.what() << "\n";         \
            ++g_failures;                                                              \
        }                                                                              \
        if (!_caught) {                                                                \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                      \
                      << " Expected SadError::" << sad::error_name(expected_err)       \
                      << " was NOT thrown by " #expr "\n";                             \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

template <typename Fn>
std::vector<std::uint8_t> build_snapshot(std::uint32_t version, Fn&& fn) {
    sad::SnapshotWriter writer(version);
    fn(writer);
    return writer.finalize();
}

struct ThrowingOnConstruct {
    static inline bool should_throw = false;
    int value = 0;
    explicit ThrowingOnConstruct(int v = 0) : value(v) {
        if (should_throw) {
            throw std::runtime_error("ctor boom");
        }
    }
};

struct ThrowingOnSecondCopy {
    static inline int copies_left = 100;
    int v = 0;
    ThrowingOnSecondCopy() = default;
    explicit ThrowingOnSecondCopy(int x) : v(x) {}
    ThrowingOnSecondCopy(const ThrowingOnSecondCopy& other) : v(other.v) {
        if (--copies_left <= 0) {
            throw std::runtime_error("copy boom");
        }
    }
    ThrowingOnSecondCopy& operator=(const ThrowingOnSecondCopy& other) = default;
    ~ThrowingOnSecondCopy() = default;
};

// ============================================================================
// 1. Config & Sanitization Edge Tests
// ============================================================================

void test_config_edges() {
    std::cout << "[EDGE] config & sanitization...\n";

    // Runtime evaluation of every SadError enum name + unknown sentinel.
    const std::array<std::pair<sad::SadError, const char*>, 17> kErrors = {{
        {sad::SadError::Ok, "Ok"},
        {sad::SadError::InvalidArgument, "InvalidArgument"},
        {sad::SadError::OutOfMemory, "OutOfMemory"},
        {sad::SadError::Overflow, "Overflow"},
        {sad::SadError::DimensionMismatch, "DimensionMismatch"},
        {sad::SadError::NonFiniteInput, "NonFiniteInput"},
        {sad::SadError::ConcurrentAccess, "ConcurrentAccess"},
        {sad::SadError::SerializationCorrupt, "SerializationCorrupt"},
        {sad::SadError::SerializationVersionMismatch, "SerializationVersionMismatch"},
        {sad::SadError::CycleDetected, "CycleDetected"},
        {sad::SadError::TreeDepthExceeded, "TreeDepthExceeded"},
        {sad::SadError::RngTapeExhausted, "RngTapeExhausted"},
        {sad::SadError::RngTapeMismatch, "RngTapeMismatch"},
        {sad::SadError::BackendUnavailable, "BackendUnavailable"},
        {sad::SadError::MetalExecutionFailed, "MetalExecutionFailed"},
        {sad::SadError::InvalidHandle, "InvalidHandle"},
        {static_cast<sad::SadError>(999u), "UnknownError"},
    }};
    for (const auto& [err, expected] : kErrors) {
        EXPECT_EQ(std::string_view(sad::error_name(err)), std::string_view(expected));
    }

    // Checked arithmetic normal & overflow paths.
    constexpr std::size_t kMaxSz = std::numeric_limits<std::size_t>::max();
    std::size_t out = 0;
    EXPECT_TRUE(sad::checked_mul(0, kMaxSz, out));
    EXPECT_EQ(out, 0ULL);
    EXPECT_TRUE(sad::checked_mul(7, 9, out));
    EXPECT_EQ(out, 63ULL);
    EXPECT_TRUE(!sad::checked_mul(kMaxSz, 2ULL, out));

    EXPECT_TRUE(sad::checked_add(10, 20, out));
    EXPECT_EQ(out, 30ULL);
    EXPECT_TRUE(!sad::checked_add(kMaxSz, 1ULL, out));

    EXPECT_TRUE(sad::checked_mul3(2, 3, 4, out));
    EXPECT_EQ(out, 24ULL);
    EXPECT_TRUE(!sad::checked_mul3(kMaxSz, 2ULL, 1ULL, out));
    EXPECT_TRUE(!sad::checked_mul3(1ULL << 40, 1ULL << 20, 1ULL << 10, out));

    EXPECT_TRUE(sad::align_up(0, 64, out));
    EXPECT_EQ(out, 0ULL);
    EXPECT_TRUE(sad::align_up(65, 64, out));
    EXPECT_EQ(out, 128ULL);
    EXPECT_TRUE(!sad::align_up(10, 0, out));
    EXPECT_TRUE(!sad::align_up(10, 12, out));
    EXPECT_TRUE(!sad::align_up(kMaxSz, 64, out));

    // Spans & NanPolicy.
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const double ninf = -std::numeric_limits<double>::infinity();

    const std::array<double, 4> finite_vals = {1.0, -2.5, 0.0, 1e308};
    const std::array<double, 3> nan_vals = {1.0, qnan, 2.0};
    const std::array<double, 3> pinf_vals = {1.0, pinf, 2.0};
    const std::array<double, 3> ninf_vals = {1.0, ninf, 2.0};
    const std::array<double, 4> mixed_vals = {4.0, qnan, pinf, ninf};

    sad::validate_finite_span(std::span<const double>{});
    sad::validate_finite_span(finite_vals);
    sad::validate_no_nan_span(pinf_vals);
    sad::validate_no_nan_span(ninf_vals);

    EXPECT_SAD_ERROR(sad::validate_finite_span(nan_vals), sad::SadError::NonFiniteInput);
    EXPECT_SAD_ERROR(sad::validate_finite_span(pinf_vals), sad::SadError::NonFiniteInput);
    EXPECT_SAD_ERROR(sad::validate_finite_span(ninf_vals), sad::SadError::NonFiniteInput);
    EXPECT_SAD_ERROR(sad::validate_no_nan_span(nan_vals), sad::SadError::NonFiniteInput);

    double out4[4] = {};
    double out3[3] = {};
    EXPECT_SAD_ERROR(sad::sanitize_span(finite_vals, out3, sad::NanPolicy::Reject),
                     sad::SadError::DimensionMismatch);

    EXPECT_TRUE(sad::sanitize_span(finite_vals, out4, sad::NanPolicy::Reject));
    EXPECT_EQ(out4[3], 1e308);
    EXPECT_SAD_ERROR(sad::sanitize_span(nan_vals, out3, sad::NanPolicy::Reject),
                     sad::SadError::NonFiniteInput);
    EXPECT_SAD_ERROR(sad::sanitize_span(pinf_vals, out3, sad::NanPolicy::Reject),
                     sad::SadError::NonFiniteInput);

    EXPECT_TRUE(sad::sanitize_span(finite_vals, out4, sad::NanPolicy::Quarantine));
    EXPECT_EQ(out4[1], -2.5);
    EXPECT_TRUE(!sad::sanitize_span(nan_vals, out3, sad::NanPolicy::Quarantine));
    EXPECT_TRUE(!sad::sanitize_span(pinf_vals, out3, sad::NanPolicy::Quarantine));
    EXPECT_TRUE(!sad::sanitize_span(ninf_vals, out3, sad::NanPolicy::Quarantine));

    EXPECT_TRUE(sad::sanitize_span(mixed_vals, out4, sad::NanPolicy::Zero));
    EXPECT_EQ(out4[0], 4.0);
    EXPECT_EQ(out4[1], 0.0);
    EXPECT_EQ(out4[2], 0.0);
    EXPECT_EQ(out4[3], 0.0);

    EXPECT_SAD_ERROR(
        sad::sanitize_span(finite_vals, out4, static_cast<sad::NanPolicy>(99)),
        sad::SadError::InvalidArgument);
}

// ============================================================================
// 2. Allocators & core.cpp Edge Tests
// ============================================================================

void test_allocators_and_core_edges() {
    std::cout << "[EDGE] allocators & core.cpp...\n";

    // secure_zero edge cases
    char buf[16] = {'a', 'b', 'c', 0};
    sad::secure_zero(nullptr, 16);
    sad::secure_zero(buf, 0);
    sad::secure_zero(buf, sizeof(buf));
    EXPECT_EQ(buf[0], '\0');

    // Hot-path guard & aligned_alloc_bytes edge cases
    sad::reset_hot_path_alloc_count();
    {
        sad::ScopedHotPathGuard guard;
        EXPECT_TRUE(!guard.had_allocs());
        EXPECT_EQ(guard.allocs(), 0ULL);
        guard.verify_zero("clean scope");

        sad::record_hot_path_alloc(2);
        EXPECT_TRUE(guard.had_allocs());
        EXPECT_EQ(guard.allocs(), 2ULL);
        EXPECT_SAD_ERROR(guard.verify_zero("dirty scope"), sad::SadError::OutOfMemory);
    }
    sad::reset_hot_path_alloc_count();
    EXPECT_EQ(sad::hot_path_alloc_count(), 0ULL);

    EXPECT_SAD_ERROR(sad::aligned_alloc_bytes(64, 3), sad::SadError::InvalidArgument);
    void* small_align_ptr = sad::aligned_alloc_bytes(0, 1);
    EXPECT_TRUE(small_align_ptr != nullptr);
    sad::aligned_free_bytes(small_align_ptr);
    sad::aligned_free_bytes(nullptr);

    // AlignedBuffer: trivial + non-trivial + overflow + OOM + move + scrub
    {
        sad::AlignedBuffer<double> ab(0, 1024);
        EXPECT_TRUE(ab.empty());
        EXPECT_EQ(ab.max_bytes(), 1024ULL);
        ab.resize(4);
        ab.reserve(2);  // new_cap <= capacity_ early return
        EXPECT_EQ(ab.size(), 4ULL);
        ab[0] = 3.25;
        ab.resize(2);
        EXPECT_EQ(ab.size(), 2ULL);
        EXPECT_EQ(ab[0], 3.25);

        EXPECT_SAD_ERROR(
            ab.reserve(std::numeric_limits<std::size_t>::max() / sizeof(double) + 1),
            sad::SadError::Overflow);
        EXPECT_SAD_ERROR(ab.reserve(200), sad::SadError::OutOfMemory);

        sad::AlignedBuffer<double> ab2(1024);
        ab2 = std::move(ab);
        EXPECT_EQ(ab2.size(), 2ULL);
        EXPECT_EQ(ab2[0], 3.25);
        EXPECT_EQ(ab.size(), 0ULL);
        ab2.scrub_and_clear();
        EXPECT_TRUE(ab2.empty());
    }
    {
        sad::AlignedBuffer<std::string> sb(4096);
        sb.resize(3);
        sb[0] = "alpha";
        sb[1] = "beta";
        sb[2] = "gamma";
        sb.reserve(8);
        sb.resize(1);
        EXPECT_EQ(sb[0], "alpha");
        sb.clear();
        EXPECT_TRUE(sb.empty());
    }
    {
        ThrowingOnSecondCopy::copies_left = 10;
        sad::AlignedBuffer<ThrowingOnSecondCopy> tb(4096);
        tb.resize(3);
        tb[0].v = 10;
        tb[1].v = 20;
        tb[2].v = 30;
        ThrowingOnSecondCopy::copies_left = 2;
        bool threw = false;
        try {
            tb.reserve(16);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        EXPECT_TRUE(threw);
    }

    // ScratchArena: invalid ctor, OOM, overflow, ScopedMark, scrub_and_reset, move
    EXPECT_SAD_ERROR(sad::ScratchArena(0, 1024), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::ScratchArena(2048, 1024), sad::SadError::OutOfMemory);
    {
        sad::ScratchArena a1(512, 512);
        EXPECT_TRUE(a1.raw_base() != nullptr);
        EXPECT_SAD_ERROR(a1.allocate_raw(64, 3), sad::SadError::InvalidArgument);
        void* p = a1.allocate_raw(64, 64);
        std::memset(p, 0xAB, 64);
        EXPECT_SAD_ERROR(a1.allocate_raw(64, std::size_t{1} << 63), sad::SadError::OutOfMemory);
        EXPECT_SAD_ERROR(a1.allocate_raw(std::numeric_limits<std::size_t>::max(), 64),
                         sad::SadError::Overflow);
        EXPECT_SAD_ERROR(a1.allocate<double>(std::numeric_limits<std::size_t>::max()),
                         sad::SadError::Overflow);
        EXPECT_SAD_ERROR(a1.allocate_raw(1024, 64), sad::SadError::OutOfMemory);

        {
            sad::ScratchArena::ScopedMark mark(a1);
            (void)a1.allocate<double>(4);
            EXPECT_TRUE(a1.used_bytes() > 64);
        }
        EXPECT_EQ(a1.used_bytes(), 64ULL);
        EXPECT_TRUE(a1.high_water_mark() > 64ULL);

        sad::ScratchArena a2(256, 256);
        (void)a2.allocate_raw(64, 64);
        a2 = std::move(a1);
        EXPECT_EQ(a2.capacity_bytes(), 512ULL);
        EXPECT_EQ(a1.capacity_bytes(), 0ULL);

        sad::ScratchArena a3(std::move(a2));
        EXPECT_EQ(a3.used_bytes(), 64ULL);
        a3.scrub_and_reset();
        EXPECT_EQ(a3.used_bytes(), 0ULL);
        EXPECT_EQ(a3.dirty_bytes(), 0ULL);
    }

    // SlabPool: invalid args, OOM, invalid/stale handles, double-free, throwing ctor, live dtor
    EXPECT_SAD_ERROR(sad::SlabPool<int>(0, 1024), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::SlabPool<int>(3, 1024), sad::SadError::InvalidArgument);

    {
        sad::SlabPool<int> pool(4, 128);
        const sad::Handle h1 = pool.allocate(42);
        const sad::Handle unpacked = sad::Handle::unpack(h1.pack());
        EXPECT_TRUE(unpacked == h1);
        EXPECT_TRUE(pool.is_alive(h1));

        // OOM on second slab (1 slab = 4 slots * 24 bytes = 96B <= 128B; 2nd slab = 192B > 128B)
        (void)pool.allocate(1);
        (void)pool.allocate(2);
        (void)pool.allocate(3);
        EXPECT_SAD_ERROR(pool.allocate(4), sad::SadError::OutOfMemory);

        // Invalid / OOB / stale handle checks
        const sad::Handle invalid_h{};
        const sad::Handle oob_h{1000u, 1u};
        const auto& cpool = pool;
        EXPECT_TRUE(pool.try_get(invalid_h) == nullptr);
        EXPECT_TRUE(pool.try_get(oob_h) == nullptr);
        EXPECT_TRUE(cpool.try_get(oob_h) == nullptr);
        EXPECT_SAD_ERROR(pool.get(invalid_h), sad::SadError::InvalidHandle);
        EXPECT_SAD_ERROR(cpool.get(oob_h), sad::SadError::InvalidHandle);
        EXPECT_TRUE(!pool.deallocate(invalid_h));
        EXPECT_TRUE(!pool.deallocate(oob_h));

        EXPECT_TRUE(pool.deallocate(h1));
        EXPECT_TRUE(!pool.deallocate(h1));  // double free
        EXPECT_TRUE(!pool.is_alive(h1));
        EXPECT_SAD_ERROR(pool.get(h1), sad::SadError::InvalidHandle);
        // Pool destructs with remaining 3 live elements (covers live destruction in ~SlabPool).
    }
    {
        sad::SlabPool<ThrowingOnConstruct> tpool(4, 4096);
        ThrowingOnConstruct::should_throw = true;
        bool threw = false;
        try {
            (void)tpool.allocate(7);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        ThrowingOnConstruct::should_throw = false;
        EXPECT_TRUE(threw);
        EXPECT_EQ(tpool.live_count(), 0ULL);
    }
}

// ============================================================================
// 3. RNG Edge Tests (Pcg64Rng & ReplayRng)
// ============================================================================

void test_rng_edges() {
    std::cout << "[EDGE] Pcg64Rng & ReplayRng...\n";

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();

    // Pcg64Rng edge cases
    sad::Pcg64Rng rng(12345ULL);
    EXPECT_EQ(rng.uniform(2.5, 2.5), 2.5);
    EXPECT_SAD_ERROR(rng.uniform(3.0, 2.0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(rng.uniform(qnan, 2.0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(rng.uniform(0.0, pinf), sad::SadError::InvalidArgument);
    const double u = rng.uniform(-5.0, 5.0);
    EXPECT_TRUE(u >= -5.0 && u < 5.0);

    EXPECT_EQ(rng.normal(7.0, 0.0), 7.0);
    EXPECT_SAD_ERROR(rng.normal(0.0, -1.0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(rng.normal(qnan, 1.0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(rng.normal(0.0, pinf), sad::SadError::InvalidArgument);
    const double n1 = rng.normal(2.0, 0.5);
    const double n2 = rng.normal(2.0, 0.5);  // consumes spare_
    EXPECT_TRUE(std::isfinite(n1) && std::isfinite(n2));

    EXPECT_EQ(rng.gumbel(3.0, 0.0), 3.0);
    EXPECT_SAD_ERROR(rng.gumbel(0.0, -0.5), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(rng.gumbel(qnan, 1.0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(rng.gumbel(0.0, pinf), sad::SadError::InvalidArgument);
    EXPECT_TRUE(std::isfinite(rng.gumbel(1.0, 2.0)));

    EXPECT_EQ(rng.randint(1), 0);
    EXPECT_SAD_ERROR(rng.randint(0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(rng.randint(-3), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(rng.randint(5, 5), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(rng.randint(6, 5), sad::SadError::InvalidArgument);
    const std::int64_t ri = rng.randint(-10, -5);
    EXPECT_TRUE(ri >= -10 && ri < -5);

    EXPECT_SAD_ERROR(rng.choice(std::span<const double>{}), sad::SadError::InvalidArgument);
    const double neg_probs[2] = {0.5, -0.1};
    const double nan_probs[2] = {0.5, qnan};
    const double zero_probs[2] = {0.0, 0.0};
    const double inf_probs[2] = {1e308, 1e308};
    const double valid_probs[3] = {0.0, 1.0, 0.0};
    EXPECT_SAD_ERROR(rng.choice(neg_probs), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(rng.choice(nan_probs), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(rng.choice(zero_probs), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(rng.choice(inf_probs), sad::SadError::InvalidArgument);
    EXPECT_EQ(rng.choice(valid_probs), 1ULL);

    const auto p0 = rng.permutation(0);
    EXPECT_TRUE(p0.empty());
    const auto p5 = rng.permutation(5);
    EXPECT_EQ(p5.size(), 5ULL);

    auto saved = rng.save_state();
    const std::uint64_t next_expected = rng.next_u64();
    rng.restore_state(saved);
    EXPECT_EQ(rng.next_u64(), next_expected);
    saved.has_spare = true;
    saved.spare = qnan;
    EXPECT_SAD_ERROR(rng.restore_state(saved), sad::SadError::SerializationCorrupt);

    // tag_name runtime evaluation
    const std::array<std::pair<sad::ReplayRng::Tag, const char*>, 8> kTags = {{
        {sad::ReplayRng::Tag::U64, "U64"},
        {sad::ReplayRng::Tag::Uniform, "Uniform"},
        {sad::ReplayRng::Tag::UniformRange, "UniformRange"},
        {sad::ReplayRng::Tag::Normal, "Normal"},
        {sad::ReplayRng::Tag::Gumbel, "Gumbel"},
        {sad::ReplayRng::Tag::Int64, "Int64"},
        {sad::ReplayRng::Tag::PermElem, "PermElem"},
        {static_cast<sad::ReplayRng::Tag>(99), "UnknownTag"},
    }};
    for (const auto& [tag, name] : kTags) {
        EXPECT_EQ(std::string_view(sad::ReplayRng::tag_name(tag)), std::string_view(name));
    }

    // ReplayRng in BOTH TaggedOrder and TypedQueues modes
    for (sad::ReplayRng::Mode mode :
         {sad::ReplayRng::Mode::TaggedOrder, sad::ReplayRng::Mode::TypedQueues}) {
        sad::ReplayRng rr(mode);
        rr.assert_exhausted();

        // Exhaustion checks
        EXPECT_SAD_ERROR(rr.next_u64(), sad::SadError::RngTapeExhausted);
        EXPECT_SAD_ERROR(rr.uniform(), sad::SadError::RngTapeExhausted);
        EXPECT_SAD_ERROR(rr.uniform(0.0, 1.0), sad::SadError::RngTapeExhausted);
        EXPECT_SAD_ERROR(rr.normal(), sad::SadError::RngTapeExhausted);
        EXPECT_SAD_ERROR(rr.gumbel(), sad::SadError::RngTapeExhausted);
        EXPECT_SAD_ERROR(rr.randint(5), sad::SadError::RngTapeExhausted);
        EXPECT_SAD_ERROR(rr.choice(valid_probs), sad::SadError::RngTapeExhausted);
        EXPECT_SAD_ERROR(rr.permutation(2), sad::SadError::RngTapeExhausted);

        // Invalid argument checks
        EXPECT_SAD_ERROR(rr.uniform(2.0, 1.0), sad::SadError::InvalidArgument);
        EXPECT_SAD_ERROR(rr.uniform(qnan, 1.0), sad::SadError::InvalidArgument);
        EXPECT_SAD_ERROR(rr.randint(0), sad::SadError::InvalidArgument);
        EXPECT_SAD_ERROR(rr.choice(std::span<const double>{}), sad::SadError::InvalidArgument);

        // Populate all draw types
        rr.push_u64(77ULL);
        const std::array<double, 2> unifs = {0.25, 0.5};
        rr.push_uniforms(unifs);
        rr.push_uniform_range(4.2);
        const std::array<double, 2> norms = {1.5, -0.5};
        rr.push_normals(norms);
        const std::array<double, 2> gumbs = {0.75, 0.25};
        rr.push_gumbels(gumbs);
        const std::array<std::int64_t, 2> ints = {2, 1};
        rr.push_ints(ints);
        const std::array<std::uint32_t, 3> perm = {2u, 0u, 1u};
        rr.push_perm(perm);
        rr.push_uniform(0.9);  // for choice via uniform

        EXPECT_TRUE(!rr.empty());
        EXPECT_SAD_ERROR(rr.assert_exhausted(), sad::SadError::RngTapeMismatch);

        EXPECT_EQ(rr.next_u64(), 77ULL);
        EXPECT_NEAR(rr.uniform(), 0.25, 1e-12);
        EXPECT_NEAR(rr.uniform(10.0, 20.0), 15.0, 1e-12);
        if (mode == sad::ReplayRng::Mode::TaggedOrder) {
            EXPECT_NEAR(rr.uniform(10.0, 20.0), 4.2, 1e-12);
        } else {
            EXPECT_NEAR(rr.uniform(10.0, 20.0), 10.0 + 4.2 * 10.0, 1e-12);
        }
        EXPECT_NEAR(rr.normal(), 1.5, 1e-12);
        EXPECT_NEAR(rr.normal(10.0, 2.0), 9.0, 1e-12);
        EXPECT_NEAR(rr.gumbel(), 0.75, 1e-12);
        EXPECT_NEAR(rr.gumbel(1.0, 4.0), 2.0, 1e-12);
        EXPECT_EQ(rr.randint(5), 2);
        EXPECT_EQ(rr.choice(valid_probs), 1ULL);
        const auto got_perm = rr.permutation(3);
        EXPECT_EQ(got_perm.size(), 3ULL);
        EXPECT_EQ(got_perm[0], 2u);
        const double p2[2] = {0.2, 0.8};
        EXPECT_EQ(rr.choice(p2), 1ULL);

        rr.assert_exhausted();

        // Out-of-range / choice errors
        rr.push_int(5);
        EXPECT_SAD_ERROR(rr.randint(3), sad::SadError::RngTapeMismatch);
        rr.push_int(-1);
        EXPECT_SAD_ERROR(rr.choice(p2), sad::SadError::RngTapeMismatch);
        const std::array<std::uint32_t, 1> bad_perm = {5u};
        rr.push_perm(bad_perm);
        EXPECT_SAD_ERROR(rr.permutation(2), sad::SadError::RngTapeMismatch);

        rr.push_uniform(0.5);
        EXPECT_SAD_ERROR(rr.choice(neg_probs), sad::SadError::InvalidArgument);
        rr.push_uniform(0.5);
        EXPECT_SAD_ERROR(rr.choice(zero_probs), sad::SadError::InvalidArgument);
    }

    // TaggedOrder cross-type mismatch errors
    {
        sad::ReplayRng rr(sad::ReplayRng::Mode::TaggedOrder);
        rr.push_u64(1ULL);
        EXPECT_SAD_ERROR(rr.uniform(), sad::SadError::RngTapeMismatch);
        rr.push_u64(1ULL);
        EXPECT_SAD_ERROR(rr.uniform(0.0, 1.0), sad::SadError::RngTapeMismatch);
        rr.push_u64(1ULL);
        EXPECT_SAD_ERROR(rr.choice(std::array<double, 2>{0.5, 0.5}), sad::SadError::RngTapeMismatch);
    }
}

// ============================================================================
// 4. SIMD Edge Tests
// ============================================================================

void test_simd_edges() {
    std::cout << "[EDGE] simd dispatch & edge sizes...\n";

    const std::array<std::pair<sad::SimdMode, const char*>, 7> kModes = {{
        {sad::SimdMode::Auto, "Auto"},
        {sad::SimdMode::Scalar, "Scalar"},
        {sad::SimdMode::Neon, "Neon"},
        {sad::SimdMode::Avx2, "Avx2"},
        {sad::SimdMode::Avx512, "Avx512"},
        {sad::SimdMode::Accelerate, "Accelerate"},
        {static_cast<sad::SimdMode>(99), "Unknown"},
    }};
    for (const auto& [m, name] : kModes) {
        EXPECT_EQ(std::string_view(sad::simd_mode_name(m)), std::string_view(name));
        (void)sad::is_simd_mode_supported(m);
    }

#if defined(__aarch64__)
    EXPECT_SAD_ERROR(sad::set_simd_mode(sad::SimdMode::Avx2), sad::SadError::BackendUnavailable);
    EXPECT_SAD_ERROR(sad::set_simd_mode(sad::SimdMode::Avx512), sad::SadError::BackendUnavailable);
#endif

    std::vector<sad::SimdMode> modes;
    for (sad::SimdMode m : {sad::SimdMode::Auto, sad::SimdMode::Scalar,
                            sad::SimdMode::Neon, sad::SimdMode::Accelerate}) {
        if (sad::is_simd_mode_supported(m)) {
            modes.push_back(m);
        }
    }

    const std::size_t max_n = 520;
    std::vector<double> a(max_n), b(max_n);
    for (std::size_t i = 0; i < max_n; ++i) {
        a[i] = 0.25 * static_cast<double>((i % 13) + 1);
        b[i] = -0.5 * static_cast<double>((i % 7) + 1);
    }

    for (sad::SimdMode m : modes) {
        sad::ScopedSimdMode scoped(m);
        (void)sad::active_simd_mode();

        // n == 0 early returns
        EXPECT_EQ(sad::dot_f64(a.data(), b.data(), 0), 0.0);
        EXPECT_EQ(sad::l2_sq_f64(a.data(), b.data(), 0), 0.0);

        for (std::size_t n : {std::size_t{1}, std::size_t{3}, std::size_t{9}, std::size_t{520}}) {
            const double d = sad::dot_f64(a.data(), b.data(), n);
            const double l = sad::l2_sq_f64(a.data(), b.data(), n);
            EXPECT_TRUE(std::isfinite(d) && std::isfinite(l));
        }

        double y[64] = {};
        sad::matvec_f64(a.data(), b.data(), y, 0, 4);
        sad::matvec_f64(a.data(), b.data(), y, 4, 0);
        EXPECT_EQ(y[0], 0.0);
        sad::matvec_f64(a.data(), b.data(), y, 5, 3);
        EXPECT_TRUE(std::isfinite(y[4]));

        sad::matmul_nt_f64(a.data(), b.data(), y, 0, 3, 2);
        sad::matmul_nt_f64(a.data(), b.data(), y, 3, 0, 2);
        sad::matmul_nt_f64(a.data(), b.data(), y, 2, 3, 0);
        EXPECT_EQ(y[0], 0.0);
        sad::matmul_nt_f64(a.data(), b.data(), y, 5, 5, 3);
        EXPECT_TRUE(std::isfinite(y[24]));

        std::uint32_t counts[16] = {};
        sad::batch_cdist_count_le_f64(a.data(), 4, b.data(), 0, 2, 1.0, counts);
        sad::batch_cdist_count_le_f64(a.data(), 0, b.data(), 4, 2, 1.0, counts);
        EXPECT_EQ(counts[0], 0u);
        sad::batch_cdist_count_le_f64(a.data(), 4, b.data(), 4, 3, 100.0, counts);
    }

    // Exercise Accelerate threshold & exact boundary/non-finite fallback in Auto & Accelerate
    {
        sad::ScopedSimdMode auto_mode(sad::SimdMode::Auto);
        const std::size_t rows = 64, cols = 64;
        std::vector<double> mat(rows * cols, 1.0), vec(cols, 0.5), out(rows, 0.0);
        sad::matvec_f64(mat.data(), vec.data(), out.data(), rows, cols);
        EXPECT_NEAR(out[0], 32.0, 1e-12);

        std::vector<double> X(16 * 32, 1.0), W(16 * 32, 0.5), Y(16 * 16, 0.0);
        sad::matmul_nt_f64(X.data(), W.data(), Y.data(), 16, 16, 32);
        EXPECT_NEAR(Y[0], 16.0, 1e-12);

        // batch_cdist_count_le_f64 Auto->Accelerate threshold (B>=8, W>=16, B*W*D >= 16384)
        // plus exact boundary (dist_sq == radius_sq) & overflow fallback (1e200^2 -> Inf).
        std::vector<double> win(32 * 64, 0.0);
        std::vector<double> qry(16 * 64, 0.0);
        qry[0] = 1.0;          // dist_sq == 1.0 (on boundary tol)
        win[1 * 64] = 1e200;   // ||w||^2 overflows to Inf -> triggers !isfinite(dsq) fallback
        qry[1 * 64] = 1e200;
        std::vector<std::uint32_t> cnts(16, 0u);
        sad::batch_cdist_count_le_f64(win.data(), 32, qry.data(), 16, 64, 1.0, cnts.data());
        EXPECT_TRUE(cnts[0] >= 1u);
        EXPECT_TRUE(cnts[1] >= 1u);
    }
}

// ============================================================================
// 5. Serialization & Tree Acyclicity Edge Tests
// ============================================================================

void test_serialization_edges() {
    std::cout << "[EDGE] serialization & tree validator...\n";

    std::vector<std::uint8_t> raw_bytes = {1u, 2u, 3u};
    auto blob = build_snapshot(2u, [&](sad::SnapshotWriter& w) {
        EXPECT_EQ(w.payload_size(), 0ULL);
        w.write_bytes(raw_bytes);
        w.write_string("hello");
        w.write_bool(true);
        w.write_f32(1.5f);
        w.write_f64(2.5);
        w.write_u8(9u);
    });

    // Header corruption tests
    EXPECT_SAD_ERROR(sad::SnapshotReader(std::span<const std::uint8_t>(blob.data(), 10), 2, 2),
                     sad::SadError::SerializationCorrupt);
    {
        auto bad_magic = blob;
        bad_magic[0] = 'X';
        EXPECT_SAD_ERROR(sad::SnapshotReader(bad_magic, 2, 2), sad::SadError::SerializationCorrupt);
    }
    EXPECT_SAD_ERROR(sad::SnapshotReader(blob, 3, 4), sad::SadError::SerializationVersionMismatch);
    EXPECT_SAD_ERROR(sad::SnapshotReader(blob, 1, 1), sad::SadError::SerializationVersionMismatch);
    {
        auto bad_len = blob;
        bad_len[8] ^= 0x01u;
        EXPECT_SAD_ERROR(sad::SnapshotReader(bad_len, 2, 2), sad::SadError::SerializationCorrupt);
    }
    {
        auto bad_cksum = blob;
        bad_cksum.back() ^= 0xFFu;
        EXPECT_SAD_ERROR(sad::SnapshotReader(bad_cksum, 2, 2), sad::SadError::SerializationCorrupt);
    }

    // Valid read + verify_exhausted
    {
        sad::SnapshotReader r(blob, 1, 3);
        EXPECT_EQ(r.schema_version(), 2u);
        const auto vec = r.read_vector<std::uint8_t>(16);
        EXPECT_EQ(vec.size(), 3ULL);
        EXPECT_SAD_ERROR(r.verify_exhausted(), sad::SadError::SerializationCorrupt);
        EXPECT_EQ(r.read_string(16), "hello");
        EXPECT_TRUE(r.read_bool());
        EXPECT_NEAR(r.read_f32_finite(), 1.5, 1e-6);
        EXPECT_NEAR(r.read_f64_finite(), 2.5, 1e-12);
        EXPECT_EQ(r.read_u8(), 9u);
        r.verify_exhausted();
        EXPECT_SAD_ERROR(r.read_u8(), sad::SadError::SerializationCorrupt);
    }

    // Payload-level corruption tests
    auto bad_bool_blob = build_snapshot(1u, [](sad::SnapshotWriter& w) { w.write_u8(2u); });
    {
        sad::SnapshotReader r(bad_bool_blob, 1, 1);
        EXPECT_SAD_ERROR(r.read_bool(), sad::SadError::SerializationCorrupt);
    }

    auto bad_f32_blob = build_snapshot(1u, [](sad::SnapshotWriter& w) {
        w.write_f32(std::numeric_limits<float>::quiet_NaN());
    });
    {
        sad::SnapshotReader r(bad_f32_blob, 1, 1);
        EXPECT_SAD_ERROR(r.read_f32_finite(), sad::SadError::SerializationCorrupt);
    }

    auto bad_str_blob = build_snapshot(1u, [](sad::SnapshotWriter& w) { w.write_string("abcdef"); });
    {
        sad::SnapshotReader r(bad_str_blob, 1, 1);
        EXPECT_SAD_ERROR(r.read_string(3), sad::SadError::SerializationCorrupt);
    }

    auto bad_vec_blob = build_snapshot(1u, [](sad::SnapshotWriter& w) {
        w.write_u64(std::numeric_limits<std::uint64_t>::max());
    });
    {
        sad::SnapshotReader r(bad_vec_blob, 1, 1);
        EXPECT_SAD_ERROR(r.read_vector<double>(10), sad::SadError::SerializationCorrupt);
    }
    {
        sad::SnapshotReader r(bad_vec_blob, 1, 1);
        EXPECT_SAD_ERROR(r.read_vector<double>(std::numeric_limits<std::size_t>::max()),
                         sad::SadError::Overflow);
    }

    // Binary tree validator edge cases
    const std::uint32_t kInv = sad::kInvalidIndex;
    EXPECT_SAD_ERROR(
        sad::validate_binary_tree_acyclic(std::array<std::uint32_t, 2>{kInv, kInv},
                                          std::array<std::uint32_t, 1>{kInv}, 0),
        sad::SadError::SerializationCorrupt);
    EXPECT_SAD_ERROR(
        sad::validate_binary_tree_acyclic(std::array<std::uint32_t, 1>{kInv},
                                          std::array<std::uint32_t, 1>{kInv}, 0, sad::kMaxTreeDepth + 1),
        sad::SadError::TreeDepthExceeded);
    EXPECT_EQ(
        sad::validate_binary_tree_acyclic(std::array<std::uint32_t, 1>{kInv},
                                          std::array<std::uint32_t, 1>{kInv}, kInv),
        0ULL);
    EXPECT_SAD_ERROR(
        sad::validate_binary_tree_acyclic(std::array<std::uint32_t, 1>{kInv},
                                          std::array<std::uint32_t, 1>{kInv}, 5),
        sad::SadError::SerializationCorrupt);
    EXPECT_SAD_ERROR(
        sad::validate_binary_tree_acyclic(std::array<std::uint32_t, 1>{9u},
                                          std::array<std::uint32_t, 1>{kInv}, 0),
        sad::SadError::SerializationCorrupt);
    // Cycle: 0 -> 1 -> 0
    EXPECT_SAD_ERROR(
        sad::validate_binary_tree_acyclic(std::array<std::uint32_t, 2>{1u, 0u},
                                          std::array<std::uint32_t, 2>{kInv, kInv}, 0),
        sad::SadError::CycleDetected);
    // Shared child DAG: 0 -> (1, 2), 1 -> (3, X), 2 -> (3, X)
    EXPECT_SAD_ERROR(
        sad::validate_binary_tree_acyclic(std::array<std::uint32_t, 4>{1u, 3u, 3u, kInv},
                                          std::array<std::uint32_t, 4>{2u, kInv, kInv, kInv}, 0),
        sad::SadError::CycleDetected);
    // Depth > max_depth
    EXPECT_SAD_ERROR(
        sad::validate_binary_tree_acyclic(std::array<std::uint32_t, 3>{1u, 2u, kInv},
                                          std::array<std::uint32_t, 3>{kInv, kInv, kInv}, 0, 1),
        sad::SadError::TreeDepthExceeded);
}

// ============================================================================
// 6. Concurrency Edge Tests
// ============================================================================

void test_concurrency_edges() {
    std::cout << "[EDGE] concurrency & ThreadPool...\n";

    EXPECT_TRUE(sad::ThreadPool::default_thread_count() >= 1ULL);

    sad::BusyFlag busy;
    EXPECT_TRUE(!busy.is_busy());
    {
        sad::BusyGuard g1(busy);
        EXPECT_TRUE(busy.is_busy());
        EXPECT_SAD_ERROR(sad::BusyGuard(busy), sad::SadError::ConcurrentAccess);
    }
    EXPECT_TRUE(!busy.is_busy());

    sad::ThreadPool pool(2);
    EXPECT_EQ(pool.num_threads(), 2ULL);

    // end <= begin
    std::atomic<int> count{0};
    pool.parallel_for(5, 5, 1, [&](std::size_t) { count.fetch_add(1); });
    pool.parallel_for(10, 5, 1, [&](std::size_t) { count.fetch_add(1); });
    EXPECT_EQ(count.load(), 0);

    // Nested parallel_for
    pool.parallel_for(0, 8, 1, [&](std::size_t) {
        pool.parallel_for(0, 4, 1, [&](std::size_t) { count.fetch_add(1); });
    });
    EXPECT_EQ(count.load(), 32);

    // Exception propagation in parallel_for
    bool threw = false;
    try {
        pool.parallel_for(0, 16, 1, [](std::size_t i) {
            if (i == 7) {
                throw std::runtime_error("worker error");
            }
        });
    } catch (const std::runtime_error&) {
        threw = true;
    }
    EXPECT_TRUE(threw);

    // Single-thread pool inline path + submit
    sad::ThreadPool single(1);
    auto fut = single.submit([](int x, int y) { return x + y; }, 19, 23);
    EXPECT_EQ(fut.get(), 42);
    int sum = 0;
    single.parallel_for(0, 5, 1, [&](std::size_t i) { sum += static_cast<int>(i); });
    EXPECT_EQ(sum, 10);
}

// ============================================================================
// 7. Models Edge & Corrupt-Snapshot Tests
// ============================================================================

void test_pewma_edges() {
    std::cout << "[EDGE] PEWMA...\n";
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();

    EXPECT_SAD_ERROR(sad::models::PEWMA(-0.1, 1.0, 14), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::PEWMA(1.1, 1.0, 14), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::PEWMA(qnan, 1.0, 14), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::PEWMA(0.9, -0.1, 14), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::PEWMA(0.9, 1.1, 14), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::PEWMA(0.9, pinf, 14), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::PEWMA(0.9, 1.0, 0), sad::SadError::InvalidArgument);

    sad::models::PEWMA model(0.9, 0.5, 3);
    EXPECT_EQ(model.alpha(), 0.9);
    EXPECT_EQ(model.beta(), 0.5);
    EXPECT_EQ(model.training_period(), 3ULL);
    EXPECT_EQ(model.count(), 0ULL);

    // Score before fit + constant stream (zero variance)
    EXPECT_EQ(model.score_partial(1.0), 0.0);
    const std::array<double, 1> one = {5.0};
    const std::array<double, 2> two = {5.0, 6.0};
    const std::array<double, 1> nan1 = {qnan};
    EXPECT_EQ(model.score_partial(one), 0.0);
    EXPECT_EQ(model.fit_score_partial(one), 0.0);
    model.fit_partial(5.0);
    EXPECT_EQ(model.score_partial(5.0), 0.0);
    EXPECT_TRUE(std::isfinite(model.s1()) && std::isfinite(model.s2()));

    EXPECT_SAD_ERROR(model.fit_partial(qnan), sad::SadError::NonFiniteInput);
    EXPECT_SAD_ERROR(model.score_partial(qnan), sad::SadError::NonFiniteInput);
    EXPECT_SAD_ERROR(model.fit_score_partial(qnan), sad::SadError::NonFiniteInput);
    EXPECT_SAD_ERROR(model.fit_partial(two), sad::SadError::DimensionMismatch);
    EXPECT_SAD_ERROR(model.score_partial(std::span<const double>{}), sad::SadError::DimensionMismatch);
    EXPECT_SAD_ERROR(model.fit_score_partial(nan1), sad::SadError::NonFiniteInput);

    double scores[2] = {};
    model.fit_score_batch(nullptr, 0, scores);
    model.score_batch(nullptr, 0, scores);
    EXPECT_SAD_ERROR(model.fit_score_batch(nullptr, 2, scores), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(model.score_batch(one.data(), 1, nullptr), sad::SadError::InvalidArgument);
    const double batch_in[2] = {5.0, 6.0};
    model.score_batch(batch_in, 2, scores);
    EXPECT_SAD_ERROR(model.score_batch(two.data(), 2, nullptr), sad::SadError::InvalidArgument);

    // Corrupt snapshots
    EXPECT_SAD_ERROR(
        model.load_snapshot(build_snapshot(1u, [](sad::SnapshotWriter& w) { w.write_u32(0x1111u); })),
        sad::SadError::SerializationCorrupt);
    EXPECT_SAD_ERROR(
        model.load_snapshot(build_snapshot(1u, [&](sad::SnapshotWriter& w) {
            w.write_u32(sad::models::PEWMA::kModelTag);
            w.write_f64(0.9);
            w.write_f64(0.5);
            w.write_u64(3);
            w.write_u64(1);
            w.write_f64(qnan);
            w.write_f64(1.0);
        })),
        sad::SadError::SerializationCorrupt);
}

void test_mad_edges() {
    std::cout << "[EDGE] MedianAbsoluteDeviation...\n";
    const double qnan = std::numeric_limits<double>::quiet_NaN();

    EXPECT_SAD_ERROR(sad::models::MedianAbsoluteDeviation(0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::MedianAbsoluteDeviation(5, true, qnan), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::MedianAbsoluteDeviation(1000, true, 1.4826, 64),
                     sad::SadError::OutOfMemory);

    // 1-element window + signed (absolute=false) + constant stream
    sad::models::MedianAbsoluteDeviation mad(1, false, 1.4826);
    EXPECT_EQ(mad.window_size(), 1ULL);
    EXPECT_EQ(mad.count(), 0ULL);
    EXPECT_TRUE(!mad.absolute());
    EXPECT_NEAR(mad.b(), 1.4826, 1e-12);
    EXPECT_EQ(mad.score_partial(10.0), 0.0);

    const std::array<double, 1> one = {10.0};
    const std::array<double, 2> two = {10.0, 20.0};
    EXPECT_EQ(mad.fit_score_partial(one), 0.0);
    mad.fit_partial(one);
    EXPECT_EQ(mad.score_partial(one), 0.0);
    EXPECT_TRUE(mad.score_partial(9.0) < 0.0);  // signed negative score

    EXPECT_SAD_ERROR(mad.fit_partial(qnan), sad::SadError::NonFiniteInput);
    EXPECT_SAD_ERROR(mad.score_partial(qnan), sad::SadError::NonFiniteInput);
    EXPECT_SAD_ERROR(mad.fit_score_partial(qnan), sad::SadError::NonFiniteInput);
    EXPECT_SAD_ERROR(mad.fit_partial(two), sad::SadError::DimensionMismatch);

    double scores[3] = {};
    mad.fit_score_batch(nullptr, 0, scores);
    mad.score_batch(nullptr, 0, scores);
    EXPECT_SAD_ERROR(mad.fit_score_batch(nullptr, 1, scores), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(mad.score_batch(nullptr, 1, scores), sad::SadError::InvalidArgument);
    const double vals[3] = {1.0, 2.0, 3.0};
    mad.fit_score_batch(vals, 3, scores);
    mad.score_batch(vals, 3, scores);

    // Corrupt snapshots
    EXPECT_SAD_ERROR(
        mad.load_snapshot(build_snapshot(1u, [](sad::SnapshotWriter& w) { w.write_u32(0x1111u); })),
        sad::SadError::SerializationCorrupt);
    EXPECT_SAD_ERROR(
        mad.load_snapshot(build_snapshot(1u, [](sad::SnapshotWriter& w) {
            w.write_u32(sad::models::MedianAbsoluteDeviation::kModelTag);
            w.write_u64(0);  // window_size == 0
            w.write_bool(true);
            w.write_f64(1.4826);
        })),
        sad::SadError::SerializationCorrupt);
}

void test_loda_edges() {
    std::cout << "[EDGE] LODA...\n";
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();

    EXPECT_SAD_ERROR(sad::models::LODA(0, 10, 16), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::LODA(10, 0, 16), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::LODA(10, 10, 0), sad::SadError::InvalidArgument);

    {
        sad::models::LODA loda(4, 5, 16, 42);
        sad::Pcg64Rng rng(1);
        EXPECT_SAD_ERROR(loda.init_with_rng(rng, 0), sad::SadError::InvalidArgument);
        EXPECT_SAD_ERROR(loda.set_projections_for_replay(nullptr, 5, 2), sad::SadError::InvalidArgument);
        double dummy[10] = {};
        EXPECT_SAD_ERROR(loda.set_projections_for_replay(dummy, 4, 2), sad::SadError::DimensionMismatch);
        EXPECT_SAD_ERROR(loda.set_projections_for_replay(dummy, 5, 0), sad::SadError::InvalidArgument);

        EXPECT_SAD_ERROR(loda.fit_partial(std::span<const double>{}), sad::SadError::InvalidArgument);
        EXPECT_SAD_ERROR(loda.score_partial(std::span<const double>{}), sad::SadError::InvalidArgument);
        EXPECT_SAD_ERROR(loda.fit_score_partial(std::span<const double>{}), sad::SadError::InvalidArgument);

        // d == 1 + explain before fit + constant stream + extreme values + Inf skip
        const std::array<double, 1> x0 = {1.0};
        std::array<double, 1> tstat = {0.0};
        loda.explain_partial(x0, tstat);
        EXPECT_TRUE(std::isnan(tstat[0]));  // n_without == 0 < 2 -> NaN
        EXPECT_EQ(loda.num_bins(), 4ULL);
        EXPECT_EQ(loda.num_random_cuts(), 5ULL);
        EXPECT_EQ(loda.window_size(), 16ULL);
        EXPECT_EQ(loda.num_features(), 1ULL);
        EXPECT_TRUE(loda.is_initialized());
        EXPECT_EQ(loda.active_idx(), 0ULL);
        EXPECT_EQ(loda.points_in_active(), 0ULL);
        EXPECT_EQ(loda.projections().size(), 5ULL);

        // Inf input skipped in fit_partial
        loda.fit_partial(std::array<double, 1>{pinf});
        EXPECT_EQ(loda.points_in_active(), 0ULL);

        // Constant points (p == seen), then jump, then extreme 1e200 & -1e200
        loda.fit_partial(x0);
        loda.fit_partial(x0);
        loda.fit_partial(std::array<double, 1>{2.0});
        loda.fit_partial(std::array<double, 1>{1e200});
        loda.fit_partial(std::array<double, 1>{-1e200});
        EXPECT_TRUE(std::isfinite(loda.score_partial(x0)));

        // Dimension mismatch checks
        const std::array<double, 2> x2 = {1.0, 2.0};
        std::array<double, 2> tstat2 = {};
        EXPECT_SAD_ERROR(loda.fit_partial(x2), sad::SadError::DimensionMismatch);
        EXPECT_SAD_ERROR(loda.score_explain_partial(x0, tstat2), sad::SadError::DimensionMismatch);
        EXPECT_SAD_ERROR(loda.score_explain_partial(std::span<const double>{}, tstat),
                         sad::SadError::InvalidArgument);

        double scores[2] = {};
        loda.fit_score_batch(nullptr, 0, 1, scores);
        loda.score_batch(nullptr, 0, 1, scores);
        EXPECT_SAD_ERROR(loda.fit_score_batch(nullptr, 1, 1, scores), sad::SadError::InvalidArgument);
        EXPECT_SAD_ERROR(loda.score_batch(nullptr, 1, 1, scores), sad::SadError::InvalidArgument);
        EXPECT_SAD_ERROR(loda.fit_score_batch(x0.data(), 1, 0, scores), sad::SadError::InvalidArgument);
        EXPECT_SAD_ERROR(loda.score_batch(x0.data(), 1, 0, scores), sad::SadError::InvalidArgument);
        EXPECT_SAD_ERROR(loda.fit_score_batch(x0.data(), std::numeric_limits<std::size_t>::max(), 2, scores),
                         sad::SadError::Overflow);
        EXPECT_SAD_ERROR(loda.score_batch(x0.data(), std::numeric_limits<std::size_t>::max(), 2, scores),
                         sad::SadError::Overflow);
        EXPECT_SAD_ERROR(loda.score_batch(&qnan, 1, 1, scores), sad::SadError::NonFiniteInput);

        // Metal fallback path when a single row exceeds 256 KiB ScratchArena capacity
        sad::models::LODA tight_loda(4, 16, 16, 0, true);
        std::vector<double> big_row(70000, 1.0);
        double out_sc = 0.0;
        tight_loda.score_batch(big_row.data(), 1, 70000, &out_sc, true);
        EXPECT_TRUE(std::isfinite(out_sc));
    }

    // Allocation overflow / OOM
    {
        sad::models::LODA small_mem(10, 100, 16, 0, false, 1024);
        std::vector<double> big_x(200, 1.0);
        EXPECT_SAD_ERROR(small_mem.fit_partial(big_x), sad::SadError::OutOfMemory);
    }

    // Corrupt LODA snapshots
    sad::models::LODA loda_snap(4, 4, 8);
    EXPECT_SAD_ERROR(
        loda_snap.load_snapshot(build_snapshot(1u, [](sad::SnapshotWriter& w) { w.write_u32(0x1111u); })),
        sad::SadError::SerializationCorrupt);
    auto write_loda_hdr = [](sad::SnapshotWriter& w, std::uint64_t nb, std::uint64_t nc,
                             std::uint64_t ws, bool init, std::uint64_t nf,
                             std::uint64_t act, std::uint64_t pia,
                             std::int64_t ns0, std::int64_t ns1) {
        w.write_u32(sad::models::LODA::kModelTag);
        w.write_u64(nb);
        w.write_u64(nc);
        w.write_u64(ws);
        w.write_u64(0);
        w.write_bool(false);
        w.write_bool(init);
        w.write_u64(nf);
        w.write_u64(act);
        w.write_u64(pia);
        w.write_i64(ns0);
        w.write_i64(ns1);
    };
    EXPECT_SAD_ERROR(
        loda_snap.load_snapshot(build_snapshot(1u, [&](sad::SnapshotWriter& w) {
            write_loda_hdr(w, 0, 4, 8, false, 0, 0, 0, 0, 0);
        })),
        sad::SadError::SerializationCorrupt);
    EXPECT_SAD_ERROR(
        loda_snap.load_snapshot(build_snapshot(1u, [&](sad::SnapshotWriter& w) {
            write_loda_hdr(w, 4, 4, 8, false, 0, 2, 0, 0, 0);
        })),
        sad::SadError::SerializationCorrupt);
    EXPECT_SAD_ERROR(
        loda_snap.load_snapshot(build_snapshot(1u, [&](sad::SnapshotWriter& w) {
            write_loda_hdr(w, 4, 4, 8, false, 0, 0, 0, -1, 0);
        })),
        sad::SadError::SerializationCorrupt);
    EXPECT_SAD_ERROR(
        loda_snap.load_snapshot(build_snapshot(1u, [&](sad::SnapshotWriter& w) {
            write_loda_hdr(w, 4, 4, 8, true, 0, 0, 0, 0, 0);
        })),
        sad::SadError::SerializationCorrupt);
    EXPECT_SAD_ERROR(
        loda_snap.load_snapshot(build_snapshot(1u, [&](sad::SnapshotWriter& w) {
            write_loda_hdr(w, 4, 4, 8, false, 2, 0, 0, 0, 0);
        })),
        sad::SadError::SerializationCorrupt);
    EXPECT_SAD_ERROR(
        loda_snap.load_snapshot(build_snapshot(1u, [&](sad::SnapshotWriter& w) {
            write_loda_hdr(w, 2, 2, 4, true, 1, 0, 0, 0, 0);
            w.write_vector(std::vector<double>{1.0});  // expected 2, got 1
        })),
        sad::SadError::SerializationCorrupt);
    EXPECT_SAD_ERROR(
        loda_snap.load_snapshot(build_snapshot(1u, [&](sad::SnapshotWriter& w) {
            write_loda_hdr(w, 2, 2, 4, true, 1, 0, 0, 0, 0);
            w.write_vector(std::vector<double>{1.0, 1.0});
            w.write_vector(std::vector<double>{-1.0, 0.0, 0.0, 0.0});  // negative hist count
            w.write_vector(std::vector<double>{0.0, 0.0});
            w.write_vector(std::vector<double>{1.0, 1.0});
        })),
        sad::SadError::SerializationCorrupt);
    EXPECT_SAD_ERROR(
        loda_snap.load_snapshot(build_snapshot(1u, [&](sad::SnapshotWriter& w) {
            write_loda_hdr(w, 2, 2, 4, true, 1, 0, 0, 0, 0);
            w.write_vector(std::vector<double>{1.0, 1.0});
            w.write_vector(std::vector<double>{0.0, 0.0, 0.0, 0.0});
            w.write_vector(std::vector<double>{0.0, 0.0});
            w.write_vector(std::vector<double>{-1.0, 1.0});  // negative width
        })),
        sad::SadError::SerializationCorrupt);
}

void test_hst_edges() {
    std::cout << "[EDGE] HalfSpaceTrees...\n";
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const std::array<double, 2> mins = {0.0, 0.0};
    const std::array<double, 2> maxes = {1.0, 1.0};

    EXPECT_SAD_ERROR(sad::models::HalfSpaceTrees(mins, maxes, 0, 5, 3), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::HalfSpaceTrees(mins, maxes, 10, 0, 3), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::HalfSpaceTrees(mins, maxes, 10, 5, 0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::HalfSpaceTrees(mins, maxes, 10, 5, sad::kMaxTreeDepth + 1),
                     sad::SadError::TreeDepthExceeded);
    EXPECT_SAD_ERROR(sad::models::HalfSpaceTrees(std::span<const double>{}, std::span<const double>{}),
                     sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::HalfSpaceTrees(mins, std::array<double, 1>{1.0}),
                     sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::HalfSpaceTrees(std::array<double, 1>{qnan}, std::array<double, 1>{1.0}),
                     sad::SadError::NonFiniteInput);
    EXPECT_SAD_ERROR(sad::models::HalfSpaceTrees(std::array<double, 1>{2.0}, std::array<double, 1>{1.0}),
                     sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::HalfSpaceTrees(mins, maxes, 10, 25, 10, true, 0, 64),
                     sad::SadError::OutOfMemory);

    // random_work_space = false + d=1 + constant bounds + explain before fit
    sad::models::HalfSpaceTrees hst1(std::array<double, 1>{0.0}, std::array<double, 1>{0.0},
                                     4, 64, 3, false, 7);
    EXPECT_EQ(hst1.window_size(), 4ULL);
    EXPECT_EQ(hst1.num_trees(), 64ULL);
    EXPECT_EQ(hst1.max_depth(), 3ULL);
    EXPECT_EQ(hst1.num_dimensions(), 1ULL);
    EXPECT_EQ(hst1.num_splits_per_tree(), 7ULL);
    EXPECT_EQ(hst1.num_nodes_per_tree(), 15ULL);
    EXPECT_EQ(hst1.step(), 0ULL);
    EXPECT_TRUE(hst1.is_first_window());
    EXPECT_EQ(hst1.split_atts().size(), 64ULL * 7ULL);
    EXPECT_EQ(hst1.split_values().size(), 64ULL * 7ULL);

    // Explain before fit
    const std::array<double, 1> pt1 = {0.0};
    std::array<double, 1> imp1 = {99.0};
    hst1.explain_partial(pt1, imp1);
    EXPECT_EQ(imp1[0], 0.0);
    (void)hst1.score_explain_partial(pt1, imp1);
    EXPECT_EQ(imp1[0], 0.0);

    // set_tree_params_for_replay invalid args
    EXPECT_SAD_ERROR(
        hst1.set_tree_params_for_replay(std::array<std::uint32_t, 1>{0u}, std::array<double, 1>{0.0}),
        sad::SadError::DimensionMismatch);
    std::vector<std::uint32_t> bad_atts(64 * 7, 5u);
    std::vector<double> good_vals(64 * 7, 0.0);
    EXPECT_SAD_ERROR(hst1.set_tree_params_for_replay(bad_atts, good_vals),
                     sad::SadError::InvalidArgument);

    // Parallel score_batch with n < 16 && num_trees >= 64 (covers parallel_trees path)
    sad::ThreadPool pool(2);
    double batch_pts[4] = {0.0, 0.1, -0.1, 0.0};
    double batch_out[4] = {};
    hst1.fit_score_batch(batch_pts, 4, 1, batch_out, &pool);
    hst1.score_batch(batch_pts, 4, 1, batch_out, &pool);
    EXPECT_TRUE(!hst1.is_first_window());  // window_size=4 flipped!

    // Explain after window flip
    hst1.explain_partial(pt1, imp1);
    EXPECT_NEAR(imp1[0], 1.0, 1e-12);
    EXPECT_TRUE(std::isfinite(hst1.score_explain_partial(pt1, imp1)));

    // Guards on batch & explain
    std::array<double, 2> imp2 = {};
    EXPECT_SAD_ERROR(hst1.explain_partial(pt1, imp2), sad::SadError::DimensionMismatch);
    EXPECT_SAD_ERROR(hst1.score_explain_partial(pt1, imp2), sad::SadError::DimensionMismatch);
    EXPECT_SAD_ERROR(hst1.fit_partial(std::array<double, 2>{0.0, 0.0}), sad::SadError::DimensionMismatch);
    hst1.fit_score_batch(nullptr, 0, 1, batch_out);
    hst1.score_batch(nullptr, 0, 1, batch_out);
    EXPECT_SAD_ERROR(hst1.fit_score_batch(nullptr, 1, 1, batch_out), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(hst1.score_batch(nullptr, 1, 1, batch_out), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(hst1.fit_score_batch(batch_pts, 1, 2, batch_out), sad::SadError::DimensionMismatch);
    EXPECT_SAD_ERROR(hst1.score_batch(batch_pts, 1, 2, batch_out), sad::SadError::DimensionMismatch);
    sad::models::HalfSpaceTrees hst2(mins, maxes, 4, 2, 2);
    EXPECT_SAD_ERROR(hst2.fit_score_batch(batch_pts, std::numeric_limits<std::size_t>::max(), 2, batch_out),
                     sad::SadError::Overflow);
    EXPECT_SAD_ERROR(hst2.score_batch(batch_pts, std::numeric_limits<std::size_t>::max(), 2, batch_out),
                     sad::SadError::Overflow);

    // Corrupt HST snapshots
    EXPECT_SAD_ERROR(
        hst1.load_snapshot(build_snapshot(1u, [](sad::SnapshotWriter& w) { w.write_u32(0x1111u); })),
        sad::SadError::SerializationCorrupt);
    EXPECT_SAD_ERROR(
        hst1.load_snapshot(build_snapshot(1u, [](sad::SnapshotWriter& w) {
            w.write_u32(sad::models::HalfSpaceTrees::kModelTag);
            w.write_u64(4);
            w.write_u64(2);
            w.write_u64(sad::kMaxTreeDepth + 1);
            w.write_bool(true);
            w.write_u64(0);
            w.write_bool(true);
            w.write_u64(0);
        })),
        sad::SadError::TreeDepthExceeded);
    EXPECT_SAD_ERROR(
        hst1.load_snapshot(build_snapshot(1u, [](sad::SnapshotWriter& w) {
            w.write_u32(sad::models::HalfSpaceTrees::kModelTag);
            w.write_u64(0);
            w.write_u64(2);
            w.write_u64(2);
            w.write_bool(true);
            w.write_u64(0);
            w.write_bool(true);
            w.write_u64(0);
        })),
        sad::SadError::SerializationCorrupt);
    EXPECT_SAD_ERROR(
        hst1.load_snapshot(build_snapshot(1u, [](sad::SnapshotWriter& w) {
            w.write_u32(sad::models::HalfSpaceTrees::kModelTag);
            w.write_u64(4);
            w.write_u64(1);
            w.write_u64(1);
            w.write_bool(true);
            w.write_u64(0);
            w.write_bool(true);
            w.write_u64(0);
            w.write_vector(std::vector<double>{0.0});
            w.write_vector(std::vector<double>{1.0});
            w.write_vector(std::vector<std::uint32_t>{5u});  // OOB split_att
            w.write_vector(std::vector<double>{0.5});
            w.write_vector(std::vector<std::uint32_t>{0u, 0u, 0u});
            w.write_vector(std::vector<std::uint32_t>{0u, 0u, 0u});
        })),
        sad::SadError::SerializationCorrupt);
}

void test_exact_storm_edges() {
    std::cout << "[EDGE] ExactStorm...\n";
    const double qnan = std::numeric_limits<double>::quiet_NaN();

    EXPECT_SAD_ERROR(sad::models::ExactStorm(0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::ExactStorm(10, -1.0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::ExactStorm(10, qnan), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::ExactStorm(10, 1.0, 0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::ExactStorm(10, 1.0, 4, -0.1), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::ExactStorm(10, 1.0, 4, 1.1), sad::SadError::InvalidArgument);

    // OOM on ring & calibrator
    {
        sad::models::ExactStorm es_oom(1000, 1.0, 4, 0.05, 0, 256);
        EXPECT_SAD_ERROR(es_oom.fit_partial(std::array<double, 1>{1.0}), sad::SadError::OutOfMemory);
    }
    {
        sad::models::ExactStorm es_cal_oom(4, std::nullopt, 1000, 0.05, 0, 512);
        EXPECT_SAD_ERROR(es_cal_oom.fit_partial(std::array<double, 1>{1.0}), sad::SadError::OutOfMemory);
    }

    // Score before fit & single-element calibration (no radius yet)
    sad::models::ExactStorm es(3, std::nullopt, 4, 0.05, 1);
    EXPECT_EQ(es.window_size(), 3ULL);
    EXPECT_EQ(es.count(), 0ULL);
    EXPECT_EQ(es.num_features(), 0ULL);
    EXPECT_TRUE(!es.radius().has_value());
    EXPECT_EQ(es.max_neighbors_cap(), 1ULL);

    double batch_out[2] = {};
    const std::array<double, 1> x1 = {2.0};
    EXPECT_EQ(es.score_partial(x1), 1.0);
    es.score_batch(x1.data(), 1, 1, batch_out);
    EXPECT_EQ(batch_out[0], 1.0);

    // Constant stream + window wrap-around + max_neighbors_cap + metal f32 path
    EXPECT_EQ(es.fit_score_partial(x1), 1.0);  // cal_count=1 -> still no radius
    EXPECT_TRUE(std::isfinite(es.fit_score_partial(x1)));
    EXPECT_TRUE(std::isfinite(es.fit_score_partial(x1)));
    EXPECT_TRUE(std::isfinite(es.fit_score_partial(x1)));  // wraps ring (window=3), finishes cal (cal=4)
    EXPECT_NEAR(es.score_partial(x1), 0.5, 1e-12);         // window_num=2, cap=1 -> 1 - 1/2
    es.score_batch(x1.data(), 1, 1, batch_out, true);
    EXPECT_NEAR(batch_out[0], 0.5, 1e-12);
    es.score_batch(x1.data(), 1, 1, batch_out, false);
    EXPECT_NEAR(batch_out[0], 0.5, 1e-12);

    // Huge max_radius -> r_sq overflows to Inf -> !use_sq sqrt fallback
    sad::models::ExactStorm es_big_r(3, 1e200, 4, 0.05, 1);
    es_big_r.fit_partial(x1);
    es_big_r.fit_partial(x1);
    es_big_r.fit_partial(x1);
    es_big_r.fit_partial(x1);
    EXPECT_NEAR(es_big_r.score_partial(x1), 0.5, 1e-12);

    // Input & batch guards
    const std::array<double, 2> x2 = {1.0, 2.0};
    EXPECT_SAD_ERROR(es.fit_partial(std::span<const double>{}), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(es.score_partial(std::span<const double>{}), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(es.fit_score_partial(std::span<const double>{}), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(es.fit_partial(x2), sad::SadError::DimensionMismatch);
    EXPECT_SAD_ERROR(es.score_partial(x2), sad::SadError::DimensionMismatch);
    EXPECT_SAD_ERROR(es.fit_score_partial(x2), sad::SadError::DimensionMismatch);

    es.fit_score_batch(nullptr, 0, 1, batch_out);
    es.score_batch(nullptr, 0, 1, batch_out);
    EXPECT_SAD_ERROR(es.fit_score_batch(nullptr, 1, 1, batch_out), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(es.score_batch(nullptr, 1, 1, batch_out), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(es.fit_score_batch(x1.data(), 1, 0, batch_out), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(es.score_batch(x1.data(), 1, 0, batch_out), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(es.fit_score_batch(x2.data(), 1, 2, batch_out), sad::SadError::DimensionMismatch);
    EXPECT_SAD_ERROR(es.score_batch(x2.data(), 1, 2, batch_out), sad::SadError::DimensionMismatch);
    sad::models::ExactStorm es_fresh(4);
    EXPECT_SAD_ERROR(es_fresh.fit_score_batch(x1.data(), std::numeric_limits<std::size_t>::max(), 2, batch_out),
                     sad::SadError::Overflow);
    EXPECT_SAD_ERROR(es_fresh.score_batch(x1.data(), std::numeric_limits<std::size_t>::max(), 2, batch_out),
                     sad::SadError::Overflow);

    // Corrupt ExactStorm snapshots
    EXPECT_SAD_ERROR(
        es.load_snapshot(build_snapshot(1u, [](sad::SnapshotWriter& w) { w.write_u32(0x1111u); })),
        sad::SadError::SerializationCorrupt);
    auto write_es_prefix = [](sad::SnapshotWriter& w, bool has_mr, double mr, bool has_r, double r,
                              std::uint64_t dim, std::uint64_t cnt, std::uint64_t next) {
        w.write_u32(sad::models::ExactStorm::kModelTag);
        w.write_u64(4);
        w.write_bool(has_mr);
        w.write_f64(mr);
        w.write_u64(4);
        w.write_f64(0.05);
        w.write_u64(0);
        w.write_bool(has_r);
        w.write_f64(r);
        w.write_u64(dim);
        w.write_u64(cnt);
        w.write_u64(next);
    };
    EXPECT_SAD_ERROR(
        es.load_snapshot(build_snapshot(1u, [&](sad::SnapshotWriter& w) {
            write_es_prefix(w, true, -1.0, false, 0.0, 0, 0, 0);
        })),
        sad::SadError::SerializationCorrupt);
    EXPECT_SAD_ERROR(
        es.load_snapshot(build_snapshot(1u, [&](sad::SnapshotWriter& w) {
            write_es_prefix(w, false, 0.0, true, -1.0, 0, 0, 0);
        })),
        sad::SadError::SerializationCorrupt);
    EXPECT_SAD_ERROR(
        es.load_snapshot(build_snapshot(1u, [&](sad::SnapshotWriter& w) {
            write_es_prefix(w, false, 0.0, false, 0.0, 1, 9, 0);
        })),
        sad::SadError::SerializationCorrupt);
    EXPECT_SAD_ERROR(
        es.load_snapshot(build_snapshot(1u, [&](sad::SnapshotWriter& w) {
            write_es_prefix(w, false, 0.0, false, 0.0, 0, 1, 0);
        })),
        sad::SadError::SerializationCorrupt);
    EXPECT_SAD_ERROR(
        es.load_snapshot(build_snapshot(1u, [&](sad::SnapshotWriter& w) {
            write_es_prefix(w, false, 0.0, false, 0.0, 1, 1, 0);
            w.write_vector(std::vector<double>{1.0});
            w.write_u64(9);  // cal_count > calibration_size
            w.write_bool(true);
        })),
        sad::SadError::SerializationCorrupt);
    EXPECT_SAD_ERROR(
        es.load_snapshot(build_snapshot(1u, [&](sad::SnapshotWriter& w) {
            write_es_prefix(w, false, 0.0, false, 0.0, 0, 0, 0);
            w.write_vector(std::vector<double>{});
            w.write_u64(1);
            w.write_bool(true);  // calibrating with d == 0
        })),
        sad::SadError::SerializationCorrupt);
}

void test_rrcf_edges() {
    std::cout << "[EDGE] RobustRandomCutForest...\n";
    const double qnan = std::numeric_limits<double>::quiet_NaN();

    EXPECT_SAD_ERROR(sad::models::RobustRandomCutForest(0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::RobustRandomCutForest(4, 0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::RobustRandomCutForest(4, 1, 0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::RobustRandomCutForest(4, 1, 8, qnan), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(sad::models::RobustRandomCutForest(100, 1, 256, 0.0, 0, 128),
                     sad::SadError::OutOfMemory);

    // Empty / warmup / d=1 / constant stream / duplicates + eviction (tree_size=1 & 3) / time_decay
    {
        sad::models::RobustRandomCutForest rrcf_s(3, 3, 1, 0.1, 42);
        EXPECT_EQ(rrcf_s.num_trees(), 3ULL);
        EXPECT_EQ(rrcf_s.shingle_size(), 3ULL);
        EXPECT_EQ(rrcf_s.tree_size(), 1ULL);
        EXPECT_NEAR(rrcf_s.time_decay(), 0.1, 1e-12);
        EXPECT_EQ(rrcf_s.index(), 0ULL);
        EXPECT_EQ(rrcf_s.live_nodes(), 0ULL);

        const std::array<double, 1> pt = {1.0};
        EXPECT_EQ(rrcf_s.score_partial(pt), 0.0);  // shingle_dim_ == 0
        rrcf_s.fit_partial(pt);                    // shingle_count = 1
        EXPECT_EQ(rrcf_s.score_partial(pt), 0.0);  // warmup
        rrcf_s.fit_partial(pt);                    // shingle_count = 2
        // Now shingle is ready: fit identical points (constant + duplicate + tree_size=1 root eviction)
        rrcf_s.fit_partial(pt);
        rrcf_s.fit_partial(pt);
        rrcf_s.fit_partial(std::array<double, 1>{2.0});
        EXPECT_TRUE(std::isfinite(rrcf_s.score_partial(std::array<double, 1>{3.0})));

        // Save/load snapshot with active shingle ring
        const auto snap = rrcf_s.save_snapshot();
        sad::models::RobustRandomCutForest rrcf_copy(1, 1, 1);
        rrcf_copy.load_snapshot(snap);
        EXPECT_NEAR(rrcf_copy.score_partial(std::array<double, 1>{3.0}),
                    rrcf_s.score_partial(std::array<double, 1>{3.0}), 1e-12);
    }

    // Input & batch guards
    {
        sad::models::RobustRandomCutForest rrcf(4, 1, 8, 0.0, 7);
        const std::array<double, 1> pt1 = {1.0};
        const std::array<double, 2> pt2 = {1.0, 2.0};
        rrcf.fit_partial(pt1);

        EXPECT_SAD_ERROR(rrcf.fit_partial(std::span<const double>{}), sad::SadError::InvalidArgument);
        EXPECT_SAD_ERROR(rrcf.score_partial(std::span<const double>{}), sad::SadError::InvalidArgument);
        EXPECT_SAD_ERROR(rrcf.fit_partial(pt2), sad::SadError::DimensionMismatch);
        EXPECT_SAD_ERROR(rrcf.score_partial(pt2), sad::SadError::DimensionMismatch);

        double scores[2] = {};
        rrcf.fit_score_batch(nullptr, 0, 1, scores);
        rrcf.score_batch(nullptr, 0, 1, scores);
        EXPECT_SAD_ERROR(rrcf.fit_score_batch(nullptr, 1, 1, scores), sad::SadError::InvalidArgument);
        EXPECT_SAD_ERROR(rrcf.score_batch(nullptr, 1, 1, scores), sad::SadError::InvalidArgument);
        EXPECT_SAD_ERROR(rrcf.fit_score_batch(pt1.data(), 1, 0, scores), sad::SadError::InvalidArgument);
        EXPECT_SAD_ERROR(rrcf.score_batch(pt1.data(), 1, 0, scores), sad::SadError::InvalidArgument);
        EXPECT_SAD_ERROR(rrcf.fit_score_batch(pt1.data(), std::numeric_limits<std::size_t>::max(), 2, scores),
                         sad::SadError::Overflow);
        EXPECT_SAD_ERROR(rrcf.score_batch(pt1.data(), std::numeric_limits<std::size_t>::max(), 2, scores),
                         sad::SadError::Overflow);
        EXPECT_SAD_ERROR(rrcf.fit_score_batch(pt2.data(), 1, 2, scores), sad::SadError::DimensionMismatch);
        EXPECT_SAD_ERROR(rrcf.score_batch(pt2.data(), 1, 2, scores), sad::SadError::DimensionMismatch);
    }

    // Corrupt RRCF snapshots covering structural validators
    sad::models::RobustRandomCutForest rrcf_target(1, 1, 4);
    EXPECT_SAD_ERROR(
        rrcf_target.load_snapshot(build_snapshot(1u, [](sad::SnapshotWriter& w) { w.write_u32(0x1111u); })),
        sad::SadError::SerializationCorrupt);

    auto write_rrcf_hdr = [](sad::SnapshotWriter& w, std::uint64_t nt, std::uint64_t ss,
                             std::uint64_t ts, std::uint64_t in_d, std::uint64_t sh_d,
                             std::uint64_t sh_c, std::uint64_t sh_h) {
        w.write_u32(sad::models::RobustRandomCutForest::kModelTag);
        w.write_u64(nt);
        w.write_u64(ss);
        w.write_u64(ts);
        w.write_f64(0.0);
        w.write_u64(0);
        w.write_u64(0);
        w.write_bool(false);
        w.write_u64(in_d);
        w.write_u64(sh_d);
        w.write_u64(sh_c);
        w.write_u64(sh_h);
    };

    EXPECT_SAD_ERROR(
        rrcf_target.load_snapshot(build_snapshot(1u, [&](sad::SnapshotWriter& w) {
            write_rrcf_hdr(w, 0, 1, 4, 1, 1, 0, 0);
        })),
        sad::SadError::SerializationCorrupt);
    EXPECT_SAD_ERROR(
        rrcf_target.load_snapshot(build_snapshot(1u, [&](sad::SnapshotWriter& w) {
            write_rrcf_hdr(w, 1, 2, 4, 1, 2, 5, 0);  // sh_cnt > ss - 1
        })),
        sad::SadError::SerializationCorrupt);
    EXPECT_SAD_ERROR(
        rrcf_target.load_snapshot(build_snapshot(1u, [&](sad::SnapshotWriter& w) {
            write_rrcf_hdr(w, 1, 2, 4, 1, 2, 0, 5);  // sh_head >= ss - 1
        })),
        sad::SadError::SerializationCorrupt);
    EXPECT_SAD_ERROR(
        rrcf_target.load_snapshot(build_snapshot(1u, [&](sad::SnapshotWriter& w) {
            write_rrcf_hdr(w, 1, 1, 4, 1, 3, 0, 0);  // sh_dim != ss * in_dim
        })),
        sad::SadError::SerializationCorrupt);

    // Helper for 1-tree RRCF structural corruption tests
    const std::uint32_t kInv = sad::kInvalidIndex;
    auto make_rrcf_struct_blob = [&](std::uint64_t nt,
                                     std::uint64_t n_nodes,
                                     std::vector<std::uint32_t> roots,
                                     std::vector<std::uint32_t> left,
                                     std::vector<std::uint32_t> right,
                                     std::vector<std::uint32_t> parent,
                                     std::vector<std::uint32_t> sibling,
                                     std::vector<std::int32_t> dim,
                                     std::vector<std::int32_t> count,
                                     std::vector<double> cut,
                                     std::vector<double> blo,
                                     std::vector<double> bhi,
                                     std::uint64_t hs = 0,
                                     std::uint32_t heap_leaf = 0) {
        return build_snapshot(1u, [&](sad::SnapshotWriter& w) {
            write_rrcf_hdr(w, nt, 1, 4, 1, 1, 0, 0);
            w.write_vector(std::vector<double>{});
            w.write_u64(1);
            w.write_u64(1);
            w.write_u64(1);
            w.write_u64(1);
            w.write_f64(0.0);
            w.write_bool(false);
            w.write_u64(n_nodes);
            w.write_vector(roots);
            w.write_vector(left);
            w.write_vector(right);
            w.write_vector(parent);
            w.write_vector(sibling);
            w.write_vector(dim);
            w.write_vector(count);
            w.write_vector(cut);
            w.write_vector(blo);
            w.write_vector(bhi);
            for (std::uint64_t t = 0; t < nt; ++t) {
                w.write_u64(t == 0 ? hs : 0);
                if (t == 0 && hs > 0) {
                    w.write_f64(0.5);
                    w.write_u64(0);
                    w.write_u32(heap_leaf);
                }
            }
        });
    };

    // Root with invalid parent
    EXPECT_SAD_ERROR(
        rrcf_target.load_snapshot(make_rrcf_struct_blob(
            1, 1, {0}, {kInv}, {kInv}, {0}, {kInv}, {-1}, {1}, {0.0}, {0.0}, {0.0})),
        sad::SadError::SerializationCorrupt);
    // Node shared across 2 trees -> CycleDetected
    EXPECT_SAD_ERROR(
        rrcf_target.load_snapshot(make_rrcf_struct_blob(
            2, 1, {0, 0}, {kInv}, {kInv}, {kInv}, {kInv}, {-1}, {1}, {0.0}, {0.0}, {0.0})),
        sad::SadError::CycleDetected);
    // Node with only one child
    EXPECT_SAD_ERROR(
        rrcf_target.load_snapshot(make_rrcf_struct_blob(
            1, 2, {0}, {1, kInv}, {kInv, kInv}, {kInv, 0}, {kInv, kInv},
            {0, -1}, {2, 1}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 1.0})),
        sad::SadError::SerializationCorrupt);
    // Internal node with OOB dim
    EXPECT_SAD_ERROR(
        rrcf_target.load_snapshot(make_rrcf_struct_blob(
            1, 3, {0}, {1, kInv, kInv}, {2, kInv, kInv}, {kInv, 0, 0}, {kInv, 2, 1},
            {9, -1, -1}, {2, 1, 1}, {0.5, 0.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 1.0})),
        sad::SadError::SerializationCorrupt);
    // Broken sibling link
    EXPECT_SAD_ERROR(
        rrcf_target.load_snapshot(make_rrcf_struct_blob(
            1, 3, {0}, {1, kInv, kInv}, {2, kInv, kInv}, {kInv, 0, 0}, {kInv, 1, 1},
            {0, -1, -1}, {2, 1, 1}, {0.5, 0.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 1.0})),
        sad::SadError::SerializationCorrupt);
    // Invalid internal count (count[0] != count[1] + count[2])
    EXPECT_SAD_ERROR(
        rrcf_target.load_snapshot(make_rrcf_struct_blob(
            1, 3, {0}, {1, kInv, kInv}, {2, kInv, kInv}, {kInv, 0, 0}, {kInv, 2, 1},
            {0, -1, -1}, {5, 1, 1}, {0.5, 0.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 1.0})),
        sad::SadError::SerializationCorrupt);
    // Invalid leaf metadata (dim != -1)
    EXPECT_SAD_ERROR(
        rrcf_target.load_snapshot(make_rrcf_struct_blob(
            1, 1, {0}, {kInv}, {kInv}, {kInv}, {kInv}, {0}, {1}, {0.0}, {0.0}, {0.0})),
        sad::SadError::SerializationCorrupt);
    // Inverted bounding box (b_lo > b_hi)
    EXPECT_SAD_ERROR(
        rrcf_target.load_snapshot(make_rrcf_struct_blob(
            1, 1, {0}, {kInv}, {kInv}, {kInv}, {kInv}, {-1}, {1}, {0.0}, {2.0}, {1.0})),
        sad::SadError::SerializationCorrupt);
    // Unreachable orphan node (n_nodes=2, only node 0 reachable)
    EXPECT_SAD_ERROR(
        rrcf_target.load_snapshot(make_rrcf_struct_blob(
            1, 2, {0, }, {kInv, kInv}, {kInv, kInv}, {kInv, kInv}, {kInv, kInv},
            {-1, -1}, {1, 1}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0})),
        sad::SadError::SerializationCorrupt);
    // Invalid heap leaf (points to internal node 0 instead of leaf)
    EXPECT_SAD_ERROR(
        rrcf_target.load_snapshot(make_rrcf_struct_blob(
            1, 3, {0}, {1, kInv, kInv}, {2, kInv, kInv}, {kInv, 0, 0}, {kInv, 2, 1},
            {0, -1, -1}, {2, 1, 1}, {0.5, 0.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 1.0}, 1, 0)),
        sad::SadError::SerializationCorrupt);
}

}  // namespace

int main() {
    test_config_edges();
    test_allocators_and_core_edges();
    test_rng_edges();
    test_simd_edges();
    test_serialization_edges();
    test_concurrency_edges();
    test_pewma_edges();
    test_mad_edges();
    test_loda_edges();
    test_hst_edges();
    test_exact_storm_edges();
    test_rrcf_edges();

    if (g_failures != 0) {
        std::cerr << "[SUMMARY] FAILED with " << g_failures << " failure(s).\n";
        return 1;
    }
    std::cout << "[SUMMARY] ALL coverage edge tests PASSED.\n";
    return 0;
}
