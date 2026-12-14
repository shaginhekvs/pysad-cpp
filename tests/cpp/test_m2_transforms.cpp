#include <sad/allocators.hpp>
#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/serialization.hpp>
#include <sad/transforms/conformal_calibrator.hpp>
#include <sad/transforms/drain_log_parser.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

// ============================================================================
// Global operator new hook for strict zero-malloc hot-path verification
// (disabled under AddressSanitizer / ThreadSanitizer where the sanitizer owns operator new)
// ============================================================================
#if defined(__has_feature)
#define SAD_HAS_SANITIZER_NEW (__has_feature(address_sanitizer) || __has_feature(thread_sanitizer))
#elif defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define SAD_HAS_SANITIZER_NEW 1
#else
#define SAD_HAS_SANITIZER_NEW 0
#endif

#if !SAD_HAS_SANITIZER_NEW
namespace {

thread_local bool g_track_new = false;
thread_local std::uint64_t g_new_calls = 0;

}  // namespace

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
void* operator new(std::size_t size) {
    if (g_track_new) {
        ++g_new_calls;
    }
    const std::size_t alloc_size = size == 0 ? 1 : size;
    void* ptr = std::malloc(alloc_size);
    if (ptr == nullptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void operator delete(void* ptr) noexcept {
    std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
    std::free(ptr);
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
#endif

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

// Naive O(W) reference oracle matching upstream conformal_prediction.py verbatim.
class NaiveConformalOracle {
public:
    explicit NaiveConformalOracle(std::size_t w) : w_(w) {}

    void fit_partial(double s) {
        if (win_.size() == w_) {
            win_.erase(win_.begin());
        }
        win_.push_back(s);
    }

    [[nodiscard]] double transform_partial(double s) const {
        if (win_.empty() || std::isnan(s)) {
            return 0.0;
        }
        std::size_t less_count = 0;
        for (double v : win_) {
            if (!std::isnan(v) && v < s) {
                ++less_count;
            }
        }
        return static_cast<double>(less_count) / static_cast<double>(win_.size());
    }

    [[nodiscard]] double fit_transform_partial(double s) {
        fit_partial(s);
        return transform_partial(s);
    }

private:
    std::size_t w_;
    std::vector<double> win_;
};

// ============================================================================
// 1. ConformalProbabilityCalibrator Tests
// ============================================================================

void test_conformal_basic_and_ties() {
    std::cout << "[TEST] ConformalProbabilityCalibrator (rank, ties, NaN, +/-Inf, eviction)...\n";
    using sad::transforms::ConformalProbabilityCalibrator;

    // Invalid window_size
    EXPECT_SAD_ERROR(ConformalProbabilityCalibrator(0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(
        ConformalProbabilityCalibrator(ConformalProbabilityCalibrator::kMaxWindowSize + 1),
        sad::SadError::Overflow);

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const double ninf = -std::numeric_limits<double>::infinity();

    // Empty window always returns 0.0
    ConformalProbabilityCalibrator cal(4);
    EXPECT_EQ(cal.window_size(), 4ULL);
    EXPECT_EQ(cal.window_len(), 0ULL);
    EXPECT_EQ(cal.transform_partial(1.0), 0.0);
    EXPECT_EQ(cal.transform_partial(pinf), 0.0);
    EXPECT_EQ(cal.transform_partial(ninf), 0.0);
    EXPECT_EQ(cal.transform_partial(qnan), 0.0);

    // Exact strict `<` rank with ties: window = [1.0, 2.0, 2.0, 3.0]
    cal.fit_partial(2.0);
    cal.fit_partial(1.0);
    cal.fit_partial(3.0);
    cal.fit_partial(2.0);
    EXPECT_EQ(cal.window_len(), 4ULL);
    EXPECT_EQ(cal.sorted_count(), 4ULL);
    EXPECT_EQ(cal.transform_partial(0.5), 0.0);
    EXPECT_EQ(cal.transform_partial(1.0), 0.0);
    EXPECT_EQ(cal.transform_partial(1.5), 0.25);
    EXPECT_EQ(cal.transform_partial(2.0), 0.25);  // strictly < 2.0 is only {1.0}
    EXPECT_EQ(cal.transform_partial(2.5), 0.75);  // strictly < 2.5 is {1.0, 2.0, 2.0}
    EXPECT_EQ(cal.transform_partial(3.0), 0.75);
    EXPECT_EQ(cal.transform_partial(3.5), 1.0);
    EXPECT_EQ(cal.transform_partial(qnan), 0.0);

    // fit_transform_partial fits FIRST, THEN transforms
    ConformalProbabilityCalibrator ft(3);
    EXPECT_EQ(ft.fit_transform_partial(10.0), 0.0);              // [10] -> 0/1
    EXPECT_EQ(ft.fit_transform_partial(20.0), 0.5);              // [10, 20] -> 1/2
    EXPECT_EQ(ft.fit_transform_partial(5.0), 0.0);               // [10, 20, 5] -> 0/3
    EXPECT_NEAR(ft.fit_transform_partial(15.0), 1.0 / 3.0, 1e-15);  // evicts 10 -> [20, 5, 15] -> 1/3

    // window_size == 1 edge case with NaN
    ConformalProbabilityCalibrator w1(1);
    EXPECT_EQ(w1.fit_transform_partial(5.0), 0.0);
    EXPECT_EQ(w1.transform_partial(6.0), 1.0);
    EXPECT_EQ(w1.fit_transform_partial(qnan), 0.0);
    EXPECT_EQ(w1.window_len(), 1ULL);
    EXPECT_EQ(w1.sorted_count(), 0ULL);
    EXPECT_EQ(w1.transform_partial(100.0), 0.0);
    EXPECT_EQ(w1.fit_transform_partial(3.0), 0.0);
    EXPECT_EQ(w1.sorted_count(), 1ULL);
    EXPECT_EQ(w1.transform_partial(4.0), 1.0);

    // NaN-in-window & +/-Inf semantics
    ConformalProbabilityCalibrator nan_cal(4);
    nan_cal.fit_partial(ninf);
    nan_cal.fit_partial(qnan);
    nan_cal.fit_partial(0.0);
    nan_cal.fit_partial(pinf);
    EXPECT_EQ(nan_cal.window_len(), 4ULL);
    EXPECT_EQ(nan_cal.sorted_count(), 3ULL);  // {-inf, 0.0, +inf}
    EXPECT_EQ(nan_cal.transform_partial(ninf), 0.0);
    EXPECT_EQ(nan_cal.transform_partial(-100.0), 0.25);  // {-inf} / 4
    EXPECT_EQ(nan_cal.transform_partial(0.0), 0.25);
    EXPECT_EQ(nan_cal.transform_partial(1.0), 0.5);      // {-inf, 0.0} / 4
    EXPECT_EQ(nan_cal.transform_partial(pinf), 0.5);     // {-inf, 0.0} / 4 (strict <)
    EXPECT_EQ(nan_cal.transform_partial(qnan), 0.0);

    // Evict -inf, then evict NaN
    nan_cal.fit_partial(10.0);  // evicts -inf -> [NaN, 0.0, +inf, 10.0]
    EXPECT_EQ(nan_cal.sorted_count(), 3ULL);
    EXPECT_EQ(nan_cal.transform_partial(5.0), 0.25);  // {0.0} / 4
    nan_cal.fit_partial(-5.0);  // evicts NaN -> [0.0, +inf, 10.0, -5.0]
    EXPECT_EQ(nan_cal.sorted_count(), 4ULL);
    EXPECT_EQ(nan_cal.transform_partial(5.0), 0.5);  // {-5.0, 0.0} / 4

    // Oracle comparison across 500 mixed steps (ties, negatives, NaNs, +/-Inf, evictions)
    ConformalProbabilityCalibrator sut(17);
    NaiveConformalOracle oracle(17);
    std::uint64_t state = 0x9E3779B97F4A7C15ULL;
    auto next_u64 = [&]() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    };
    for (int step = 0; step < 500; ++step) {
        const std::uint64_t r = next_u64();
        double val = 0.0;
        if (r % 19 == 0) {
            val = qnan;
        } else if (r % 29 == 0) {
            val = pinf;
        } else if (r % 31 == 0) {
            val = ninf;
        } else {
            val = static_cast<double>(static_cast<int>(r % 23) - 11) * 0.5;
        }
        const double got_ft = sut.fit_transform_partial(val);
        const double exp_ft = oracle.fit_transform_partial(val);
        EXPECT_EQ(got_ft, exp_ft);

        for (double q : {ninf, -5.0, -0.5, 0.0, 0.5, 5.0, pinf, qnan}) {
            EXPECT_EQ(sut.transform_partial(q), oracle.transform_partial(q));
        }
    }
}

void test_conformal_batch_and_zero_malloc() {
    std::cout << "[TEST] ConformalProbabilityCalibrator (batch tail shortcut & 0 hot-path malloc)...\n";
    using sad::transforms::ConformalProbabilityCalibrator;

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<double> stream = {
        3.0, 1.0, qnan, 4.0, 1.0, 5.0, 9.0, 2.0, qnan, 6.0, 5.0, 3.0, 5.0
    };

    // Compare fit_batch (n >= window_size tail shortcut) vs sequential fit_partial
    ConformalProbabilityCalibrator seq(5);
    ConformalProbabilityCalibrator batch(5);
    for (double v : stream) {
        seq.fit_partial(v);
    }
    batch.fit_batch(stream);
    EXPECT_EQ(batch.window_len(), seq.window_len());
    EXPECT_EQ(batch.sorted_count(), seq.sorted_count());

    const std::vector<double> queries = {-1.0, 2.0, 3.0, 5.0, 5.5, 9.0, 10.0, qnan};
    std::vector<double> out_seq(queries.size(), -1.0);
    std::vector<double> out_batch(queries.size(), -1.0);
    seq.transform_batch(queries, out_seq);
    batch.transform_batch(queries, out_batch);
    for (std::size_t i = 0; i < queries.size(); ++i) {
        EXPECT_EQ(out_seq[i], out_batch[i]);
    }
    // Verify subsequent evictions after tail shortcut ALSO match sequential order!
    for (double v : {0.0, 7.0, qnan, 4.0, 8.0, 2.5}) {
        EXPECT_EQ(seq.fit_transform_partial(v), batch.fit_transform_partial(v));
    }

    // Compare fit_transform_batch vs sequential fit_transform_partial
    ConformalProbabilityCalibrator ft_seq(4);
    ConformalProbabilityCalibrator ft_batch(4);
    std::vector<double> ft_out_seq(stream.size());
    std::vector<double> ft_out_batch(stream.size());
    for (std::size_t i = 0; i < stream.size(); ++i) {
        ft_out_seq[i] = ft_seq.fit_transform_partial(stream[i]);
    }
    ft_batch.fit_transform_batch(stream, ft_out_batch);
    for (std::size_t i = 0; i < stream.size(); ++i) {
        EXPECT_EQ(ft_out_seq[i], ft_out_batch[i]);
    }

    // Error checks on batch methods
    std::vector<double> wrong_out(queries.size() + 1);
    EXPECT_SAD_ERROR(batch.transform_batch(queries, wrong_out), sad::SadError::DimensionMismatch);
    EXPECT_SAD_ERROR(batch.fit_transform_batch(queries, wrong_out), sad::SadError::DimensionMismatch);
    EXPECT_SAD_ERROR(batch.fit_batch(nullptr, 3), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(batch.transform_batch(nullptr, 3, wrong_out.data()), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(batch.fit_transform_batch(queries.data(), 3, nullptr), sad::SadError::InvalidArgument);

    // Zero hot-path malloc test!
    ConformalProbabilityCalibrator zp(64);
    const std::size_t initial_cap = zp.sorted_capacity();
    EXPECT_TRUE(initial_cap >= 64ULL);

    std::vector<double> batch_in(200);
    std::vector<double> batch_out(200);
    for (std::size_t i = 0; i < batch_in.size(); ++i) {
        batch_in[i] = (i % 13 == 0) ? qnan : static_cast<double>((i * 37) % 101) * 0.25;
    }

    {
        sad::ScopedHotPathGuard aligned_guard;
#if !SAD_HAS_SANITIZER_NEW
        g_new_calls = 0;
        g_track_new = true;
#endif
        for (int i = 0; i < 2000; ++i) {
            const double v = (i % 17 == 0) ? qnan : static_cast<double>((i * 73) % 97);
            (void)zp.fit_transform_partial(v);
            (void)zp.transform_partial(v + 0.5);
        }
        zp.fit_batch(batch_in);  // tail shortcut (200 >= 64)
        zp.fit_batch(std::span<const double>(batch_in.data(), 10));  // < 64
        zp.transform_batch(batch_in, batch_out);
        zp.fit_transform_batch(batch_in, batch_out);
#if !SAD_HAS_SANITIZER_NEW
        g_track_new = false;
        EXPECT_EQ(g_new_calls, 0ULL);
#endif
        EXPECT_EQ(aligned_guard.allocs(), 0ULL);
    }
    EXPECT_EQ(zp.sorted_capacity(), initial_cap);
}

void test_conformal_snapshot() {
    std::cout << "[TEST] ConformalProbabilityCalibrator (snapshot round-trip & corruption)...\n";
    using sad::transforms::ConformalProbabilityCalibrator;

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const double ninf = -std::numeric_limits<double>::infinity();

    ConformalProbabilityCalibrator orig(6);
    for (double v : {1.0, qnan, 5.0, ninf, 3.0, 2.0, pinf, 4.0}) {
        orig.fit_partial(v);
    }
    const auto blob = orig.save_snapshot();

    ConformalProbabilityCalibrator restored(2);
    restored.load_snapshot(blob);
    EXPECT_EQ(restored.window_size(), orig.window_size());
    EXPECT_EQ(restored.window_len(), orig.window_len());
    EXPECT_EQ(restored.sorted_count(), orig.sorted_count());
    EXPECT_TRUE(restored.sorted_capacity() >= restored.window_size());

    // Zero hot-path malloc holds immediately after load_snapshot!
    {
        sad::ScopedHotPathGuard aligned_guard;
#if !SAD_HAS_SANITIZER_NEW
        g_new_calls = 0;
        g_track_new = true;
#endif
        for (double v : {2.5, qnan, 9.0, -3.0, 1.5, 4.0, 0.0}) {
            const double a = orig.fit_transform_partial(v);
            const double b = restored.fit_transform_partial(v);
            EXPECT_EQ(a, b);
        }
#if !SAD_HAS_SANITIZER_NEW
        g_track_new = false;
        EXPECT_EQ(g_new_calls, 0ULL);
#endif
        EXPECT_EQ(aligned_guard.allocs(), 0ULL);
    }

    // Partial window round-trip
    ConformalProbabilityCalibrator partial(10);
    partial.fit_partial(2.0);
    partial.fit_partial(qnan);
    partial.fit_partial(1.0);
    const auto partial_blob = partial.save_snapshot();
    ConformalProbabilityCalibrator partial_restored(3);
    partial_restored.load_snapshot(partial_blob);
    EXPECT_EQ(partial_restored.window_len(), 3ULL);
    EXPECT_EQ(partial_restored.transform_partial(1.5), partial.transform_partial(1.5));

    // Corrupt checksum / truncated / trailing bytes
    {
        auto bad = blob;
        bad.back() ^= 0xFFu;
        EXPECT_SAD_ERROR(restored.load_snapshot(bad), sad::SadError::SerializationCorrupt);
    }
    {
        auto trunc = blob;
        trunc.resize(12);
        EXPECT_SAD_ERROR(restored.load_snapshot(trunc), sad::SadError::SerializationCorrupt);
    }
    // Wrong tag
    {
        sad::SnapshotWriter w(1);
        w.write_u32(0x44524E31u);  // 'DRN1' instead of 'CONF'
        const auto bad = w.finalize();
        EXPECT_SAD_ERROR(restored.load_snapshot(bad), sad::SadError::SerializationCorrupt);
    }
    // Unsorted `sorted_` buffer
    {
        sad::SnapshotWriter w(1);
        w.write_u32(ConformalProbabilityCalibrator::kModelTag);
        w.write_u64(3);
        w.write_u64(3);
        w.write_u64(0);
        w.write_vector(std::vector<double>{3.0, 1.0, 2.0});
        w.write_vector(std::vector<double>{3.0, 1.0, 2.0});  // unsorted!
        EXPECT_SAD_ERROR(restored.load_snapshot(w.finalize()), sad::SadError::SerializationCorrupt);
    }
    // NaN inside `sorted_` buffer
    {
        sad::SnapshotWriter w(1);
        w.write_u32(ConformalProbabilityCalibrator::kModelTag);
        w.write_u64(2);
        w.write_u64(2);
        w.write_u64(0);
        w.write_vector(std::vector<double>{1.0, qnan});
        w.write_vector(std::vector<double>{1.0, qnan});
        EXPECT_SAD_ERROR(restored.load_snapshot(w.finalize()), sad::SadError::SerializationCorrupt);
    }
    // Mismatched `sorted_` vs `ring_`
    {
        sad::SnapshotWriter w(1);
        w.write_u32(ConformalProbabilityCalibrator::kModelTag);
        w.write_u64(3);
        w.write_u64(3);
        w.write_u64(0);
        w.write_vector(std::vector<double>{1.0, 2.0, 3.0});
        w.write_vector(std::vector<double>{1.0, 2.0, 99.0});  // forged!
        EXPECT_SAD_ERROR(restored.load_snapshot(w.finalize()), sad::SadError::SerializationCorrupt);
    }
    // Inconsistent next_slot for partial window
    {
        sad::SnapshotWriter w(1);
        w.write_u32(ConformalProbabilityCalibrator::kModelTag);
        w.write_u64(5);
        w.write_u64(2);
        w.write_u64(4);  // must equal count (2) when count < window_size
        w.write_vector(std::vector<double>{1.0, 2.0, 0.0, 0.0, 0.0});
        w.write_vector(std::vector<double>{1.0, 2.0});
        EXPECT_SAD_ERROR(restored.load_snapshot(w.finalize()), sad::SadError::SerializationCorrupt);
    }
    // Verify strong exception safety: `restored` still equals `orig` after all failed loads!
    EXPECT_EQ(restored.transform_partial(3.0), orig.transform_partial(3.0));
}

// ============================================================================
// 2. DrainLogParser Tests
// ============================================================================

void test_drain_core_semantics() {
    std::cout << "[TEST] DrainLogParser (matching, digits, ties, empty/short lines, max_child)...\n";
    using sad::transforms::DrainLogParser;

    // Parameter validation
    EXPECT_SAD_ERROR(DrainLogParser(1), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(DrainLogParser(63), sad::SadError::TreeDepthExceeded);
    EXPECT_SAD_ERROR(DrainLogParser(4, -0.1), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(DrainLogParser(4, 1.1), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(
        DrainLogParser(4, std::numeric_limits<double>::quiet_NaN()),
        sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(
        DrainLogParser(4, std::numeric_limits<double>::infinity()),
        sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(DrainLogParser(4, 0.4, 0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(DrainLogParser(4, 0.4, 100, 0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(DrainLogParser(4, 0.4, 100, 100, 0), sad::SadError::InvalidArgument);
    EXPECT_SAD_ERROR(DrainLogParser(4, 0.4, 100, 100, 100, 0), sad::SadError::InvalidArgument);

    // Classic Drain template matching + digit wildcarding + unseen line `-1.0`
    DrainLogParser parser(4, 0.4, 100);
    EXPECT_EQ(parser.transform_partial("Receiving block blk_101 from 10.0.0.1"), -1.0);
    EXPECT_EQ(parser.cluster_count(), 0ULL);
    EXPECT_EQ(parser.next_event_id(), 1ULL);

    const double id1 = parser.fit_transform_partial("Receiving block blk_101 from 10.0.0.1");
    const double id2 = parser.fit_transform_partial("Receiving block blk_202 from 10.0.0.2");
    const double id3 = parser.fit_transform_partial("PacketResponder 1 for block blk_101 terminating");
    EXPECT_EQ(id1, 1.0);
    EXPECT_EQ(id2, 1.0);
    EXPECT_EQ(id3, 2.0);
    EXPECT_EQ(parser.cluster_count(), 2ULL);

    const auto tmpl1 = parser.template_for_event(1);
    EXPECT_TRUE(tmpl1.has_value());
    const std::vector<std::string> expected_tmpl1 = {
        "Receiving", "block", "*", "from", "*"
    };
    EXPECT_TRUE(*tmpl1 == expected_tmpl1);

    // Digit wildcarding in token routing layers (level 0 = token 0, level 1 = token 1):
    // "user123 login ok" and "user999 login ok" share the "*" child at level 0!
    DrainLogParser digit_p(4, 0.5, 100);
    EXPECT_EQ(digit_p.fit_transform_partial("user123 login ok"), 1.0);
    EXPECT_EQ(digit_p.fit_transform_partial("user999 login ok"), 1.0);
    // Pure alpha differing at token 0 routes to different branch (no match -> new event ID 2)
    EXPECT_EQ(digit_p.fit_transform_partial("alice login ok"), 2.0);
    EXPECT_EQ(digit_p.fit_transform_partial("bob login ok"), 3.0);
    EXPECT_EQ(digit_p.transform_partial("charlie login ok"), -1.0);

    // Tie-breaking: first cluster in insertion order wins ties!
    // depth = 2 means all same-length lines land in the same length node.
    DrainLogParser tie_p(2, 0.5, 100);
    EXPECT_EQ(tie_p.fit_transform_partial("alpha beta"), 1.0);  // sim with "alpha gamma" = 0.5
    EXPECT_EQ(tie_p.fit_transform_partial("delta gamma"), 2.0);  // sim with "alpha beta" = 0.0 -> new
    // Query "alpha gamma" has sim 0.5 with cluster 1 AND sim 0.5 with cluster 2 -> first wins!
    EXPECT_EQ(tie_p.transform_partial("alpha gamma"), 1.0);

    // Empty / whitespace-only lines (ASCII + UTF-8 NBSP U+00A0 + Ideographic space U+3000)
    DrainLogParser ws_p(4, 0.4, 100);
    EXPECT_EQ(ws_p.transform_partial(""), -1.0);
    EXPECT_EQ(ws_p.fit_transform_partial(""), 1.0);
    EXPECT_EQ(ws_p.transform_partial("   \t\r\n  "), 1.0);
    EXPECT_EQ(ws_p.transform_partial("\xC2\xA0\xE3\x80\x80\x1F"), 1.0);
    EXPECT_EQ(ws_p.fit_transform_partial("  \t "), 1.0);
    EXPECT_EQ(ws_p.cluster_count(), 1ULL);

    // Short lines (fewer tokens than depth - 2 -> missing-token sentinel path)
    DrainLogParser short_p(6, 0.5, 100);
    EXPECT_EQ(short_p.fit_transform_partial("onlyone"), 1.0);
    EXPECT_EQ(short_p.transform_partial("  onlyone\t"), 1.0);
    EXPECT_EQ(short_p.transform_partial("other"), -1.0);
    EXPECT_EQ(short_p.fit_transform_partial("two words"), 2.0);
    EXPECT_EQ(short_p.fit_transform_partial("two other"), 3.0);  // diverges at token layer 1 (no digits)
    EXPECT_EQ(short_p.fit_transform_partial("two item1"), 4.0);
    EXPECT_EQ(short_p.fit_transform_partial("two item2"), 4.0);  // routes via "*" at layer 1 + missing at 2,3
    EXPECT_EQ(short_p.cluster_count(), 4ULL);
    const auto short_tmpl = short_p.template_for_event(4);
    EXPECT_TRUE(short_tmpl.has_value());
    const std::vector<std::string> expected_short_tmpl = {"two", "*"};
    EXPECT_TRUE(*short_tmpl == expected_short_tmpl);

    // `max_child` overflow into parent clusters & shallowest-match precedence & cross-length merge!
    // max_child = 1 at root: length 1 creates child; length 2 & length 3 overflow into root.clusters!
    DrainLogParser ov_p(4, 0.5, 1);
    EXPECT_EQ(ov_p.fit_transform_partial("solo"), 1.0);                // root -> len 1 child
    EXPECT_EQ(ov_p.fit_transform_partial("foo bar"), 2.0);             // overflows into root.clusters
    EXPECT_EQ(ov_p.fit_transform_partial("foo bar baz"), 2.0);         // sim("foo bar", "foo bar baz") = 2/3 >= 0.5 -> merges!
    const auto ov_tmpl = ov_p.template_for_event(2);
    EXPECT_TRUE(ov_tmpl.has_value());
    // Longer tail "baz" preserved by _merge!
    const std::vector<std::string> expected_ov_tmpl = {"foo", "bar", "baz"};
    EXPECT_TRUE(*ov_tmpl == expected_ov_tmpl);
    // Shallowest match precedence: root cluster "foo bar baz" matches "foo" if st <= 1/3!
    DrainLogParser shallow_p(4, 0.3, 1);
    EXPECT_EQ(shallow_p.fit_transform_partial("solo"), 1.0);           // child len 1
    EXPECT_EQ(shallow_p.fit_transform_partial("solo extra"), 2.0);     // root.clusters (overflow)
    // Now "solo" matches root.clusters ("solo extra", sim=0.5 >= 0.3) BEFORE reaching len-1 child!
    EXPECT_EQ(shallow_p.transform_partial("solo"), 2.0);

    // Batch API (std::string & std::string_view)
    DrainLogParser bp1(4, 0.4, 100);
    DrainLogParser bp2(4, 0.4, 100);
    const std::vector<std::string> lines = {
        "GET /api/v1/item/10 200",
        "GET /api/v1/item/20 200",
        "POST /api/v1/login 401",
        "POST /api/v1/login 200",
        ""
    };
    std::vector<std::string_view> line_views(lines.begin(), lines.end());
    std::vector<double> expected_ids;
    for (const auto& l : lines) {
        expected_ids.push_back(bp1.fit_transform_partial(l));
    }
    const auto batch_ids = bp2.fit_transform_batch(std::span<const std::string>(lines));
    EXPECT_EQ(batch_ids.size(), expected_ids.size());
    for (std::size_t i = 0; i < expected_ids.size(); ++i) {
        EXPECT_EQ(batch_ids[i], expected_ids[i]);
    }
    const auto tx_ids = bp2.transform_batch(std::span<const std::string_view>(line_views));
    for (std::size_t i = 0; i < expected_ids.size(); ++i) {
        EXPECT_EQ(tx_ids[i], expected_ids[i]);
    }
    std::vector<double> bad_out(2);
    EXPECT_SAD_ERROR(
        bp2.transform_batch(std::span<const std::string>(lines), bad_out),
        sad::SadError::DimensionMismatch);
}

void test_drain_dos_hardening() {
    std::cout << "[TEST] DrainLogParser (DoS hardening: max_clusters, max_tokens, max_token_len)...\n";
    using sad::transforms::DrainLogParser;

    // 1. Adversarial high-entropy unique stream with tight max_clusters = 32
    constexpr std::size_t kCap = 32;
    constexpr int kDepth = 4;
    DrainLogParser dos_p(kDepth, 0.9, 100, kCap, 4096, 1024);

    // Generate 2,000 mutually dissimilar pure-alpha lines (no digits so every prefix token is distinct!)
    auto make_alpha_tag = [](std::size_t idx) {
        std::string s(6, 'a');
        std::size_t v = idx;
        for (int k = 5; k >= 0; --k) {
            s[static_cast<std::size_t>(k)] = static_cast<char>('a' + (v % 26));
            v /= 26;
        }
        return s;
    };

    for (std::size_t i = 0; i < 2000; ++i) {
        const std::string line =
            make_alpha_tag(i * 3) + " " + make_alpha_tag(i * 3 + 1) + " " + make_alpha_tag(i * 3 + 2);
        const double eid = dos_p.fit_transform_partial(line);
        EXPECT_EQ(eid, static_cast<double>(i + 1));
        EXPECT_TRUE(dos_p.cluster_count() <= kCap);
        EXPECT_TRUE(dos_p.node_count() <= 1ULL + static_cast<std::size_t>(kDepth - 1) * kCap);
    }
    EXPECT_EQ(dos_p.cluster_count(), kCap);
    // Earliest line was evicted -> returns -1.0
    const std::string oldest_line =
        make_alpha_tag(0) + " " + make_alpha_tag(1) + " " + make_alpha_tag(2);
    EXPECT_EQ(dos_p.transform_partial(oldest_line), -1.0);
    // Most recent kCap lines are still live!
    for (std::size_t i = 2000 - kCap; i < 2000; ++i) {
        const std::string line =
            make_alpha_tag(i * 3) + " " + make_alpha_tag(i * 3 + 1) + " " + make_alpha_tag(i * 3 + 2);
        EXPECT_EQ(dos_p.transform_partial(line), static_cast<double>(i + 1));
    }

    // 2. max_tokens cap
    DrainLogParser tok_cap(4, 0.5, 100, 1000, /*max_tokens=*/5, /*max_token_len=*/1024);
    std::string many_tokens;
    for (int i = 0; i < 100; ++i) {
        many_tokens += "tok ";
    }
    EXPECT_EQ(tok_cap.fit_transform_partial(many_tokens), 1.0);
    const auto capped_tmpl = tok_cap.template_for_event(1);
    EXPECT_TRUE(capped_tmpl.has_value());
    EXPECT_EQ(capped_tmpl->size(), 5ULL);

    // 3. max_token_len cap (truncates giant token cleanly without splitting into fake extra tokens)
    DrainLogParser len_cap(4, 0.5, 100, 1000, /*max_tokens=*/64, /*max_token_len=*/8);
    const std::string giant_line = std::string(10000, 'x') + " tailtoken";
    EXPECT_EQ(len_cap.fit_transform_partial(giant_line), 1.0);
    const auto len_tmpl = len_cap.template_for_event(1);
    EXPECT_TRUE(len_tmpl.has_value());
    EXPECT_EQ(len_tmpl->size(), 2ULL);
    EXPECT_EQ((*len_tmpl)[0], std::string(8, 'x'));
    EXPECT_EQ((*len_tmpl)[1], std::string("tailtoke"));
}

void test_drain_snapshot_and_cycle_validation() {
    std::cout << "[TEST] DrainLogParser (snapshot round-trip, determinism & cycle rejection)...\n";
    using sad::transforms::DrainLogParser;

    DrainLogParser orig(5, 0.4, 2, 10, 4096, 1024);
    const std::vector<std::string> train = {
        "",
        "short",
        "Receiving block blk_1 from 10.0.0.1",
        "Receiving block blk_2 from 10.0.0.2",
        "Connecting to host alpha port 8080",
        "Overflow length branch one two three four five six"
    };
    orig.fit_batch(std::span<const std::string>(train));

    // Byte-deterministic snapshot
    const auto blob1 = orig.save_snapshot();
    const auto blob2 = orig.save_snapshot();
    EXPECT_TRUE(blob1 == blob2);

    DrainLogParser restored(3, 0.9, 50);
    restored.load_snapshot(blob1);
    EXPECT_EQ(restored.depth(), orig.depth());
    EXPECT_EQ(restored.st(), orig.st());
    EXPECT_EQ(restored.max_child(), orig.max_child());
    EXPECT_EQ(restored.max_clusters(), orig.max_clusters());
    EXPECT_EQ(restored.cluster_count(), orig.cluster_count());
    EXPECT_EQ(restored.node_count(), orig.node_count());
    EXPECT_EQ(restored.next_event_id(), orig.next_event_id());

    for (const auto& l : train) {
        EXPECT_EQ(restored.transform_partial(l), orig.transform_partial(l));
    }
    EXPECT_EQ(restored.transform_partial("never seen before xyz"), -1.0);

    // Verify FIFO eviction order matches after reload!
    for (int i = 0; i < 15; ++i) {
        const std::string line = "unique_" + std::string(1, static_cast<char>('a' + i)) +
                                 " payload_" + std::string(1, static_cast<char>('z' - i));
        EXPECT_EQ(restored.fit_transform_partial(line), orig.fit_transform_partial(line));
    }
    EXPECT_EQ(restored.cluster_count(), orig.cluster_count());

    // Helper to build a synthetic DRN1 snapshot header
    auto write_drn_header = [](sad::SnapshotWriter& w,
                               std::int32_t depth,
                               double st,
                               std::uint64_t max_child,
                               std::uint64_t max_clusters,
                               std::uint64_t next_id,
                               std::uint64_t num_nodes,
                               std::uint64_t num_clusters) {
        w.write_u32(DrainLogParser::kModelTag);
        w.write_i32(depth);
        w.write_f64(st);
        w.write_u64(max_child);
        w.write_u64(max_clusters);
        w.write_u64(4096);
        w.write_u64(1024);
        w.write_u64(next_id);
        w.write_u64(num_nodes);
        w.write_u64(num_clusters);
    };

    // 1. Corrupt checksum & wrong tag
    {
        auto bad = blob1;
        bad.back() ^= 0x55u;
        EXPECT_SAD_ERROR(restored.load_snapshot(bad), sad::SadError::SerializationCorrupt);
    }
    {
        sad::SnapshotWriter w(1);
        w.write_u32(sad::transforms::ConformalProbabilityCalibrator::kModelTag);
        EXPECT_SAD_ERROR(restored.load_snapshot(w.finalize()), sad::SadError::SerializationCorrupt);
    }
    // 2. Depth > kMaxTreeDepth -> TreeDepthExceeded
    {
        sad::SnapshotWriter w(1);
        write_drn_header(w, 63, 0.4, 10, 10, 1, 1, 0);
        EXPECT_SAD_ERROR(restored.load_snapshot(w.finalize()), sad::SadError::TreeDepthExceeded);
    }
    // 3. Reachable cycle: node 0 -> node 1 -> node 0 -> CycleDetected!
    {
        sad::SnapshotWriter w(1);
        write_drn_header(w, 4, 0.4, 10, 10, 1, 2, 0);
        // Node 0 (level 0): length edge (1 -> node 1), 0 clusters
        w.write_u32(0);
        w.write_u64(1);
        w.write_u8(1);   // Length
        w.write_u64(1);  // len = 1
        w.write_u32(1);  // child = 1
        w.write_u64(0);  // clusters
        // Node 1 (level 1): missing edge -> node 0 (CYCLE!), 0 clusters
        w.write_u32(1);
        w.write_u64(1);
        w.write_u8(2);   // Missing
        w.write_u32(0);  // child = 0 (back edge!)
        w.write_u64(0);
        EXPECT_SAD_ERROR(restored.load_snapshot(w.finalize()), sad::SadError::CycleDetected);
    }
    // 4. Shared-child DAG: 0 -> 1 -> 3 and 0 -> 2 -> 3 -> CycleDetected!
    {
        sad::SnapshotWriter w(1);
        write_drn_header(w, 4, 0.4, 10, 10, 1, 4, 0);
        // Node 0 (level 0): len 1 -> 1, len 2 -> 2
        w.write_u32(0);
        w.write_u64(2);
        w.write_u8(1); w.write_u64(1); w.write_u32(1);
        w.write_u8(1); w.write_u64(2); w.write_u32(2);
        w.write_u64(0);
        // Node 1 (level 1): Missing -> 3
        w.write_u32(1);
        w.write_u64(1);
        w.write_u8(2); w.write_u32(3);
        w.write_u64(0);
        // Node 2 (level 1): Missing -> 3 (SHARED CHILD!)
        w.write_u32(1);
        w.write_u64(1);
        w.write_u8(2); w.write_u32(3);
        w.write_u64(0);
        // Node 3 (level 2): leaf, 0 children, 0 clusters
        w.write_u32(2);
        w.write_u64(0);
        w.write_u64(0);
        EXPECT_SAD_ERROR(restored.load_snapshot(w.finalize()), sad::SadError::CycleDetected);
    }
    // 5. Disconnected cycle: node 0 isolated; node 1 -> node 2 -> node 1 -> CycleDetected!
    {
        sad::SnapshotWriter w(1);
        write_drn_header(w, 4, 0.4, 10, 10, 1, 3, 0);
        // Node 0 (level 0): no children
        w.write_u32(0); w.write_u64(0); w.write_u64(0);
        // Node 1 (level 1): Missing -> 2
        w.write_u32(1); w.write_u64(1); w.write_u8(2); w.write_u32(2); w.write_u64(0);
        // Node 2 (level 2): Missing -> 1
        w.write_u32(2); w.write_u64(1); w.write_u8(2); w.write_u32(1); w.write_u64(0);
        EXPECT_SAD_ERROR(restored.load_snapshot(w.finalize()), sad::SadError::CycleDetected);
    }
    // 6. Out-of-bounds child index -> SerializationCorrupt
    {
        sad::SnapshotWriter w(1);
        write_drn_header(w, 4, 0.4, 10, 10, 1, 1, 0);
        w.write_u32(0); w.write_u64(1); w.write_u8(1); w.write_u64(1); w.write_u32(99); w.write_u64(0);
        EXPECT_SAD_ERROR(restored.load_snapshot(w.finalize()), sad::SadError::SerializationCorrupt);
    }
    // 7. Strong exception safety: restored still matches orig!
    EXPECT_EQ(restored.cluster_count(), orig.cluster_count());
    EXPECT_EQ(restored.next_event_id(), orig.next_event_id());
}

// ============================================================================
// 3. Concurrency / BusyGuard Stress Tests
// ============================================================================

void test_busy_guard_concurrency() {
    std::cout << "[TEST] BusyGuard concurrency protection (Conformal & Drain)...\n";
    using sad::transforms::ConformalProbabilityCalibrator;
    using sad::transforms::DrainLogParser;

    ConformalProbabilityCalibrator shared_cal(64);
    for (int i = 0; i < 64; ++i) {
        shared_cal.fit_partial(static_cast<double>(i));
    }

    DrainLogParser shared_drain(4, 0.4, 100);
    shared_drain.fit_partial("Service started on port 8080");
    shared_drain.fit_partial("User login succeeded for alice");

    std::atomic<bool> start{false};
    std::atomic<int> unexpected_errs{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t]() {
            while (!start.load(std::memory_order_acquire)) {
            }
            for (int it = 0; it < 300; ++it) {
                try {
                    if (t == 0) {
                        (void)shared_cal.fit_transform_partial(static_cast<double>(it % 50));
                    } else {
                        (void)shared_cal.transform_partial(25.0);
                    }
                } catch (const sad::SadException& ex) {
                    if (ex.code() != sad::SadError::ConcurrentAccess) {
                        unexpected_errs.fetch_add(1, std::memory_order_relaxed);
                    }
                }

                try {
                    if (t == 1) {
                        (void)shared_drain.fit_transform_partial("Service started on port 9090");
                    } else {
                        (void)shared_drain.transform_partial("User login succeeded for alice");
                    }
                } catch (const sad::SadException& ex) {
                    if (ex.code() != sad::SadError::ConcurrentAccess) {
                        unexpected_errs.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
    }
    start.store(true, std::memory_order_release);
    for (auto& th : threads) {
        th.join();
    }
    EXPECT_EQ(unexpected_errs.load(), 0);
}

}  // namespace

int main() {
    test_conformal_basic_and_ties();
    test_conformal_batch_and_zero_malloc();
    test_conformal_snapshot();
    test_drain_core_semantics();
    test_drain_dos_hardening();
    test_drain_snapshot_and_cycle_validation();
    test_busy_guard_concurrency();

    if (g_failures > 0) {
        std::cerr << "\n[FAIL] M2 Part 2B transform tests failed with " << g_failures
                  << " failure(s).\n";
        return 1;
    }
    std::cout << "\n[PASS] All M2 Part 2B transform tests passed.\n";
    return 0;
}
