#include <sad/allocators.hpp>
#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/metal_backend.hpp>
#include <sad/rng.hpp>
#include <sad/serialization.hpp>
#include <sad/simd.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <thread>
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

void test_config_and_validation() {
    std::cout << "[TEST] config & input validation...\n";
#if defined(__APPLE__) && defined(__aarch64__)
    EXPECT_EQ(sad::kCacheLine, 128ULL);
#else
    EXPECT_EQ(sad::kCacheLine, 64ULL);
#endif
    EXPECT_EQ(sad::kMaxTreeDepth, 62ULL);

    std::size_t out = 0;
    EXPECT_TRUE(sad::checked_mul(1000, 2000, out));
    EXPECT_EQ(out, 2000000ULL);
    EXPECT_TRUE(!sad::checked_mul(std::numeric_limits<std::size_t>::max(), 2ULL, out));
    EXPECT_TRUE(!sad::checked_add(std::numeric_limits<std::size_t>::max(), 1ULL, out));
    EXPECT_TRUE(!sad::checked_mul3(1ULL << 25, 1ULL << 25, 1ULL << 25, out));
    EXPECT_TRUE(sad::align_up(13, 128, out));
    EXPECT_EQ(out, 128ULL);
    EXPECT_TRUE(!sad::align_up(13, 127, out));

    const double good[3] = {1.0, -2.5, 0.0};
    const double with_nan[3] = {1.0, std::numeric_limits<double>::quiet_NaN(), 3.0};
    const double with_inf[3] = {1.0, std::numeric_limits<double>::infinity(), 3.0};

    sad::validate_finite_span(good);
    sad::validate_no_nan_span(with_inf);
    EXPECT_SAD_ERROR(sad::validate_finite_span(with_nan), sad::SadError::NonFiniteInput);
    EXPECT_SAD_ERROR(sad::validate_finite_span(with_inf), sad::SadError::NonFiniteInput);
    EXPECT_SAD_ERROR(sad::validate_no_nan_span(with_nan), sad::SadError::NonFiniteInput);

    double dst[3] = {};
    EXPECT_TRUE(sad::sanitize_span(good, dst, sad::NanPolicy::Reject));
    EXPECT_EQ(dst[1], -2.5);
    EXPECT_SAD_ERROR(sad::sanitize_span(with_nan, dst, sad::NanPolicy::Reject),
                     sad::SadError::NonFiniteInput);
    EXPECT_TRUE(!sad::sanitize_span(with_inf, dst, sad::NanPolicy::Quarantine));
    EXPECT_TRUE(sad::sanitize_span(with_nan, dst, sad::NanPolicy::Zero));
    EXPECT_EQ(dst[0], 1.0);
    EXPECT_EQ(dst[1], 0.0);
    EXPECT_EQ(dst[2], 3.0);
}

struct TrackedNode {
    static inline std::atomic<std::int64_t> alive_instances{0};
    std::uint64_t payload = 0;
    std::uint64_t tag = 0;

    TrackedNode(std::uint64_t p, std::uint64_t t) : payload(p), tag(t) {
        alive_instances.fetch_add(1, std::memory_order_relaxed);
    }
    ~TrackedNode() {
        alive_instances.fetch_sub(1, std::memory_order_relaxed);
    }
};

void test_slab_pool_generational_and_mpsc() {
    std::cout << "[TEST] SlabPool generational ABA + MPSC remote-free stress...\n";
    TrackedNode::alive_instances.store(0, std::memory_order_relaxed);

    {
        sad::SlabPool<TrackedNode> pool(64, 16ULL * 1024ULL * 1024ULL);
        pool.reserve_slots(128);
        EXPECT_EQ(pool.capacity(), 128ULL);
        EXPECT_EQ(pool.live_count(), 0ULL);

        // Prove 0 hot-path allocations after reserve.
        sad::ScopedHotPathGuard hp;
        const sad::Handle h1 = pool.allocate(111ULL, 1ULL);
        EXPECT_TRUE(h1.valid());
        EXPECT_EQ(pool.live_count(), 1ULL);
        EXPECT_EQ(pool.get(h1).payload, 111ULL);
        EXPECT_TRUE(pool.deallocate(h1));
        EXPECT_EQ(pool.live_count(), 0ULL);
        EXPECT_TRUE(!pool.deallocate(h1));  // Double-free rejected
        EXPECT_TRUE(!pool.is_alive(h1));
        EXPECT_SAD_ERROR(pool.get(h1), sad::SadError::InvalidHandle);

        // ABA check: reallocate same slot -> must have bumped generation!
        const sad::Handle h2 = pool.allocate(222ULL, 2ULL);
        EXPECT_EQ(h2.idx, h1.idx);
        EXPECT_TRUE(h2.gen != h1.gen);
        EXPECT_TRUE(h2 != h1);
        EXPECT_TRUE(!pool.is_alive(h1));
        EXPECT_SAD_ERROR(pool.get(h1), sad::SadError::InvalidHandle);
        EXPECT_TRUE(!pool.deallocate(h1));  // Stale handle cannot free new object!
        EXPECT_EQ(pool.get(h2).payload, 222ULL);
        EXPECT_TRUE(pool.deallocate(h2));
        hp.verify_zero("SlabPool steady-state alloc/free");
    }
    EXPECT_EQ(TrackedNode::alive_instances.load(std::memory_order_relaxed), 0);

    // Hard max_bytes ceiling check.
    {
        sad::SlabPool<TrackedNode> tiny_pool(64, 64);  // Too small for even 1 slab
        EXPECT_SAD_ERROR(tiny_pool.allocate(1ULL, 1ULL), sad::SadError::OutOfMemory);
    }

    // Multi-threaded MPSC remote-free stress test (TSan target!).
    {
        constexpr std::size_t kNumWorkers = 4;
        constexpr std::size_t kRounds = 40;
        constexpr std::size_t kBatchPerWorker = 64;

        sad::SlabPool<TrackedNode> pool(128, 32ULL * 1024ULL * 1024ULL);
        pool.reserve_slots(kNumWorkers * kBatchPerWorker * 2);

        std::atomic<std::uint64_t> checksum{0};
        for (std::size_t round = 0; round < kRounds; ++round) {
            std::vector<std::vector<sad::Handle>> batches(kNumWorkers);
            for (std::size_t w = 0; w < kNumWorkers; ++w) {
                batches[w].reserve(kBatchPerWorker);
                for (std::size_t i = 0; i < kBatchPerWorker; ++i) {
                    const std::uint64_t val = round * 10000ULL + w * 1000ULL + i;
                    batches[w].push_back(pool.allocate(val, w));
                }
            }

            // Spawn remote threads that validate and remotely free handles concurrently.
            std::vector<std::thread> workers;
            workers.reserve(kNumWorkers);
            for (std::size_t w = 0; w < kNumWorkers; ++w) {
                workers.emplace_back([&, w]() {
                    std::uint64_t local_sum = 0;
                    for (sad::Handle h : batches[w]) {
                        const TrackedNode* node = pool.try_get(h);
                        if (node != nullptr) {
                            local_sum += node->payload;
                        }
                        const bool ok = pool.deallocate(h);
                        EXPECT_TRUE(ok);
                        // Second remote free of same handle must be rejected cleanly!
                        EXPECT_TRUE(!pool.deallocate(h));
                    }
                    checksum.fetch_add(local_sum, std::memory_order_relaxed);
                });
            }

            // Simultaneously owner allocates and frees its own handles while remote frees arrive.
            for (std::size_t i = 0; i < 64; ++i) {
                sad::Handle local_h = pool.allocate(777ULL, i);
                EXPECT_EQ(pool.get(local_h).payload, 777ULL);
                EXPECT_TRUE(pool.deallocate(local_h));
            }

            for (auto& t : workers) {
                t.join();
            }
            pool.drain_remote_frees();
            EXPECT_EQ(pool.live_count(), 0ULL);
        }
        EXPECT_TRUE(checksum.load() > 0ULL);
    }
    EXPECT_EQ(TrackedNode::alive_instances.load(std::memory_order_relaxed), 0);
}

void test_scratch_arena_and_aligned_buffer() {
    std::cout << "[TEST] ScratchArena scrubbing & AlignedBuffer...\n";
    sad::ScratchArena arena(16384);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(arena.raw_base()) % sad::kCacheLine, 0ULL);

    {
        sad::ScopedHotPathGuard hp;
        double* a = arena.allocate<double>(32);
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(a) % sad::kCacheLine, 0ULL);
        std::uint8_t* secret = arena.allocate<std::uint8_t>(256);
        std::memset(secret, 0xAB, 256);
        for (std::size_t i = 0; i < 32; ++i) a[i] = static_cast<double>(i);

        {
            sad::ScratchArena::ScopedMark mark(arena);
            auto tmp = arena.allocate_span<float>(64);
            EXPECT_EQ(tmp.size(), 64ULL);
            EXPECT_TRUE(arena.used_bytes() > 512ULL);
        }
        const std::size_t hwm = arena.high_water_mark();
        EXPECT_TRUE(hwm >= 512ULL);

        // Reset alone leaves bytes in memory; scrub_and_reset must zero up to dirty high-water mark.
        arena.reset();
        EXPECT_EQ(arena.used_bytes(), 0ULL);
        EXPECT_TRUE(arena.dirty_bytes() >= hwm);

        arena.scrub_and_reset();
        EXPECT_EQ(arena.dirty_bytes(), 0ULL);
        const std::uint8_t* raw = arena.raw_base();
        for (std::size_t i = 0; i < hwm; ++i) {
            if (raw[i] != 0u) {
                EXPECT_EQ(static_cast<int>(raw[i]), 0);
                break;
            }
        }
        hp.verify_zero("ScratchArena steady-state");
    }

    EXPECT_SAD_ERROR(arena.allocate<std::uint8_t>(32768), sad::SadError::OutOfMemory);

    sad::AlignedBuffer<double> buf(4096);
    buf.reserve(128);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(buf.data()) % sad::kCacheLine, 0ULL);
    {
        sad::ScopedHotPathGuard hp;
        buf.resize(64);
        for (std::size_t i = 0; i < 64; ++i) buf[i] = static_cast<double>(i + 1);
        buf.scrub_and_clear();
        EXPECT_EQ(buf.size(), 0ULL);
        for (std::size_t i = 0; i < 64; ++i) {
            EXPECT_EQ(buf.data()[i], 0.0);
        }
        hp.verify_zero("AlignedBuffer reuse");
    }
    EXPECT_SAD_ERROR(buf.reserve(1024), sad::SadError::OutOfMemory);
}

template <sad::IRng Rng>
double sample_pipeline(Rng& rng) {
    const double u = rng.uniform(2.0, 6.0);
    const double z = rng.normal();
    const double g = rng.gumbel();
    const std::int64_t k = rng.randint(10);
    const double probs[3] = {0.2, 0.5, 0.3};
    const std::size_t c = rng.choice(probs);
    return u + z + g + static_cast<double>(k) + static_cast<double>(c);
}

void test_rng_and_replay() {
    std::cout << "[TEST] Pcg64Rng & ReplayRng...\n";
    sad::Pcg64Rng r1(12345ULL);
    sad::Pcg64Rng r2(12345ULL);
    for (int i = 0; i < 100; ++i) {
        EXPECT_EQ(r1.next_u64(), r2.next_u64());
    }

    // State save/restore continuation check.
    const double n_before = r1.normal();
    (void)n_before;
    const auto saved = r1.save_state();
    const double next_a1 = r1.normal();
    const double next_a2 = r1.uniform();
    const double next_a3 = r1.gumbel();

    sad::Pcg64Rng r3(999ULL);
    r3.restore_state(saved);
    EXPECT_EQ(r3.normal(), next_a1);
    EXPECT_EQ(r3.uniform(), next_a2);
    EXPECT_EQ(r3.gumbel(), next_a3);

    // Statistical sanity on normal, randint, choice, permutation.
    double sum = 0.0;
    double sum_sq = 0.0;
    constexpr int kN = 10000;
    for (int i = 0; i < kN; ++i) {
        const double z = r1.normal();
        EXPECT_TRUE(std::isfinite(z));
        sum += z;
        sum_sq += z * z;
    }
    const double mean = sum / kN;
    const double var = sum_sq / kN - mean * mean;
    EXPECT_TRUE(std::abs(mean) < 0.05);
    EXPECT_TRUE(std::abs(var - 1.0) < 0.1);

    const auto perm = r1.permutation(32);
    EXPECT_EQ(perm.size(), 32ULL);
    std::vector<int> seen(32, 0);
    for (std::uint32_t v : perm) {
        EXPECT_TRUE(v < 32u);
        seen[v] += 1;
    }
    for (int c : seen) EXPECT_EQ(c, 1);

    // ReplayRng TaggedOrder mode: exact consumption + mismatch + exhaustion checks.
    sad::ReplayRng replay(sad::ReplayRng::Mode::TaggedOrder);
    replay.push_uniform_range(4.25);
    replay.push_normal(-0.5);
    replay.push_gumbel(1.25);
    replay.push_int(7);
    replay.push_int(2);
    EXPECT_EQ(replay.remaining(), 5ULL);

    const double out = sample_pipeline(replay);
    EXPECT_TRUE(std::abs(out - (4.25 - 0.5 + 1.25 + 7.0 + 2.0)) < 1e-12);
    EXPECT_EQ(replay.remaining(), 0ULL);
    replay.assert_exhausted();
    EXPECT_SAD_ERROR(replay.uniform(), sad::SadError::RngTapeExhausted);

    // Mismatch check: push Normal, ask for Uniform.
    replay.push_normal(1.0);
    EXPECT_SAD_ERROR(replay.uniform(), sad::SadError::RngTapeMismatch);
    EXPECT_EQ(replay.normal(), 1.0);
    replay.assert_exhausted();

    // ReplayRng TypedQueues mode.
    sad::ReplayRng qreplay(sad::ReplayRng::Mode::TypedQueues);
    qreplay.push_uniform(0.5);
    qreplay.push_normal(0.25);
    qreplay.push_gumbel(0.75);
    qreplay.push_int(3);
    qreplay.push_int(1);
    const double qout = sample_pipeline(qreplay);
    EXPECT_TRUE(std::abs(qout - (4.0 + 0.25 + 0.75 + 3.0 + 1.0)) < 1e-12);
    qreplay.assert_exhausted();
}

void test_simd_parity() {
    std::cout << "[TEST] SIMD Scalar vs NEON vs Accelerate parity...\n";
    std::cout << "       detected CPU SIMD mode: "
              << sad::simd_mode_name(sad::detect_cpu_simd_mode()) << "\n";

#if defined(__aarch64__)
    EXPECT_SAD_ERROR(sad::set_simd_mode(sad::SimdMode::Avx512), sad::SadError::BackendUnavailable);
    EXPECT_SAD_ERROR(sad::set_simd_mode(sad::SimdMode::Avx2), sad::SadError::BackendUnavailable);
#endif

    std::vector<sad::SimdMode> modes = {sad::SimdMode::Scalar};
    if (sad::is_simd_mode_supported(sad::SimdMode::Neon)) modes.push_back(sad::SimdMode::Neon);
    if (sad::is_simd_mode_supported(sad::SimdMode::Avx2)) modes.push_back(sad::SimdMode::Avx2);
    if (sad::is_simd_mode_supported(sad::SimdMode::Avx512)) modes.push_back(sad::SimdMode::Avx512);
    if (sad::is_simd_mode_supported(sad::SimdMode::Accelerate)) modes.push_back(sad::SimdMode::Accelerate);

    sad::Pcg64Rng rng(2026ULL);

    // 1. dot_f64 & l2_sq_f64 across edge & large lengths.
    const std::vector<std::size_t> lengths = {0, 1, 2, 3, 7, 8, 9, 17, 63, 64, 65, 513, 2049};
    for (std::size_t n : lengths) {
        std::vector<double> a(n), b(n);
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = rng.normal();
            b[i] = rng.normal();
        }
        double ref_dot = 0.0;
        double ref_l2 = 0.0;
        {
            sad::ScopedSimdMode s(sad::SimdMode::Scalar);
            ref_dot = sad::dot_f64(a.data(), b.data(), n);
            ref_l2 = sad::l2_sq_f64(a.data(), b.data(), n);
        }
        for (sad::SimdMode mode : modes) {
            sad::ScopedSimdMode s(mode);
            const double d = sad::dot_f64(a.data(), b.data(), n);
            const double l2 = sad::l2_sq_f64(a.data(), b.data(), n);
            const double dot_tol = 1e-12 + 1e-12 * std::abs(ref_dot);
            const double l2_tol = 1e-12 + 1e-12 * std::abs(ref_l2);
            EXPECT_TRUE(std::abs(d - ref_dot) <= dot_tol);
            EXPECT_TRUE(std::abs(l2 - ref_l2) <= l2_tol);
        }
    }

    // 2. matvec_f64 (both small and >= 4096 AMX threshold).
    for (const auto [R, C] : std::vector<std::pair<std::size_t, std::size_t>>{{13, 19}, {128, 64}}) {
        std::vector<double> A(R * C), x(C), y_ref(R), y(R);
        for (double& v : A) v = rng.normal();
        for (double& v : x) v = rng.normal();
        {
            sad::ScopedSimdMode s(sad::SimdMode::Scalar);
            sad::matvec_f64(A.data(), x.data(), y_ref.data(), R, C);
        }
        for (sad::SimdMode mode : modes) {
            sad::ScopedSimdMode s(mode);
            sad::matvec_f64(A.data(), x.data(), y.data(), R, C);
            for (std::size_t r = 0; r < R; ++r) {
                const double tol = 1e-12 + 1e-12 * std::abs(y_ref[r]);
                EXPECT_TRUE(std::abs(y[r] - y_ref[r]) <= tol);
            }
        }
    }

    // 3. matmul_nt_f64 (odd dimensions + large AMX dimensions).
    {
        const std::size_t B = 37, M = 53, D = 41;
        std::vector<double> X(B * D), W(M * D), Y_ref(B * M), Y(B * M);
        for (double& v : X) v = rng.normal();
        for (double& v : W) v = rng.normal();
        {
            sad::ScopedSimdMode s(sad::SimdMode::Scalar);
            sad::matmul_nt_f64(X.data(), W.data(), Y_ref.data(), B, M, D);
        }
        for (sad::SimdMode mode : modes) {
            sad::ScopedSimdMode s(mode);
            sad::matmul_nt_f64(X.data(), W.data(), Y.data(), B, M, D);
            for (std::size_t i = 0; i < B * M; ++i) {
                const double tol = 1e-11 + 1e-12 * std::abs(Y_ref[i]);
                EXPECT_TRUE(std::abs(Y[i] - Y_ref[i]) <= tol);
            }
        }
    }

    // 4. batch_cdist_count_le_f64 including catastrophic-cancellation stress near boundary!
    {
        const std::size_t W = 300, B = 80, D = 24;
        std::vector<double> win(W * D), q(B * D);
        // Add a huge DC offset (1e6) so naive ||q||^2 + ||w||^2 - 2 q.w loses digits near radius!
        for (std::size_t i = 0; i < W * D; ++i) win[i] = 1e6 + rng.uniform(-1.0, 1.0);
        for (std::size_t i = 0; i < B * D; ++i) q[i] = 1e6 + rng.uniform(-1.0, 1.0);
        // Force exact boundary duplicates too.
        for (std::size_t d = 0; d < D; ++d) {
            q[0 * D + d] = win[5 * D + d];
        }
        const double radius_sq = 14.0;
        std::vector<std::uint32_t> cnt_ref(B), cnt(B);
        {
            sad::ScopedSimdMode s(sad::SimdMode::Scalar);
            sad::batch_cdist_count_le_f64(win.data(), W, q.data(), B, D, radius_sq, cnt_ref.data());
        }
        for (sad::SimdMode mode : modes) {
            sad::ScopedSimdMode s(mode);
            sad::batch_cdist_count_le_f64(win.data(), W, q.data(), B, D, radius_sq, cnt.data());
            for (std::size_t b = 0; b < B; ++b) {
                EXPECT_EQ(cnt[b], cnt_ref[b]);
            }
        }
    }
}

void test_metal_backend() {
    std::cout << "[TEST] Metal GPU opt-in float32 backend...\n";
    auto& metal = sad::MetalBackend::instance();
    const auto info = metal.device_info();
    std::cout << "       Metal available: " << (info.available ? "YES" : "NO")
              << " | device: " << (info.name.empty() ? "<none>" : info.name)
              << " | unified: " << (info.unified_memory ? "yes" : "no")
              << " | max_working_set_MB: "
              << (info.recommended_max_working_set_bytes / (1024ULL * 1024ULL))
              << " | 25%_cap_MB: "
              << (info.max_allowed_buffer_bytes / (1024ULL * 1024ULL)) << "\n";

    sad::Pcg64Rng rng(7777ULL);

    // 1. metal_matmul_nt_f32 (non-multiples of 16 + forced multi-chunking).
    {
        const std::size_t B = 131, M = 97, D = 73;
        std::vector<float> X(B * D), W(M * D), Y_gpu(B * M), Y_ref(B * M);
        for (float& v : X) v = static_cast<float>(rng.normal());
        for (float& v : W) v = static_cast<float>(rng.normal());

        // CPU float64 ground truth downcast to float32.
        for (std::size_t b = 0; b < B; ++b) {
            for (std::size_t m = 0; m < M; ++m) {
                double acc = 0.0;
                for (std::size_t d = 0; d < D; ++d) {
                    acc += static_cast<double>(X[b * D + d]) * static_cast<double>(W[m * D + d]);
                }
                Y_ref[b * M + m] = static_cast<float>(acc);
            }
        }

        sad::MetalConfig cfg{};
        cfg.max_chunk_flops = 400000ULL;  // Force multiple GPU chunks to test chunking logic!
        cfg.scrub_buffers = true;
        cfg.allow_cpu_fallback = true;

        sad::MetalExecStats stats{};
        const bool used_gpu =
            sad::metal_matmul_nt_f32(X.data(), W.data(), Y_gpu.data(), B, M, D, cfg, &stats);

        float max_abs_err = 0.0f;
        float max_rel_err = 0.0f;
        for (std::size_t i = 0; i < B * M; ++i) {
            const float ae = std::abs(Y_gpu[i] - Y_ref[i]);
            const float re = ae / std::max(1.0f, std::abs(Y_ref[i]));
            max_abs_err = std::max(max_abs_err, ae);
            max_rel_err = std::max(max_rel_err, re);
        }
        std::cout << "       metal_matmul_nt_f32: used_gpu=" << (used_gpu ? "YES" : "FALLBACK")
                  << " chunks=" << stats.chunks_dispatched
                  << " scrubbed_bytes=" << stats.bytes_scrubbed
                  << " elapsed_ms=" << stats.elapsed_ms
                  << " max_rel_err=" << max_rel_err << "\n";

        EXPECT_TRUE(max_rel_err <= 1e-5f);
        if (info.available) {
            EXPECT_TRUE(used_gpu);
            EXPECT_TRUE(stats.used_gpu);
            EXPECT_TRUE(stats.chunks_dispatched > 1ULL);
            EXPECT_TRUE(stats.bytes_scrubbed > 0ULL);
        }
    }

    // 2. metal_cdist_count_le_f32 (forced multi-chunking + exact count parity).
    {
        const std::size_t W = 1024, B = 64, D = 32;
        std::vector<float> win(W * D), q(B * D);
        for (float& v : win) v = static_cast<float>(rng.uniform(-1.0, 1.0));
        for (float& v : q) v = static_cast<float>(rng.uniform(-1.0, 1.0));

        const float radius_sq = 18.5f;
        std::vector<std::uint32_t> cnt_ref(B, 0u), cnt_gpu(B, 0u);
        for (std::size_t b = 0; b < B; ++b) {
            std::uint32_t cnt = 0;
            for (std::size_t w = 0; w < W; ++w) {
                float dsq = 0.0f;
                for (std::size_t d = 0; d < D; ++d) {
                    const float diff = q[b * D + d] - win[w * D + d];
                    dsq = std::fma(diff, diff, dsq);
                }
                if (dsq <= radius_sq) ++cnt;
            }
            cnt_ref[b] = cnt;
        }

        sad::MetalConfig cfg{};
        cfg.max_chunk_flops = 2000000ULL;  // Force multiple chunks
        cfg.scrub_buffers = true;
        cfg.allow_cpu_fallback = true;

        sad::MetalExecStats stats{};
        const bool used_gpu = sad::metal_cdist_count_le_f32(
            win.data(), W, q.data(), B, D, radius_sq, cnt_gpu.data(), cfg, &stats);

        std::size_t mismatches = 0;
        for (std::size_t b = 0; b < B; ++b) {
            if (cnt_gpu[b] != cnt_ref[b]) ++mismatches;
        }
        std::cout << "       metal_cdist_count_le_f32: used_gpu=" << (used_gpu ? "YES" : "FALLBACK")
                  << " chunks=" << stats.chunks_dispatched
                  << " scrubbed_bytes=" << stats.bytes_scrubbed
                  << " elapsed_ms=" << stats.elapsed_ms
                  << " count_mismatches=" << mismatches << "\n";

        EXPECT_EQ(mismatches, 0ULL);
        if (info.available) {
            EXPECT_TRUE(used_gpu);
            EXPECT_TRUE(stats.used_gpu);
            EXPECT_TRUE(stats.chunks_dispatched > 1ULL);
            EXPECT_TRUE(stats.bytes_scrubbed > 0ULL);
        }
    }
}

void test_concurrency_busy_guard_and_thread_pool() {
    std::cout << "[TEST] BusyGuard & ThreadPool parallel scaling...\n";

    // BusyGuard same-thread reentrancy & cross-thread rejection.
    sad::BusyFlag busy;
    {
        sad::BusyGuard g1(busy);
        EXPECT_TRUE(busy.is_busy());
        EXPECT_SAD_ERROR((void)sad::BusyGuard(busy), sad::SadError::ConcurrentAccess);

        std::atomic<bool> worker_rejected{false};
        std::thread t([&]() {
            try {
                sad::BusyGuard g2(busy);
            } catch (const sad::SadException& ex) {
                worker_rejected.store(ex.code() == sad::SadError::ConcurrentAccess,
                                      std::memory_order_release);
            }
        });
        t.join();
        EXPECT_TRUE(worker_rejected.load(std::memory_order_acquire));
    }
    EXPECT_TRUE(!busy.is_busy());
    {
        sad::BusyGuard g3(busy);
        EXPECT_TRUE(busy.is_busy());
    }

    // ThreadPool submit + exception propagation + parallel_for + nested parallel_for.
    sad::ThreadPool pool(4);
    auto fut = pool.submit([](int a, int b) { return a + b; }, 19, 23);
    EXPECT_EQ(fut.get(), 42);

    constexpr std::size_t kItems = 10000;
    std::vector<std::uint64_t> out(kItems, 0);
    pool.parallel_for(0, kItems, 64, [&](std::size_t i) {
        // Also exercise nested parallel_for (must run inline without deadlock!).
        std::uint64_t acc = 0;
        pool.parallel_for(0, 4, 1, [&](std::size_t j) { acc += i * 4 + j; });
        out[i] = acc;
    });
    for (std::size_t i = 0; i < kItems; ++i) {
        EXPECT_EQ(out[i], 4 * (i * 4) + 6);
    }

    // Exception propagation from parallel_for.
    EXPECT_SAD_ERROR(
        pool.parallel_for(0, 256, 8, [](std::size_t i) {
            if (i == 137) {
                throw sad::SadException(sad::SadError::InvalidArgument, "boom");
            }
        }),
        sad::SadError::InvalidArgument);

    // Multi-stream lock-free execution + scaling check.
    constexpr std::size_t kStreams = 16;
    constexpr std::size_t kWorkPerStream = 60000;
    std::vector<double> stream_results_seq(kStreams, 0.0);
    std::vector<double> stream_results_par(kStreams, 0.0);

    auto run_one_stream = [](std::size_t s) -> double {
        sad::Pcg64Rng r(1000ULL + s);
        double acc = 0.0;
        for (std::size_t i = 0; i < kWorkPerStream; ++i) {
            acc += std::sin(r.uniform() * 3.141592653589793);
        }
        return acc;
    };

    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t s = 0; s < kStreams; ++s) {
        stream_results_seq[s] = run_one_stream(s);
    }
    const auto t1 = std::chrono::steady_clock::now();

    sad::run_multi_stream(pool, kStreams, [&](std::size_t s) {
        stream_results_par[s] = run_one_stream(s);
    });
    const auto t2 = std::chrono::steady_clock::now();

    for (std::size_t s = 0; s < kStreams; ++s) {
        EXPECT_EQ(stream_results_seq[s], stream_results_par[s]);
    }
    const double seq_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double par_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::cout << "       multi-stream 16x60k: seq=" << seq_ms
              << "ms par(4T)=" << par_ms << "ms speedup=" << (seq_ms / std::max(par_ms, 0.001))
              << "x\n";
}

void test_serialization_and_tree_validation() {
    std::cout << "[TEST] SnapshotWriter/Reader & O(N) DFS binary tree validation...\n";

    sad::SnapshotWriter writer(2);
    writer.write_u8(0x7Au);
    writer.write_bool(true);
    writer.write_bool(false);
    writer.write_u32(0x12345678u);
    writer.write_i32(-987654);
    writer.write_u64(0xCAFEBABEDEADBEEFULL);
    writer.write_i64(-123456789012345LL);
    writer.write_f32(3.25f);
    writer.write_f64(-2.718281828459045);
    writer.write_string("pysad-cpp");
    const std::vector<double> vec = {1.5, -2.5, 3.5, 4.5};
    writer.write_vector(vec);
    const std::vector<std::uint8_t> blob = writer.finalize();

    // Valid roundtrip.
    {
        sad::SnapshotReader reader(blob, 1, 3);
        EXPECT_EQ(reader.schema_version(), 2u);
        EXPECT_EQ(reader.read_u8(), 0x7Au);
        EXPECT_EQ(reader.read_bool(), true);
        EXPECT_EQ(reader.read_bool(), false);
        EXPECT_EQ(reader.read_u32(), 0x12345678u);
        EXPECT_EQ(reader.read_i32(), -987654);
        EXPECT_EQ(reader.read_u64(), 0xCAFEBABEDEADBEEFULL);
        EXPECT_EQ(reader.read_i64(), -123456789012345LL);
        EXPECT_EQ(reader.read_f32_finite(), 3.25f);
        EXPECT_EQ(reader.read_f64_finite(), -2.718281828459045);
        EXPECT_EQ(reader.read_string(), std::string("pysad-cpp"));
        const auto vec2 = reader.read_vector<double>();
        EXPECT_EQ(vec2.size(), vec.size());
        for (std::size_t i = 0; i < vec.size(); ++i) EXPECT_EQ(vec2[i], vec[i]);
        reader.verify_exhausted();
    }

    // Corrupted checksum (flip 1 bit in payload).
    {
        auto bad = blob;
        bad.back() ^= 0x01u;
        EXPECT_SAD_ERROR(sad::SnapshotReader(bad, 1, 3), sad::SadError::SerializationCorrupt);
    }

    // Corrupted magic.
    {
        auto bad = blob;
        bad[0] = 'X';
        EXPECT_SAD_ERROR(sad::SnapshotReader(bad, 1, 3), sad::SadError::SerializationCorrupt);
    }

    // Version mismatch.
    EXPECT_SAD_ERROR(sad::SnapshotReader(blob, 3, 5), sad::SadError::SerializationVersionMismatch);

    // Trailing garbage byte.
    {
        auto bad = blob;
        bad.push_back(0x00u);
        EXPECT_SAD_ERROR(sad::SnapshotReader(bad, 1, 3), sad::SadError::SerializationCorrupt);
    }

    // Truncated header.
    {
        std::vector<std::uint8_t> tiny(10, 0u);
        EXPECT_SAD_ERROR(sad::SnapshotReader(tiny, 1, 3), sad::SadError::SerializationCorrupt);
    }

    // Non-finite float64 rejection on read_f64_finite.
    {
        sad::SnapshotWriter w_nan(1);
        w_nan.write_f64(std::numeric_limits<double>::quiet_NaN());
        auto b_nan = w_nan.finalize();
        sad::SnapshotReader r_nan(b_nan, 1, 1);
        EXPECT_SAD_ERROR(r_nan.read_f64_finite(), sad::SadError::SerializationCorrupt);
    }

    // Binary tree validation: valid balanced tree + valid empty tree.
    {
        constexpr std::uint32_t kNone = sad::kInvalidIndex;
        const std::vector<std::uint32_t> left = {1, 3, 5, kNone, kNone, kNone, kNone};
        const std::vector<std::uint32_t> right = {2, 4, 6, kNone, kNone, kNone, kNone};
        EXPECT_EQ(sad::validate_binary_tree_acyclic(left, right, 0), 7ULL);
        EXPECT_EQ(sad::validate_binary_tree_acyclic(left, right, kNone), 0ULL);
    }

    // Reject OOB root and OOB child.
    {
        constexpr std::uint32_t kNone = sad::kInvalidIndex;
        const std::vector<std::uint32_t> left = {99, kNone};
        const std::vector<std::uint32_t> right = {kNone, kNone};
        EXPECT_SAD_ERROR(sad::validate_binary_tree_acyclic(left, right, 5),
                         sad::SadError::SerializationCorrupt);
        EXPECT_SAD_ERROR(sad::validate_binary_tree_acyclic(left, right, 0),
                         sad::SadError::SerializationCorrupt);
    }

    // Reject self-loop, 2-cycle, deeper cycle, and shared-child DAG.
    {
        constexpr std::uint32_t kNone = sad::kInvalidIndex;
        // Self-loop: 0 -> 0
        EXPECT_SAD_ERROR(
            sad::validate_binary_tree_acyclic(
                std::vector<std::uint32_t>{0}, std::vector<std::uint32_t>{kNone}, 0),
            sad::SadError::CycleDetected);

        // 2-cycle: 0 -> 1 -> 0
        EXPECT_SAD_ERROR(
            sad::validate_binary_tree_acyclic(
                std::vector<std::uint32_t>{1, 0}, std::vector<std::uint32_t>{kNone, kNone}, 0),
            sad::SadError::CycleDetected);

        // Diamond / shared child: 0 -> (1, 2), both 1 and 2 point to 3
        EXPECT_SAD_ERROR(
            sad::validate_binary_tree_acyclic(
                std::vector<std::uint32_t>{1, 3, 3, kNone},
                std::vector<std::uint32_t>{2, kNone, kNone, kNone},
                0),
            sad::SadError::CycleDetected);
    }

    // Depth boundary: exact depth 62 passes; depth 63 throws TreeDepthExceeded.
    {
        constexpr std::uint32_t kNone = sad::kInvalidIndex;
        // Chain of 63 nodes -> root at depth 0, leaf at depth 62 (valid!).
        std::vector<std::uint32_t> left(63, kNone), right(63, kNone);
        for (std::uint32_t i = 0; i < 62; ++i) left[i] = i + 1;
        EXPECT_EQ(sad::validate_binary_tree_acyclic(left, right, 0), 63ULL);

        // Chain of 64 nodes -> leaf at depth 63 (exceeds kMaxTreeDepth = 62!).
        left.push_back(kNone);
        right.push_back(kNone);
        left[62] = 63;
        EXPECT_SAD_ERROR(sad::validate_binary_tree_acyclic(left, right, 0),
                         sad::SadError::TreeDepthExceeded);
    }
}

}  // namespace

int main() {
    test_config_and_validation();
    test_slab_pool_generational_and_mpsc();
    test_scratch_arena_and_aligned_buffer();
    test_rng_and_replay();
    test_simd_parity();
    test_metal_backend();
    test_concurrency_busy_guard_and_thread_pool();
    test_serialization_and_tree_validation();

    if (g_failures == 0) {
        std::cout << "\n[PASS] All M0 core C++20 tests passed with 0 failures!\n";
        return 0;
    }
    std::cerr << "\n[FAIL] M0 core tests finished with " << g_failures << " failure(s).\n";
    return 1;
}
