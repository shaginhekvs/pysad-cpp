#pragma once

#include <sad/config.hpp>

#include <cstddef>
#include <cstdint>

namespace sad {

enum class SimdMode : std::uint8_t {
    Auto = 0,
    Scalar = 1,
    Neon = 2,
    Avx2 = 3,
    Avx512 = 4,
    Accelerate = 5
};

[[nodiscard]] constexpr const char* simd_mode_name(SimdMode mode) noexcept {
    switch (mode) {
        case SimdMode::Auto: return "Auto";
        case SimdMode::Scalar: return "Scalar";
        case SimdMode::Neon: return "Neon";
        case SimdMode::Avx2: return "Avx2";
        case SimdMode::Avx512: return "Avx512";
        case SimdMode::Accelerate: return "Accelerate";
    }
    return "Unknown";
}

[[nodiscard]] bool is_simd_mode_supported(SimdMode mode) noexcept;
[[nodiscard]] SimdMode detect_cpu_simd_mode() noexcept;
void set_simd_mode(SimdMode mode);
[[nodiscard]] SimdMode configured_simd_mode() noexcept;
[[nodiscard]] SimdMode active_simd_mode() noexcept;

class ScopedSimdMode {
public:
    explicit ScopedSimdMode(SimdMode mode) : previous_(configured_simd_mode()) {
        set_simd_mode(mode);
    }
    ~ScopedSimdMode() noexcept {
        try {
            set_simd_mode(previous_);
        } catch (...) {
        }
    }
    ScopedSimdMode(const ScopedSimdMode&) = delete;
    ScopedSimdMode& operator=(const ScopedSimdMode&) = delete;

private:
    SimdMode previous_;
};

// Strict IEEE-754 float64 kernels (compiled without -ffast-math).

[[nodiscard]] double dot_f64(const double* a, const double* b, std::size_t n) noexcept;

[[nodiscard]] double l2_sq_f64(const double* a, const double* b, std::size_t n) noexcept;

// Computes y[rows] = A[rows, cols] * x[cols] (row-major).
void matvec_f64(
    const double* A,
    const double* x,
    double* y,
    std::size_t rows,
    std::size_t cols) noexcept;

// Computes Y[B, M] = X[B, D] * W[M, D]^T (row-major).
void matmul_nt_f64(
    const double* X,
    const double* W,
    double* Y,
    std::size_t B,
    std::size_t M,
    std::size_t D) noexcept;

// For each query b in [0, B), counts window points w in [0, W) with
// ||queries[b] - window[w]||_2^2 <= radius_sq.
void batch_cdist_count_le_f64(
    const double* window,
    std::size_t W,
    const double* queries,
    std::size_t B,
    std::size_t D,
    double radius_sq,
    std::uint32_t* out_counts);

}  // namespace sad
