#include <sad/simd.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define SAD_HAS_NEON 1
#else
#define SAD_HAS_NEON 0
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(__AVX2__) && defined(__FMA__)
#define SAD_HAS_AVX2 1
#else
#define SAD_HAS_AVX2 0
#endif
#if defined(__AVX512F__)
#define SAD_HAS_AVX512 1
#else
#define SAD_HAS_AVX512 0
#endif
#else
#define SAD_HAS_AVX2 0
#define SAD_HAS_AVX512 0
#endif

#if defined(__APPLE__)
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#define SAD_HAS_ACCELERATE 1
#else
#define SAD_HAS_ACCELERATE 0
#endif

namespace sad {

namespace {

std::atomic<SimdMode> g_simd_mode{SimdMode::Auto};

// ============================================================================
// Scalar Kernels (Strict IEEE-754 float64)
// ============================================================================

double dot_f64_scalar(const double* a, const double* b, std::size_t n) noexcept {
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

double l2_sq_f64_scalar(const double* a, const double* b, std::size_t n) noexcept {
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = a[i] - b[i];
        acc += d * d;
    }
    return acc;
}

void matvec_f64_scalar(
    const double* A,
    const double* x,
    double* y,
    std::size_t rows,
    std::size_t cols) noexcept {
    for (std::size_t r = 0; r < rows; ++r) {
        y[r] = dot_f64_scalar(A + r * cols, x, cols);
    }
}

void matmul_nt_f64_scalar(
    const double* X,
    const double* W,
    double* Y,
    std::size_t B,
    std::size_t M,
    std::size_t D) noexcept {
    for (std::size_t b = 0; b < B; ++b) {
        const double* xb = X + b * D;
        double* yb = Y + b * M;
        for (std::size_t m = 0; m < M; ++m) {
            yb[m] = dot_f64_scalar(xb, W + m * D, D);
        }
    }
}

// ============================================================================
// ARM64 NEON Kernels (IEEE-754 float64 with FMA)
// ============================================================================

#if SAD_HAS_NEON

double dot_f64_neon(const double* a, const double* b, std::size_t n) noexcept {
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    float64x2_t acc2 = vdupq_n_f64(0.0);
    float64x2_t acc3 = vdupq_n_f64(0.0);

    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + i + 0), vld1q_f64(b + i + 0));
        acc1 = vfmaq_f64(acc1, vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
        acc2 = vfmaq_f64(acc2, vld1q_f64(a + i + 4), vld1q_f64(b + i + 4));
        acc3 = vfmaq_f64(acc3, vld1q_f64(a + i + 6), vld1q_f64(b + i + 6));
    }
    acc0 = vaddq_f64(vaddq_f64(acc0, acc1), vaddq_f64(acc2, acc3));
    for (; i + 2 <= n; i += 2) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + i), vld1q_f64(b + i));
    }
    double sum = vaddvq_f64(acc0);
    if (i < n) {
        sum = std::fma(a[i], b[i], sum);
    }
    return sum;
}

double l2_sq_f64_neon(const double* a, const double* b, std::size_t n) noexcept {
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    float64x2_t acc2 = vdupq_n_f64(0.0);
    float64x2_t acc3 = vdupq_n_f64(0.0);

    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const float64x2_t d0 = vsubq_f64(vld1q_f64(a + i + 0), vld1q_f64(b + i + 0));
        const float64x2_t d1 = vsubq_f64(vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
        const float64x2_t d2 = vsubq_f64(vld1q_f64(a + i + 4), vld1q_f64(b + i + 4));
        const float64x2_t d3 = vsubq_f64(vld1q_f64(a + i + 6), vld1q_f64(b + i + 6));
        acc0 = vfmaq_f64(acc0, d0, d0);
        acc1 = vfmaq_f64(acc1, d1, d1);
        acc2 = vfmaq_f64(acc2, d2, d2);
        acc3 = vfmaq_f64(acc3, d3, d3);
    }
    acc0 = vaddq_f64(vaddq_f64(acc0, acc1), vaddq_f64(acc2, acc3));
    for (; i + 2 <= n; i += 2) {
        const float64x2_t d = vsubq_f64(vld1q_f64(a + i), vld1q_f64(b + i));
        acc0 = vfmaq_f64(acc0, d, d);
    }
    double sum = vaddvq_f64(acc0);
    if (i < n) {
        const double d = a[i] - b[i];
        sum = std::fma(d, d, sum);
    }
    return sum;
}

void matvec_f64_neon(
    const double* A,
    const double* x,
    double* y,
    std::size_t rows,
    std::size_t cols) noexcept {
    std::size_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        const double* a0 = A + (r + 0) * cols;
        const double* a1 = A + (r + 1) * cols;
        const double* a2 = A + (r + 2) * cols;
        const double* a3 = A + (r + 3) * cols;
        float64x2_t s0 = vdupq_n_f64(0.0);
        float64x2_t s1 = vdupq_n_f64(0.0);
        float64x2_t s2 = vdupq_n_f64(0.0);
        float64x2_t s3 = vdupq_n_f64(0.0);
        std::size_t c = 0;
        for (; c + 2 <= cols; c += 2) {
            const float64x2_t xv = vld1q_f64(x + c);
            s0 = vfmaq_f64(s0, vld1q_f64(a0 + c), xv);
            s1 = vfmaq_f64(s1, vld1q_f64(a1 + c), xv);
            s2 = vfmaq_f64(s2, vld1q_f64(a2 + c), xv);
            s3 = vfmaq_f64(s3, vld1q_f64(a3 + c), xv);
        }
        double r0 = vaddvq_f64(s0);
        double r1 = vaddvq_f64(s1);
        double r2 = vaddvq_f64(s2);
        double r3 = vaddvq_f64(s3);
        if (c < cols) {
            const double xc = x[c];
            r0 = std::fma(a0[c], xc, r0);
            r1 = std::fma(a1[c], xc, r1);
            r2 = std::fma(a2[c], xc, r2);
            r3 = std::fma(a3[c], xc, r3);
        }
        y[r + 0] = r0;
        y[r + 1] = r1;
        y[r + 2] = r2;
        y[r + 3] = r3;
    }
    for (; r < rows; ++r) {
        y[r] = dot_f64_neon(A + r * cols, x, cols);
    }
}

void matmul_nt_f64_neon(
    const double* X,
    const double* W,
    double* Y,
    std::size_t B,
    std::size_t M,
    std::size_t D) noexcept {
    constexpr std::size_t kTileB = 32;
    constexpr std::size_t kTileM = 32;
    for (std::size_t b0 = 0; b0 < B; b0 += kTileB) {
        const std::size_t b_end = std::min(b0 + kTileB, B);
        for (std::size_t m0 = 0; m0 < M; m0 += kTileM) {
            const std::size_t m_end = std::min(m0 + kTileM, M);
            for (std::size_t b = b0; b < b_end; ++b) {
                const double* xb = X + b * D;
                double* yb = Y + b * M;
                std::size_t m = m0;
                for (; m + 4 <= m_end; m += 4) {
                    const double* w0 = W + (m + 0) * D;
                    const double* w1 = W + (m + 1) * D;
                    const double* w2 = W + (m + 2) * D;
                    const double* w3 = W + (m + 3) * D;
                    float64x2_t s0 = vdupq_n_f64(0.0);
                    float64x2_t s1 = vdupq_n_f64(0.0);
                    float64x2_t s2 = vdupq_n_f64(0.0);
                    float64x2_t s3 = vdupq_n_f64(0.0);
                    std::size_t d = 0;
                    for (; d + 2 <= D; d += 2) {
                        const float64x2_t xv = vld1q_f64(xb + d);
                        s0 = vfmaq_f64(s0, xv, vld1q_f64(w0 + d));
                        s1 = vfmaq_f64(s1, xv, vld1q_f64(w1 + d));
                        s2 = vfmaq_f64(s2, xv, vld1q_f64(w2 + d));
                        s3 = vfmaq_f64(s3, xv, vld1q_f64(w3 + d));
                    }
                    double r0 = vaddvq_f64(s0);
                    double r1 = vaddvq_f64(s1);
                    double r2 = vaddvq_f64(s2);
                    double r3 = vaddvq_f64(s3);
                    if (d < D) {
                        const double xd = xb[d];
                        r0 = std::fma(xd, w0[d], r0);
                        r1 = std::fma(xd, w1[d], r1);
                        r2 = std::fma(xd, w2[d], r2);
                        r3 = std::fma(xd, w3[d], r3);
                    }
                    yb[m + 0] = r0;
                    yb[m + 1] = r1;
                    yb[m + 2] = r2;
                    yb[m + 3] = r3;
                }
                for (; m < m_end; ++m) {
                    yb[m] = dot_f64_neon(xb, W + m * D, D);
                }
            }
        }
    }
}

#endif  // SAD_HAS_NEON

// ============================================================================
// x86 AVX2 / AVX-512 Kernels
// ============================================================================

#if SAD_HAS_AVX2

double hsum256_pd(__m256d v) noexcept {
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d hi = _mm256_extractf128_pd(v, 1);
    const __m128d sum2 = _mm_add_pd(lo, hi);
    const __m128d hi64 = _mm_unpackhi_pd(sum2, sum2);
    return _mm_cvtsd_f64(_mm_add_sd(sum2, hi64));
}

double dot_f64_avx2(const double* a, const double* b, std::size_t n) noexcept {
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 0), _mm256_loadu_pd(b + i + 0), acc0);
        acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4), acc1);
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    for (; i + 4 <= n; i += 4) {
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), acc0);
    }
    double sum = hsum256_pd(acc0);
    for (; i < n; ++i) {
        sum = std::fma(a[i], b[i], sum);
    }
    return sum;
}

double l2_sq_f64_avx2(const double* a, const double* b, std::size_t n) noexcept {
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i + 0), _mm256_loadu_pd(b + i + 0));
        const __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4));
        acc0 = _mm256_fmadd_pd(d0, d0, acc0);
        acc1 = _mm256_fmadd_pd(d1, d1, acc1);
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    for (; i + 4 <= n; i += 4) {
        const __m256d d = _mm256_sub_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i));
        acc0 = _mm256_fmadd_pd(d, d, acc0);
    }
    double sum = hsum256_pd(acc0);
    for (; i < n; ++i) {
        const double d = a[i] - b[i];
        sum = std::fma(d, d, sum);
    }
    return sum;
}

void matvec_f64_avx2(
    const double* A, const double* x, double* y, std::size_t rows, std::size_t cols) noexcept {
    for (std::size_t r = 0; r < rows; ++r) {
        y[r] = dot_f64_avx2(A + r * cols, x, cols);
    }
}

void matmul_nt_f64_avx2(
    const double* X, const double* W, double* Y, std::size_t B, std::size_t M, std::size_t D) noexcept {
    for (std::size_t b = 0; b < B; ++b) {
        const double* xb = X + b * D;
        double* yb = Y + b * M;
        for (std::size_t m = 0; m < M; ++m) {
            yb[m] = dot_f64_avx2(xb, W + m * D, D);
        }
    }
}

#endif  // SAD_HAS_AVX2

#if SAD_HAS_AVX512

double dot_f64_avx512(const double* a, const double* b, std::size_t n) noexcept {
    __m512d acc0 = _mm512_setzero_pd();
    __m512d acc1 = _mm512_setzero_pd();
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i + 0), _mm512_loadu_pd(b + i + 0), acc0);
        acc1 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i + 8), _mm512_loadu_pd(b + i + 8), acc1);
    }
    acc0 = _mm512_add_pd(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i), _mm512_loadu_pd(b + i), acc0);
    }
    double sum = _mm512_reduce_add_pd(acc0);
    for (; i < n; ++i) {
        sum = std::fma(a[i], b[i], sum);
    }
    return sum;
}

double l2_sq_f64_avx512(const double* a, const double* b, std::size_t n) noexcept {
    __m512d acc0 = _mm512_setzero_pd();
    __m512d acc1 = _mm512_setzero_pd();
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512d d0 = _mm512_sub_pd(_mm512_loadu_pd(a + i + 0), _mm512_loadu_pd(b + i + 0));
        const __m512d d1 = _mm512_sub_pd(_mm512_loadu_pd(a + i + 8), _mm512_loadu_pd(b + i + 8));
        acc0 = _mm512_fmadd_pd(d0, d0, acc0);
        acc1 = _mm512_fmadd_pd(d1, d1, acc1);
    }
    acc0 = _mm512_add_pd(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        const __m512d d = _mm512_sub_pd(_mm512_loadu_pd(a + i), _mm512_loadu_pd(b + i));
        acc0 = _mm512_fmadd_pd(d, d, acc0);
    }
    double sum = _mm512_reduce_add_pd(acc0);
    for (; i < n; ++i) {
        const double d = a[i] - b[i];
        sum = std::fma(d, d, sum);
    }
    return sum;
}

void matvec_f64_avx512(
    const double* A, const double* x, double* y, std::size_t rows, std::size_t cols) noexcept {
    for (std::size_t r = 0; r < rows; ++r) {
        y[r] = dot_f64_avx512(A + r * cols, x, cols);
    }
}

void matmul_nt_f64_avx512(
    const double* X, const double* W, double* Y, std::size_t B, std::size_t M, std::size_t D) noexcept {
    for (std::size_t b = 0; b < B; ++b) {
        const double* xb = X + b * D;
        double* yb = Y + b * M;
        for (std::size_t m = 0; m < M; ++m) {
            yb[m] = dot_f64_avx512(xb, W + m * D, D);
        }
    }
}

#endif  // SAD_HAS_AVX512

// ============================================================================
// Apple Accelerate Kernels (vDSP + BLAS AMX, strict float64)
// ============================================================================

#if SAD_HAS_ACCELERATE

bool fits_cblas_int(std::size_t v) noexcept {
    return v <= static_cast<std::size_t>(std::numeric_limits<int>::max());
}

double dot_f64_accelerate(const double* a, const double* b, std::size_t n) noexcept {
    if (n == 0) {
        return 0.0;
    }
    double out = 0.0;
    vDSP_dotprD(a, 1, b, 1, &out, static_cast<vDSP_Length>(n));
    return out;
}

double l2_sq_f64_accelerate(const double* a, const double* b, std::size_t n) noexcept {
    if (n == 0) {
        return 0.0;
    }
    double out = 0.0;
    vDSP_distancesqD(a, 1, b, 1, &out, static_cast<vDSP_Length>(n));
    return out;
}

void matvec_f64_accelerate(
    const double* A,
    const double* x,
    double* y,
    std::size_t rows,
    std::size_t cols) noexcept {
    if (rows == 0) {
        return;
    }
    if (cols == 0) {
        std::memset(y, 0, rows * sizeof(double));
        return;
    }
    if (fits_cblas_int(rows) && fits_cblas_int(cols)) {
        cblas_dgemv(
            CblasRowMajor,
            CblasNoTrans,
            static_cast<int>(rows),
            static_cast<int>(cols),
            1.0,
            A,
            static_cast<int>(cols),
            x,
            1,
            0.0,
            y,
            1);
        return;
    }
#if SAD_HAS_NEON
    matvec_f64_neon(A, x, y, rows, cols);
#else
    matvec_f64_scalar(A, x, y, rows, cols);
#endif
}

void matmul_nt_f64_accelerate(
    const double* X,
    const double* W,
    double* Y,
    std::size_t B,
    std::size_t M,
    std::size_t D) noexcept {
    if (B == 0 || M == 0) {
        return;
    }
    if (D == 0) {
        std::memset(Y, 0, B * M * sizeof(double));
        return;
    }
    if (fits_cblas_int(B) && fits_cblas_int(M) && fits_cblas_int(D)) {
        cblas_dgemm(
            CblasRowMajor,
            CblasNoTrans,
            CblasTrans,
            static_cast<int>(B),
            static_cast<int>(M),
            static_cast<int>(D),
            1.0,
            X,
            static_cast<int>(D),
            W,
            static_cast<int>(D),
            0.0,
            Y,
            static_cast<int>(M));
        return;
    }
#if SAD_HAS_NEON
    matmul_nt_f64_neon(X, W, Y, B, M, D);
#else
    matmul_nt_f64_scalar(X, W, Y, B, M, D);
#endif
}

// AMX-accelerated batched squared distance sweep with exact boundary re-evaluation
// so catastrophic cancellation in ||q||^2 + ||w||^2 - 2 q.w can never flip a threshold decision.
void batch_cdist_count_le_f64_accelerate(
    const double* window,
    std::size_t W,
    const double* queries,
    std::size_t B,
    std::size_t D,
    double radius_sq,
    std::uint32_t* out_counts) {
    std::memset(out_counts, 0, B * sizeof(std::uint32_t));
    if (W == 0 || B == 0) {
        return;
    }

    std::vector<double> norm_w(W);
    for (std::size_t w = 0; w < W; ++w) {
        norm_w[w] = dot_f64_accelerate(window + w * D, window + w * D, D);
    }
    std::vector<double> norm_q(B);
    for (std::size_t b = 0; b < B; ++b) {
        norm_q[b] = dot_f64_accelerate(queries + b * D, queries + b * D, D);
    }

    constexpr std::size_t kChunkB = 64;
    constexpr std::size_t kChunkW = 256;
    std::vector<double> gram(std::min(B, kChunkB) * std::min(W, kChunkW));

    for (std::size_t b0 = 0; b0 < B; b0 += kChunkB) {
        const std::size_t bc = std::min(kChunkB, B - b0);
        for (std::size_t w0 = 0; w0 < W; w0 += kChunkW) {
            const std::size_t wc = std::min(kChunkW, W - w0);
            matmul_nt_f64_accelerate(
                queries + b0 * D,
                window + w0 * D,
                gram.data(),
                bc,
                wc,
                D);
            for (std::size_t bi = 0; bi < bc; ++bi) {
                const std::size_t b = b0 + bi;
                const double nq = norm_q[b];
                const double* grow = gram.data() + bi * wc;
                std::uint32_t cnt = out_counts[b];
                for (std::size_t wi = 0; wi < wc; ++wi) {
                    const std::size_t w = w0 + wi;
                    const double nw = norm_w[w];
                    double dsq = nq + nw - 2.0 * grow[wi];
                    const double tol = 1e-9 * (nq + nw + 1.0);
                    if (std::abs(dsq - radius_sq) <= tol || !std::isfinite(dsq)) {
                        dsq = l2_sq_f64_scalar(queries + b * D, window + w * D, D);
                    }
                    if (dsq <= radius_sq) {
                        ++cnt;
                    }
                }
                out_counts[b] = cnt;
            }
        }
    }
}

#endif  // SAD_HAS_ACCELERATE

}  // namespace

bool is_simd_mode_supported(SimdMode mode) noexcept {
    switch (mode) {
        case SimdMode::Auto:
        case SimdMode::Scalar:
            return true;
        case SimdMode::Neon:
            return SAD_HAS_NEON != 0;
        case SimdMode::Avx2:
            return SAD_HAS_AVX2 != 0;
        case SimdMode::Avx512:
            return SAD_HAS_AVX512 != 0;
        case SimdMode::Accelerate:
            return SAD_HAS_ACCELERATE != 0;
    }
    return false;
}

SimdMode detect_cpu_simd_mode() noexcept {
#if SAD_HAS_ACCELERATE
    return SimdMode::Accelerate;
#elif SAD_HAS_AVX512
    return SimdMode::Avx512;
#elif SAD_HAS_AVX2
    return SimdMode::Avx2;
#elif SAD_HAS_NEON
    return SimdMode::Neon;
#else
    return SimdMode::Scalar;
#endif
}

void set_simd_mode(SimdMode mode) {
    if (!is_simd_mode_supported(mode)) {
        throw SadException(
            SadError::BackendUnavailable,
            std::string("SIMD mode not supported on this build/CPU: ") + simd_mode_name(mode));
    }
    g_simd_mode.store(mode, std::memory_order_release);
}

SimdMode configured_simd_mode() noexcept {
    return g_simd_mode.load(std::memory_order_acquire);
}

SimdMode active_simd_mode() noexcept {
    const SimdMode cfg = configured_simd_mode();
    return cfg == SimdMode::Auto ? detect_cpu_simd_mode() : cfg;
}

double dot_f64(const double* a, const double* b, std::size_t n) noexcept {
    if (n == 0) {
        return 0.0;
    }
    const SimdMode cfg = configured_simd_mode();
    const SimdMode mode = (cfg == SimdMode::Auto) ? detect_cpu_simd_mode() : cfg;
    switch (mode) {
        case SimdMode::Scalar:
            return dot_f64_scalar(a, b, n);
        case SimdMode::Neon:
#if SAD_HAS_NEON
            return dot_f64_neon(a, b, n);
#else
            return dot_f64_scalar(a, b, n);
#endif
        case SimdMode::Avx2:
#if SAD_HAS_AVX2
            return dot_f64_avx2(a, b, n);
#else
            return dot_f64_scalar(a, b, n);
#endif
        case SimdMode::Avx512:
#if SAD_HAS_AVX512
            return dot_f64_avx512(a, b, n);
#else
            return dot_f64_scalar(a, b, n);
#endif
        case SimdMode::Accelerate:
#if SAD_HAS_ACCELERATE
            // When Auto, keep tiny vectors in NEON to avoid vDSP call overhead;
            // when explicitly forced to Accelerate, always call vDSP.
            if (cfg == SimdMode::Auto && n < 512) {
#if SAD_HAS_NEON
                return dot_f64_neon(a, b, n);
#endif
            }
            return dot_f64_accelerate(a, b, n);
#else
            return dot_f64_scalar(a, b, n);
#endif
        case SimdMode::Auto:
            break;
    }
    return dot_f64_scalar(a, b, n);
}

double l2_sq_f64(const double* a, const double* b, std::size_t n) noexcept {
    if (n == 0) {
        return 0.0;
    }
    const SimdMode cfg = configured_simd_mode();
    const SimdMode mode = (cfg == SimdMode::Auto) ? detect_cpu_simd_mode() : cfg;
    switch (mode) {
        case SimdMode::Scalar:
            return l2_sq_f64_scalar(a, b, n);
        case SimdMode::Neon:
#if SAD_HAS_NEON
            return l2_sq_f64_neon(a, b, n);
#else
            return l2_sq_f64_scalar(a, b, n);
#endif
        case SimdMode::Avx2:
#if SAD_HAS_AVX2
            return l2_sq_f64_avx2(a, b, n);
#else
            return l2_sq_f64_scalar(a, b, n);
#endif
        case SimdMode::Avx512:
#if SAD_HAS_AVX512
            return l2_sq_f64_avx512(a, b, n);
#else
            return l2_sq_f64_scalar(a, b, n);
#endif
        case SimdMode::Accelerate:
#if SAD_HAS_ACCELERATE
            if (cfg == SimdMode::Auto && n < 512) {
#if SAD_HAS_NEON
                return l2_sq_f64_neon(a, b, n);
#endif
            }
            return l2_sq_f64_accelerate(a, b, n);
#else
            return l2_sq_f64_scalar(a, b, n);
#endif
        case SimdMode::Auto:
            break;
    }
    return l2_sq_f64_scalar(a, b, n);
}

void matvec_f64(
    const double* A,
    const double* x,
    double* y,
    std::size_t rows,
    std::size_t cols) noexcept {
    if (rows == 0) {
        return;
    }
    if (cols == 0) {
        std::memset(y, 0, rows * sizeof(double));
        return;
    }
    const SimdMode cfg = configured_simd_mode();
    const SimdMode mode = (cfg == SimdMode::Auto) ? detect_cpu_simd_mode() : cfg;
    switch (mode) {
        case SimdMode::Scalar:
            matvec_f64_scalar(A, x, y, rows, cols);
            return;
        case SimdMode::Neon:
#if SAD_HAS_NEON
            matvec_f64_neon(A, x, y, rows, cols);
            return;
#else
            matvec_f64_scalar(A, x, y, rows, cols);
            return;
#endif
        case SimdMode::Avx2:
#if SAD_HAS_AVX2
            matvec_f64_avx2(A, x, y, rows, cols);
            return;
#else
            matvec_f64_scalar(A, x, y, rows, cols);
            return;
#endif
        case SimdMode::Avx512:
#if SAD_HAS_AVX512
            matvec_f64_avx512(A, x, y, rows, cols);
            return;
#else
            matvec_f64_scalar(A, x, y, rows, cols);
            return;
#endif
        case SimdMode::Accelerate:
#if SAD_HAS_ACCELERATE
            if (cfg == SimdMode::Auto && (rows * cols) < 4096) {
#if SAD_HAS_NEON
                matvec_f64_neon(A, x, y, rows, cols);
                return;
#endif
            }
            matvec_f64_accelerate(A, x, y, rows, cols);
            return;
#else
            matvec_f64_scalar(A, x, y, rows, cols);
            return;
#endif
        case SimdMode::Auto:
            break;
    }
    matvec_f64_scalar(A, x, y, rows, cols);
}

void matmul_nt_f64(
    const double* X,
    const double* W,
    double* Y,
    std::size_t B,
    std::size_t M,
    std::size_t D) noexcept {
    if (B == 0 || M == 0) {
        return;
    }
    if (D == 0) {
        std::memset(Y, 0, B * M * sizeof(double));
        return;
    }
    const SimdMode cfg = configured_simd_mode();
    const SimdMode mode = (cfg == SimdMode::Auto) ? detect_cpu_simd_mode() : cfg;
    switch (mode) {
        case SimdMode::Scalar:
            matmul_nt_f64_scalar(X, W, Y, B, M, D);
            return;
        case SimdMode::Neon:
#if SAD_HAS_NEON
            matmul_nt_f64_neon(X, W, Y, B, M, D);
            return;
#else
            matmul_nt_f64_scalar(X, W, Y, B, M, D);
            return;
#endif
        case SimdMode::Avx2:
#if SAD_HAS_AVX2
            matmul_nt_f64_avx2(X, W, Y, B, M, D);
            return;
#else
            matmul_nt_f64_scalar(X, W, Y, B, M, D);
            return;
#endif
        case SimdMode::Avx512:
#if SAD_HAS_AVX512
            matmul_nt_f64_avx512(X, W, Y, B, M, D);
            return;
#else
            matmul_nt_f64_scalar(X, W, Y, B, M, D);
            return;
#endif
        case SimdMode::Accelerate:
#if SAD_HAS_ACCELERATE
            if (cfg == SimdMode::Auto && (B * M * D) < 4096) {
#if SAD_HAS_NEON
                matmul_nt_f64_neon(X, W, Y, B, M, D);
                return;
#endif
            }
            matmul_nt_f64_accelerate(X, W, Y, B, M, D);
            return;
#else
            matmul_nt_f64_scalar(X, W, Y, B, M, D);
            return;
#endif
        case SimdMode::Auto:
            break;
    }
    matmul_nt_f64_scalar(X, W, Y, B, M, D);
}

void batch_cdist_count_le_f64(
    const double* window,
    std::size_t W,
    const double* queries,
    std::size_t B,
    std::size_t D,
    double radius_sq,
    std::uint32_t* out_counts) {
    if (B == 0) {
        return;
    }
    if (W == 0) {
        std::memset(out_counts, 0, B * sizeof(std::uint32_t));
        return;
    }

    const SimdMode cfg = configured_simd_mode();
    const SimdMode mode = (cfg == SimdMode::Auto) ? detect_cpu_simd_mode() : cfg;

#if SAD_HAS_ACCELERATE
    if (mode == SimdMode::Accelerate) {
        std::size_t total_work = 0;
        const bool work_ok = checked_mul3(B, W, D, total_work);
        if (cfg == SimdMode::Accelerate || (work_ok && B >= 8 && W >= 16 && total_work >= 16384)) {
            batch_cdist_count_le_f64_accelerate(window, W, queries, B, D, radius_sq, out_counts);
            return;
        }
    }
#endif

    for (std::size_t b = 0; b < B; ++b) {
        const double* qb = queries + b * D;
        std::uint32_t cnt = 0;
        for (std::size_t w = 0; w < W; ++w) {
            if (l2_sq_f64(qb, window + w * D, D) <= radius_sq) {
                ++cnt;
            }
        }
        out_counts[b] = cnt;
    }
}

}  // namespace sad
