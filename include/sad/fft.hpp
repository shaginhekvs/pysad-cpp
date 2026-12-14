#pragma once

#include <sad/config.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#if defined(__APPLE__)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#define SAD_FFT_HAS_ACCELERATE 1
#else
#define SAD_FFT_HAS_ACCELERATE 0
#endif

namespace sad {

namespace detail {

inline constexpr double kTwoPi = 6.283185307179586476925286766559005768;

// Portable Cooley-Tukey radix-2 iterative complex FFT.
// n must be a power of 2. If inverse is true, computes unnormalized inverse DFT
// (caller divides by n).
inline void cfft_radix2_inplace(std::complex<double>* data, std::size_t n, bool inverse) noexcept {
    if (n <= 1) {
        return;
    }

    // Bit-reversal permutation.
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1u;
        for (; (j & bit) != 0; bit >>= 1u) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(data[i], data[j]);
        }
    }

    const double sign = inverse ? 1.0 : -1.0;
    for (std::size_t len = 2; len <= n; len <<= 1u) {
        const std::size_t half = len >> 1u;
        const double angle = sign * kTwoPi / static_cast<double>(len);
        const std::complex<double> wlen(std::cos(angle), std::sin(angle));
        for (std::size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (std::size_t j = 0; j < half; ++j) {
                const std::complex<double> u = data[i + j];
                const std::complex<double> v = data[i + j + half] * w;
                data[i + j] = u + v;
                data[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }
}

#if SAD_FFT_HAS_ACCELERATE
class AccelerateFftCache {
public:
    static constexpr std::size_t kMaxLog2N = 28;

    static FFTSetupD get(std::size_t log2n) {
        if (log2n == 0 || log2n > kMaxLog2N) {
            throw SadException(SadError::InvalidArgument, "FFT log2n out of supported range");
        }
        static AccelerateFftCache cache;
        return cache.get_or_create(log2n);
    }

private:
    AccelerateFftCache() { setups_.fill(nullptr); }

    ~AccelerateFftCache() {
        for (FFTSetupD s : setups_) {
            if (s != nullptr) {
                vDSP_destroy_fftsetupD(s);
            }
        }
    }

    AccelerateFftCache(const AccelerateFftCache&) = delete;
    AccelerateFftCache& operator=(const AccelerateFftCache&) = delete;

    FFTSetupD get_or_create(std::size_t log2n) {
        std::lock_guard<std::mutex> lock(mu_);
        if (setups_[log2n] == nullptr) {
            setups_[log2n] = vDSP_create_fftsetupD(static_cast<vDSP_Length>(log2n), kFFTRadix2);
            if (setups_[log2n] == nullptr) {
                throw SadException(SadError::OutOfMemory, "vDSP_create_fftsetupD failed");
            }
        }
        return setups_[log2n];
    }

    std::mutex mu_;
    std::array<FFTSetupD, kMaxLog2N + 1> setups_{};
};
#endif

}  // namespace detail

// Smallest power of 2 >= n (returns 1 for n <= 1).
[[nodiscard]] inline std::size_t next_pow2(std::size_t n) noexcept {
    if (n <= 1) {
        return 1;
    }
    return std::bit_ceil(n);
}

// ============================================================================
// Portable Scalar Real-to-Complex FFT (NumPy np.fft.rfft / np.fft.irfft parity)
// ============================================================================

inline void rfft_f64_scalar(const double* in, std::size_t n, std::complex<double>* out) {
    if (in == nullptr || out == nullptr) {
        throw SadException(SadError::InvalidArgument, "rfft_f64_scalar null pointer");
    }
    if (!is_power_of_two(n)) {
        throw SadException(SadError::InvalidArgument, "rfft_f64_scalar requires power-of-2 n");
    }
    if (n == 1) {
        out[0] = std::complex<double>(in[0], 0.0);
        return;
    }
    if (n == 2) {
        out[0] = std::complex<double>(in[0] + in[1], 0.0);
        out[1] = std::complex<double>(in[0] - in[1], 0.0);
        return;
    }

    // Pack real signal of length n into complex signal of length n/2.
    const std::size_t half = n >> 1u;
    std::vector<std::complex<double>> buf(half);
    for (std::size_t i = 0; i < half; ++i) {
        buf[i] = std::complex<double>(in[2 * i], in[2 * i + 1]);
    }
    detail::cfft_radix2_inplace(buf.data(), half, false);

    // Unpack DC and Nyquist.
    out[0] = std::complex<double>(buf[0].real() + buf[0].imag(), 0.0);
    out[half] = std::complex<double>(buf[0].real() - buf[0].imag(), 0.0);

    // Unpack bins 1 .. half - 1.
    const double angle_step = -detail::kTwoPi / static_cast<double>(n);
    for (std::size_t k = 1; k < half; ++k) {
        const std::complex<double> zk = buf[k];
        const std::complex<double> znk = std::conj(buf[half - k]);
        const std::complex<double> even = 0.5 * (zk + znk);
        const std::complex<double> odd = std::complex<double>(0.0, -0.5) * (zk - znk);
        const double theta = angle_step * static_cast<double>(k);
        const std::complex<double> twiddle(std::cos(theta), std::sin(theta));
        out[k] = even + twiddle * odd;
    }
}

inline void irfft_f64_scalar(const std::complex<double>* in, std::size_t n, double* out) {
    if (in == nullptr || out == nullptr) {
        throw SadException(SadError::InvalidArgument, "irfft_f64_scalar null pointer");
    }
    if (!is_power_of_two(n)) {
        throw SadException(SadError::InvalidArgument, "irfft_f64_scalar requires power-of-2 n");
    }
    if (n == 1) {
        out[0] = in[0].real();
        return;
    }
    if (n == 2) {
        out[0] = 0.5 * (in[0].real() + in[1].real());
        out[1] = 0.5 * (in[0].real() - in[1].real());
        return;
    }

    const std::size_t half = n >> 1u;
    std::vector<std::complex<double>> buf(half);
    buf[0] = std::complex<double>(
        0.5 * (in[0].real() + in[half].real()),
        0.5 * (in[0].real() - in[half].real()));

    const double angle_step = detail::kTwoPi / static_cast<double>(n);
    for (std::size_t k = 1; k < half; ++k) {
        const std::complex<double> xk = in[k];
        const std::complex<double> xnk = std::conj(in[half - k]);
        const std::complex<double> even = 0.5 * (xk + xnk);
        const double theta = angle_step * static_cast<double>(k);
        const std::complex<double> twiddle(std::cos(theta), std::sin(theta));
        const std::complex<double> odd = std::complex<double>(0.0, 0.5) * twiddle * (xk - xnk);
        buf[k] = even + odd;
    }

    detail::cfft_radix2_inplace(buf.data(), half, true);
    const double inv_half = 1.0 / static_cast<double>(half);
    for (std::size_t i = 0; i < half; ++i) {
        out[2 * i] = buf[i].real() * inv_half;
        out[2 * i + 1] = buf[i].imag() * inv_half;
    }
}

// ============================================================================
// Dispatched Real-to-Complex FFT (Apple Accelerate vDSP_fft_zripD + fallback)
// ============================================================================

inline void rfft_f64(const double* in, std::size_t n, std::complex<double>* out) {
    if (in == nullptr || out == nullptr) {
        throw SadException(SadError::InvalidArgument, "rfft_f64 null pointer");
    }
    if (!is_power_of_two(n)) {
        throw SadException(SadError::InvalidArgument, "rfft_f64 requires power-of-2 n");
    }
    if (n <= 2) {
        rfft_f64_scalar(in, n, out);
        return;
    }

#if SAD_FFT_HAS_ACCELERATE
    const std::size_t log2n = static_cast<std::size_t>(std::countr_zero(n));
    const std::size_t half = n >> 1u;
    FFTSetupD setup = detail::AccelerateFftCache::get(log2n);

    std::vector<double> real_buf(half);
    std::vector<double> imag_buf(half);
    for (std::size_t i = 0; i < half; ++i) {
        real_buf[i] = in[2 * i];
        imag_buf[i] = in[2 * i + 1];
    }

    DSPDoubleSplitComplex split{real_buf.data(), imag_buf.data()};
    vDSP_fft_zripD(setup, &split, 1, static_cast<vDSP_Length>(log2n), kFFTDirection_Forward);

    // vDSP_fft_zripD forward scales by 2.0 and packs DC in realp[0], Nyquist in imagp[0].
    out[0] = std::complex<double>(0.5 * real_buf[0], 0.0);
    out[half] = std::complex<double>(0.5 * imag_buf[0], 0.0);
    for (std::size_t k = 1; k < half; ++k) {
        out[k] = std::complex<double>(0.5 * real_buf[k], 0.5 * imag_buf[k]);
    }
#else
    rfft_f64_scalar(in, n, out);
#endif
}

inline void irfft_f64(const std::complex<double>* in, std::size_t n, double* out) {
    if (in == nullptr || out == nullptr) {
        throw SadException(SadError::InvalidArgument, "irfft_f64 null pointer");
    }
    if (!is_power_of_two(n)) {
        throw SadException(SadError::InvalidArgument, "irfft_f64 requires power-of-2 n");
    }
    if (n <= 2) {
        irfft_f64_scalar(in, n, out);
        return;
    }

#if SAD_FFT_HAS_ACCELERATE
    const std::size_t log2n = static_cast<std::size_t>(std::countr_zero(n));
    const std::size_t half = n >> 1u;
    FFTSetupD setup = detail::AccelerateFftCache::get(log2n);

    std::vector<double> real_buf(half);
    std::vector<double> imag_buf(half);
    real_buf[0] = in[0].real();
    imag_buf[0] = in[half].real();
    for (std::size_t k = 1; k < half; ++k) {
        real_buf[k] = in[k].real();
        imag_buf[k] = in[k].imag();
    }

    DSPDoubleSplitComplex split{real_buf.data(), imag_buf.data()};
    vDSP_fft_zripD(setup, &split, 1, static_cast<vDSP_Length>(log2n), kFFTDirection_Inverse);

    // vDSP_fft_zripD(Inverse) on standard unscaled DFT spectrum produces n * x[t].
    const double inv_n = 1.0 / static_cast<double>(n);
    for (std::size_t i = 0; i < half; ++i) {
        out[2 * i] = real_buf[i] * inv_n;
        out[2 * i + 1] = imag_buf[i] * inv_n;
    }
#else
    irfft_f64_scalar(in, n, out);
#endif
}

// ============================================================================
// Symmetric Matrix Largest Eigenvector (Accelerate LAPACK dsyev_ + Jacobi)
// ============================================================================

inline void largest_eigenvector_sym_f64_jacobi(
    const double* M,
    std::size_t m,
    double* out_vec,
    std::size_t max_sweeps = 100,
    double tol = 1e-14) {
    if (m == 0) {
        return;
    }
    if (M == nullptr || out_vec == nullptr) {
        throw SadException(SadError::InvalidArgument, "largest_eigenvector_sym_f64_jacobi null pointer");
    }
    if (m == 1) {
        out_vec[0] = 1.0;
        return;
    }

    std::size_t mm = 0;
    if (!checked_mul(m, m, mm)) {
        throw SadException(SadError::Overflow, "Matrix size overflow in Jacobi eigensolver");
    }

    std::vector<double> A(mm);
    double max_abs = 0.0;
    for (std::size_t r = 0; r < m; ++r) {
        for (std::size_t c = r; c < m; ++c) {
            const double sym = 0.5 * (M[r * m + c] + M[c * m + r]);
            A[r * m + c] = sym;
            A[c * m + r] = sym;
            max_abs = std::max(max_abs, std::abs(sym));
        }
    }

    std::vector<double> V(mm, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
        V[i * m + i] = 1.0;
    }

    const double threshold = tol * std::max(1.0, max_abs);
    for (std::size_t sweep = 0; sweep < max_sweeps; ++sweep) {
        double max_off = 0.0;
        for (std::size_t p = 0; p < m; ++p) {
            for (std::size_t q = p + 1; q < m; ++q) {
                max_off = std::max(max_off, std::abs(A[p * m + q]));
            }
        }
        if (max_off <= threshold) {
            break;
        }

        for (std::size_t p = 0; p < m; ++p) {
            for (std::size_t q = p + 1; q < m; ++q) {
                const double apq = A[p * m + q];
                if (std::abs(apq) <= threshold * 1e-2) {
                    continue;
                }
                const double app = A[p * m + p];
                const double aqq = A[q * m + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                                     ? (1.0 / (tau + std::hypot(1.0, tau)))
                                     : (-1.0 / (-tau + std::hypot(1.0, tau)));
                const double c = 1.0 / std::hypot(1.0, t);
                const double s = t * c;

                A[p * m + p] = app - t * apq;
                A[q * m + q] = aqq + t * apq;
                A[p * m + q] = 0.0;
                A[q * m + p] = 0.0;

                for (std::size_t r = 0; r < m; ++r) {
                    if (r == p || r == q) {
                        continue;
                    }
                    const double arp = A[r * m + p];
                    const double arq = A[r * m + q];
                    const double new_rp = c * arp - s * arq;
                    const double new_rq = s * arp + c * arq;
                    A[r * m + p] = new_rp;
                    A[p * m + r] = new_rp;
                    A[r * m + q] = new_rq;
                    A[q * m + r] = new_rq;
                }

                for (std::size_t r = 0; r < m; ++r) {
                    const double vrp = V[r * m + p];
                    const double vrq = V[r * m + q];
                    V[r * m + p] = c * vrp - s * vrq;
                    V[r * m + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    std::size_t best = 0;
    double best_val = A[0];
    for (std::size_t i = 1; i < m; ++i) {
        if (A[i * m + i] > best_val) {
            best_val = A[i * m + i];
            best = i;
        }
    }

    double norm_sq = 0.0;
    for (std::size_t r = 0; r < m; ++r) {
        out_vec[r] = V[r * m + best];
        norm_sq += out_vec[r] * out_vec[r];
    }
    if (norm_sq > 0.0) {
        const double inv_norm = 1.0 / std::sqrt(norm_sq);
        for (std::size_t r = 0; r < m; ++r) {
            out_vec[r] *= inv_norm;
        }
    } else {
        out_vec[0] = 1.0;
        for (std::size_t r = 1; r < m; ++r) {
            out_vec[r] = 0.0;
        }
    }
}

inline void largest_eigenvector_sym_f64(const double* M, std::size_t m, double* out_vec) {
    if (m == 0) {
        return;
    }
    if (M == nullptr || out_vec == nullptr) {
        throw SadException(SadError::InvalidArgument, "largest_eigenvector_sym_f64 null pointer");
    }
    if (m <= 4) {
        largest_eigenvector_sym_f64_jacobi(M, m, out_vec);
        return;
    }

#if SAD_FFT_HAS_ACCELERATE
    std::size_t mm = 0;
    if (!checked_mul(m, m, mm)) {
        throw SadException(SadError::Overflow, "Matrix size overflow in dsyev_");
    }
    std::vector<double> A(mm);
    for (std::size_t r = 0; r < m; ++r) {
        for (std::size_t c = r; c < m; ++c) {
            const double sym = 0.5 * (M[r * m + c] + M[c * m + r]);
            A[r * m + c] = sym;
            A[c * m + r] = sym;
        }
    }

    char jobz = 'V';
    char uplo = 'U';
    __LAPACK_int n = static_cast<__LAPACK_int>(m);
    __LAPACK_int lda = n;
    std::vector<double> w(m, 0.0);
    double work_query = 0.0;
    __LAPACK_int lwork = -1;
    __LAPACK_int info = 0;

    dsyev_(&jobz, &uplo, &n, A.data(), &lda, w.data(), &work_query, &lwork, &info);
    if (info == 0 && work_query > 0.0) {
        lwork = static_cast<__LAPACK_int>(work_query);
        std::vector<double> work(static_cast<std::size_t>(lwork), 0.0);
        dsyev_(&jobz, &uplo, &n, A.data(), &lda, w.data(), work.data(), &lwork, &info);
        if (info == 0) {
            // dsyev_ stores eigenvectors as columns in ascending eigenvalue order.
            // Column (m - 1) is contiguous at A[(m - 1) * m .. m * m - 1].
            const double* col = A.data() + (m - 1) * m;
            double norm_sq = 0.0;
            for (std::size_t i = 0; i < m; ++i) {
                out_vec[i] = col[i];
                norm_sq += col[i] * col[i];
            }
            if (norm_sq > 0.0) {
                const double inv_norm = 1.0 / std::sqrt(norm_sq);
                for (std::size_t i = 0; i < m; ++i) {
                    out_vec[i] *= inv_norm;
                }
            }
            return;
        }
    }
    largest_eigenvector_sym_f64_jacobi(M, m, out_vec);
#else
    largest_eigenvector_sym_f64_jacobi(M, m, out_vec);
#endif
}

}  // namespace sad
