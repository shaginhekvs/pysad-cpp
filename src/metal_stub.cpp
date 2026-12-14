#include <sad/metal_backend.hpp>

#include <chrono>
#include <cmath>
#include <cstring>

namespace sad {

struct MetalBackend::Impl {
    MetalDeviceInfo info{};
};

MetalBackend& MetalBackend::instance() {
    static MetalBackend backend;
    return backend;
}

MetalBackend::MetalBackend() : impl_(std::make_unique<Impl>()) {}
MetalBackend::~MetalBackend() = default;

bool MetalBackend::is_available() const noexcept {
    return false;
}

MetalDeviceInfo MetalBackend::device_info() const {
    return MetalDeviceInfo{};
}

bool MetalBackend::matmul_nt_f32(
    const float* X,
    const float* W,
    float* Y,
    std::size_t B,
    std::size_t M,
    std::size_t D,
    const MetalConfig& cfg,
    MetalExecStats* stats) const {
    const auto t0 = std::chrono::steady_clock::now();
    if (!cfg.allow_cpu_fallback) {
        throw SadException(SadError::BackendUnavailable, "Metal backend unavailable on this platform");
    }
    if (B > 0 && M > 0) {
        if (D == 0) {
            std::memset(Y, 0, B * M * sizeof(float));
        } else {
            for (std::size_t b = 0; b < B; ++b) {
                const float* xb = X + b * D;
                float* yb = Y + b * M;
                for (std::size_t m = 0; m < M; ++m) {
                    const float* wm = W + m * D;
                    float acc = 0.0f;
                    for (std::size_t d = 0; d < D; ++d) {
                        acc = std::fma(xb[d], wm[d], acc);
                    }
                    yb[m] = acc;
                }
            }
        }
    }
    if (stats) {
        const auto t1 = std::chrono::steady_clock::now();
        stats->used_gpu = false;
        stats->chunks_dispatched = 0;
        stats->bytes_scrubbed = 0;
        stats->elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return false;
}

bool MetalBackend::cdist_count_le_f32(
    const float* window,
    std::size_t W,
    const float* queries,
    std::size_t B,
    std::size_t D,
    float radius_sq,
    std::uint32_t* out_counts,
    const MetalConfig& cfg,
    MetalExecStats* stats) const {
    const auto t0 = std::chrono::steady_clock::now();
    if (!cfg.allow_cpu_fallback) {
        throw SadException(SadError::BackendUnavailable, "Metal backend unavailable on this platform");
    }
    if (B > 0) {
        if (W == 0) {
            std::memset(out_counts, 0, B * sizeof(std::uint32_t));
        } else {
            for (std::size_t b = 0; b < B; ++b) {
                const float* qb = queries + b * D;
                std::uint32_t cnt = 0;
                for (std::size_t w = 0; w < W; ++w) {
                    const float* ww = window + w * D;
                    float dist_sq = 0.0f;
                    for (std::size_t d = 0; d < D; ++d) {
                        const float diff = qb[d] - ww[d];
                        dist_sq = std::fma(diff, diff, dist_sq);
                    }
                    if (dist_sq <= radius_sq) {
                        ++cnt;
                    }
                }
                out_counts[b] = cnt;
            }
        }
    }
    if (stats) {
        const auto t1 = std::chrono::steady_clock::now();
        stats->used_gpu = false;
        stats->chunks_dispatched = 0;
        stats->bytes_scrubbed = 0;
        stats->elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return false;
}

}  // namespace sad
