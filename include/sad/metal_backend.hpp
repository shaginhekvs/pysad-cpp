#pragma once

#include <sad/config.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace sad {

struct MetalDeviceInfo {
    bool available = false;
    std::string name;
    std::uint64_t recommended_max_working_set_bytes = 0;
    std::uint64_t max_allowed_buffer_bytes = 0;  // Capped at 25% of recommendedMaxWorkingSetSize
    bool unified_memory = false;
};

struct MetalConfig {
    // FLOP budget per command buffer dispatch to keep GPU slices well under macOS 50 ms watchdog limits.
    std::size_t max_chunk_flops = 64ULL * 1024ULL * 1024ULL;
    // Explicitly zeroes MTLBuffers via MTLBlitCommandEncoder.fillBuffer before release (tenant isolation).
    bool scrub_buffers = true;
    // When true, cleanly falls back to CPU float32 if Metal is unavailable or fails.
    bool allow_cpu_fallback = true;
};

struct MetalExecStats {
    bool used_gpu = false;
    std::size_t chunks_dispatched = 0;
    std::size_t bytes_scrubbed = 0;
    double elapsed_ms = 0.0;
};

// Explicit opt-in float32 Apple Metal compute engine.
// NOTE: Apple Silicon GPUs do not support native float64; never silently downcast float64 here.
class MetalBackend {
public:
    static MetalBackend& instance();

    MetalBackend(const MetalBackend&) = delete;
    MetalBackend& operator=(const MetalBackend&) = delete;
    ~MetalBackend();

    [[nodiscard]] bool is_available() const noexcept;
    [[nodiscard]] MetalDeviceInfo device_info() const;

    // Explicit opt-in float32: Y[B, M] = X[B, D] @ W[M, D]^T.
    // Returns true if executed on Metal GPU, false if CPU fallback was used.
    bool matmul_nt_f32(
        const float* X,
        const float* W,
        float* Y,
        std::size_t B,
        std::size_t M,
        std::size_t D,
        const MetalConfig& cfg = {},
        MetalExecStats* stats = nullptr) const;

    // Explicit opt-in float32: counts window points within squared radius for each query.
    // Returns true if executed on Metal GPU, false if CPU fallback was used.
    bool cdist_count_le_f32(
        const float* window,
        std::size_t W,
        const float* queries,
        std::size_t B,
        std::size_t D,
        float radius_sq,
        std::uint32_t* out_counts,
        const MetalConfig& cfg = {},
        MetalExecStats* stats = nullptr) const;

private:
    MetalBackend();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

inline bool metal_matmul_nt_f32(
    const float* X,
    const float* W,
    float* Y,
    std::size_t B,
    std::size_t M,
    std::size_t D,
    const MetalConfig& cfg = {},
    MetalExecStats* stats = nullptr) {
    return MetalBackend::instance().matmul_nt_f32(X, W, Y, B, M, D, cfg, stats);
}

inline bool metal_cdist_count_le_f32(
    const float* window,
    std::size_t W,
    const float* queries,
    std::size_t B,
    std::size_t D,
    float radius_sq,
    std::uint32_t* out_counts,
    const MetalConfig& cfg = {},
    MetalExecStats* stats = nullptr) {
    return MetalBackend::instance().cdist_count_le_f32(
        window, W, queries, B, D, radius_sq, out_counts, cfg, stats);
}

}  // namespace sad
