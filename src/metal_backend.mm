#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <sad/metal_backend.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>

namespace sad {

namespace {

constexpr const char* kMetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct MatmulParams {
    uint B;
    uint M;
    uint D;
};

kernel void matmul_nt_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    constexpr uint TILE = 16;
    threadgroup float Xs[TILE][TILE + 1];
    threadgroup float Ws[TILE][TILE + 1];

    const uint lx = tid.x;
    const uint ly = tid.y;
    const uint m = tgid.x * TILE + lx;
    const uint b = tgid.y * TILE + ly;

    float acc = 0.0f;
    for (uint t = 0; t < p.D; t += TILE) {
        const uint xd = t + lx;
        Xs[ly][lx] = (b < p.B && xd < p.D) ? X[b * p.D + xd] : 0.0f;

        const uint m_load = tgid.x * TILE + ly;
        const uint wd = t + lx;
        Ws[ly][lx] = (m_load < p.M && wd < p.D) ? W[m_load * p.D + wd] : 0.0f;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0; k < TILE; ++k) {
            acc = fma(Xs[ly][k], Ws[lx][k], acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (b < p.B && m < p.M) {
        Y[b * p.M + m] = acc;
    }
}

struct CdistParams {
    uint W;
    uint B;
    uint D;
    float radius_sq;
};

kernel void cdist_count_le_f32(
    device const float* window [[buffer(0)]],
    device const float* queries [[buffer(1)]],
    device uint* out_counts [[buffer(2)]],
    constant CdistParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    constexpr uint TG_SIZE = 256;
    threadgroup uint shared_counts[TG_SIZE];

    const uint b = tgid;
    uint local_count = 0u;
    if (b < p.B) {
        const uint q_off = b * p.D;
        for (uint w = tid; w < p.W; w += TG_SIZE) {
            const uint w_off = w * p.D;
            float dist_sq = 0.0f;
            for (uint d = 0; d < p.D; ++d) {
                const float diff = queries[q_off + d] - window[w_off + d];
                dist_sq = fma(diff, diff, dist_sq);
            }
            if (dist_sq <= p.radius_sq) {
                local_count += 1u;
            }
        }
    }

    shared_counts[tid] = local_count;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = TG_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_counts[tid] += shared_counts[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0 && b < p.B) {
        out_counts[b] = shared_counts[0];
    }
}
)MSL";

struct MatmulParamsHost {
    std::uint32_t B;
    std::uint32_t M;
    std::uint32_t D;
};

struct CdistParamsHost {
    std::uint32_t W;
    std::uint32_t B;
    std::uint32_t D;
    float radius_sq;
};

void cpu_matmul_nt_f32(
    const float* X,
    const float* W,
    float* Y,
    std::size_t B,
    std::size_t M,
    std::size_t D) noexcept {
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

void cpu_cdist_count_le_f32(
    const float* window,
    std::size_t W,
    const float* queries,
    std::size_t B,
    std::size_t D,
    float radius_sq,
    std::uint32_t* out_counts) noexcept {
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

bool scrub_metal_buffers(
    id<MTLCommandQueue> queue,
    NSArray<id<MTLBuffer>>* buffers,
    std::size_t& bytes_scrubbed) {
    @autoreleasepool {
        id<MTLCommandBuffer> blit_cmd = [queue commandBuffer];
        if (blit_cmd == nil) {
            return false;
        }
        id<MTLBlitCommandEncoder> blit = [blit_cmd blitCommandEncoder];
        if (blit == nil) {
            return false;
        }
        std::size_t total = 0;
        for (id<MTLBuffer> buf in buffers) {
            if (buf != nil && buf.length > 0) {
                [blit fillBuffer:buf range:NSMakeRange(0, buf.length) value:0];
                total += static_cast<std::size_t>(buf.length);
            }
        }
        [blit endEncoding];
        [blit_cmd commit];
        [blit_cmd waitUntilCompleted];
        if (blit_cmd.status != MTLCommandBufferStatusCompleted || blit_cmd.error != nil) {
            return false;
        }
        bytes_scrubbed += total;
        return true;
    }
}

}  // namespace

struct MetalBackend::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> matmul_pso = nil;
    id<MTLComputePipelineState> cdist_pso = nil;
    MetalDeviceInfo info{};
    mutable std::mutex dispatch_mutex;

    Impl() {
        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            if (device == nil) {
                info.available = false;
                return;
            }

            queue = [device newCommandQueue];
            if (queue == nil) {
                info.available = false;
                device = nil;
                return;
            }

            NSError* err = nil;
            NSString* src = [NSString stringWithUTF8String:kMetalShaderSource];
            id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
            if (lib == nil || err != nil) {
                info.available = false;
                queue = nil;
                device = nil;
                return;
            }

            id<MTLFunction> fn_matmul = [lib newFunctionWithName:@"matmul_nt_f32"];
            id<MTLFunction> fn_cdist = [lib newFunctionWithName:@"cdist_count_le_f32"];
            if (fn_matmul == nil || fn_cdist == nil) {
                info.available = false;
                queue = nil;
                device = nil;
                return;
            }

            matmul_pso = [device newComputePipelineStateWithFunction:fn_matmul error:&err];
            if (matmul_pso == nil || err != nil) {
                info.available = false;
                queue = nil;
                device = nil;
                return;
            }

            cdist_pso = [device newComputePipelineStateWithFunction:fn_cdist error:&err];
            if (cdist_pso == nil || err != nil) {
                info.available = false;
                matmul_pso = nil;
                queue = nil;
                device = nil;
                return;
            }

            info.available = true;
            info.name = device.name ? std::string([device.name UTF8String]) : std::string("Apple Metal GPU");
            info.recommended_max_working_set_bytes =
                static_cast<std::uint64_t>(device.recommendedMaxWorkingSetSize);
            // Hard security/stability cap: max 25% of recommended working set.
            info.max_allowed_buffer_bytes = info.recommended_max_working_set_bytes / 4ULL;
            if (info.max_allowed_buffer_bytes == 0) {
                info.max_allowed_buffer_bytes = 256ULL * 1024ULL * 1024ULL;
            }
            info.unified_memory = device.hasUnifiedMemory ? true : false;
        }
    }
};

MetalBackend& MetalBackend::instance() {
    static MetalBackend backend;
    return backend;
}

MetalBackend::MetalBackend() : impl_(std::make_unique<Impl>()) {}
MetalBackend::~MetalBackend() = default;

bool MetalBackend::is_available() const noexcept {
    return impl_ != nullptr && impl_->info.available;
}

MetalDeviceInfo MetalBackend::device_info() const {
    return impl_ ? impl_->info : MetalDeviceInfo{};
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
    MetalExecStats local_stats{};
    const auto t0 = std::chrono::steady_clock::now();

    if (B == 0 || M == 0) {
        if (stats) *stats = local_stats;
        return false;
    }
    if (D == 0) {
        std::memset(Y, 0, B * M * sizeof(float));
        if (stats) *stats = local_stats;
        return false;
    }

    auto fallback = [&](const char* reason) -> bool {
        if (!cfg.allow_cpu_fallback) {
            throw SadException(SadError::MetalExecutionFailed, reason);
        }
        cpu_matmul_nt_f32(X, W, Y, B, M, D);
        const auto t1 = std::chrono::steady_clock::now();
        local_stats.used_gpu = false;
        local_stats.elapsed_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (stats) *stats = local_stats;
        return false;
    };

    if (!is_available()) {
        return fallback("Metal device unavailable");
    }

    constexpr std::size_t kMaxU32 = std::numeric_limits<std::uint32_t>::max();
    if (B > kMaxU32 || M > kMaxU32 || D > kMaxU32) {
        return fallback("Metal dimensions exceed uint32_t");
    }

    std::size_t w_bytes = 0;
    if (!checked_mul3(M, D, sizeof(float), w_bytes)) {
        return fallback("Metal W buffer byte overflow");
    }
    const std::size_t max_bytes = static_cast<std::size_t>(impl_->info.max_allowed_buffer_bytes);
    std::size_t row_bytes = 0;
    std::size_t dm_sum = 0;
    if (!checked_add(D, M, dm_sum) || !checked_mul(dm_sum, sizeof(float), row_bytes)) {
        return fallback("Metal per-row byte overflow");
    }
    if (w_bytes + row_bytes > max_bytes) {
        return fallback("Metal buffers exceed 25% recommendedMaxWorkingSetSize cap");
    }

    const std::size_t max_b_by_mem = std::max<std::size_t>(1, (max_bytes - w_bytes) / std::max<std::size_t>(1, row_bytes));
    std::size_t flops_per_row = 0;
    if (!checked_mul3(2ULL, M, D, flops_per_row) || flops_per_row == 0) {
        flops_per_row = 1;
    }
    const std::size_t max_b_by_flops =
        std::max<std::size_t>(1, cfg.max_chunk_flops / flops_per_row);
    const std::size_t chunk_b = std::min({B, max_b_by_mem, max_b_by_flops});

    std::lock_guard<std::mutex> lock(impl_->dispatch_mutex);
    @autoreleasepool {
        id<MTLBuffer> bufW = [impl_->device newBufferWithLength:w_bytes
                                                        options:MTLResourceStorageModeShared];
        if (bufW == nil) {
            return fallback("Failed to allocate Metal shared buffer for W");
        }
        std::memcpy(bufW.contents, W, w_bytes);

        const std::size_t x_chunk_bytes = chunk_b * D * sizeof(float);
        const std::size_t y_chunk_bytes = chunk_b * M * sizeof(float);
        id<MTLBuffer> bufX = [impl_->device newBufferWithLength:x_chunk_bytes
                                                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufY = [impl_->device newBufferWithLength:y_chunk_bytes
                                                        options:MTLResourceStorageModeShared];
        if (bufX == nil || bufY == nil) {
            if (cfg.scrub_buffers) {
                (void)scrub_metal_buffers(impl_->queue, @[bufW], local_stats.bytes_scrubbed);
            }
            return fallback("Failed to allocate Metal shared buffers for X/Y");
        }

        bool gpu_ok = true;
        for (std::size_t b0 = 0; b0 < B; b0 += chunk_b) {
            const std::size_t bc = std::min(chunk_b, B - b0);
            std::memcpy(bufX.contents, X + b0 * D, bc * D * sizeof(float));

            MatmulParamsHost params{
                static_cast<std::uint32_t>(bc),
                static_cast<std::uint32_t>(M),
                static_cast<std::uint32_t>(D)};

            id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
            if (cmd == nil) {
                gpu_ok = false;
                break;
            }
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (enc == nil) {
                gpu_ok = false;
                break;
            }
            [enc setComputePipelineState:impl_->matmul_pso];
            [enc setBuffer:bufX offset:0 atIndex:0];
            [enc setBuffer:bufW offset:0 atIndex:1];
            [enc setBuffer:bufY offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];

            const NSUInteger tg_x = static_cast<NSUInteger>((M + 15) / 16);
            const NSUInteger tg_y = static_cast<NSUInteger>((bc + 15) / 16);
            [enc dispatchThreadgroups:MTLSizeMake(tg_x, tg_y, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];

            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted || cmd.error != nil) {
                gpu_ok = false;
                break;
            }

            std::memcpy(Y + b0 * M, bufY.contents, bc * M * sizeof(float));
            local_stats.chunks_dispatched += 1;
        }

        if (cfg.scrub_buffers) {
            (void)scrub_metal_buffers(
                impl_->queue, @[bufX, bufW, bufY], local_stats.bytes_scrubbed);
        }

        if (!gpu_ok) {
            return fallback("Metal command buffer execution failed during matmul_nt_f32");
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    local_stats.used_gpu = true;
    local_stats.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (stats) *stats = local_stats;
    return true;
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
    MetalExecStats local_stats{};
    const auto t0 = std::chrono::steady_clock::now();

    if (B == 0) {
        if (stats) *stats = local_stats;
        return false;
    }
    if (W == 0) {
        std::memset(out_counts, 0, B * sizeof(std::uint32_t));
        if (stats) *stats = local_stats;
        return false;
    }

    auto fallback = [&](const char* reason) -> bool {
        if (!cfg.allow_cpu_fallback) {
            throw SadException(SadError::MetalExecutionFailed, reason);
        }
        cpu_cdist_count_le_f32(window, W, queries, B, D, radius_sq, out_counts);
        const auto t1 = std::chrono::steady_clock::now();
        local_stats.used_gpu = false;
        local_stats.elapsed_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (stats) *stats = local_stats;
        return false;
    };

    if (!is_available()) {
        return fallback("Metal device unavailable");
    }

    constexpr std::size_t kMaxU32 = std::numeric_limits<std::uint32_t>::max();
    if (W > kMaxU32 || B > kMaxU32 || D > kMaxU32) {
        return fallback("Metal dimensions exceed uint32_t");
    }

    std::size_t win_bytes = 0;
    if (!checked_mul3(W, std::max<std::size_t>(1, D), sizeof(float), win_bytes)) {
        return fallback("Metal window buffer byte overflow");
    }
    const std::size_t max_bytes = static_cast<std::size_t>(impl_->info.max_allowed_buffer_bytes);
    std::size_t q_row_bytes = 0;
    if (!checked_mul(std::max<std::size_t>(1, D), sizeof(float), q_row_bytes)) {
        return fallback("Metal query row byte overflow");
    }
    const std::size_t per_query_bytes = q_row_bytes + sizeof(std::uint32_t);
    if (win_bytes + per_query_bytes > max_bytes) {
        return fallback("Metal cdist buffers exceed 25% recommendedMaxWorkingSetSize cap");
    }

    const std::size_t max_b_by_mem =
        std::max<std::size_t>(1, (max_bytes - win_bytes) / std::max<std::size_t>(1, per_query_bytes));
    std::size_t flops_per_query = 0;
    if (!checked_mul3(3ULL, W, std::max<std::size_t>(1, D), flops_per_query) || flops_per_query == 0) {
        flops_per_query = 1;
    }
    const std::size_t max_b_by_flops =
        std::max<std::size_t>(1, cfg.max_chunk_flops / flops_per_query);
    const std::size_t chunk_b = std::min({B, max_b_by_mem, max_b_by_flops});

    std::lock_guard<std::mutex> lock(impl_->dispatch_mutex);
    @autoreleasepool {
        id<MTLBuffer> bufWin = [impl_->device newBufferWithLength:win_bytes
                                                          options:MTLResourceStorageModeShared];
        if (bufWin == nil) {
            return fallback("Failed to allocate Metal shared buffer for window");
        }
        if (D > 0) {
            std::memcpy(bufWin.contents, window, W * D * sizeof(float));
        }

        const std::size_t q_chunk_bytes = chunk_b * q_row_bytes;
        const std::size_t out_chunk_bytes = chunk_b * sizeof(std::uint32_t);
        id<MTLBuffer> bufQ = [impl_->device newBufferWithLength:q_chunk_bytes
                                                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufOut = [impl_->device newBufferWithLength:out_chunk_bytes
                                                          options:MTLResourceStorageModeShared];
        if (bufQ == nil || bufOut == nil) {
            if (cfg.scrub_buffers) {
                (void)scrub_metal_buffers(impl_->queue, @[bufWin], local_stats.bytes_scrubbed);
            }
            return fallback("Failed to allocate Metal shared buffers for queries/out");
        }

        bool gpu_ok = true;
        for (std::size_t b0 = 0; b0 < B; b0 += chunk_b) {
            const std::size_t bc = std::min(chunk_b, B - b0);
            if (D > 0) {
                std::memcpy(bufQ.contents, queries + b0 * D, bc * D * sizeof(float));
            }

            CdistParamsHost params{
                static_cast<std::uint32_t>(W),
                static_cast<std::uint32_t>(bc),
                static_cast<std::uint32_t>(D),
                radius_sq};

            id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
            if (cmd == nil) {
                gpu_ok = false;
                break;
            }
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (enc == nil) {
                gpu_ok = false;
                break;
            }
            [enc setComputePipelineState:impl_->cdist_pso];
            [enc setBuffer:bufWin offset:0 atIndex:0];
            [enc setBuffer:bufQ offset:0 atIndex:1];
            [enc setBuffer:bufOut offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];

            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(bc), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];

            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted || cmd.error != nil) {
                gpu_ok = false;
                break;
            }

            std::memcpy(out_counts + b0, bufOut.contents, bc * sizeof(std::uint32_t));
            local_stats.chunks_dispatched += 1;
        }

        if (cfg.scrub_buffers) {
            (void)scrub_metal_buffers(
                impl_->queue, @[bufWin, bufQ, bufOut], local_stats.bytes_scrubbed);
        }

        if (!gpu_ok) {
            return fallback("Metal command buffer execution failed during cdist_count_le_f32");
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    local_stats.used_gpu = true;
    local_stats.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (stats) *stats = local_stats;
    return true;
}

}  // namespace sad
