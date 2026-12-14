#define __STDC_WANT_LIB_EXT1__ 1

#include <sad/allocators.hpp>
#include <sad/config.hpp>

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <string.h>

#if defined(_WIN32)
#include <malloc.h>
#include <windows.h>
#endif

namespace sad {

namespace {
thread_local std::uint64_t g_hot_path_alloc_count = 0;
}  // namespace

void secure_zero(void* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr || bytes == 0) {
        return;
    }
#if defined(_WIN32)
    SecureZeroMemory(ptr, bytes);
#elif defined(__APPLE__)
    (void)memset_s(ptr, bytes, 0, bytes);
#elif defined(__GLIBC__) && ((__GLIBC__ > 2) || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 25))
    explicit_bzero(ptr, bytes);
#else
    volatile unsigned char* p = static_cast<volatile unsigned char*>(ptr);
    for (std::size_t i = 0; i < bytes; ++i) {
        p[i] = 0;
    }
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

std::uint64_t hot_path_alloc_count() noexcept {
    return g_hot_path_alloc_count;
}

void reset_hot_path_alloc_count() noexcept {
    g_hot_path_alloc_count = 0;
}

void record_hot_path_alloc(std::uint64_t count) noexcept {
    g_hot_path_alloc_count += count;
}

void* aligned_alloc_bytes(std::size_t bytes, std::size_t alignment) {
    if (!is_power_of_two(alignment)) {
        throw SadException(SadError::InvalidArgument, "Alignment must be a power of two");
    }
    if (alignment < sizeof(void*)) {
        alignment = sizeof(void*);
    }
    const std::size_t alloc_size = bytes == 0 ? alignment : bytes;
    void* ptr = nullptr;
#if defined(_WIN32)
    ptr = _aligned_malloc(alloc_size, alignment);
    if (ptr == nullptr) {
        throw SadException(SadError::OutOfMemory, "Aligned allocation failed");
    }
#else
    const int rc = posix_memalign(&ptr, alignment, alloc_size);
    if (rc != 0 || ptr == nullptr) {
        throw SadException(
            SadError::OutOfMemory,
            "posix_memalign failed (errno=" + std::to_string(rc) + ")");
    }
#endif
    record_hot_path_alloc(1);
    return ptr;
}

void aligned_free_bytes(void* ptr) noexcept {
    if (ptr == nullptr) {
        return;
    }
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

}  // namespace sad
