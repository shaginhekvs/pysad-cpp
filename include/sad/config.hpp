#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>

namespace sad {

#if defined(__APPLE__) && defined(__aarch64__)
inline constexpr std::size_t kCacheLine = 128;
#else
inline constexpr std::size_t kCacheLine = 64;
#endif

// Hard depth ceiling: depth < 63 guarantees (1ULL << (depth + 1)) never triggers shift UB.
inline constexpr std::size_t kMaxTreeDepth = 62;
inline constexpr std::size_t kDefaultMaxBytes = 512ULL * 1024ULL * 1024ULL;
inline constexpr std::uint32_t kInvalidIndex = 0xFFFFFFFFu;

enum class SadError : std::uint32_t {
    Ok = 0,
    InvalidArgument,
    OutOfMemory,
    Overflow,
    DimensionMismatch,
    NonFiniteInput,
    ConcurrentAccess,
    SerializationCorrupt,
    SerializationVersionMismatch,
    CycleDetected,
    TreeDepthExceeded,
    RngTapeExhausted,
    RngTapeMismatch,
    BackendUnavailable,
    MetalExecutionFailed,
    InvalidHandle
};

constexpr const char* error_name(SadError err) noexcept {
    switch (err) {
        case SadError::Ok: return "Ok";
        case SadError::InvalidArgument: return "InvalidArgument";
        case SadError::OutOfMemory: return "OutOfMemory";
        case SadError::Overflow: return "Overflow";
        case SadError::DimensionMismatch: return "DimensionMismatch";
        case SadError::NonFiniteInput: return "NonFiniteInput";
        case SadError::ConcurrentAccess: return "ConcurrentAccess";
        case SadError::SerializationCorrupt: return "SerializationCorrupt";
        case SadError::SerializationVersionMismatch: return "SerializationVersionMismatch";
        case SadError::CycleDetected: return "CycleDetected";
        case SadError::TreeDepthExceeded: return "TreeDepthExceeded";
        case SadError::RngTapeExhausted: return "RngTapeExhausted";
        case SadError::RngTapeMismatch: return "RngTapeMismatch";
        case SadError::BackendUnavailable: return "BackendUnavailable";
        case SadError::MetalExecutionFailed: return "MetalExecutionFailed";
        case SadError::InvalidHandle: return "InvalidHandle";
    }
    return "UnknownError";
}

class SadException : public std::runtime_error {
public:
    SadException(SadError code, const std::string& message)
        : std::runtime_error(std::string(error_name(code)) + ": " + message),
          code_(code) {}

    SadError code() const noexcept { return code_; }

private:
    SadError code_;
};

// Portable C++20 checked arithmetic (returns true on success, false on overflow).
[[nodiscard]] inline constexpr bool checked_mul(
    std::size_t a, std::size_t b, std::size_t& out) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    if (!std::is_constant_evaluated()) {
        return !__builtin_mul_overflow(a, b, &out);
    }
#endif
    if (a != 0 && b > (std::numeric_limits<std::size_t>::max() / a)) {
        return false;
    }
    out = a * b;
    return true;
}

[[nodiscard]] inline constexpr bool checked_add(
    std::size_t a, std::size_t b, std::size_t& out) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    if (!std::is_constant_evaluated()) {
        return !__builtin_add_overflow(a, b, &out);
    }
#endif
    if (b > (std::numeric_limits<std::size_t>::max() - a)) {
        return false;
    }
    out = a + b;
    return true;
}

[[nodiscard]] inline constexpr bool checked_mul3(
    std::size_t a, std::size_t b, std::size_t c, std::size_t& out) noexcept {
    std::size_t ab = 0;
    if (!checked_mul(a, b, ab)) {
        return false;
    }
    return checked_mul(ab, c, out);
}

[[nodiscard]] inline constexpr bool is_power_of_two(std::size_t x) noexcept {
    return x != 0 && (x & (x - 1)) == 0;
}

[[nodiscard]] inline constexpr bool align_up(
    std::size_t value, std::size_t alignment, std::size_t& out) noexcept {
    if (!is_power_of_two(alignment)) {
        return false;
    }
    const std::size_t mask = alignment - 1;
    std::size_t bumped = 0;
    if (!checked_add(value, mask, bumped)) {
        return false;
    }
    out = bumped & ~mask;
    return true;
}

enum class NanPolicy : std::uint8_t {
    Reject = 0,
    Quarantine = 1,
    Zero = 2
};

[[nodiscard]] inline bool is_all_finite(std::span<const double> x) noexcept {
    for (double v : x) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

inline void validate_finite_span(std::span<const double> x) {
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (!std::isfinite(x[i])) {
            throw SadException(
                SadError::NonFiniteInput,
                "Non-finite value at index " + std::to_string(i));
        }
    }
}

inline void validate_no_nan_span(std::span<const double> x) {
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (std::isnan(x[i])) {
            throw SadException(
                SadError::NonFiniteInput,
                "NaN value at index " + std::to_string(i));
        }
    }
}

// Applies NanPolicy to input span into output span.
// Returns true if sample should be processed, false if quarantined.
[[nodiscard]] inline bool sanitize_span(
    std::span<const double> in,
    std::span<double> out,
    NanPolicy policy) {
    if (in.size() != out.size()) {
        throw SadException(
            SadError::DimensionMismatch,
            "sanitize_span input/output size mismatch");
    }
    switch (policy) {
        case NanPolicy::Reject:
            validate_finite_span(in);
            for (std::size_t i = 0; i < in.size(); ++i) {
                out[i] = in[i];
            }
            return true;
        case NanPolicy::Quarantine:
            if (!is_all_finite(in)) {
                return false;
            }
            for (std::size_t i = 0; i < in.size(); ++i) {
                out[i] = in[i];
            }
            return true;
        case NanPolicy::Zero:
            for (std::size_t i = 0; i < in.size(); ++i) {
                out[i] = std::isfinite(in[i]) ? in[i] : 0.0;
            }
            return true;
    }
    throw SadException(SadError::InvalidArgument, "Unknown NanPolicy");
}

// Securely wipes memory so compiler dead-store elimination cannot elide the zeroing.
void secure_zero(void* ptr, std::size_t bytes) noexcept;

}  // namespace sad
