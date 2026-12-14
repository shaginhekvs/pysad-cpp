#pragma once

#include <sad/allocators.hpp>
#include <sad/concurrency.hpp>
#include <sad/config.hpp>
#include <sad/serialization.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace sad::transforms {

// ============================================================================
// ConformalProbabilityCalibrator (100% Deterministic, Zero RNG, Zero Hot-Path Malloc)
// ============================================================================
//
// Exact upstream pysad==0.9.0 conformal_prediction.py semantics:
// - Maintains a bounded FIFO ring buffer of the last `window_size` raw scores
//   and a pre-reserved sorted buffer of all non-NaN scores currently in the window.
// - NaN scores occupy a slot in the FIFO window (and count toward `window_len()`),
//   but are excluded from the sorted non-NaN buffer.
// - `transform_partial(score)` returns 0.0 when the window is empty or `score` is NaN,
//   otherwise `lower_bound(sorted_, score) / count_` (strict `<` rank).
// - `fit_transform_partial(score)` calls `fit_partial(score)` THEN `transform_partial(score)`.
// - `fit_batch` uses the O(W log W) tail shortcut whenever `n >= window_size`.
// - Zero heap allocations after construction (including during eviction & tail shortcut).

class ConformalProbabilityCalibrator {
public:
    static constexpr std::uint32_t kModelTag = 0x434F4E46u;  // 'CONF'
    static constexpr std::uint32_t kSchemaVersion = 1u;
    static constexpr std::size_t kMaxWindowSize =
        kDefaultMaxBytes / (2ULL * sizeof(double));

    explicit ConformalProbabilityCalibrator(std::size_t window_size = 300)
        : window_size_(validate_window_size(window_size)),
          ring_(window_size_, kDefaultMaxBytes) {
        sorted_.reserve(window_size_);
    }

    void fit_partial(double score) {
        BusyGuard guard(busy_);
        fit_partial_unlocked(score);
    }

    [[nodiscard]] double transform_partial(double score) const {
        BusyGuard guard(busy_);
        return transform_partial_unlocked(score);
    }

    [[nodiscard]] double fit_transform_partial(double score) {
        BusyGuard guard(busy_);
        fit_partial_unlocked(score);
        return transform_partial_unlocked(score);
    }

    // Batch fit with O(W log W) tail shortcut when n >= window_size (zero hot-path malloc).
    void fit_batch(const double* scores, std::size_t n) {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (scores == nullptr) {
            throw SadException(
                SadError::InvalidArgument,
                "ConformalProbabilityCalibrator fit_batch null pointer");
        }
        if (n >= window_size_) {
            const double* tail = scores + (n - window_size_);
            std::memcpy(ring_.data(), tail, window_size_ * sizeof(double));
            count_ = window_size_;
            next_slot_ = 0;
            sorted_.clear();
            for (std::size_t i = 0; i < window_size_; ++i) {
                const double v = tail[i];
                if (!std::isnan(v)) {
                    sorted_.push_back(v);
                }
            }
            std::sort(sorted_.begin(), sorted_.end());
            return;
        }
        for (std::size_t i = 0; i < n; ++i) {
            fit_partial_unlocked(scores[i]);
        }
    }

    void fit_batch(std::span<const double> scores) {
        fit_batch(scores.data(), scores.size());
    }

    // Batch transform against the frozen calibration window (zero hot-path malloc).
    void transform_batch(const double* scores, std::size_t n, double* out) const {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (scores == nullptr || out == nullptr) {
            throw SadException(
                SadError::InvalidArgument,
                "ConformalProbabilityCalibrator transform_batch null pointer");
        }
        if (count_ == 0 || sorted_.empty()) {
            std::fill_n(out, n, 0.0);
            return;
        }
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = transform_partial_unlocked(scores[i]);
        }
    }

    void transform_batch(std::span<const double> scores, std::span<double> out) const {
        if (scores.size() != out.size()) {
            throw SadException(
                SadError::DimensionMismatch,
                "ConformalProbabilityCalibrator transform_batch input/output size mismatch");
        }
        transform_batch(scores.data(), scores.size(), out.data());
    }

    // Batch fit_transform in stream order (zero hot-path malloc).
    void fit_transform_batch(const double* scores, std::size_t n, double* out) {
        BusyGuard guard(busy_);
        if (n == 0) {
            return;
        }
        if (scores == nullptr || out == nullptr) {
            throw SadException(
                SadError::InvalidArgument,
                "ConformalProbabilityCalibrator fit_transform_batch null pointer");
        }
        for (std::size_t i = 0; i < n; ++i) {
            const double s = scores[i];
            fit_partial_unlocked(s);
            out[i] = transform_partial_unlocked(s);
        }
    }

    void fit_transform_batch(std::span<const double> scores, std::span<double> out) {
        if (scores.size() != out.size()) {
            throw SadException(
                SadError::DimensionMismatch,
                "ConformalProbabilityCalibrator fit_transform_batch input/output size mismatch");
        }
        fit_transform_batch(scores.data(), scores.size(), out.data());
    }

    void reset() {
        BusyGuard guard(busy_);
        count_ = 0;
        next_slot_ = 0;
        sorted_.clear();
        if (ring_.data() != nullptr && ring_.size() > 0) {
            std::memset(ring_.data(), 0, ring_.size() * sizeof(double));
        }
    }

    [[nodiscard]] std::vector<std::uint8_t> save_snapshot() const {
        BusyGuard guard(busy_);
        SnapshotWriter writer(kSchemaVersion);
        writer.write_u32(kModelTag);
        writer.write_u64(static_cast<std::uint64_t>(window_size_));
        writer.write_u64(static_cast<std::uint64_t>(count_));
        writer.write_u64(static_cast<std::uint64_t>(next_slot_));
        writer.write_vector(ring_.span());
        writer.write_vector(sorted_);
        return writer.finalize();
    }

    void load_snapshot(std::span<const std::uint8_t> blob) {
        BusyGuard guard(busy_);
        SnapshotReader reader(blob, kSchemaVersion, kSchemaVersion);
        if (reader.read_u32() != kModelTag) {
            throw SadException(
                SadError::SerializationCorrupt,
                "Snapshot model tag is not ConformalProbabilityCalibrator ('CONF')");
        }

        const std::uint64_t ws64 = reader.read_u64();
        const std::uint64_t count64 = reader.read_u64();
        const std::uint64_t next64 = reader.read_u64();

        if (ws64 == 0 || ws64 > static_cast<std::uint64_t>(kMaxWindowSize)) {
            throw SadException(
                SadError::SerializationCorrupt,
                "ConformalProbabilityCalibrator snapshot window_size out of bounds");
        }
        const std::size_t ws = static_cast<std::size_t>(ws64);
        if (count64 > ws64) {
            throw SadException(
                SadError::SerializationCorrupt,
                "ConformalProbabilityCalibrator snapshot count exceeds window_size");
        }
        if (next64 >= ws64) {
            throw SadException(
                SadError::SerializationCorrupt,
                "ConformalProbabilityCalibrator snapshot next_slot out of bounds");
        }
        const std::size_t cnt = static_cast<std::size_t>(count64);
        const std::size_t nxt = static_cast<std::size_t>(next64);
        if (cnt < ws && nxt != cnt) {
            throw SadException(
                SadError::SerializationCorrupt,
                "ConformalProbabilityCalibrator snapshot next_slot inconsistent with partial window");
        }

        std::vector<double> ring_vec = reader.read_vector<double>(ws);
        std::vector<double> sorted_vec = reader.read_vector<double>(cnt);
        reader.verify_exhausted();

        if (ring_vec.size() != ws) {
            throw SadException(
                SadError::SerializationCorrupt,
                "ConformalProbabilityCalibrator snapshot ring buffer size mismatch");
        }
        if (sorted_vec.size() > cnt) {
            throw SadException(
                SadError::SerializationCorrupt,
                "ConformalProbabilityCalibrator snapshot sorted size exceeds count");
        }

        // Verify sorted invariant: no NaNs and monotonically non-decreasing.
        for (std::size_t i = 0; i < sorted_vec.size(); ++i) {
            if (std::isnan(sorted_vec[i])) {
                throw SadException(
                    SadError::SerializationCorrupt,
                    "ConformalProbabilityCalibrator snapshot sorted buffer contains NaN");
            }
            if (i > 0 && sorted_vec[i] < sorted_vec[i - 1]) {
                throw SadException(
                    SadError::SerializationCorrupt,
                    "ConformalProbabilityCalibrator snapshot sorted buffer is not sorted");
            }
        }

        // Verify exact consistency between active ring slots and sorted buffer.
        std::vector<double> expected_sorted;
        expected_sorted.reserve(cnt);
        for (std::size_t i = 0; i < cnt; ++i) {
            const double v = ring_vec[i];
            if (!std::isnan(v)) {
                expected_sorted.push_back(v);
            }
        }
        std::sort(expected_sorted.begin(), expected_sorted.end());
        if (expected_sorted.size() != sorted_vec.size() ||
            !std::equal(expected_sorted.begin(), expected_sorted.end(), sorted_vec.begin())) {
            throw SadException(
                SadError::SerializationCorrupt,
                "ConformalProbabilityCalibrator snapshot sorted buffer mismatches ring contents");
        }

        // Construct new state with full capacity pre-reserved (strong exception safety).
        AlignedBuffer<double> new_ring(ws, kDefaultMaxBytes);
        std::memcpy(new_ring.data(), ring_vec.data(), ws * sizeof(double));

        std::vector<double> new_sorted;
        new_sorted.reserve(ws);
        new_sorted.assign(sorted_vec.begin(), sorted_vec.end());

        window_size_ = ws;
        count_ = cnt;
        next_slot_ = nxt;
        ring_ = std::move(new_ring);
        sorted_ = std::move(new_sorted);
    }

    [[nodiscard]] std::size_t window_size() const noexcept { return window_size_; }
    [[nodiscard]] std::size_t window_len() const noexcept { return count_; }
    [[nodiscard]] std::size_t sorted_count() const noexcept { return sorted_.size(); }
    [[nodiscard]] std::size_t sorted_capacity() const noexcept { return sorted_.capacity(); }
    [[nodiscard]] std::span<const double> sorted_view() const noexcept {
        return {sorted_.data(), sorted_.size()};
    }

private:
    static std::size_t validate_window_size(std::size_t ws) {
        if (ws < 1) {
            throw SadException(
                SadError::InvalidArgument,
                "ConformalProbabilityCalibrator window_size must be >= 1");
        }
        std::size_t bytes = 0;
        if (!checked_mul(ws, sizeof(double), bytes) || ws > kMaxWindowSize) {
            throw SadException(
                SadError::Overflow,
                "ConformalProbabilityCalibrator window_size exceeds memory ceiling");
        }
        return ws;
    }

    void fit_partial_unlocked(double score) {
        if (count_ == window_size_) {
            const double oldest = ring_[next_slot_];
            if (!std::isnan(oldest)) {
                auto it = std::lower_bound(sorted_.begin(), sorted_.end(), oldest);
                if (it != sorted_.end() && *it == oldest) {
                    sorted_.erase(it);
                }
            }
        }
        ring_[next_slot_] = score;
        ++next_slot_;
        if (next_slot_ == window_size_) {
            next_slot_ = 0;
        }
        if (count_ < window_size_) {
            ++count_;
        }
        if (!std::isnan(score)) {
            auto ins = std::lower_bound(sorted_.begin(), sorted_.end(), score);
            sorted_.insert(ins, score);
        }
    }

    [[nodiscard]] double transform_partial_unlocked(double score) const noexcept {
        if (count_ == 0 || std::isnan(score)) {
            return 0.0;
        }
        const auto it = std::lower_bound(sorted_.begin(), sorted_.end(), score);
        const auto rank = static_cast<std::size_t>(it - sorted_.begin());
        return static_cast<double>(rank) / static_cast<double>(count_);
    }

    std::size_t window_size_ = 300;
    std::size_t count_ = 0;
    std::size_t next_slot_ = 0;
    AlignedBuffer<double> ring_;
    std::vector<double> sorted_;
    mutable BusyFlag busy_;
};

}  // namespace sad::transforms
