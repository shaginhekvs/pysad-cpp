#pragma once

#include <sad/config.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <span>
#include <thread>
#include <type_traits>
#include <utility>

namespace sad {

// ============================================================================
// Tier 3: Hot-Path Allocation Counter & Cache-Line-Aligned Heap Buffers
// ============================================================================

[[nodiscard]] std::uint64_t hot_path_alloc_count() noexcept;
void reset_hot_path_alloc_count() noexcept;
void record_hot_path_alloc(std::uint64_t count = 1) noexcept;

class ScopedHotPathGuard {
public:
    ScopedHotPathGuard() noexcept : start_count_(hot_path_alloc_count()) {}

    [[nodiscard]] std::uint64_t allocs() const noexcept {
        return hot_path_alloc_count() - start_count_;
    }

    [[nodiscard]] bool had_allocs() const noexcept {
        return allocs() > 0;
    }

    void verify_zero(const char* context = "hot path") const {
        const std::uint64_t delta = allocs();
        if (delta != 0) {
            throw SadException(
                SadError::OutOfMemory,
                std::string("Unexpected heap allocations (") + std::to_string(delta) +
                    ") observed during " + context);
        }
    }

private:
    std::uint64_t start_count_;
};

[[nodiscard]] void* aligned_alloc_bytes(std::size_t bytes, std::size_t alignment = kCacheLine);
void aligned_free_bytes(void* ptr) noexcept;

template <typename T, std::size_t Alignment = kCacheLine>
class AlignedBuffer {
    static_assert(is_power_of_two(Alignment), "Alignment must be a power of two");
    static_assert(Alignment >= alignof(T), "Alignment must be >= alignof(T)");

public:
    explicit AlignedBuffer(std::size_t max_bytes = kDefaultMaxBytes) noexcept
        : max_bytes_(max_bytes) {}

    explicit AlignedBuffer(std::size_t initial_size, std::size_t max_bytes)
        : max_bytes_(max_bytes) {
        resize(initial_size);
    }

    ~AlignedBuffer() {
        release();
    }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : data_(other.data_),
          size_(other.size_),
          capacity_(other.capacity_),
          max_bytes_(other.max_bytes_) {
        other.data_ = nullptr;
        other.size_ = 0;
        other.capacity_ = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            release();
            data_ = other.data_;
            size_ = other.size_;
            capacity_ = other.capacity_;
            max_bytes_ = other.max_bytes_;
            other.data_ = nullptr;
            other.size_ = 0;
            other.capacity_ = 0;
        }
        return *this;
    }

    void reserve(std::size_t new_cap) {
        if (new_cap <= capacity_) {
            return;
        }
        std::size_t bytes = 0;
        if (!checked_mul(new_cap, sizeof(T), bytes)) {
            throw SadException(SadError::Overflow, "AlignedBuffer reserve byte overflow");
        }
        if (bytes > max_bytes_) {
            throw SadException(
                SadError::OutOfMemory,
                "AlignedBuffer exceeds max_bytes ceiling (" + std::to_string(bytes) +
                    " > " + std::to_string(max_bytes_) + ")");
        }

        void* raw = aligned_alloc_bytes(bytes, Alignment);
        T* next = static_cast<T*>(raw);
        if constexpr (std::is_trivially_copyable_v<T>) {
            if (size_ > 0) {
                std::memcpy(next, data_, size_ * sizeof(T));
            }
        } else {
            std::size_t constructed = 0;
            try {
                for (; constructed < size_; ++constructed) {
                    std::construct_at(next + constructed, std::move_if_noexcept(data_[constructed]));
                }
            } catch (...) {
                for (std::size_t i = constructed; i > 0; --i) {
                    std::destroy_at(next + (i - 1));
                }
                aligned_free_bytes(raw);
                throw;
            }
            for (std::size_t i = size_; i > 0; --i) {
                std::destroy_at(data_ + (i - 1));
            }
        }
        aligned_free_bytes(data_);
        data_ = next;
        capacity_ = new_cap;
    }

    void resize(std::size_t new_size) {
        if (new_size > capacity_) {
            reserve(new_size);
        }
        if (new_size > size_) {
            if constexpr (std::is_trivially_default_constructible_v<T>) {
                std::memset(data_ + size_, 0, (new_size - size_) * sizeof(T));
            } else {
                for (std::size_t i = size_; i < new_size; ++i) {
                    std::construct_at(data_ + i);
                }
            }
        } else if (new_size < size_) {
            if constexpr (!std::is_trivially_destructible_v<T>) {
                for (std::size_t i = size_; i > new_size; --i) {
                    std::destroy_at(data_ + (i - 1));
                }
            }
        }
        size_ = new_size;
    }

    void clear() noexcept {
        if constexpr (!std::is_trivially_destructible_v<T>) {
            for (std::size_t i = size_; i > 0; --i) {
                std::destroy_at(data_ + (i - 1));
            }
        }
        size_ = 0;
    }

    void scrub_and_clear() noexcept {
        clear();
        if (data_ != nullptr && capacity_ > 0) {
            secure_zero(data_, capacity_ * sizeof(T));
        }
    }

    [[nodiscard]] T* data() noexcept { return data_; }
    [[nodiscard]] const T* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::size_t bytes_allocated() const noexcept { return capacity_ * sizeof(T); }
    [[nodiscard]] std::size_t max_bytes() const noexcept { return max_bytes_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    [[nodiscard]] std::span<T> span() noexcept { return {data_, size_}; }
    [[nodiscard]] std::span<const T> span() const noexcept { return {data_, size_}; }

    [[nodiscard]] T& operator[](std::size_t i) noexcept { return data_[i]; }
    [[nodiscard]] const T& operator[](std::size_t i) const noexcept { return data_[i]; }

private:
    void release() noexcept {
        clear();
        if (data_ != nullptr) {
            aligned_free_bytes(data_);
            data_ = nullptr;
        }
        capacity_ = 0;
    }

    T* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t capacity_ = 0;
    std::size_t max_bytes_ = kDefaultMaxBytes;
};

// ============================================================================
// Tier 2: Per-Stream Cache-Line-Aligned Monotonic ScratchArena
// ============================================================================

class ScratchArena {
public:
    explicit ScratchArena(
        std::size_t capacity_bytes = 256ULL * 1024ULL,
        std::size_t max_bytes = kDefaultMaxBytes)
        : capacity_(capacity_bytes), max_bytes_(max_bytes) {
        if (capacity_bytes == 0) {
            throw SadException(SadError::InvalidArgument, "ScratchArena capacity must be > 0");
        }
        if (capacity_bytes > max_bytes_) {
            throw SadException(SadError::OutOfMemory, "ScratchArena capacity exceeds max_bytes");
        }
        base_ = static_cast<std::uint8_t*>(aligned_alloc_bytes(capacity_, kCacheLine));
    }

    ~ScratchArena() {
        if (base_ != nullptr) {
            if (dirty_bytes_ > 0) {
                secure_zero(base_, dirty_bytes_);
            }
            aligned_free_bytes(base_);
            base_ = nullptr;
        }
    }

    ScratchArena(const ScratchArena&) = delete;
    ScratchArena& operator=(const ScratchArena&) = delete;

    ScratchArena(ScratchArena&& other) noexcept
        : base_(other.base_),
          capacity_(other.capacity_),
          max_bytes_(other.max_bytes_),
          offset_(other.offset_),
          dirty_bytes_(other.dirty_bytes_),
          high_water_mark_(other.high_water_mark_) {
        other.base_ = nullptr;
        other.capacity_ = 0;
        other.offset_ = 0;
        other.dirty_bytes_ = 0;
        other.high_water_mark_ = 0;
    }

    ScratchArena& operator=(ScratchArena&& other) noexcept {
        if (this != &other) {
            if (base_ != nullptr) {
                if (dirty_bytes_ > 0) {
                    secure_zero(base_, dirty_bytes_);
                }
                aligned_free_bytes(base_);
            }
            base_ = other.base_;
            capacity_ = other.capacity_;
            max_bytes_ = other.max_bytes_;
            offset_ = other.offset_;
            dirty_bytes_ = other.dirty_bytes_;
            high_water_mark_ = other.high_water_mark_;
            other.base_ = nullptr;
            other.capacity_ = 0;
            other.offset_ = 0;
            other.dirty_bytes_ = 0;
            other.high_water_mark_ = 0;
        }
        return *this;
    }

    [[nodiscard]] void* allocate_raw(std::size_t bytes, std::size_t alignment = kCacheLine) {
        if (!is_power_of_two(alignment)) {
            throw SadException(SadError::InvalidArgument, "ScratchArena alignment must be power of two");
        }
        std::size_t aligned_off = 0;
        if (!align_up(offset_, alignment, aligned_off)) {
            throw SadException(SadError::Overflow, "ScratchArena alignment overflow");
        }
        std::size_t next_off = 0;
        if (!checked_add(aligned_off, bytes, next_off)) {
            throw SadException(SadError::Overflow, "ScratchArena allocation overflow");
        }
        if (next_off > capacity_) {
            throw SadException(
                SadError::OutOfMemory,
                "ScratchArena exhausted (" + std::to_string(next_off) +
                    " > " + std::to_string(capacity_) + ")");
        }
        offset_ = next_off;
        if (offset_ > dirty_bytes_) {
            dirty_bytes_ = offset_;
        }
        if (offset_ > high_water_mark_) {
            high_water_mark_ = offset_;
        }
        return base_ + aligned_off;
    }

    template <typename T>
    [[nodiscard]] T* allocate(
        std::size_t count,
        std::size_t alignment = (alignof(T) > kCacheLine ? alignof(T) : kCacheLine)) {
        static_assert(std::is_trivially_destructible_v<T>,
                      "ScratchArena::allocate<T> requires trivially destructible T");
        std::size_t bytes = 0;
        if (!checked_mul(count, sizeof(T), bytes)) {
            throw SadException(SadError::Overflow, "ScratchArena typed allocation overflow");
        }
        return static_cast<T*>(allocate_raw(bytes, alignment));
    }

    template <typename T>
    [[nodiscard]] std::span<T> allocate_span(std::size_t count) {
        return {allocate<T>(count), count};
    }

    void reset() noexcept {
        offset_ = 0;
    }

    // Zeroes all bytes ever touched since last scrub (cross-tenant isolation) and resets offset.
    void scrub_and_reset() noexcept {
        if (base_ != nullptr && dirty_bytes_ > 0) {
            secure_zero(base_, dirty_bytes_);
        }
        offset_ = 0;
        dirty_bytes_ = 0;
    }

    [[nodiscard]] std::size_t used_bytes() const noexcept { return offset_; }
    [[nodiscard]] std::size_t capacity_bytes() const noexcept { return capacity_; }
    [[nodiscard]] std::size_t dirty_bytes() const noexcept { return dirty_bytes_; }
    [[nodiscard]] std::size_t high_water_mark() const noexcept { return high_water_mark_; }
    [[nodiscard]] const std::uint8_t* raw_base() const noexcept { return base_; }

    class ScopedMark {
    public:
        explicit ScopedMark(ScratchArena& arena) noexcept
            : arena_(arena), saved_offset_(arena.offset_) {}
        ~ScopedMark() noexcept { arena_.offset_ = saved_offset_; }
        ScopedMark(const ScopedMark&) = delete;
        ScopedMark& operator=(const ScopedMark&) = delete;

    private:
        ScratchArena& arena_;
        std::size_t saved_offset_;
    };

private:
    std::uint8_t* base_ = nullptr;
    std::size_t capacity_ = 0;
    std::size_t max_bytes_ = kDefaultMaxBytes;
    std::size_t offset_ = 0;
    std::size_t dirty_bytes_ = 0;
    std::size_t high_water_mark_ = 0;
};

// ============================================================================
// Tier 1: Generational SlabPool<T> with Lock-Free MPSC Remote-Free List
// ============================================================================

struct Handle {
    std::uint32_t idx = kInvalidIndex;
    std::uint32_t gen = 0;

    [[nodiscard]] constexpr bool valid() const noexcept {
        return idx != kInvalidIndex && gen != 0;
    }

    [[nodiscard]] constexpr bool operator==(const Handle& other) const noexcept = default;

    [[nodiscard]] constexpr std::uint64_t pack() const noexcept {
        return (static_cast<std::uint64_t>(gen) << 32) | static_cast<std::uint64_t>(idx);
    }

    [[nodiscard]] static constexpr Handle unpack(std::uint64_t packed) noexcept {
        return Handle{
            static_cast<std::uint32_t>(packed & 0xFFFFFFFFu),
            static_cast<std::uint32_t>(packed >> 32)};
    }
};

static_assert(sizeof(Handle) == 8, "Handle must be 64 bits");

template <typename T>
class SlabPool {
public:
    static constexpr std::size_t kMaxSlabs = 4096;
    static constexpr std::size_t kDefaultSlabSlots = 1024;

    explicit SlabPool(
        std::size_t slab_slots = kDefaultSlabSlots,
        std::size_t max_bytes = kDefaultMaxBytes)
        : slab_slots_(slab_slots),
          slab_mask_(slab_slots - 1),
          max_bytes_(max_bytes),
          owner_thread_id_(std::this_thread::get_id()) {
        if (!is_power_of_two(slab_slots_) || slab_slots_ == 0) {
            throw SadException(SadError::InvalidArgument, "SlabPool slab_slots must be power of two");
        }
        std::size_t shift = 0;
        std::size_t tmp = slab_slots_;
        while (tmp > 1) {
            tmp >>= 1;
            ++shift;
        }
        slab_shift_ = shift;
        for (auto& ptr : slabs_) {
            ptr.store(nullptr, std::memory_order_relaxed);
        }
    }

    ~SlabPool() {
        // Safe to drain pending remote frees before teardown.
        drain_remote_frees();
        const std::uint32_t count = num_slabs_.load(std::memory_order_acquire);
        for (std::uint32_t s = 0; s < count; ++s) {
            Slot* slab = slabs_[s].load(std::memory_order_acquire);
            if (slab == nullptr) {
                continue;
            }
            for (std::size_t i = 0; i < slab_slots_; ++i) {
                const std::uint64_t m = slab[i].meta.load(std::memory_order_relaxed);
                if (unpack_state(m) == SlotState::Live) {
                    std::destroy_at(slab[i].ptr());
                }
                std::destroy_at(&slab[i]);
            }
            aligned_free_bytes(slab);
        }
    }

    SlabPool(const SlabPool&) = delete;
    SlabPool& operator=(const SlabPool&) = delete;

    // Pre-allocates enough slabs to hold at least `min_slots` without hot-path allocations.
    void reserve_slots(std::size_t min_slots) {
        while (capacity() < min_slots) {
            allocate_new_slab();
        }
    }

    // Allows transferring ownership to a new thread while no concurrent access is active.
    void adopt_owner_thread() noexcept {
        owner_thread_id_ = std::this_thread::get_id();
    }

    template <typename... Args>
    [[nodiscard]] Handle allocate(Args&&... args) {
        if (local_head_ == kInvalidIndex) {
            drain_remote_frees();
        }
        if (local_head_ == kInvalidIndex) {
            allocate_new_slab();
        }

        const std::uint32_t idx = local_head_;
        Slot& slot = slot_at_owner(idx);
        local_head_ = slot.local_next;
        slot.local_next = kInvalidIndex;

        const std::uint64_t m = slot.meta.load(std::memory_order_relaxed);
        const std::uint32_t gen = unpack_gen(m);

        try {
            std::construct_at(slot.ptr(), std::forward<Args>(args)...);
        } catch (...) {
            slot.local_next = local_head_;
            local_head_ = idx;
            throw;
        }

        slot.meta.store(pack_meta(SlotState::Live, gen), std::memory_order_release);
        live_count_.fetch_add(1, std::memory_order_relaxed);
        return Handle{idx, gen};
    }

    // Thread-safe deallocation: owner thread uses O(1) local intrusive freelist;
    // remote threads (e.g., cross-thread Python GC finalizers) push to lock-free MPSC list.
    // Returns false if handle is invalid, stale (ABA), or already freed.
    bool deallocate(Handle h) noexcept {
        if (!h.valid()) {
            return false;
        }
        const std::uint32_t s = static_cast<std::uint32_t>(h.idx >> slab_shift_);
        const std::uint32_t num = num_slabs_.load(std::memory_order_acquire);
        if (s >= num) {
            return false;
        }
        Slot* slab = slabs_[s].load(std::memory_order_acquire);
        if (slab == nullptr) {
            return false;
        }
        Slot& slot = slab[h.idx & slab_mask_];
        std::uint64_t expected = pack_meta(SlotState::Live, h.gen);

        if (std::this_thread::get_id() == owner_thread_id_) {
            const std::uint64_t desired = pack_meta(SlotState::Free, next_gen(h.gen));
            if (!slot.meta.compare_exchange_strong(
                    expected, desired,
                    std::memory_order_acq_rel, std::memory_order_acquire)) {
                return false;
            }
            std::destroy_at(slot.ptr());
            slot.local_next = local_head_;
            local_head_ = h.idx;
            live_count_.fetch_sub(1, std::memory_order_relaxed);
            drain_remote_frees();
            return true;
        }

        // Remote thread: transition Live -> RemotePending exclusively, then push to MPSC list.
        const std::uint64_t pending = pack_meta(SlotState::RemotePending, h.gen);
        if (!slot.meta.compare_exchange_strong(
                expected, pending,
                std::memory_order_acq_rel, std::memory_order_acquire)) {
            return false;
        }

        std::uint32_t old_head = remote_head_.load(std::memory_order_relaxed);
        for (;;) {
            slot.remote_next.store(old_head, std::memory_order_relaxed);
            if (remote_head_.compare_exchange_weak(
                    old_head, h.idx,
                    std::memory_order_release, std::memory_order_relaxed)) {
                break;
            }
        }
        live_count_.fetch_sub(1, std::memory_order_relaxed);
        return true;
    }

    // Drains all nodes freed from remote threads back into the owner's local freelist.
    // Must only be called on the owner thread (or during teardown).
    std::size_t drain_remote_frees() noexcept {
        if (remote_head_.load(std::memory_order_relaxed) == kInvalidIndex) {
            return 0;
        }
        std::uint32_t cur = remote_head_.exchange(kInvalidIndex, std::memory_order_acq_rel);
        std::size_t drained = 0;
        while (cur != kInvalidIndex) {
            Slot& slot = slot_at_owner(cur);
            const std::uint32_t next = slot.remote_next.load(std::memory_order_relaxed);
            slot.remote_next.store(kInvalidIndex, std::memory_order_relaxed);

            const std::uint64_t m = slot.meta.load(std::memory_order_acquire);
            const std::uint32_t gen = unpack_gen(m);

            std::destroy_at(slot.ptr());
            slot.meta.store(pack_meta(SlotState::Free, next_gen(gen)), std::memory_order_release);

            slot.local_next = local_head_;
            local_head_ = cur;
            ++drained;
            cur = next;
        }
        return drained;
    }

    [[nodiscard]] bool is_alive(Handle h) const noexcept {
        return try_get(h) != nullptr;
    }

    [[nodiscard]] T* try_get(Handle h) noexcept {
        if (!h.valid()) {
            return nullptr;
        }
        const std::uint32_t s = static_cast<std::uint32_t>(h.idx >> slab_shift_);
        if (s >= num_slabs_.load(std::memory_order_acquire)) {
            return nullptr;
        }
        Slot* slab = slabs_[s].load(std::memory_order_acquire);
        if (slab == nullptr) {
            return nullptr;
        }
        Slot& slot = slab[h.idx & slab_mask_];
        const std::uint64_t m = slot.meta.load(std::memory_order_acquire);
        if (unpack_state(m) != SlotState::Live || unpack_gen(m) != h.gen) {
            return nullptr;
        }
        return slot.ptr();
    }

    [[nodiscard]] const T* try_get(Handle h) const noexcept {
        return const_cast<SlabPool*>(this)->try_get(h);
    }

    [[nodiscard]] T& get(Handle h) {
        T* p = try_get(h);
        if (p == nullptr) {
            throw SadException(
                SadError::InvalidHandle,
                "Stale, freed, or out-of-bounds SlabPool handle (idx=" +
                    std::to_string(h.idx) + ", gen=" + std::to_string(h.gen) + ")");
        }
        return *p;
    }

    [[nodiscard]] const T& get(Handle h) const {
        const T* p = try_get(h);
        if (p == nullptr) {
            throw SadException(
                SadError::InvalidHandle,
                "Stale, freed, or out-of-bounds SlabPool handle (idx=" +
                    std::to_string(h.idx) + ", gen=" + std::to_string(h.gen) + ")");
        }
        return *p;
    }

    [[nodiscard]] std::size_t live_count() const noexcept {
        return live_count_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::size_t capacity() const noexcept {
        return static_cast<std::size_t>(num_slabs_.load(std::memory_order_acquire)) * slab_slots_;
    }

    [[nodiscard]] std::size_t bytes_allocated() const noexcept {
        return bytes_allocated_.load(std::memory_order_acquire);
    }

    [[nodiscard]] std::size_t max_bytes() const noexcept { return max_bytes_; }

private:
    enum class SlotState : std::uint32_t {
        Free = 0,
        Live = 1,
        RemotePending = 2
    };

    static constexpr std::uint64_t pack_meta(SlotState state, std::uint32_t gen) noexcept {
        return (static_cast<std::uint64_t>(state) << 32) | static_cast<std::uint64_t>(gen);
    }

    static constexpr SlotState unpack_state(std::uint64_t meta) noexcept {
        return static_cast<SlotState>(meta >> 32);
    }

    static constexpr std::uint32_t unpack_gen(std::uint64_t meta) noexcept {
        return static_cast<std::uint32_t>(meta & 0xFFFFFFFFu);
    }

    static constexpr std::uint32_t next_gen(std::uint32_t gen) noexcept {
        const std::uint32_t g = gen + 1u;
        return g == 0u ? 1u : g;
    }

    struct Slot {
        std::atomic<std::uint64_t> meta{pack_meta(SlotState::Free, 1u)};
        std::atomic<std::uint32_t> remote_next{kInvalidIndex};
        std::uint32_t local_next{kInvalidIndex};
        alignas(T) unsigned char storage[sizeof(T)]{};

        T* ptr() noexcept { return std::launder(reinterpret_cast<T*>(storage)); }
        const T* ptr() const noexcept { return std::launder(reinterpret_cast<const T*>(storage)); }
    };

    Slot& slot_at_owner(std::uint32_t idx) noexcept {
        const std::uint32_t s = static_cast<std::uint32_t>(idx >> slab_shift_);
        Slot* slab = slabs_[s].load(std::memory_order_relaxed);
        return slab[idx & slab_mask_];
    }

    void allocate_new_slab() {
        const std::uint32_t s = num_slabs_.load(std::memory_order_relaxed);
        if (s >= kMaxSlabs) {
            throw SadException(SadError::OutOfMemory, "SlabPool reached maximum slab count");
        }
        std::size_t slab_bytes = 0;
        if (!checked_mul(slab_slots_, sizeof(Slot), slab_bytes)) {
            throw SadException(SadError::Overflow, "SlabPool slab size overflow");
        }
        const std::size_t cur_bytes = bytes_allocated_.load(std::memory_order_relaxed);
        std::size_t next_bytes = 0;
        if (!checked_add(cur_bytes, slab_bytes, next_bytes)) {
            throw SadException(SadError::Overflow, "SlabPool total bytes overflow");
        }
        if (next_bytes > max_bytes_) {
            throw SadException(
                SadError::OutOfMemory,
                "SlabPool exceeds max_bytes ceiling (" + std::to_string(next_bytes) +
                    " > " + std::to_string(max_bytes_) + ")");
        }

        constexpr std::size_t kSlabAlign = alignof(Slot) > kCacheLine ? alignof(Slot) : kCacheLine;
        void* raw = aligned_alloc_bytes(slab_bytes, kSlabAlign);
        Slot* slab = static_cast<Slot*>(raw);
        const std::uint32_t base_idx = static_cast<std::uint32_t>(static_cast<std::size_t>(s) * slab_slots_);
        for (std::size_t i = 0; i < slab_slots_; ++i) {
            std::construct_at(&slab[i]);
            slab[i].local_next = (i + 1 < slab_slots_)
                                     ? static_cast<std::uint32_t>(base_idx + i + 1)
                                     : local_head_;
        }

        slabs_[s].store(slab, std::memory_order_release);
        num_slabs_.store(s + 1, std::memory_order_release);
        bytes_allocated_.store(next_bytes, std::memory_order_release);
        local_head_ = base_idx;
    }

    std::size_t slab_slots_;
    std::size_t slab_mask_;
    std::size_t slab_shift_ = 0;
    std::size_t max_bytes_;
    std::thread::id owner_thread_id_;

    std::array<std::atomic<Slot*>, kMaxSlabs> slabs_{};
    std::atomic<std::uint32_t> num_slabs_{0};
    std::atomic<std::size_t> bytes_allocated_{0};
    std::atomic<std::size_t> live_count_{0};

    // Separate owner-only local freelist from cross-thread MPSC remote_head_ to avoid false sharing.
    alignas(kCacheLine) std::uint32_t local_head_{kInvalidIndex};
    alignas(kCacheLine) std::atomic<std::uint32_t> remote_head_{kInvalidIndex};
};

}  // namespace sad
