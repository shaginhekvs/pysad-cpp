#pragma once

#include <sad/config.hpp>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

namespace sad {

// ============================================================================
// Non-Blocking Concurrent Same-Instance Guard (RAII)
// ============================================================================

class BusyFlag {
public:
    BusyFlag() noexcept = default;
    BusyFlag(const BusyFlag&) = delete;
    BusyFlag& operator=(const BusyFlag&) = delete;

    [[nodiscard]] bool is_busy() const noexcept {
        return flag_.load(std::memory_order_acquire);
    }

    [[nodiscard]] std::atomic<bool>& raw() noexcept { return flag_; }

private:
    std::atomic<bool> flag_{false};
};

class BusyGuard {
public:
    explicit BusyGuard(std::atomic<bool>& flag) : flag_(flag) {
        bool expected = false;
        if (!flag_.compare_exchange_strong(
                expected, true, std::memory_order_acquire, std::memory_order_relaxed)) {
            throw SadException(
                SadError::ConcurrentAccess,
                "Concurrent mutation/read on stateful detector instance");
        }
    }

    explicit BusyGuard(BusyFlag& busy_flag) : BusyGuard(busy_flag.raw()) {}

    ~BusyGuard() noexcept {
        flag_.store(false, std::memory_order_release);
    }

    BusyGuard(const BusyGuard&) = delete;
    BusyGuard& operator=(const BusyGuard&) = delete;

private:
    std::atomic<bool>& flag_;
};

// ============================================================================
// Persistent Work-Stealing / Dynamic Chunk-Stealing C++20 ThreadPool
// (Uses QOS_CLASS_USER_INITIATED on macOS; intentionally avoids pthread_setaffinity_np)
// ============================================================================

class ThreadPool {
public:
    explicit ThreadPool(std::size_t num_threads = default_thread_count())
        : num_threads_(std::max<std::size_t>(1, num_threads)) {
        workers_.reserve(num_threads_);
        for (std::size_t i = 0; i < num_threads_; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            stopping_ = true;
        }
        queue_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    [[nodiscard]] static std::size_t default_thread_count() noexcept {
        const unsigned int hw = std::thread::hardware_concurrency();
        return hw > 0 ? static_cast<std::size_t>(hw) : 4ULL;
    }

    [[nodiscard]] std::size_t num_threads() const noexcept { return num_threads_; }

    template <typename Fn, typename... Args>
    auto submit(Fn&& fn, Args&&... args)
        -> std::future<std::invoke_result_t<Fn, Args...>> {
        using Result = std::invoke_result_t<Fn, Args...>;
        auto task = std::make_shared<std::packaged_task<Result()>>(
            [f = std::forward<Fn>(fn),
             tup = std::make_tuple(std::forward<Args>(args)...)]() mutable -> Result {
                return std::apply(std::move(f), std::move(tup));
            });
        std::future<Result> fut = task->get_future();
        enqueue([task = std::move(task)]() { (*task)(); });
        return fut;
    }

    // Dynamic chunk-stealing parallel_for: eliminates P/E-core head-of-line blocking
    // on Apple Silicon because faster cores keep pulling remaining chunks atomically.
    template <typename Fn>
    void parallel_for(
        std::size_t begin,
        std::size_t end,
        std::size_t min_grain,
        Fn&& fn) {
        if (end <= begin) {
            return;
        }
        const std::size_t total = end - begin;
        const std::size_t grain = std::max<std::size_t>(1, min_grain);

        // Inline fast path for tiny ranges, single-thread pools, or nested invocations.
        if (total <= grain || num_threads_ <= 1 || current_pool_tls() == this) {
            for (std::size_t i = begin; i < end; ++i) {
                fn(i);
            }
            return;
        }

        const std::size_t max_chunks = (total + grain - 1) / grain;
        const std::size_t target_chunks = num_threads_ * 4;
        const std::size_t chunk_size =
            max_chunks <= target_chunks ? grain : ((total + target_chunks - 1) / target_chunks);
        const std::size_t num_chunks = (total + chunk_size - 1) / chunk_size;
        const std::size_t helpers = std::min(num_threads_ - 1, num_chunks - 1);

        struct SharedState {
            std::atomic<std::size_t> next_idx;
            std::size_t end_idx;
            std::size_t chunk;
            std::mutex done_mutex;
            std::condition_variable done_cv;
            std::size_t remaining_helpers;
            std::mutex err_mutex;
            std::exception_ptr first_err;
        };

        auto state = std::make_shared<SharedState>();
        state->next_idx.store(begin, std::memory_order_relaxed);
        state->end_idx = end;
        state->chunk = chunk_size;
        state->remaining_helpers = helpers;

        auto run_chunks = [&fn, state]() {
            try {
                for (;;) {
                    const std::size_t start =
                        state->next_idx.fetch_add(state->chunk, std::memory_order_relaxed);
                    if (start >= state->end_idx) {
                        break;
                    }
                    const std::size_t stop = std::min(start + state->chunk, state->end_idx);
                    for (std::size_t i = start; i < stop; ++i) {
                        fn(i);
                    }
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(state->err_mutex);
                if (!state->first_err) {
                    state->first_err = std::current_exception();
                }
            }
        };

        for (std::size_t h = 0; h < helpers; ++h) {
            enqueue([run_chunks, state]() {
                run_chunks();
                std::lock_guard<std::mutex> lk(state->done_mutex);
                if (--state->remaining_helpers == 0) {
                    state->done_cv.notify_one();
                }
            });
        }

        // Calling thread participates in work stealing too (mark TLS so nested parallel_for runs inline).
        {
            struct ScopedTlsPool {
                const ThreadPool* prev;
                explicit ScopedTlsPool(const ThreadPool* self) noexcept
                    : prev(current_pool_tls()) {
                    current_pool_tls() = self;
                }
                ~ScopedTlsPool() noexcept { current_pool_tls() = prev; }
            } tls_guard(this);
            run_chunks();
        }

        {
            std::unique_lock<std::mutex> lk(state->done_mutex);
            state->done_cv.wait(lk, [&]() { return state->remaining_helpers == 0; });
        }

        if (state->first_err) {
            std::rethrow_exception(state->first_err);
        }
    }

private:
    static const ThreadPool*& current_pool_tls() noexcept {
        thread_local const ThreadPool* tls_pool = nullptr;
        return tls_pool;
    }

    void enqueue(std::function<void()> task) {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (stopping_) {
                throw SadException(SadError::InvalidArgument, "ThreadPool is stopping");
            }
            tasks_.push_back(std::move(task));
        }
        queue_cv_.notify_one();
    }

    void worker_loop() {
#if defined(__APPLE__)
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
        current_pool_tls() = this;
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(queue_mutex_);
                queue_cv_.wait(lock, [this]() { return stopping_ || !tasks_.empty(); });
                if (stopping_ && tasks_.empty()) {
                    break;
                }
                task = std::move(tasks_.front());
                tasks_.pop_front();
            }
            task();
        }
        current_pool_tls() = nullptr;
    }

    std::size_t num_threads_;
    std::vector<std::thread> workers_;
    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::deque<std::function<void()>> tasks_;
    bool stopping_ = false;
};

// Lock-free concurrent execution helper across independent detector streams.
template <typename Fn>
void run_multi_stream(ThreadPool& pool, std::size_t num_streams, Fn&& fn) {
    pool.parallel_for(0, num_streams, 1, std::forward<Fn>(fn));
}

}  // namespace sad
