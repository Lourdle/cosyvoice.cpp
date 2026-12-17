#include "cosyvoice-internal.h"
#include "cosyvoice-memory.h"
#include "common.h"

#include <atomic>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <limits>
#include <memory_resource>
#include <mutex>
#include <new>
#include <string>
#include <string_view>
#include <system_error>

#include <ggml.h>

namespace
{
    constexpr std::size_t kMaxPoolBlock = 32 * 1024;
    constexpr std::size_t kArenaAlignment = 64 * 1024;
    constexpr std::size_t kPoolChunkBlocks = 8;
    constexpr std::size_t kMaxPoolAlignment = alignof(std::max_align_t);
    constexpr const char* kPoolBytesEnv = "COSYVOICE_MEMORY_POOL_BYTES";

    std::atomic<std::pmr::memory_resource*> g_pool{nullptr};
    std::atomic<bool> g_pool_used{false};
    std::atomic<bool> g_small_allocated{false};
    std::mutex g_init_mutex;
    std::once_flag g_env_once;

    bool g_configured = false;
    bool g_env_checked = false;
    bool g_env_valid = false;
    uint64_t g_env_bytes = 0;

    void* g_pool_storage = nullptr;
    std::pmr::monotonic_buffer_resource* g_pool_arena = nullptr;
    std::pmr::synchronized_pool_resource* g_pool_resource = nullptr;
    std::size_t g_pool_arena_bytes = 0;

    inline
    void log_line(ggml_log_level level, const std::string& line)
    {
        cosyvoice_call_ggml_log_callback(level, line.c_str());
    }

    bool parse_pool_bytes(const char* text, uint64_t& out)
    {
        if (!text)
            return false;

        std::string_view value(text);
        while (!value.empty() && std::isspace(static_cast<unsigned char>(value.front())))
            value.remove_prefix(1);
        while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back())))
            value.remove_suffix(1);
        if (value.empty())
            return false;

        uint64_t parsed = 0;
        const auto [ptr, ec] = std::from_chars(value.data(), value.data() + value.size(), parsed);
        if (ec != std::errc() || ptr != value.data() + value.size())
            return false;

        out = parsed;
        return true;
    }

    void* system_allocate(std::size_t bytes, std::size_t alignment)
    {
        if (alignment > kMaxPoolAlignment)
            return ::operator new(bytes, std::align_val_t(alignment));
        return ::operator new(bytes);
    }

    void system_deallocate(void* ptr, std::size_t alignment) noexcept
    {
        if (alignment > kMaxPoolAlignment)
            ::operator delete(ptr, std::align_val_t(alignment));
        else
            ::operator delete(ptr);
    }

    std::size_t arena_bytes_for(std::size_t requested_bytes)
    {
        return (requested_bytes + kArenaAlignment - 1) & ~(kArenaAlignment - 1);
    }

    bool enable_pool(std::size_t requested_bytes)
    {
        if (requested_bytes > (std::numeric_limits<std::size_t>::max)() - (kArenaAlignment - 1))
        {
            log_line(GGML_LOG_LEVEL_WARN, std::format(
                "memory pool: ignoring request for {} bytes: value is too large.\n", requested_bytes));
            return false;
        }

        const std::size_t arena_bytes = arena_bytes_for(requested_bytes);

        void* storage = nullptr;
        std::pmr::monotonic_buffer_resource* arena = nullptr;
        std::pmr::synchronized_pool_resource* pool = nullptr;
        try
        {
            storage = ::operator new(arena_bytes, std::align_val_t(kArenaAlignment));

            arena = new std::pmr::monotonic_buffer_resource(
                storage, arena_bytes, std::pmr::new_delete_resource());

            std::pmr::pool_options options{};
            options.max_blocks_per_chunk = kPoolChunkBlocks;
            options.largest_required_pool_block = kMaxPoolBlock;
            pool = new std::pmr::synchronized_pool_resource(options, arena);

            log_line(GGML_LOG_LEVEL_INFO, std::format(
                "memory pool: enabled with a {:.1f} MiB arena (pooled blocks up to {} KiB).\n",
                static_cast<double>(arena_bytes) / 1048576.0, kMaxPoolBlock / 1024));

            g_pool_storage = storage;
            g_pool_arena = arena;
            g_pool_resource = pool;
            g_pool_arena_bytes = arena_bytes;
            g_pool.store(pool, std::memory_order_release);
            return true;
        }
        catch (const std::bad_alloc&)
        {
            delete pool;
            delete arena;
            if (storage)
                ::operator delete(storage, std::align_val_t(kArenaAlignment));
            log_line(GGML_LOG_LEVEL_WARN, std::format(
                "memory pool: failed to reserve {:.1f} MiB.\n",
                static_cast<double>(arena_bytes) / 1048576.0));
            return false;
        }
    }

    // Tears the pool down. Fails once the pool has served an allocation, because
    // blocks already handed out would dangle.
    bool teardown_pool_locked()
    {
        if (!g_pool_resource)
            return true;
        if (g_pool_used.load(std::memory_order_relaxed))
            return false;

        g_pool.store(nullptr, std::memory_order_release);
        delete g_pool_resource;
        g_pool_resource = nullptr;
        delete g_pool_arena;
        g_pool_arena = nullptr;
        ::operator delete(g_pool_storage, std::align_val_t(kArenaAlignment));
        g_pool_storage = nullptr;
        g_pool_arena_bytes = 0;
        return true;
    }

    void read_env_locked()
    {
        if (g_env_checked)
            return;
        g_env_checked = true;

        const auto env = get_env_var(kPoolBytesEnv);
        if (!env)
            return;

        uint64_t bytes = 0;
        if (!parse_pool_bytes(env->c_str(), bytes))
        {
            log_line(GGML_LOG_LEVEL_WARN,
                std::format("ignoring invalid {}=\"{}\".\n", kPoolBytesEnv, *env));
            return;
        }

        g_env_valid = true;
        g_env_bytes = bytes;
    }

    // Applies a positive pool size. Requires g_init_mutex.
    bool apply_size_locked(std::size_t target_bytes)
    {
        if (g_pool_resource && g_pool_arena_bytes == arena_bytes_for(target_bytes))
            return true;

        if (!teardown_pool_locked())
        {
            log_line(GGML_LOG_LEVEL_WARN,
                "memory pool: cannot change the pool after pooled containers have allocated.\n");
            return false;
        }

        if (g_small_allocated.load(std::memory_order_relaxed))
        {
            log_line(GGML_LOG_LEVEL_WARN,
                "memory pool: cannot enable after pooled containers have already allocated; "
                "call cosyvoice_init_runtime() before loading models or tokenizers.\n");
            return false;
        }

        return enable_pool(target_bytes);
    }

    // Applies COSYVOICE_MEMORY_POOL_BYTES when the runtime is never initialized explicitly,
    // so the variable keeps working for callers that only load models.
    void apply_env_on_first_use()
    {
        std::lock_guard lock(g_init_mutex);
        read_env_locked();

        if (g_configured || g_pool_resource || !g_env_valid || g_env_bytes == 0)
            return;
        if (g_small_allocated.load(std::memory_order_relaxed))
            return;

        enable_pool(static_cast<std::size_t>(g_env_bytes));
    }
}

void* cosyvoice::memory_allocate(std::size_t bytes, std::size_t alignment)
{
    if (bytes == 0) bytes = 1;

    if (bytes > kMaxPoolBlock || alignment > kMaxPoolAlignment)
        return system_allocate(bytes, alignment);

    auto* pool = g_pool.load(std::memory_order_acquire);
    if (!pool)
    {
        std::call_once(g_env_once, apply_env_on_first_use);
        pool = g_pool.load(std::memory_order_acquire);
    }

    if (!pool)
    {
        g_small_allocated.store(true, std::memory_order_relaxed);
        return system_allocate(bytes, alignment);
    }

    g_pool_used.store(true, std::memory_order_relaxed);
    return pool->allocate(bytes, alignment);
}

void cosyvoice::memory_deallocate(void* ptr, std::size_t bytes, std::size_t alignment) noexcept
{
    if (!ptr) return;

    if (bytes == 0) bytes = 1;

    if (bytes > kMaxPoolBlock || alignment > kMaxPoolAlignment)
    {
        system_deallocate(ptr, alignment);
        return;
    }

    auto* pool = g_pool.load(std::memory_order_acquire);
    if (pool)
        pool->deallocate(ptr, bytes, alignment);
    else
        system_deallocate(ptr, alignment);
}

bool cosyvoice_memory_pool_configure(std::size_t requested_bytes)
{
    std::lock_guard lock(g_init_mutex);
    g_configured = true;

    read_env_locked();

    const auto disable = [](const char* message)
    {
        if (!teardown_pool_locked())
        {
            log_line(GGML_LOG_LEVEL_WARN,
                "memory pool: cannot disable the pool after pooled containers have allocated.\n");
            return false;
        }
        log_line(GGML_LOG_LEVEL_INFO, message);
        return true;
    };

    if (requested_bytes == COSYVOICE_MEMORY_POOL_BYTES_DISABLED)
    {
        if (g_env_valid)
            log_line(GGML_LOG_LEVEL_WARN, std::format(
                "memory pool: memory_pool_bytes disables the pool; ignoring {}.\n", kPoolBytesEnv));
        return disable("memory pool: disabled by memory_pool_bytes.\n");
    }

    if (requested_bytes == 0)
    {
        if (!g_env_valid)
            return disable("memory pool: disabled.\n");
        if (g_env_bytes == 0)
            return disable("memory pool: disabled by COSYVOICE_MEMORY_POOL_BYTES=0.\n");
        return apply_size_locked(static_cast<std::size_t>(g_env_bytes));
    }

    if (g_env_valid)
        log_line(GGML_LOG_LEVEL_WARN,
            "memory pool: memory_pool_bytes overrides COSYVOICE_MEMORY_POOL_BYTES.\n");

    return apply_size_locked(requested_bytes);
}
