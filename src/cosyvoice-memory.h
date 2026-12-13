#pragma once

#include <cstddef>
#include <cstdint>
#include <format>
#include <forward_list>
#include <iterator>
#include <limits>
#include <map>
#include <new>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// The aliases below route container allocations through the process-wide memory
// pool, which is meant for short-lived per-request scratch (tokenizer buffers,
// text chunking, normalization, small TTS/worker scratch). Blocks above 32 KiB
// bypass the pool anyway, and buffers that a context or worker holds for its
// lifetime would pin the monotonic arena, so use std containers for those: the
// accumulated PCM of a request (`std::vector<float>` in the TTS context) and the
// streaming mel cache (`std::vector<float>` on the worker) are examples.
namespace cosyvoice
{
    void* memory_allocate(std::size_t bytes, std::size_t alignment);
    void  memory_deallocate(void* ptr, std::size_t bytes, std::size_t alignment) noexcept;

    template <class T>
    struct allocator
    {
        using value_type = T;
        using is_always_equal = std::true_type;

        allocator() noexcept = default;

        template <class U>
        allocator(const allocator<U>&) noexcept {}

        template <class U>
        struct rebind
        {
            using other = allocator<U>;
        };

        [[nodiscard]] T* allocate(std::size_t n)
        {
            if (n > (std::numeric_limits<std::size_t>::max)() / sizeof(T))
                throw std::bad_array_new_length();
            return static_cast<T*>(memory_allocate(n * sizeof(T), alignof(T)));
        }

        void deallocate(T* p, std::size_t n) noexcept
        {
            memory_deallocate(p, n * sizeof(T), alignof(T));
        }

        template <class U>
        bool operator==(const allocator<U>&) const noexcept { return true; }

        template <class U>
        bool operator!=(const allocator<U>&) const noexcept { return false; }
    };

    using string  = std::basic_string<char, std::char_traits<char>, allocator<char>>;
    using wstring = std::basic_string<wchar_t, std::char_traits<wchar_t>, allocator<wchar_t>>;

    template <class T>
    using vector = std::vector<T, allocator<T>>;

    template <class Key, class T, class Compare = std::less<Key>>
    using map = std::map<Key, T, Compare, allocator<std::pair<const Key, T>>>;

    template <class Key, class T, class Hash = std::hash<Key>, class KeyEqual = std::equal_to<Key>>
    using unordered_map = std::unordered_map<Key, T, Hash, KeyEqual, allocator<std::pair<const Key, T>>>;

    template <class T>
    using forward_list = std::forward_list<T, allocator<T>>;

    template <class Key, class Hash = std::hash<Key>, class KeyEqual = std::equal_to<Key>>
    using unordered_set = std::unordered_set<Key, Hash, KeyEqual, allocator<Key>>;

    template <class T, class Container = vector<T>, class Compare = std::less<typename Container::value_type>>
    using priority_queue = std::priority_queue<T, Container, Compare>;

    template <class... Args>
    [[nodiscard]] string format_pooled(std::format_string<Args...> fmt, Args&&... args)
    {
        string result;
        std::format_to(std::back_inserter(result), fmt, std::forward<Args>(args)...);
        return result;
    }

    template <class... Args>
    void append_format(string& result, std::format_string<Args...> fmt, Args&&... args)
    {
        std::format_to(std::back_inserter(result), fmt, std::forward<Args>(args)...);
    }
}

using cosyvoice::string;
using cosyvoice::wstring;
using cosyvoice::vector;
using cosyvoice::map;
using cosyvoice::unordered_map;
using cosyvoice::forward_list;
using cosyvoice::unordered_set;
using cosyvoice::priority_queue;
using cosyvoice::format_pooled;
using cosyvoice::append_format;

static_assert(sizeof(string) == sizeof(std::string), "pooled string must not add per-object overhead");
static_assert(sizeof(wstring) == sizeof(std::wstring), "pooled wstring must not add per-object overhead");
static_assert(sizeof(vector<int>) == sizeof(std::vector<int>), "pooled vector must not add per-object overhead");

bool cosyvoice_memory_pool_configure(std::size_t requested_bytes);
