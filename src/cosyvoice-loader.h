#pragma once

#include <array>
#include <cstdint>
#include <string_view>
#include <vector>
#include <utility>

#include "cosyvoice-internal.h"
#include "gguf_parser.h"

inline
string combine_prefix(std::string_view prefix, std::string_view name)
{
    if (prefix.empty())
        return string(name);
    else
        return format_pooled("{}.{}", prefix, name);
}

// ---------------------------------------------------------------------------
// Metadata loader — wraps parsed_context, provides compatible API
// ---------------------------------------------------------------------------

struct gguf_metadata_loader
{
    gguf_parser& parser;

    explicit gguf_metadata_loader(gguf_parser* c) : parser(*c) {}
    explicit gguf_metadata_loader(gguf_parser& c) : parser(c) {}

    operator bool() const { return true; }

    template<typename T>
    bool get_metadata(std::string_view prefix, std::string_view name, T& value) const
    {
        return get_metadata(combine_prefix(prefix, name), value);
    }

    template<typename T>
    bool get_metadata(std::string_view key_name, T& value) const
    {
        int64_t id = parser.find_key(key_name);
        if (id < 0) return false;

        if constexpr (std::is_same_v<T, int32_t>)
            value = parser.val_i32(id);
        else if constexpr (std::is_same_v<T, uint32_t>)
            value = parser.val_u32(id);
        else if constexpr (std::is_same_v<T, float>)
            value = parser.val_f32(id);
        else static_assert("unsupported type");
        return true;
    }

    std::string_view get_string(const char* key_name) const
    {
        int64_t id = parser.find_key(key_name);
        GGML_ASSERT(id >= 0);
        return parser.val_str(id);
    }

    int64_t find_key(std::string_view key_name) const
    {
        return parser.find_key(key_name);
    }

    bool find_metadata_key(std::string_view key_name, int64_t& key_id) const
    {
        key_id = parser.find_key(key_name);
        return key_id >= 0;
    }
};

// ---------------------------------------------------------------------------
// Full GGUF loader — metadata + tensor resolution, zero-copy from mmap
// ---------------------------------------------------------------------------

struct gguf_loader : gguf_metadata_loader
{
    struct derived_tensor
    {
        string name;
        ggml_tensor** dest;
        std::array<int64_t, GGML_MAX_DIMS> ne;
        std::vector<float> data;
    };

    ggml_context* ggml_ctx = nullptr;

    gguf_loader(gguf_parser& parser, const void* data, size_t size) :
        gguf_metadata_loader(parser),
        ggml_ctx(nullptr)
    {
        parser.parse(static_cast<const uint8_t*>(data), size, &ggml_ctx);
    }
    gguf_loader(const gguf_loader&) = delete;
    gguf_loader(gguf_loader&&) = delete;

    ~gguf_loader() { close(); }

    void close()
    {
        if (ggml_ctx)
        {
            ggml_free(ggml_ctx);
            ggml_ctx = nullptr;
        }
    }

    operator ggml_context* () const { return ggml_ctx; }

    ggml_tensor* get_gguf_tensor(std::string_view prefix, std::string_view name, bool optional = false) const
    {
        auto tensor = ggml_get_tensor(ggml_ctx, combine_prefix(prefix, name).c_str());
        GGML_ASSERT(optional || tensor);
        return tensor;
    }

    void register_tensor(std::string_view prefix, std::string_view name, ggml_tensor** tensor)
    {
        tensors.emplace_back(combine_prefix(prefix, name), tensor);
    }

    void register_derived_tensor(
        std::string_view prefix,
        std::string_view name,
        ggml_tensor** dest,
        const std::array<int64_t, GGML_MAX_DIMS>& ne,
        std::vector<float> data)
    {
        derived_tensors.push_back({combine_prefix(prefix, name), dest, ne, std::move(data)});
    }

    vector<std::pair<string, ggml_tensor**>> tensors;
    vector<derived_tensor> derived_tensors;
};
