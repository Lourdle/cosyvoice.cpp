// Synthetic GGUF parser regression.
//
// Builds tiny GGUF buffers in memory and checks that malformed or truncated
// files are rejected instead of producing out-of-range tensor views. No model,
// backend, or runtime initialization is needed.
//
// Usage:
//   test-gguf-parser [model.gguf ...]
//
// With no arguments it runs the synthetic cases. Each additional path is parsed
// from a file mapping, which validates real models without loading a backend.
#include "gguf_parser.h"
#include "tool_common.h"

#include <ggml.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
struct gguf_bytes
{
    std::vector<uint8_t> bytes;
    size_t data_start = 0;
};

struct gguf_builder
{
    std::vector<uint8_t> bytes;

    template<typename T>
    void put(T value)
    {
        const auto offset = bytes.size();
        bytes.resize(offset + sizeof(T));
        std::memcpy(bytes.data() + offset, &value, sizeof(T));
    }

    void raw(std::string_view value)
    {
        bytes.insert(bytes.end(), value.begin(), value.end());
    }

    void text(std::string_view value)
    {
        put<uint64_t>(value.size());
        raw(value);
    }
};

size_t align_up(size_t value, size_t alignment)
{
    return (value + alignment - 1) & ~(alignment - 1);
}

// One F32 tensor named `name`, optionally with a `general.alignment` KV entry.
// `payload` is the number of bytes placed after the data-section start, so a
// value smaller than the tensor needs truncates it.
gguf_bytes make_gguf(
    std::string_view name = "t",
    int64_t ne0 = 4,
    int32_t type = GGML_TYPE_F32,
    uint64_t offset = 0,
    uint32_t alignment = 32,
    uint32_t declared_alignment = 0,
    size_t payload = 16)
{
    gguf_builder b;
    b.raw(GGUF_MAGIC);
    b.put<uint32_t>(3);
    b.put<int64_t>(1);
    b.put<int64_t>(declared_alignment != 0 ? 1 : 0);
    if (declared_alignment != 0)
    {
        b.text("general.alignment");
        b.put<uint32_t>(GGUF_TYPE_UINT32);
        b.put<uint32_t>(declared_alignment);
    }
    b.text(name);
    b.put<uint32_t>(1);
    b.put<int64_t>(ne0);
    b.put<int32_t>(type);
    b.put<uint64_t>(offset);

    gguf_bytes out;
    out.data_start = align_up(b.bytes.size(), alignment);
    b.bytes.resize(out.data_start, 0);
    b.bytes.resize(out.data_start + payload, 0);
    out.bytes = std::move(b.bytes);
    return out;
}

// One tensor with explicit dimensions, used for adversarial dimension cases.
gguf_bytes make_gguf_dims(
    std::string_view name,
    const std::vector<int64_t>& dims,
    int32_t type = GGML_TYPE_F32,
    uint64_t offset = 0,
    uint32_t alignment = 32,
    size_t payload = 0)
{
    gguf_builder b;
    b.raw(GGUF_MAGIC);
    b.put<uint32_t>(3);
    b.put<int64_t>(1);
    b.put<int64_t>(0);
    b.text(name);
    b.put<uint32_t>(static_cast<uint32_t>(dims.size()));
    for (const auto dim : dims)
        b.put<int64_t>(dim);
    b.put<int32_t>(type);
    b.put<uint64_t>(offset);

    gguf_bytes out;
    out.data_start = align_up(b.bytes.size(), alignment);
    b.bytes.resize(out.data_start, 0);
    b.bytes.resize(out.data_start + payload, 0);
    out.bytes = std::move(b.bytes);
    return out;
}

gguf_bytes make_empty_gguf()
{
    gguf_builder b;
    b.raw(GGUF_MAGIC);
    b.put<uint32_t>(3);
    b.put<int64_t>(0);
    b.put<int64_t>(0);

    gguf_bytes out;
    out.data_start = align_up(b.bytes.size(), GGUF_DEFAULT_ALIGNMENT);
    b.bytes.resize(out.data_start, 0);
    out.bytes = std::move(b.bytes);
    return out;
}

template<typename T>
void patch(std::vector<uint8_t>& bytes, size_t offset, T value)
{
    std::memcpy(bytes.data() + offset, &value, sizeof(T));
}

bool report(const char* label, bool pass)
{
    std::printf("[%s] %s\n", pass ? "PASS" : "FAIL", label);
    return pass;
}

bool parse_ok(const std::vector<uint8_t>& bytes)
{
    gguf_parser parser;
    return parser.parse(bytes.data(), bytes.size(), nullptr);
}

bool expect_parse(const char* label, const std::vector<uint8_t>& bytes, bool expected)
{
    return report(label, parse_ok(bytes) == expected);
}

bool parse_file(const char* filename)
{
    file_mmap mmap(filename);
    if (!mmap)
    {
        std::printf("[FAIL] open %s\n", filename);
        return false;
    }

    gguf_parser parser;
    const bool ok = parser.parse(static_cast<const uint8_t*>(mmap.data()), mmap.size(), nullptr);

    bool sizes_match = true;
    for (const auto& info : parser.info)
        sizes_match &= info.nbytes == ggml_nbytes(&info.t);

    std::printf("[%s] %s (%zu tensors, alignment %zu, sizes %s)\n",
        ok && sizes_match ? "PASS" : "FAIL", filename, parser.info.size(), parser.alignment,
        sizes_match ? "match" : "differ");
    return ok && sizes_match;
}

bool run_tests()
{    bool all = true;

    const auto valid = make_gguf();
    {
        gguf_parser parser;
        const bool ok = parser.parse(valid.bytes.data(), valid.bytes.size(), nullptr);
        all &= report("valid file parses", ok);
        if (ok)
        {
            all &= report("one tensor", parser.info.size() == 1);
            all &= report("default alignment", parser.alignment == GGUF_DEFAULT_ALIGNMENT);
            all &= report("tensor name", std::strcmp(parser.info[0].t.name, "t") == 0);
            all &= report("tensor type", parser.info[0].t.type == GGML_TYPE_F32);
            all &= report("tensor ne0", parser.info[0].t.ne[0] == 4);
            all &= report("tensor nbytes", parser.info[0].nbytes == 16);
            all &= report("tensor nbytes matches ggml", ggml_nbytes(&parser.info[0].t) == parser.info[0].nbytes);
            all &= report("tensor data pointer",
                parser.info[0].t.data == valid.bytes.data() + valid.data_start);
        }
    }

    {
        gguf_parser parser;
        ggml_context* ctx = nullptr;
        const bool ok = parser.parse(valid.bytes.data(), valid.bytes.size(), &ctx);
        all &= report("context parse", ok && ctx != nullptr);
        if (ctx)
        {
            ggml_tensor* tensor = ggml_get_tensor(ctx, "t");
            all &= report("context tensor lookup", tensor != nullptr);
            if (tensor)
                all &= report("context tensor data",
                    ggml_get_data(tensor) == valid.bytes.data() + valid.data_start);
            ggml_free(ctx);
        }
    }

    all &= expect_parse("empty gguf", make_empty_gguf().bytes, true);

    {
        auto bytes = valid.bytes;
        bytes.resize(valid.data_start + 15);
        all &= expect_parse("tensor data one byte short", bytes, false);
    }
    all &= expect_parse("tensor data exactly fits", valid.bytes, true);

    {
        auto bytes = valid.bytes;
        bytes.resize(23);
        all &= expect_parse("truncated header", bytes, false);
    }
    {
        auto bytes = valid.bytes;
        bytes[0] = 'X';
        all &= expect_parse("bad magic", bytes, false);
    }
    {
        auto bytes = valid.bytes;
        patch<uint32_t>(bytes, 4, 2);
        all &= expect_parse("unsupported version", bytes, false);
    }
    {
        const auto bytes = make_gguf("t", 4, GGML_TYPE_F32, 8);
        all &= expect_parse("offset mismatch", bytes.bytes, false);
    }
    {
        const auto bytes = make_gguf("t", 4, GGML_TYPE_F32, 0, 32, 3);
        all &= expect_parse("alignment not a power of two", bytes.bytes, false);
    }
    {
        const auto bytes = make_gguf("t", 4, GGML_TYPE_F32, 0, 64, 64);
        gguf_parser parser;
        const bool ok = parser.parse(bytes.bytes.data(), bytes.bytes.size(), nullptr);
        all &= report("declared alignment 64", ok && parser.alignment == 64);
        if (ok)
            all &= report("alignment 64 data pointer",
                parser.info[0].t.data == bytes.bytes.data() + bytes.data_start);
    }
    {
        auto bytes = valid.bytes;
        patch<int64_t>(bytes, 8, 1000000);
        all &= expect_parse("tensor count exceeds buffer", bytes, false);
    }
    {
        auto bytes = valid.bytes;
        patch<int64_t>(bytes, 16, 1000000);
        all &= expect_parse("kv count exceeds buffer", bytes, false);
    }
    {
        auto bytes = valid.bytes;
        patch<int64_t>(bytes, 8, -1);
        all &= expect_parse("negative tensor count", bytes, false);
    }

    // Adversarial dimensions must be rejected before ggml_new_tensor asserts or
    // the byte count wraps around the data-section bounds check. A zero
    // dimension is legal for ggml and must not divide by zero.
    all &= expect_parse("zero dimension", make_gguf_dims("t", {4, 0, 4}).bytes, true);
    all &= expect_parse("negative dimension", make_gguf_dims("t", {4, -1}).bytes, false);
    all &= expect_parse("element count overflows",
        make_gguf_dims("t", {INT64_C(1) << 62, 4}).bytes, false);
    all &= expect_parse("row size overflows",
        make_gguf_dims("t", {INT64_C(1) << 62}).bytes, false);
    all &= expect_parse("byte size overflows",
        make_gguf_dims("t", {INT64_C(1) << 61, 1, 1, 2}).bytes, false);

    {
        gguf_parser parser;
        const bool ok = parser.parse(nullptr, 100, nullptr);
        all &= report("null buffer", !ok);
    }
    {
        gguf_parser parser;
        const bool ok = parser.parse(valid.bytes.data(), 0, nullptr);
        all &= report("zero size", !ok);
    }

    return all;
}
}

int tool_entry(int argc, char** argv)
{
    std::printf("gguf parser regression\n");
    bool ok = run_tests();
    for (int i = 1; i < argc; ++i)
        ok &= parse_file(argv[i]);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
