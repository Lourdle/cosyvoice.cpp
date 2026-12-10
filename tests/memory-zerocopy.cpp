// CPU in-memory zero-copy weights regression.
//
// With zero_copy enabled the runtime points the weight tensors into the caller's
// buffer instead of copying them, so no second model-sized allocation is made.
// This test reads the model file into an intentionally unaligned buffer,
// synthesizes twice - once with zero_copy and once with the copy path - and
// checks that both produce bit-identical audio for the same text and seed.
//
// Usage (positional; leave trailing arguments out to take defaults):
//   test-memory-zerocopy [model.gguf] [backend] [prompt_speech.gguf] TEXT [threads]
//
//   model           GGUF model to load.                    default: CosyVoice3-2512_F32.gguf
//   backend         Backend name.                          default: CPU
//   prompt          Path to prompt_speech.gguf.            default: prompt_speech.gguf
//   text            Text to synthesize (required).
//   threads         CPU threads for the backend.           default: 8
#include "cosyvoice.h"
#include "cosyvoice-lowlevel.h"
#include "common.h"
#include "tool_common.h"
#include <ggml-backend.h>

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <system_error>
#include <vector>

namespace
{
struct options
{
    const char* model = "CosyVoice3-2512_F32.gguf";
    const char* device = "CPU";
    const char* prompt_speech = "prompt_speech.gguf";
    const char* text = nullptr;
    uint32_t threads = 8;
};

struct captured
{
    std::vector<float> pcm;
    size_t samples = 0;
};

bool collect(const float* audio, uint32_t n, void* user_data)
{
    auto& c = *static_cast<captured*>(user_data);
    c.pcm.insert(c.pcm.end(), audio, audio + n);
    c.samples += n;
    return true;
}

struct result
{
    std::vector<float> pcm;
    size_t parameters = 0;
};

bool zero_copy_expected(const options& opt)
{
    if (const char* env = std::getenv("COSYVOICE_NO_MMAP_ZEROCOPY"); env && *env && std::strcmp(env, "0") != 0)
        return false;

    ggml_backend_t backend = ggml_backend_init_by_name(opt.device, nullptr);
    if (!backend)
        return false;

    ggml_backend_dev_props props = {};
    ggml_backend_dev_get_props(ggml_backend_get_device(backend), &props);
    ggml_backend_free(backend);
    return props.type == GGML_BACKEND_DEVICE_TYPE_CPU && props.caps.buffer_from_host_ptr;
}

// Backend alignment the loader must satisfy before handing a host pointer to it.
size_t tensor_alignment(const options& opt)
{
    ggml_backend_t backend = ggml_backend_init_by_name(opt.device, nullptr);
    if (!backend)
        return 32;

    const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(backend));
    ggml_backend_free(backend);
    return alignment != 0 ? alignment : 1;
}

// A truncated buffer must be rejected by the loader instead of crashing or reading
// past the end. The same parse check covers both weight paths.
bool load_rejected(const options& opt, const void* data, size_t size, bool zero_copy)
{
    const cosyvoice_context_t ctx = cosyvoice_load_model_from_memory(
        data, size, zero_copy, nullptr, 0, nullptr, opt.threads);
    if (ctx)
    {
        cosyvoice_free(ctx);
        return false;
    }
    return true;
}

// A caller-supplied backend is consumed by the loader even when loading fails.
bool load_rejected_with_backend(const options& opt, const void* data, size_t size)
{
    ggml_backend_t backend = ggml_backend_init_by_name(opt.device, nullptr);
    if (!backend)
        return true; // device unavailable; `run` reports it

    const cosyvoice_context_t ctx = cosyvoice_load_model_from_memory(
        data, size, true, nullptr, 0, backend, opt.threads);
    if (ctx)
    {
        cosyvoice_free(ctx);
        return false;
    }
    // The loader owns `backend` now, so do not free it here.
    return true;
}

// `params == NULL` must take the default-parameter path through the in-place loader.
bool load_with_default_params(const options& opt, const void* data, size_t size)
{
    const cosyvoice_context_t ctx = cosyvoice_load_model_from_memory(
        data, size, true, nullptr, 0, nullptr, opt.threads);
    if (!ctx)
        return false;

    cosyvoice_free(ctx);
    return true;
}

bool run(const options& opt, const void* data, size_t size, bool zero_copy, result& out, bool duplicate = false)
{
    cosyvoice_model_params_t params = {};
    cosyvoice_init_default_model_params(&params, sizeof(params));
    params.n_max_seq = 256;
    params.n_batch = 256;
    params.diffusion_steps = 4;
    params.strict_seed_mode = true;
    params.seed = 42;
    params.dit_kv_cache_length = 512;

    ggml_backend_t backend = ggml_backend_init_by_name(opt.device, nullptr);
    if (!backend)
    {
        std::fprintf(stderr, "backend %s unavailable\n", opt.device);
        return false;
    }

    cosyvoice_context_t ctx = cosyvoice_load_model_from_memory(
        data, size, zero_copy, &params, sizeof(params), backend, opt.threads);
    if (!ctx)
    {
        std::fprintf(stderr, "failed to load %s from memory\n", opt.model);
        return false;
    }

    // The duplicate must keep the shared in-place weight buffer alive after the
    // original handle is released.
    if (duplicate)
    {
        const cosyvoice_context_t copy = cosyvoice_duplicate_context(ctx);
        if (!copy)
        {
            std::fprintf(stderr, "failed to duplicate context\n");
            cosyvoice_free(ctx);
            return false;
        }
        cosyvoice_free(ctx);
        ctx = copy;
    }

    const cosyvoice_prompt_speech_t ps = cosyvoice_prompt_speech_load_from_file(opt.prompt_speech);
    cosyvoice_prompt_t prompt = ps ? cosyvoice_prompt_init_from_prompt_speech(ctx, ps) : nullptr;
    if (ps) cosyvoice_prompt_speech_free(ps);
    if (!prompt)
    {
        std::fprintf(stderr, "failed to load %s\n", opt.prompt_speech);
        cosyvoice_free(ctx);
        return false;
    }

    const cosyvoice_tts_context_t tts = cosyvoice_tts_context_new(ctx, prompt);
    cosyvoice_prompt_free(prompt);
    if (!tts)
    {
        std::fprintf(stderr, "failed to create tts context\n");
        cosyvoice_free(ctx);
        return false;
    }

    captured cap;
    const bool ok = cosyvoice_set_sampler_seed(ctx, params.seed) &&
        cosyvoice_tts_zero_shot_stream(tts, opt.text, 1.0f, &collect, &cap);

    cosyvoice_memory_usage_t usage = {};
    cosyvoice_get_memory_usage(ctx, &usage);

    cosyvoice_tts_context_free(tts);
    cosyvoice_free(ctx);

    if (!ok)
    {
        std::fprintf(stderr, "synthesis failed\n");
        return false;
    }

    out.pcm = std::move(cap.pcm);
    out.parameters = usage.parameters;
    return true;
}
}

int tool_entry(int argc, char** argv)
{
    options opt;
    if (argc > 1 && *argv[1]) opt.model = argv[1];
    if (argc > 2 && *argv[2]) opt.device = argv[2];
    if (argc > 3 && *argv[3]) opt.prompt_speech = argv[3];
    if (argc > 4 && *argv[4]) opt.text = argv[4];
    if (argc > 5 && *argv[5])
    {
        const char* end = argv[5] + std::strlen(argv[5]);
        const auto [ptr, ec] = std::from_chars(argv[5], end, opt.threads);
        if (ec != std::errc{} || ptr != end)
        {
            std::fprintf(stderr, "invalid thread count: %s\n", argv[5]);
            return 2;
        }
    }
    if (!opt.text)
    {
        std::fprintf(stderr, "usage: %s [model.gguf] [backend] [prompt_speech.gguf] TEXT [threads]\n", argv[0]);
        return 2;
    }

    cosyvoice_init_runtime(nullptr, 0);

    const bool in_place = zero_copy_expected(opt);

    std::ifstream in = open_ifstream_utf8(opt.model);
    if (!in)
    {
        std::fprintf(stderr, "failed to open %s\n", opt.model);
        return 1;
    }
    in.seekg(0, std::ios::end);
    const auto size = static_cast<size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    if (size == 0)
    {
        std::fprintf(stderr, "failed to read %s\n", opt.model);
        return 1;
    }

    // Keep the GGUF view unaligned on purpose: the loader must align it before it
    // hands the buffer to the CPU backend.
    const size_t alignment = tensor_alignment(opt);
    std::vector<uint8_t> storage(size + alignment);
    const auto address = reinterpret_cast<uintptr_t>(storage.data());
    size_t shift = 0;
    if (alignment > 1)
    {
        shift = 1;
        while ((address + shift) % alignment == 0)
            ++shift;
    }

    auto* model = storage.data() + shift;
    if (!in.read(reinterpret_cast<char*>(model), static_cast<std::streamsize>(size)))
    {
        std::fprintf(stderr, "failed to read %s\n", opt.model);
        return 1;
    }

    std::printf("buffer: %zu bytes at offset %zu (address %% %zu = %zu)\n",
        size, shift, alignment, (address + shift) % alignment);

    // Truncated and empty buffers must fail cleanly instead of reading past the end.
    if (!load_rejected(opt, model, size / 2, true)
        || !load_rejected(opt, model, size / 2, false)
        || !load_rejected(opt, model, 0, true)
        || !load_rejected_with_backend(opt, model, size / 2))
    {
        std::printf("FAIL a truncated buffer was not rejected\n");
        return 1;
    }
    std::printf("truncated buffers: rejected\n");

    if (in_place && !load_with_default_params(opt, model, size))
    {
        std::printf("FAIL default parameters with zero copy\n");
        return 1;
    }

    result zero_copy;
    if (!run(opt, model, size, true, zero_copy, /*duplicate=*/true)) return 1;

    result copied;
    if (!run(opt, model, size, false, copied)) return 1;

    std::printf("zero-copy: %zu samples, parameters=%zu bytes\n", zero_copy.pcm.size(), zero_copy.parameters);
    std::printf("copy:      %zu samples, parameters=%zu bytes\n", copied.pcm.size(), copied.parameters);
    if (!in_place)
        std::printf("note: zero-copy path not used on %s, comparing audio only\n", opt.device);

    bool ok = true;
    if (zero_copy.pcm.empty() || zero_copy.pcm.size() != copied.pcm.size())
    {
        std::printf("FAIL sample count mismatch (%zu vs %zu)\n", zero_copy.pcm.size(), copied.pcm.size());
        ok = false;
    }
    else if (std::memcmp(zero_copy.pcm.data(), copied.pcm.data(), zero_copy.pcm.size() * sizeof(float)) != 0)
    {
        size_t first = 0;
        while (first < zero_copy.pcm.size() && zero_copy.pcm[first] == copied.pcm[first])
            ++first;
        std::printf("FAIL audio differs at sample %zu (%g vs %g)\n",
            first, zero_copy.pcm[first], copied.pcm[first]);
        ok = false;
    }

    if (in_place)
    {
        if (zero_copy.parameters < size)
        {
            std::printf("FAIL zero-copy parameters (%zu) are smaller than the model buffer (%zu)\n",
                zero_copy.parameters, size);
            ok = false;
        }

        if (zero_copy.parameters <= copied.parameters)
        {
            std::printf("FAIL zero-copy parameters (%zu) do not exceed the copy path (%zu)\n",
                zero_copy.parameters, copied.parameters);
            ok = false;
        }
    }

    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
