// Model-backed regression for LLM weight fusion: logits and sampled
// probabilities must not depend on the packed q/k/v and gate/up layouts.
#include "cosyvoice.h"
#include "cosyvoice-lowlevel.h"
#include "tool_common.h"
#include <ggml-backend.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

static std::string fusion_log;
static ggml_log_callback default_log_callback = nullptr;
static void* default_log_user_data = nullptr;

static void capture_log(ggml_log_level level, const char* text, void*)
{
    if (text && std::strstr(text, "llm: fusing "))
        fusion_log.assign(text);
    if (default_log_callback)
        default_log_callback(level, text, default_log_user_data);
}

static bool parse_layout_count(std::string_view log, std::string_view layout, size_t& count)
{
    const auto prefix = std::format(" {}=", layout);
    const auto pos = log.find(prefix);
    if (pos == std::string_view::npos)
        return false;

    const auto digits = log.substr(pos + prefix.size());
    const auto end = digits.find_first_not_of("0123456789");
    const auto number = digits.substr(0, end);
    const auto [ptr, error] = std::from_chars(number.data(), number.data() + number.size(), count);
    return error == std::errc{} && ptr == number.data() + number.size();
}

static int capture_probs(cosyvoice_llm_token_prob_t*, int, float* probs, uint32_t size,
    const cosyvoice_sampling_params_t*, int*, uint32_t, void* opaque, uint32_t)
{
    auto& output = *static_cast<std::vector<std::vector<float>>*>(opaque);
    output.emplace_back(probs, probs + size);
    return 0;
}

static void set_env(const char* name, const char* value)
{
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value)
        setenv(name, value, 1);
    else
        unsetenv(name);
#endif
}

struct forward_result
{
    std::vector<float> logits;
    std::vector<std::vector<float>> incremental_probs;
    std::vector<float> prefill_probs;
    std::vector<float> kv_probs;
    std::string fusion_log;
    uint32_t n_vocab = 0;
    bool fused = false;
};

static bool run_forward(const char* model, const char* backend_name, bool fusion, forward_result& result)
{
    set_env("COSYVOICE_NO_MMAP_ZEROCOPY", "1");
    set_env("COSYVOICE_LLM_WEIGHT_FUSION", nullptr);
    set_env("COSYVOICE_DIT_WEIGHT_FUSION", nullptr);
    fusion_log.clear();

    auto backend = ggml_backend_init_by_name(backend_name, nullptr);
    if (!backend)
        return false;

    cosyvoice_model_params_t params;
    cosyvoice_init_default_model_params(&params, sizeof(params));
    params.llm_weight_fusion = fusion;
    params.dit_weight_fusion = fusion;
    params.llm_use_flash_attn = false;
    params.llm_kv_cache_type = COSYVOICE_KV_CACHE_TYPE_F32;
    params.n_max_seq = 128;
    params.n_batch = 16;

    auto ctx = cosyvoice_load_model_ext(model, &params, sizeof(params), backend, 4);
    if (!ctx)
        return false;
    result.fusion_log = fusion_log;
    result.fused = !result.fusion_log.empty();
    std::unique_ptr<cosyvoice_context, decltype(&cosyvoice_free)> owner(ctx, cosyvoice_free);

    const auto* weight = cosyvoice_get_speech_token_embed_weight(ctx);
    const int ids[] = {2, 2, 28, 29, 2215, 2};
    constexpr uint32_t n_tokens = std::size(ids);
    if (!weight || weight->ne[1] <= 2215)
        return false;

    const size_t row_size = weight->nb[1];
    std::vector<unsigned char> embeddings(row_size * n_tokens);
    for (uint32_t i = 0; i != n_tokens; ++i)
        ggml_backend_tensor_get(weight, embeddings.data() + i * row_size, ids[i] * row_size, row_size);

    if (!cosyvoice_llm_full_forward(ctx, weight->type, embeddings.data(), 1, nullptr, 0, &result.n_vocab))
        return false;
    if (!cosyvoice_llm_set_kv_cache_len(ctx, 0))
        return false;

    result.logits.resize(static_cast<size_t>(n_tokens) * result.n_vocab);
    if (!cosyvoice_llm_full_forward(
        ctx, weight->type, embeddings.data(), n_tokens,
        result.logits.data(), result.logits.size(), &result.n_vocab))
        return false;

    cosyvoice_llm_set_sampler(ctx, capture_probs, &result.incremental_probs);
    if (!cosyvoice_llm_set_kv_cache_len(ctx, 0))
        return false;
    for (uint32_t i = 0; i != n_tokens; ++i)
    {
        if (!cosyvoice_llm_decode(ctx, weight->type, embeddings.data() + i * row_size))
            return false;
        if (cosyvoice_llm_sample_token(ctx) == -1)
            return false;
    }
    if (result.incremental_probs.size() != n_tokens)
        return false;

    std::vector<std::vector<float>> prefill_capture;
    cosyvoice_llm_set_sampler(ctx, capture_probs, &prefill_capture);
    if (!cosyvoice_llm_set_kv_cache_len(ctx, 0)
        || !cosyvoice_llm_prefill_logits(ctx, weight->type, embeddings.data(), n_tokens)
        || cosyvoice_llm_sample_token(ctx) == -1
        || prefill_capture.size() != 1)
        return false;

    result.prefill_probs = std::move(prefill_capture.front());

    std::vector<std::vector<float>> kv_capture;
    cosyvoice_llm_set_sampler(ctx, capture_probs, &kv_capture);
    if (!cosyvoice_llm_set_kv_cache_len(ctx, 0)
        || !cosyvoice_llm_prefill(ctx, weight->type, embeddings.data(), n_tokens)
        || !cosyvoice_llm_decode(ctx, weight->type, embeddings.data())
        || cosyvoice_llm_sample_token(ctx) == -1
        || kv_capture.size() != 1)
        return false;

    result.kv_probs = std::move(kv_capture.front());
    return true;
}

int tool_entry(int argc, char** argv)
{
    if (argc != 3 && argc != 4)
    {
        std::fprintf(stderr, "Usage: %s MODEL.gguf BACKEND [qkv|qk_v|qv_k|q_kv] (e.g. CPU or CUDA0)\n", argv[0]);
        return 2;
    }

    cosyvoice_init_runtime(nullptr, 0);
    ggml_log_get(&default_log_callback, &default_log_user_data);
    ggml_log_set(capture_log, nullptr);

    forward_result separate;
    forward_result fused;
    if (!run_forward(argv[1], argv[2], false, separate)
        || !run_forward(argv[1], argv[2], true, fused))
    {
        std::fprintf(stderr, "Failed to run the LLM forward pass.\n");
        return 2;
    }

    if (separate.fused || !fused.fused)
    {
        std::fprintf(stderr, "Fusion log mismatch: disabled=%d enabled=%d.\n",
            separate.fused ? 1 : 0, fused.fused ? 1 : 0);
        return 1;
    }

    if (argc == 4)
    {
        const std::string_view expected_layout = argv[3];
        constexpr std::string_view layouts[] = { "qkv", "qk_v", "qv_k", "q_kv" };
        if (std::find(std::begin(layouts), std::end(layouts), expected_layout) == std::end(layouts))
        {
            std::fprintf(stderr, "Unknown layout \"%.*s\".\n",
                static_cast<int>(expected_layout.size()), expected_layout.data());
            return 2;
        }

        for (const auto layout : layouts)
        {
            size_t count = 0;
            if (!parse_layout_count(fused.fusion_log, layout, count))
            {
                std::fprintf(stderr, "Fusion log does not report the %.*s layout.\n",
                    static_cast<int>(layout.size()), layout.data());
                return 1;
            }

            const bool expected = layout == expected_layout;
            if (expected ? count == 0 : count != 0)
            {
                std::fprintf(stderr, "Unexpected %.*s fusion count: %zu.\n",
                    static_cast<int>(layout.size()), layout.data(), count);
                return 1;
            }
        }
    }

    if (separate.logits.size() != fused.logits.size() || separate.n_vocab != fused.n_vocab)
    {
        std::fprintf(stderr, "Logit shape mismatch.\n");
        return 1;
    }

    bool ok = true;
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;
    for (size_t i = 0; i != separate.logits.size(); ++i)
    {
        const double a = separate.logits[i];
        const double b = fused.logits[i];
        if (!std::isfinite(a) || !std::isfinite(b))
        {
            std::fprintf(stderr, "Non-finite logit at index %zu.\n", i);
            return 1;
        }

        const auto abs_error = std::abs(a - b);
        const auto rel_error = abs_error / std::max(1.0, std::abs(b));
        max_abs_error = std::max(max_abs_error, abs_error);
        max_rel_error = std::max(max_rel_error, rel_error);
        ok = ok && abs_error <= 2e-3 + 2e-4 * std::abs(b);
    }

    std::printf("vocab=%u tokens=%u max_abs_error=%.9g max_rel_error=%.9g\n",
        separate.n_vocab, static_cast<unsigned>(separate.logits.size() / separate.n_vocab),
        max_abs_error, max_rel_error);

    if (separate.incremental_probs.size() != fused.incremental_probs.size())
    {
        std::fprintf(stderr, "Incremental probability count mismatch.\n");
        return 1;
    }

    double max_probability_error = 0.0;
    for (size_t i = 0; i != separate.incremental_probs.size(); ++i)
    {
        const auto& a = separate.incremental_probs[i];
        const auto& b = fused.incremental_probs[i];
        if (a.size() != b.size())
        {
            std::fprintf(stderr, "Incremental probability shape mismatch.\n");
            return 1;
        }

        for (size_t j = 0; j != a.size(); ++j)
        {
            if (!std::isfinite(a[j]) || !std::isfinite(b[j]))
            {
                std::fprintf(stderr, "Non-finite incremental probability.\n");
                return 1;
            }
            max_probability_error = std::max(max_probability_error, std::abs(double(a[j]) - b[j]));
        }
    }

    std::printf("incremental_steps=%zu max_probability_error=%.9g\n",
        fused.incremental_probs.size(), max_probability_error);
    ok = ok && max_probability_error < 1e-4;

    if (separate.prefill_probs.size() != fused.prefill_probs.size())
    {
        std::fprintf(stderr, "Prefill probability shape mismatch.\n");
        return 1;
    }

    double max_prefill_error = 0.0;
    for (size_t i = 0; i != separate.prefill_probs.size(); ++i)
    {
        const double a = separate.prefill_probs[i];
        const double b = fused.prefill_probs[i];
        if (!std::isfinite(a) || !std::isfinite(b))
        {
            std::fprintf(stderr, "Non-finite prefill probability.\n");
            return 1;
        }
        max_prefill_error = std::max(max_prefill_error, std::abs(a - b));
    }

    std::printf("prefill_candidates=%zu max_probability_error=%.9g\n",
        fused.prefill_probs.size(), max_prefill_error);
    ok = ok && max_prefill_error < 1e-4;

    if (separate.kv_probs.size() != fused.kv_probs.size())
    {
        std::fprintf(stderr, "KV prefill probability shape mismatch.\n");
        return 1;
    }

    double max_kv_error = 0.0;
    for (size_t i = 0; i != separate.kv_probs.size(); ++i)
    {
        const double a = separate.kv_probs[i];
        const double b = fused.kv_probs[i];
        if (!std::isfinite(a) || !std::isfinite(b))
        {
            std::fprintf(stderr, "Non-finite KV prefill probability.\n");
            return 1;
        }
        max_kv_error = std::max(max_kv_error, std::abs(a - b));
    }

    std::printf("kv_prefill_candidates=%zu max_probability_error=%.9g\n",
        fused.kv_probs.size(), max_kv_error);
    ok = ok && max_kv_error < 1e-4;

    return ok ? 0 : 1;
}
