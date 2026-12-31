// Model-backed regression for the model-wide force-f32 runtime API.
#include "cosyvoice.h"
#include "cosyvoice-lowlevel.h"
#include "tool_common.h"

#include <ggml-backend.h>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

namespace
{
int failures = 0;

void check(bool condition, const char* what)
{
    if (!condition)
    {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

bool decode_row(cosyvoice_context_t ctx, const ggml_tensor* weight)
{
    const size_t row_size = weight->nb[1];
    std::vector<unsigned char> embedding(row_size);
    ggml_backend_tensor_get(weight, embedding.data(), 0, row_size);
    return cosyvoice_llm_set_kv_cache_len(ctx, 0)
        && cosyvoice_llm_decode(ctx, weight->type, embedding.data());
}

bool prefill_rows(cosyvoice_context_t ctx, const ggml_tensor* weight)
{
    const size_t row_size = weight->nb[1];
    std::vector<unsigned char> embedding(row_size * 2);
    for (int i = 0; i < 2; ++i)
        ggml_backend_tensor_get(weight, embedding.data() + i * row_size, 0, row_size);
    return cosyvoice_llm_set_kv_cache_len(ctx, 0)
        && cosyvoice_llm_prefill_logits(ctx, weight->type, embedding.data(), 2);
}
} // namespace

int tool_entry(int argc, char** argv)
{
    if (argc != 3)
    {
        std::fprintf(stderr, "Usage: %s MODEL.gguf BACKEND (e.g. CPU or MTL0)\n", argv[0]);
        return 2;
    }

    if (!cosyvoice_init_runtime(nullptr, 0))
        return 2;
    ggml_backend_t backend = ggml_backend_init_by_name(argv[2], nullptr);
    if (!backend)
        return 2;

    cosyvoice_model_params_t params;
    cosyvoice_init_default_model_params(&params, sizeof(params));
    params.n_workers = 1;
    params.n_max_seq = 128;
    params.n_batch = 128;
    const auto ctx = std::unique_ptr<cosyvoice_context, decltype(&cosyvoice_free)>(
        cosyvoice_load_model_ext(argv[1], &params, sizeof(params), backend, 4), cosyvoice_free);
    if (!ctx)
        return 2;

    std::printf("force-f32 runtime regression\n");

    check(cosyvoice_get_force_f32_mask(ctx.get()) == COSYVOICE_FORCE_F32_DEFAULT, "default mask");

    check(!cosyvoice_set_force_f32_mask(ctx.get(), 1u << 5), "reject unknown bit 0x20");
    check(cosyvoice_get_force_f32_mask(ctx.get()) == COSYVOICE_FORCE_F32_DEFAULT,
        "invalid mask leaves state unchanged");

    check(!cosyvoice_set_force_f32_mask(ctx.get(), 0xFFFFFFFFu), "reject all unknown bits");
    check(cosyvoice_get_force_f32_mask(ctx.get()) == COSYVOICE_FORCE_F32_DEFAULT,
        "invalid mask leaves state unchanged after 0xFFFFFFFF");

    check(cosyvoice_set_force_f32_mask(ctx.get(), COSYVOICE_FORCE_F32_ALL), "set all");
    check(cosyvoice_get_force_f32_mask(ctx.get()) == COSYVOICE_FORCE_F32_ALL, "get all");

    check(cosyvoice_set_force_f32_mask(ctx.get(), 0), "set none");
    check(cosyvoice_get_force_f32_mask(ctx.get()) == 0, "get none");

    const uint32_t mixed = COSYVOICE_FORCE_F32_FLOW | COSYVOICE_FORCE_F32_HIFT;
    check(cosyvoice_set_force_f32_mask(ctx.get(), mixed), "set mixed mask");
    check(cosyvoice_get_force_f32_mask(ctx.get()) == mixed, "get mixed mask");

    // Contexts duplicated from the same model share the runtime mask.
    const auto dup = std::unique_ptr<cosyvoice_context, decltype(&cosyvoice_free)>(
        cosyvoice_duplicate_context(ctx.get()), cosyvoice_free);
    check(static_cast<bool>(dup), "duplicate context");
    if (dup)
    {
        check(cosyvoice_get_force_f32_mask(dup.get()) == mixed, "duplicate inherits shared mask");
        check(cosyvoice_set_force_f32_mask(dup.get(), COSYVOICE_FORCE_F32_ATTENTION), "set via duplicate");
        check(cosyvoice_get_force_f32_mask(ctx.get()) == COSYVOICE_FORCE_F32_ATTENTION,
            "original sees duplicate update");
        check(cosyvoice_set_force_f32_mask(ctx.get(), COSYVOICE_FORCE_F32_FLASH_ATTENTION), "set via original");
        check(cosyvoice_get_force_f32_mask(dup.get()) == COSYVOICE_FORCE_F32_FLASH_ATTENTION,
            "duplicate sees original update");
    }

    // Change the mask between cached decode and prefill runs to exercise graph rebuilds.
    const auto* weight = cosyvoice_get_speech_token_embed_weight(ctx.get());
    check(weight != nullptr && weight->ne[1] > 0, "speech token embedding");
    if (weight && weight->ne[1] > 0)
    {
        check(cosyvoice_set_force_f32_mask(ctx.get(), COSYVOICE_FORCE_F32_DEFAULT), "set default before decode");
        check(decode_row(ctx.get(), weight), "decode with default mask");
        check(cosyvoice_set_force_f32_mask(ctx.get(), COSYVOICE_FORCE_F32_LLM), "set LLM mask before decode");
        check(decode_row(ctx.get(), weight), "decode after mask change");
        check(cosyvoice_set_force_f32_mask(ctx.get(), 0), "set none before decode");
        check(decode_row(ctx.get(), weight), "decode with no forced F32");
        check(cosyvoice_set_force_f32_mask(ctx.get(), COSYVOICE_FORCE_F32_ALL), "set all before prefill");
        check(prefill_rows(ctx.get(), weight), "prefill after mask change");
    }

    check(cosyvoice_set_force_f32_mask(ctx.get(), COSYVOICE_FORCE_F32_DEFAULT), "restore default mask");

    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
