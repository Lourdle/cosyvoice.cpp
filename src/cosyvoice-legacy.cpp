#include "cosyvoice-internal.h"
#include "cosyvoice-legacy.h"
#include "cosyvoice-lowlevel-legacy.h"
#include "common.h"
#include <ggml-backend.h>

void cosyvoice_init_default_context_params(cosyvoice_context_params_t* params)
{
    params->flow_use_flash_attn = true;
    params->llm_use_flash_attn = true;

    params->llm_kv_cache_type = COSYVOICE_KV_CACHE_TYPE_Q8_0;
    params->llm_allow_kv_cache_fallback = true;
    params->inference_buffer_policy = COSYVOICE_INFERENCE_BUFFER_POLICY_DEDICATED;

    params->n_batch = 256;
    params->n_max_seq = COSYVOICE_DEFAULT_LLM_MAX_SEQ_LEN;

    params->seed = cosyvoice_generate_random_seed();
    params->builtin_sampler_rng_policy = COSYVOICE_BUILTIN_SAMPLER_RNG_POLICY_RESET_PER_SESSION;

    params->sampler = nullptr;
    params->sampler_ctx = nullptr;
}

static bool ensure_legacy_runtime_initialized(ggml_backend_t backend)
{
    if (cosyvoice_runtime_is_initialized())
        return true;

    if (cosyvoice_init_runtime(nullptr, 0))
        return true;

    cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_ERROR,
        "cosyvoice: failed to initialize the runtime automatically before loading a model.\n");
    ggml_backend_free(backend);
    return false;
}

void cosyvoice_init_backend()
{
    cosyvoice_runtime_params_t params
    { .backend_path = COSYVOICE_BACKEND_PATH_SKIP };
    cosyvoice_init_runtime(&params, sizeof(params));
}

void cosyvoice_init_backend_from_path(const char* dir_path)
{
    cosyvoice_runtime_params_t params{};
    params.backend_path = dir_path;
    cosyvoice_init_runtime(&params, sizeof(params));
}

static cosyvoice_model_params_t cosyvoice_context_params_to_model_params(
    const cosyvoice_context_params_t* params,
    uint32_t version)
{
    cosyvoice_model_params_t params_flat = {};

    params_flat.llm_use_flash_attn = params->llm_use_flash_attn;
    params_flat.flow_use_flash_attn = params->flow_use_flash_attn;
    params_flat.llm_kv_cache_type = params->llm_kv_cache_type;
    params_flat.llm_allow_kv_cache_fallback = params->llm_allow_kv_cache_fallback;
    params_flat.inference_buffer_policy = params->inference_buffer_policy;
    params_flat.n_batch = params->n_batch;
    params_flat.n_max_seq = params->n_max_seq;
    params_flat.seed = params->seed;
    params_flat.builtin_sampler_rng_policy = params->builtin_sampler_rng_policy;
    params_flat.sampler = reinterpret_cast<cosyvoice_llm_sampler_t>(params->sampler);
    params_flat.sampler_ctx = params->sampler_ctx;

    params_flat.strict_seed_mode = true;
    params_flat.llm_weight_fusion = true;
    params_flat.dit_weight_fusion = true;
    params_flat.n_workers = 1;
    params_flat.dit_kv_cache_type = COSYVOICE_MAKE_SEPARATE_KV_CACHE(
        COSYVOICE_KV_CACHE_TYPE_Q8_0, COSYVOICE_KV_CACHE_TYPE_Q4_0, COSYVOICE_KV_CACHE_TYPE_Q8_0);
    params_flat.dit_allow_kv_cache_fallback = true;
    params_flat.dit_kv_fixed_slots = 0;
    params_flat.dit_kv_offloadable_slots = 0;
    params_flat.dit_kv_cache_length = params->n_max_seq * 10;

    if (version >= COSYVOICE_CONTEXT_PARAMS_V2_VERSION)
    {
        const auto* p_v2 = reinterpret_cast<const cosyvoice_context_params_v2_t*>(params);
        params_flat.n_workers = p_v2->n_workers ? p_v2->n_workers : 1;
    }

    if (version >= COSYVOICE_CONTEXT_PARAMS_V3_VERSION)
    {
        const auto* p_v3 = reinterpret_cast<const cosyvoice_context_params_v3_t*>(params);
        params_flat.dit_kv_cache_type = p_v3->dit_kv_cache_type;
        params_flat.dit_kv_fixed_slots = p_v3->dit_kv_fixed_slots;
        params_flat.dit_kv_offloadable_slots = p_v3->dit_kv_offloadable_slots;
        params_flat.dit_allow_kv_cache_fallback = p_v3->dit_allow_kv_cache_fallback;
        params_flat.dit_kv_cache_length = p_v3->dit_kv_cache_length;
        if (params_flat.dit_kv_cache_length == 0)
            params_flat.dit_kv_cache_length = params->n_max_seq * 10;

        // A single offloadable slot buys one CPU round-trip per chunk plus a dedicated
        // scratch slot; converting it to a fixed slot is strictly cheaper and simpler.
        if (params_flat.dit_kv_offloadable_slots == 1)
        {
            params_flat.dit_kv_offloadable_slots = 0;
            ++params_flat.dit_kv_fixed_slots;
        }
    }

    if (version >= COSYVOICE_CONTEXT_PARAMS_V4_VERSION)
    {
        const auto* p_v4 = reinterpret_cast<const cosyvoice_context_params_v4_t*>(params);
        params_flat.diffusion_steps = p_v4->diffusion_steps;
        params_flat.dit_kv_actual_fixed_slots = p_v4->dit_kv_actual_fixed_slots;
        params_flat.dit_kv_actual_offloadable_slots = p_v4->dit_kv_actual_offloadable_slots;
        params_flat.strict_seed_mode = p_v4->strict_seed_mode;
    }

    return params_flat;
}

cosyvoice_context_t cosyvoice_load_ext(
    const void* data,
    size_t size,
    const cosyvoice_context_params_t* params,
    ggml_backend_t backend,
    uint32_t n_threads,
    uint32_t version)
{
    if (!ensure_legacy_runtime_initialized(backend))
        return nullptr;

    if (!params)
    {
        cosyvoice_context_params_t defaults;
        cosyvoice_init_default_context_params(&defaults);
        params = &defaults;
    }

    auto params_flat = cosyvoice_context_params_to_model_params(params, version);
    return cosyvoice_load_model_from_memory(data, size, false, &params_flat, sizeof(params_flat), backend, n_threads);
}

cosyvoice_context_t cosyvoice_load_from_file_ext(
    const char* filename,
    const cosyvoice_context_params_t* params,
    ggml_backend_t backend,
    uint32_t n_threads,
    uint32_t version)
{
    if (!ensure_legacy_runtime_initialized(backend))
        return nullptr;

    if (!params)
    {
        cosyvoice_context_params_t defaults;
        cosyvoice_init_default_context_params(&defaults);
        params = &defaults;
    }

    auto params_flat = cosyvoice_context_params_to_model_params(params, version);
    return cosyvoice_load_model_ext(filename, &params_flat, sizeof(params_flat), backend, n_threads);
}

cosyvoice_context_t cosyvoice_load_from_file(const char* filename)
{
    cosyvoice_context_params_t params;
    cosyvoice_init_default_context_params(&params);
    return cosyvoice_load_from_file_with_params(filename, &params);
}

cosyvoice_context_t cosyvoice_load_from_file_with_params(const char* filename, const cosyvoice_context_params_t* params)
{
    return cosyvoice_load_from_file_ext(filename, params, nullptr, 0);
}

cosyvoice_context_t cosyvoice_load_from_file_with_params_v2(const char* filename, const cosyvoice_context_params_v2_t* params)
{
    return cosyvoice_load_from_file_ext(filename, params, nullptr, 0);
}

cosyvoice_context_t cosyvoice_load_from_file_with_params_v3(const char* filename, const cosyvoice_context_params_v3_t* params)
{
    return cosyvoice_load_from_file_ext(filename, params, nullptr, 0);
}

cosyvoice_context_t cosyvoice_load_from_file_with_params_v4(const char* filename, const cosyvoice_context_params_v4_t* params)
{
    return cosyvoice_load_from_file_ext(filename, params, nullptr, 0);
}

void cosyvoice_get_context_params(cosyvoice_context_t ctx, cosyvoice_context_params_t* params)
{
    cosyvoice_model_params_t model_params;
    ctx->get_model_params(&model_params);

    *params = {};
    params->llm_use_flash_attn = model_params.llm_use_flash_attn;
    params->flow_use_flash_attn = model_params.flow_use_flash_attn;
    params->llm_kv_cache_type = model_params.llm_kv_cache_type;
    params->llm_allow_kv_cache_fallback = model_params.llm_allow_kv_cache_fallback;
    params->inference_buffer_policy = model_params.inference_buffer_policy;
    params->n_batch = model_params.n_batch;
    params->n_max_seq = model_params.n_max_seq;
    params->seed = model_params.seed;
    params->builtin_sampler_rng_policy = model_params.builtin_sampler_rng_policy;
    params->sampler = reinterpret_cast<cosyvoice_sampler_t>(model_params.sampler);
    params->sampler_ctx = model_params.sampler_ctx;
}

void cosyvoice_set_sampler(cosyvoice_context_t ctx, cosyvoice_sampler_t sampler, void* sampler_ctx)
{
    ctx->llm_set_sampler(reinterpret_cast<cosyvoice_llm_sampler_t>(sampler), sampler_ctx);
}

void cosyvoice_get_sampler(cosyvoice_context_t ctx, cosyvoice_sampler_t* sampler, void** sampler_ctx)
{
    cosyvoice_llm_sampler_t llm_sampler = nullptr;
    ctx->llm_get_sampler(&llm_sampler, sampler_ctx);
    *sampler = reinterpret_cast<cosyvoice_sampler_t>(llm_sampler);
}
