#ifndef COSYVOICE_LEGACY_H
#define COSYVOICE_LEGACY_H

#include "cosyvoice.h"

typedef cosyvoice_kv_cache_type_t cosyvoice_llm_kv_cache_type_t;

#define COSYVOICE_LLM_KV_CACHE_TYPE_F32 COSYVOICE_KV_CACHE_TYPE_F32
#define COSYVOICE_LLM_KV_CACHE_TYPE_F16 COSYVOICE_KV_CACHE_TYPE_F16
#define COSYVOICE_LLM_KV_CACHE_TYPE_Q8_0 COSYVOICE_KV_CACHE_TYPE_Q8_0
#define COSYVOICE_LLM_KV_CACHE_TYPE_Q5_1 COSYVOICE_KV_CACHE_TYPE_Q5_1
#define COSYVOICE_LLM_KV_CACHE_TYPE_Q5_0 COSYVOICE_KV_CACHE_TYPE_Q5_0
#define COSYVOICE_LLM_KV_CACHE_TYPE_Q4_1 COSYVOICE_KV_CACHE_TYPE_Q4_1
#define COSYVOICE_LLM_KV_CACHE_TYPE_Q4_0 COSYVOICE_KV_CACHE_TYPE_Q4_0
#define COSYVOICE_LLM_KV_CACHE_TYPE_BF16 COSYVOICE_KV_CACHE_TYPE_BF16
#define COSYVOICE_LLM_KV_CACHE_TYPE_F8_E4M3 COSYVOICE_KV_CACHE_TYPE_F8_E4M3
#define COSYVOICE_LLM_KV_CACHE_TYPE_COUNT COSYVOICE_KV_CACHE_TYPE_COUNT

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Legacy custom token sampler callback without a worker number.
 * @note Deprecated. Use `cosyvoice_llm_sampler_t` and `cosyvoice_llm_set_sampler()`.
 */
typedef int (*cosyvoice_sampler_t)(
    cosyvoice_llm_token_prob_t*        nucleus_probs,
    int                                k,
    float*                             probs,
    uint32_t                           size,
    const cosyvoice_sampling_params_t* sampling_params,
    int*                               accepted_tokens,
    uint32_t                           n_accepted_tokens,
    void*                              sampler_ctx
);

/**
 * @brief Legacy parameters used when creating a model context.
 */
typedef struct cosyvoice_context_params
{
    bool llm_use_flash_attn;  ///< Use flash attention if supported by the backend. Falls back to regular attention otherwise.
    bool flow_use_flash_attn; ///< Use flash attention for the Flow module if supported.

    union
    {
        struct
        {
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__) || defined(_BYTE_ORDER) && (_BYTE_ORDER == _BIG_ENDIAN) || defined(__BIG_ENDIAN__) && !defined(__LITTLE_ENDIAN__) || defined(__ARMEB__) || defined(__MIPSEB__) || defined(__sparc__)
            uint32_t                    llm_kv_cache_separate_buffers : 1; ///< If true, allocate separate buffers for the K and V caches in the LLM module. Ignored when `llm_kv_cache_type` is set to a unified format.
            cosyvoice_kv_cache_type_t : 16;                               ///< Unused bits.
            cosyvoice_kv_cache_type_t   llm_kv_cache_fallback : 5;         ///< Fallback type when the preferred K or V type is unsupported.
            cosyvoice_kv_cache_type_t   llm_v_cache_type : 5;              ///< The data type of the V cache in the LLM module.
            cosyvoice_kv_cache_type_t   llm_k_cache_type : 5;              ///< The data type of the K cache in the LLM module.
#else
            cosyvoice_kv_cache_type_t   llm_k_cache_type : 5;              ///< The data type of the K cache in the LLM module.
            cosyvoice_kv_cache_type_t   llm_v_cache_type : 5;              ///< The data type of the V cache in the LLM module.
            cosyvoice_kv_cache_type_t   llm_kv_cache_fallback : 5;         ///< Fallback type when the preferred K or V type is unsupported.
            cosyvoice_kv_cache_type_t : 16;                               ///< Unused bits.
            uint32_t                    llm_kv_cache_separate_buffers : 1; ///< If true, allocate separate buffers for the K and V caches in the LLM module. Ignored when `llm_kv_cache_type` is set to a unified format.
#endif
        };
        cosyvoice_kv_cache_type_t       llm_kv_cache_type;                 ///< The data type of the KV cache in the LLM module.
    };
    bool                                llm_allow_kv_cache_fallback; ///< If true, fall back to a Flash Attention-compatible KV cache type when the requested one is unsupported.
    cosyvoice_inference_buffer_policy_t inference_buffer_policy;     ///< Controls how inference buffers are allocated and reused, which affects performance and memory usage.

    uint32_t n_batch;   ///< Batch size used by inference kernels.
    uint32_t n_max_seq; ///< Maximum supported sequence length.
    uint32_t seed;      ///< Seed used by the built-in sampler and noise generator RNG.
    cosyvoice_builtin_sampler_rng_policy_t builtin_sampler_rng_policy; ///< Controls how the built-in sampler RNG evolves across LLM sessions. Ignored when `sampler` is not null.

    // Sampling overrides
    cosyvoice_sampler_t sampler; ///< Optional legacy custom sampler without a worker number. Pass null to use the built-in sampler.
    void* sampler_ctx; ///< User context for `sampler`. Ignored when using the built-in sampler.
} cosyvoice_context_params_t;

typedef struct cosyvoice_context_params_v2
{
    cosyvoice_context_params_t base_params; ///< Base context parameters for backward compatibility.
    uint32_t n_workers;                      ///< Number of workers to use for inference.
} cosyvoice_context_params_v2_t;

/**
 * @brief Legacy extended context parameters that add DiT KV cache configuration options.
 */
typedef struct cosyvoice_context_params_v3
{
    cosyvoice_context_params_v2_t base_params; ///< V2 base parameters.

    union
    {
        struct
        {
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__) || defined(_BYTE_ORDER) && (_BYTE_ORDER == _BIG_ENDIAN) || defined(__BIG_ENDIAN__) && !defined(__LITTLE_ENDIAN__) || defined(__ARMEB__) || defined(__MIPSEB__) || defined(__sparc__)
            uint32_t                  dit_kv_cache_separate_buffers : 1; ///< If true, allocate separate buffers for the K and V caches in the DiT module. Ignored when `dit_kv_cache_type` is set to a unified format.
            cosyvoice_kv_cache_type_t : 16;                              ///< Unused bits.
            cosyvoice_kv_cache_type_t dit_kv_cache_fallback : 5;         ///< Fallback type when the preferred K or V type is unsupported.
            cosyvoice_kv_cache_type_t dit_v_cache_type : 5;              ///< The data type of the V cache in the DiT module.
            cosyvoice_kv_cache_type_t dit_k_cache_type : 5;              ///< The data type of the K cache in the DiT module.
#else
            cosyvoice_kv_cache_type_t dit_k_cache_type : 5;              ///< The data type of the K cache in the DiT module.
            cosyvoice_kv_cache_type_t dit_v_cache_type : 5;              ///< The data type of the V cache in the DiT module.
            cosyvoice_kv_cache_type_t dit_kv_cache_fallback : 5;         ///< Fallback type when the preferred K or V type is unsupported.
            cosyvoice_kv_cache_type_t : 16;                              ///< Unused bits.
            uint32_t                  dit_kv_cache_separate_buffers : 1; ///< If true, allocate separate buffers for the K and V caches in the DiT module. Ignored when `dit_kv_cache_type` is set to a unified format.
#endif
        };
        cosyvoice_kv_cache_type_t dit_kv_cache_type;                     ///< The data type of the KV cache in the DiT module.
    };
    bool     dit_allow_kv_cache_fallback; ///< If true, fall back to a Flash Attention-compatible KV cache type when the requested one is unsupported.
    uint32_t dit_kv_fixed_slots;          ///< Number of fixed (non-offloadable) DiT KV slots.
    uint32_t dit_kv_offloadable_slots;    ///< Number of offloadable DiT KV slots.
    uint32_t dit_kv_cache_length;         ///< Maximum sequence length for the DiT KV cache. 0 to use default (n_max_seq * 10).
} cosyvoice_context_params_v3_t;

/**
 * @brief Legacy extended context parameters that add custom diffusion step configuration.
 */
typedef struct cosyvoice_context_params_v4
{
    cosyvoice_context_params_v3_t base_params; ///< V3 base parameters.
    int32_t diffusion_steps;                   ///< Number of flow-matching diffusion steps. When `<= 0`, the value comes from the `decoder.diffusion_steps` GGUF metadata (which itself defaults to 10 when absent); otherwise it is clamped to the runtime maximum.
    uint32_t dit_kv_actual_fixed_slots;        ///< Number of physical device KV slots backing the fixed DiT KV slots. Adjacent fixed steps are grouped and share one slot, trading a small cross-step KV approximation for memory. `0` means one slot per fixed step (no sharing); clamped to `[1, dit_kv_fixed_slots]`.
    uint32_t dit_kv_actual_offloadable_slots;  ///< Number of physical CPU KV buffers backing the offloadable DiT KV slots. Adjacent offloadable steps are grouped and share one buffer, also reducing per-step CPU round-trips. `0` means one buffer per offloadable step (no sharing); clamped to `[1, dit_kv_offloadable_slots]`.
    bool     strict_seed_mode;                 ///< If true, strictly guarantees that repeated generations with the same sampler seed produce identical results. When false, generation skips a small prefill pass and is slightly faster, but strict seed reproducibility is no longer guaranteed. Default: true.
} cosyvoice_context_params_v4_t;

#ifdef __cplusplus
struct cosyvoice_context_params_v2_cpp : cosyvoice_context_params_t
{
    uint32_t n_workers; ///< Number of workers to use for inference.
    uint32_t reserved_tail_padding;
};

struct cosyvoice_context_params_v3_cpp : cosyvoice_context_params_v2_cpp
{
    union
    {
        struct
        {
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__) || defined(_BYTE_ORDER) && (_BYTE_ORDER == _BIG_ENDIAN) || defined(__BIG_ENDIAN__) && !defined(__LITTLE_ENDIAN__) || defined(__ARMEB__) || defined(__MIPSEB__) || defined(__sparc__)
            uint32_t                  dit_kv_cache_separate_buffers : 1; ///< If true, allocate separate buffers for the K and V caches in the DiT module. Ignored when `dit_kv_cache_type` is set to a unified format.
            cosyvoice_kv_cache_type_t : 16;                              ///< Unused bits.
            cosyvoice_kv_cache_type_t dit_kv_cache_fallback : 5;         ///< Fallback type when the preferred K or V type is unsupported.
            cosyvoice_kv_cache_type_t dit_v_cache_type : 5;              ///< The data type of the V cache in the DiT module.
            cosyvoice_kv_cache_type_t dit_k_cache_type : 5;              ///< The data type of the K cache in the DiT module.
#else
            cosyvoice_kv_cache_type_t dit_k_cache_type : 5;              ///< The data type of the K cache in the DiT module.
            cosyvoice_kv_cache_type_t dit_v_cache_type : 5;              ///< The data type of the V cache in the DiT module.
            cosyvoice_kv_cache_type_t dit_kv_cache_fallback : 5;         ///< Fallback type when the preferred K or V type is unsupported.
            cosyvoice_kv_cache_type_t : 16;                              ///< Unused bits.
            uint32_t                  dit_kv_cache_separate_buffers : 1; ///< If true, allocate separate buffers for the K and V caches in the DiT module. Ignored when `dit_kv_cache_type` is set to a unified format.
#endif
        };
        cosyvoice_kv_cache_type_t dit_kv_cache_type;                     ///< The data type of the KV cache in the DiT module.
    };
    bool     dit_allow_kv_cache_fallback;  ///< If true, fall back to a Flash Attention-compatible KV cache type when the requested one is unsupported.
    uint32_t dit_kv_fixed_slots;           ///< Number of fixed (non-offloadable) DiT KV slots.
    uint32_t dit_kv_offloadable_slots;     ///< Number of offloadable DiT KV slots.
    uint32_t dit_kv_cache_length;          ///< Maximum sequence length for the DiT KV cache. 0 to use default (n_max_seq * 10).
    uint32_t reserved_tail_padding;
};

struct cosyvoice_context_params_v4_cpp : cosyvoice_context_params_v3_cpp
{
    int32_t  diffusion_steps;                 ///< Number of flow-matching diffusion steps. When `<= 0`, the value comes from the `decoder.diffusion_steps` GGUF metadata (which itself defaults to 10 when absent); otherwise it is clamped to the runtime maximum.
    uint32_t dit_kv_actual_fixed_slots;       ///< Number of physical device KV slots backing the fixed DiT KV slots. `0` means no sharing; clamped to `[1, dit_kv_fixed_slots]`.
    uint32_t dit_kv_actual_offloadable_slots; ///< Number of physical CPU KV buffers backing the offloadable DiT KV slots. `0` means no sharing; clamped to `[1, dit_kv_offloadable_slots]`.
    bool     strict_seed_mode;                ///< Strictly guarantees that repeated generations with the same sampler seed produce identical results. Default: true.
};
#endif

/**
 * @brief Fill a legacy parameter structure with default values.
 */
COSYVOICE_API void cosyvoice_init_default_context_params(cosyvoice_context_params_t* params);

/**
 * @brief Load a model context from a GGUF file using legacy context parameters.
 * @note Initializes the runtime automatically when needed.
 */
COSYVOICE_API cosyvoice_context_t cosyvoice_load_from_file(const char* filename);

/**
 * @brief Load a model context from a GGUF file using explicit legacy context parameters.
 * @note Initializes the runtime automatically when needed.
 */
COSYVOICE_API cosyvoice_context_t cosyvoice_load_from_file_with_params(
    const char*                       filename,
    const cosyvoice_context_params_t* params
);

/**
 * @brief Load a model context from a GGUF file using legacy extended context parameters with concurrency support.
 * @note Initializes the runtime automatically when needed.
 */
COSYVOICE_API cosyvoice_context_t cosyvoice_load_from_file_with_params_v2(
    const char*                          filename,
    const cosyvoice_context_params_v2_t* params
);

/**
 * @brief Load a model context from a GGUF file using V3 legacy context parameters with DiT KV cache configuration.
 * @note Initializes the runtime automatically when needed.
 */
COSYVOICE_API cosyvoice_context_t cosyvoice_load_from_file_with_params_v3(
    const char*                          filename,
    const cosyvoice_context_params_v3_t* params
);

/**
 * @brief Load a model context from a GGUF file using V4 legacy context parameters with custom diffusion steps.
 * @note Initializes the runtime automatically when needed.
 */
COSYVOICE_API cosyvoice_context_t cosyvoice_load_from_file_with_params_v4(
    const char*                          filename,
    const cosyvoice_context_params_v4_t* params
);

/**
 * @brief Retrieve the effective legacy context parameters of a loaded model.
 */
COSYVOICE_API void cosyvoice_get_context_params(
    cosyvoice_context_t         ctx,
    cosyvoice_context_params_t* params
);

/**
 * @brief Set a legacy custom sampler without a worker number.
 * @note Deprecated. Use `cosyvoice_llm_set_sampler()`.
 * @note If the sampler is null, the default nucleus sampler is used.
 */
COSYVOICE_API void cosyvoice_set_sampler(cosyvoice_context_t ctx, cosyvoice_sampler_t sampler, void* sampler_ctx);

/**
 * @brief Get the current legacy sampler and its context.
 * @note Deprecated. Use `cosyvoice_llm_get_sampler()`.
 */
COSYVOICE_API void cosyvoice_get_sampler(cosyvoice_context_t ctx, cosyvoice_sampler_t* sampler, void** sampler_ctx);

/**
 * @brief Initialize the default backend runtime.
 * @note Legacy alias for `cosyvoice_init_runtime()` with default runtime parameters and `backend_path = COSYVOICE_BACKEND_PATH_SKIP`; does not load backend shared libraries.
 */
COSYVOICE_API void cosyvoice_init_backend();

/**
 * @brief Initialize the backend runtime using a custom directory.
 * @param dir_path Path to the backend directory used during initialization.
 * @note Legacy alias for `cosyvoice_init_runtime()` using `dir_path` as `backend_path`; loads backend shared libraries.
 */
COSYVOICE_API void cosyvoice_init_backend_from_path(const char* dir_path);

#ifdef __cplusplus
}
#endif

#endif // COSYVOICE_LEGACY_H
