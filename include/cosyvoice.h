#ifndef COSYVOICE_H
#define COSYVOICE_H

#ifndef COSYVOICE_API
    #ifdef COSYVOICE_STATIC
        #define COSYVOICE_API
    #else
        #ifdef _WIN32
            #define COSYVOICE_API __declspec(dllimport)
        #else
            #define COSYVOICE_API __attribute__((visibility("default")))
        #endif
    #endif
#endif

#include <stddef.h>
#include <stdint.h>

// ----------------------------------------------------------------------------
// Version
// ----------------------------------------------------------------------------

#define COSYVOICE_VERSION_MAJOR 0
#define COSYVOICE_VERSION_MINOR 3
#define COSYVOICE_VERSION_PATCH 0

#define COSYVOICE_VERSION_ENCODE(major, minor, patch) \
    (((major) << 16) | ((minor) << 8) | (patch))
#define COSYVOICE_VERSION \
    COSYVOICE_VERSION_ENCODE(COSYVOICE_VERSION_MAJOR, COSYVOICE_VERSION_MINOR, COSYVOICE_VERSION_PATCH)

#ifndef COSYVOICE_TARGET_VERSION
    #define COSYVOICE_TARGET_VERSION COSYVOICE_VERSION
#endif

#if COSYVOICE_TARGET_VERSION > COSYVOICE_VERSION
    #error "COSYVOICE_TARGET_VERSION is newer than this header"
#endif

#ifdef __cplusplus
extern "C" {
#else
    #include <stdbool.h>
#endif

/**
 * @brief Packed library version. Use `COSYVOICE_VERSION_ENCODE` to compare.
 */
COSYVOICE_API uint32_t    cosyvoice_get_version();

/**
 * @brief Library version string, for example "0.3.0". The pointer is stable for the lifetime of the process.
 */
COSYVOICE_API const char* cosyvoice_get_version_string();

/**
 * @brief Packed `COSYVOICE_TARGET_VERSION` used to build the library.
 *
 * Use this to check that the header's `COSYVOICE_TARGET_VERSION` matches the
 * struct layout accepted by `cosyvoice_init_runtime()`.
 */
COSYVOICE_API uint32_t    cosyvoice_get_target_version();

/**
 * @brief Short git commit hash of the source tree this library was built from.
 *
 * Captured when CMake last configured the build. A `-dirty` suffix means tracked
 * files had uncommitted modifications at that time. Returns "unknown" when git
 * information was unavailable. The pointer is stable for the lifetime of the process.
 */
COSYVOICE_API const char* cosyvoice_get_build_commit();

/**
 * @brief Target platform this library was built for, for example "Windows AMD64" or "Linux x86_64".
 * The pointer is stable for the lifetime of the process.
 */
COSYVOICE_API const char* cosyvoice_get_build_platform();

/**
 * @brief Compiler used to build this library, for example "MSVC 19.44.35207.1" or "GNU 14.2.0".
 * The pointer is stable for the lifetime of the process.
 */
COSYVOICE_API const char* cosyvoice_get_build_compiler();

/**
 * @brief Build configuration this library was compiled with, for example "Debug" or "Release".
 * Returns "unknown" when the build system does not define one. The pointer is stable for the lifetime of the process.
 */
COSYVOICE_API const char* cosyvoice_get_build_config();

// ----------------------------------------------------------------------------
// Enumerations
// ----------------------------------------------------------------------------

/**
 * @brief Supported KV-cache storage formats.
 */
typedef enum cosyvoice_kv_cache_type
{
    COSYVOICE_KV_CACHE_TYPE_F32,      ///< Store KV cache in 32-bit floating point format.
    COSYVOICE_KV_CACHE_TYPE_F16,      ///< Store KV cache in 16-bit floating point format.
    COSYVOICE_KV_CACHE_TYPE_Q8_0,     ///< Store KV cache in GGML Q8_0 quantized format.
    COSYVOICE_KV_CACHE_TYPE_Q5_1,     ///< Store KV cache in GGML Q5_1 quantized format.
    COSYVOICE_KV_CACHE_TYPE_Q5_0,     ///< Store KV cache in GGML Q5_0 quantized format.
    COSYVOICE_KV_CACHE_TYPE_Q4_1,     ///< Store KV cache in GGML Q4_1 quantized format.
    COSYVOICE_KV_CACHE_TYPE_Q4_0,     ///< Store KV cache in GGML Q4_0 quantized format.
    COSYVOICE_KV_CACHE_TYPE_BF16,     ///< Store KV cache in 16-bit bfloat floating point format.
    COSYVOICE_KV_CACHE_TYPE_F8_E4M3,  ///< Store KV cache in 8-bit floating point format (E4M3).
    COSYVOICE_KV_CACHE_TYPE_COUNT     // Sentinel value.
} cosyvoice_kv_cache_type_t;

/**
 * @brief Buffer allocation strategies for inference workloads.
 */
typedef enum cosyvoice_inference_buffer_policy
{
    COSYVOICE_INFERENCE_BUFFER_POLICY_SHARED,    ///< Share buffers between the LLM KV cache and token2wav intermediates to minimize memory usage.
    COSYVOICE_INFERENCE_BUFFER_POLICY_BALANCED,  ///< Share buffers, but keep reusable sequence segments in memory for faster restoration on the next run.
    COSYVOICE_INFERENCE_BUFFER_POLICY_DEDICATED, ///< Use separate buffers for the LLM KV cache and token2wav intermediates to prioritize speed.
    COSYVOICE_INFERENCE_BUFFER_POLICY_COUNT      // Sentinel value.
} cosyvoice_inference_buffer_policy_t;

/**
 * @brief Policies controlling how the built-in sampler RNG state evolves.
 */
typedef enum cosyvoice_builtin_sampler_rng_policy
{
    COSYVOICE_BUILTIN_SAMPLER_RNG_POLICY_RESET_PER_SESSION,        ///< Reset the built-in sampler RNG to `seed` for each LLM session so identical sessions produce identical results.
    COSYVOICE_BUILTIN_SAMPLER_RNG_POLICY_CONTINUE_ACROSS_SESSIONS, ///< Keep advancing the built-in sampler RNG across LLM sessions so identical sessions can produce different results.
    COSYVOICE_BUILTIN_SAMPLER_RNG_POLICY_COUNT                     // Sentinel value.
} cosyvoice_builtin_sampler_rng_policy_t;

// ----------------------------------------------------------------------------
// Basic Structures
// ----------------------------------------------------------------------------

/**
 * @brief Sampling parameters used by the built-in nucleus sampler.
 */
typedef struct cosyvoice_sampling_params
{
    int   top_k;    ///< Limit sampling to the top-k candidate tokens.
    float top_p;    ///< Keep the smallest token set whose cumulative probability reaches this threshold.
    int   win_size; ///< Sliding-window size used by the repetition-aware sampler.
    float tau_r;    ///< Repetition control coefficient used by the sampler.
} cosyvoice_sampling_params_t;

/**
 * @brief Runtime generation controls for speech synthesis.
 */
typedef struct cosyvoice_generation_config
{
    float                       temperature;          ///< Softmax temperature applied during token sampling.
    cosyvoice_sampling_params_t sampling;             ///< Parameters for the built-in sampler.
    float                       min_token_text_ratio; ///< Minimum allowed ratio of generated acoustic tokens to input text length.
    float                       max_token_text_ratio; ///< Maximum allowed ratio of generated acoustic tokens to input text length.
} cosyvoice_generation_config_t;

/**
 * @brief Candidate token and probability pair exposed to custom samplers.
 */
typedef struct cosyvoice_llm_token_prob
{
    int   token_id; ///< Token identifier in the model vocabulary.
    float prob;     ///< Probability assigned to the token after filtering.
} cosyvoice_llm_token_prob_t;

/**
 * @brief Generated waveform buffer returned by synthesis APIs.
 */
typedef struct cosyvoice_generated_speech
{
    float*   data;   ///< Pointer to PCM samples in 32-bit floating point format.
    uint32_t length; ///< Number of samples in `data`.
} *cosyvoice_generated_speech_ptr;

// ----------------------------------------------------------------------------
// Opaque Type Declarations
// ----------------------------------------------------------------------------

typedef struct cosyvoice_context*       cosyvoice_context_t;            // Handle to a loaded model context.
typedef struct cosyvoice_prompt_speech* cosyvoice_prompt_speech_t;      // Handle to a prompt-speech asset loaded from disk.
typedef struct cosyvoice_prompt*        cosyvoice_prompt_t;             // Handle to a prompt object prepared for inference.
typedef struct cosyvoice_tts_context*   cosyvoice_tts_context_t;        // Handle to a reusable text-to-speech session context.

// ----------------------------------------------------------------------------
// Callback Types
// ----------------------------------------------------------------------------

/**
 * @brief Custom LLM token sampler callback.
 * @param nucleus_probs Candidate tokens after nucleus filtering.
 * @param k Number of items in `nucleus_probs`.
 * @param probs Full probability buffer for the current vocabulary distribution.
 * @param size Number of entries in `probs`.
 * @param sampling_params Active sampling parameters.
 * @param accepted_tokens Full LLM history sampled so far, including any silent tokens the vocoder filter drops.
 * @param n_accepted_tokens Length of that history.
 * @param sampler_ctx User context passed to the callback.
 * @param worker_no The index of the worker.
 * @return The selected token id.
 */
typedef int (*cosyvoice_llm_sampler_t)(
    cosyvoice_llm_token_prob_t*        nucleus_probs,
    int                                k,
    float*                             probs,
    uint32_t                           size,
    const cosyvoice_sampling_params_t* sampling_params,
    int*                               accepted_tokens,
    uint32_t                           n_accepted_tokens,
    void*                              sampler_ctx,
    uint32_t                           worker_no
);

// ----------------------------------------------------------------------------
// Context Parameters
// ----------------------------------------------------------------------------

/**
 * @brief Pack separate K, V, and fallback cache types into a single value.
 *
 * Layout (bit 31 = 1 means separate mode):
 *   bits  0–4  K cache type (5 bits)
 *   bits  5–9  V cache type (5 bits)
 *   bits 10–14 fallback cache type (5 bits)
 *   bits 15–30 unused
 *   bit      31 separate-K/V flag (must be 1)
 *
 * When bit 31 is 0, the value is a plain `cosyvoice_kv_cache_type_t`
 * that applies to both K and V (backward compatible).
 *
 * When the preferred K or V type is not supported by the backend, the
 * fallback type is tried first; if that also fails, auto-fallback applies.
 */
#define COSYVOICE_MAKE_SEPARATE_KV_CACHE(k_type, v_type, fallback_type) \
    ((cosyvoice_kv_cache_type_t)((k_type) | ((v_type) << 5) | ((fallback_type) << 10) | (1U << 31)))

/**
 * @brief Test whether llm_kv_cache_type is in separate-K/V mode.
 */
#define COSYVOICE_IS_SEPARATE_KV_CACHE(t)  (((t) & (1U << 31)) != 0)

/**
 * @brief Extract the K cache type from a packed value.
 */
#define COSYVOICE_K_CACHE_TYPE(t)          ((cosyvoice_kv_cache_type_t)((t) & 0x1F))

/**
 * @brief Extract the V cache type from a packed value.
 */
#define COSYVOICE_V_CACHE_TYPE(t)          ((cosyvoice_kv_cache_type_t)(((t) >> 5) & 0x1F))

/**
 * @brief Extract the fallback cache type from a packed value.
 */
#define COSYVOICE_KV_CACHE_FALLBACK(t)     ((cosyvoice_kv_cache_type_t)(((t) >> 10) & 0x1F))

/**
 * @brief Bit positions in cosyvoice_model_params_t::flags.
 */
#define COSYVOICE_MODEL_PARAMS_FLAG_STRICT_SEED_MODE            (1u << 0)
#define COSYVOICE_MODEL_PARAMS_FLAG_LLM_USE_FLASH_ATTN          (1u << 1)
#define COSYVOICE_MODEL_PARAMS_FLAG_FLOW_USE_FLASH_ATTN         (1u << 2)
#define COSYVOICE_MODEL_PARAMS_FLAG_LLM_ALLOW_KV_CACHE_FALLBACK (1u << 3)
#define COSYVOICE_MODEL_PARAMS_FLAG_DIT_ALLOW_KV_CACHE_FALLBACK (1u << 4)
#define COSYVOICE_MODEL_PARAMS_FLAG_LLM_WEIGHT_FUSION           (1u << 5)
#define COSYVOICE_MODEL_PARAMS_FLAG_DIT_WEIGHT_FUSION           (1u << 6)

/**
 * @brief Bit flags for cosyvoice_set_force_f32_mask().
 */
#define COSYVOICE_FORCE_F32_LLM             (1u << 0)
#define COSYVOICE_FORCE_F32_FLOW            (1u << 1)
#define COSYVOICE_FORCE_F32_HIFT            (1u << 2)
#define COSYVOICE_FORCE_F32_ATTENTION       (1u << 3)
#define COSYVOICE_FORCE_F32_FLASH_ATTENTION (1u << 4)
#define COSYVOICE_FORCE_F32_ALL             (COSYVOICE_FORCE_F32_LLM | COSYVOICE_FORCE_F32_FLOW | COSYVOICE_FORCE_F32_HIFT | COSYVOICE_FORCE_F32_ATTENTION | COSYVOICE_FORCE_F32_FLASH_ATTENTION)
#define COSYVOICE_FORCE_F32_DEFAULT         (COSYVOICE_FORCE_F32_ATTENTION | COSYVOICE_FORCE_F32_FLASH_ATTENTION)

/**
 * @brief Sentinel for `cosyvoice_model_params_t::sched_reserve_frames`.
 *
 * Derive the reservation length from `n_max_seq * token_mel_ratio` at load
 * time instead of using a fixed frame count.
 */
#define COSYVOICE_SCHED_RESERVE_AUTO UINT32_MAX

/**
 * @brief Flat parameters used when loading a model.
 *
 * The seven boolean options share one 32-bit word: `flags` is the raw bitmask
 * and the bitfields are aliases for the individual flags. Bits 7-31 are reserved.
 */
typedef struct cosyvoice_model_params
{
    union
    {
        struct
        {
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__) || defined(_BYTE_ORDER) && (_BYTE_ORDER == _BIG_ENDIAN) || defined(__BIG_ENDIAN__) && !defined(__LITTLE_ENDIAN__) || defined(__ARMEB__) || defined(__MIPSEB__) || defined(__sparc__)
            uint32_t : 25;                              ///< Reserved bits.
            uint32_t dit_weight_fusion : 1;             ///< Fuse compatible DiT attention q/k/v weights into larger matrices. Default: true.
            uint32_t llm_weight_fusion : 1;             ///< Fuse compatible LLM attention q/k/v and gate/up weights into larger matrices. Default: true.
            uint32_t dit_allow_kv_cache_fallback : 1;   ///< If true, fall back to a Flash Attention-compatible KV cache type when the requested one is unsupported.
            uint32_t llm_allow_kv_cache_fallback : 1;   ///< If true, fall back to a Flash Attention-compatible KV cache type when the requested one is unsupported.
            uint32_t flow_use_flash_attn : 1;           ///< Use flash attention for the Flow module if supported.
            uint32_t llm_use_flash_attn : 1;            ///< Use flash attention for the LLM if supported by the backend.
            uint32_t strict_seed_mode : 1;              ///< Strictly guarantees that repeated generations with the same sampler seed produce identical results. Default: true.
#else
            uint32_t strict_seed_mode : 1;              ///< Strictly guarantees that repeated generations with the same sampler seed produce identical results. Default: true.
            uint32_t llm_use_flash_attn : 1;            ///< Use flash attention for the LLM if supported by the backend.
            uint32_t flow_use_flash_attn : 1;           ///< Use flash attention for the Flow module if supported.
            uint32_t llm_allow_kv_cache_fallback : 1;   ///< If true, fall back to a Flash Attention-compatible KV cache type when the requested one is unsupported.
            uint32_t dit_allow_kv_cache_fallback : 1;   ///< If true, fall back to a Flash Attention-compatible KV cache type when the requested one is unsupported.
            uint32_t llm_weight_fusion : 1;             ///< Fuse compatible LLM attention q/k/v and gate/up weights into larger matrices. Default: true.
            uint32_t dit_weight_fusion : 1;             ///< Fuse compatible DiT attention q/k/v weights into larger matrices. Default: true.
            uint32_t : 25;                              ///< Reserved bits.
#endif
        };
        uint32_t flags; ///< Bitmask of COSYVOICE_MODEL_PARAMS_FLAG_* values. Bits 7-31 are reserved.
    };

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

    cosyvoice_inference_buffer_policy_t inference_buffer_policy;     ///< Controls how inference buffers are allocated and reused, which affects performance and memory usage.

    uint32_t n_batch;   ///< Batch size used by inference kernels.
    uint32_t n_max_seq; ///< Maximum supported sequence length.
    uint32_t seed;      ///< Seed used by the built-in sampler and noise generator RNG.
    cosyvoice_builtin_sampler_rng_policy_t builtin_sampler_rng_policy; ///< Controls how the built-in sampler RNG evolves across LLM sessions. Ignored when `sampler` is not null.

    uint32_t n_workers; ///< Number of workers to use for inference.

    cosyvoice_llm_sampler_t sampler; ///< Optional custom LLM sampler. Pass null to use the built-in sampler.
    void* sampler_ctx; ///< User context for `sampler`. Ignored when using the built-in sampler.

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
    uint32_t dit_kv_fixed_slots;          ///< Number of fixed (non-offloadable) DiT KV slots.
    uint32_t dit_kv_offloadable_slots;    ///< Number of offloadable DiT KV slots.
    uint32_t dit_kv_cache_length;         ///< Maximum sequence length for the DiT KV cache. 0 to use default (n_max_seq * 10).

    int32_t  diffusion_steps;                 ///< Number of flow-matching diffusion steps. When `<= 0`, the value comes from the `decoder.diffusion_steps` GGUF metadata (which itself defaults to 10 when absent); otherwise it is clamped to the runtime maximum.
    uint32_t dit_kv_actual_fixed_slots;       ///< Number of physical device KV slots backing the fixed DiT KV slots. `0` means no sharing; clamped to `[1, dit_kv_fixed_slots]`.
    uint32_t dit_kv_actual_offloadable_slots; ///< Number of physical CPU KV buffers backing the offloadable DiT KV slots. `0` means no sharing; clamped to `[1, dit_kv_offloadable_slots]`.
    uint32_t sched_reserve_frames;            ///< Mel frames to pre-reserve for the Flow scheduler and intermediate buffers at load. `0` disables; `COSYVOICE_SCHED_RESERVE_AUTO` derives `n_max_seq * token_mel_ratio`; `N > 0` is clamped to that maximum. Ignored when a DiT KV cache is configured. A valid `COSYVOICE_SCHED_RESERVE` takes precedence.
} cosyvoice_model_params_t;

// ----------------------------------------------------------------------------
// Random Seed Utility
// ----------------------------------------------------------------------------

/**
 * @brief Generate a random 32-bit seed.
 * @return A random uint32_t value.
 */
COSYVOICE_API uint32_t cosyvoice_generate_random_seed();

// ----------------------------------------------------------------------------
// Runtime Initialization API
// ----------------------------------------------------------------------------

/**
 * @brief Sentinel value for `cosyvoice_runtime_params_t::memory_pool_bytes`.
 *
 * Assigning it to `memory_pool_bytes` disables the internal memory pool even when
 * `COSYVOICE_MEMORY_POOL_BYTES` is set. Any other value takes precedence over the
 * environment variable.
 */
#define COSYVOICE_MEMORY_POOL_BYTES_DISABLED ((size_t)-1)

/**
 * @brief Sentinel value for `cosyvoice_runtime_params_t::backend_path`.
 *
 * Assigning it to `backend_path` skips the backend shared-library scan entirely:
 * `ggml_backend_load_all_from_path()` is not called and only backends already linked
 * into the process are available. The value is compared, never dereferenced; passing
 * NULL instead loads from the default search path.
 */
#define COSYVOICE_BACKEND_PATH_SKIP ((const char*)(UINTPTR_MAX))

/**
 * @brief Process-wide runtime options.
 *
 * New fields are appended at the end and guarded by `COSYVOICE_TARGET_VERSION`, so a
 * caller can opt into the struct layout of a particular release. Callers pass
 * `sizeof` their own struct to `cosyvoice_init_runtime()`; the size identifies the
 * struct version the caller was built against. Fields not present in that size keep
 * their defaults.
 */
typedef struct cosyvoice_runtime_params
{
    size_t memory_pool_bytes;   ///< Size in bytes of the preallocated memory pool. 0 uses `COSYVOICE_MEMORY_POOL_BYTES` when that variable holds a valid byte count, otherwise the pool stays disabled. `COSYVOICE_MEMORY_POOL_BYTES_DISABLED` forces the pool off, and any other value takes precedence over the variable.
    const char* backend_path;   ///< Directory used to load backend resources. NULL uses the default search path; `COSYVOICE_BACKEND_PATH_SKIP` skips loading. Only used during `cosyvoice_init_runtime()`.
} cosyvoice_runtime_params_t;

/**
 * @brief Initialize process-wide runtime options and backend resources.
 * @param params Optional runtime parameters. When null, `COSYVOICE_MEMORY_POOL_BYTES` is used for the pool when it holds a valid byte count, the default backend path is used, and `params_size` is ignored.
 * @param params_size Size of the struct `params` points to, in bytes. Pass `sizeof(cosyvoice_runtime_params_t)`. The current build accepts that size; any other value is rejected. Ignored when `params` is null.
 * @return True on success; false when the configuration is invalid, the runtime was already initialized, the GGML major version differs from the build-time `GGML_VERSION`, or the pool cannot be enabled after pooled containers have allocated.
 * @note Call before loading models with `cosyvoice_load_model*()`; legacy model loaders initialize the runtime automatically when needed. The runtime can be initialized only once per process.
 * @note `memory_pool_bytes` takes precedence over `COSYVOICE_MEMORY_POOL_BYTES`; the variable is read only during `cosyvoice_init_runtime()`.
 * @note `backend_path` is only read during this call; the caller may free the string afterwards.
 * @note When `backend_path` is NULL, backend shared libraries are loaded from the default search path; when it is a directory, they are loaded from that directory. Set it to `COSYVOICE_BACKEND_PATH_SKIP` to skip loading and use only backends already linked into the process.
 * @note An unrecognized `params_size` or an incompatible GGML major version is rejected with a warning without consuming the one-time initialization.
 */
COSYVOICE_API bool cosyvoice_init_runtime(const cosyvoice_runtime_params_t* params, size_t params_size);

// ----------------------------------------------------------------------------
// SIMD Detection & Control API
// ----------------------------------------------------------------------------
// Runtime inspection and capping of the CPU DSP SIMD tiers (FFT, mel/spectral
// kernels, log/sincos). On x86-64 the symbols always exist; in
// COSYVOICE_NO_SIMD builds they report the static scalar-only picture and
// only accept AUTO/SCALAR. On non-x86 targets the library exports none of
// these symbols and the COSYVOICE_SIMD_CONTROL_SUPPORTED feature macro is
// undefined, so consumers must guard calls with it. The control is
// process-global and thread-safe; a level change takes effect for subsequent
// kernel calls only (kernels already in flight keep their tier).

#if defined(__x86_64__) || defined(_M_X64)
#define COSYVOICE_SIMD_CONTROL_SUPPORTED 1

#define COSYVOICE_SIMD_CAP_SSE42       (1u << 0) ///< SSE4.2-class tier.
#define COSYVOICE_SIMD_CAP_AVX         (1u << 1) ///< AVX-class tier.
#define COSYVOICE_SIMD_CAP_FMA3        (1u << 2) ///< FMA3 (consumed by the AVX2-class tiers and up).
#define COSYVOICE_SIMD_CAP_AVX2        (1u << 3) ///< AVX2+FMA3-class tier.
#define COSYVOICE_SIMD_CAP_AVX512      (1u << 4) ///< AVX-512 (F+BW+DQ+VL) tier; also serves AVX10-512 parts.
#define COSYVOICE_SIMD_CAP_AVX10_1_256 (1u << 5) ///< AVX10.1-256 (k-masked 256-bit tail) tier.
#define COSYVOICE_SIMD_CAP_AVX10_1_512 (1u << 6) ///< AVX10 512-bit capability; dispatch runs it on the AVX-512 tier.

/**
 * @brief Runtime cap on the SIMD tier the CPU DSP dispatch may select.
 *
 * The dispatch chain tries tiers from most capable to least capable; setting a
 * level allows every tier at or below it and disables everything above.
 * `AUTO` (the default) means no cap: the fastest tier the CPU supports and the
 * build includes is used. `SCALAR` disables SIMD at runtime without a rebuild.
 */
typedef enum cosyvoice_simd_level
{
    COSYVOICE_SIMD_LEVEL_AUTO        = 0, ///< No cap: use the fastest supported tier (default).
    COSYVOICE_SIMD_LEVEL_SCALAR      = 1, ///< Force scalar kernels.
    COSYVOICE_SIMD_LEVEL_SSE42       = 2, ///< Cap at the SSE4.2 tier.
    COSYVOICE_SIMD_LEVEL_AVX         = 3, ///< Cap at the AVX tier.
    COSYVOICE_SIMD_LEVEL_AVX2        = 4, ///< Cap at the AVX2+FMA3 tier.
    COSYVOICE_SIMD_LEVEL_AVX10_1_256 = 5, ///< Cap at the AVX10.1-256 tier (512-bit tiers disabled).
    COSYVOICE_SIMD_LEVEL_AVX512      = 6, ///< No cap on legacy tiers: AVX-512 / AVX10-512 allowed.
    COSYVOICE_SIMD_LEVEL_COUNT            // Sentinel value.
} cosyvoice_simd_level_t;

/**
 * @brief SIMD capability snapshot.
 */
typedef struct cosyvoice_simd_info
{
    uint32_t supported;  ///< Capabilities detected on the CPU (COSYVOICE_SIMD_CAP_* bits). Always 0 in scalar-only builds.
    uint32_t built;      ///< Tiers compiled into this build. Note that the scalar fallback tier is always available on x86.
    uint32_t current;    ///< Capabilities the dispatch currently selects: supported & built & capped by the active level.
    cosyvoice_simd_level_t level; ///< The level currently set (COSYVOICE_SIMD_LEVEL_AUTO when no cap is active).
    bool scalar_only;    ///< True when the build was compiled with COSYVOICE_NO_SIMD (scalar kernels only).
} cosyvoice_simd_info_t;

/**
 * @brief Query the SIMD detection and runtime-capping state.
 */
COSYVOICE_API void cosyvoice_get_simd_info(cosyvoice_simd_info_t* info);

/**
 * @brief Get the currently set SIMD level cap.
 */
COSYVOICE_API cosyvoice_simd_level_t cosyvoice_get_simd_level(void);

/**
 * @brief Set the SIMD level cap for all subsequent CPU DSP kernel calls.
 * @param level One of the COSYVOICE_SIMD_LEVEL_* values; COSYVOICE_SIMD_LEVEL_AUTO
 *              restores uncapped dispatch. Levels above what the CPU supports
 *              or the build includes are harmless (dispatch clamps to the best
 *              available tier).
 * @return True if the level is valid and, in scalar-only builds, meaningful.
 * @note Process-global, atomic, thread-safe. In-flight kernels are unaffected.
 */
COSYVOICE_API bool cosyvoice_set_simd_level(cosyvoice_simd_level_t level);

#endif // defined(__x86_64__) || defined(_M_X64)

// ----------------------------------------------------------------------------
// Context Initialization & Management API
// ----------------------------------------------------------------------------

/**
 * @brief Fill model parameters with default values.
 * @param params_size Size of the struct `params` points to, in bytes. Pass `sizeof(cosyvoice_model_params_t)`.
 * @return True on success; false when `params` is null or `params_size` is not a released struct size.
 */
COSYVOICE_API bool                cosyvoice_init_default_model_params(
    cosyvoice_model_params_t* params,
    size_t                    params_size
);

/**
 * @brief Load a model context from a GGUF file using default model parameters.
 * @note Requires prior runtime initialization; returns NULL if uninitialized.
 */
COSYVOICE_API cosyvoice_context_t cosyvoice_load_model(const char* filename);

/**
 * @brief Load a model context from a GGUF file using explicit model parameters.
 * @param params_size Size of the struct `params` points to, in bytes. Pass `sizeof(cosyvoice_model_params_t)`.
 * @note Requires prior runtime initialization; returns NULL if uninitialized.
 * @note `params` may be NULL, in which case `params_size` is ignored and defaults are used.
 */
COSYVOICE_API cosyvoice_context_t cosyvoice_load_model_with_params(
    const char*                       filename,
    const cosyvoice_model_params_t*   params,
    size_t                            params_size
);

/**
 * @brief Duplicate a loaded model context handle.
 * @note The duplicate shares the loaded model resources with the original context. It starts with the same active worker binding as the original context, and can then be rebound independently with `cosyvoice_set_worker_no()`.
 */
COSYVOICE_API cosyvoice_context_t cosyvoice_duplicate_context(cosyvoice_context_t ctx);

/**
 * @brief Destroy a model context and release all associated resources.
 */
COSYVOICE_API void                cosyvoice_free(cosyvoice_context_t ctx);

/**
 * @brief Retrieve the effective model parameters of a loaded model.
 * @note `sched_reserve_frames` reports the resolved reserved frame count (not
 *       `COSYVOICE_SCHED_RESERVE_AUTO`); `0` means no reservation, including
 *       when a DiT KV cache configuration skips the reservation.
 * @param params_size Size of the struct `params` points to, in bytes. Pass `sizeof(cosyvoice_model_params_t)`.
 * @return True on success; false when `params` is null or `params_size` is not a released struct size.
 */
COSYVOICE_API bool                cosyvoice_get_model_params(
    cosyvoice_context_t       ctx,
    cosyvoice_model_params_t* params,
    size_t                    params_size
);

/**
 * @brief Get the total number of worker slots available for a model context.
 */
COSYVOICE_API uint32_t			  cosyvoice_get_n_workers(cosyvoice_context_t ctx);

/**
 * @brief Get the current active worker slot number for a model context.
 */
COSYVOICE_API uint32_t            cosyvoice_get_worker_no(cosyvoice_context_t ctx);

/**
 * @brief Set the active worker slot number for a model context.
 * @note Use this on a duplicated context to bind that context instance to a specific worker.
 */
COSYVOICE_API bool                cosyvoice_set_worker_no(
    cosyvoice_context_t ctx,
    uint32_t worker_no
);

/**
 * @brief Retrieve the architecture of the loaded model.
 */
COSYVOICE_API const char*         cosyvoice_get_architecture(cosyvoice_context_t ctx);

/**
 * @brief Query whether the backend appears to use unified memory (UMA).
 */
COSYVOICE_API bool                cosyvoice_is_backend_uma(cosyvoice_context_t ctx);

// ----------------------------------------------------------------------------
// Compute Precision API
// ----------------------------------------------------------------------------

/**
 * @brief Get the mask controlling which scopes force F32 accumulation.
 */
COSYVOICE_API uint32_t cosyvoice_get_force_f32_mask(cosyvoice_context_t ctx);

/**
 * @brief Set the mask controlling which scopes force F32 accumulation.
 * @return True if all bits in `mask` are valid, otherwise false.
 */
COSYVOICE_API bool     cosyvoice_set_force_f32_mask(cosyvoice_context_t ctx, uint32_t mask);

// ----------------------------------------------------------------------------
// Generation Configuration API
// ----------------------------------------------------------------------------

/**
 * @brief Retrieve the default generation configuration loaded from the model file.
*/
COSYVOICE_API void     cosyvoice_get_default_generation_config(
    cosyvoice_context_t            ctx,
    cosyvoice_generation_config_t* config
);

/**
 * @brief Retrieve the current generation configuration of the active worker.
 */
COSYVOICE_API void     cosyvoice_get_generation_config(
    cosyvoice_context_t            ctx,
    cosyvoice_generation_config_t* config
);

/**
 * @brief Set the generation config for the active worker. This overrides the default config loaded from the model file.
 * @note This function does not change the sample rate; any sample-rate field in the config is ignored.
 * @return True if the configuration is valid, otherwise false.
 */
COSYVOICE_API bool     cosyvoice_set_generation_config(
    cosyvoice_context_t                  ctx,
    const cosyvoice_generation_config_t* config
);

/**
 * @brief Retrieve the output sample rate of the loaded model.
 */
COSYVOICE_API uint32_t cosyvoice_get_sample_rate(cosyvoice_context_t ctx);

/**
 * @brief Retrieve the effective number of flow-matching diffusion steps used by the model's DiT decoder.
 */
COSYVOICE_API int cosyvoice_get_diffusion_steps(cosyvoice_context_t ctx);

// ----------------------------------------------------------------------------
// Sampler API
// ----------------------------------------------------------------------------

/**
 * @brief Set a custom LLM sampler for token sampling based on LLM logits.
 * @note The sampler is shared by all workers of the model context and receives the worker number on each call.
 * @note If the sampler is null, the default nucleus sampler is used.
 */
COSYVOICE_API void cosyvoice_llm_set_sampler(cosyvoice_context_t ctx, cosyvoice_llm_sampler_t sampler, void* sampler_ctx);

/**
 * @brief Get the current LLM sampler and its context.
 */
COSYVOICE_API void cosyvoice_llm_get_sampler(cosyvoice_context_t ctx, cosyvoice_llm_sampler_t* sampler, void** sampler_ctx);

/**
 * @brief Get the RNG policy used by the active worker's built-in sampler.
 */
COSYVOICE_API cosyvoice_builtin_sampler_rng_policy_t cosyvoice_get_builtin_sampler_rng_policy(cosyvoice_context_t ctx);

/**
 * @brief Set the RNG policy used by the active worker's built-in sampler.
 * @return True if `policy` is valid and the built-in sampler is active; false if `policy` is invalid or a custom sampler is in use.
 */
COSYVOICE_API bool cosyvoice_set_builtin_sampler_rng_policy(cosyvoice_context_t ctx, cosyvoice_builtin_sampler_rng_policy_t policy);

/**
 * @brief Set the seed used by the sampler RNG of the active worker.
 * @note This applies to the active worker only.
 * @note The seed is always stored, even when a custom sampler is active.
 *       If the function returns false, the stored seed will still take effect
 *       after switching back to the built-in sampler.
 * @return True when the built-in sampler is currently active; otherwise false.
 */
COSYVOICE_API bool cosyvoice_set_sampler_seed(cosyvoice_context_t ctx, uint32_t seed);

/**
 * @brief Get the seed used by the built-in sampler on the active worker.
 */
COSYVOICE_API uint32_t cosyvoice_get_sampler_seed(cosyvoice_context_t ctx);

// ----------------------------------------------------------------------------
// Prompt API
// ----------------------------------------------------------------------------

/**
 * @brief Load prompt speech features from a file.
 * @param filename Prompt-speech file path.
 * @return Prompt-speech handle on success; NULL on failure.
 */
COSYVOICE_API cosyvoice_prompt_speech_t cosyvoice_prompt_speech_load_from_file(const char* filename);

/**
 * @brief Load prompt speech features from a memory buffer.
 * @param data Pointer to prompt-speech GGUF data.
 * @param size Size of the data buffer.
 * @return Prompt-speech handle on success; NULL on failure.
 * @note The data buffer can be freed after loading.
 */
COSYVOICE_API cosyvoice_prompt_speech_t cosyvoice_prompt_speech_load(const void* data, size_t size);

/**
 * @brief Save a prompt-speech object to disk.
 * @return True on success, otherwise false.
 */
COSYVOICE_API bool cosyvoice_prompt_speech_save_to_file(cosyvoice_prompt_speech_t prompt_speech, const char* filename);

/**
 * @brief Create a prompt object from prompt speech for a given model context.
 */
COSYVOICE_API cosyvoice_prompt_t cosyvoice_prompt_init_from_prompt_speech(cosyvoice_context_t ctx, cosyvoice_prompt_speech_t prompt_speech);

/**
 * @brief Free a prompt-speech object.
 */
COSYVOICE_API void cosyvoice_prompt_speech_free(cosyvoice_prompt_speech_t prompt_speech);

/**
 * @brief Free a prompt object.
 */
COSYVOICE_API void cosyvoice_prompt_free(cosyvoice_prompt_t prompt);

// ----------------------------------------------------------------------------
// TTS Context Flags
// ----------------------------------------------------------------------------

#define COSYVOICE_TTS_FLAG_TEXT_NORMALIZATION (1u << 0)
#define COSYVOICE_TTS_FLAG_SPLIT_TEXT         (1u << 1)
#define COSYVOICE_TTS_FLAG_FAST_SPLIT         (1u << 2)
#define COSYVOICE_TTS_FLAG_FADE_IN            (1u << 3)

// ----------------------------------------------------------------------------
// Text-to-Speech Generation API
// ----------------------------------------------------------------------------

/**
 * @brief Create a reusable TTS session bound to a model context and prompt.
 */
COSYVOICE_API cosyvoice_tts_context_t cosyvoice_tts_context_new(cosyvoice_context_t ctx, cosyvoice_prompt_t prompt);

/**
 * @brief Destroy a TTS session context.
 */
COSYVOICE_API void                    cosyvoice_tts_context_free(cosyvoice_tts_context_t ctx);

/**
 * @brief Set the prompt for the TTS context. This also resets the cached instruction text.
 */
COSYVOICE_API void cosyvoice_tts_context_set_prompt(cosyvoice_tts_context_t ctx, cosyvoice_prompt_t prompt);

/**
 * @brief Enable or disable frontend text normalization for this TTS context.
 * @return True on success, false if normalization is unavailable (e.g. compiled without ICU).
 * @note Enabled by default.
 */
COSYVOICE_API bool cosyvoice_tts_context_set_text_normalization_enabled(cosyvoice_tts_context_t ctx, bool enabled);

/**
 * @brief Query whether frontend text normalization is enabled for this TTS context.
 */
COSYVOICE_API bool cosyvoice_tts_context_get_text_normalization_enabled(cosyvoice_tts_context_t ctx);

/**
 * @brief Enable or disable text splitting for this TTS context.
 * @note Enabled by default.
 */
COSYVOICE_API bool cosyvoice_tts_context_set_split_text_enabled(cosyvoice_tts_context_t ctx, bool enabled);

/**
 * @brief Query whether text splitting is enabled for this TTS context.
 */
COSYVOICE_API bool cosyvoice_tts_context_get_split_text_enabled(cosyvoice_tts_context_t ctx);

/**
 * @brief Enable or disable fast text splitting for this TTS context.
 * @note Enabled by default.
 */
COSYVOICE_API bool cosyvoice_tts_context_set_fast_split_text_enabled(cosyvoice_tts_context_t ctx, bool enabled);

/**
 * @brief Query whether fast text splitting is enabled for this TTS context.
 */
COSYVOICE_API bool cosyvoice_tts_context_get_fast_split_text_enabled(cosyvoice_tts_context_t ctx);

/**
 * @brief Enable or disable output fade-in for this TTS context.
 * @note Enabled by default.
 */
COSYVOICE_API bool cosyvoice_tts_context_set_fade_in_enabled(cosyvoice_tts_context_t ctx, bool enabled);

/**
 * @brief Query whether output fade-in is enabled for this TTS context.
 */
COSYVOICE_API bool cosyvoice_tts_context_get_fade_in_enabled(cosyvoice_tts_context_t ctx);

/**
 * @brief Get the current TTS context flags bitmask.
 * @return A combination of COSYVOICE_TTS_FLAG_* values.
 */
COSYVOICE_API uint32_t cosyvoice_tts_context_get_flags(cosyvoice_tts_context_t ctx);

/**
 * @brief Set the TTS context flags bitmask.
 * @details Unrecognized bits are silently masked out. Unavailable flags
 *          (e.g. COSYVOICE_TTS_FLAG_TEXT_NORMALIZATION without ICU) are also removed.
 * @return The effective flags after masking.
 */
COSYVOICE_API uint32_t cosyvoice_tts_context_set_flags(cosyvoice_tts_context_t ctx, uint32_t flags);

/**
 * @brief Generate speech in zero-shot mode.
 */
COSYVOICE_API bool cosyvoice_tts_zero_shot(
    cosyvoice_tts_context_t        ctx,
    const char*                    text,
    float                          speed,
    cosyvoice_generated_speech_ptr result
);

/**
 * @brief Generate speech in instruct mode with a custom instruction.
 */
COSYVOICE_API bool cosyvoice_tts_instruct(
    cosyvoice_tts_context_t        ctx,
    const char*                    text,
    const char*                    instruction,
    float                          speed,
    cosyvoice_generated_speech_ptr result
);

/**
 * @brief Generate speech in cross-lingual mode.
 */
COSYVOICE_API bool cosyvoice_tts_cross_lingual(
    cosyvoice_tts_context_t        ctx,
    const char*                    text,
    float                          speed,
    cosyvoice_generated_speech_ptr result
);

/**
 * @brief Callback invoked by the streaming TTS API for each generated audio chunk.
 * @param audio PCM samples in 32-bit floating point format, 1 channel.
 * @param n_samples Number of samples in this chunk.
 * @param user_data Opaque context passed when registering the callback.
 * @return True to continue streaming, false to abort the synthesis.
 */
typedef bool (*cosyvoice_tts_audio_callback_t)(const float* audio, uint32_t n_samples, void* user_data);

/**
 * @brief Generate speech with streaming output, delivering audio chunks via a callback.
 * @details The function synthesizes speech incrementally and invokes @p callback for
 *          each chunk as it becomes available. The callback receives the PCM data
 *          sequentially; the previous chunk's data is no longer valid after the
 *          callback returns.
 * @param ctx The TTS context.
 * @param text Input text to synthesize.
 * @param instruction Optional instruction (used in instruct mode). Pass NULL for zero-shot or cross-lingual.
 * @param speed Speed multiplier (1.0 = normal).
 * @param callback Callback receiving each audio chunk.
 * @param user_data Opaque context passed to @p callback.
 * @return True on success, false on failure.
 */
COSYVOICE_API bool cosyvoice_tts_zero_shot_stream(
    cosyvoice_tts_context_t        ctx,
    const char*                    text,
    float                          speed,
    cosyvoice_tts_audio_callback_t callback,
    void*                          user_data
);

/**
 * @brief Generate speech with streaming output in instruct mode.
 * @see cosyvoice_tts_zero_shot_stream
 */
COSYVOICE_API bool cosyvoice_tts_instruct_stream(
    cosyvoice_tts_context_t        ctx,
    const char*                    text,
    const char*                    instruction,
    float                          speed,
    cosyvoice_tts_audio_callback_t callback,
    void*                          user_data
);

/**
 * @brief Generate speech with streaming output in cross-lingual mode.
 * @see cosyvoice_tts_zero_shot_stream
 */
COSYVOICE_API bool cosyvoice_tts_cross_lingual_stream(
    cosyvoice_tts_context_t        ctx,
    const char*                    text,
    float                          speed,
    cosyvoice_tts_audio_callback_t callback,
    void*                          user_data
);

// ----------------------------------------------------------------------------
// Audio Output Utilities
// ----------------------------------------------------------------------------

/**
 * @brief Save floating-point PCM data as a WAV file.
 * @return True on success, otherwise false.
 */
COSYVOICE_API bool cosyvoice_save_wav(const char* filename, const float* data, uint32_t data_len, uint32_t sample_rate);

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// Memory Usage API
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

/**
 * @brief Memory usage breakdown for a loaded model context.
 */
typedef struct cosyvoice_memory_usage
{
    size_t parameters;         ///< Memory used for model parameters. Shared across workers, on the main device.
    size_t kv_cache;           ///< Memory used for the active worker's KV cache. On the main device.
    size_t token2wav;          ///< Memory used for the active worker's token2wav intermediates. On the main device.
    size_t buffers;            ///< Memory used for the active worker's internal buffers. On the main device.
    size_t cpu_buffers;        ///< Memory used for the active worker's CPU buffers. On CPU.
    size_t offloaded_kv_cache; ///< Memory offloaded for the active worker's LLM and DiT KV caches. On CPU.
    size_t random_noise;       ///< Memory used for shared random-noise buffers. On CPU.
} cosyvoice_memory_usage_t;

/**
 * @brief Retrieve a memory usage snapshot for the active worker in the current context.
 */
COSYVOICE_API void cosyvoice_get_memory_usage(cosyvoice_context_t ctx, cosyvoice_memory_usage_t* usage);

/**
 * @brief Retrieve the total memory usage across all workers in the current context.
 */
COSYVOICE_API void cosyvoice_get_total_memory_usage(cosyvoice_context_t ctx, cosyvoice_memory_usage_t* usage);

/**
 * @brief Release reusable inference buffers cached by the context.
 */
COSYVOICE_API void cosyvoice_empty_buffer_cache(cosyvoice_context_t ctx);

// ----------------------------------------------------------------------------
// Stop-Request API
// ----------------------------------------------------------------------------

/**
 * @brief Request the current worker's job to stop and wait for cancellation.
 *        Cleans up internal context state before returning.
 * @note Must be called from a separate thread. Calling from a stream callback
 *       will deadlock.
 */
COSYVOICE_API void cosyvoice_request_stop(cosyvoice_context_t ctx);

/**
 * @brief Check if a stop was requested for the current worker.
 * @return True if a stop was requested, false otherwise.
 * @note Returns immediately.
 */
COSYVOICE_API bool cosyvoice_is_stop_requested(cosyvoice_context_t ctx);

#ifdef __cplusplus
}
#endif

#endif // COSYVOICE_H
