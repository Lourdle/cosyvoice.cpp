# cosyvoice.h API Reference

This page documents the primary public symbols declared in `include/cosyvoice.h`. Legacy context/load symbols moved to `cosyvoice-legacy.h` remain in the legacy sections below for migration reference.
The runtime supports concurrent inference through multiple worker slots; context duplication lets separate threads bind to different workers while sharing loaded model resources.

## Deprecated / Legacy API

The following symbols are deprecated. They remain exported for source compatibility but are declared in legacy headers:

- `cosyvoice-legacy.h`: `cosyvoice_context_params_t`, `cosyvoice_context_params_v2_t`, `cosyvoice_context_params_v3_t`, `cosyvoice_context_params_v4_t`, the C++ `..._v2_cpp` / `..._v3_cpp` / `..._v4_cpp` variants, `cosyvoice_llm_kv_cache_type_t`, `COSYVOICE_LLM_KV_CACHE_TYPE_*`, `cosyvoice_sampler_t`, `cosyvoice_init_default_context_params`, `cosyvoice_load_from_file`, `cosyvoice_load_from_file_with_params` v1-v4, `cosyvoice_get_context_params`, `cosyvoice_set_sampler`, `cosyvoice_get_sampler`, `cosyvoice_init_backend`, and `cosyvoice_init_backend_from_path`.
- `cosyvoice-lowlevel-legacy.h`: `COSYVOICE_CONTEXT_PARAMS_*_VERSION`, `cosyvoice_load_from_file_ext`, and `cosyvoice_load_ext`.

New code should use `cosyvoice_model_params_t`, `cosyvoice_llm_sampler_t`, `cosyvoice_llm_set_sampler`, `cosyvoice_llm_get_sampler`, `cosyvoice_init_default_model_params`, `cosyvoice_load_model`, `cosyvoice_load_model_with_params`, `cosyvoice_load_model_ext`, `cosyvoice_load_model_from_memory`, `cosyvoice_get_model_params`, and `cosyvoice_init_runtime`.

## COSYVOICE_API

### Syntax

```c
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
```

### Description

Controls symbol import/export visibility for the C API. Define `COSYVOICE_STATIC` when linking statically to suppress import attributes.

### Remarks

On Windows, the macro expands to `__declspec(dllimport)` by default. On non-Windows targets, default symbol visibility is used.

## COSYVOICE_VERSION / COSYVOICE_TARGET_VERSION

### Syntax

```c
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
```

### Description

Version macros for `cosyvoice.h`. `COSYVOICE_VERSION` packs major/minor/patch as `major << 16 | minor << 8 | patch`, so it can be used directly in `#if` expressions. `COSYVOICE_TARGET_VERSION` defaults to the current version and may be defined before including the header to select an older struct layout; a value newer than the header is a compile error.

## cosyvoice_get_version

### Syntax

```c
COSYVOICE_API uint32_t cosyvoice_get_version(void);
```

### Description

Returns the packed library version (`COSYVOICE_VERSION`).

## cosyvoice_get_version_string

### Syntax

```c
COSYVOICE_API const char* cosyvoice_get_version_string(void);
```

### Description

Returns the library version string, for example `"0.3.0"`. The pointer is stable for the lifetime of the process.

## cosyvoice_get_target_version

### Syntax

```c
COSYVOICE_API uint32_t cosyvoice_get_target_version(void);
```

### Description

Returns the packed `COSYVOICE_TARGET_VERSION` used to build the library. Compare it with the caller's `COSYVOICE_TARGET_VERSION` before calling `cosyvoice_init_runtime()` with a caller-compiled `cosyvoice_runtime_params_t`.

## cosyvoice_get_build_commit

### Syntax

```c
COSYVOICE_API const char* cosyvoice_get_build_commit(void);
```

### Description

Returns the short git commit hash of the source tree the library was built from, captured when CMake last configured the build. A `-dirty` suffix means tracked files had uncommitted modifications at that time. Returns `"unknown"` when git information was unavailable. The pointer is stable for the lifetime of the process.

## cosyvoice_get_build_platform

### Syntax

```c
COSYVOICE_API const char* cosyvoice_get_build_platform(void);
```

### Description

Returns the target platform the library was built for, for example `"Windows AMD64"` or `"Linux x86_64"`. The pointer is stable for the lifetime of the process.

## cosyvoice_get_build_compiler

### Syntax

```c
COSYVOICE_API const char* cosyvoice_get_build_compiler(void);
```

### Description

Returns the compiler used to build the library, for example `"MSVC 19.44.35207.1"` or `"GNU 14.2.0"`. The pointer is stable for the lifetime of the process.

## cosyvoice_get_build_config

### Syntax

```c
COSYVOICE_API const char* cosyvoice_get_build_config(void);
```

### Description

Returns the build configuration the library was compiled with, for example `"Debug"` or `"Release"`. Returns `"unknown"` when the build system does not define one. The pointer is stable for the lifetime of the process.

## cosyvoice_kv_cache_type_t

### Syntax

```c
typedef enum cosyvoice_kv_cache_type
{
    COSYVOICE_KV_CACHE_TYPE_F32,
    COSYVOICE_KV_CACHE_TYPE_F16,
    COSYVOICE_KV_CACHE_TYPE_Q8_0,
    COSYVOICE_KV_CACHE_TYPE_Q5_1,
    COSYVOICE_KV_CACHE_TYPE_Q5_0,
    COSYVOICE_KV_CACHE_TYPE_Q4_1,
    COSYVOICE_KV_CACHE_TYPE_Q4_0,
    COSYVOICE_KV_CACHE_TYPE_BF16,
    COSYVOICE_KV_CACHE_TYPE_F8_E4M3,
    COSYVOICE_KV_CACHE_TYPE_COUNT
} cosyvoice_kv_cache_type_t;
```

#### Legacy Aliases

The old `cosyvoice_llm_kv_cache_type_t` typedef and `COSYVOICE_LLM_KV_CACHE_TYPE_*` constants are declared in `cosyvoice-legacy.h`.

### Description

Specifies supported KV-cache storage formats. Used by both the LLM and DiT modules.

### Values

- `COSYVOICE_KV_CACHE_TYPE_F32`: 32-bit floating-point cache.
- `COSYVOICE_KV_CACHE_TYPE_F16`: 16-bit floating-point cache.
- `COSYVOICE_KV_CACHE_TYPE_Q8_0`: GGML `Q8_0` quantized cache.
- `COSYVOICE_KV_CACHE_TYPE_Q5_1`: GGML `Q5_1` quantized cache.
- `COSYVOICE_KV_CACHE_TYPE_Q5_0`: GGML `Q5_0` quantized cache.
- `COSYVOICE_KV_CACHE_TYPE_Q4_1`: GGML `Q4_1` quantized cache.
- `COSYVOICE_KV_CACHE_TYPE_Q4_0`: GGML `Q4_0` quantized cache.
- `COSYVOICE_KV_CACHE_TYPE_BF16`: 16-bit bfloat floating-point cache.
- `COSYVOICE_KV_CACHE_TYPE_F8_E4M3`: 8-bit floating-point cache (E4M3).
- `COSYVOICE_KV_CACHE_TYPE_COUNT`: Sentinel value, not a runtime mode.

### Separate K/V Cache Macros

The `cosyvoice_kv_cache_type_t` value can encode separate types for the K and V cache
buffers via bit-packing.  This allows using different quantization formats for the K and V
tensors (e.g. K in `Q8_0` and V in `Q4_0`) to trade off quality vs. memory.

#### Packing format (bit 31 = 1 signals separate mode)

| Bits   | Field                |
|--------|----------------------|
|  0–4   | K cache type         |
|  5–9   | V cache type         |
| 10–14  | Fallback cache type  |
| 15–30  | Reserved             |
| 31     | Separate-K/V flag    |

When bit 31 is 0, the value is a plain `cosyvoice_kv_cache_type_t` that applies
to both K and V (backward compatible).

```c
#define COSYVOICE_MAKE_SEPARATE_KV_CACHE(k_type, v_type, fallback_type)
#define COSYVOICE_IS_SEPARATE_KV_CACHE(t)
#define COSYVOICE_K_CACHE_TYPE(t)
#define COSYVOICE_V_CACHE_TYPE(t)
#define COSYVOICE_KV_CACHE_FALLBACK(t)
```

- `COSYVOICE_MAKE_SEPARATE_KV_CACHE(k_type, v_type, fallback_type)` — Pack separate K, V and fallback types into a single value.
- `COSYVOICE_IS_SEPARATE_KV_CACHE(t)` — Returns non-zero if `t` is in separate-K/V mode.
- `COSYVOICE_K_CACHE_TYPE(t)` — Extracts the K cache type from a packed value.
- `COSYVOICE_V_CACHE_TYPE(t)` — Extracts the V cache type from a packed value.
- `COSYVOICE_KV_CACHE_FALLBACK(t)` — Extracts the fallback cache type from a packed value.

When the preferred K or V type is not supported by the backend, the fallback type is
tried first; if that also fails, auto-fallback applies.

#### Application in parameters

Use the bitfield members of `cosyvoice_context_params_t` or `cosyvoice_context_params_v3_t`
directly, or pack a value with `COSYVOICE_MAKE_SEPARATE_KV_CACHE` and assign it to
`llm_kv_cache_type` / `dit_kv_cache_type`:

```c
params.llm_k_cache_type = COSYVOICE_KV_CACHE_TYPE_Q8_0;
params.llm_v_cache_type = COSYVOICE_KV_CACHE_TYPE_Q4_0;
params.llm_kv_cache_separate_buffers = true;
```

or equivalently:

```c
params.llm_kv_cache_type = COSYVOICE_MAKE_SEPARATE_KV_CACHE(
    COSYVOICE_KV_CACHE_TYPE_Q8_0,
    COSYVOICE_KV_CACHE_TYPE_Q4_0,
    COSYVOICE_KV_CACHE_TYPE_Q8_0);
```

## cosyvoice_inference_buffer_policy_t

### Syntax

```c
typedef enum cosyvoice_inference_buffer_policy
{
    COSYVOICE_INFERENCE_BUFFER_POLICY_SHARED,
    COSYVOICE_INFERENCE_BUFFER_POLICY_BALANCED,
    COSYVOICE_INFERENCE_BUFFER_POLICY_DEDICATED,
    COSYVOICE_INFERENCE_BUFFER_POLICY_COUNT
} cosyvoice_inference_buffer_policy_t;
```

### Description

Defines memory allocation and reuse behavior for inference buffers.

### Values

- `COSYVOICE_INFERENCE_BUFFER_POLICY_SHARED`: Maximizes sharing between KV-cache and token2wav intermediates to reduce memory usage.
- `COSYVOICE_INFERENCE_BUFFER_POLICY_BALANCED`: Shares buffers while preserving reusable sequence segments for faster restoration.
- `COSYVOICE_INFERENCE_BUFFER_POLICY_DEDICATED`: Allocates separate buffers to prioritize throughput.
- `COSYVOICE_INFERENCE_BUFFER_POLICY_COUNT`: Sentinel value.

## cosyvoice_builtin_sampler_rng_policy_t

### Syntax

```c
typedef enum cosyvoice_builtin_sampler_rng_policy
{
    COSYVOICE_BUILTIN_SAMPLER_RNG_POLICY_RESET_PER_SESSION,
    COSYVOICE_BUILTIN_SAMPLER_RNG_POLICY_CONTINUE_ACROSS_SESSIONS,
    COSYVOICE_BUILTIN_SAMPLER_RNG_POLICY_COUNT
} cosyvoice_builtin_sampler_rng_policy_t;
```

### Description

Controls how the built-in sampler random state evolves across LLM sessions.

### Values

- `COSYVOICE_BUILTIN_SAMPLER_RNG_POLICY_RESET_PER_SESSION`: Resets to configured seed per session for reproducible runs.
- `COSYVOICE_BUILTIN_SAMPLER_RNG_POLICY_CONTINUE_ACROSS_SESSIONS`: Keeps advancing RNG state between sessions.
- `COSYVOICE_BUILTIN_SAMPLER_RNG_POLICY_COUNT`: Sentinel value.

## cosyvoice_sampling_params_t

### Syntax

```c
typedef struct cosyvoice_sampling_params
{
    int   top_k;
    float top_p;
    int   win_size;
    float tau_r;
} cosyvoice_sampling_params_t;
```

### Description

Defines nucleus-sampling parameters used by the built-in sampler.

### Fields

- `top_k`: Limits candidate set size before sampling.
- `top_p`: Cumulative probability threshold for nucleus truncation.
- `win_size`: Sliding-window length used by repetition-aware logic.
- `tau_r`: Repetition control coefficient.

## cosyvoice_generation_config_t

### Syntax

```c
typedef struct cosyvoice_generation_config
{
    float                       temperature;
    cosyvoice_sampling_params_t sampling;
    float                       min_token_text_ratio;
    float                       max_token_text_ratio;
} cosyvoice_generation_config_t;
```

### Description

Holds runtime generation controls for token sampling and output-length limits.

### Fields

- `temperature`: Softmax temperature applied to logits.
- `sampling`: Built-in sampler configuration.
- `min_token_text_ratio`: Lower bound for generated acoustic-token count relative to input text length.
- `max_token_text_ratio`: Upper bound for generated acoustic-token count relative to input text length.

## cosyvoice_llm_token_prob_t

### Syntax

```c
typedef struct cosyvoice_llm_token_prob
{
    int   token_id;
    float prob;
} cosyvoice_llm_token_prob_t;
```

### Description

Represents one candidate token and its probability, typically passed to custom samplers.

### Fields

- `token_id`: Vocabulary token identifier.
- `prob`: Probability assigned after filtering.

## cosyvoice_generated_speech_ptr

### Syntax

```c
typedef struct cosyvoice_generated_speech
{
    float*   data;
    uint32_t length;
} *cosyvoice_generated_speech_ptr;
```

### Description

Pointer to generated waveform metadata and PCM sample buffer.

### Fields

- `data`: Pointer to 32-bit float PCM samples.
- `length`: Number of samples in `data`.

## cosyvoice_context_t

### Syntax

```c
typedef struct cosyvoice_context* cosyvoice_context_t;
```

### Description

Opaque handle to a loaded model context.

## cosyvoice_prompt_speech_t

### Syntax

```c
typedef struct cosyvoice_prompt_speech* cosyvoice_prompt_speech_t;
```

### Description

Opaque handle to encoded prompt-speech features: speech tokens, speaker embedding, mel features, and the optional transcript. The object does not contain the raw audio waveform.

## cosyvoice_prompt_t

### Syntax

```c
typedef struct cosyvoice_prompt* cosyvoice_prompt_t;
```

### Description

Opaque handle to a prepared prompt object bound to a model context.

## cosyvoice_tts_context_t

### Syntax

```c
typedef struct cosyvoice_tts_context* cosyvoice_tts_context_t;
```

### Description

Opaque handle to a reusable text-to-speech session context.

## cosyvoice_llm_sampler_t

### Syntax

```c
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
```

### Description

Callback used to override token selection from LLM logits. It receives the worker slot number so a shared callback can keep per-worker state.

### Parameters

- `nucleus_probs`: Candidate tokens after nucleus filtering.
- `k`: Number of elements in `nucleus_probs`.
- `probs`: Full probability distribution buffer.
- `size`: Number of entries in `probs`.
- `sampling_params`: Active sampling configuration.
- `accepted_tokens`: Full LLM history sampled so far, including any silent tokens the vocoder filter drops before `token2wav`.
- `n_accepted_tokens`: Length of that history.
- `sampler_ctx`: User context pointer registered with sampler.
- `worker_no`: Active worker slot index.

### Returns

Selected token id.

## cosyvoice_context_params_t

> **Deprecated:** Legacy context parameter block declared in `cosyvoice-legacy.h`, including the v2-v4 and C++ variants. Use `cosyvoice_model_params_t` for new code.

### Syntax

```c
typedef struct cosyvoice_context_params
{
    bool llm_use_flash_attn;
    bool flow_use_flash_attn;

    union
    {
        struct
        {
            cosyvoice_kv_cache_type_t llm_k_cache_type : 5;              ///< K cache data type.
            cosyvoice_kv_cache_type_t llm_v_cache_type : 5;              ///< V cache data type.
            cosyvoice_kv_cache_type_t llm_kv_cache_fallback : 5;         ///< Fallback type when preferred type unsupported.
            cosyvoice_kv_cache_type_t : 16;                               ///< Reserved.
            uint32_t                  llm_kv_cache_separate_buffers : 1; ///< Allocate separate K & V buffers.
        };
        cosyvoice_kv_cache_type_t      llm_kv_cache_type;                 ///< Backward-compatible unified type.
    };
    bool                                llm_allow_kv_cache_fallback;
    cosyvoice_inference_buffer_policy_t inference_buffer_policy;

    uint32_t n_batch;
    uint32_t n_max_seq;
    uint32_t seed;
    cosyvoice_builtin_sampler_rng_policy_t builtin_sampler_rng_policy;

    cosyvoice_sampler_t       sampler;      ///< Legacy custom sampler without a worker number.
    void*                     sampler_ctx;
} cosyvoice_context_params_t;
```

### Description

Legacy context creation options declared in `cosyvoice-legacy.h`. Use `cosyvoice_model_params_t` for new code.

Groups context creation options that affect backend behavior, memory planning, and sampler setup.

### Fields

- `llm_use_flash_attn`: Enables flash attention for the LLM when backend supports it.
- `flow_use_flash_attn`: Enables flash attention for Flow module when available.
- `llm_k_cache_type`, `llm_v_cache_type`: Separate data types for K and V cache when `llm_kv_cache_separate_buffers` is true.
- `llm_kv_cache_fallback`: Fallback type when the preferred K or V type is unsupported by the backend.
- `llm_kv_cache_separate_buffers`: If true, allocate separate buffers for K and V caches using the types from `llm_k_cache_type` and `llm_v_cache_type`. Ignored when the unified `llm_kv_cache_type` does not have bit 31 set.
- `llm_kv_cache_type`: Requested KV-cache storage type. Can be a plain enum value (unified, applied to both K and V) or a packed value created with `COSYVOICE_MAKE_SEPARATE_KV_CACHE` that encodes separate K, V, and fallback types.
- `llm_allow_kv_cache_fallback`: Allows fallback to flash-attention-compatible KV type when unsupported.
- `inference_buffer_policy`: Strategy for inference-buffer allocation and reuse. Defaults to `COSYVOICE_INFERENCE_BUFFER_POLICY_DEDICATED`.
- `n_batch`: Kernel batch size.
- `n_max_seq`: Maximum sequence length.
- `seed`: RNG seed for built-in sampler and noise generation.
- `builtin_sampler_rng_policy`: Built-in sampler RNG evolution policy; ignored when `sampler` is non-null.
- `sampler`: Optional legacy custom sampler without a worker number; set to `NULL` to use built-in sampler. The runtime invokes it through the worker-aware `cosyvoice_llm_sampler_t` signature, so the trailing `worker_no` argument is ignored on the ABI where extra arguments are passed in registers. Prefer `cosyvoice_llm_sampler_t` in `cosyvoice_model_params_t`.
- `sampler_ctx`: User pointer passed to `sampler`.

## cosyvoice_runtime_params_t

### Syntax

```c
#define COSYVOICE_BACKEND_PATH_SKIP ((const char*)(UINTPTR_MAX))
#define COSYVOICE_MEMORY_POOL_BYTES_DISABLED ((size_t)-1)

typedef struct cosyvoice_runtime_params
{
    size_t memory_pool_bytes;
    const char* backend_path;
} cosyvoice_runtime_params_t;
```

### Description

Process-wide runtime options passed to `cosyvoice_init_runtime()`. The call also initializes backend resources.

### Fields

- `memory_pool_bytes`: Size in bytes of the preallocated internal memory pool. `0` uses `COSYVOICE_MEMORY_POOL_BYTES` when it holds a valid byte count and otherwise leaves the pool disabled. `COSYVOICE_MEMORY_POOL_BYTES_DISABLED` forces the pool off, and any other value takes precedence over the variable.
- `backend_path`: Directory used to load backend resources. `NULL` uses the default search path and loads backend shared libraries. `COSYVOICE_BACKEND_PATH_SKIP` skips `ggml_backend_load_all_from_path()` and uses only backends already linked into the process. Only used during `cosyvoice_init_runtime()`; the caller may free the string afterwards.

### Remarks

The pool serves the library's internal per-request scratch containers (tokenizer scratch and outputs, text chunking, text normalization, and TTS/worker working buffers). Loaded model, vocabulary, prompt, and other persistent state use the system allocator. Requests up to 32 KiB are pooled; larger or over-aligned requests use the system allocator directly. Buffers that a context or worker keeps for its lifetime, such as the accumulated PCM of a request and the streaming mel cache, also use the system allocator and never enter the pool. The value is not a hard memory cap: when the preallocated arena is exhausted the pool continues from the system heap.

New fields are appended at the end of this struct and guarded by `COSYVOICE_TARGET_VERSION`, so callers can select the struct layout of a particular release. Callers pass `sizeof` their own struct to `cosyvoice_init_runtime()`; the size identifies the struct version the caller was built against, and fields not present in that size keep their defaults. The current build accepts exactly `sizeof(cosyvoice_runtime_params_t)`; future builds will continue to accept older struct sizes they still support.

Setting `backend_path` to `COSYVOICE_BACKEND_PATH_SKIP` bypasses backend library loading without needing a separate struct version. It is an invalid pointer value that is compared, never dereferenced, and never passed to GGML.

## cosyvoice_init_runtime

### Syntax

```c
COSYVOICE_API bool cosyvoice_init_runtime(const cosyvoice_runtime_params_t* params, size_t params_size);
```

### Description

Initializes process-wide runtime options and backend resources.

### Parameters

- `params`: Runtime options. When `NULL`, `COSYVOICE_MEMORY_POOL_BYTES` is used for the pool when valid, `backend_path` behaves as `NULL`, and `params_size` is ignored. Setting `backend_path` to `COSYVOICE_BACKEND_PATH_SKIP` skips backend shared-library loading.
- `params_size`: Size of the struct `params` points to, in bytes. Pass `sizeof(cosyvoice_runtime_params_t)`. The current build accepts that size; any other value is rejected with a warning.

### Return value

`true` on success; `false` when the configuration is invalid, the runtime was already initialized, the loaded GGML major version differs from the build-time `GGML_VERSION`, or the pool cannot be enabled after pooled containers have already allocated memory.

### Remarks

Must be called before loading models with `cosyvoice_load_model()`, `cosyvoice_load_model_with_params()`, `cosyvoice_load_model_ext()`, or `cosyvoice_load_model_from_memory()`; those loaders log an error and return `NULL` when the runtime is not initialized. Legacy model loaders auto-initialize the runtime with `cosyvoice_init_runtime(NULL, 0)` when needed. Tokenizer, frontend, and prompt_speech loaders do not require initialization, but calling it at startup is recommended so logging, dynamic backend loading, GGML timing, and the memory pool are ready before use. The runtime can be initialized only once per process. `memory_pool_bytes` takes precedence over `COSYVOICE_MEMORY_POOL_BYTES`: `0` defers to a valid variable, `COSYVOICE_MEMORY_POOL_BYTES_DISABLED` forces the pool off, and any other value is applied with a warning when the variable is also set. `COSYVOICE_MEMORY_POOL_BYTES` is read only during `cosyvoice_init_runtime()`. Enabling the pool after pooled containers have allocated is rejected with a warning and leaves the system allocator active.

`cosyvoice_init_backend()` and `cosyvoice_init_backend_from_path()` are legacy aliases for `cosyvoice_init_runtime()`; the former skips backend shared-library loading, the latter loads libraries from its path. Both apply the memory pool environment and consume the one-time runtime initialization.

An unrecognized `params_size` or an incompatible GGML major version is a caller error: it is rejected with a warning without consuming the one-time initialization, so the call can be fixed and retried.

### Example

```c
cosyvoice_runtime_params_t params = {0};
params.backend_path = COSYVOICE_BACKEND_PATH_SKIP;
if (!cosyvoice_init_runtime(&params, sizeof(params))) {
    /* handle initialization failure */
}
```

## cosyvoice_init_backend

> **Deprecated:** Legacy alias declared in `cosyvoice-legacy.h`. Use `cosyvoice_init_runtime()`.

### Syntax

```c
COSYVOICE_API void cosyvoice_init_backend();
```

### Description

Legacy alias for `cosyvoice_init_runtime()` with default runtime parameters and `backend_path = COSYVOICE_BACKEND_PATH_SKIP`.

### Remarks

Sets the default log callback, initializes ggml timing, applies the memory pool environment, and skips backend shared-library loading. It consumes the one-time runtime initialization and satisfies the runtime requirement for `cosyvoice_load_model*()`; legacy model loaders reuse it.

## cosyvoice_init_backend_from_path

> **Deprecated:** Legacy alias declared in `cosyvoice-legacy.h`. Use `cosyvoice_init_runtime()` with `backend_path`.

### Syntax

```c
COSYVOICE_API void cosyvoice_init_backend_from_path(const char* dir_path);
```

### Description

Legacy alias for `cosyvoice_init_runtime()` using `dir_path` as `backend_path`.

### Parameters

- `dir_path`: Directory path used during backend initialization.

### Remarks

Loads backend shared libraries from `dir_path`, initializes ggml timing, applies the memory pool environment, and consumes the one-time runtime initialization. It satisfies the runtime requirement for `cosyvoice_load_model*()`; legacy model loaders reuse it.

## COSYVOICE_MODEL_PARAMS_FLAG_STRICT_SEED_MODE / _LLM_USE_FLASH_ATTN / _FLOW_USE_FLASH_ATTN / _LLM_ALLOW_KV_CACHE_FALLBACK / _DIT_ALLOW_KV_CACHE_FALLBACK / _LLM_WEIGHT_FUSION / _DIT_WEIGHT_FUSION

### Syntax

```c
#define COSYVOICE_MODEL_PARAMS_FLAG_STRICT_SEED_MODE            (1u << 0)
#define COSYVOICE_MODEL_PARAMS_FLAG_LLM_USE_FLASH_ATTN          (1u << 1)
#define COSYVOICE_MODEL_PARAMS_FLAG_FLOW_USE_FLASH_ATTN         (1u << 2)
#define COSYVOICE_MODEL_PARAMS_FLAG_LLM_ALLOW_KV_CACHE_FALLBACK (1u << 3)
#define COSYVOICE_MODEL_PARAMS_FLAG_DIT_ALLOW_KV_CACHE_FALLBACK (1u << 4)
#define COSYVOICE_MODEL_PARAMS_FLAG_LLM_WEIGHT_FUSION           (1u << 5)
#define COSYVOICE_MODEL_PARAMS_FLAG_DIT_WEIGHT_FUSION           (1u << 6)
```

### Description

Bit positions in `cosyvoice_model_params_t::flags`. Each bit aliases the
corresponding boolean bitfield in the struct. Bits 7-31 are reserved and should
remain zero.

### Values

- `COSYVOICE_MODEL_PARAMS_FLAG_STRICT_SEED_MODE` (bit 0): `strict_seed_mode`.
- `COSYVOICE_MODEL_PARAMS_FLAG_LLM_USE_FLASH_ATTN` (bit 1): `llm_use_flash_attn`.
- `COSYVOICE_MODEL_PARAMS_FLAG_FLOW_USE_FLASH_ATTN` (bit 2): `flow_use_flash_attn`.
- `COSYVOICE_MODEL_PARAMS_FLAG_LLM_ALLOW_KV_CACHE_FALLBACK` (bit 3): `llm_allow_kv_cache_fallback`.
- `COSYVOICE_MODEL_PARAMS_FLAG_DIT_ALLOW_KV_CACHE_FALLBACK` (bit 4): `dit_allow_kv_cache_fallback`.
- `COSYVOICE_MODEL_PARAMS_FLAG_LLM_WEIGHT_FUSION` (bit 5): `llm_weight_fusion`.
- `COSYVOICE_MODEL_PARAMS_FLAG_DIT_WEIGHT_FUSION` (bit 6): `dit_weight_fusion`.

## COSYVOICE_FORCE_F32_LLM / _FLOW / _HIFT / _ATTENTION / _FLASH_ATTENTION / _ALL / _DEFAULT

### Syntax

```c
#define COSYVOICE_FORCE_F32_LLM             (1u << 0)
#define COSYVOICE_FORCE_F32_FLOW            (1u << 1)
#define COSYVOICE_FORCE_F32_HIFT            (1u << 2)
#define COSYVOICE_FORCE_F32_ATTENTION       (1u << 3)
#define COSYVOICE_FORCE_F32_FLASH_ATTENTION (1u << 4)
#define COSYVOICE_FORCE_F32_ALL             (COSYVOICE_FORCE_F32_LLM | COSYVOICE_FORCE_F32_FLOW | COSYVOICE_FORCE_F32_HIFT | COSYVOICE_FORCE_F32_ATTENTION | COSYVOICE_FORCE_F32_FLASH_ATTENTION)
#define COSYVOICE_FORCE_F32_DEFAULT         (COSYVOICE_FORCE_F32_ATTENTION | COSYVOICE_FORCE_F32_FLASH_ATTENTION)
```

### Description

Bit flags for `cosyvoice_get_force_f32_mask()` and
`cosyvoice_set_force_f32_mask()`. Each set bit requests F32 accumulation for
the selected scope. The flags do not change weight, activation, or KV-cache
storage types.

- `LLM`, `FLOW`, and `HIFT` cover the entire module graph (every node is annotated with F32
  accumulator precision; operators that do not use accumulator precision are unaffected).
  They also override the attention flags for attention nodes in that graph.
- `ATTENTION` covers non-flash attention in the LLM and Flow graphs.
- `FLASH_ATTENTION` covers Flash Attention in the LLM and Flow graphs.
- `DEFAULT` enables `ATTENTION | FLASH_ATTENTION`; `ALL` enables every flag.

## COSYVOICE_SCHED_RESERVE_AUTO

### Syntax

```c
#define COSYVOICE_SCHED_RESERVE_AUTO UINT32_MAX
```

### Description

Sentinel for `cosyvoice_model_params_t::sched_reserve_frames`: derive the reservation length from `n_max_seq * token_mel_ratio` at load time instead of using a fixed frame count.

## cosyvoice_model_params_t

### Syntax

```c
typedef struct cosyvoice_model_params
{
    union
    {
        struct
        {
            uint32_t strict_seed_mode : 1;
            uint32_t llm_use_flash_attn : 1;
            uint32_t flow_use_flash_attn : 1;
            uint32_t llm_allow_kv_cache_fallback : 1;
            uint32_t dit_allow_kv_cache_fallback : 1;
            uint32_t llm_weight_fusion : 1;
            uint32_t dit_weight_fusion : 1;
            uint32_t : 25;
        };
        uint32_t flags;
    };
    cosyvoice_kv_cache_type_t llm_kv_cache_type;
    cosyvoice_inference_buffer_policy_t inference_buffer_policy;

    uint32_t n_batch;
    uint32_t n_max_seq;
    uint32_t seed;
    cosyvoice_builtin_sampler_rng_policy_t builtin_sampler_rng_policy;
    uint32_t n_workers;
    cosyvoice_llm_sampler_t sampler;
    void* sampler_ctx;

    cosyvoice_kv_cache_type_t dit_kv_cache_type;
    uint32_t dit_kv_fixed_slots;
    uint32_t dit_kv_offloadable_slots;
    uint32_t dit_kv_cache_length;

    int32_t diffusion_steps;
    uint32_t dit_kv_actual_fixed_slots;
    uint32_t dit_kv_actual_offloadable_slots;
    uint32_t sched_reserve_frames;
} cosyvoice_model_params_t;
```

### Description

Flat parameters used when loading a model. This struct combines the legacy `cosyvoice_context_params_t` v1-v4 fields and the C++ flat variants into one C-compatible type for new callers.

### Key fields

- `flags`: Raw bitmask of `COSYVOICE_MODEL_PARAMS_FLAG_*` values. It aliases the seven boolean bitfields; bits 7-31 are reserved and should remain zero.
- `llm_use_flash_attn`, `flow_use_flash_attn`: Flash-attention toggles for LLM and Flow.
- `llm_weight_fusion`, `dit_weight_fusion`: Fuse compatible LLM attention q/k/v plus gate/up weights and DiT attention q/k/v weights when the model weights are copied to the backend. Both default to true and are independent; they have no effect on in-place mmap loads.
- `llm_kv_cache_type`: Requested LLM KV-cache storage type, either unified or packed with `COSYVOICE_MAKE_SEPARATE_KV_CACHE`.
- `llm_allow_kv_cache_fallback`: Allows fallback to a flash-attention-compatible KV type when unsupported.
- `inference_buffer_policy`: Strategy for inference-buffer allocation and reuse.
- `n_batch`, `n_max_seq`, `seed`, `builtin_sampler_rng_policy`: Basic inference and sampling configuration.
- `sampler`, `sampler_ctx`: Optional shared custom LLM sampler that receives the worker number on each call; `NULL` uses the built-in sampler.
- `n_workers`: Number of worker slots available after load.
- `dit_kv_cache_type`, `dit_allow_kv_cache_fallback`: DiT KV-cache storage type and fallback behavior.
- `dit_kv_fixed_slots`, `dit_kv_offloadable_slots`, `dit_kv_cache_length`: DiT KV-cache slot planning.
- `diffusion_steps`: Optional flow-matching diffusion step override; `<= 0` keeps metadata/default.
- `dit_kv_actual_fixed_slots`, `dit_kv_actual_offloadable_slots`: Physical slot/group sharing controls for DiT KV cache.
- `sched_reserve_frames`: Mel frames to pre-reserve for the Flow scheduler and intermediate buffers at load. `0` disables; `COSYVOICE_SCHED_RESERVE_AUTO` derives `n_max_seq * token_mel_ratio`; `N > 0` is clamped to that maximum. Ignored when a DiT KV cache is configured. A valid `COSYVOICE_SCHED_RESERVE` takes precedence.
- `strict_seed_mode`: `true` guarantees strict seed reproducibility; `false` skips a small prefill pass.

### Remarks

The seven boolean options share one 32-bit word. Future flags may use reserved bits 7-31; new non-flag fields are appended at the end instead of introducing versioned variants. APIs that accept or return a model-params struct take `params_size` so the library can identify the caller's struct version.

## cosyvoice_init_default_model_params

### Syntax

```c
COSYVOICE_API bool cosyvoice_init_default_model_params(
    cosyvoice_model_params_t* params,
    size_t                    params_size
);
```

### Description

Fills `params` with the library defaults for `cosyvoice_model_params_t`. All seven flag bits are enabled.

### Parameters

- `params_size`: Size of the struct `params` points to, in bytes. Pass `sizeof(cosyvoice_model_params_t)`.

### Return value

`true` on success; `false` when `params` is null or `params_size` is not a released struct size.

## cosyvoice_load_model

### Syntax

```c
COSYVOICE_API cosyvoice_context_t cosyvoice_load_model(const char* filename);
```

### Description

Loads a model context from a GGUF file using default model parameters.

### Remarks

Requires prior runtime initialization via `cosyvoice_init_runtime()` or a legacy `cosyvoice_init_backend*()` alias. If the runtime is not initialized, logs an error and returns `NULL`.

## cosyvoice_load_model_with_params

### Syntax

```c
COSYVOICE_API cosyvoice_context_t cosyvoice_load_model_with_params(
    const char*                       filename,
    const cosyvoice_model_params_t*   params,
    size_t                            params_size
);
```

### Description

Loads a model context from a GGUF file using explicit model parameters.

### Parameters

- `params`: Model parameters. `NULL` uses defaults.
- `params_size`: Size of the struct `params` points to, in bytes. Pass `sizeof(cosyvoice_model_params_t)`; ignored when `params` is `NULL`.

### Remarks

Requires prior runtime initialization via `cosyvoice_init_runtime()` or a legacy `cosyvoice_init_backend*()` alias. If the runtime is not initialized, logs an error and returns `NULL`.

## cosyvoice_get_model_params

### Syntax

```c
COSYVOICE_API bool cosyvoice_get_model_params(
    cosyvoice_context_t       ctx,
    cosyvoice_model_params_t* params,
    size_t                    params_size
);
```

### Description

Writes the effective model parameters of the loaded context, including values finalized at load time. In particular, `sched_reserve_frames` reports the concrete number of reserved mel frames rather than `COSYVOICE_SCHED_RESERVE_AUTO`: `0` means no reservation, while an auto or environment-driven reservation reports the resolved frame count. When a DiT KV cache is configured the reservation is skipped, so the field is `0` even if one was requested. `seed` reflects the active worker state, while `sampler` and `sampler_ctx` reflect the shared model-level sampler (or `NULL` when the built-in sampler is active).

### Parameters

- `params_size`: Size of the struct `params` points to, in bytes. Pass `sizeof(cosyvoice_model_params_t)`.

### Return value

`true` on success; `false` when `params` is null or `params_size` is not a released struct size.

## COSYVOICE_SIMD_CONTROL_SUPPORTED

### Syntax

```c
#if defined(__x86_64__) || defined(_M_X64)
#define COSYVOICE_SIMD_CONTROL_SUPPORTED 1
#endif
```

### Description

Feature-test macro for the SIMD detection & control API. It is defined only on
x86-64 builds; on non-x86 targets the library exports none of these symbols,
so consumers must guard calls with this macro.

## COSYVOICE_SIMD_CAP_SSE42 / _AVX / _FMA3 / _AVX2 / _AVX512 / _AVX10_1_256 / _AVX10_1_512

### Syntax

```c
#define COSYVOICE_SIMD_CAP_SSE42       (1u << 0)
#define COSYVOICE_SIMD_CAP_AVX         (1u << 1)
#define COSYVOICE_SIMD_CAP_FMA3        (1u << 2)
#define COSYVOICE_SIMD_CAP_AVX2        (1u << 3)
#define COSYVOICE_SIMD_CAP_AVX512      (1u << 4)
#define COSYVOICE_SIMD_CAP_AVX10_1_256 (1u << 5)
#define COSYVOICE_SIMD_CAP_AVX10_1_512 (1u << 6)
```

### Description

Bit flags for the CPU DSP SIMD capability classes used in
`cosyvoice_simd_info_t`. They mirror the internal `simd_caps` bits in
`src/simd/simd-dispatch.h`. `COSYVOICE_SIMD_CAP_AVX512` also serves AVX10-512 parts
(the dispatch runs them on the AVX-512 tier's kernels).

## cosyvoice_simd_level_t

### Syntax

```c
typedef enum cosyvoice_simd_level
{
    COSYVOICE_SIMD_LEVEL_AUTO        = 0,
    COSYVOICE_SIMD_LEVEL_SCALAR      = 1,
    COSYVOICE_SIMD_LEVEL_SSE42       = 2,
    COSYVOICE_SIMD_LEVEL_AVX         = 3,
    COSYVOICE_SIMD_LEVEL_AVX2        = 4,
    COSYVOICE_SIMD_LEVEL_AVX10_1_256 = 5,
    COSYVOICE_SIMD_LEVEL_AVX512      = 6,
    COSYVOICE_SIMD_LEVEL_COUNT
} cosyvoice_simd_level_t;
```

### Description

Runtime cap on the SIMD tier the CPU DSP dispatch may choose. The dispatch
chain tries tiers from most capable to least capable (AVX-512/AVX10-512 →
AVX10.1-256 → AVX2 → AVX → SSE4.2 → scalar); setting a level allows every tier
at or below it and disables everything above it.

### Values

- `COSYVOICE_SIMD_LEVEL_AUTO`: no cap; use the fastest available tier (default).
- `COSYVOICE_SIMD_LEVEL_SCALAR`: disable SIMD at runtime, force scalar kernels.
- `COSYVOICE_SIMD_LEVEL_SSE42`: cap at the SSE4.2-class tier.
- `COSYVOICE_SIMD_LEVEL_AVX`: cap at the AVX-class tier.
- `COSYVOICE_SIMD_LEVEL_AVX2`: cap at the AVX2+FMA3-class tier.
- `COSYVOICE_SIMD_LEVEL_AVX10_1_256`: cap below the 512-bit tiers; the AVX10-256
  tier is still allowed.
- `COSYVOICE_SIMD_LEVEL_AVX512`: explicitly allow everything (equivalent to
  `COSYVOICE_SIMD_LEVEL_AUTO`).

## cosyvoice_simd_info_t

### Syntax

```c
typedef struct cosyvoice_simd_info
{
    uint32_t                 supported;
    uint32_t                 built;
    uint32_t                 current;
    cosyvoice_simd_level_t   level;
    bool                     scalar_only;
} cosyvoice_simd_info_t;
```

### Description

Snapshot of the SIMD detection and runtime-capping state, filled by
`cosyvoice_get_simd_info()`.

### Fields

- `supported`: capabilities detected on the CPU (`COSYVOICE_SIMD_CAP_*` bits).
  Always 0 in scalar-only (`COSYVOICE_NO_SIMD`) builds.
- `built`: tiers compiled into this build. The scalar fallback tier is always
  available on x86 and is not represented as a bit.
- `current`: capabilities the dispatch currently selects — `supported` ∩
  `built` ∩ the active level cap.
- `level`: the currently set level cap (`COSYVOICE_SIMD_LEVEL_AUTO` when no
  cap is active).
- `scalar_only`: true when the build was compiled with `COSYVOICE_NO_SIMD`.

## cosyvoice_get_simd_info

### Syntax

```c
COSYVOICE_API void cosyvoice_get_simd_info(cosyvoice_simd_info_t* info);
```

### Description

Queries the SIMD detection and runtime-capping state.

### Parameters

- `info`: output structure to fill. Passing NULL is safe (no-op).

## cosyvoice_get_simd_level

### Syntax

```c
COSYVOICE_API cosyvoice_simd_level_t cosyvoice_get_simd_level(void);
```

### Description

Gets the currently set SIMD level cap.

### Returns

The current level; `COSYVOICE_SIMD_LEVEL_AUTO` when no cap is active.

## cosyvoice_set_simd_level

### Syntax

```c
COSYVOICE_API bool cosyvoice_set_simd_level(cosyvoice_simd_level_t level);
```

### Description

Sets the SIMD level cap for all subsequent CPU DSP kernel calls. Process-global
and thread-safe (atomic); in-flight kernels keep the tier they entered with.

### Parameters

- `level`: one of the `COSYVOICE_SIMD_LEVEL_*` values. `COSYVOICE_SIMD_LEVEL_AUTO`
  restores uncapped dispatch. Levels above what the CPU supports or the build
  includes are harmless — the dispatch clamps to the best available tier at or
  below the level.

### Returns

True if the level is valid (and meaningful in scalar-only builds, where only
`AUTO` and `SCALAR` are accepted), otherwise false.

### Remarks

Useful for debugging (e.g. validating the scalar tier or bisecting ISA-specific
misbehavior) and for avoiding AVX-512 frequency throttling on mixed workloads.
The detection part of the API is CPUID-based and fixed at startup; see
[docs/SIMD.md](SIMD.md) for the dispatch architecture.

## cosyvoice_init_default_context_params

> **Deprecated:** Legacy API declared in `cosyvoice-legacy.h`. Use `cosyvoice_init_default_model_params()`.

### Syntax

```c
COSYVOICE_API void cosyvoice_init_default_context_params(cosyvoice_context_params_t* params);
```

### Description

Fills a context-parameter struct with library defaults.

### Parameters

- `params`: Output parameter block to initialize.

## cosyvoice_load_from_file

> **Deprecated:** Legacy loading API declared in `cosyvoice-legacy.h`, including `_with_params` v1-v4. Use `cosyvoice_load_model()` or `cosyvoice_load_model_with_params()`.

### Syntax

```c
COSYVOICE_API cosyvoice_context_t cosyvoice_load_from_file(const char* filename);
```

### Description

Loads a model context from a GGUF file using default context parameters.

### Parameters

- `filename`: Path to the model file.

### Returns

Loaded context handle on success; `NULL` on failure.

### Remarks

Uses default backend and thread settings.

If the runtime is not initialized, automatically initializes it with `cosyvoice_init_runtime(NULL, 0)` using the default backend path and `COSYVOICE_MEMORY_POOL_BYTES`; if that fails, logs an error and returns `NULL`.

Equivalent to calling `cosyvoice_load_from_file_ext(filename, &params, NULL, 0, 0)` with default-initialized `params`.

## cosyvoice_load_from_file_with_params

### Syntax

```c
COSYVOICE_API cosyvoice_context_t cosyvoice_load_from_file_with_params(
    const char*                       filename,
    const cosyvoice_context_params_t* params
);
```

### Description

Loads a model context from file with explicit context parameters.

### Parameters

- `filename`: Path to the model file.
- `params`: Context-parameter block to apply.

### Returns

Loaded context handle on success; `NULL` on failure.

### Remarks

If the runtime is not initialized, automatically initializes it with `cosyvoice_init_runtime(NULL, 0)` using the default backend path and `COSYVOICE_MEMORY_POOL_BYTES`; if that fails, logs an error and returns `NULL`.

Equivalent to calling `cosyvoice_load_from_file_ext(filename, params, NULL, 0, 0)`.

## cosyvoice_context_params_v2_t

### Syntax

```c
typedef struct cosyvoice_context_params_v2
{
    cosyvoice_context_params_t base_params;
    uint32_t n_workers;
} cosyvoice_context_params_v2_t;

#ifdef __cplusplus
// Flat C++ variant used by the C++ `cosyvoice_load_from_file_ext` template
// overload. Layout-compatible with the C typedef above: the only difference
// is that the struct's trailing alignment hole is materialized as an
// explicit reserved field so the derived v3 struct keeps identical offsets.
struct cosyvoice_context_params_v2_cpp : cosyvoice_context_params_t
{
    uint32_t n_workers;
    uint32_t reserved_tail_padding;
};
#endif
```

### Description

Extends `cosyvoice_context_params_t` with a worker count for concurrent inference.

### Fields

- `base_params`: Base context parameters.
- `n_workers`: Number of worker slots to create.
- `reserved_tail_padding` (C++ variant only): Reserved placeholder occupying the struct's trailing alignment padding — set it to `0`.

## cosyvoice_load_from_file_with_params_v2

### Syntax

```c
COSYVOICE_API cosyvoice_context_t cosyvoice_load_from_file_with_params_v2(
    const char*                          filename,
    const cosyvoice_context_params_v2_t* params
);
```

### Description

Loads a model context with extended parameters, including worker-count configuration.

### Parameters

- `filename`: Path to the model file.
- `params`: Extended context-parameter block.

### Returns

Loaded context handle on success; `NULL` on failure.

### Remarks

If the runtime is not initialized, automatically initializes it with `cosyvoice_init_runtime(NULL, 0)` using the default backend path and `COSYVOICE_MEMORY_POOL_BYTES`; if that fails, logs an error and returns `NULL`.

## cosyvoice_context_params_v3_t

### Syntax

```c
typedef struct cosyvoice_context_params_v3
{
    cosyvoice_context_params_v2_t base_params;

    union
    {
        struct
        {
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__) || defined(_BYTE_ORDER) && (_BYTE_ORDER == _BIG_ENDIAN) || defined(__BIG_ENDIAN__) && !defined(__LITTLE_ENDIAN__) || defined(__ARMEB__) || defined(__MIPSEB__) || defined(__sparc__)
            uint32_t                  dit_kv_cache_separate_buffers : 1;
            cosyvoice_kv_cache_type_t : 16;
            cosyvoice_kv_cache_type_t dit_kv_cache_fallback : 5;
            cosyvoice_kv_cache_type_t dit_v_cache_type : 5;
            cosyvoice_kv_cache_type_t dit_k_cache_type : 5;
#else
            cosyvoice_kv_cache_type_t dit_k_cache_type : 5;
            cosyvoice_kv_cache_type_t dit_v_cache_type : 5;
            cosyvoice_kv_cache_type_t dit_kv_cache_fallback : 5;
            cosyvoice_kv_cache_type_t : 16;
            uint32_t                  dit_kv_cache_separate_buffers : 1;
#endif
        };
        cosyvoice_kv_cache_type_t dit_kv_cache_type;
    };
    bool     dit_allow_kv_cache_fallback;
    uint32_t dit_kv_fixed_slots;
    uint32_t dit_kv_offloadable_slots;
    uint32_t dit_kv_cache_length;
} cosyvoice_context_params_v3_t;

#ifdef __cplusplus
struct cosyvoice_context_params_v3_cpp : cosyvoice_context_params_v2_cpp
{
    union
    {
        struct
        {
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__) || defined(_BYTE_ORDER) && (_BYTE_ORDER == _BIG_ENDIAN) || defined(__BIG_ENDIAN__) && !defined(__LITTLE_ENDIAN__) || defined(__ARMEB__) || defined(__MIPSEB__) || defined(__sparc__)
            uint32_t                  dit_kv_cache_separate_buffers : 1;
            cosyvoice_kv_cache_type_t : 16;
            cosyvoice_kv_cache_type_t dit_kv_cache_fallback : 5;
            cosyvoice_kv_cache_type_t dit_v_cache_type : 5;
            cosyvoice_kv_cache_type_t dit_k_cache_type : 5;
#else
            cosyvoice_kv_cache_type_t dit_k_cache_type : 5;
            cosyvoice_kv_cache_type_t dit_v_cache_type : 5;
            cosyvoice_kv_cache_type_t dit_kv_cache_fallback : 5;
            cosyvoice_kv_cache_type_t : 16;
            uint32_t                  dit_kv_cache_separate_buffers : 1;
#endif
        };
        cosyvoice_kv_cache_type_t dit_kv_cache_type;
    };
    bool     dit_allow_kv_cache_fallback;
    uint32_t dit_kv_fixed_slots;
    uint32_t dit_kv_offloadable_slots;
    uint32_t dit_kv_cache_length;
    uint32_t reserved_tail_padding;
};
#endif
```

### Description

Extends `cosyvoice_context_params_v2_t` with DiT (diffusion) KV cache configuration. During streaming TTS every chunk runs the DiT's diffusion steps; without caching each step of each new chunk recomputes self-attention over the whole sequence emitted so far. The KV cache keeps the attention key/values of already-emitted positions **per diffusion step** (by default one cache slot per step, shareable via V4's `dit_kv_actual_*_slots`), so a chunk only computes its fresh positions — but the cache is large (up to `sequence_length × n_diffusion_steps` key-value pairs in total).

### Fields

- `base_params`: V2 base parameters.
- `dit_k_cache_type`: Data type of the K cache in the DiT module.
- `dit_v_cache_type`: Data type of the V cache in the DiT module.
- `dit_kv_cache_separate_buffers`: If true, allocate separate buffers for K and V.
- `dit_kv_cache_fallback`: Fallback type when preferred K/V type is unsupported.
- `dit_kv_cache_type`: Shorthand — assigns a unified type (no separate K/V).
- `dit_allow_kv_cache_fallback`: If true, fall back to a flash-attention-compatible type.
- `dit_kv_fixed_slots`: Number of fixed (device memory, never offloaded) DiT KV slots. Each fixed slot holds the KV cache for one diffusion step; by default each step gets a dedicated device slot, which can be reduced with `dit_kv_actual_fixed_slots` (V4).
- `dit_kv_offloadable_slots`: Number of offloadable (CPU offload) DiT KV slots. All offloadable steps share a single device scratch slot and copy KV to/from CPU buffers — one per offloadable slot by default, or per group with `dit_kv_actual_offloadable_slots` (V4).
- `dit_kv_cache_length`: Maximum sequence length for the DiT KV cache. 0 to use default (`n_max_seq × 10`).

### DiT KV Cache Concept

See [STREAMING.md — DiT KV Cache](STREAMING.md#dit-kv-cache) for a user-facing overview. This section documents how the cache is laid out internally.

**Slot layout.** The device cache allocates `n_slots = actual_fixed_slots + (offloadable_slots > 0 ? 1 : 0)` physical slots, where `actual_fixed_slots` defaults to `fixed_slots` unless KV sharing is enabled (see `cosyvoice_context_params_v4_t`). When offloading is enabled, slot index 0 is a dedicated **scratch** slot shared by all offloadable steps; fixed groups then occupy slot indices `1..actual_fixed_slots`. When offloading is disabled, the fixed groups occupy indices `0..actual_fixed_slots-1`.

**Step-to-slot scheduling.** The `diffusion_steps` (10 by default) are partitioned in order into `n_nocache = diffusion_steps − fixed − offloadable` uncached steps, then the offloadable steps, then the fixed steps:

- **Uncached steps** recompute attention every step and touch no KV slot.
- **Offloadable steps** all compute into slot 0. Each CPU-group's first step loads its CPU buffer and its last step stores it back; one CPU buffer is allocated per offloadable group.
- **Fixed steps** are mapped onto device slots in balanced groups of adjacent steps (`slot = first_fixed_slot + (step − group_start_step) × actual_fixed / fixed`); each group shares one slot whose KV persists on device, so the last fixed group seeds the cache of the next streaming chunk.

**Flash Attention path.** With `flow_use_flash_attn` the graph is built once and reused while the view chain slides through slots via `slide_kv_slot`. The boundary slide from the scratch slot (last offloadable step) into the first fixed slot hands KV off to the fixed chain; within a fixed group no slide is needed (the steps share one slot), and slides fire at group boundaries. Fixed steps never rebind, so their chain position is determined purely by the slide index.

**Non-FA path.** Each cached step rebuilds a fresh graph. The step config rebinds an explicit slot — offloadable steps `bind_slot(0)`, fixed steps `bind_slot(physical group slot)` — so the fixed steps land on their group's slot index.

**Normalization and clamping.** At load time a single offloadable slot (`offloadable == 1`) is converted to a fixed slot (`fixed++, offloadable = 0`), and both counts are clamped so `fixed ≤ diffusion_steps` and `fixed + offloadable ≤ diffusion_steps`. The physical counts are then clamped to `[1, fixed]` / `[1, offloadable]` (`0` keeps the nominal count, i.e. no sharing). The builder also allocates `actual_offloadable` CPU-safe KV buffers used to round-trip offloaded state.

**Cache length.** `dit_kv_cache_length` caps the max sequence positions retained per slot. When the stream exceeds it, part of the context is discarded — inference continues normally and never crashes, but audio quality may degrade. The retained length is aligned to the 50-frame streaming mask block so cached attention rows stay on the mask grid, and cached steps carry the `conv_pos_embed` history from the preceding chunk per physical cache group.

## cosyvoice_context_params_v4_t

### Syntax

```c
typedef struct cosyvoice_context_params_v4
{
    cosyvoice_context_params_v3_t base_params;
    int32_t diffusion_steps;
    uint32_t dit_kv_actual_fixed_slots;
    uint32_t dit_kv_actual_offloadable_slots;
    bool     strict_seed_mode;
} cosyvoice_context_params_v4_t;

#ifdef __cplusplus
struct cosyvoice_context_params_v4_cpp : cosyvoice_context_params_v3_cpp
{
    int32_t  diffusion_steps;
    uint32_t dit_kv_actual_fixed_slots;
    uint32_t dit_kv_actual_offloadable_slots;
    bool     strict_seed_mode;
};
#endif
```

### Description

Extends `cosyvoice_context_params_v3_t` with the number of flow-matching diffusion steps run by the DiT per chunk, with optional sharing of the DiT KV cache across adjacent diffusion steps (see below), and with a strict seed reproducibility mode.

### Fields

- `base_params`: V3 base parameters (including the DiT KV cache configuration).
- `diffusion_steps`: Number of flow-matching diffusion steps. When `<= 0`, the value is taken from the model's `decoder.diffusion_steps` GGUF metadata, which itself defaults to 10 when the key is absent. Any positive value is clamped to the runtime maximum (50). The DiT KV slot counts are clamped against the resolved step count.
- `dit_kv_actual_fixed_slots`: Number of **physical** device KV slots backing the `dit_kv_fixed_slots` logical slots. Adjacent fixed steps are partitioned into this many groups; each group shares one device slot, so the resident DiT KV cache shrinks to `actual_fixed / fixed` of its original size at the cost of each group reading the last-written step's history (a small approximation). `0` disables sharing (one slot per fixed step); positive values are clamped to `[1, dit_kv_fixed_slots]`.
- `dit_kv_actual_offloadable_slots`: Number of **physical** CPU KV buffers backing the `dit_kv_offloadable_slots` logical slots. Adjacent offloadable steps are partitioned into this many groups; each group shares one CPU buffer and only loads it at its first step and stores it at its last step, cutting both memory and CPU round-trips. `0` disables sharing (one buffer per offloadable step); positive values are clamped to `[1, dit_kv_offloadable_slots]`.
- `strict_seed_mode`: When true, repeated generations with the same sampler seed are strictly guaranteed to produce identical results. When false, generation skips a small prefill pass and is slightly faster, but strict seed reproducibility is no longer guaranteed. The library default is `true`: loads with V1–V3 parameter structs always run strict mode. With a V4 struct the flag is taken verbatim (there is no "0 = default" sentinel for a bool), so a zero-initialized `cosyvoice_context_params_v4_t params = {}` means strict mode is **off** — set it explicitly.

## cosyvoice_load_from_file_with_params_v3

### Syntax

```c
COSYVOICE_API cosyvoice_context_t cosyvoice_load_from_file_with_params_v3(
    const char*                          filename,
    const cosyvoice_context_params_v3_t* params
);
```

### Description

Loads a model context with V3 extended parameters, including DiT KV cache configuration.

### Parameters

- `filename`: Path to the model file.
- `params`: V3 context-parameter block.

### Returns

Loaded context handle on success; `NULL` on failure.

### Remarks

If the runtime is not initialized, automatically initializes it with `cosyvoice_init_runtime(NULL, 0)` using the default backend path and `COSYVOICE_MEMORY_POOL_BYTES`; if that fails, logs an error and returns `NULL`.

## cosyvoice_load_from_file_with_params_v4

### Syntax

```c
COSYVOICE_API cosyvoice_context_t cosyvoice_load_from_file_with_params_v4(
    const char*                          filename,
    const cosyvoice_context_params_v4_t* params
);
```

### Description

Loads a model context with V4 extended parameters, adding a custom diffusion step count on top of the V3 DiT KV cache configuration.

### Parameters

- `filename`: Path to the model file.
- `params`: V4 context-parameter block.

### Returns

Loaded context handle on success; `NULL` on failure.

### Remarks

If the runtime is not initialized, automatically initializes it with `cosyvoice_init_runtime(NULL, 0)` using the default backend path and `COSYVOICE_MEMORY_POOL_BYTES`; if that fails, logs an error and returns `NULL`.

## cosyvoice_duplicate_context

### Syntax

```c
COSYVOICE_API cosyvoice_context_t cosyvoice_duplicate_context(cosyvoice_context_t ctx);
```

### Description

Creates a new context that shares the loaded model resources with the original context.

### Parameters

- `ctx`: Source context.

### Returns

Duplicated context handle on success; `NULL` on failure.

### Remarks

The new context starts with the same active worker binding as the source context, then can be rebound independently with `cosyvoice_set_worker_no()`.

## cosyvoice_get_n_workers

### Syntax

```c
COSYVOICE_API uint32_t cosyvoice_get_n_workers(cosyvoice_context_t ctx);
```

### Description

Gets the total number of worker slots available in the context.

### Parameters

- `ctx`: Context handle.

### Returns

Worker-slot count.

## cosyvoice_get_worker_no

### Syntax

```c
COSYVOICE_API uint32_t cosyvoice_get_worker_no(cosyvoice_context_t ctx);
```

### Description

Gets the active worker slot number.

### Parameters

- `ctx`: Context handle.

### Returns

Current worker slot number.

## cosyvoice_set_worker_no

### Syntax

```c
COSYVOICE_API bool cosyvoice_set_worker_no(cosyvoice_context_t ctx, uint32_t worker_no);
```

### Description

Sets the active worker slot used by subsequent inference calls.

### Parameters

- `ctx`: Context handle.
- `worker_no`: Worker-slot index.

### Returns

`true` on success; otherwise `false`.

### Remarks

Use this on duplicated contexts when two threads need to run inference concurrently while sharing the same loaded model.

## cosyvoice_free

### Syntax

```c
COSYVOICE_API void cosyvoice_free(cosyvoice_context_t ctx);
```

### Description

Releases a model context and all resources owned by it.

### Parameters

- `ctx`: Context handle to destroy.

## cosyvoice_get_context_params

> **Deprecated:** Legacy API declared in `cosyvoice-legacy.h`. Use `cosyvoice_get_model_params()`.

### Syntax

```c
COSYVOICE_API void cosyvoice_get_context_params(
    cosyvoice_context_t         ctx,
    cosyvoice_context_params_t* params
);
```

### Description

Retrieves effective context parameters currently active in a loaded context.

### Parameters

- `ctx`: Context handle.
- `params`: Output structure receiving parameters.

## cosyvoice_get_default_generation_config

### Syntax

```c
COSYVOICE_API void cosyvoice_get_default_generation_config(
    cosyvoice_context_t            ctx,
    cosyvoice_generation_config_t* config
);
```

### Description

Gets the generation configuration loaded from the model file before any worker-specific overrides are applied.

### Parameters

- `ctx`: Context handle.
- `config`: Output structure receiving the default configuration.

## cosyvoice_get_architecture

### Syntax

```c
COSYVOICE_API const char* cosyvoice_get_architecture(cosyvoice_context_t ctx);
```

### Description

Returns the architecture identifier of the loaded model.

### Parameters

- `ctx`: Context handle.

### Returns

Null-terminated UTF-8 architecture string, such as `cosyvoice3-2512`.

## cosyvoice_is_backend_uma

### Syntax

```c
COSYVOICE_API bool cosyvoice_is_backend_uma(cosyvoice_context_t ctx);
```

### Description

Queries whether the backend appears to use unified memory architecture (UMA).

### Parameters

- `ctx`: Context handle.

### Returns

`true` if the backend memory is detected as UMA; otherwise `false`.

### Remarks

The result is determined at model load time by probing the backend memory bandwidth. On Apple Silicon (`__aarch64__`), UMA is assumed by default. On other platforms, the runtime compares backend tensor-set bandwidth against host `memcpy` bandwidth. The result is purely informational: it does not change any buffer policy or other library behavior. This query is useful for callers that want to display backend characteristics or make policy decisions based on the memory architecture.

> **Note**: UMA detection is a heuristic based on bandwidth probing. Results may be inaccurate depending on hardware, driver version, and system load at probe time. Treat the result as a rough hint rather than a definitive hardware capability.

## cosyvoice_get_force_f32_mask

### Syntax

```c
COSYVOICE_API uint32_t cosyvoice_get_force_f32_mask(cosyvoice_context_t ctx);
```

### Description

Gets the model-wide mask of scopes that force F32 accumulation.

### Parameters

- `ctx`: Context handle.

### Returns

A combination of `COSYVOICE_FORCE_F32_*` flags.

## cosyvoice_set_force_f32_mask

### Syntax

```c
COSYVOICE_API bool cosyvoice_set_force_f32_mask(cosyvoice_context_t ctx, uint32_t mask);
```

### Description

Sets the model-wide mask of scopes that force F32 accumulation.

### Parameters

- `ctx`: Context handle.
- `mask`: Combination of `COSYVOICE_FORCE_F32_*` flags. Zero disables all forced F32 accumulation.

### Returns

`true` when every bit in `mask` is valid and the mask is accepted; otherwise `false`.

### Remarks

The setting is shared by all workers and duplicated contexts. Each graph build reads one snapshot, so a change affects graphs built after the call. Existing graphs and in-flight work are unchanged; cached LLM graphs are rebuilt when a relevant mask bit changes.

## cosyvoice_get_generation_config

### Syntax

```c
COSYVOICE_API void cosyvoice_get_generation_config(
    cosyvoice_context_t            ctx,
    cosyvoice_generation_config_t* config
);
```

### Description

Gets current generation configuration.

### Parameters

- `ctx`: Context handle.
- `config`: Output structure receiving current configuration.

## cosyvoice_get_sample_rate

### Syntax

```c
COSYVOICE_API uint32_t cosyvoice_get_sample_rate(cosyvoice_context_t ctx);
```

### Description

Returns output sample rate of the loaded model.

### Parameters

- `ctx`: Context handle.

### Returns

Sample rate in Hz.

## cosyvoice_get_diffusion_steps

### Syntax

```c
COSYVOICE_API int cosyvoice_get_diffusion_steps(cosyvoice_context_t ctx);
```

### Description

Returns the effective number of flow-matching diffusion steps used by the model's DiT decoder. This is the value resolved at load time from the `cosyvoice_context_params_v4_t::diffusion_steps` override, the `decoder.diffusion_steps` GGUF metadata, or the built-in default of 10, after clamping to the runtime maximum.

### Parameters

- `ctx`: Context handle.

### Returns

The effective diffusion step count (always `>= 1`).

## cosyvoice_set_generation_config

### Syntax

```c
COSYVOICE_API bool cosyvoice_set_generation_config(
    cosyvoice_context_t                  ctx,
    const cosyvoice_generation_config_t* config
);
```

### Description

Validates and applies generation configuration, overriding model defaults.

### Parameters

- `ctx`: Context handle.
- `config`: Configuration to apply.

### Returns

`true` when configuration is valid and accepted; otherwise `false`.

### Remarks

The sample-rate field is not part of this configuration and is not changed by this API.

## cosyvoice_llm_set_sampler

### Syntax

```c
COSYVOICE_API void cosyvoice_llm_set_sampler(cosyvoice_context_t ctx, cosyvoice_llm_sampler_t sampler, void* sampler_ctx);
```

### Description

Registers a shared custom LLM sampler callback for token selection. The callback receives the worker number on each call.

### Parameters

- `ctx`: Context handle.
- `sampler`: Callback function; set `NULL` to restore the built-in sampler.
- `sampler_ctx`: User context pointer passed to the callback.

### Remarks

The callback is shared by all workers of the model context and affects every duplicated context bound to the same workers.

## cosyvoice_llm_get_sampler

### Syntax

```c
COSYVOICE_API void cosyvoice_llm_get_sampler(cosyvoice_context_t ctx, cosyvoice_llm_sampler_t* sampler, void** sampler_ctx);
```

### Description

Returns the currently configured shared LLM sampler callback and context pointer, or `NULL` when the built-in sampler is active.

### Parameters

- `ctx`: Context handle.
- `sampler`: Output callback pointer.
- `sampler_ctx`: Output user context pointer.

## cosyvoice_sampler_t

> **Deprecated:** Legacy callback type declared in `cosyvoice-legacy.h` that omits the worker number. Use `cosyvoice_llm_sampler_t` for new code.

### Syntax

```c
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
```

### Description

Legacy token sampler callback without a worker number. The runtime still invokes it through the worker-aware `cosyvoice_llm_sampler_t` signature; the extra trailing `worker_no` argument is ignored on the ABI where extra arguments are passed in registers.

### Parameters

- `nucleus_probs`, `k`, `probs`, `size`, `sampling_params`, `accepted_tokens`, `n_accepted_tokens`, `sampler_ctx`: Same as `cosyvoice_llm_sampler_t`.

### Returns

Selected token id.

## cosyvoice_set_sampler

> **Deprecated:** Legacy API declared in `cosyvoice-legacy.h`. Use `cosyvoice_llm_set_sampler()`.

### Syntax

```c
COSYVOICE_API void cosyvoice_set_sampler(cosyvoice_context_t ctx, cosyvoice_sampler_t sampler, void* sampler_ctx);
```

### Description

Registers a legacy custom sampler callback without a worker number.

### Parameters

- `ctx`: Context handle.
- `sampler`: Callback function; set `NULL` to restore built-in sampler.
- `sampler_ctx`: User context pointer passed to callback.

## cosyvoice_get_sampler

> **Deprecated:** Legacy API declared in `cosyvoice-legacy.h`. Use `cosyvoice_llm_get_sampler()`.

### Syntax

```c
COSYVOICE_API void cosyvoice_get_sampler(cosyvoice_context_t ctx, cosyvoice_sampler_t* sampler, void** sampler_ctx);
```

### Description

Returns the currently configured legacy sampler callback and context pointer. The callback is returned as a `cosyvoice_sampler_t`; callers that configured a worker-aware `cosyvoice_llm_sampler_t` should use `cosyvoice_llm_get_sampler()` instead.

### Parameters

- `ctx`: Context handle.
- `sampler`: Output callback pointer.
- `sampler_ctx`: Output user context pointer.

## cosyvoice_get_builtin_sampler_rng_policy

### Syntax

```c
COSYVOICE_API cosyvoice_builtin_sampler_rng_policy_t cosyvoice_get_builtin_sampler_rng_policy(cosyvoice_context_t ctx);
```

### Description

Gets RNG policy used by the built-in sampler.

### Parameters

- `ctx`: Context handle.

### Returns

Current built-in sampler RNG policy.

## cosyvoice_set_builtin_sampler_rng_policy

### Syntax

```c
COSYVOICE_API bool cosyvoice_set_builtin_sampler_rng_policy(cosyvoice_context_t ctx, cosyvoice_builtin_sampler_rng_policy_t policy);
```

### Description

Sets built-in sampler RNG policy.

### Parameters

- `ctx`: Context handle.
- `policy`: Policy to apply.

### Returns

`true` when `policy` is valid and built-in sampler is active; otherwise `false`.

## cosyvoice_set_sampler_seed

### Syntax

```c
COSYVOICE_API bool cosyvoice_set_sampler_seed(cosyvoice_context_t ctx, uint32_t seed);
```

### Description

Sets seed used by sampler RNG.

### Parameters

- `ctx`: Context handle.
- `seed`: Seed value.

### Returns

`true` if built-in sampler is currently active; otherwise `false`.

### Remarks

The seed applies to the active worker only. The seed value is stored even when a custom sampler is active and takes effect when built-in sampler is re-enabled on that worker.

## cosyvoice_get_sampler_seed

### Syntax

```c
COSYVOICE_API uint32_t cosyvoice_get_sampler_seed(cosyvoice_context_t ctx);
```

### Description

Gets the active worker's built-in sampler seed.

### Parameters

- `ctx`: Context handle.

### Returns

Current sampler seed for the active worker.

## cosyvoice_generate_random_seed

### Syntax

```c
COSYVOICE_API uint32_t cosyvoice_generate_random_seed();
```

### Description

Generates a random 32-bit seed.

### Returns

A deterministic-looking random 32-bit unsigned integer suitable for use with `cosyvoice_set_sampler_seed`.

## cosyvoice_prompt_speech_load_from_file

### Syntax

```c
COSYVOICE_API cosyvoice_prompt_speech_t cosyvoice_prompt_speech_load_from_file(const char* filename);
```

### Description

Loads encoded prompt-speech features from disk.

### Parameters

- `filename`: Prompt-speech file path.

### Returns

Prompt-speech handle on success; `NULL` on failure.

## cosyvoice_prompt_speech_load

### Syntax

```c
COSYVOICE_API cosyvoice_prompt_speech_t cosyvoice_prompt_speech_load(const void* data, size_t size);
```

### Description

Loads encoded prompt-speech features from a memory buffer.

### Parameters

- `data`: Pointer to the prompt-speech GGUF data in memory.
- `size`: Size of the prompt-speech data in bytes.

### Returns

Prompt-speech handle on success; `NULL` on failure.

### Remarks

- The data buffer must contain encoded prompt-speech GGUF data with `feat`, `embedding`, `tokens`, and `text` tensors.
- The GGUF stores extracted features only; the raw audio waveform is not included.
- A CRC32 checksum is verified if present in the metadata.
- After loading, the data buffer is no longer needed and can be freed by the caller.

## cosyvoice_prompt_speech_save_to_file

### Syntax

```c
COSYVOICE_API bool cosyvoice_prompt_speech_save_to_file(cosyvoice_prompt_speech_t prompt_speech, const char* filename);
```

### Description

Saves encoded prompt-speech features to disk.

### Parameters

- `prompt_speech`: Prompt-speech handle to save.
- `filename`: Output file path.

### Returns

`true` on success; otherwise `false`.

## cosyvoice_prompt_init_from_prompt_speech

### Syntax

```c
COSYVOICE_API cosyvoice_prompt_t cosyvoice_prompt_init_from_prompt_speech(cosyvoice_context_t ctx, cosyvoice_prompt_speech_t prompt_speech);
```

### Description

Builds a prompt object for a model context from encoded prompt-speech features.

### Parameters

- `ctx`: Context handle.
- `prompt_speech`: Source prompt-speech handle.

### Returns

Prompt handle on success; `NULL` on failure.

## cosyvoice_prompt_speech_free

### Syntax

```c
COSYVOICE_API void cosyvoice_prompt_speech_free(cosyvoice_prompt_speech_t prompt_speech);
```

### Description

Releases a prompt-speech handle.

### Parameters

- `prompt_speech`: Handle to free.

## cosyvoice_prompt_free

### Syntax

```c
COSYVOICE_API void cosyvoice_prompt_free(cosyvoice_prompt_t prompt);
```

### Description

Releases a prompt handle.

### Parameters

- `prompt`: Handle to free.

## cosyvoice_tts_context_new

### Syntax

```c
COSYVOICE_API cosyvoice_tts_context_t cosyvoice_tts_context_new(cosyvoice_context_t ctx, cosyvoice_prompt_t prompt);
```

### Description

Creates a reusable TTS session bound to a model context and initial prompt.

### Parameters

- `ctx`: Context handle.
- `prompt`: Initial prompt handle.

### Returns

TTS context handle on success; `NULL` on failure.

### Remarks

The created session keeps reusable runtime state tied to the specified model context and prompt, so repeated synthesis calls can avoid rebuilding the full session each time.

## cosyvoice_tts_context_free

### Syntax

```c
COSYVOICE_API void cosyvoice_tts_context_free(cosyvoice_tts_context_t ctx);
```

### Description

Destroys a TTS session context.

### Parameters

- `ctx`: TTS context handle.

## cosyvoice_tts_context_set_prompt

### Syntax

```c
COSYVOICE_API void cosyvoice_tts_context_set_prompt(cosyvoice_tts_context_t ctx, cosyvoice_prompt_t prompt);
```

### Description

Updates the prompt used by an existing TTS session.

### Parameters

- `ctx`: TTS context handle.
- `prompt`: New prompt handle.

### Remarks

Calling this API resets cached instruction text associated with the session.

## cosyvoice_tts_context_set_text_normalization_enabled

### Syntax

```c
COSYVOICE_API bool cosyvoice_tts_context_set_text_normalization_enabled(cosyvoice_tts_context_t ctx, bool enabled);
```

### Description

Enables or disables frontend text normalization for a TTS session.

### Parameters

- `ctx`: TTS context handle.
- `enabled`: `true` to enable text normalization; `false` to bypass normalization and tokenize raw input text directly.

### Returns

`true` on success, `false` if normalization is unavailable (for example when compiled without ICU).

### Remarks

Text normalization is enabled by default for newly created TTS contexts.

## cosyvoice_tts_context_get_text_normalization_enabled

### Syntax

```c
COSYVOICE_API bool cosyvoice_tts_context_get_text_normalization_enabled(cosyvoice_tts_context_t ctx);
```

### Description

Queries whether frontend text normalization is enabled for a TTS session.

### Parameters

- `ctx`: TTS context handle.

### Returns

`true` when text normalization is enabled; otherwise `false`.

## cosyvoice_tts_context_set_split_text_enabled

### Syntax

```c
COSYVOICE_API bool cosyvoice_tts_context_set_split_text_enabled(cosyvoice_tts_context_t ctx, bool enabled);
```

### Description

Enables or disables fragment splitting for a TTS session.

### Parameters

- `ctx`: TTS context handle.
- `enabled`: `true` to split text into fragments before synthesis; `false` to synthesize the full text in one pass.

### Returns

`true` on success.

### Remarks

Text splitting is enabled by default for newly created TTS contexts.

## cosyvoice_tts_context_get_split_text_enabled

### Syntax

```c
COSYVOICE_API bool cosyvoice_tts_context_get_split_text_enabled(cosyvoice_tts_context_t ctx);
```

### Description

Queries whether fragment splitting is enabled for a TTS session.

### Parameters

- `ctx`: TTS context handle.

### Returns

`true` when text splitting is enabled; otherwise `false`.

## cosyvoice_tts_context_set_fast_split_text_enabled

### Syntax

```c
COSYVOICE_API bool cosyvoice_tts_context_set_fast_split_text_enabled(cosyvoice_tts_context_t ctx, bool enabled);
```

### Description

Enables or disables fast token-based splitting for a TTS session.

### Parameters

- `ctx`: TTS context handle.
- `enabled`: `true` to enable fast split; `false` to use the slower text reassembly path.

### Returns

`true` on success.

### Remarks

Fast split is enabled by default for newly created TTS contexts.

## cosyvoice_tts_context_get_fast_split_text_enabled

### Syntax

```c
COSYVOICE_API bool cosyvoice_tts_context_get_fast_split_text_enabled(cosyvoice_tts_context_t ctx);
```

### Description

Queries whether fast token-based splitting is enabled for a TTS session.

### Parameters

- `ctx`: TTS context handle.

### Returns

`true` when fast split is enabled; otherwise `false`.

## cosyvoice_tts_context_set_fade_in_enabled

### Syntax

```c
COSYVOICE_API bool cosyvoice_tts_context_set_fade_in_enabled(cosyvoice_tts_context_t ctx, bool enabled);
```

### Description

Enables or disables the default output fade-in for a TTS session.

### Parameters

- `ctx`: TTS context handle.
- `enabled`: `true` to apply a 20 ms fade-in to generated output; `false` to return raw PCM without fade-in.

### Returns

`true` on success.

### Remarks

Fade-in is enabled by default for newly created TTS contexts.

## cosyvoice_tts_context_get_fade_in_enabled

### Syntax

```c
COSYVOICE_API bool cosyvoice_tts_context_get_fade_in_enabled(cosyvoice_tts_context_t ctx);
```

### Description

Queries whether output fade-in is enabled for a TTS session.

### Parameters

- `ctx`: TTS context handle.

### Returns

`true` when fade-in is enabled; otherwise `false`.

## cosyvoice_tts_context_get_flags

### Syntax

```c
COSYVOICE_API uint32_t cosyvoice_tts_context_get_flags(cosyvoice_tts_context_t ctx);
```

### Description

Gets the current TTS context flag bitmask.

### Parameters

- `ctx`: TTS context handle.

### Returns

A bitmask composed of `COSYVOICE_TTS_FLAG_*` values.

## cosyvoice_tts_context_set_flags

### Syntax

```c
COSYVOICE_API uint32_t cosyvoice_tts_context_set_flags(cosyvoice_tts_context_t ctx, uint32_t flags);
```

### Description

Sets the TTS context flag bitmask.

### Parameters

- `ctx`: TTS context handle.
- `flags`: Requested flag bitmask.

### Returns

The effective flags after masking unsupported bits.

## cosyvoice_tts_zero_shot

### Syntax

```c
COSYVOICE_API bool cosyvoice_tts_zero_shot(
    cosyvoice_tts_context_t        ctx,
    const char*                    text,
    float                          speed,
    cosyvoice_generated_speech_ptr result
);
```

### Description

Generates speech in zero-shot mode.

### Parameters

- `ctx`: TTS context handle.
- `text`: Input text.
- `speed`: Speech speed multiplier.
- `result`: Output waveform container.

### Returns

`true` on success; otherwise `false`.

### Remarks

Generates speech directly from text using the current session prompt.

## cosyvoice_tts_instruct

### Syntax

```c
COSYVOICE_API bool cosyvoice_tts_instruct(
    cosyvoice_tts_context_t        ctx,
    const char*                    text,
    const char*                    instruction,
    float                          speed,
    cosyvoice_generated_speech_ptr result
);
```

### Description

Generates speech in instruct mode using explicit instruction text.

### Parameters

- `ctx`: TTS context handle.
- `text`: Input text.
- `instruction`: Instruction text guiding style or behavior.
- `speed`: Speech speed multiplier.
- `result`: Output waveform container.

### Returns

`true` on success; otherwise `false`.

## cosyvoice_tts_cross_lingual

### Syntax

```c
COSYVOICE_API bool cosyvoice_tts_cross_lingual(
    cosyvoice_tts_context_t        ctx,
    const char*                    text,
    float                          speed,
    cosyvoice_generated_speech_ptr result
);
```

### Description

Generates speech in cross-lingual mode.

### Parameters

- `ctx`: TTS context handle.
- `text`: Input text.
- `speed`: Speech speed multiplier.
- `result`: Output waveform container.

### Returns

`true` on success; otherwise `false`.

## cosyvoice_tts_audio_callback_t

### Syntax

```c
typedef bool (*cosyvoice_tts_audio_callback_t)(const float* audio, uint32_t n_samples, void* user_data);
```

### Description

Callback invoked by the streaming TTS API for each generated audio chunk.

### Parameters

- `audio`: PCM samples in 32-bit floating point format, 1 channel.
- `n_samples`: Number of samples in this chunk.
- `user_data`: Opaque context passed when registering the callback.

### Returns

`true` to continue streaming, `false` to abort synthesis.

## cosyvoice_tts_zero_shot_stream

### Syntax

```c
COSYVOICE_API bool cosyvoice_tts_zero_shot_stream(
    cosyvoice_tts_context_t        ctx,
    const char*                    text,
    float                          speed,
    cosyvoice_tts_audio_callback_t callback,
    void*                          user_data
);
```

### Description

Generates speech with streaming output in zero-shot mode. Audio chunks are delivered incrementally via the callback.

### Parameters

- `ctx`: TTS context handle.
- `text`: Input text.
- `speed`: Speech speed multiplier.
- `callback`: Callback receiving each audio chunk.
- `user_data`: Opaque context passed to the callback.

### Returns

`true` on success; otherwise `false`.

## cosyvoice_tts_instruct_stream

### Syntax

```c
COSYVOICE_API bool cosyvoice_tts_instruct_stream(
    cosyvoice_tts_context_t        ctx,
    const char*                    text,
    const char*                    instruction,
    float                          speed,
    cosyvoice_tts_audio_callback_t callback,
    void*                          user_data
);
```

### Description

Generates speech with streaming output in instruct mode.

### Parameters

- `ctx`: TTS context handle.
- `text`: Input text.
- `instruction`: Instruction text guiding style or behavior.
- `speed`: Speech speed multiplier.
- `callback`: Callback receiving each audio chunk.
- `user_data`: Opaque context passed to the callback.

### Returns

`true` on success; otherwise `false`.

## cosyvoice_tts_cross_lingual_stream

### Syntax

```c
COSYVOICE_API bool cosyvoice_tts_cross_lingual_stream(
    cosyvoice_tts_context_t        ctx,
    const char*                    text,
    float                          speed,
    cosyvoice_tts_audio_callback_t callback,
    void*                          user_data
);
```

### Description

Generates speech with streaming output in cross-lingual mode.

### Parameters

- `ctx`: TTS context handle.
- `text`: Input text.
- `speed`: Speech speed multiplier.
- `callback`: Callback receiving each audio chunk.
- `user_data`: Opaque context passed to the callback.

### Returns

`true` on success; otherwise `false`.

## cosyvoice_save_wav

### Syntax

```c
COSYVOICE_API bool cosyvoice_save_wav(const char* filename, const float* data, uint32_t data_len, uint32_t sample_rate);
```

### Description

Writes floating-point PCM samples to a WAV file.

### Parameters

- `filename`: Output WAV path.
- `data`: Input PCM sample buffer.
- `data_len`: Number of samples.
- `sample_rate`: Sample rate in Hz.

### Returns

`true` on success; otherwise `false`.

### Remarks

Outputs mono 32-bit float WAV PCM data.

## cosyvoice_memory_usage_t

### Syntax

```c
typedef struct cosyvoice_memory_usage
{
    size_t parameters;
    size_t kv_cache;
    size_t token2wav;
    size_t buffers;
    size_t cpu_buffers;
    size_t offloaded_kv_cache;
    size_t random_noise;
} cosyvoice_memory_usage_t;
```

### Description

Reports memory usage components for a loaded context.

### Fields

- `parameters`: Memory for model parameters on main device.
- `kv_cache`: Memory used by KV cache on main device.
- `token2wav`: Memory used by token2wav intermediates on main device.
- `buffers`: Internal buffer memory on main device.
- `cpu_buffers`: Host-side buffer memory.
- `offloaded_kv_cache`: KV-cache memory offloaded to CPU (LLM and DiT caches combined).
- `random_noise`: CPU memory used by random-noise buffers.

## cosyvoice_get_memory_usage

### Syntax

```c
COSYVOICE_API void cosyvoice_get_memory_usage(cosyvoice_context_t ctx, cosyvoice_memory_usage_t* usage);
```

### Description

Retrieves a snapshot of current memory usage for the context.

### Parameters

- `ctx`: Context handle.
- `usage`: Output structure receiving usage values.

## cosyvoice_get_total_memory_usage

### Syntax

```c
COSYVOICE_API void cosyvoice_get_total_memory_usage(cosyvoice_context_t ctx, cosyvoice_memory_usage_t* usage);
```

### Description

Retrieves a snapshot of total memory usage across all workers in the context.

### Parameters

- `ctx`: Context handle.
- `usage`: Output structure receiving usage values.

## cosyvoice_empty_buffer_cache

### Syntax

```c
COSYVOICE_API void cosyvoice_empty_buffer_cache(cosyvoice_context_t ctx);
```

### Description

Releases reusable inference buffers cached inside the context.

### Parameters

- `ctx`: Context handle.

## cosyvoice_request_stop

### Syntax

```c
COSYVOICE_API void cosyvoice_request_stop(cosyvoice_context_t ctx);
```

### Description

Requests the current worker's job to stop and waits for cancellation. Cleans up internal context state before returning. Must be called from a separate thread — calling from a stream callback will deadlock.

### Parameters

- `ctx`: Context handle.

## cosyvoice_is_stop_requested

### Syntax

```c
COSYVOICE_API bool cosyvoice_is_stop_requested(cosyvoice_context_t ctx);
```

### Description

Checks if a stop was requested for the current worker. Returns immediately. Does NOT clear the stop flag.

### Parameters

- `ctx`: Context handle.

### Returns

`true` if a stop was requested; `false` otherwise.
