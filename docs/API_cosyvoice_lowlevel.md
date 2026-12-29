# cosyvoice-lowlevel.h API Reference

This page documents the primary public symbols declared in `include/cosyvoice-lowlevel.h`. Legacy context-parameter loading symbols moved to `cosyvoice-lowlevel-legacy.h` remain in the legacy sections below for migration reference.

## Deprecated / Legacy Low-Level API

The following low-level loading symbols are deprecated. They remain exported for source compatibility but are declared in `cosyvoice-lowlevel-legacy.h`:

- `COSYVOICE_CONTEXT_PARAMS_VERSION`, `COSYVOICE_CONTEXT_PARAMS_V2_VERSION`, `COSYVOICE_CONTEXT_PARAMS_V3_VERSION`, and `COSYVOICE_CONTEXT_PARAMS_V4_VERSION`
- `cosyvoice_load_from_file_ext`
- `cosyvoice_load_ext`

New code should use `cosyvoice_load_model_ext()` and `cosyvoice_load_model_from_memory()`.

## cosyvoice_tokenization_result_t

### Syntax

```c
typedef struct cosyvoice_tokenization_result* cosyvoice_tokenization_result_t;
```

### Description

Opaque handle to a tokenization-result container.

## cosyvoice_tokenizer_context_t

### Syntax

```c
typedef struct cosyvoice_tokenizer_context*   cosyvoice_tokenizer_context_t;
```

### Description

Opaque handle to a tokenizer context.

## cosyvoice_inference_mode_t

### Syntax

```c
typedef enum cosyvoice_inference_mode
{
    COSYVOICE_INFERENCE_MODE_NULL = -1,
    COSYVOICE_INFERENCE_MODE_ZERO_SHOT,
    COSYVOICE_INFERENCE_MODE_INSTRUCT,
    COSYVOICE_INFERENCE_MODE_CROSS_LINGUAL,
    COSYVOICE_INFERENCE_MODE_COUNT
} cosyvoice_inference_mode_t;
```

### Description

Prompt-update mode used by low-level prompt APIs.

### Values

- `COSYVOICE_INFERENCE_MODE_NULL`: No update; useful when duplicating prompts.
- `COSYVOICE_INFERENCE_MODE_ZERO_SHOT`: Zero-shot generation.
- `COSYVOICE_INFERENCE_MODE_INSTRUCT`: Instruction-following generation.
- `COSYVOICE_INFERENCE_MODE_CROSS_LINGUAL`: Cross-lingual generation that ignores prompt instruction text.
- `COSYVOICE_INFERENCE_MODE_COUNT`: Sentinel value.

## cosyvoice_noise_callback_stage_t

### Syntax

```c
typedef enum cosyvoice_noise_callback_stage
{
    COSYVOICE_NOISE_CALLBACK_STAGE_BEFORE_FLOW,
    COSYVOICE_NOISE_CALLBACK_STAGE_AFTER_FLOW,
    COSYVOICE_NOISE_CALLBACK_STAGE_BEFORE_HIFT,
    COSYVOICE_NOISE_CALLBACK_STAGE_AFTER_HIFT
} cosyvoice_noise_callback_stage_t;
```

### Description

Indicates which Flow/HiFT stage triggered the noise callback.

### Values

- `COSYVOICE_NOISE_CALLBACK_STAGE_BEFORE_FLOW`: Called before Flow; callback must provide noise buffer.
- `COSYVOICE_NOISE_CALLBACK_STAGE_AFTER_FLOW`: Called after Flow; return value ignored.
- `COSYVOICE_NOISE_CALLBACK_STAGE_BEFORE_HIFT`: Called before HiFT; callback must provide noise buffer.
- `COSYVOICE_NOISE_CALLBACK_STAGE_AFTER_HIFT`: Called after HiFT; return value ignored.

## cosyvoice_noise_callback_t

### Syntax

```c
typedef float* (*cosyvoice_noise_callback_t)(
    cosyvoice_noise_callback_stage_t stage,
    uint32_t                         length,
    float*                           noise,
    void*                            ctx
);
```

### Description

Callback for observing or overriding random-noise buffers.

### Parameters

- `stage`: Callback stage.
- `length`: Required number of float samples.
- `noise`: Null for `BEFORE_*`; previous buffer for `AFTER_*`.
- `ctx`: User context.

### Returns

Buffer to use for `BEFORE_*` calls; ignored for `AFTER_*` calls.

## cosyvoice_sched_eval_callback_t

### Syntax

```c
typedef bool (*cosyvoice_sched_eval_callback_t)(
    struct ggml_tensor* t,
    bool                ask,
    void*               ctx
);
```

### Description

Callback invoked by the backend scheduler around tensor evaluation. It observes the node graph and can request the intermediate results of selected nodes.

### Parameters

- `t`: Graph node about to be evaluated (`ask == true`) or just evaluated (`ask == false`).
- `ask`: When true, return whether the result of `t` is needed. When false, `t` has just been evaluated and its data is readable.
- `ctx`: User context registered with `cosyvoice_set_sched_eval_callback`.

### Returns

- `ask == true`: whether the scheduler should evaluate `t`, synchronize, and invoke the callback again with `ask == false`.
- `ask == false`: whether evaluation should continue. Return `false` to abort the remaining nodes of the current graph.

### Remarks

- When `ask` is true the tensor data is not available yet; only inspect the node.
- Requesting nodes forces node-by-node graph evaluation and reduces inference throughput. Request only what is needed.

## cosyvoice_log_callback_default

### Syntax

```c
COSYVOICE_API void cosyvoice_log_callback_default(enum ggml_log_level level, const char* text, void* user_data);
```

### Description

Default GGML log callback used by runtime.

### Parameters

- `level`: GGML log level.
- `text`: Log message.
- `user_data`: Caller-provided context.

### Returns

No return value.

## cosyvoice_load_model_ext

### Syntax

```c
COSYVOICE_API cosyvoice_context_t cosyvoice_load_model_ext(
    const char*                       filename,
    const cosyvoice_model_params_t*   params,
    size_t                            params_size,
    ggml_backend_t                    backend,
    uint32_t                          n_threads
);
```

### Description

Loads a model context from a GGUF file with explicit backend and threading parameters using flat model parameters.

### Parameters

- `filename`: Model path.
- `params`: Model parameters. `NULL` uses defaults.
- `params_size`: Size of the struct `params` points to, in bytes. Pass `sizeof(cosyvoice_model_params_t)`; ignored when `params` is `NULL`.
- `backend`: Optional backend handle. If non-null, ownership is transferred to the library; on failure the loader frees it.
- `n_threads`: CPU thread count; set `0` to use hardware concurrency when available.

### Returns

Context handle on success; `NULL` on failure.

### Remarks

Requires prior runtime initialization via `cosyvoice_init_runtime()` or a legacy `cosyvoice_init_backend*()` alias. If the runtime is not initialized, logs an error, frees `backend` if non-null, and returns `NULL`.

## cosyvoice_load_model_from_memory

### Syntax

```c
COSYVOICE_API cosyvoice_context_t cosyvoice_load_model_from_memory(
    const void*                       data,
    size_t                            size,
    bool                              zero_copy,
    const cosyvoice_model_params_t*   params,
    size_t                            params_size,
    ggml_backend_t                    backend,
    uint32_t                          n_threads
);
```

### Description

Loads a model context from an in-memory GGUF buffer using flat model parameters.

### Parameters

- `data`: Pointer to the model GGUF data in memory.
- `size`: Size of the model data in bytes.
- `zero_copy`: When true, use the buffer in place instead of copying the weights (see Remarks).
- `params`: Model parameters. `NULL` uses defaults.
- `params_size`: Size of the struct `params` points to, in bytes. Pass `sizeof(cosyvoice_model_params_t)`; ignored when `params` is `NULL`.
- `backend`: Optional backend handle. If non-null, ownership is transferred to the library; on failure the loader frees it.
- `n_threads`: CPU thread count; set `0` to use hardware concurrency when available.

### Returns

Context handle on success; `NULL` on failure.

### Remarks

Requires prior runtime initialization via `cosyvoice_init_runtime()` or a legacy `cosyvoice_init_backend*()` alias. If the runtime is not initialized, logs an error, frees `backend` if non-null, and returns `NULL`.

With `zero_copy == false`, the data buffer is no longer needed after loading and can be freed by the caller.

With `zero_copy == true`, a CPU backend that supports `buffer_from_host_ptr` points the weight tensors into `data` instead of copying them, so the buffer must stay valid and unchanged until the context is freed (including contexts created by `cosyvoice_duplicate_context()`). The buffer does not need to be aligned; the loader aligns the weight view internally and leaves at most 31 leading bytes unused (weight tensors are 32-byte aligned on the CPU backend). Other backends, and runs with `COSYVOICE_NO_MMAP_ZEROCOPY` set, fall back to copying and keep the non-zero-copy lifetime rule. Weight fusion is disabled for in-place loads because the fused matrices must be built in new tensors.

## cosyvoice_load_from_file_ext

> **Deprecated:** Legacy low-level loading API declared in `cosyvoice-lowlevel-legacy.h`. Use `cosyvoice_load_model_ext()`.

### Syntax

```c
COSYVOICE_API cosyvoice_context_t cosyvoice_load_from_file_ext(
    const char*                       filename,
    const cosyvoice_context_params_t* params,
    ggml_backend_t                    backend,
    uint32_t                          n_threads,
    uint32_t                          params_version
);
```

### Description

Legacy context-parameter loading API declared in `cosyvoice-lowlevel-legacy.h`.

Loads model context with explicit backend and threading parameters.

### Parameters

- `filename`: Model path.
- `params`: Context parameters. When `params_version` selects an extended layout, pass a pointer to the embedded `base_params` member (it is the first member, so the struct address works too).
- `backend`: Optional backend handle. If non-null, ownership is transferred to the library; on failure the loader frees it.
- `n_threads`: CPU thread count; set `0` to use hardware concurrency when available.
- `params_version`: Context-parameters version. `COSYVOICE_CONTEXT_PARAMS_VERSION` (`0`) — `cosyvoice_context_params_t`; `COSYVOICE_CONTEXT_PARAMS_V2_VERSION` (`1`) — `cosyvoice_context_params_v2_t`; `COSYVOICE_CONTEXT_PARAMS_V3_VERSION` (`2`) — `cosyvoice_context_params_v3_t`; `COSYVOICE_CONTEXT_PARAMS_V4_VERSION` (`3`) — `cosyvoice_context_params_v4_t`.

### Returns

Context handle on success; `NULL` on failure.

### Remarks

- If the runtime is not initialized, automatically initializes it with `cosyvoice_init_runtime(NULL, 0)` (default backend path and `COSYVOICE_MEMORY_POOL_BYTES`); if that fails, logs an error, frees `backend` if non-null, and returns `NULL`. An existing `cosyvoice_init_runtime()` / `cosyvoice_init_backend*()` state is reused.
- This API is available in both shared and static GGML builds.
- `backend == NULL` means auto-select backend.
- If `backend != NULL`, ownership is transferred to the library: the created context releases it in `cosyvoice_free()`, or the loader frees it before returning `NULL` on failure.
- In C++, a template overload of this function (4 arguments, no `params_version`) deduces the version from the static type of `params` — it accepts `cosyvoice_context_params_t`, `..._v2_t`, `..._v3_t`, `..._v4_t`, and the flat C++ variants `..._v2_cpp` / `..._v3_cpp` / `..._v4_cpp`.

## cosyvoice_load_ext

> **Deprecated:** Legacy low-level loading API declared in `cosyvoice-lowlevel-legacy.h`. Use `cosyvoice_load_model_from_memory()`.

### Syntax

```c
COSYVOICE_API cosyvoice_context_t cosyvoice_load_ext(
    const void*                       data,
    size_t                            size,
    const cosyvoice_context_params_t* params,
    ggml_backend_t                    backend,
    uint32_t                          n_threads,
    uint32_t                          params_version
);
```

### Description

Legacy context-parameter loading API declared in `cosyvoice-lowlevel-legacy.h`.

Loads a model context from a memory buffer with explicit backend, threading, and context parameters.

### Parameters

- `data`: Pointer to the model GGUF data in memory.
- `size`: Size of the model data in bytes.
- `params`: Context parameters.
- `backend`: Optional backend handle. If non-null, ownership is transferred to the library; on failure the loader frees it.
- `n_threads`: CPU thread count; set `0` to use hardware concurrency when available.
- `params_version`: Context parameters version. `COSYVOICE_CONTEXT_PARAMS_VERSION` (`0`) for `cosyvoice_context_params_t`, `COSYVOICE_CONTEXT_PARAMS_V2_VERSION` (`1`) for `cosyvoice_context_params_v2_t`, `COSYVOICE_CONTEXT_PARAMS_V3_VERSION` (`2`) for `cosyvoice_context_params_v3_t`, `COSYVOICE_CONTEXT_PARAMS_V4_VERSION` (`3`) for `cosyvoice_context_params_v4_t` (pass the embedded base pointer).

### Returns

Context handle on success; `NULL` on failure.

### Remarks

- If the runtime is not initialized, automatically initializes it with `cosyvoice_init_runtime(NULL, 0)` (default backend path and `COSYVOICE_MEMORY_POOL_BYTES`); if that fails, logs an error, frees `backend` if non-null, and returns `NULL`. An existing `cosyvoice_init_runtime()` / `cosyvoice_init_backend*()` state is reused.
- `backend == NULL` selects the default backend.
- If `backend != NULL`, backend ownership is transferred to the library: the created context releases it in `cosyvoice_free()`, or the loader frees it before returning `NULL` on failure.
- After loading, the data buffer is no longer needed and can be freed by the caller.
- When `n_threads` is `0`, the library uses hardware concurrency divided by the number of workers.

## cosyvoice_get_last_status

### Syntax

```c
COSYVOICE_API enum ggml_status cosyvoice_get_last_status(cosyvoice_context_t ctx);
```

### Description

Gets status code from the most recent backend operation.

### Parameters

- `ctx`: Context handle.

### Returns

`enum ggml_status` value.

## cosyvoice_set_sched_eval_callback

### Syntax

```c
COSYVOICE_API void cosyvoice_set_sched_eval_callback(cosyvoice_context_t ctx, cosyvoice_sched_eval_callback_t callback, void* callback_ctx);
```

### Description

Registers a scheduler evaluation callback for the active worker. Select the worker with `cosyvoice_set_worker_no()` before calling; each worker keeps its own callback and user context.

### Parameters

- `ctx`: Context handle.
- `callback`: Callback function, or `NULL` to remove the registered callback.
- `callback_ctx`: User context passed to the callback.

### Returns

No return value.

### Remarks

- The callback runs on the active worker's inference thread; do not register or remove it while inference is in flight on that worker.
- The callback is stored per worker; registering it on one worker does not affect the others.
- The callback persists across `cosyvoice_empty_buffer_cache()` on that worker.

## cosyvoice_set_stage_callback

### Syntax

```c
typedef enum cosyvoice_stage_t
{
    COSYVOICE_STAGE_LLM_BEGIN,
    COSYVOICE_STAGE_LLM_TOKEN,
    COSYVOICE_STAGE_LLM_END,
    COSYVOICE_STAGE_TOKEN2WAV_BEGIN,
    COSYVOICE_STAGE_FLOW_STEP,
    COSYVOICE_STAGE_HIFT_BEGIN,
    COSYVOICE_STAGE_TOKEN2WAV_END,
} cosyvoice_stage_t;

typedef bool (*cosyvoice_stage_callback_t)(cosyvoice_stage_t stage, int32_t value, uint32_t worker_no, void* user_data);

COSYVOICE_API void cosyvoice_set_stage_callback(cosyvoice_context_t ctx, cosyvoice_stage_callback_t callback, void* user_data);
```

### Description

Registers a pipeline stage callback at context level, shared by all workers. The inference entry points invoke it at stage boundaries.

### Parameters

- `ctx`: Context handle.
- `callback`: Callback function, or `NULL` to remove the registered callback.
- `user_data`: User context passed to the callback.

### Returns

No return value.

### Remarks

- Events and `value`: `LLM_BEGIN` (0), `LLM_TOKEN` (number of vocoder-emitted tokens so far), `LLM_END` (number of vocoder-emitted tokens), `TOKEN2WAV_BEGIN` (0), `FLOW_STEP` (0-based diffusion step index), `HIFT_BEGIN` (0), `TOKEN2WAV_END` (0). `worker_no` identifies the worker whose pipeline reported the event.
- Returning `false` cancels the call for `LLM_BEGIN`, `LLM_END`, `TOKEN2WAV_BEGIN`, `TOKEN2WAV_END` and `HIFT_BEGIN`; stops LLM generation and continues with `token2wav` for `LLM_TOKEN`; skips the step for `FLOW_STEP` in non-streaming mode (streaming cancels the call). The first flow step is fused with the flow encoder and cannot be skipped.
- The callback runs on the inference thread while the worker is in use. Do not call context APIs that wait for the worker from the callback; read-only getters are safe.
- `cosyvoice_llm_full_forward` does not fire stage callbacks.

## cosyvoice_get_word_token_embed_weight

### Syntax

```c
COSYVOICE_API const ggml_tensor* cosyvoice_get_word_token_embed_weight(cosyvoice_context_t ctx);
```

### Description

Returns word-token embedding tensor.

### Parameters

- `ctx`: Context handle.

### Returns

Read-only tensor pointer.

## cosyvoice_get_speech_token_embed_weight

### Syntax

```c
COSYVOICE_API const ggml_tensor* cosyvoice_get_speech_token_embed_weight(cosyvoice_context_t ctx);
```

### Description

Returns speech-token embedding tensor.

### Parameters

- `ctx`: Context handle.

### Returns

Read-only tensor pointer.

## cosyvoice_llm_prefill

### Syntax

```c
COSYVOICE_API bool cosyvoice_llm_prefill(
    cosyvoice_context_t ctx,
    enum ggml_type      type,
    const void*         data,
    uint32_t            n_tokens
);
```

### Description

Prefills LLM with a sequence of token embeddings.

### Parameters

- `ctx`: Context handle.
- `type`: Input element type.
- `data`: Embedding buffer.
- `n_tokens`: Token count.

### Returns

`true` on success; otherwise `false`.

### Remarks

Does not compute next-token logits.

## cosyvoice_llm_decode

### Syntax

```c
COSYVOICE_API bool cosyvoice_llm_decode(
    cosyvoice_context_t ctx,
    enum ggml_type      type,
    const void*         data
);
```

### Description

Runs one decode step and updates internal logits.

### Parameters

- `ctx`: Context handle.
- `type`: Input element type.
- `data`: Embedding vector.

### Returns

`true` on success; otherwise `false`.

### Remarks

This function only advances decode state. Call `cosyvoice_llm_prepare_probs()` before `cosyvoice_llm_sample_token()`.

## cosyvoice_llm_prefill_logits

### Syntax

```c
COSYVOICE_API bool cosyvoice_llm_prefill_logits(
    cosyvoice_context_t ctx,
    enum ggml_type      type,
    const void*         data,
    uint32_t            n_tokens
);
```

### Description

Prefills the LLM with a sequence of token embeddings and computes the logits of the next token in the same graph computation.

### Parameters

- `ctx`: Context handle.
- `type`: Input element type.
- `data`: Embedding buffer.
- `n_tokens`: Token count.

### Returns

`true` on success; otherwise `false`.

### Remarks

Unlike `cosyvoice_llm_prefill()` followed by `cosyvoice_llm_decode()`, the attention output is evaluated for the final prefill position only, so the next-token distribution is available without an extra decode pass. Call `cosyvoice_llm_prepare_probs()` before `cosyvoice_llm_sample_token()`.

## cosyvoice_llm_prepare_probs

### Syntax

```c
COSYVOICE_API void cosyvoice_llm_prepare_probs(cosyvoice_context_t ctx, bool allow_stop_tokens);
```

### Description

Prepares sampling probabilities from the latest decode output.

### Parameters

- `ctx`: Context handle.
- `allow_stop_tokens`: If `false`, stop tokens are masked to zero probability.

### Returns

No return value.

### Remarks

Call this after each successful `cosyvoice_llm_decode()` and before `cosyvoice_llm_sample_token()`.

## cosyvoice_llm_get_kv_cache_len

### Syntax

```c
COSYVOICE_API uint32_t cosyvoice_llm_get_kv_cache_len(cosyvoice_context_t ctx);
```

### Description

Gets current KV-cache token length.

### Parameters

- `ctx`: Context handle.

### Returns

Current KV length.

## cosyvoice_llm_set_kv_cache_len

### Syntax

```c
COSYVOICE_API bool cosyvoice_llm_set_kv_cache_len(cosyvoice_context_t ctx, uint32_t len);
```

### Description

Trims current KV-cache length.

### Parameters

- `ctx`: Context handle.
- `len`: Target length.

### Returns

`true` on success; otherwise `false`.

### Remarks

`len` must be less than or equal to the current length.

## cosyvoice_llm_offload_kv_cache

### Syntax

```c
COSYVOICE_API void cosyvoice_llm_offload_kv_cache(cosyvoice_context_t ctx);
```

### Description

Offloads the LLM KV cache from device memory to CPU memory.

### Parameters

- `ctx`: Context handle.

## cosyvoice_llm_load_kv_cache

### Syntax

```c
COSYVOICE_API void cosyvoice_llm_load_kv_cache(cosyvoice_context_t ctx);
```

### Description

Loads the LLM KV cache from CPU memory back to the backend device.

### Parameters

- `ctx`: Context handle.

## cosyvoice_llm_sample_token

### Syntax

```c
COSYVOICE_API int cosyvoice_llm_sample_token(cosyvoice_context_t ctx);
```

### Description

Samples next token from current logits.

### Parameters

- `ctx`: Context handle.

### Returns

Sampled token id.

## cosyvoice_llm_is_stop_token

### Syntax

```c
COSYVOICE_API bool cosyvoice_llm_is_stop_token(cosyvoice_context_t ctx, int token_id);
```

### Description

Checks whether token id is a stop token.

### Parameters

- `ctx`: Context handle.
- `token_id`: Token id.

### Returns

`true` if stop token; otherwise `false`.

## cosyvoice_llm_accept_token

### Syntax

```c
COSYVOICE_API void cosyvoice_llm_accept_token(cosyvoice_context_t ctx, int token_id);
```

### Description

Appends a token to the full LLM history and to the vocoder-emitted buffer, applying the model's consecutive-silent-token filter (CosyVoice3 keeps at most 5 consecutive silent tokens).

### Parameters

- `ctx`: Context handle.
- `token_id`: Token id.

### Returns

No return value.

## cosyvoice_llm_clear_accepted_tokens

### Syntax

```c
COSYVOICE_API void cosyvoice_llm_clear_accepted_tokens(cosyvoice_context_t ctx);
```

### Description

Clears the full LLM history and the vocoder-emitted buffer, and resets the silence filter.

### Parameters

- `ctx`: Context handle.

### Returns

No return value.

## cosyvoice_llm_get_n_accepted_tokens

### Syntax

```c
COSYVOICE_API uint32_t cosyvoice_llm_get_n_accepted_tokens(cosyvoice_context_t ctx);
```

### Description

Gets the length of the full LLM history, including any silent tokens the vocoder filter drops. Use `cosyvoice_llm_get_n_emitted_tokens` for the count actually fed to token2wav.

### Parameters

- `ctx`: Context handle.

### Returns

Full-history token count.

## cosyvoice_llm_get_accepted_tokens

### Syntax

```c
COSYVOICE_API const int* cosyvoice_llm_get_accepted_tokens(cosyvoice_context_t ctx);
```

### Description

Gets a pointer to the full LLM history buffer. Pass `cosyvoice_llm_get_emitted_tokens` to `cosyvoice_token2wav` when synthesizing audio.

### Parameters

- `ctx`: Context handle.

### Returns

Read-only pointer to the raw token id array.

## cosyvoice_llm_get_n_emitted_tokens

### Syntax

```c
COSYVOICE_API uint32_t cosyvoice_llm_get_n_emitted_tokens(cosyvoice_context_t ctx);
```

### Description

Gets the number of vocoder-emitted tokens: the full history with runs of more than 5 consecutive silent tokens trimmed by the model's filter. This is the buffer `cosyvoice_token2wav` expects.

### Parameters

- `ctx`: Context handle.

### Returns

Emitted-token count.

## cosyvoice_llm_get_emitted_tokens

### Syntax

```c
COSYVOICE_API const int* cosyvoice_llm_get_emitted_tokens(cosyvoice_context_t ctx);
```

### Description

Gets a pointer to the vocoder-emitted buffer maintained by `cosyvoice_llm_accept_token`. The pointer is invalidated by `cosyvoice_llm_clear_accepted_tokens` and by subsequent `cosyvoice_llm_accept_token` calls that reallocate the buffer.

### Parameters

- `ctx`: Context handle.

### Returns

Read-only pointer to the filtered token id array.

## cosyvoice_llm_full_forward

### Syntax

```c
COSYVOICE_API bool cosyvoice_llm_full_forward(
    cosyvoice_context_t ctx,
    enum ggml_type      type,
    const void*         data,
    uint32_t            n_tokens,
    float*              logits,
    uint64_t            logits_capacity,
    uint32_t*           n_vocab
);
```

### Description

Runs a full LLM forward pass over the given embedding rows without sampling. Every layer is evaluated on every row, including the final layer, and the output projection is computed.

### Parameters

- `ctx`: Context handle.
- `type`: Type of the embedding rows in `data` (for example F32, or the speech-token embedding table's quantized type).
- `data`: `n_tokens` embedding rows; the row length is the speech-token embedding width.
- `n_tokens`: Number of rows. Must not exceed the context batch size (`cosyvoice_model_params_t::n_batch`).
- `logits`: Optional output buffer for the teacher-forced logits in `[n_tokens][n_vocab]` row-major order.
- `logits_capacity`: Capacity of `logits` in floats. Must be at least `n_tokens * n_vocab` when `logits` is non-`NULL`.
- `n_vocab`: Receives the number of logits per token.

### Returns

`true` on success.

### Remarks

- The rows are processed on top of the active worker's current LLM KV-cache contents; truncate the cache first with `cosyvoice_llm_set_kv_cache_len` to replay a suffix of a longer sequence, and call again with the next slice for batches larger than `n_batch`.
- Pipeline stage callbacks are not fired by this function.
- All layers run on every row, so tensors that normally only appear in single-token decode steps (the final layer's attention/FFN and the output head) receive statistics too. The function is also usable as a warmup pass on an empty cache.

## cosyvoice_llm_job

### Syntax

```c
COSYVOICE_API bool cosyvoice_llm_job(
    cosyvoice_context_t ctx,
    const int*          text,
    uint32_t            text_len,
    cosyvoice_prompt_t  prompt
);
```

### Description

Runs low-level LLM generation for tokenized text and prompt.

### Parameters

- `ctx`: Context handle.
- `text`: Text token ids.
- `text_len`: Number of tokens in `text`.
- `prompt`: Prompt handle.

### Returns

`true` on success; otherwise `false`.

## cosyvoice_llm_job_ext

### Syntax

```c
COSYVOICE_API bool cosyvoice_llm_job_ext(
    cosyvoice_context_t ctx,
    const int*          text,
    uint32_t            text_len,
    cosyvoice_prompt_t  prompt,
    uint32_t            max_new_tokens,
    bool*               final
);
```

### Description

Runs low-level LLM generation with additional options.

### Parameters

- `ctx`: Context handle.
- `text`: Text token ids.
- `text_len`: Number of tokens in `text`.
- `prompt`: Prompt handle.
- `max_new_tokens`: Maximum number of new tokens to generate. If 0, no new tokens are generated.
- `final`: Output parameter, `true` when generation is complete: a stop token was sampled, the stage callback returned false, or the `max_token_text_ratio` cap was reached (truncation). `false` when a subsequent call can generate more tokens.

### Returns

`true` on success; otherwise `false`.

## cosyvoice_token2wav

### Syntax

```c
COSYVOICE_API bool cosyvoice_token2wav(
    cosyvoice_context_t            ctx,
    const int*                     token_ids,
    uint32_t                       n_tokens,
    float                          speed,
    cosyvoice_prompt_t             prompt,
    cosyvoice_generated_speech_ptr generated_speech
);
```

### Description

Converts speech tokens to waveform.

### Parameters

- `ctx`: Context handle.
- `token_ids`: Speech token ids — typically the vocoder-emitted buffer from `cosyvoice_llm_get_emitted_tokens`, not the raw LLM history.
- `n_tokens`: Number of speech tokens.
- `speed`: Speech speed multiplier.
- `prompt`: Prompt handle.
- `generated_speech`: Output waveform container.

### Returns

`true` on success; otherwise `false`.

## cosyvoice_token2wav_ext

### Syntax

```c
COSYVOICE_API bool cosyvoice_token2wav_ext(
    cosyvoice_context_t            ctx,
    const int*                     token_ids,
    uint32_t                       n_tokens,
    float                          speed,
    cosyvoice_prompt_t             prompt,
    bool                           streaming,
    bool                           finalize,
    cosyvoice_generated_speech_ptr result
);
```

### Description

Converts speech tokens to waveform with additional options.

### Parameters

- `ctx`: Context handle.
- `token_ids`: Speech token ids — typically the vocoder-emitted buffer from `cosyvoice_llm_get_emitted_tokens`, not the raw LLM history.
- `n_tokens`: Number of speech tokens.
- `speed`: Speech speed multiplier.
- `prompt`: Prompt handle.
- `streaming`: If true, convert incrementally (partial chunks).
- `finalize`: If true, flush and finalize the output.
- `result`: Output waveform container.

### Returns

`true` on success; otherwise `false`.

## cosyvoice_tts

### Syntax

```c
COSYVOICE_API bool cosyvoice_tts(
    cosyvoice_context_t            ctx,
    const int*                     text,
    uint32_t                       text_len,
    float                          speed,
    cosyvoice_prompt_t             prompt,
    cosyvoice_generated_speech_ptr result
);
```

### Description

Runs full low-level text-to-speech pipeline.

### Parameters

- `ctx`: Context handle.
- `text`: Text token ids.
- `text_len`: Number of text tokens.
- `speed`: Speech speed multiplier.
- `prompt`: Prompt handle.
- `result`: Output waveform container.

### Returns

`true` on success; otherwise `false`.

### Remarks

Runs LLM generation and waveform conversion as a single convenience pipeline.

## cosyvoice_tts_stream

### Syntax

```c
COSYVOICE_API bool cosyvoice_tts_stream(
    cosyvoice_context_t            ctx,
    const int*                     text,
    uint32_t                       text_len,
    float                          speed,
    cosyvoice_prompt_t             prompt,
    cosyvoice_tts_audio_callback_t callback,
    void*                          user_data
);
```

### Description

Runs full low-level text-to-speech pipeline with streaming output. Audio chunks are delivered incrementally via the callback.

### Parameters

- `ctx`: Context handle.
- `text`: Text token ids.
- `text_len`: Number of text tokens.
- `speed`: Speech speed multiplier.
- `prompt`: Prompt handle.
- `callback`: Callback receiving each audio chunk.
- `user_data`: Opaque context passed to the callback.

### Returns

`true` on success; otherwise `false`.

## cosyvoice_get_tokenizer

### Syntax

```c
COSYVOICE_API cosyvoice_tokenizer_context_t cosyvoice_get_tokenizer(cosyvoice_context_t ctx);
```

### Description

Borrows tokenizer owned by model context.

### Parameters

- `ctx`: Context handle.

### Returns

Tokenizer handle owned by context.

### Remarks

This handle is borrowed from the model context.

## cosyvoice_tokenizer_load_from_file

### Syntax

```c
COSYVOICE_API cosyvoice_tokenizer_context_t cosyvoice_tokenizer_load_from_file(const char* filename);
```

### Description

Loads standalone tokenizer from file.

### Parameters

- `filename`: Model/tokenizer file path.

### Returns

Tokenizer handle on success; `NULL` on failure.

## cosyvoice_tokenizer_load

### Syntax

```c
COSYVOICE_API cosyvoice_tokenizer_context_t cosyvoice_tokenizer_load(const void* data, size_t size);
```

### Description

Loads standalone tokenizer from a memory buffer.

### Parameters

- `data`: Pointer to model GGUF data in memory.
- `size`: Size of the data buffer in bytes.

### Returns

Tokenizer handle on success; `NULL` on failure.

### Remarks

- The data buffer can be freed after loading.

## cosyvoice_tokenizer_free

### Syntax

```c
COSYVOICE_API void cosyvoice_tokenizer_free(cosyvoice_tokenizer_context_t ctx);
```

### Description

Frees standalone tokenizer context.

### Parameters

- `ctx`: Tokenizer handle.

### Returns

No return value.

### Remarks

Use this only for standalone tokenizers created by `cosyvoice_tokenizer_load_from_file` or `cosyvoice_tokenizer_load`.

## cosyvoice_tokenization_result_create

### Syntax

```c
COSYVOICE_API cosyvoice_tokenization_result_t cosyvoice_tokenization_result_create();
```

### Description

Creates empty tokenization-result container.

### Returns

Result handle on success; `NULL` on failure.

## cosyvoice_tokenization_result_free

### Syntax

```c
COSYVOICE_API void cosyvoice_tokenization_result_free(cosyvoice_tokenization_result_t result);
```

### Description

Frees tokenization-result container.

### Parameters

- `result`: Result handle.

### Returns

No return value.

## cosyvoice_tokenization_result_get_tokens

### Syntax

```c
COSYVOICE_API int* cosyvoice_tokenization_result_get_tokens(cosyvoice_tokenization_result_t result);
```

### Description

Gets mutable token buffer.

### Parameters

- `result`: Result handle.

### Returns

Pointer to token id array.

## cosyvoice_tokenization_result_get_n_tokens

### Syntax

```c
COSYVOICE_API uint32_t cosyvoice_tokenization_result_get_n_tokens(cosyvoice_tokenization_result_t result);
```

### Description

Gets number of tokens in a tokenization result.

### Parameters

- `result`: Result handle.

### Returns

Token count.

## cosyvoice_tokenize

### Syntax

```c
COSYVOICE_API uint32_t cosyvoice_tokenize(
    cosyvoice_tokenizer_context_t   ctx,
    const char*                     text,
    cosyvoice_tokenization_result_t result,
    bool                            parse_special
);
```

### Description

Tokenizes null-terminated UTF-8 string.

### Parameters

- `ctx`: Tokenizer handle.
- `text`: Input UTF-8 string.
- `result`: Output result container.
- `parse_special`: Whether to parse special tokens.

### Returns

Number of tokens written.

## cosyvoice_tokenize_ext

### Syntax

```c
COSYVOICE_API uint32_t cosyvoice_tokenize_ext(
    cosyvoice_tokenizer_context_t   ctx,
    const char*                     text,
    uint32_t                        text_len,
    cosyvoice_tokenization_result_t result,
    bool                            parse_special
);
```

### Description

Tokenizes UTF-8 text with explicit byte length.

### Parameters

- `ctx`: Tokenizer handle.
- `text`: Input UTF-8 data.
- `text_len`: Byte length of `text`.
- `result`: Output result container.
- `parse_special`: Whether to parse special tokens.

### Returns

Number of tokens written.

## cosyvoice_set_noise_callback

### Syntax

```c
COSYVOICE_API void cosyvoice_set_noise_callback(cosyvoice_context_t ctx, cosyvoice_noise_callback_t callback, void* callback_ctx);
```

### Description

Registers callback for noise-buffer observation/override.

### Parameters

- `ctx`: Context handle.
- `callback`: Callback function.
- `callback_ctx`: Callback context pointer.

### Returns

No return value.

## cosyvoice_get_noise_callback

### Syntax

```c
COSYVOICE_API void cosyvoice_get_noise_callback(cosyvoice_context_t ctx, cosyvoice_noise_callback_t* callback, void** callback_ctx);
```

### Description

Gets currently registered noise callback and context.

### Parameters

- `ctx`: Context handle.
- `callback`: Output callback pointer.
- `callback_ctx`: Output context pointer.

### Returns

No return value.

## cosyvoice_get_chunk_tokens

### Syntax

```c
COSYVOICE_API uint32_t cosyvoice_get_chunk_tokens(cosyvoice_context_t ctx);
```

### Description

Gets the number of tokens processed in each chunk during streaming inference.

### Parameters

- `ctx`: Context handle.

### Returns

Current chunk token count.

## cosyvoice_get_hift_rand_ini_len

### Syntax

```c
COSYVOICE_API uint32_t cosyvoice_get_hift_rand_ini_len(cosyvoice_context_t ctx);
```

### Description

Gets required length of HiFT initialization noise buffer.

### Parameters

- `ctx`: Context handle.

### Returns

Required sample count.

## cosyvoice_set_chunk_tokens

### Syntax

```c
COSYVOICE_API void cosyvoice_set_chunk_tokens(cosyvoice_context_t ctx, uint32_t n_tokens);
```

### Description

Sets the number of tokens processed in each chunk during streaming inference.

### Parameters

- `ctx`: Context handle.
- `n_tokens`: Number of tokens per chunk. Smaller values reduce first-chunk latency but increase overhead; larger values reduce RTF but increase first-chunk latency.

## cosyvoice_set_hift_rand_ini

### Syntax

```c
COSYVOICE_API void cosyvoice_set_hift_rand_ini(cosyvoice_context_t ctx, const float* data);
```

### Description

Overrides HiFT initialization noise buffer.

### Parameters

- `ctx`: Context handle.
- `data`: Noise buffer pointer.

### Returns

No return value.



## cosyvoice_prompt_speech_get_crc32

### Syntax

```c
COSYVOICE_API uint32_t cosyvoice_prompt_speech_get_crc32(cosyvoice_prompt_speech_t prompt_speech);
```

### Description

Computes CRC32 for encoded prompt-speech features.

### Parameters

- `prompt_speech`: Prompt-speech handle.

### Returns

CRC32 value.

## cosyvoice_prompt_get_crc32

### Syntax

```c
COSYVOICE_API uint32_t cosyvoice_prompt_get_crc32(cosyvoice_prompt_t prompt);
```

### Description

Computes CRC32 for prompt object.

### Parameters

- `prompt`: Prompt handle.

### Returns

CRC32 value.

## cosyvoice_get_instruction_prefix

### Syntax

```c
COSYVOICE_API const char* cosyvoice_get_instruction_prefix(cosyvoice_context_t ctx);
```

### Description

Gets instruction prefix expected by current model.

### Parameters

- `ctx`: Context handle.

### Returns

Null-terminated UTF-8 prefix string.

## cosyvoice_prompt_set

### Syntax

```c
COSYVOICE_API cosyvoice_prompt_t cosyvoice_prompt_set(
    cosyvoice_context_t        ctx,
    cosyvoice_prompt_t         prompt,
    cosyvoice_inference_mode_t mode,
    const char*                instruction,
#ifdef __cplusplus
    uint32_t                   instruction_length = 0xFFFFFFFFU,
    bool                       inplace = true
#else
    uint32_t                   instruction_length,
    bool                       inplace
#endif
);
```

### Description

Sets prompt mode and instruction text using raw text input.

### Parameters

- `ctx`: Context handle.
- `prompt`: Prompt handle to update.
- `mode`: Inference mode.
- `instruction`: Instruction text.
- `instruction_length`: Instruction length in bytes.
- `inplace`: Whether to modify input prompt in place.

### Returns

Updated prompt handle.

### Remarks

Instruction prefix is not prepended automatically.

## cosyvoice_prompt_set_ext

### Syntax

```c
COSYVOICE_API cosyvoice_prompt_t cosyvoice_prompt_set_ext(
    cosyvoice_context_t        ctx,
    cosyvoice_prompt_t         prompt,
    cosyvoice_inference_mode_t mode,
    const int*                 instruction,
    uint32_t                   instruction_length,
    bool                       inplace
);
```

### Description

Sets prompt mode and instruction content from tokenized input.

### Parameters

- `ctx`: Context handle.
- `prompt`: Prompt handle to update.
- `mode`: Inference mode.
- `instruction`: Tokenized instruction ids.
- `instruction_length`: Number of instruction tokens.
- `inplace`: Whether to update existing prompt.

### Returns

Updated prompt handle.

### Remarks

This API does not prepend instruction prefix and does not append `<|endofprompt|>` automatically.
