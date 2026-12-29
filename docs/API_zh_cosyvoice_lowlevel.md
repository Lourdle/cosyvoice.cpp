# cosyvoice-lowlevel.h API 参考

本文档覆盖 `include/cosyvoice-lowlevel.h` 中的主要公开符号。迁移到 `cosyvoice-lowlevel-legacy.h` 的旧版上下文参数加载符号仍保留在下方 legacy 章节中，供迁移参考。

## 弃用 / Legacy 底层 API

以下底层加载符号已弃用。它们为了源码兼容性仍会导出，但声明位于 `cosyvoice-lowlevel-legacy.h`：

- `COSYVOICE_CONTEXT_PARAMS_VERSION`、`COSYVOICE_CONTEXT_PARAMS_V2_VERSION`、`COSYVOICE_CONTEXT_PARAMS_V3_VERSION`、`COSYVOICE_CONTEXT_PARAMS_V4_VERSION`
- `cosyvoice_load_from_file_ext`
- `cosyvoice_load_ext`

新代码应使用 `cosyvoice_load_model_ext()` 和 `cosyvoice_load_model_from_memory()`。

## cosyvoice_tokenization_result_t

### 语法

```c
typedef struct cosyvoice_tokenization_result* cosyvoice_tokenization_result_t;
```

### 说明

分词结果容器的不透明句柄。

## cosyvoice_tokenizer_context_t

### 语法

```c
typedef struct cosyvoice_tokenizer_context*   cosyvoice_tokenizer_context_t;
```

### 说明

分词器上下文的不透明句柄。

## cosyvoice_inference_mode_t

### 语法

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

### 说明

低层提示设置接口使用的推理模式。

### 枚举值

- `COSYVOICE_INFERENCE_MODE_NULL`：不修改提示内容。
- `COSYVOICE_INFERENCE_MODE_ZERO_SHOT`：zero-shot 模式。
- `COSYVOICE_INFERENCE_MODE_INSTRUCT`：instruct 模式。
- `COSYVOICE_INFERENCE_MODE_CROSS_LINGUAL`：cross-lingual 模式。
- `COSYVOICE_INFERENCE_MODE_COUNT`：哨兵值。

## cosyvoice_noise_callback_stage_t

### 语法

```c
typedef enum cosyvoice_noise_callback_stage
{
    COSYVOICE_NOISE_CALLBACK_STAGE_BEFORE_FLOW,
    COSYVOICE_NOISE_CALLBACK_STAGE_AFTER_FLOW,
    COSYVOICE_NOISE_CALLBACK_STAGE_BEFORE_HIFT,
    COSYVOICE_NOISE_CALLBACK_STAGE_AFTER_HIFT
} cosyvoice_noise_callback_stage_t;
```

### 说明

指示噪声回调触发于 Flow/HiFT 执行前后哪个阶段。

### 枚举值

- `COSYVOICE_NOISE_CALLBACK_STAGE_BEFORE_FLOW`：Flow 前回调，需要返回噪声缓冲。
- `COSYVOICE_NOISE_CALLBACK_STAGE_AFTER_FLOW`：Flow 后回调，返回值忽略。
- `COSYVOICE_NOISE_CALLBACK_STAGE_BEFORE_HIFT`：HiFT 前回调，需要返回噪声缓冲。
- `COSYVOICE_NOISE_CALLBACK_STAGE_AFTER_HIFT`：HiFT 后回调，返回值忽略。

## cosyvoice_noise_callback_t

### 语法

```c
typedef float* (*cosyvoice_noise_callback_t)(
    cosyvoice_noise_callback_stage_t stage,
    uint32_t                         length,
    float*                           noise,
    void*                            ctx
);
```

### 说明

用于接管或观测噪声缓冲区的回调。

### 参数

- `stage`：当前阶段。
- `length`：期望采样点数量。
- `noise`：前置阶段为 `NULL`，后置阶段为之前缓冲区。
- `ctx`：用户上下文。

### 返回值

前置阶段返回噪声缓冲区指针；后置阶段返回值忽略。

## cosyvoice_sched_eval_callback_t

### 语法

```c
typedef bool (*cosyvoice_sched_eval_callback_t)(
    struct ggml_tensor* t,
    bool                ask,
    void*               ctx
);
```

### 说明

由后端调度器在张量求值前后调用的回调。可用于观察图节点，并请求所选节点的中间结果。

### 参数

- `t`：即将求值（`ask == true`）或刚刚求值完成（`ask == false`）的图节点。
- `ask`：为 true 时返回是否需要 `t` 的结果；为 false 时 `t` 刚求值完成，可读取其数据。
- `ctx`：通过 `cosyvoice_set_sched_eval_callback` 注册的用户上下文。

### 返回值

- `ask == true`：是否需要调度器求值 `t`、同步后以 `ask == false` 再次调用回调。
- `ask == false`：是否继续求值。返回 `false` 会中止当前图剩余节点的求值。

### 备注

- `ask` 为 true 时张量数据尚不可用，只应检查节点信息。
- 请求节点会强制逐节点求值，降低推理吞吐；只应请求确实需要的节点。

## cosyvoice_log_callback_default

### 语法

```c
COSYVOICE_API void cosyvoice_log_callback_default(enum ggml_log_level level, const char* text, void* user_data);
```

### 说明

默认 GGML 日志回调。

### 参数

- `level`：日志级别。
- `text`：日志文本。
- `user_data`：用户数据。

### 返回值

无返回值。

## cosyvoice_load_model_ext

### 语法

```c
COSYVOICE_API cosyvoice_context_t cosyvoice_load_model_ext(
    const char*                       filename,
    const cosyvoice_model_params_t*   params,
    size_t                            params_size,
    ggml_backend_t                    backend,
    uint32_t                          n_threads
);
```

### 说明

使用显式后端与线程配置，从 GGUF 文件加载模型上下文，参数为扁平的 `cosyvoice_model_params_t`。

### 参数

- `filename`：模型文件路径。
- `params`：模型参数。传 `NULL` 使用默认参数。
- `params_size`：`params` 所指结构体的大小（字节）。传 `sizeof(cosyvoice_model_params_t)`；`params` 为 `NULL` 时忽略。
- `backend`：可选后端句柄。非 `NULL` 时所有权转移给库；加载失败时由加载器释放。
- `n_threads`：CPU 线程数；传 `0` 时在可用情况下使用硬件并发数。

### 返回值

成功返回上下文句柄，失败返回 `NULL`。

### 备注

需要先用 `cosyvoice_init_runtime()` 或旧版 `cosyvoice_init_backend*()` 别名初始化运行时。运行时未初始化时会打印错误、在 `backend` 非 `NULL` 时释放它，并返回 `NULL`。

## cosyvoice_load_model_from_memory

### 语法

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

### 说明

从内存中的 GGUF 缓冲区加载模型上下文，参数为扁平的 `cosyvoice_model_params_t`。

### 参数

- `data`：内存中的模型 GGUF 数据指针。
- `size`：数据字节大小。
- `zero_copy`：为 `true` 时原地使用缓冲区而不是拷贝权重（见备注）。
- `params`：模型参数。传 `NULL` 使用默认参数。
- `params_size`：`params` 所指结构体的大小（字节）。传 `sizeof(cosyvoice_model_params_t)`；`params` 为 `NULL` 时忽略。
- `backend`：可选后端句柄。非 `NULL` 时所有权转移给库；加载失败时由加载器释放。
- `n_threads`：CPU 线程数；传 `0` 时自动使用硬件并发数。

### 返回值

成功返回上下文句柄，失败返回 `NULL`。

### 备注

需要先用 `cosyvoice_init_runtime()` 或旧版 `cosyvoice_init_backend*()` 别名初始化运行时。运行时未初始化时会打印错误、在 `backend` 非 `NULL` 时释放它，并返回 `NULL`。

`zero_copy == false` 时，加载完成后数据缓冲区即可由调用方释放。

`zero_copy == true` 时，若 CPU 后端支持 `buffer_from_host_ptr`，权重张量直接指向 `data` 而不拷贝，因此该缓冲区必须保持有效且不被写入，直到上下文释放（包括 `cosyvoice_duplicate_context()` 创建的副本）。缓冲区不需要对齐；加载器会在内部对齐权重视图，最多不使用开头 31 个字节（CPU 后端的权重张量按 32 字节对齐）。其他后端、以及设置了 `COSYVOICE_NO_MMAP_ZEROCOPY` 的运行会回退到拷贝路径，仍适用非零拷贝的生命周期规则。原地加载时权重融合会被禁用，因为融合矩阵必须构建在新张量中。

## cosyvoice_load_from_file_ext

> **已弃用：** `cosyvoice-lowlevel-legacy.h` 中的旧版底层加载接口。请使用 `cosyvoice_load_model_ext()`。

### 语法

```c
COSYVOICE_API cosyvoice_context_t cosyvoice_load_from_file_ext(
    const char*                       filename,
    const cosyvoice_context_params_t* params,
    ggml_backend_t                    backend,
    uint32_t                          n_threads,
    uint32_t                          params_version
);
```

### 说明

`cosyvoice-lowlevel-legacy.h` 中声明的旧版上下文参数加载 API。

使用显式后端与线程配置加载模型。

### 参数

- `filename`：模型文件路径。
- `params`：上下文参数。当 `params_version` 选择扩展布局时，传入其内嵌 `base_params` 成员的指针（`base_params` 是首成员，直接传整个结构体的地址也可）。
- `backend`：可选后端句柄。非 `NULL` 时所有权转移给库；加载失败时由加载器释放。
- `n_threads`：CPU 线程数；传 `0` 时在可用情况下使用硬件并发数。
- `params_version`：上下文参数版本。`COSYVOICE_CONTEXT_PARAMS_VERSION`（`0`）对应 `cosyvoice_context_params_t`；`COSYVOICE_CONTEXT_PARAMS_V2_VERSION`（`1`）对应 `cosyvoice_context_params_v2_t`；`COSYVOICE_CONTEXT_PARAMS_V3_VERSION`（`2`）对应 `cosyvoice_context_params_v3_t`；`COSYVOICE_CONTEXT_PARAMS_V4_VERSION`（`3`）对应 `cosyvoice_context_params_v4_t`。

### 返回值

成功返回上下文句柄，失败返回 `NULL`。

### 备注

- 如果运行时尚未初始化，会自动调用 `cosyvoice_init_runtime(NULL, 0)`（使用默认后端路径和 `COSYVOICE_MEMORY_POOL_BYTES`）；初始化失败时会打印错误、在 `backend` 非 `NULL` 时释放它，并返回 `NULL`。已有的 `cosyvoice_init_runtime()` / `cosyvoice_init_backend*()` 状态会被复用。
- 该接口在 GGML 动态库与静态库构建下都可用。
- `backend == NULL` 表示自动选择后端。
- 如果 `backend != NULL`，其所有权会转移给库：加载成功时由上下文在 `cosyvoice_free()` 时释放，加载失败时由加载器在返回 `NULL` 前释放。
- C++ 下本函数另有模板重载（4 个参数，不传 `params_version`），按 `params` 的静态类型自动推导版本——接受 `cosyvoice_context_params_t`、`..._v2_t`、`..._v3_t`、`..._v4_t` 及扁平的 C++ 变体 `..._v2_cpp` / `..._v3_cpp` / `..._v4_cpp`。

## cosyvoice_load_ext

> **已弃用：** `cosyvoice-lowlevel-legacy.h` 中的旧版底层加载接口。请使用 `cosyvoice_load_model_from_memory()`。

### 语法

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

### 说明

`cosyvoice-lowlevel-legacy.h` 中声明的旧版上下文参数加载 API。

从内存缓冲区加载模型上下文，支持显式后端、线程和参数版本控制。

### 参数

- `data`：内存中的模型 GGUF 数据指针。
- `size`：数据字节大小。
- `params`：上下文参数。
- `backend`：可选后端句柄。非 `NULL` 时所有权转移给库；加载失败时由加载器释放。
- `n_threads`：CPU 线程数；传 `0` 时自动使用硬件并发数。
- `params_version`：上下文参数版本。`COSYVOICE_CONTEXT_PARAMS_VERSION`（`0`）对应 `cosyvoice_context_params_t`，`COSYVOICE_CONTEXT_PARAMS_V2_VERSION`（`1`）对应 `cosyvoice_context_params_v2_t`，`COSYVOICE_CONTEXT_PARAMS_V3_VERSION`（`2`）对应 `cosyvoice_context_params_v3_t`，`COSYVOICE_CONTEXT_PARAMS_V4_VERSION`（`3`）对应 `cosyvoice_context_params_v4_t`（传内嵌 base 指针）。

### 返回值

成功返回上下文句柄，失败返回 `NULL`。

### 备注

- 如果运行时尚未初始化，会自动调用 `cosyvoice_init_runtime(NULL, 0)`（使用默认后端路径和 `COSYVOICE_MEMORY_POOL_BYTES`）；初始化失败时会打印错误、在 `backend` 非 `NULL` 时释放它，并返回 `NULL`。已有的 `cosyvoice_init_runtime()` / `cosyvoice_init_backend*()` 状态会被复用。
- `backend == NULL` 表示自动选择后端。
- 如果 `backend != NULL`，其所有权会转移给库：加载成功时由上下文在 `cosyvoice_free()` 时释放，加载失败时由加载器在返回 `NULL` 前释放。
- 加载完成后，数据缓冲区可由调用方释放。
- `n_threads` 传 `0` 时，线程数会根据 worker 数量自动分配。

## cosyvoice_get_last_status

### 语法

```c
COSYVOICE_API enum ggml_status cosyvoice_get_last_status(cosyvoice_context_t ctx);
```

### 说明

获取最近一次后端操作状态码。

### 参数

- `ctx`：模型上下文。

### 返回值

`ggml_status` 枚举值。

## cosyvoice_set_sched_eval_callback

### 语法

```c
COSYVOICE_API void cosyvoice_set_sched_eval_callback(cosyvoice_context_t ctx, cosyvoice_sched_eval_callback_t callback, void* callback_ctx);
```

### 说明

为当前活动 worker 注册调度器求值回调。调用前用 `cosyvoice_set_worker_no()` 选择 worker；每个 worker 各自保存回调与用户上下文。

### 参数

- `ctx`：模型上下文。
- `callback`：回调函数；传 `NULL` 表示移除已注册的回调。
- `callback_ctx`：传给回调的用户上下文。

### 返回值

无返回值。

### 备注

- 回调在该 worker 的推理线程中执行；该 worker 推理进行期间不要注册或移除回调。
- 回调按 worker 保存；在一个 worker 上注册不会影响其他 worker。
- 回调在该 worker 的 `cosyvoice_empty_buffer_cache()` 之后仍然有效。

## cosyvoice_set_stage_callback

### 语法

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

### 说明

在上下文级注册流水线阶段回调，由所有 worker 共享。推理入口会在阶段边界调用它。

### 参数

- `ctx`：模型上下文。
- `callback`：回调函数，传 `NULL` 移除已注册的回调。
- `user_data`：传给回调的用户上下文。

### 返回值

无返回值。

### 备注

- 事件与 `value`：`LLM_BEGIN`（0）、`LLM_TOKEN`（截至此刻已送入 vocoder 的 token 数）、`LLM_END`（已送入 vocoder 的 token 数）、`TOKEN2WAV_BEGIN`（0）、`FLOW_STEP`（0 起的扩散步号）、`HIFT_BEGIN`（0）、`TOKEN2WAV_END`（0）。`worker_no` 标识报告事件的 worker。
- 返回 `false` 时：`LLM_BEGIN`/`LLM_END`/`TOKEN2WAV_BEGIN`/`TOKEN2WAV_END`/`HIFT_BEGIN` 会取消本次调用；`LLM_TOKEN` 会停止 LLM 生成并继续进入 `token2wav`；`FLOW_STEP` 在非流式模式下跳过该步（流式模式则取消调用）。第一步 flow 与编码器融合，不能跳过。
- 回调在推理线程中执行，此时该 worker 正在使用中。不要在回调里调用会等待该 worker 的上下文 API；只读 getter 是安全的。
- `cosyvoice_llm_full_forward` 不会触发阶段回调。

## cosyvoice_get_word_token_embed_weight

### 语法

```c
COSYVOICE_API const ggml_tensor* cosyvoice_get_word_token_embed_weight(cosyvoice_context_t ctx);
```

### 说明

获取词 token embedding 权重张量。

### 参数

- `ctx`：模型上下文。

### 返回值

只读张量指针。

## cosyvoice_get_speech_token_embed_weight

### 语法

```c
COSYVOICE_API const ggml_tensor* cosyvoice_get_speech_token_embed_weight(cosyvoice_context_t ctx);
```

### 说明

获取语音 token embedding 权重张量。

### 参数

- `ctx`：模型上下文。

### 返回值

只读张量指针。

## cosyvoice_llm_prefill

### 语法

```c
COSYVOICE_API bool cosyvoice_llm_prefill(
    cosyvoice_context_t ctx,
    enum ggml_type      type,
    const void*         data,
    uint32_t            n_tokens
);
```

### 说明

使用 embedding 序列进行 LLM 预填充。

### 参数

- `ctx`：模型上下文。
- `type`：输入元素类型。
- `data`：embedding 数据。
- `n_tokens`：token 数量。

### 返回值

成功返回 `true`，失败返回 `false`。

### 备注

该操作不计算下一个 token 的 logits。

## cosyvoice_llm_decode

### 语法

```c
COSYVOICE_API bool cosyvoice_llm_decode(
    cosyvoice_context_t ctx,
    enum ggml_type      type,
    const void*         data
);
```

### 说明

执行一次 LLM 解码步骤。

### 参数

- `ctx`：模型上下文。
- `type`：输入元素类型。
- `data`：当前步 embedding。

### 返回值

成功返回 `true`，失败返回 `false`。

### 备注

该函数只推进解码状态。在调用 `cosyvoice_llm_sample_token()` 前，需要先调用 `cosyvoice_llm_prepare_probs()`。

## cosyvoice_llm_prefill_logits

### 语法

```c
COSYVOICE_API bool cosyvoice_llm_prefill_logits(
    cosyvoice_context_t ctx,
    enum ggml_type      type,
    const void*         data,
    uint32_t            n_tokens
);
```

### 说明

用一段 token embedding 序列对 LLM 执行 prefill，并在同一次图计算中一并计算下一个 token 的 logits。

### 参数

- `ctx`：模型上下文。
- `type`：输入元素类型。
- `data`：embedding 缓冲区。
- `n_tokens`：token 数量。

### 返回值

成功返回 `true`，失败返回 `false`。

### 备注

与 `cosyvoice_llm_prefill()` 后再调用 `cosyvoice_llm_decode()` 不同，本函数的注意力输出只求值 prefill 的最后一个位置，因此无需额外的 decode 步骤即可获得下一 token 分布。在调用 `cosyvoice_llm_sample_token()` 前，需要先调用 `cosyvoice_llm_prepare_probs()`。

## cosyvoice_llm_prepare_probs

### 语法

```c
COSYVOICE_API void cosyvoice_llm_prepare_probs(cosyvoice_context_t ctx, bool allow_stop_tokens);
```

### 说明

基于最近一次解码结果准备采样概率。

### 参数

- `ctx`：模型上下文。
- `allow_stop_tokens`：为 `false` 时，将 stop token 的概率置为 0。

### 返回值

无返回值。

### 备注

每次 `cosyvoice_llm_decode()` 成功后，都应在 `cosyvoice_llm_sample_token()` 前调用本函数。

## cosyvoice_llm_get_kv_cache_len

### 语法

```c
COSYVOICE_API uint32_t cosyvoice_llm_get_kv_cache_len(cosyvoice_context_t ctx);
```

### 说明

获取当前 KV 缓存长度。

### 参数

- `ctx`：模型上下文。

### 返回值

当前 KV 缓存 token 数量。

## cosyvoice_llm_set_kv_cache_len

### 语法

```c
COSYVOICE_API bool cosyvoice_llm_set_kv_cache_len(cosyvoice_context_t ctx, uint32_t len);
```

### 说明

将 KV 缓存长度裁剪到指定值。

### 参数

- `ctx`：模型上下文。
- `len`：目标长度。

### 返回值

成功返回 `true`，失败返回 `false`。

### 备注

`len` 不得大于当前长度。

## cosyvoice_llm_offload_kv_cache

### 语法

```c
COSYVOICE_API void cosyvoice_llm_offload_kv_cache(cosyvoice_context_t ctx);
```

### 说明

将 LLM KV 缓存从设备内存卸载到 CPU 内存。

### 参数

- `ctx`：模型上下文。

## cosyvoice_llm_load_kv_cache

### 语法

```c
COSYVOICE_API void cosyvoice_llm_load_kv_cache(cosyvoice_context_t ctx);
```

### 说明

将 LLM KV 缓存从 CPU 内存加载回后端设备。

### 参数

- `ctx`：模型上下文。

## cosyvoice_llm_sample_token

### 语法

```c
COSYVOICE_API int cosyvoice_llm_sample_token(cosyvoice_context_t ctx);
```

### 说明

从当前 logits 中采样下一个 token。

### 参数

- `ctx`：模型上下文。

### 返回值

采样得到的 token ID。

## cosyvoice_llm_is_stop_token

### 语法

```c
COSYVOICE_API bool cosyvoice_llm_is_stop_token(cosyvoice_context_t ctx, int token_id);
```

### 说明

判断 token 是否为停止标记。

### 参数

- `ctx`：模型上下文。
- `token_id`：待判断 token ID。

### 返回值

是停止 token 返回 `true`，否则返回 `false`。

## cosyvoice_llm_accept_token

### 语法

```c
COSYVOICE_API void cosyvoice_llm_accept_token(cosyvoice_context_t ctx, int token_id);
```

### 说明

将 token 追加到完整 LLM 历史，并按模型定义的连续静音过滤规则同步更新 vocoder 缓冲区（CosyVoice3 最多保留连续 5 个静音 token）。

### 参数

- `ctx`：模型上下文。
- `token_id`：token ID。

### 返回值

无返回值。

## cosyvoice_llm_clear_accepted_tokens

### 语法

```c
COSYVOICE_API void cosyvoice_llm_clear_accepted_tokens(cosyvoice_context_t ctx);
```

### 说明

同时清空完整的 LLM 历史和 vocoder 缓冲区，并重置静音过滤器。

### 参数

- `ctx`：模型上下文。

### 返回值

无返回值。

## cosyvoice_llm_get_n_accepted_tokens

### 语法

```c
COSYVOICE_API uint32_t cosyvoice_llm_get_n_accepted_tokens(cosyvoice_context_t ctx);
```

### 说明

获取完整 LLM 历史的长度，包含被 vocoder 过滤掉的静音 token。合成音频请使用 `cosyvoice_llm_get_n_emitted_tokens`。

### 参数

- `ctx`：模型上下文。

### 返回值

完整历史 token 数量。

## cosyvoice_llm_get_accepted_tokens

### 语法

```c
COSYVOICE_API const int* cosyvoice_llm_get_accepted_tokens(cosyvoice_context_t ctx);
```

### 说明

获取完整 LLM 历史缓冲区指针。合成音频时应把 `cosyvoice_llm_get_emitted_tokens` 的结果传给 `cosyvoice_token2wav`。

### 参数

- `ctx`：模型上下文。

### 返回值

只读原始 token ID 数组指针。

## cosyvoice_llm_get_n_emitted_tokens

### 语法

```c
COSYVOICE_API uint32_t cosyvoice_llm_get_n_emitted_tokens(cosyvoice_context_t ctx);
```

### 说明

获取送入 vocoder 的 token 数量：在完整历史的基础上，把超过 5 个的连续静音裁剪掉后剩下的长度。`cosyvoice_token2wav` 需要的是这个缓冲区。

### 参数

- `ctx`：模型上下文。

### 返回值

送入 vocoder 的 token 数量。

## cosyvoice_llm_get_emitted_tokens

### 语法

```c
COSYVOICE_API const int* cosyvoice_llm_get_emitted_tokens(cosyvoice_context_t ctx);
```

### 说明

获取 `cosyvoice_llm_accept_token` 维护的 vocoder 缓冲区指针。`cosyvoice_llm_clear_accepted_tokens` 以及后续可能触发重新分配的 `cosyvoice_llm_accept_token` 调用都会使旧指针失效。

### 参数

- `ctx`：模型上下文。

### 返回值

只读过滤后 token ID 数组指针。

## cosyvoice_llm_full_forward

### 语法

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

### 说明

对给定嵌入行执行完整的 LLM 前向计算，不做采样。每一行都会经过所有层（含最后一层），并计算输出投影。

### 参数

- `ctx`：模型上下文。
- `type`：`data` 中嵌入行的类型（例如 F32，或语音 token 嵌入表本身的量化类型）。
- `data`：`n_tokens` 行嵌入数据；行宽为语音 token 嵌入宽度。
- `n_tokens`：行数。不得超过上下文批大小（`cosyvoice_model_params_t::n_batch`）。
- `logits`：可选的 teacher-forced logits 输出缓冲区，布局为 `[n_tokens][n_vocab]` 行优先。
- `logits_capacity`：`logits` 的容量（float 数）。`logits` 非 `NULL` 时至少为 `n_tokens * n_vocab`。
- `n_vocab`：接收每个 token 的 logits 数量。

### 返回值

成功返回 `true`。

### 备注

- 这些行会在活动 worker 的当前 LLM KV 缓存内容之上计算；请先用 `cosyvoice_llm_set_kv_cache_len` 截断缓存，以回放较长序列的后缀；批次超过 `n_batch` 时请分片多次调用。
- 本函数不触发流水线阶段回调。
- 每一行都会经过所有层，因此通常只在单 token decode 中出现的 tensor（最后一层的注意力/FFN 与输出头）也能获得统计。也可用作 warmup（空缓存即可）。

## cosyvoice_llm_job

### 语法

```c
COSYVOICE_API bool cosyvoice_llm_job(
    cosyvoice_context_t ctx,
    const int*          text,
    uint32_t            text_len,
    cosyvoice_prompt_t  prompt
);
```

### 说明

执行低层 LLM 推理流程。

### 参数

- `ctx`：模型上下文。
- `text`：输入文本 token 数组。
- `text_len`：输入 token 数量。
- `prompt`：提示对象。

### 返回值

成功返回 `true`，失败返回 `false`。

## cosyvoice_llm_job_ext

### 语法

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

### 说明

运行低层级 LLM 生成，附增额外选项。

### 参数

- `ctx`：模型上下文。
- `text`：文本 token ID。
- `text_len`：`text` 中的 token 数量。
- `prompt`：提示句柄。
- `max_new_tokens`：最大新生成 token 数。0 表示不生成新 token。
- `final`：输出参数。为 `true` 表示生成已完成：命中 stop token、阶段回调返回 `false`、或触发 `max_token_text_ratio` 上限（截断）。为 `false` 表示后续调用可以继续生成更多 token。

### 返回值

成功返回 `true`，失败返回 `false`。

## cosyvoice_token2wav

### 语法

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

### 说明

将声学 token 转换为波形。

### 参数

- `ctx`：模型上下文。
- `token_ids`：送入 vocoder 的声学 token 数组（一般是 `cosyvoice_llm_get_emitted_tokens` 的结果，而不是完整 LLM 历史）。
- `n_tokens`：token 数量。
- `speed`：语速系数。
- `prompt`：提示对象。
- `generated_speech`：输出波形容器。

### 返回值

成功返回 `true`，失败返回 `false`。

## cosyvoice_token2wav_ext

### 语法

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

### 说明

将语音 token 转换为波形数据，附增额外选项。

### 参数

- `ctx`：模型上下文。
- `token_ids`：送入 vocoder 的语音 token 数组（一般是 `cosyvoice_llm_get_emitted_tokens` 的结果，而不是完整 LLM 历史）。
- `n_tokens`：语音 token 数量。
- `speed`：语速系数。
- `prompt`：提示句柄。
- `streaming`：若为 true，增量转换（部分分块）。
- `finalize`：若为 true，刷新并完成输出。
- `result`：输出波形容器。

### 返回值

成功返回 `true`，失败返回 `false`。

## cosyvoice_tts

### 语法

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

### 说明

执行完整低层 TTS 管线。

### 参数

- `ctx`：模型上下文。
- `text`：输入文本 token 数组。
- `text_len`：token 数量。
- `speed`：语速系数。
- `prompt`：提示对象。
- `result`：输出波形容器。

### 返回值

成功返回 `true`，失败返回 `false`。

### 备注

该接口将 LLM 生成与波形转换封装为一次调用。

## cosyvoice_tts_stream

### 语法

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

### 说明

运行完整低层级 TTS 流水线并流式输出。音频块通过回调逐段交付。

### 参数

- `ctx`：模型上下文。
- `text`：文本 token ID。
- `text_len`：文本 token 数量。
- `speed`：语速系数。
- `prompt`：提示句柄。
- `callback`：接收每段音频的回调函数。
- `user_data`：传入回调的不透明上下文。

### 返回值

成功返回 `true`，失败返回 `false`。

## cosyvoice_get_tokenizer

### 语法

```c
COSYVOICE_API cosyvoice_tokenizer_context_t cosyvoice_get_tokenizer(cosyvoice_context_t ctx);
```

### 说明

获取模型上下文持有的分词器（借用句柄）。

### 参数

- `ctx`：模型上下文。

### 返回值

分词器句柄。

### 备注

该句柄为模型上下文借用句柄。

## cosyvoice_tokenizer_load_from_file

### 语法

```c
COSYVOICE_API cosyvoice_tokenizer_context_t cosyvoice_tokenizer_load_from_file(const char* filename);
```

### 说明

从文件独立加载分词器。

### 参数

- `filename`：文件路径。

### 返回值

成功返回分词器句柄，失败返回 `NULL`。

## cosyvoice_tokenizer_load

### 语法

```c
COSYVOICE_API cosyvoice_tokenizer_context_t cosyvoice_tokenizer_load(const void* data, size_t size);
```

### 说明

从内存缓冲区加载分词器。

### 参数

- `data`：内存中的模型 GGUF 数据指针。
- `size`：数据字节大小。

### 返回值

成功返回分词器句柄，失败返回 `NULL`。

### 备注

- 加载完成后，数据缓冲区可由调用方释放。

## cosyvoice_tokenizer_free

### 语法

```c
COSYVOICE_API void cosyvoice_tokenizer_free(cosyvoice_tokenizer_context_t ctx);
```

### 说明

释放独立分词器上下文。

### 参数

- `ctx`：分词器句柄。

### 返回值

无返回值。

### 备注

仅用于释放由 `cosyvoice_tokenizer_load_from_file` 或 `cosyvoice_tokenizer_load` 创建的独立分词器。

## cosyvoice_tokenization_result_create

### 语法

```c
COSYVOICE_API cosyvoice_tokenization_result_t cosyvoice_tokenization_result_create();
```

### 说明

创建空分词结果容器。

### 返回值

成功返回结果句柄，失败返回 `NULL`。

## cosyvoice_tokenization_result_free

### 语法

```c
COSYVOICE_API void cosyvoice_tokenization_result_free(cosyvoice_tokenization_result_t result);
```

### 说明

释放分词结果容器。

### 参数

- `result`：结果句柄。

### 返回值

无返回值。

## cosyvoice_tokenization_result_get_tokens

### 语法

```c
COSYVOICE_API int* cosyvoice_tokenization_result_get_tokens(cosyvoice_tokenization_result_t result);
```

### 说明

获取可写 token 缓冲区。

### 参数

- `result`：结果句柄。

### 返回值

token 数组指针。

## cosyvoice_tokenization_result_get_n_tokens

### 语法

```c
COSYVOICE_API uint32_t cosyvoice_tokenization_result_get_n_tokens(cosyvoice_tokenization_result_t result);
```

### 说明

获取结果中的 token 数量。

### 参数

- `result`：结果句柄。

### 返回值

token 数量。

## cosyvoice_tokenize

### 语法

```c
COSYVOICE_API uint32_t cosyvoice_tokenize(
    cosyvoice_tokenizer_context_t   ctx,
    const char*                     text,
    cosyvoice_tokenization_result_t result,
    bool                            parse_special
);
```

### 说明

对以空字符结尾的 UTF-8 字符串分词。

### 参数

- `ctx`：分词器句柄。
- `text`：输入文本。
- `result`：输出结果容器。
- `parse_special`：是否解析特殊 token。

### 返回值

写入的 token 数量。

## cosyvoice_tokenize_ext

### 语法

```c
COSYVOICE_API uint32_t cosyvoice_tokenize_ext(
    cosyvoice_tokenizer_context_t   ctx,
    const char*                     text,
    uint32_t                        text_len,
    cosyvoice_tokenization_result_t result,
    bool                            parse_special
);
```

### 说明

按显式字节长度对 UTF-8 文本分词。

### 参数

- `ctx`：分词器句柄。
- `text`：输入文本。
- `text_len`：输入字节长度。
- `result`：输出结果容器。
- `parse_special`：是否解析特殊 token。

### 返回值

写入的 token 数量。

## cosyvoice_set_noise_callback

### 语法

```c
COSYVOICE_API void cosyvoice_set_noise_callback(cosyvoice_context_t ctx, cosyvoice_noise_callback_t callback, void* callback_ctx);
```

### 说明

设置噪声回调。

### 参数

- `ctx`：模型上下文。
- `callback`：回调函数。
- `callback_ctx`：回调上下文。

### 返回值

无返回值。

## cosyvoice_get_noise_callback

### 语法

```c
COSYVOICE_API void cosyvoice_get_noise_callback(cosyvoice_context_t ctx, cosyvoice_noise_callback_t* callback, void** callback_ctx);
```

### 说明

获取当前噪声回调与上下文。

### 参数

- `ctx`：模型上下文。
- `callback`：输出回调指针。
- `callback_ctx`：输出上下文指针。

### 返回值

无返回值。

## cosyvoice_get_chunk_tokens

### 语法

```c
COSYVOICE_API uint32_t cosyvoice_get_chunk_tokens(cosyvoice_context_t ctx);
```

### 说明

获取流式推理时每个分块处理的 token 数。

### 参数

- `ctx`：模型上下文。

### 返回值

当前分块 token 数。

## cosyvoice_get_hift_rand_ini_len

### 语法

```c
COSYVOICE_API uint32_t cosyvoice_get_hift_rand_ini_len(cosyvoice_context_t ctx);
```

### 说明

获取 HiFT 初始化噪声缓冲区所需长度。

### 参数

- `ctx`：模型上下文。

### 返回值

所需采样点数量。

## cosyvoice_set_chunk_tokens

### 语法

```c
COSYVOICE_API void cosyvoice_set_chunk_tokens(cosyvoice_context_t ctx, uint32_t n_tokens);
```

### 说明

设置流式推理时每个分块处理的 token 数。

### 参数

- `ctx`：模型上下文。
- `n_tokens`：每个分块的 token 数。越小首块延迟越低但开销越大；越大 RTF 越低但首块延迟越高。

## cosyvoice_set_hift_rand_ini

### 语法

```c
COSYVOICE_API void cosyvoice_set_hift_rand_ini(cosyvoice_context_t ctx, const float* data);
```

### 说明

覆盖 HiFT 初始化噪声缓冲区。

### 参数

- `ctx`：模型上下文。
- `data`：噪声数据指针。

### 返回值

无返回值。



## cosyvoice_prompt_speech_get_crc32

### 语法

```c
COSYVOICE_API uint32_t cosyvoice_prompt_speech_get_crc32(cosyvoice_prompt_speech_t prompt_speech);
```

### 说明

计算提示语音特征对象的 CRC32。

### 参数

- `prompt_speech`：提示语音特征对象。

### 返回值

CRC32 值。

## cosyvoice_prompt_get_crc32

### 语法

```c
COSYVOICE_API uint32_t cosyvoice_prompt_get_crc32(cosyvoice_prompt_t prompt);
```

### 说明

计算提示对象的 CRC32。

### 参数

- `prompt`：提示对象。

### 返回值

CRC32 值。

## cosyvoice_get_instruction_prefix

### 语法

```c
COSYVOICE_API const char* cosyvoice_get_instruction_prefix(cosyvoice_context_t ctx);
```

### 说明

获取模型要求的指令前缀。

### 参数

- `ctx`：模型上下文。

### 返回值

UTF-8 前缀字符串指针。

## cosyvoice_prompt_set

### 语法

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

### 说明

使用原始文本设置提示模式与指令内容。

### 参数

- `ctx`：模型上下文。
- `prompt`：待更新提示对象。
- `mode`：推理模式。
- `instruction`：指令文本。
- `instruction_length`：指令字节长度。
- `inplace`：是否原地更新。

### 返回值

更新后的提示句柄。

### 备注

该接口不会自动拼接模型指令前缀。

## cosyvoice_prompt_set_ext

### 语法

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

### 说明

使用 token 化指令设置提示模式与内容。

### 参数

- `ctx`：模型上下文。
- `prompt`：待更新提示对象。
- `mode`：推理模式。
- `instruction`：指令 token 数组。
- `instruction_length`：指令 token 数量。
- `inplace`：是否原地更新。

### 返回值

更新后的提示句柄。

### 备注

不会自动拼接指令前缀，也不会自动追加 `<|endofprompt|>`。
