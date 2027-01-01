# cosyvoice-interface.h API 参考

本文档覆盖 `include/cosyvoice-interface.h` 中声明的全部符号，包含 C++ 接口方法。
运行时支持通过多个 worker 槽实现并发推理；不同上下文可以绑定到不同 worker，同时共享已加载的模型资源。
这些接口属于内部实现细节，不承诺 ABI 稳定，未来版本可能会调整。

## cosyvoice_model_context

### 语法

```cpp
struct cosyvoice_model_context
{
    virtual uint32_t get_sample_rate() = 0;
    virtual int get_diffusion_steps() = 0;
    virtual void get_default_generation_config(cosyvoice_generation_config_t* config) = 0;
    virtual void get_generation_config(cosyvoice_generation_config_t* config) = 0;
    virtual bool set_generation_config(const cosyvoice_generation_config_t* config) = 0;
    virtual void get_model_params(cosyvoice_model_params_t* params) = 0;
    virtual const char* get_architecture() = 0;
    virtual const char* get_instruction_prefix() = 0;
    virtual bool is_backend_uma() = 0;
    virtual uint32_t get_force_f32_mask() = 0;
    virtual bool set_force_f32_mask(uint32_t mask) = 0;
    virtual bool set_worker_no(uint32_t worker_no) = 0;
    virtual uint32_t get_worker_no() = 0;
    virtual uint32_t get_n_workers() = 0;

    virtual void llm_get_sampler(cosyvoice_llm_sampler_t* sampler, void** sampler_ctx) = 0;
    virtual void llm_set_sampler(cosyvoice_llm_sampler_t sampler, void* sampler_ctx) = 0;
    virtual cosyvoice_builtin_sampler_rng_policy_t get_builtin_sampler_rng_policy() = 0;
    virtual bool set_builtin_sampler_rng_policy(cosyvoice_builtin_sampler_rng_policy_t policy) = 0;
    virtual bool set_sampler_seed(uint32_t seed) = 0;
    virtual uint32_t get_sampler_seed() = 0;

    virtual bool llm_prefill(ggml_type type, const void* data, uint32_t seq_len) = 0;
    virtual bool llm_prefill_logits(ggml_type type, const void* data, uint32_t seq_len) = 0;
    virtual bool llm_decode(ggml_type type, const void* data) = 0;
    virtual void llm_prepare_probs(bool allow_stop_tokens) = 0;

    virtual const ggml_tensor* get_word_token_embed_weight() = 0;
    virtual const ggml_tensor* get_speech_token_embed_weight() = 0;

    virtual uint32_t llm_get_kv_cache_len() = 0;
    virtual bool llm_set_kv_cache_len(uint32_t len) = 0;
    virtual void llm_offload_kv_cache() = 0;
    virtual void llm_load_kv_cache() = 0;

    virtual int llm_sample_token() = 0;
    virtual bool llm_is_stop_token(int token_id) = 0;
    virtual void llm_accept_token(int token_id) = 0;
    virtual void llm_clear_accepted_tokens() = 0;
    virtual uint32_t llm_get_n_accepted_tokens() = 0;
    virtual const int* llm_get_accepted_tokens() = 0;
    virtual uint32_t llm_get_n_emitted_tokens() = 0;
    virtual const int* llm_get_emitted_tokens() = 0;

    virtual bool llm_job(const int* text, uint32_t text_len, cosyvoice_prompt_t prompt) = 0;
    virtual bool token2wav(
        const int*                 token_ids,
        uint32_t                   n_tokens,
        float                      speed,
        cosyvoice_prompt_t         prompt,
        cosyvoice_generated_speech_ptr result
    ) = 0;

    virtual bool llm_job_ext(
        const int*          text,
        uint32_t            text_len,
        cosyvoice_prompt_t  prompt,
        uint32_t            max_new_tokens,
        bool*               final
    ) = 0;

    virtual bool token2wav_ext(
        const int*                     token_ids,
        uint32_t                       n_tokens,
        float                          speed,
        cosyvoice_prompt_t             prompt,
        bool                           streaming,
        bool                           finalize,
        cosyvoice_generated_speech_ptr result
    ) = 0;

    virtual uint32_t get_chunk_tokens() = 0;
    virtual void set_chunk_tokens(uint32_t n_tokens) = 0;
    virtual uint32_t get_pre_lookahead_len() = 0;

    virtual ggml_status get_last_status() = 0;

    virtual void set_prompt(
        cosyvoice_prompt_t         prompt,
        cosyvoice_inference_mode_t mode,
        const int*                 instruction,
        uint32_t                   instruction_length
    ) = 0;

    virtual void get_memory_usage(cosyvoice_memory_usage_t* usage) = 0;
    virtual void get_total_memory_usage(cosyvoice_memory_usage_t* usage) = 0;
    virtual void empty_buffer_cache() = 0;

    virtual void set_noise_callback(cosyvoice_noise_callback_t callback, void* callback_ctx) = 0;
    virtual void get_noise_callback(cosyvoice_noise_callback_t* callback, void** callback_ctx) = 0;
    virtual uint32_t get_hift_rand_ini_len() = 0;
    virtual void set_hift_rand_ini(const float* data) = 0;

    virtual void request_stop() = 0;
    virtual bool is_stop_requested() = 0;
};
```

### 说明

模型运行时实现的核心抽象接口。

## cosyvoice_model_context::get_sample_rate

### 语法

```cpp
virtual uint32_t get_sample_rate() = 0;
```

### 说明

获取模型输出采样率。

### 返回值

采样率（Hz）。

## cosyvoice_model_context::get_diffusion_steps

### 语法

```cpp
virtual int get_diffusion_steps() = 0;
```

### 说明

获取模型 DiT 解码器实际使用的流匹配扩散步数。该值在加载时由上下文参数 / GGUF 元数据解析得到，并已裁剪到运行时上限。

### 返回值

扩散步数（恒 `>= 1`）。

## cosyvoice_model_context::get_generation_config

### 语法

```cpp
virtual void get_generation_config(cosyvoice_generation_config_t* config) = 0;
```

### 说明

读取当前生成配置。

### 参数

- `config`：输出配置结构体。

### 返回值

无返回值。

## cosyvoice_model_context::get_default_generation_config

### 语法

```cpp
virtual void get_default_generation_config(cosyvoice_generation_config_t* config) = 0;
```

### 说明

读取模型文件中的默认生成配置，尚未应用 worker 级覆盖。

### 参数

- `config`：输出配置结构体。

### 返回值

无返回值。

## cosyvoice_model_context::set_generation_config

### 语法

```cpp
virtual bool set_generation_config(const cosyvoice_generation_config_t* config) = 0;
```

### 说明

校验并应用生成配置。

### 参数

- `config`：待应用配置。

### 返回值

成功返回 `true`，失败返回 `false`。

## cosyvoice_model_context::get_model_params

### 语法

```cpp
virtual void get_model_params(cosyvoice_model_params_t* params) = 0;
```

### 说明

读取当前生效模型参数。

### 参数

- `params`：输出参数结构体。

### 返回值

无返回值。

## cosyvoice_model_context::set_worker_no

### 语法

```cpp
virtual bool set_worker_no(uint32_t worker_no) = 0;
```

### 说明

设置后续操作使用的 worker 槽。

### 参数

- `worker_no`：worker 槽编号。

### 返回值

成功返回 `true`，否则返回 `false`。

### 备注

当两个线程需要在不同 worker 上并发推理时，应先复制上下文，再分别绑定 worker。

## cosyvoice_model_context::get_worker_no

### 语法

```cpp
virtual uint32_t get_worker_no() = 0;
```

### 说明

获取当前激活的 worker 槽编号。

### 返回值

当前 worker 编号。

## cosyvoice_model_context::get_n_workers

### 语法

```cpp
virtual uint32_t get_n_workers() = 0;
```

### 说明

获取可用 worker 槽总数。

### 返回值

worker 槽数量。

## cosyvoice_model_context::get_architecture

### 语法

```cpp
virtual const char* get_architecture() = 0;
```

### 说明

获取已加载模型的架构标识。

### 返回值

以 `\0` 结尾的 UTF-8 架构字符串，例如 `cosyvoice3-2512`。

## cosyvoice_model_context::get_instruction_prefix

### 语法

```cpp
virtual const char* get_instruction_prefix() = 0;
```

### 说明

获取模型要求的指令前缀。

### 返回值

UTF-8 字符串指针。

## cosyvoice_model_context::is_backend_uma

### 语法

```cpp
virtual bool is_backend_uma() = 0;
```

### 说明

查询后端是否使用统一内存架构（UMA）。

### 返回值

检测到 UMA 内存时返回 `true`，否则返回 `false`。

### 备注

UMA 判定在模型加载阶段完成。运行时通过对比后端 tensor 写入带宽与主机 `memcpy` 带宽来推断：若后端带宽达到主机 `memcpy` 的 70% 以上即视为 UMA。Apple Silicon（`__aarch64__`）始终报告为 UMA。该结果仅作信息展示，不会改变任何缓冲策略或其他库行为。

> **注意**：UMA 检测基于带宽探测的启发式方法，结果可能因硬件、驱动版本和探测时系统负载不同而有偏差，请将其视为粗略参考而非确定性的硬件能力判断。

## cosyvoice_model_context::get_force_f32_mask

### 语法

```cpp
virtual uint32_t get_force_f32_mask() = 0;
```

### 说明

获取模型级 F32 累加掩码。

### 返回值

当前 `COSYVOICE_FORCE_F32_*` 位掩码。默认为 `COSYVOICE_FORCE_F32_DEFAULT`。

### 备注

掩码由同一已加载模型的所有 worker 槽以及通过 `cosyvoice_duplicate_context()` 创建的上下文共享。

## cosyvoice_model_context::set_force_f32_mask

### 语法

```cpp
virtual bool set_force_f32_mask(uint32_t mask) = 0;
```

### 说明

设置构建新计算图时使用的模型级 F32 累加掩码。已存在和正在执行的计算图不受影响。

### 参数

- `mask`：`COSYVOICE_FORCE_F32_*` 位组合。`0` 表示关闭所有强制 F32 累加。

### 返回值

成功返回 `true`；若 `mask` 包含 `COSYVOICE_FORCE_F32_ALL` 之外的位则返回 `false`（当前掩码保持不变）。

### 备注

掩码由同一已加载模型的所有 worker 槽以及通过 `cosyvoice_duplicate_context()` 创建的上下文共享。有效掩码变化后，LLM 缓存图会重新构建。

## cosyvoice_model_context::llm_get_sampler

### 语法

```cpp
virtual void llm_get_sampler(cosyvoice_llm_sampler_t* sampler, void** sampler_ctx) = 0;
```

### 说明

获取当前共享的 LLM 采样器与上下文。

### 参数

- `sampler`：输出采样器函数。
- `sampler_ctx`：输出用户上下文。

### 返回值

无返回值。

## cosyvoice_model_context::llm_set_sampler

### 语法

```cpp
virtual void llm_set_sampler(cosyvoice_llm_sampler_t sampler, void* sampler_ctx) = 0;
```

### 说明

设置共享的 LLM 采样器与上下文。回调每次调用都会收到 worker 编号。

### 参数

- `sampler`：采样器函数。
- `sampler_ctx`：用户上下文。

### 返回值

无返回值。

## cosyvoice_model_context::get_builtin_sampler_rng_policy

### 语法

```cpp
virtual cosyvoice_builtin_sampler_rng_policy_t get_builtin_sampler_rng_policy() = 0;
```

### 说明

获取内置采样器 RNG 策略。

### 返回值

当前策略值。

## cosyvoice_model_context::set_builtin_sampler_rng_policy

### 语法

```cpp
virtual bool set_builtin_sampler_rng_policy(cosyvoice_builtin_sampler_rng_policy_t policy) = 0;
```

### 说明

设置内置采样器 RNG 策略。

### 参数

- `policy`：策略值。

### 返回值

成功返回 `true`，失败返回 `false`。

## cosyvoice_model_context::set_sampler_seed

### 语法

```cpp
virtual bool set_sampler_seed(uint32_t seed) = 0;
```

### 说明

设置采样器随机种子。

### 参数

- `seed`：种子值。

### 返回值

成功返回 `true`，失败返回 `false`。

## cosyvoice_model_context::get_sampler_seed

### 语法

```cpp
virtual uint32_t get_sampler_seed() = 0;
```

### 说明

获取当前 worker 的采样器种子。

### 返回值

当前 worker 的种子值。

## cosyvoice_model_context::llm_prefill

### 语法

```cpp
virtual bool llm_prefill(ggml_type type, const void* data, uint32_t seq_len) = 0;
```

### 说明

对 LLM 执行预填充。

### 参数

- `type`：输入元素类型。
- `data`：embedding 数据。
- `seq_len`：序列长度。

### 返回值

成功返回 `true`，失败返回 `false`。

## cosyvoice_model_context::llm_prefill_logits

### 语法

```cpp
virtual bool llm_prefill_logits(ggml_type type, const void* data, uint32_t seq_len) = 0;
```

### 说明

用一段 embedding 序列对 LLM 执行预填充，并在同一次图计算中一并计算下一个 token 的 logits。与 `llm_prefill()` 后再 `llm_decode()` 不同，注意力输出只求值预填充的最后一个位置。

### 参数

- `type`：输入元素类型。
- `data`：embedding 数据。
- `seq_len`：序列长度。

### 返回值

成功返回 `true`，失败返回 `false`。

### 备注

在采样前需先调用 `llm_prepare_probs()`。

## cosyvoice_model_context::llm_decode

### 语法

```cpp
virtual bool llm_decode(ggml_type type, const void* data) = 0;
```

### 说明

执行一次 LLM 解码。

### 参数

- `type`：输入元素类型。
- `data`：embedding 向量。

### 返回值

成功返回 `true`，失败返回 `false`。

### 备注

该方法只推进解码状态，采样前需要调用 `llm_prepare_probs()`。

## cosyvoice_model_context::llm_prepare_probs

### 语法

```cpp
virtual void llm_prepare_probs(bool allow_stop_tokens) = 0;
```

### 说明

基于最近一次解码结果准备用于采样的概率分布。

### 参数

- `allow_stop_tokens`：为 `false` 时，将 stop token 的概率置为 0。

### 返回值

无返回值。

## cosyvoice_model_context::get_word_token_embed_weight

### 语法

```cpp
virtual const ggml_tensor* get_word_token_embed_weight() = 0;
```

### 说明

获取词 token embedding 张量。

### 返回值

只读张量指针。

## cosyvoice_model_context::get_speech_token_embed_weight

### 语法

```cpp
virtual const ggml_tensor* get_speech_token_embed_weight() = 0;
```

### 说明

获取语音 token embedding 张量。

### 返回值

只读张量指针。

## cosyvoice_model_context::llm_get_kv_cache_len

### 语法

```cpp
virtual uint32_t llm_get_kv_cache_len() = 0;
```

### 说明

获取 KV 缓存长度。

### 返回值

KV 缓存 token 数量。

## cosyvoice_model_context::llm_set_kv_cache_len

### 语法

```cpp
virtual bool llm_set_kv_cache_len(uint32_t len) = 0;
```

### 说明

设置 KV 缓存长度。

### 参数

- `len`：目标长度。

### 返回值

成功返回 `true`，失败返回 `false`。

## cosyvoice_model_context::llm_offload_kv_cache

### 语法

```cpp
virtual void llm_offload_kv_cache() = 0;
```

### 说明

将 KV 缓存卸载到 CPU 内存。

### 返回值

无返回值。

## cosyvoice_model_context::llm_load_kv_cache

### 语法

```cpp
virtual void llm_load_kv_cache() = 0;
```

### 说明

将 KV 缓存从 CPU 内存加载回后端设备。

### 返回值

无返回值。

## cosyvoice_model_context::llm_sample_token

### 语法

```cpp
virtual int llm_sample_token() = 0;
```

### 说明

采样下一个 token。

### 返回值

采样 token ID。

## cosyvoice_model_context::llm_is_stop_token

### 语法

```cpp
virtual bool llm_is_stop_token(int token_id) = 0;
```

### 说明

判断是否为停止 token。

### 参数

- `token_id`：待判断 token ID。

### 返回值

是停止 token 返回 `true`，否则返回 `false`。

## cosyvoice_model_context::llm_accept_token

### 语法

```cpp
virtual void llm_accept_token(int token_id) = 0;
```

### 说明

把 token 追加到完整 LLM 历史，并按模型定义的连续静音过滤规则同步更新 vocoder 缓冲区。

### 参数

- `token_id`：token ID。

### 返回值

无返回值。

## cosyvoice_model_context::llm_clear_accepted_tokens

### 语法

```cpp
virtual void llm_clear_accepted_tokens() = 0;
```

### 说明

同时清空完整的 LLM 历史与 vocoder 缓冲区，并重置静音过滤器。

### 返回值

无返回值。

## cosyvoice_model_context::llm_get_n_accepted_tokens

### 语法

```cpp
virtual uint32_t llm_get_n_accepted_tokens() = 0;
```

### 说明

获取完整 LLM 历史的长度，包含被 vocoder 过滤掉的静音 token。

### 返回值

完整历史 token 数量。

## cosyvoice_model_context::llm_get_accepted_tokens

### 语法

```cpp
virtual const int* llm_get_accepted_tokens() = 0;
```

### 说明

获取完整 LLM 历史缓冲区指针。喂给 `token2wav` 时应使用 vocoder-emitted 缓冲区。

### 返回值

指向原始 token ID 数组的指针。

## cosyvoice_model_context::llm_get_n_emitted_tokens

### 语法

```cpp
virtual uint32_t llm_get_n_emitted_tokens() = 0;
```

### 说明

获取送入 vocoder 的 token 数量：完整历史中把超过 5 个的连续静音裁剪掉后的长度。默认实现返回完整历史长度，`cosyvoice_model_3` 会用经过静音过滤的缓冲区覆盖。

### 返回值

送入 vocoder 的 token 数量。

## cosyvoice_model_context::llm_get_emitted_tokens

### 语法

```cpp
virtual const int* llm_get_emitted_tokens() = 0;
```

### 说明

获取 `llm_accept_token` 维护的 vocoder 缓冲区指针。默认实现返回原始历史，`cosyvoice_model_3` 会用经过静音过滤的缓冲区覆盖。

### 返回值

指向过滤后 token ID 数组的指针。

## cosyvoice_model_context::llm_job

### 语法

```cpp
virtual bool llm_job(const int* text, uint32_t text_len, cosyvoice_prompt_t prompt) = 0;
```

### 说明

执行低层 LLM 推理任务。

### 参数

- `text`：输入 token 数组。
- `text_len`：token 数量。
- `prompt`：提示对象。

### 返回值

成功返回 `true`，失败返回 `false`。

## cosyvoice_model_context::llm_job_ext

### 语法

```cpp
virtual bool llm_job_ext(
    const int*          text,
    uint32_t            text_len,
    cosyvoice_prompt_t  prompt,
    uint32_t            max_new_tokens,
    bool*               final
) = 0;
```

### 说明

运行低层级 LLM 生成，附增额外选项。

### 参数

- `text`：输入文本 token。
- `text_len`：token 数量。
- `prompt`：提示句柄。
- `max_new_tokens`：最大新生成 token 数。0 表示不生成新 token。
- `final`：输出参数，指示生成是否已完成（`true`）或可继续生成更多 token（`false`）。

### 返回值

成功返回 `true`，失败返回 `false`。

## cosyvoice_model_context::token2wav

### 语法

```cpp
virtual bool token2wav(
    const int*                 token_ids,
    uint32_t                   n_tokens,
    float                      speed,
    cosyvoice_prompt_t         prompt,
    cosyvoice_generated_speech_ptr result
) = 0;
```

### 说明

将声学 token 转换为波形。

### 参数

- `token_ids`：声学 token 数组。
- `n_tokens`：token 数量。
- `speed`：语速系数。
- `prompt`：提示对象。
- `result`：输出波形容器。

### 返回值

成功返回 `true`，失败返回 `false`。

## cosyvoice_model_context::token2wav_ext

### 语法

```cpp
virtual bool token2wav_ext(
    const int*                     token_ids,
    uint32_t                       n_tokens,
    float                          speed,
    cosyvoice_prompt_t             prompt,
    bool                           streaming,
    bool                           finalize,
    cosyvoice_generated_speech_ptr result
) = 0;
```

### 说明

将语音 token 转换为波形数据，附增额外选项。

### 参数

- `token_ids`：语音 token ID。
- `n_tokens`：token 数量。
- `speed`：语速系数。
- `prompt`：提示句柄。
- `streaming`：若为 true，增量转换。
- `finalize`：若为 true，刷新并完成输出。
- `result`：输出波形容器。

### 返回值

成功返回 `true`，失败返回 `false`。

## cosyvoice_model_context::get_chunk_tokens

### 语法

```cpp
virtual uint32_t get_chunk_tokens() = 0;
```

### 说明

获取流式推理时每个分块处理的 token 数。

### 返回值

当前分块 token 数。

## cosyvoice_model_context::set_chunk_tokens

### 语法

```cpp
virtual void set_chunk_tokens(uint32_t n_tokens) = 0;
```

### 说明

设置流式推理时每个分块处理的 token 数。

### 参数

- `n_tokens`：每个分块的 token 数。

### 返回值

无返回值。

## cosyvoice_model_context::get_pre_lookahead_len

### 语法

```cpp
virtual uint32_t get_pre_lookahead_len() = 0;
```

### 说明

获取首个流式分块额外增加的 pre-lookahead token 数。

### 返回值

pre-lookahead token 数。

## cosyvoice_model_context::get_last_status

### 语法

```cpp
virtual ggml_status get_last_status() = 0;
```

### 说明

获取最近一次后端操作状态。

### 返回值

`ggml_status` 值。

## cosyvoice_model_context::set_prompt

### 语法

```cpp
virtual void set_prompt(
    cosyvoice_prompt_t         prompt,
    cosyvoice_inference_mode_t mode,
    const int*                 instruction,
    uint32_t                   instruction_length
) = 0;
```

### 说明

设置提示模式与 token 化指令。

### 参数

- `prompt`：提示对象。
- `mode`：推理模式。
- `instruction`：指令 token 数组。
- `instruction_length`：指令 token 数量。

### 返回值

无返回值。

## cosyvoice_model_context::get_memory_usage

### 语法

```cpp
virtual void get_memory_usage(cosyvoice_memory_usage_t* usage) = 0;
```

### 说明

获取内存占用快照。

### 参数

- `usage`：输出内存统计结构体。

### 返回值

无返回值。

## cosyvoice_model_context::get_total_memory_usage

### 语法

```cpp
virtual void get_total_memory_usage(cosyvoice_memory_usage_t* usage) = 0;
```

### 说明

获取所有 worker 的总内存占用。

### 参数

- `usage`：输出内存占用结构体。

### 返回值

无返回值。

## cosyvoice_model_context::empty_buffer_cache

### 语法

```cpp
virtual void empty_buffer_cache() = 0;
```

### 说明

清理可复用缓冲缓存。

### 返回值

无返回值。

## cosyvoice_model_context::set_noise_callback

### 语法

```cpp
virtual void set_noise_callback(cosyvoice_noise_callback_t callback, void* callback_ctx) = 0;
```

### 说明

设置噪声回调。

### 参数

- `callback`：回调函数。
- `callback_ctx`：回调上下文。

### 返回值

无返回值。

## cosyvoice_model_context::get_noise_callback

### 语法

```cpp
virtual void get_noise_callback(cosyvoice_noise_callback_t* callback, void** callback_ctx) = 0;
```

### 说明

获取当前噪声回调与上下文。

### 参数

- `callback`：输出回调指针。
- `callback_ctx`：输出上下文指针。

### 返回值

无返回值。

## cosyvoice_model_context::get_hift_rand_ini_len

### 语法

```cpp
virtual uint32_t get_hift_rand_ini_len() = 0;
```

### 说明

获取 HiFT 初始化噪声长度。

### 返回值

所需采样点数量。

## cosyvoice_model_context::set_hift_rand_ini

### 语法

```cpp
virtual void set_hift_rand_ini(const float* data) = 0;
```

### 说明

设置 HiFT 初始化噪声缓冲区。

### 参数

- `data`：噪声数据指针。

### 返回值

无返回值。

## cosyvoice_model_context::request_stop

### 语法

```cpp
virtual void request_stop() = 0;
```

### 说明

请求当前 worker 的任务停止并等待操作取消。清理内部上下文状态后返回。**必须在另一条线程调用**——在 stream 回调中调用会导致死锁。

### 返回值

无返回值。

## cosyvoice_model_context::is_stop_requested

### 语法

```cpp
virtual bool is_stop_requested() = 0;
```

### 说明

检查当前 worker 是否有停止请求。不会清除标志。

### 返回值

有停止请求则返回 `true`，否则返回 `false`。

## cosyvoice_tokenization_result

### 语法

```cpp
struct cosyvoice_tokenization_result
{
    virtual int* get_tokens() = 0;
    virtual uint32_t get_n_tokens() = 0;
};
```

### 说明

分词结果抽象容器接口。

## cosyvoice_tokenization_result::get_tokens

### 语法

```cpp
virtual int* get_tokens() = 0;
```

### 说明

获取可写 token 缓冲区。

### 返回值

token 数组指针。

## cosyvoice_tokenization_result::get_n_tokens

### 语法

```cpp
virtual uint32_t get_n_tokens() = 0;
```

### 说明

获取 token 数量。

### 返回值

token 数量。

## cosyvoice_tokenizer_context

### 语法

```cpp
struct cosyvoice_tokenizer_context
{
    virtual uint32_t tokenize(const char* text, uint32_t text_len, cosyvoice_tokenization_result_t result, bool parse_special = true) = 0;

    inline uint32_t tokenize(const char* text, cosyvoice_tokenization_result_t result, bool parse_special = true)
    {
        auto p = text;
        while (*p) ++p;
        return tokenize(text, static_cast<uint32_t>(p - text), result, parse_special);
    }
};
```

### 说明

模型与独立分词器共享的抽象分词接口。

## cosyvoice_tokenizer_context::tokenize（长度重载）

### 语法

```cpp
virtual uint32_t tokenize(const char* text, uint32_t text_len, cosyvoice_tokenization_result_t result, bool parse_special = true) = 0;
```

### 说明

按显式字节长度对 UTF-8 文本分词。

### 参数

- `text`：输入 UTF-8 缓冲区。
- `text_len`：输入字节长度。
- `result`：输出结果容器。
- `parse_special`：是否解析特殊 token。

### 返回值

写入 token 数量。

## cosyvoice_tokenizer_context::tokenize（空终止重载）

### 语法

```cpp
inline uint32_t tokenize(const char* text, cosyvoice_tokenization_result_t result, bool parse_special = true)
```

### 说明

便捷重载，会先计算空终止字符串长度再转调长度重载。

### 参数

- `text`：空终止 UTF-8 字符串。
- `result`：输出结果容器。
- `parse_special`：是否解析特殊 token。

### 返回值

写入 token 数量。

## cosyvoice_context

### 语法

```cpp
struct cosyvoice_context : virtual cosyvoice_model_context,
                           virtual cosyvoice_tokenizer_context {};
```

### 说明

组合模型接口与分词接口的统一上下文抽象。
