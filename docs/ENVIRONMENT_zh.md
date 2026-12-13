# 环境变量

运行时库（`cosyvoice`）及其工具会读取少量环境变量。所有变量均为可选，读取时采用尽力而为策略；非法值会被忽略（适用时给出警告）。

| 变量 | 读取时机 | 作用 |
|---|---|---|
| `COSYVOICE_SIMD_LEVEL` | 库加载时 | CPU DSP SIMD 分派层级封顶（仅 x86-64） |
| `COSYVOICE_MAX_WEIGHT_BUFFER_SIZE` | 模型加载时 | 覆盖单块权重缓冲的最大分配字节数 |
| `COSYVOICE_NO_MMAP_ZEROCOPY` | 模型加载时 | 关闭主机内存零拷贝权重（文件映射或 `zero_copy` 内存缓冲区，CPU 后端） |
| `COSYVOICE_LLM_WEIGHT_FUSION` | 模型加载时 | 融合兼容的 LLM q/k/v 与 gate/up 权重为更大矩阵（0 关闭） |
| `COSYVOICE_DIT_WEIGHT_FUSION` | 模型加载时 | 融合兼容的 DiT attention q/k/v 权重为更大矩阵（0 关闭） |
| `COSYVOICE_LOG_VERBOSE` | 日志 | 在 Release 构建中输出 INFO/DEBUG 日志 |
| `COSYVOICE_HIFT_PHASE_LOG` | 流式 TTS | 输出 HiFT 流式帧统计日志 |
| `COSYVOICE_DUMP_MEL` | 流式 TTS | 将新增 mel 帧追加写入文件，用于连续性调试 |
| `COSYVOICE_STAGE_TIMING` | TTS 推理 | 输出各推理阶段的耗时 |
| `COSYVOICE_SCHED_RESERVE` | 模型加载时 | 为 Flow 缓冲按最坏 mel 长度预预留 |
| `COSYVOICE_MEMORY_POOL_BYTES` | 运行时初始化 | 为内部 C++ 容器预分配进程级内存池，单位为字节（`0` 关闭；未设置时由工具默认值决定） |

## `COSYVOICE_SIMD_LEVEL`

库的所有接入方（包括 `cosyvoice-cli`、`cosyvoice-server` 与 `quantize`）在**库加载时读取一次**。用于在 x86-64 上给 CPU DSP 运行时分派层级封顶。完整语义见 [SIMD_zh.md — 运行时控制 API](SIMD_zh.md#运行时控制-api)。

接受的取值（不区分大小写）：

- `auto` — 不设上限，使用 CPU 支持的最快层级（默认）。
- `scalar`（别名 `none`）— 运行时禁用 SIMD。
- `sse42`（别名 `sse4.2`）— 封顶到 SSE4.2 层。
- `avx` — 封顶到 AVX 层。
- `avx2` — 封顶到 AVX2 层。
- `avx10-256`（别名 `avx10_256`、`avx10.1-256`、`avx10_1_256`）— 隐藏两个 512 位层级；AVX10-256 层仍可用。
- `avx512`（别名 `avx-512`）— 放行全部层级（与 `auto` 等价）。

非法值会被静默忽略。库加载完成后修改该变量不再生效。优先级：显式调用 `cosyvoice_set_simd_level()`（如 CLI/server 的 `--simd-level`）> 环境变量 > `AUTO`。

示例：

```bash
COSYVOICE_SIMD_LEVEL=avx2 cosyvoice-cli --model model.gguf --prompt-speech prompt_speech.gguf --text "hello" --output out.wav
```

仅适用于 x86-64。非 x86 构建（包括 ARM64 上的 SIMDe 模拟）在编译期固定层级，忽略此变量。

## `COSYVOICE_NO_MMAP_ZEROCOPY`

在模型加载时读取。当模型从文件加载时，CPU 后端会直接使用文件映射：权重张量指向映射的 GGUF，而不是复制到单独的 CPU 缓冲区。`cosyvoice_load_model_from_memory()` 在 `zero_copy` 为 `true` 时也使用同样的原地路径。这样可大约省下一份模型大小的常驻内存，并加快加载。将该变量设为除 `0` 以外的任意值可强制回退到旧的拷贝行为。

- 仅在当前设备为 CPU 后端且支持 `buffer_from_host_ptr` 时生效；GPU 加载始终把权重拷贝到设备。
- 上下文存活期间映射文件保持打开。Windows 上该文件以 `FILE_SHARE_DELETE` 打开，因此仍可被改名或删除；删除会在上下文释放时生效，在此之前原映射仍可正常读取。
- 原地使用内存缓冲区时，该缓冲区必须保持有效且不被写入，直到上下文释放。

## `COSYVOICE_LLM_WEIGHT_FUSION`

在模型加载时读取。当 LLM 权重被拷贝到后端时，加载器会把兼容的 attention q/k/v 投影与 MLP gate/up 投影拼接成单个矩阵。attention 融合在 q/k/v 类型全部相同时使用 `qkv`，否则按 `qk_v`、`qv_k`、`q_kv` 顺序选择首个可融合组合。每个融合组只执行一次矩阵乘法，各投影取自其输出的视图；若 q/k/v 类型互不相同，则保持独立投影。使用拷贝路径时默认开启；对无法融合的布局或类型回退为独立投影。模型参数 `llm_weight_fusion` 是主开关；将该变量设为 `0` 会强制关闭融合，其他任意值不会改变该参数。CLI 上可使用 `--llm-weight-fusion <0|1>`；`cosyvoice-server` 也接受该参数，并作用于启动加载以及默认情况下的 WebUI 模型加载。该变量设为 `0` 时仍会强制关闭。

CPU 原地加载时（文件映射，或 `zero_copy` 为 `true` 的内存缓冲区，且未设置 `COSYVOICE_NO_MMAP_ZEROCOPY`、CPU 后端支持 `buffer_from_host_ptr`）不会融合，因为需要拷贝才能构造拼接矩阵。设置 `COSYVOICE_NO_MMAP_ZEROCOPY=1` 可在 CPU 上恢复融合，代价是权重会被拷贝一次。启用 verbose 日志时，加载器会以 INFO 级别输出融合组数量及各 attention 布局的组数。

## `COSYVOICE_DIT_WEIGHT_FUSION`

在模型加载时读取。独立于 LLM 控制 DiT（Flow/CFM estimator）的 attention 投影。当 DiT 权重被拷贝到后端时，兼容的 q/k/v 投影会被拼接成单个矩阵，各投影取自同一次矩阵乘法输出的行视图。布局规则与 LLM 相同：q/k/v 类型全部相同时使用 `qkv`，否则按 `qk_v`、`qv_k`、`q_kv` 顺序选择首个可融合组合，无法融合的投影保持独立。模型参数 `dit_weight_fusion` 是主开关；将该变量设为 `0` 会强制关闭 DiT 融合，其他任意值不会改变该参数。拷贝路径下默认开启；与 LLM 变体相同，原地 mmap 加载时不会融合。CLI 上可使用 `--dit-weight-fusion <0|1>`；`cosyvoice-server` 也接受该参数，并作用于启动加载以及默认情况下的 WebUI 模型加载。该变量设为 `0` 时仍会强制关闭。

## `COSYVOICE_MAX_WEIGHT_BUFFER_SIZE`

在模型加载时读取。以字节为单位覆盖加载器向后端请求的单块权重缓冲最大分配量。用于触发多缓冲权重分配路径，以及规避某些驱动对单次分配设限的后端。取值按十进制字节数解析；`0` 表示移除上限。

- 若取值小于最大的单个张量，会报错并提示缓冲上限过小。
- 若取值为*很小的*数值（低于 64 MiB），会警告将创建大量设备缓冲区，可能拖慢加载并导致设备显存碎片化。
- 非法的（非数字）取值会被忽略并给出警告。

它与后端通过 `ggml_backend_get_max_size` 报告的分配上限互补；对于不报告上限的后端（如 CPU 与 CUDA，均返回 `SIZE_MAX`），这是触发多缓冲分配路径的唯一手段。

示例：

```bash
# 强制使用 256 MiB 的权重缓冲
COSYVOICE_MAX_WEIGHT_BUFFER_SIZE=268435456 cosyvoice-cli --model model.gguf --prompt-speech prompt_speech.gguf --text "hello" --output out.wav
```

## `COSYVOICE_LOG_VERBOSE`

控制库的 INFO/DEBUG 消息是否输出。Debug 构建（`_DEBUG`）默认开启；Release 构建默认关闭，除非设置该变量（任意值，包括空值），或设置了下面的诊断变量（`COSYVOICE_STAGE_TIMING`、`COSYVOICE_HIFT_PHASE_LOG`）。警告与错误始终输出。

所有输出都经过当前生效的 GGML 日志回调；默认回调把这些级别写到 stdout。

## `COSYVOICE_HIFT_PHASE_LOG`

该变量被设置为任意值（**包括空值**）都会启用 HiFT 流式帧统计——代码只检查变量是否*被设置*（`getenv` 返回非空），因此要关闭必须*不设置*该变量。流式输出期间，每个块都会通过 GGML 日志回调（INFO）输出一行统计，包含 `prompt_frames`、`input_frames`、`new_frames`、`cache_frames`、`emitted_frames` 与 `emitted_total`。设置该变量也会启用 verbose（见 `COSYVOICE_LOG_VERBOSE`）。用于调试 HiFT 缓存/流式接缝。

示例：

```bash
COSYVOICE_HIFT_PHASE_LOG=1 cosyvoice-cli --model model.gguf --prompt-speech prompt_speech.gguf --text "hello" --output out.wav --stream
```

## `COSYVOICE_DUMP_MEL`

设置为文件路径。流式 TTS 期间，每个块会把自己新生成的 mel 帧以简单二进制格式追加到该文件，便于检查流式拼接处的 mel 序列是否连续：

```
[uint32 n_new_frames][uint32 mel_dimension][float32 * (n_new_frames * mel_dimension)]
```

文件以追加模式打开，因此会跨多次调用/多次运行累积。要关闭必须**不设置**该变量——空字符串仍算“已设置”（`getenv` 返回非空），此时代码会尝试打开空路径并静默失败。

示例：

```bash
COSYVOICE_DUMP_MEL=/tmp/mel.bin cosyvoice-cli --model model.gguf --prompt-speech prompt_speech.gguf --text "hello" --output out.wav --stream
```

这是调试辅助手段；该格式并非稳定 API，可能随时变更。

## `COSYVOICE_STAGE_TIMING`

该变量被设置为任意值（**包括空值**）都会启用分阶段推理计时。库会统计流水线各阶段耗时，并通过 GGML 日志回调（INFO）输出每行；设置该变量也会启用 verbose，因此 Release 构建下同样可见。

- `stage timing: text: ...` — 每次高层 TTS 调用一行：emoji 移除、文本规范化与分词。
- `stage timing: ...` — 每个合成轮次（一次 LLM 任务加一次声码器）一行：LLM prefill/decode/epilogue、flow encode、DiT 扩散、mel 组装与 HiFT，并附带每 token/每 step 均值和图重建次数。流式模式下带 chunk 序号前缀；首 chunk 的耗时即首包延迟。`buffers=`/`t2w=` 为当前调度器计算缓冲与 Flow 中间缓冲的大小，可看出跨轮次是否增长。
- `stage timing: stream: ...` — 整个流式请求的汇总：chunk 数、总墙钟时间与各阶段累计。
- `stage timing: sched re-reserved ...` — 图调度器需要重新预留计算缓冲（会同步所有后端）；该行包含重新预留前的缓冲大小，轮次行中计入 `sched_reallocs`。
- `stage timing: token2wav re-allocated (dit context|mel): X -> Y MiB` — Flow 中间缓冲在内容增长时被释放并按新尺寸重新分配；只会在未启用调度预留（`COSYVOICE_SCHED_RESERVE` 或 `sched_reserve_frames`）或超出预留长度时出现。轮次行中计入 `t2w_reallocs`。

未设置该变量时，插桩在每个阶段边界只多一次分支判断，且不读取时钟。

示例：

```bash
COSYVOICE_STAGE_TIMING=1 cosyvoice-cli --model model.gguf --prompt-speech prompt_speech.gguf --text "hello" --output out.wav --stream
```


## `COSYVOICE_SCHED_RESERVE`

在模型加载时为 Flow（DiT）按最坏 mel 长度预先预留缓冲：包括调度器计算缓冲、在 step 之间承载 DiT 状态与累积 mel 的中间缓冲，以及宿主侧 mel 缓存。后端调度器在图的布局变化时会重新规划分配，且缓冲只增不减；因此在默认（不带 KV cache）的 Flow 路径上，流式请求会随着累积 mel 增长而在每个 chunk 重新分配缓冲。提前预留可以把这部分分配挪到加载期，不再落在推理路径上。只有 Flow 路径被预留；LLM 与 HiFT 图保持原有行为。

取值是 mel 帧数：

- 未设置——不覆盖模型参数，由 `cosyvoice_model_params_t::sched_reserve_frames` 决定（默认 `0`，即禁用）。
- 为负数或非数字——忽略（非法值会打印警告），由模型参数决定。
- `0`——使用由上下文参数推导的长度：`n_max_seq * token_mel_ratio`（模型可能产出的最长 mel）。
- `N > 0`——按 `N` 个 mel 帧预留，并截断到推导出的上限。

预留长度是计算内存的固定开销：即使短请求，调度器缓冲也会预先增长到该最坏情况（参考模型约每帧 0.7 MiB）。请按预期的最长音频来设置；超过预留的请求仍可正常工作，只是像以前一样继续增长缓冲。配置了 DiT KV cache（`dit_kv_fixed_slots`/`dit_kv_offloadable_slots`）时会跳过预留，因为该路径下每 chunk 的图尺寸本就有界。

在 CLI 上可使用 `--sched-reserve <frames|auto|off>`（`auto` 等同于 `0`；`off` 关闭预留）；`cosyvoice-server` 也接受该参数，并作用于启动加载以及 WebUI 模型加载。CLI 默认不预留，server 在 API 模式下默认使用 `auto`，WebUI 模式默认不预留；`--sched-reserve off` 可在 API 模式下显式关闭，传入帧数或 `auto` 可在默认关闭的场景下启用。预留生效时，工具无需开启详细日志就会打印一条简洁摘要：CLI 在模型信息中增加 `sched_reserve` 行，`cosyvoice-server` 在启动横幅中按 worker 增加一行，WebUI 的已加载模型信息与 `GET /status`（`sched_reserve_frames`/`sched_reserve_mib`）会显示帧数与估算 MiB。若同时设置环境变量与 `--sched-reserve`，工具会打印警告：有效值优先，无效值会被忽略并改用该参数。预留无法满足时会直接以错误结束加载，而不是忽略预留继续运行：CLI 退出，server 在 API 模式下拒绝启动、在 WebUI 模式下报告加载失败，从而让内存问题在加载期暴露，而不是等到请求中途。

`sched_reserve_frames` 是 API 调用方的主开关：`0` 表示禁用，`COSYVOICE_SCHED_RESERVE_AUTO` 表示按推导长度预留，`N > 0` 表示预留 `N` 帧。有效的 `COSYVOICE_SCHED_RESERVE` 优先于它，CLI/server 的 `--sched-reserve` 选项只是写入该模型参数（`off` 写入 `0`）。环境变量未设置（或非法）且模型参数为 `0` 时不进行预留；CLI 与 WebUI 模式使用该默认值，而 server 的 API 模式默认使用 `COSYVOICE_SCHED_RESERVE_AUTO`。

示例：

```bash
COSYVOICE_SCHED_RESERVE=2048 cosyvoice-cli --model model.gguf --prompt-speech prompt_speech.gguf --text "hello" --output out.wav --stream
```

## `COSYVOICE_MEMORY_POOL_BYTES`

为库内部按请求使用的 C++ 临时容器（分词器工作缓冲和输出、文本分块、文本归一化、以及 TTS/worker 工作缓冲区）预分配一个进程级内存池。加载后的模型、词表、prompt 和其它持久状态使用系统分配器。池由 `std::pmr::synchronized_pool_resource` 支持，初始化时预留 arena。不超过 32 KiB 的请求由池服务；更大或要求超对齐的请求直接走系统分配器。arena 用尽后池会继续从系统堆分配，因此该值不是硬性内存上限。

取值是字节数：

- 未设置——环境变量不提供取值；除非 `memory_pool_bytes`（或工具默认值）启用池，否则保持关闭。
- `0`——关闭池。
- `N > 0`——启用池，初始 arena 为 `N` 字节；会按 arena 对齐（64 KiB）向上取整。
- 负数或非数字——忽略并打印警告。

环境变量在运行时初始化时生效；如果从未调用 `cosyvoice_init_runtime()`，则在第一次经池分配时生效，因此必须在此之前设置。`memory_pool_bytes` 优先：`0` 表示沿用有效的变量值，`COSYVOICE_MEMORY_POOL_BYTES_DISABLED`（`-1`）强制关闭池，其它值直接生效，变量同时存在时会打印警告。如果池化容器已经分配过内存，再启用池会被警告拒绝，系统分配器保持生效。

`cosyvoice-cli` 与 `cosyvoice-server` 的 `--memory-pool` 默认是 4 MiB（实测单请求临时内存峰值低于 1 MiB），因此除非环境变量给出有效值或被选项覆盖，池默认开启。用 `--memory-pool -1` 关闭，用 `--memory-pool 0` 交给环境变量决定。

池的创建是进程生命周期的：arena 不会归还给操作系统，而是在进程存续期间复用。该池不覆盖 ggml/后端张量、ICU 内部的内存分配，也不覆盖 `tools/`/`tests/` 代码。启动横幅与警告信息在运行时初始化时打印一次。

示例：

```bash
COSYVOICE_MEMORY_POOL_BYTES=33554432 COSYVOICE_LOG_VERBOSE=1 cosyvoice-cli --model model.gguf --prompt-speech prompt_speech.gguf --text "hello" --output out.wav --stream
```
