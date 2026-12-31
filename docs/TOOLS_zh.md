# 工具使用说明

## 推理流程

本项目支持两条等价推理路径：

```mermaid
flowchart TD
    subgraph E2E ["端到端（前端 + TTS）"]
        A["参考音频<br/>+ 转录文本"] --> B["前端 (ONNX)<br/>SpeechTokenizer + Campplus"]
        B --> C["prompt_speech<br/>（编码后的提示语音特征）"]
        C --> D["TTS<br/>(LLM + Flow + HiFT)"]
        E["目标文本"] --> D
        D --> F["输出音频"]
    end

    subgraph REUSE["复用已保存的 prompt_speech"]
        G["已保存的 prompt_speech.gguf<br/>（通过 --frontend-only<br/>或 --prompt-speech-output）"] --> H["TTS<br/>(LLM + Flow + HiFT)"]
        I["目标文本"] --> H
        H --> J["输出音频"]
    end
```

- **路径 1（端到端）**：前端将参考音频编码为 `prompt_speech`（语音 token、音色嵌入、mel 特征），并附带转录文本；然后 TTS 与目标文本合成语音。
  - `zero-shot` 模式需要 `--prompt-text`；`instruct` / `cross-lingual` 模式忽略它。
- **路径 2（复用）**：通过 `--frontend-only` / `--prompt-speech-output` 运行一次前端，后续合成跳过 ONNX 模型。适合批量/重复合成。

流式 TTS、DiT KV 缓存与推理 Buffer 策略的详细说明见 [STREAMING_zh.md](STREAMING_zh.md)。

## 量化工具（`tools/quantize`）
可执行文件名：`quantize`

基本用法：
```bash
quantize -f input.gguf -o output-q4k.gguf -t Q4_K
```

查看帮助：
```bash
quantize --help
```

支持的量化类型：
- `F16`, `Q8_0`, `Q6_K`, `Q5_0`, `Q5_1`, `Q5_K`, `Q4_K`, `Q4_1`, `Q4_0`, `MXFP4`， `Q3_K`, `Q2_K`, `Q2_0`, `Q1_0`, `F8_E4M3`
- `IQ4_NL`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M`（重要性矩阵量化，见 [IQ 量化](#iq-量化重要性矩阵)）
- `COPY`

`F8_E4M3` 权重需要后端支持 F8 矩阵乘法（CPU 与 CUDA）。在不支持的后端（例如 Metal、Vulkan、SYCL）上加载 `F8_E4M3` 模型会直接报错。`F8_E4M3` 不做分块缩放，幅值较小的权重会丢失大部分精度；在 CosyVoice3-2512 上生成音频会退化到近乎静音。请将其视为实验性选项，优先使用 `Q8_0`/`Q6_K`。

### 参数列表

| 参数 | 说明 |
|------|------|
| `-h, --help` | 显示帮助 |
| `-f, --file <arg>` | 输入 GGUF 文件路径 |
| `-o, --output-file <arg>` | 输出 GGUF 文件路径 |
| `-t, --type <arg>` | 默认量化类型 |
| `-c, --custom-string <arg> <arg>` | 自定义字符串元数据（可重复） |
| `-M, --tensor-map <arg>` | Tensor 名称正则到量化类型的 JSON 映射文件 |
| `-I, --imatrix <arg>` | IQ 量化类型使用的重要性矩阵 GGUF 文件 |
| `-F, --imatrix-format <arg>` | 重要性矩阵布局：`native`（默认）或 `llama` |

### Tensor Map（选择性量化）

使用 `-M/--tensor-map` 可以为不同 tensor 指定不同的量化类型。
不在映射中的 tensor 会使用 `--type` 指定的默认类型。

JSON 格式（key 为 PCRE2 正则表达式）：
```json
{
    "blk\\.\\d+\\.attn_(q|k|v|o)\\.weight": "Q4_K",
    "token_embd\\.weight": "Q8_0",
    "output\\.weight": "COPY"
}
```

#### 匹配优先级

一个 tensor 名可能匹配多个 pattern，按以下规则确定胜出者：

1. **Literal（精确）pattern 始终优先于正则 pattern**。
   - `"tensor0": "Q5_K"`（literal）对 tensor `tensor0` 胜过 `"tensor.*": "Q4_K"`。
2. **正则之间，选 pattern 字符串最长的那条**（越具体越长）。
   - `"layers\\..*\\.mlp\\.down_proj\\.weight": "Q5_K"` 对 `layers.0.mlp.down_proj.weight` 胜过 `"layers.*": "Q4_K"`。
3. 平手按 JSON 中的顺序。

从未匹配过任何 tensor 的 pattern 会在运行结束后给出警告。

#### 预制 Profile

预制 tensor map 放在 `tools/quantize/profiles/`，按模型分组：

```
tools/quantize/profiles/
└── cosyvoice3-2512/
    ├── IQ1_M.json
    ├── IQ1_S.json
    ├── IQ2_M.json
    ├── IQ2_S.json
    ├── IQ2_XXS.json
    ├── IQ2_XS.json
    ├── IQ3_M.json
    ├── IQ3_S.json
    ├── IQ3_XS.json
    ├── IQ3_XXS.json
    ├── IQ4_NL.json
    ├── IQ4_XS.json
    ├── Q2_K.json
    ├── Q2_K_L.json
    ├── Q3_K_M.json
    ├── Q3_K_S.json
    ├── Q4_K_M.json
    ├── Q4_K_S.json
    ├── Q5_K_M.json
    └── Q5_K_S.json
```

`IQ*` profile 需要配合 `-I imatrix.gguf` 使用。推荐从 `IQ3_XXS` 开始；`IQ1_*`/`IQ2_*` 属于实验性档位，可能明显降低语音质量。

每个 profile 与同名主类型配对使用（如 `Q4_K_S.json` 配 `-t Q4_K`、`IQ3_XXS.json` 配 `-t IQ3_XXS`）：profile 未列出的矩阵默认使用该类型，与 llama.cpp 的 `MOSTLY_*` 预设一致。例外是 `IQ2_S.json`，它配 `-t IQ2_XS`——与 llama.cpp 一致，`IQ2_S` 预设的默认类型就是 `IQ2_XS`，产物中不会出现 `IQ2_S` 张量。同理，`IQ2_M.json` 配 `-t IQ2_S`，`IQ3_XS.json`/`IQ3_M.json` 配 `-t IQ3_S`。

示例：
```bash
quantize -f model.gguf -o model-q4_k_s.gguf -t Q4_K -M tools/quantize/profiles/cosyvoice3-2512/Q4_K_S.json
```

#### IQ 量化（重要性矩阵）

`IQ1_*`/`IQ2_*`/`IQ3_*` 类型需要重要性矩阵：通过校准运行采集的逐权重激活幅值统计。`IQ4_*` 类型无需矩阵即可使用。

先用[重要性矩阵工具](#重要性矩阵工具toolsimatrix)采集矩阵，再通过 `-I/--imatrix` 传给量化工具：

```bash
cosyvoice-imatrix -m model.gguf -p prompt_speech.gguf -F calibration.txt -o imatrix.gguf
quantize -f model.gguf -o model-iq3_xxs.gguf -t IQ3_XXS \
  -M tools/quantize/profiles/cosyvoice3-2512/IQ3_XXS.json -I imatrix.gguf
```

说明：
- 将某 tensor 量化为 `IQ1_*`/`IQ2_*`/`IQ3_*` 但缺少该 tensor 的统计时会直接报错。
- 行长度不是 IQ 的 256 值块大小整数倍的 tensor 会回退到 `IQ4_NL`，再回退到 `F16`；每次回退都会打印提示。

#### 通用 GGUF 与 llama.cpp 兼容性

`quantize` 是通用 GGUF 量化器：任何标准 GGUF 模型（待量化张量为 F32）都可以量化，包括为 llama.cpp 生成的模型；只有 `profiles/` 下的 tensor map 是模型专属的。

重要性矩阵有两种布局：

- `native`（默认）：每个权重一个 F32 张量，名字与模型张量完全相同，形状 `[n_columns, 2]`（第 0 行平方和，第 1 行行数）。`cosyvoice-imatrix` 写的就是这种。
- `llama`：llama.cpp 的布局，每个权重一对 `<name>.in_sum2` 与 `<name>.counts` 张量。读取 `llama-imatrix` 生成的文件时用 `-F/--imatrix-format llama`。

两种布局不互通；`cosyvoice-imatrix` 始终写 `native`：`.in_sum2` 后缀会把 CosyVoice3-2512 最长的张量名顶过 ggml 的 64 字节名字上限。

支持通过重复 `-c/--custom-string` 写入自定义字符串元数据。

## 重要性矩阵工具（`tools/imatrix`）
可执行文件名：`cosyvoice-imatrix`

采集 IQ 量化所需的逐 tensor 激活统计，并写入 GGUF 重要性矩阵。

完整流程采集（LLM 与 Flow/DiT 统计）：

```bash
cosyvoice-imatrix -m model.gguf -p prompt_speech.gguf -F calibration.txt -o imatrix.gguf
```

从混合模式语料做完整流程采集：

```bash
cosyvoice-imatrix -m model.gguf -p prompt_speech.gguf -C corpus.tsv -o imatrix.gguf
```

快速 LLM-only 采集（不含 Flow/DiT 统计）：

```bash
cosyvoice-imatrix -m model.gguf -F calibration.txt --llm-only -o imatrix-llm.gguf
```

### 参数列表

| 参数 | 说明 |
|------|------|
| `-h, --help` | 显示帮助 |
| `-m, --model <arg>` | 输入 F32 GGUF 模型文件路径 |
| `-o, --output-file <arg>` | 输出重要性矩阵 GGUF 文件路径。默认：`imatrix.gguf` |
| `-b, --backend <arg>` | GGML 后端名称。默认：`auto`（自动选择最佳后端） |
| `-t, --threads <arg>` | 后端使用的 CPU 线程数。默认：`4` |
| `-s, --seed <arg>` | 采样器与噪声生成器种子。默认：`42` |
| `-f, --force-f32 <arg>` | 新建计算图的 F32 累加掩码。接受 `none`、`default`、`all`、逗号分隔的 `llm`、`flow`、`hift`、`attention`、`flash-attention` 列表，或十进制/`0x` 整数掩码；名称不区分大小写，未知名称或未知位会被拒绝。默认：`default`（`attention,flash-attention`） |
| `-T, --text <arg>` | zero-shot 校准文本（可重复） |
| `-F, --text-file <arg>` | 校准文本文件，每个非空行一个 zero-shot 样本（可重复） |
| `-C, --corpus-file <arg>` | 混合模式校准语料（可重复）。TSV 行格式：`zs<TAB>文本`、`xl<TAB>文本` 或 `instr<TAB>指令<TAB>文本`；UTF-8，允许 `#` 注释 |
| `-p, --prompt-speech <arg>` | Prompt speech GGUF 文件路径。使用 `--llm-only` 时不需要 |
| `-l, --llm-only` | 仅通过快速 prefill 采集 LLM 统计 |
| `-c, --chunk-size <arg>` | `--llm-only` 模式下每个 LLM prefill 块的 token 数。默认：上下文的批大小 |
| `-n, --max-new-tokens <arg>` | 完整模式下每个样本生成的语音 token 数上限（`0` 表示不限制）。默认：`400` |

### 语料文件格式

`-C/--corpus-file` 为每个样本指定模式，与高层 TTS 行为一致：

- `zs<TAB>文本`：zero-shot（使用 prompt 文本与 prompt 语音 token）。
- `xl<TAB>文本`：cross-lingual（丢弃 prompt 文本与 prompt 语音 token，仅保留音色）。
- `instr<TAB>指令<TAB>文本`：instruct（使用模型指令前缀加上 `指令`）。
- 空行与以 `#` 开头的行会被忽略。文件必须为 UTF-8（BOM 可选，LF/CRLF 均可）。

CosyVoice3-2512 的多语言语料位于 `tools/imatrix/calibration/cosyvoice3-2512/`
（`zh_cn`、`zh_hk`、`zh_tw`、`en`、`ja`、`ko`、`de`、`es`、`fr`、`it`、`ru`、`mixed`、`instruct`）。
这些样本用于搭配一个 zh-CN `prompt_speech.gguf`：它由上游 CosyVoice 仓库的 zero-shot 中文示例音频
`asset/zero_shot_prompt.wav` 及其转录文本经前端提取（`--frontend-only` / `--prompt-speech-output`）生成，
并非随模型发布。中文样本（含港/台繁体）使用 `zs`，其他语言与非中文混排样本使用 `xl`，
`instruct` 样本使用同一音色并附加指令。

### 说明

- `--llm-only` 速度更快，但不产生 Flow/DiT 统计；此时将这些 tensor 量化为 `IQ1_*`/`IQ2_*`/`IQ3_*` 会失败。
- 校准文本越多、越有代表性，IQ 质量越好；请使用与目标语音相同语言的文本。
- `-F` 与 `-C` 文件按 UTF-8 读取且不做转码；GBK/UTF-16 语料请先转换。

## Server 工具（`tools/server`）
可执行文件名：`cosyvoice-server`

> 客户端断开连接时，推理会尽快停止。

服务端有**两种运行模式**：

| 模式 | 选择方式 | 说明 |
|------|----------|------|
| **WebUI**（默认） | 不加 `--api`，或显式加 `--webui` | 提供完整的 Web 界面，支持模型/音色管理、TTS 生成、音色提取等功能。 |
| **API** | 加 `--api` | 无界面 OpenAI Speech 兼容 API 服务。 |

默认模式为 `WebUI`（除非使用 `COSYVOICE_SERVER_DEFAULT_MODE=API` 编译）。当默认模式为 API 但命令行参数不足以启动 API 时，服务会自动回退到 WebUI 模式而非报错退出。

### 快速开始

#### WebUI 模式（默认）
```bash
# 不带参数直接启动——WebUI 会在网页端提供模型加载功能
cosyvoice-server

# 预加载模型和音色
cosyvoice-server \
  --model model.gguf \
  --voice-prompt alloy=prompt_alloy.gguf \
  --host 0.0.0.0 \
  --port 8080
```

在浏览器中打开 http://127.0.0.1:8080。如果未指定 `--model`，WebUI 会在首页提供模型加载面板。

#### API 模式
```bash
cosyvoice-server \
  --model model.gguf \
  --voice-prompt alloy=prompt_alloy.gguf \
  --served-model-name cosyvoice-3 \
  --api-key sk-local-demo \
  --host 0.0.0.0 \
  --port 8080 \
  --api
```

### WebUI 功能特性

WebUI 是一个现代化的单页应用，提供以下功能：

#### 认证与授权
- **API Key 登录**：当服务端配置了 `--api-key`，访问 WebUI 时会先展示一个美观的登录页面，输入 API Key 后方可进入。
- **Cookie 会话**：一次认证后，浏览器会保存会话 cookie，页面刷新无需重复登录。

#### 模型管理
- **运行时加载模型**：输入 `.gguf` 文件路径，选择后端和线程数，点击「Load Model」加载。
- **卸载模型**：释放模型内存，无需重启服务端；若有正在进行的合成会先停止并等待在途请求结束。
- **参数配置**：LLM/DiT KV cache 类型、buffer 策略、最大 LLM 长度、Flash Attention 与权重融合开关、加载期强制 F32 累加掩码、DiT KV cache 槽位数——可在加载前配置。
- **运行时 F32 累加控制**：加载模型后，可勾选 LLM / Flow / HiFT / Attention / Flash Attention 并点击 **Apply Force F32**，立即对之后新建的计算图更新模型级掩码（已有和正在执行的图不受影响）。加载期掩码默认继承服务端 `--force-f32` 的值。
- **严格 seed 模式**：在 Advanced Model Config 面板中切换严格 seed 遵循（相同 sampler seed 生成完全一致的音频）；初始值反映服务端 `--strict-seed`，在下一次加载模型时生效。
- **动态后端选择**：启动时自动探测可用的 GGML 后端（Auto / CPU / CUDA / Vulkan / Metal）。

#### 音色管理
- **从 `.gguf` prompt speech 注册**：输入名称和预提取的 `prompt_speech.gguf` 文件路径。
- **从音频文件提取**：上传音频文件（文件选择或拖拽），输入参考文本，提取音色——需要 ONNX 前端模型。
- **麦克风录音提取**：在浏览器中直接录音，可视化波形裁剪后提取音色嵌入。
- **音频裁剪器**：可视化波形，支持起点/终点标记进行精确裁剪。
- **保存音色**：将已注册音色的 prompt speech 导出为 `.gguf` 文件。
- **删除音色**：从服务端移除已注册的音色。
- **持久化状态**：音色名称和参数通过 `localStorage` 在页面刷新间保持。

#### TTS 生成
- **文本输入**：可选择音色、模式（zero-shot / instruct / cross-lingual）和输出格式。
- **流式 TTS**：开启流式模式后，音频块到达时即可渐进播放。可配置每个块的 token 数。
- **停止生成**：生成过程中显示 Stop 按钮，点击即可中止合成（已流出的音频保留，可继续播放/下载）。
- **高级采样控制**：temperature、top-k、top-p、重复惩罚窗口、tau-r、随机种子（支持锁定）。
- **Instruct 模式**：输入指令控制说话风格（需要模型支持 instruct）。
- **音频播放**：生成的音频直接在浏览器中播放，配有波形可视化。流式模式使用 MediaSource 实现真正的渐进式播放。
- **下载**：保存生成的音频文件。
- **历史记录**：最近最多 20 条生成记录，可点击回放或重新下载。
- **多格式输出**：`wav`、`mp3`、`flac`、`opus`、`aac`、`m4a`、`pcm`（可用格式取决于 FFmpeg 运行时）。通过 WebUI 浏览器播放流式音频需要 MP3、Opus、AAC 或 FLAC（MediaSource API 不支持 WAV 渐进播放；通过 API 的 WAV 流式可通过分块传输加占位头实现）。
- **主题切换**：亮色/暗色模式，通过 `localStorage` 持久化。

#### 拖拽支持
- 音频文件可直接拖入提取标签页或音色注册区域。

### 核心启动参数

| 参数 | 说明 |
|------|------|
| `--help, -h` | 显示帮助并退出。 |
| `--model, -m <file>` | CosyVoice 模型文件（`.gguf`）。 |
| `--backend-path <dir>` | GGML backend 所在目录。如果不指定，默认加载程序所在目录的 GGML 后端。 |
| `--backend <name>` | GGML 后端设备名（如 `cpu`、`cuda0`、`mtl0`；用 `cosyvoice-cli --list-backends` 查看本机实际可用的名字）。默认 `auto`（自动选择最佳后端）。与 `--cpu`/`--cuda` 互斥。 |
| `--cpu` | 使用 CPU 后端（等价于 `--backend cpu`）。与 `--cuda`/`--backend` 互斥。 |
| `--cuda` | 使用 CUDA 后端（等价于 `--backend cuda0`）。与 `--cpu`/`--backend` 互斥。 |
| `--simd-level <auto\|scalar\|sse42\|avx\|avx2\|avx10-256\|avx512>` | CPU DSP SIMD 层级封顶（仅 x86-64）。`scalar` 运行时禁用 SIMD；更高的层级放行该级及以下全部层级。默认：`auto`（或环境变量 `COSYVOICE_SIMD_LEVEL`）。非 x86 构建无此选项。 |
| `--served-model-name <name>` | API/WebUI 对外模型名。如果省略，优先使用 `cosyvoice_get_architecture()` 返回的模型架构名；否则从文件名推导。 |
| `--host <host>` | 监听地址，默认 `127.0.0.1`。 |
| `--port <port>` | 监听端口，默认 `8080`。 |
| `--api-key <key>` | 要求所有 API 请求（`POST /v1/audio/speech` 等）包含 `Authorization: Bearer <key>`。同时**保护 WebUI**：访问 WebUI 时会展示登录页面，需输入同样的 API Key 后方可进入。 |

### 模式选择

| 参数 | 说明 |
|------|------|
| `--webui` | 启动 WebUI 模式（默认；`--model` 和音色映射可选）。与 `--api` 互斥。 |
| `--api` | 启用 OpenAI 兼容 API 模式。`--api` 需要 `--model` 和 `--voice-prompt`。与 `--webui` 互斥。 |

### 音色映射

| 参数 | 说明 |
|------|------|
| `--voice-prompt <voice=prompt_speech.gguf>` | 将一个 `voice` 名映射到一个 `prompt_speech` 文件（可重复传入）。 |
| `--voice <voice>` | 单音色模式的音色名，默认 `alloy`。 |
| `--prompt-speech <file>` | 单音色模式的 prompt speech 文件（与 `--voice` 配合使用，等价于 `--voice-prompt alloy=file`）。 |

**API 模式**下至少需要一个音色映射。**WebUI 模式**下音色映射可选——可以在运行时通过界面注册。

### WebUI 前端模型参数

这些参数指向 ONNX 模型文件，用于音色提取（从音频文件或麦克风录音）：

| 参数 | 说明 |
|------|------|
| `--frontend-model <dir>` | 前端 ONNX 模型目录。 |
| `--speech-tokenizer <file>` | Speech tokenizer ONNX 模型文件。 |
| `--campplus <file>` | Campplus ONNX 模型文件。 |

如果在启动时提供，WebUI 会自动填入前端配置字段。前端也可以在运行时通过 WebUI 界面加载。

### 运行时调优参数

| 参数 | 说明 |
|------|------|
| `--max-llm-len <value>` | LLM 最大序列长度，默认 `4096`。 |
| `--threads, -j <value>` | CPU 线程数，默认 `0`（硬件并发数）。 |
| `--memory-pool <size>` | 预分配进程级 C++ 容器内存池。支持字节数或 `K`/`M`/`G` 后缀（例如 `4MiB`）；`0` 交给 `COSYVOICE_MEMORY_POOL_BYTES`，`-1` 关闭。默认 `4MiB`（或 `COSYVOICE_MEMORY_POOL_BYTES`，有效时优先）。 |
| `--sched-reserve <frames\|auto\|off>` | 在模型加载时为最坏 mel 长度预留 Flow 调度器与中间缓冲。`auto`/`0` 按 `n_max_seq * token_mel_ratio` 推导；`N > 0` 会截断到该上限；`off` 关闭。默认在 API 模式下为 `auto`，WebUI 模式下关闭（或 `COSYVOICE_SCHED_RESERVE`，有效时优先）。预留失败会导致模型加载失败。配置了 DiT KV cache 时跳过。启用时，启动横幅会按 worker 报告解析后的帧数与估算 MiB。 |
| `--concurrency, -c <value>` | 并发请求槽数，默认 `1`（仅 API 模式；WebUI 模式始终为单槽）。 |
| `--inference-buffer-policy <shared\|balanced\|dedicated>` | 推理缓冲区策略，默认 `dedicated`。 |
| `--llm-kv-cache-type <f32\|f16\|bf16\|f8_e4m3\|q8_0\|q5_1\|q5_0\|q4_1\|q4_0\|k=<type>,v=<type>[,fallback=<type>]>` | LLM KV cache 类型。单一类型（如 `q8_0`）为 K 和 V 使用相同格式。默认 `k=q8_0,v=q4_0,fallback=q8_0`。 |
| `--dit-kv-cache-type <f32\|f16\|bf16\|f8_e4m3\|q8_0\|q5_1\|q5_0\|q4_1\|q4_0\|k=<type>,v=<type>[,fallback=<type>]>` | DiT（flow matching）KV cache 类型。格式同 LLM KV cache。默认 `k=q8_0,v=q4_0,fallback=q8_0`。 |
| `--dit-kv-fixed-slots <value>` | 固定（不可卸载）DiT KV cache 槽位数。每个固定步独占一个设备槽位，映射到扩散步的尾部。默认 `0`（禁用）。 |
| `--dit-kv-offloadable-slots <value>` | 可 CPU 卸载的 DiT KV cache 槽位数。所有可卸载步共享一个设备临时槽位，每个槽位各对应一个 CPU 缓冲区来拷贝 KV。默认 `0`（禁用）。值为 `1` 时归一化为固定槽位；`fixed + offloadable` 会被裁剪到不超过扩散步数。 |
| `--dit-kv-actual-fixed-slots <value>` | 支撑固定 DiT KV 槽位的物理设备槽位数。相邻固定步分组共享一份缓存，减少常驻 DiT KV 内存。`0` = 不共享（每个固定步一个槽位）；裁剪到 `[1, --dit-kv-fixed-slots]`。默认 `0`。 |
| `--dit-kv-actual-offloadable-slots <value>` | 支撑可卸载 DiT KV 槽位的物理 CPU 缓冲区数量。相邻可卸载步分组共享一个缓冲区（组首步拷入、组尾步拷出）。`0` = 不共享；裁剪到 `[1, --dit-kv-offloadable-slots]`。默认 `0`。 |
| `--dit-kv-cache-length <value>` | DiT KV cache 最大序列长度，默认 `0`（自动，为 `max-llm-len * 10`）。 |
| `--diffusion-steps <value>` | 每个 chunk 的流匹配扩散步数。`0`/负数使用模型的 `decoder.diffusion_steps` 元数据（默认 `10`）；上限裁剪到 `50`。 |
| `--llm-flash-attn <0\|1>` | 启用/禁用 LLM Flash Attention。默认 `1`（启用）。 |
| `--flow-flash-attn <0\|1>` | 启用/禁用 Flow/DiT Flash Attention。默认 `1`（启用）。 |
| `--force-f32 <value>` | 默认强制 F32 累加掩码。接受 `none`/`0`、`default`（`attention,flash-attention`，默认）、`all`、逗号分隔的 `llm`、`flow`、`hift`、`attention`、`flash-attention` 列表，或十进制/`0x` 整数掩码；名称不区分大小写，未知名称或未知位会被拒绝。`llm`/`flow`/`hift` 覆盖对应模块整张计算图，并优先于该模块的注意力位；`attention` 仅覆盖非 Flash 注意力的 QK 分数；`flash-attention` 覆盖 Flash Attention。仅控制之后新建计算图的 ggml 累加精度（不改变权重、激活或 KV cache 存储类型）。启动加载的模型使用该掩码；WebUI 的 `/model/load` 可按请求覆盖，`POST /model/force-f32` 可在运行时更新。 |
| `--llm-weight-fusion <0\|1>` | 启用/禁用 LLM 注意力与 gate/up 权重融合。默认 `1`（启用）。 |
| `--dit-weight-fusion <0\|1>` | 启用/禁用 DiT 注意力权重融合。默认 `1`（启用）。 |
| `--stream` | 默认对所有请求启用流式 TTS（WebUI 和 API 模式均生效）。 |
| `--chunk-tokens <value>` | 每个流式块的 token 数。chunk 越小，首包延迟越低，但上下文调度开销越大，RTF 越高；chunk 越大，RTF 越低，但首包延迟越高。默认：模型定义（因模型而异）。 |
| `--seed <value>` | 默认随机种子（当请求未传 seed 时使用）。 |
| `--strict-seed <0\|1>` | 严格保证相同 sampler seed 生成完全一致的音频；关闭可省去一个小的 prefill 通道、速度略快。默认 `1`（启用）。 |

### 采样默认值覆盖（服务级）

| 参数 | 说明 |
|------|------|
| `--temperature <value>` | 采样温度（`> 0`）。 |
| `--top-k <value>` | 采样 top-k（`>= 0`）。 |
| `--top-p <value>` | 采样 top-p（`[0, 1]`）。 |
| `--win-size <value>` | 重复惩罚窗口大小（`> 0`）。 |
| `--tau-r <value>` | 重复惩罚系数（`>= 0`）。 |
| `--min-token-text-ratio <value>` | 最小 token/text 比率（`>= 0`）。 |
| `--max-token-text-ratio <value>` | 最大 token/text 比率（`>= 0`，且不小于 `--min-token-text-ratio`）。 |

### 文本规范化与分片

| 参数 | 说明 |
|------|------|
| `--disable-text-normalization` | 关闭 ICU 文本规范化（仅 `COSYVOICE_NO_ICU=OFF` 时可用）。 |
| `--disable-text-splitting` | 关闭 TTS 中的文本分片。 |
| `--disable-fast-split` | 关闭基于 token 的快速分片。 |

### 输出后处理

| 参数 | 说明 |
|------|------|
| `--disable-fade-in` | 关闭默认的 20 ms 输出淡入。 |

### 日志参数

| 参数 | 说明 |
|------|------|
| `--verbose, -v` | 详细日志（高级采样、内存、完整耗时）。 |
| `--quiet, -q` | 抑制非错误日志。 |

---

### WebUI HTTP API 参考

WebUI 暴露以下 REST 接口，由前端 JavaScript 调用：

#### `GET /`

返回 WebUI HTML 页面，包含服务端注入的配置（可用后端、前端模型路径、API Key 状态等）。当配置了 `--api-key` 且没有有效会话 cookie 时，请求会被重定向到登录页面。

#### `POST /api/auth/login`

用户认证接口，成功后会设置会话 cookie。JSON 请求体：

```json
{"api_key": "sk-local-demo"}
```

成功返回 `200`（设置 `Set-Cookie: cosyvoice_auth_token`），密钥不匹配返回 `401`。此接口始终可访问，不受认证状态限制。

#### `GET /ping`

简单存活检测。返回 `pong`。

#### `GET /backends`

返回可用 GGML 后端的 JSON 数组：
```json
[
  {“name”: “auto”, “description”: “自动选择最佳后端”},
  {“name”: “CPU”, “description”: “…”, “has_device_id”: false},
  {“name”: “CUDA0”, “description”: “…”, “has_device_id”: true}
]
```

#### `GET /formats`

返回支持的音频输出格式名称 JSON 数组：
```json
[“wav”, “pcm”, “mp3”, “flac”, “opus”]
```
具体可用格式取决于链接的 FFmpeg 运行时。

#### `GET /status`

返回服务端状态 JSON：
```json
{
  "status": "ok",
  "model_loaded": true,
  "model": "cosyvoice-3",
  "sample_rate": 24000,
  "strict_seed": true,
  "max_llm_len": 4096,
  "k_cache_type": "Q8_0",
  "v_cache_type": "Q4_0",
  "buffer_policy": "dedicated",
  "llm_use_flash_attn": true,
  "flow_use_flash_attn": true,
  "llm_weight_fusion": true,
  "dit_weight_fusion": true,
  "force_f32_mask": "attention,flash-attention",
  "force_f32_mask_value": 24,
  "model_arch": "cosyvoice3-2512",
  "diffusion_steps": 10,
  "frontend_available": false,
  "speakers": ["alloy", "nova"]
}
```
加载模型后，`force_f32_mask` 为规范化范围列表，`force_f32_mask_value` 为原始位掩码（`1` = LLM，`2` = Flow，`4` = HiFT，`8` = 非 Flash 注意力，`16` = Flash Attention）。

#### `GET /speaker`

返回已注册音色名称的 JSON 数组：
```json
[“alloy”, “nova”]
```

#### `POST /speaker` — 注册音色

支持两种 Content-Type：

**JSON**（从 `.gguf` prompt speech 注册）：
```json
{“type”: “gguf”, “name”: “alloy”, “path”: “/data/prompts/alloy.gguf”}
```

**Multipart**（从音频提取）：
```
POST /speaker?type=extract
Content-Type: multipart/form-data
字段: name, text, audio (文件)
```

成功返回 `200`，名称已存在返回 `409`，未加载模型返回 `503`。

#### `DELETE /speaker/:name`

注销指定音色。成功返回 `200`，音色不存在返回 `404`。

#### `POST /speaker/save`

将音色的 prompt speech 导出为 `.gguf` 文件到服务端磁盘。

JSON 请求体：
```json
{“name”: “alloy”, “path”: “/data/exports/alloy_export.gguf”}
```

#### `POST /tts`

生成语音。JSON 请求体：

```json
{
  "text": "你好，这里是 CosyVoice",
  "voice": "alloy",
  "mode": "zero-shot",
  "response_format": "wav",
  "speed": 1.0,
  "seed": 12345,
  "temperature": 0.8,
  "top_k": 32,
  "top_p": 0.9,
  "win_size": 10,
  "tau_r": 0.2,
  "min_token_text_ratio": 1.0,
  "max_token_text_ratio": 5.0,
  "instruction": "语气温和、平稳。",
  "fadein": true,
  "stream": false,
  "chunk_tokens": 0
}
```

返回原始音频字节，带对应 `Content-Type` 头（`audio/wav`、`audio/mpeg` 等）。

当 `stream` 为 `true`（或服务端以 `--stream` 启动）时，响应以 HTTP 分块传输方式返回。音频块在生成过程中逐步传输。服务端层面对所有输出格式均支持流式。通过 WebUI 使用浏览器播放时，需要 MP3、Opus、AAC 或 FLAC（MediaSource API 不支持 WAV 渐进播放）。当 `stream` 为 `false`（默认）时，完整音频缓存后一次性返回。

#### `POST /tts/stop`

停止当前正在进行的 TTS 生成（仅 WebUI 模式）。对模型槽位发起协作式停止请求，并阻塞等待生成真正停止后返回。流式响应中已传出的音频仍可播放；WebUI 在生成过程中显示 Stop 按钮，中止后已生成的部分保留在历史记录中。

成功返回 `200` 和 `{"success": true}`；未加载模型时返回 `409` 和 `{"error": "No model loaded"}`。

#### `GET /model/defaults`

返回模型默认参数 JSON（字段集因已加载模型而异）：
```json
{
  "max_llm_len": 4096,
  "strict_seed_mode": true,
  "default_llm_weight_fusion": true,
  "default_dit_weight_fusion": true,
  "default_force_f32_mask": 24,
  "default_force_f32_mask_string": "attention,flash-attention",
  "temperature": 1.0,
  "top_k": 50,
  "top_p": 0.9,
  "chunk_tokens": 75,
  "default_dit_k_cache_type": "q8_0",
  "default_dit_v_cache_type": "q4_0",
  "default_dit_kv_fixed_slots": 1,
  "default_dit_kv_offloadable_slots": 0,
  "default_dit_kv_actual_fixed_slots": 0,
  "default_dit_kv_actual_offloadable_slots": 0,
  "default_dit_kv_cache_length": 40960,
  "default_diffusion_steps": 0,
  …
}
```

DiT KV cache 默认值从加载后的生效配置中获取。`chunk_tokens` 反映当前配置值（0 = 模型默认）。`default_force_f32_mask` / `default_force_f32_mask_string` 返回新加载模型继承的服务端 `--force-f32` 默认值。

#### `POST /model/load`

运行时加载模型。JSON 请求体：
```json
{
  "model": "/data/models/cosyvoice-3.gguf",
  "backend": "auto",
  "n_threads": 8,
  "max_llm_len": 4096,
  "buffer_policy": "dedicated",
  "k_cache_type": "q8_0",
  "v_cache_type": "q4_0",
  "llm_use_flash_attn": true,
  "flow_use_flash_attn": true,
  "llm_weight_fusion": true,
  "dit_weight_fusion": true,
  "force_f32_mask": "attention,flash-attention",
  "strict_seed_mode": true,
  "dit_kv_cache_type": "k=q8_0,v=q4_0,fallback=q8_0",
  "dit_kv_fixed_slots": 0,
  "dit_kv_offloadable_slots": 0,
  "dit_kv_actual_fixed_slots": 0,
  "dit_kv_actual_offloadable_slots": 0,
  "dit_kv_cache_length": 0,
  "diffusion_steps": 0,
  "chunk_tokens": 0
}
```

其他字段：
- `llm_use_flash_attn`、`flow_use_flash_attn`：`true`/`false`，Flash Attention 开关。
- `llm_weight_fusion`、`dit_weight_fusion`：`true`/`false`，注意力权重融合开关。缺省为服务端 `--llm-weight-fusion` / `--dit-weight-fusion` 的值；加载时的生效值通过 `GET /status`（`llm_weight_fusion`、`dit_weight_fusion`）返回，`GET /model/defaults` 则以 `default_llm_weight_fusion` / `default_dit_weight_fusion` 返回服务端默认值。该标志在加载时固定——修改需卸载并重新加载模型。
- `force_f32_mask`：可选的加载期 F32 累加掩码。可传与 `--force-f32` 相同语法的字符串，或整数位掩码（`1` LLM、`2` Flow、`4` HiFT、`8` 非 Flash 注意力、`16` Flash Attention）。缺省为服务端 `--force-f32` 的值。响应包含 `force_f32_mask` 与 `force_f32_mask_value`；之后也可通过 `POST /model/force-f32` 在不重新加载的情况下修改。
- 调度器预留不是请求字段：WebUI 加载模型时继承服务端启动时设置的进程级 `--sched-reserve`（或 `COSYVOICE_SCHED_RESERVE`）。WebUI 模式默认不预留，需传入该选项（或有效的 `COSYVOICE_SCHED_RESERVE`）才会启用。预留无法满足时加载失败并返回错误。已加载模型信息与 `GET /status` 会返回 `sched_reserve_frames` 与 `sched_reserve_mib`，server 控制台也会在加载时记录解析结果。
- `strict_seed_mode`：`true`/`false`，严格 seed 遵循开关（相同 sampler seed 生成完全一致的音频）。缺省为服务端 `--strict-seed` 的值；生效值通过 `GET /model/defaults`（`strict_seed_mode`）与 `GET /status`（`strict_seed`）返回。该标志在加载时固定——修改需卸载并重新加载模型。
- `dit_kv_cache_type`：DiT KV cache 类型（格式同 `k_cache_type`）。
- `dit_kv_fixed_slots`：固定 DiT KV cache 槽位数（0 = 禁用）。每个固定步独占一个设备槽位，映射到扩散步尾部。
- `dit_kv_offloadable_slots`：可 CPU 卸载的 DiT KV cache 槽位数（0 = 禁用）。所有可卸载步共享一个设备临时槽位，各配一个 CPU 缓冲区。`1` 归一化为固定槽位；`fixed + offloadable` 裁剪到不超过扩散步数。
- `dit_kv_actual_fixed_slots`：支撑固定槽位的物理设备槽位数（0 = 不共享）；相邻固定步共享一份缓存。裁剪到 `[1, dit_kv_fixed_slots]`。
- `dit_kv_actual_offloadable_slots`：支撑可卸载槽位的物理 CPU 缓冲区数（0 = 不共享）；相邻可卸载步共享一个缓冲区。裁剪到 `[1, dit_kv_offloadable_slots]`。
- `dit_kv_cache_length`：DiT KV cache 最大序列长度（0 = 自动，为 `max_llm_len * 10`）。
- `diffusion_steps`：流匹配扩散步数。`0`/负数沿用模型的 `decoder.diffusion_steps` 元数据（默认 `10`）；正数裁剪到上限 `50`。响应中包含实际生效的 `diffusion_steps`。
- `chunk_tokens`：每个流式块的 token 数（0 = 模型默认）。

#### `POST /model/force-f32`

在运行时更新当前已加载模型的 F32 累加掩码。JSON 请求体：
```json
{"force_f32_mask": "attention,flash-attention"}
```
`force_f32_mask` 可传与 `--force-f32` 相同语法的字符串，或整数位掩码（`1` = LLM，`2` = Flow，`4` = HiFT，`8` = 非 Flash 注意力，`16` = Flash Attention）；未知名称或未知位会被拒绝。成功返回 `200` 和 `{"success": true, "force_f32_mask": "...", "force_f32_mask_value": N}`。未加载模型返回 `409`；非法 JSON、缺少字段或值无效返回 `400`，此时当前掩码保持不变。

该设置由所有 worker 槽位和复制的上下文共享，仅对调用之后新建的计算图生效——已有和正在执行的图不受影响；相关掩码位变化时 LLM 缓存图会重建。它只控制 ggml 累加精度，不改变权重、激活或 KV cache 存储类型。`/v1/audio/speech` 有意不提供按请求覆盖字段，以避免并发请求竞争修改模型级共享状态。

#### `POST /model/unload`

卸载当前模型（无需 JSON 请求体）。若有正在进行的 TTS 生成，服务端会先发出停止请求，并等待所有在途 `/tts` 请求（包括流式 provider）结束后再释放模型资源。

#### `GET /frontend/model`

返回当前前端 ONNX 模型配置 JSON。

#### `POST /frontend/model/load`

运行时加载前端 ONNX 模型。JSON 请求体：
```json
{
  “speech_tokenizer”: “/data/models/speech_tokenizer.onnx”,
  “campplus”: “/data/models/campplus.onnx”
}
```

#### `POST /frontend/model/unload`

卸载前端 ONNX 模型。

---

### API 模式端点（OpenAI 兼容）

- `GET /healthz`
- `GET /v1/models`
- `POST /v1/audio/speech`

鉴权行为：
- 传入 `--api-key`：请求必须包含 `Authorization: Bearer <api_key>`。
- 不传 `--api-key`：不做鉴权。

#### 语音请求行为（`POST /v1/audio/speech`）：
- 必填字段：`model`、`input`、`voice`。
- 标准可选字段：`instructions`、`speed`、`response_format`。
- 扩展可选字段：`seed`、`temperature`、`top_k`、`top_p`、`win_size`、`tau_r`、`min_token_text_ratio`、`max_token_text_ratio`、`stream`（布尔值）、`chunk_tokens`（uint32）。
- seed 优先级：请求扩展字段 `seed` > 服务端 `--seed` > 随机 seed。
- 模式自动判定：`instructions` 非空时走 instruct；否则走 zero-shot。
- 支持 `response_format`：`wav`、`pcm`，以及 FFmpeg 后端提供的 `mp3`、`aac`、`flac`、`m4a`、`opus`。
- `m4a` 是本项目的便捷扩展，不属于 OpenAI Speech 标准。
- `wav` 通过音频编码器生成；关闭音频辅助 API 时回退到内部 PCM16 WAV 实现。
- `pcm` 返回原始 16 位小端单声道 PCM 负载。
- 格式不可用时返回错误。
- **流式**：当 `stream` 为 `true`（或服务端以 `--stream` 启动）时，API 返回分块传输响应。每个块包含原始音频字节——无 SSE 帧格式。客户端需读取流直至结束。**API 流式无格式限制**——所有 `response_format` 均可用于流式。WAV 先发送占位头，之后发送原始 PCM16 块。

OpenAI Python 客户端示例：
```python
from openai import OpenAI

client = OpenAI(base_url=”http://127.0.0.1:8080/v1”, api_key=”sk-local-demo”)

audio = client.audio.speech.create(
    model=”cosyvoice-3”,
    voice=”alloy”,
    input=”你好，这里是 cosyvoice-server”,
    instructions=”语气温和、平稳。”,
    response_format=”mp3”,
)

with open(“out.mp3”, “wb”) as f:
    f.write(audio.read())
```

非标准扩展字段（OpenAI SDK `extra_body`）：
- 标准 OpenAI Speech 请求通常使用：`model`、`input`、`voice`，可选 `instructions/speed/response_format`。
- `cosyvoice-server` 额外支持请求级扩展字段：
  - `seed`、`temperature`、`top_k`、`top_p`、`win_size`、`tau_r`、`min_token_text_ratio`、`max_token_text_ratio`
  - `stream`（布尔值）：启用流式 TTS。
  - `chunk_tokens`（uint32）：每个流式块的 token 数（0 = 模型默认）。

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="sk-local-demo")

# 非流式请求，带采样覆盖
audio = client.audio.speech.create(
    model="cosyvoice-3",
    voice="alloy",
    input="你好，这里是 cosyvoice-server",
    response_format="wav",
    extra_body={
        "seed": 123,
        "temperature": 0.8,
        "top_k": 32,
        "top_p": 0.9,
        "win_size": 10,
        "tau_r": 0.2,
        "min_token_text_ratio": 1.0,
        "max_token_text_ratio": 5.0,
    },
)

with open("out.wav", "wb") as f:
    f.write(audio.read())

# 流式请求（手动读取原始流）
import httpx
response = httpx.post(
    "http://127.0.0.1:8080/v1/audio/speech",
    json={
        "model": "cosyvoice-3",
        "voice": "alloy",
        "input": "你好，这里是流式 TTS",
        "response_format": "mp3",
        "stream": True,
    },
    headers={"Authorization": "Bearer sk-local-demo"},
)
with open("out.mp3", "wb") as f:
    for chunk in response.iter_bytes():
        f.write(chunk)
```

校验规则：
- `seed`：uint32（`[0, 4294967295]`）
- `temperature`：`> 0`
- `top_k`：`>= 0`
- `top_p`：`[0, 1]`
- `win_size`：`> 0`
- `tau_r`：`>= 0`
- `min_token_text_ratio`：`>= 0`
- `max_token_text_ratio`：`>= 0` 且同时设置时 `>= min_token_text_ratio`
- `stream`：布尔值
- `chunk_tokens`：uint32（`[0, 4294967295]`）

校验失败时返回 OpenAI 风格 `400` 错误对象。

### 请求/响应格式处理

两种模式（WebUI 和 API）共享相同的音频编码逻辑：

| 格式 | Content-Type | 后端 |
|------|-------------|------|
| `wav` | `audio/wav` | 音频编码器或内部 PCM16 WAV 回退 |
| `pcm` | `audio/L16` | 原始 PCM16 小端字节 |
| `mp3` | `audio/mpeg` | FFmpeg 编码器（运行时决定） |
| `flac` | `audio/flac` | FFmpeg 编码器（运行时决定） |
| `opus` | `audio/opus` | FFmpeg 编码器（运行时决定） |
| `aac` | `audio/aac` | FFmpeg 编码器（运行时决定） |
| `m4a` | `audio/mp4` | FFmpeg 编码器（运行时决定） |

### 辅助脚本

#### `tools/server/synthesize_via_api.py`

直接使用 OpenAI SDK，自动将扩展参数放入 `extra_body`。

依赖安装：`pip install openai`

标准请求示例：
```bash
python tools/server/synthesize_via_api.py \
  --base-url http://127.0.0.1:8080 \
  --model cosyvoice-3 \
  --voice alloy \
  --text “你好，这里是 API” \
  --response-format wav \
  --output out.wav
```

批量生成（单进程顺序请求）：
```bash
python tools/server/synthesize_via_api.py \
  --base-url http://127.0.0.1:8080 \
  --model cosyvoice-3 \
  --voice alloy \
  --text “批量请求示例” \
  --response-format wav \
  --output samples/out.wav \
  --requests 5
```

带扩展字段示例：
```bash
python tools/server/synthesize_via_api.py \
  --base-url http://127.0.0.1:8080 \
  --model cosyvoice-3 \
  --voice alloy \
  --text “带采样扩展参数的请求” \
  --response-format wav \
  --seed 123 \
  --temperature 0.8 \
  --top-k 32 \
  --top-p 0.9 \
  --win-size 10 \
  --tau-r 0.2 \
  --min-token-text-ratio 1.0 \
  --max-token-text-ratio 5.0
```

流式请求（实时播放，需安装 pyaudio）：
```bash
python tools/server/synthesize_via_api.py \
  --base-url http://127.0.0.1:8080 \
  --model cosyvoice-3 \
  --voice alloy \
  --text "流式 TTS 演示" \
  --response-format wav \
  --stream
```

流式相关选项：
- `--stream`：启用流式 TTS。WAV 格式通过 pyaudio 实时播放，其他格式渐进保存。
- `--chunk-tokens <value>`：每个流式块的 token 数（0 = 模型默认）。
- `--no-play`：即使启用 `--stream` 也禁用实时播放（用于将流式输出保存到文件）。

## CLI 工具（`tools/cli`）
可执行文件名：`cosyvoice-cli`

> 推理过程中按 `Ctrl+C` 可中断合成（尽快停止）。

查看帮助：
```bash
cosyvoice-cli --help
```

### A）使用已有 prompt_speech 做 TTS
```bash
cosyvoice-cli \
  --model model.gguf \
  --prompt-speech prompt_speech.gguf \
  --text "Hello from CosyVoice" \
  --output out.wav
```

### B）前端 + TTS 一体流程（运行时提取 prompt_speech）
```bash
cosyvoice-cli \
  --model model.gguf \
  --speech-tokenizer speech_tokenizer.onnx \
  --campplus campplus.onnx \
  --prompt-audio ref.wav \
  --prompt-text "参考语音文本" \
  --text "target text" \
  --output out.wav
```

### C）仅前端模式（只生成 prompt_speech）
```bash
cosyvoice-cli \
  --frontend-only \
  --speech-tokenizer speech_tokenizer.onnx \
  --campplus campplus.onnx \
  --prompt-audio ref.wav \
  --prompt-text "参考语音文本" \
  --prompt-speech-output prompt_speech.gguf
```

### D）交互模式（REPL）
```bash
cosyvoice-cli \
  --model model.gguf \
  --prompt-speech prompt_speech.gguf \
  --interactive
```

当同时未提供 `--text` 和 `--output` 时，会自动进入交互模式。
在 `> ` 提示符下输入文本即可合成，或使用斜杠命令：

- `/play [code]`：播放缓存音频（需要音频支持；`COSYVOICE_CLI_NO_PLAYBACK=ON` 时不可用）。按 `Ctrl+C` 可停止播放。
- 在 TTS 生成过程中按 `Ctrl+C` 可通过 stop-request API 优雅地停止合成——终止点之前的输出仍然有效。
- `/save <file> [code]`：保存缓存音频到文件。
- `/list`：列出缓存音频。
- `/query [code]`：查看音频详情。
- `/delete [code]`：删除缓存音频。
- `/clear`：清空缓存。
- `/seed [value]`：显示或设置下一次 seed。
- `/seed-policy <auto|fixed|random>`：显示或设置 seed 策略。
- `/force-f32 [value]`：显示当前 F32 累加掩码，或应用新掩码（语法同 `--force-f32`；非法值会被拒绝且不修改当前掩码）。
- `/stream`：切换流式播放（生成过程中渐进播放音频）。
- `/chunk-tokens [value]`：显示或设置每个流式块的 token 数。
- `/help`：显示命令列表。
- `/exit`：退出交互模式，`Ctrl+C` 也可以退出。

每次合成成功会打印统计行：流式显示从请求开始到首个音频块的耗时（`first-packet`），非流式显示整句耗时（`total`）：

```
Generated audio 3 (4.20s, rtf=0.85, first-packet=312.4ms), seed=42.
Generated audio 4 (4.20s, rtf=0.85, total=3570.0ms), seed=42.
```

当省略 `[code]` 时，默认使用最近一次合成的音频。

### 参数说明

核心参数：
- `--help, -h`：显示帮助并退出。
- `--interactive`：进入交互式 REPL 模式。
- `--model, -m <file>`：TTS 使用的 CosyVoice 模型文件（`.gguf`）。
- `--backend-path <dir>`：GGML backend 所在目录。如果不指定此选项，将默认加载程序所在目录的 GGML 后端。
- `--backend <name>`：GGML 后端设备名（如 `cpu`、`cuda0`、`mtl0`；用 `cosyvoice-cli --list-backends` 查看本机实际可用的名字）。默认 `auto`（自动选择最佳后端）。与 `--cpu`/`--cuda` 互斥。
- `--cpu`：使用 CPU 后端（等价于 `--backend cpu`）。与 `--cuda`/`--backend` 互斥。
- `--cuda`：使用 CUDA 后端（等价于 `--backend cuda0`）。与 `--cpu`/`--backend` 互斥。
- `--list-backends`：列出运行时发现的 GGML 后端（即实际从可执行文件所在目录或 `--backend-path` 加载到的那些）后退出。打印出的名字正是 `--backend` 接受的值，可用来确认 GGML 库放对了位置且版本足够新；Server 侧通过 `GET /backends` 提供同样的列表。
- `--simd-level <auto|scalar|sse42|avx|avx2|avx10-256|avx512>`：CPU DSP SIMD 层级封顶（仅 x86-64）。`scalar` 运行时禁用 SIMD，无需重编；更高的层级放行该级及以下全部层级。默认：`auto`（或环境变量 `COSYVOICE_SIMD_LEVEL`）。同样作用于 `--frontend-only` 的前端 DSP 路径。非 x86 构建无此选项。
- `--text, -t <text>`：待合成文本。
- `--output, -o <file>`：输出音频文件路径。
  - 常规构建：输出格式由文件扩展名决定。
  - `COSYVOICE_NO_AUDIO=ON`：输出始终为 WAV。
- `--speed, -s <value>`：语速倍率，默认 `1.0`，必须大于 `0`。
- `--seed <value>`：采样与内部噪声生成的随机种子，必须是无符号 32 位整数；默认随机。
- `--seed-policy <auto|fixed|random>`：seed 策略。`auto` 表示给出 `--seed` 时按 `fixed`、否则按 `random`。默认 `auto`。`--frontend-only` 模式下忽略（会打印警告）。
- `--strict-seed <0|1>`：严格保证相同 sampler seed 生成完全一致的音频，代价是多一次较小的 prefill 通道；关闭后 prefill 略快，但不再严格保证 seed 可复现。默认 `1`（启用）。
- `--max-llm-len <value>`：LLM 最大输入 token 数（`n_max_seq`），默认 `4096`，必须为正整数。
- `--threads, -j <value>`：模型推理使用的 CPU 线程数，必须是无符号 32 位整数；默认 `0`（使用当前硬件并发数）。
- `--memory-pool <size>`：为内部 C++ 容器预分配进程级内存池。接受字节数或 `K`/`M`/`G` 二进制后缀（如 `4MiB`）；`0` 交给 `COSYVOICE_MEMORY_POOL_BYTES`，`-1` 关闭。默认 `4MiB`（或环境变量，有效时优先）。在运行时初始化时生效（早于模型加载）；`--list-backends` 与 `--frontend-only` 下忽略。
- `--sched-reserve <frames|auto|off>`：在模型加载时为最坏 mel 长度预留 Flow 调度器与中间缓冲。`auto`/`0` 按 `n_max_seq * token_mel_ratio` 推导；`N > 0` 会截断到该上限；`off` 关闭预留。默认关闭（或 `COSYVOICE_SCHED_RESERVE` 环境变量，有效时优先）。仅在加载模型时生效；`--list-backends` 与 `--frontend-only` 下忽略。预留失败会导致模型加载失败；配置了 DiT KV cache 时跳过预留。启用时，CLI 会在模型信息中打印 `sched_reserve` 行（帧数与估算 MiB）；使用 `--sched-reserve off` 可去除该行。
- `--llm-kv-cache-type <f32|f16|bf16|f8_e4m3|q8_0|q5_1|q5_0|q4_1|q4_0|k=<type>,v=<type>[,fallback=<type>]>`：LLM KV cache 类型。单一类型（如 `q8_0`）为 K 和 V 使用相同格式。可使用独立 K/V 类型（如 `k=q8_0,v=q4_0`）指定不同格式。默认 `k=q8_0,v=q4_0,fallback=q8_0`。16 位存储优先用 `f16`（尾数更多、后端支持更广）；仅当模型激活值过大导致 `f16` 溢出时才用 `bf16`，以精度换取 fp32 级动态范围。
- `--inference-buffer-policy <shared|balanced|dedicated>`：推理缓冲区策略。仅在交互模式下生效；非交互模式始终使用 `shared` 以最小化内存占用并获得最快的单次合成速度。默认 `dedicated`。
- `--mode <zero-shot|instruct|cross-lingual>`：TTS 模式。默认按 `--instruction` 自动判定。
- `--instruction, -i <text>`：instruct 模式指令文本。
- `--dit-kv-cache-type <f32|f16|bf16|f8_e4m3|q8_0|q5_1|q5_0|q4_1|q4_0|k=<type>,v=<type>[,fallback=<type>]>`：DiT KV cache 类型（仅交互模式）。格式同 `--llm-kv-cache-type`。默认 `k=q8_0,v=q4_0,fallback=q8_0`。
- `--dit-kv-fixed-slots <value>`：固定（不可卸载）DiT KV cache 槽位数（仅交互模式）。每个固定步独占一个设备槽位，映射到扩散步尾部。默认 `0`（禁用）。
- `--dit-kv-offloadable-slots <value>`：可 CPU 卸载的 DiT KV cache 槽位数（仅交互模式）。所有可卸载步共享一个设备临时槽位，每槽各对应一个 CPU 缓冲区。默认 `0`（禁用）。值为 `1` 归一化为固定槽位；`fixed + offloadable` 裁剪到不超过扩散步数。
- `--dit-kv-actual-fixed-slots <value>`：支撑固定 DiT KV 槽位的物理设备槽位数（仅交互模式）。相邻固定步分组共享一份缓存，减少常驻 DiT KV 内存。`0` = 不共享；裁剪到 `[1, --dit-kv-fixed-slots]`。默认 `0`。
- `--dit-kv-actual-offloadable-slots <value>`：支撑可卸载 DiT KV 槽位的物理 CPU 缓冲区数（仅交互模式）。相邻可卸载步分组共享一个缓冲区。`0` = 不共享；裁剪到 `[1, --dit-kv-offloadable-slots]`。默认 `0`。
- `--dit-kv-cache-length <value>`：DiT KV cache 最大序列长度（仅交互模式）。默认 `0`（自动，为 `max-llm-len * 10`）。
- `--diffusion-steps <value>`：每个 chunk 的流匹配扩散步数。`0`/负数使用模型的 `decoder.diffusion_steps` 元数据（默认 `10`）；上限裁剪到 `50`。
- `--stream`：在交互模式下启用流式播放（生成过程中渐进播放音频）。
- `--chunk-tokens <value>`：每个流式块的 token 数（仅交互模式）。chunk 越小，首包延迟越低，但上下文调度开销越大，RTF 越高；chunk 越大，RTF 越低，但首包延迟越高。默认：模型定义。
- `--llm-flash-attn <0|1>`：启用/禁用 LLM Flash Attention。默认 `1`（启用）。
- `--flow-flash-attn <0|1>`：启用/禁用 Flow/DiT Flash Attention。默认 `1`（启用）。
- `--force-f32 <value>`：应用于之后新建计算图的 F32 累加掩码。接受 `none`/`0`、`default`（`attention,flash-attention`，默认）、`all`、逗号分隔的 `llm`、`flow`、`hift`、`attention`、`flash-attention` 列表，或十进制/`0x` 整数掩码；名称不区分大小写，未知名称或未知位会被拒绝。`llm`/`flow`/`hift` 覆盖对应模块整张计算图，并优先于该模块的注意力位；`attention` 仅覆盖非 Flash 注意力的 QK 分数；`flash-attention` 覆盖 Flash Attention。仅影响 ggml 累加精度（权重、激活与 KV cache 存储类型不变）。模型加载后生效；交互模式下可通过 `/force-f32` 在运行时更新。`--frontend-only` 与 `--list-backends` 下忽略（会打印警告）。
- `--llm-weight-fusion <0|1>`：启用/禁用兼容的 LLM attention q/k/v 与 gate/up 权重融合。默认 `1`（启用）。仅在加载模型时生效；`--frontend-only` 与 `--list-backends` 下忽略。CPU 原地加载时跳过融合；参见 `COSYVOICE_NO_MMAP_ZEROCOPY`。`COSYVOICE_LLM_WEIGHT_FUSION=0` 仍会强制禁用。
- `--dit-weight-fusion <0|1>`：启用/禁用兼容的 DiT attention q/k/v 权重融合。默认 `1`（启用）。仅在加载模型时生效；`--frontend-only` 与 `--list-backends` 下忽略。CPU 原地加载时跳过融合；参见 `COSYVOICE_NO_MMAP_ZEROCOPY`。`COSYVOICE_DIT_WEIGHT_FUSION=0` 仍会强制禁用。

采样覆盖参数：
- `--temperature <value>`：采样温度，必须 `> 0`。
- `--top-k <value>`：top-k 采样大小，必须 `>= 0`。
- `--top-p <value>`：top-p 采样阈值，必须在 `[0, 1]`。
- `--win-size <value>`：重复惩罚窗口大小，必须 `> 0`。
- `--tau-r <value>`：重复惩罚系数，必须 `>= 0`。
- `--min-token-text-ratio <value>`：最小 token/text 比率，必须 `>= 0`。
- `--max-token-text-ratio <value>`：最大 token/text 比率，必须 `>= 0`，且在与 `--min-token-text-ratio` 同时设置时不能更小。

日志参数：
- `--verbose, -v`：显示完整运行信息（上下文、高级采样、内存、完整耗时）。
- `--quiet, -q`：抑制非错误日志输出。
- `--quiet` 与 `--verbose` 不能同时使用。

前端参数（仅在启用前端构建时可用，即 `COSYVOICE_NO_FRONTEND=OFF`）：
- `--frontend-only`：仅运行前端，保存 `prompt_speech` 后退出。
- `--speech-tokenizer <file>`：前端 speech tokenizer ONNX 文件。
- `--campplus <file>`：前端 campplus ONNX 文件。
- `--prompt-audio <file>`：前端参考音频。
  - 若使用 `COSYVOICE_NO_AUDIO=ON` 构建，则改用：
    - `--prompt-audio-16k <16k_pcm_file>`：16 kHz float PCM 文件。
    - `--prompt-audio-24k <24k_pcm_file>`：24 kHz float PCM 文件。
- `--prompt-text <text>`：参考音频对应文本。
- `--prompt-speech-output <file>`：将生成的 `prompt_speech` 保存到文件。

提示源相关参数：
- `--prompt-speech <file>`：直接使用已保存的 `prompt_speech` 文件。
- 提示源二选一：
  - 使用 `--prompt-speech`，或
  - 提供前端输入（`--speech-tokenizer`、`--campplus`、音频输入，以及按模式要求是否提供 `--prompt-text`）。
- 同时传入 `--prompt-speech` 和前端输入会报错。
- 典型复用流程：先用 `--frontend-only` 生成并保存 `prompt_speech.gguf`，后续合成时直接用 `--prompt-speech`。

文本规范化：
- `--disable-text-normalization`：关闭分词前 ICU 文本规范化。
- 该选项仅在启用 ICU 时可用（`COSYVOICE_NO_ICU=OFF`）。
- `--disable-text-splitting`：关闭合成前的文本分片。
- `--disable-fast-split`：关闭基于 token 的快速分片合成。
- `--disable-fade-in`：关闭默认的 20 ms 输出淡入。

运行日志：
- 模型加载前会先打印基础请求信息（模型路径、模式、提示源、输出路径、语速、解析后的 CPU 线程数、seed 来源）。
- 模型加载阶段会显示转圈动画（`| / - \\`）。
- 后端信息现在包含 UMA（统一内存架构）检测结果和生效的缓冲策略。UMA 检测结果仅作信息展示，不会改变缓冲策略。
- 默认输出为简洁分区样式。
- `--verbose` 显示完整运行细节（含上下文/内存明细与完整阶段耗时）。
- `--quiet` 不显示运行信息和耗时（错误信息仍会输出）。
- 采样参数会在同一行显示来源，例如：`temperature : 1.0000 (model default)`。
- `--verbose` 下内存显示的是生成后值，并附带相对生成前快照的增量（delta）。

必填与可选：
- 常规 TTS 必填：`--model`、`--text`、`--output`，以及一个提示源（`--prompt-speech` 或前端输入）。
- `--frontend-only` 必填：`--speech-tokenizer`、`--campplus`、音频输入、`--prompt-speech-output`。
- 可选参数默认值来自 CLI 或模型元数据：
  - CLI 默认：`--speed=1.0`、`--max-llm-len=4096`、`--threads=0`（硬件并发数）、`--llm-kv-cache-type=k=q8_0,v=q4_0,fallback=q8_0`、`--mode=auto`、`--memory-pool=4MiB`（或 `COSYVOICE_MEMORY_POOL_BYTES`）、`--sched-reserve=off`（或 `COSYVOICE_SCHED_RESERVE`）、`--force-f32=default`（`attention,flash-attention`）、`--llm-weight-fusion=1`、`--dit-weight-fusion=1`。
  - 采样默认（`temperature/top_k/top_p/win_size/tau_r/token-text ratio`）来自模型配置，未传参数时不变。

## CLI 快速索引

### 不同场景的必填参数

| 场景 | 必填 |
|---|---|
| 使用已有 prompt_speech 做 TTS | `--model`、`--prompt-speech`、`--text`、`--output` |
| 前端 + TTS 一体流程 | `--model`、`--speech-tokenizer`、`--campplus`、`--prompt-audio`（或 `--prompt-audio-16k` + `--prompt-audio-24k`）、`--text`、`--output` |
| 仅前端 | `--frontend-only`、`--speech-tokenizer`、`--campplus`、音频输入、`--prompt-speech-output` |
| 交互模式 | `--model`、一个提示源，无需 `--text`/`--output` |

### 默认值速查

| 选项 | 默认值 | 来源 |
|---|---|---|
| `--mode` | `auto` | CLI |
| `--speed` | `1.0` | CLI |
| `--max-llm-len` | `4096` | CLI |
| `--threads` | `0`（硬件并发数） | CLI |
| `--memory-pool` | `4MiB`（或 `COSYVOICE_MEMORY_POOL_BYTES`） | CLI |
| `--sched-reserve` | 关闭（或 `COSYVOICE_SCHED_RESERVE`） | CLI |
| `--llm-kv-cache-type` | `k=q8_0,v=q4_0,fallback=q8_0` | CLI |
| `--inference-buffer-policy` | `dedicated`（交互模式）/ `shared`（非交互模式） | CLI |
| `--seed` | 随机 | 运行时 |
| `--strict-seed` | `1`（启用） | CLI |
| `--simd-level` | `auto`（或 `COSYVOICE_SIMD_LEVEL`） | CLI |
| `--stream` | `false` | CLI |
| `--chunk-tokens` | 模型定义 | 模型 |
| `--dit-kv-cache-type` | `k=q8_0,v=q4_0,fallback=q8_0` | CLI |
| `--dit-kv-fixed-slots` | `0`（禁用） | CLI |
| `--dit-kv-offloadable-slots` | `0`（禁用） | CLI |
| `--dit-kv-actual-fixed-slots` | `0`（不共享） | CLI |
| `--dit-kv-actual-offloadable-slots` | `0`（不共享） | CLI |
| `--dit-kv-cache-length` | `0`（自动，`max-llm-len * 10`） | CLI |
| `--diffusion-steps` | `0`（取模型 `decoder.diffusion_steps` 元数据，默认 `10`；上限 `50`） | CLI |
| `--llm-flash-attn` | `1`（启用） | CLI |
| `--flow-flash-attn` | `1`（启用） | CLI |
| `--force-f32` | `default`（`attention,flash-attention`） | CLI |
| `--llm-weight-fusion` | `1`（启用） | CLI |
| `--dit-weight-fusion` | `1`（启用） | CLI |
| `temperature/top_k/top_p/win_size/tau_r/min/max_token_text_ratio` | 模型元数据 | 模型 |

### 常用命令模板

```bash
# 复用 prompt_speech
cosyvoice-cli --model model.gguf --prompt-speech prompt_speech.gguf --text "hello" --output out.wav

# 前端 + TTS 一条命令
cosyvoice-cli --model model.gguf --speech-tokenizer speech_tokenizer.onnx --campplus campplus.onnx --prompt-audio ref.wav --prompt-text "参考文本" --text "目标文本" --output out.wav

# 仅前端（预先生成 prompt_speech）
cosyvoice-cli --frontend-only --speech-tokenizer speech_tokenizer.onnx --campplus campplus.onnx --prompt-audio ref.wav --prompt-text "参考文本" --prompt-speech-output prompt_speech.gguf

# 交互模式
cosyvoice-cli --model model.gguf --prompt-speech prompt_speech.gguf --interactive
```

### 参数校验与模式行为

- `--frontend-only` 必需：`--speech-tokenizer`、`--campplus`、音频输入、`--prompt-speech-output`。
- 常规 TTS 必需：`--model`、`--text`、`--output`，以及一个提示源。
- 未提供 `--prompt-speech` 时：
  - 必须提供前端输入；
  - `zero-shot` 模式下必须提供 `--prompt-text`；
  - `instruct`/`cross-lingual` 模式下 `--prompt-text` 会被忽略。
- `--mode` 行为：
  - `auto`：有 `--instruction` 则用 `instruct`，否则用 `zero-shot`。
  - `instruct` 且缺少 `--instruction`：给出警告并回退到 `zero-shot`。
  - `zero-shot` 且提供 `--instruction`：给出警告并忽略 `--instruction`。
  - 传入未知 mode：给出警告并自动判定模式。
- 若未启用前端（`COSYVOICE_NO_FRONTEND=ON`），则必须使用 `--prompt-speech`。
- 在 `--frontend-only` 模式下，`--seed` 会被接受但忽略（会打印警告）。
- 在 `--frontend-only` 模式下，`--seed-policy` 会被接受但忽略（会打印警告）。
- 在 `--frontend-only` 模式下，`--threads` 会被接受但忽略（会打印警告）。
- 在 `--frontend-only` 模式下，`--memory-pool` 会被接受但忽略（会打印警告）。
- 在 `--frontend-only` 模式下，`--sched-reserve` 会被接受但忽略（会打印警告）。
- 在 `--frontend-only` 模式下，`--llm-weight-fusion` 与 `--dit-weight-fusion` 会被接受但忽略（会打印警告）。
- 在 `--frontend-only` 模式下，`--force-f32` 会被接受但忽略（会打印警告）。
- 在 `--frontend-only` 模式下，采样覆盖参数会被接受但忽略（会打印警告）。
