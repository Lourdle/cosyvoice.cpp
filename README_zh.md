# CosyVoice.cpp

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-blue.svg)]()
[![GitHub Release](https://img.shields.io/github/v/release/Lourdle/cosyvoice.cpp)](https://github.com/Lourdle/cosyvoice.cpp/releases)
[![CI](https://github.com/Lourdle/cosyvoice.cpp/actions/workflows/build-release.yml/badge.svg)](https://github.com/Lourdle/cosyvoice.cpp/actions/workflows/build-release.yml)

语言： [English](README.md) | 简体中文

> 非官方说明：本仓库**与 CosyVoice 官方团队无隶属关系**，也未获得官方背书或维护。本项目是社区开发者发起和维护的 C++/GGML 移植实现。

> **当前状态提示：** 当前 CPU、CUDA、Metal、Vulkan 和 SYCL 后端均可正常运行。用于生产前请先阅读[后端测试情况](#后端测试情况)。

本项目将原始 CosyVoice 项目发布的 Python 推理流程迁移到 C++/GGML，目前主要支持 **CosyVoice3**。

支持 **zero-shot**、**instruct** 和 **cross-lingual** 三种 TTS 模式，同时提供同步输出与**流式输出**（streaming）。前端流水线（speech tokenizer + speaker embedding）可处理参考音频，也可复用预编码的 `prompt_speech` 跳过 ONNX 前端以提升性能。

本项目提供：
- 核心 C/C++ 推理库（`cosyvoice`）
- 命令行合成工具（`cosyvoice-cli`）
- OpenAI Speech 兼容 API 服务，含嵌入式 WebUI（`cosyvoice-server`）
- GGUF 量化工具（`quantize`）
- IQ 量化用的重要性矩阵采集工具（`cosyvoice-imatrix`）

## 功能特性

| 特性 | 说明 |
|---|---|
| **OpenAI Speech API 服务** | 即插即用的 `POST /v1/audio/speech` 端点，支持多音色、鉴权和 CORS——内置 **WebUI** 用于模型/音色管理和 TTS 生成 |
| **WebUI 仪表盘** | 现代化浏览器界面，支持运行时加载/卸载模型、注册音色（GGUF 导入/音频提取/麦克风录音）、TTS 生成（实时播放、历史记录、完整采样控制） |
| **交互式 REPL** | CLI 交互模式，支持 /play、/save、/list、/query、/seed 等斜杠命令 |
| **并发服务** | Server 的 `--concurrency` 参数，支持并行请求处理 |
| **推理中断** | CLI 中按 `Ctrl+C` 或断开 server 连接时尽快停止生成——截止点之前的输出仍然有效 |
| **模型量化** | 内置 `quantize` 工具，支持 Q2_K 到 F16 多种量化格式 |
| **流式 TTS** | 实时语音生成，通过回调逐段交付音频——在完整语句尚未合成完毕前即可开始播放 |
| **DiT KV 缓存** | 流式分块合成时，按扩散步缓存已产出位置的注意力 KV，新块只计算新增位置——可配置固定（设备内存）、可卸载（CPU）、不缓存三种槽位类型 |
| **Flash Attention** | LLM 与 Flow 模块均支持 flash attention（`--llm-flash-attn`、`--flow-flash-attn`），后端支持时可降低显存并加速推理 |
| **内存池** | 预分配进程级 C++ 容器内存池（`--memory-pool`、`COSYVOICE_MEMORY_POOL_BYTES`），降低高负载下的分配器开销 |
| **权重融合** | 加载时融合兼容的 LLM 注意力/MLP 与 DiT 注意力权重（`--llm-weight-fusion`、`--dit-weight-fusion`），减少矩阵乘法次数 |
| **F32 累加精度控制** | 控制新建计算图的 ggml 强制 F32 累加范围（`--force-f32`、`/force-f32`、`POST /model/force-f32`、`cosyvoice_set_force_f32_mask`）；默认仅 Attention 与 Flash Attention，不改变权重、激活或 KV cache 存储类型 |
| **调度器预留** | 加载时预先预留 Flow 调度器与中间缓冲（`--sched-reserve`、`COSYVOICE_SCHED_RESERVE`），避免长流式请求在生成过程中重新分配；预留不足时在加载期直接失败 |
| **分块 Token 控制** | 通过 `--chunk-tokens` 调节流式推理的延迟与开销平衡——较小分块降低首块延迟，较大分块降低 RTF |
| **KV Cache 量化** | 通过 `--llm-kv-cache-type` 降低 LLM 内存占用（f32 / f16 / bf16 / f8_e4m3 / q8_0 / ...）。支持非对称量化，K 和 V 可独立指定类型（如 `k=q8_0,v=q4_0`）。 |
| **Prompt Speech 复用** | 一次编码参考音色，后续合成直接复用，无需再跑 ONNX |
| **音频后端可切换** | 可选 MINIAUDIO（默认）或 FFMPEG，支持 WAV、MP3、AAC、FLAC、OPUS、M4A |
| **UMA 检测** | 检测统一内存架构并报告结果（如 `uma: yes/no`）供参考；不会改变 buffer policy |
| **推理 Buffer 策略** | `shared` / `balanced` / `dedicated` 三种模式，权衡内存与吞吐 |
| **文本拆分与淡入** | 长文本智能拆分与可配置的输出淡入后处理 |
| **多后端支持** | CPU、CUDA、Metal、Vulkan、SYCL（见[后端测试情况](#后端测试情况)） |
| **自适应 SIMD 分派** | CPU DSP 热点按指令集分层编译（标量、SSE4.2、AVX、AVX2+FMA3、AVX-512、AVX10.1），运行时自动选择——见 [docs/SIMD_zh.md](docs/SIMD_zh.md) |
| **跨平台** | Windows (x64/arm64)、Linux (x86_64/arm64)、macOS (arm64) — 均在 CI 中测试 |

## 快速开始

### 预编译发布版 (Releases)

所有平台的发布包都只包含 `cosyvoice` 可执行文件与前端/音频依赖，**不捆绑 GGML**——GGML 从 `llama.cpp` release 获取：

1. 从本仓库的 [Releases 页面](https://github.com/Lourdle/cosyvoice.cpp/releases) 下载 `cosyvoice-cli` 或 `cosyvoice-server`。
2. 下载与硬件和操作系统匹配、且带有兼容 GGML 库的 `llama.cpp` release。
3. 把该 release 中的**全部** GGML 库拷贝到 `cosyvoice` 可执行文件所在目录——`ggml*.dll` / `libggml*.so*` / `libggml*.dylib`，**包含 CPU 变体模块**（`ggml-cpu-<isa>.dll`、`libggml-cpu-<isa>.so`）。后端在运行时从可执行文件所在目录被发现，缺少变体模块会导致二进制没有可用的 CPU 后端。Windows 上还需把同一 release 中的 `libomp.dll` 一并拷贝（GGML CPU 模块链接了它），并安装 VC++ 2015-2022 可再发行组件（`MSVCP140.dll`、`VCRUNTIME140*.dll`）。
4. 在该目录下运行。macOS 上请用 `cp -a`（或直接解压）拷贝 dylib，以保留带版本号的符号链接链——`libggml.dylib` 是指向 `libggml.<版本>.dylib` 的符号链接。

自检方法：运行 `cosyvoice-cli --list-backends`，它会列出实际从该目录加载到的后端，打印出的名字正是 `--backend` 接受的值。如果列表为空、或缺少你要用的 GPU 后端，说明 GGML 库没放对位置或版本太老。

> **系统库：** `audio=FFMPEG` 变体会动态链接 `libav*`/`libswresample`，这些库**不**在发布包内——请把四个库放到可执行文件旁（具体文件名见 `DEPENDENCIES.txt`）。Windows 与 Linux 请用 [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds/releases/latest) 里对应的 FFmpeg 9.1 LGPL 共享版；macOS 请用 [ispysoftware/agentdvr-ffmpeg-build](https://github.com/ispysoftware/agentdvr-ffmpeg-build/releases/tag/v9.1) 的 LGPLv3 共享构建，或直接 `brew install ffmpeg`（9.x，GPLv3 构建），让 dyld 回退到它。ICU 在 Linux 与 Windows 的 `icu=ON` 变体中已捆绑；macOS 上请安装 Homebrew 的 `icu4c`。`no_icu` 变体除 GGML 外无其他依赖。每个压缩包内含一个 `DEPENDENCIES.txt`，记录该次构建实际链接的库名与版本（以及 glibc/libstdc++/macOS 底线），直接查它即可，不必猜测。

> **预编译包：** Linux 制品在 Ubuntu 24.04 上用 Clang 20 构建（glibc 2.39 底线，仅支持 glibc；Alpine 等 musl 系统需从源码构建），macOS 包使用 macOS 26 SDK、部署目标 14.0。FFmpeg 从不捆绑（9.1，LGPL 共享版：Windows/Linux 来自 BtbN，macOS 来自 `ispysoftware/agentdvr-ffmpeg-build` 的 LGPLv3 构建——链接名是主版本 soname，因此 Homebrew 的 `ffmpeg` 9.x 也能满足），ICU 在 Linux 与 Windows 上捆绑（版本记录在 `DEPENDENCIES.txt`）、macOS 上取自 Homebrew。每个制品的具体依赖见其压缩包内的 `DEPENDENCIES.txt`（release notes 中有摘要）。这些限制仅针对预编译制品；从源码构建不受其约束（见[从源码构建](#从源码构建)），但 macOS 上若使用更老的部署目标，仍需提供针对该目标构建的 ONNX Runtime（`COSYVOICE_ORT_VERSION` / `ORT_PREBUILT_DIR`）。

> **预编译 GGML CUDA 后端已知问题（Issue [#15](https://github.com/Lourdle/cosyvoice.cpp/issues/15)）：** 有用户反馈使用 `llama.cpp` 预编译发布版的 GGML CUDA 后端时，生成的音频存在噪音。测试确认了预编译 GGML CUDA 版本存在此问题，而自行从源码编译的 GGML 则未出现该问题。如果您在使用 CUDA 后端配合预编译 GGML 时遇到噪音，建议将本项目与 GGML 一同从源码编译。如果不想自行编译，也可以直接改用 **Vulkan 后端**——它与 llama.cpp 的预编译 GGML 发布包配合良好，开箱即用。

### 从源码构建

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

构建产物在 `build/bin`（可执行文件）和 `build/lib`（库文件）。详细构建选项、后端配置与故障排查见 [docs/BUILD_zh.md](docs/BUILD_zh.md)。

## 基本用法

```bash
# zero-shot TTS：前端 + TTS 一条命令完成
cosyvoice-cli --model model.gguf \
  --speech-tokenizer speech_tokenizer.onnx --campplus campplus.onnx \
  --prompt-audio ref.wav --prompt-text "参考文本" \
  --text "目标文本" --output out.wav

# 复用预编码的 prompt_speech（跳过 ONNX 前端）
cosyvoice-cli --model model.gguf --prompt-speech prompt_speech.gguf \
  --text "hello" --output out.wav

# OpenAI 兼容 API 服务，含 WebUI
cosyvoice-server --model model.gguf \
  --voice-prompt alloy=prompt_alloy.gguf --host 0.0.0.0 --port 8080

# 量化 GGUF 模型
quantize -f model.gguf -o model-q4k.gguf -t Q4_K
```

完整命令、参数和推理流程见 [docs/TOOLS_zh.md](docs/TOOLS_zh.md)。

## 预转换模型

下载即用的 GGUF 模型（无需自行转换），包含 Q2_K 到 F16 的预量化变体：

- **ModelScope**：<https://modelscope.cn/models/Lourdle/Fun-CosyVoice3-0.5B-2512-GGUF>
- **Hugging Face**：<https://huggingface.co/Lourdle/Fun-CosyVoice3-0.5B-2512-GGUF>

如需自行转换上游模型权重，见 [docs/CONVERT_zh.md](docs/CONVERT_zh.md)。

## 后端测试情况

当前各后端测试结果如下：

| 后端 | 状态 | 备注 |
|---|---:|---|
| CPU | 可运行 | 已在 Windows、Linux 和 Mac 上测试。 |
| CUDA | 可运行 | 已在 Ada Lovelace GPU (Windows & Linux) 上测试。 |
| Metal | 可运行 | 感谢 @[jasagiri](https://github.com/jasagiri) 的支持与代码贡献。 |
| SYCL | 可运行 | 已在 Windows 11 x64 上的 Intel Raptor Lake 集成显卡上验证。 |
| Vulkan | 可运行 | 在 NVIDIA Ada Lovelace GPU 与 Intel Raptor Lake 核显上验证通过。 |
| OpenCL | 可运行 | 在 Android 16、Qualcomm Snapdragon 8 Elite 上验证通过。OpenCL 后端缺失大量算子，需卸载到 CPU 运行，频繁切换计算后端导致上下文开支较大，相比 CPU 并未带来显著提速。 |
| 其它 | 未测试 | |

## 文档

- **构建指南 / 故障排查：** [docs/BUILD_zh.md](docs/BUILD_zh.md)
- **工具说明（CLI、server、量化、推理流程）：** [docs/TOOLS_zh.md](docs/TOOLS_zh.md)
- **流式 TTS / DiT KV 缓存 / Buffer 策略：** [docs/STREAMING_zh.md](docs/STREAMING_zh.md)
- **模型转 GGUF：** [docs/CONVERT_zh.md](docs/CONVERT_zh.md)
- **环境变量：** [docs/ENVIRONMENT_zh.md](docs/ENVIRONMENT_zh.md)
- **API 索引：** [docs/API_zh.md](docs/API_zh.md)
- **SIMD 层级架构（开发者参考）：** [docs/SIMD_zh.md](docs/SIMD_zh.md)
- **开发者指南（工具/测试约定）：** [docs/DEVELOPING_zh.md](docs/DEVELOPING_zh.md)
- **Android 构建指南：** [docs/build-android_zh.md](docs/build-android_zh.md)
- **测试：** [tests/README.md](tests/README.md)

## AI 使用说明
- 核心库代码主要由作者手工实现。
- 工具（cli、quantize、server）和文档内容大多由 AI 协助撰写与整理。
- 仍可能存在少量错误或与实现不同步的情况；如有疑问请以源码与头文件为准，也欢迎提交 Issue/PR 纠正。

## 第三方许可说明
- 第三方依赖与改造代码的许可证信息见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 许可证说明
- **本仓库代码**：MIT（见 `LICENSE`）。
- **上游参考**：原始 CosyVoice 项目代码与模型为 Apache-2.0。
- **GGUF 模型产物**：发布的模型文件继续保持 Apache-2.0，见 [MODEL_LICENSE.md](MODEL_LICENSE.md)。
- **实现说明**：本仓库是基于模型架构与推理行为的独立 C++/GGML 重实现，并非官方 fork 或官方发布。

## 欢迎贡献
欢迎提交 Issue 和 Pull Request，尤其是后端稳定性修复、跨平台正确性改进、性能与内存优化，以及文档与工具改进。如果根因在 GGML，请优先向上游 GGML 提交修复补丁。
