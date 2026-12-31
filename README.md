# CosyVoice.cpp

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-blue.svg)]()
[![GitHub Release](https://img.shields.io/github/v/release/Lourdle/cosyvoice.cpp)](https://github.com/Lourdle/cosyvoice.cpp/releases)
[![CI](https://github.com/Lourdle/cosyvoice.cpp/actions/workflows/build-release.yml/badge.svg)](https://github.com/Lourdle/cosyvoice.cpp/actions/workflows/build-release.yml)

Language: English | [简体中文](README_zh.md)

> Unofficial project notice: this repository is **not** affiliated with, endorsed by, or maintained by the official CosyVoice team. It is a community-maintained C++/GGML port created by an independent developer.

> **Current status notice:** CPU, CUDA, Metal, Vulkan, and SYCL backends are currently working. Please review [Backend Test Status](#backend-test-status) before production use.

C++/GGML port of the Python CosyVoice inference pipeline, currently focused on **CosyVoice3**.

Supports **zero-shot**, **instruct**, and **cross-lingual** TTS modes with both synchronous and **streaming** output. The frontend pipeline (speech tokenizer + speaker embedding) handles reference audio processing, or pre-encoded `prompt_speech` can be reused across sessions to skip the ONNX frontend entirely.

This project provides:
- A core C/C++ inference library (`cosyvoice`)
- A CLI synthesis tool (`cosyvoice-cli`)
- An OpenAI Speech-compatible API server with embedded WebUI (`cosyvoice-server`)
- A GGUF quantization tool (`quantize`)
- An importance-matrix collection tool for IQ quantization (`cosyvoice-imatrix`)

## Features

| Feature | Description |
|---|---|
| **OpenAI Speech API Server** | Drop-in compatible `POST /v1/audio/speech` endpoint with multi-voice, auth, and CORS support — includes an embedded **WebUI** for model/speaker management and TTS generation |
| **WebUI Dashboard** | Modern browser-based interface for loading/unloading models, registering speakers (via GGUF/audio extraction/mic recording), TTS generation with live playback, history, and full sampling control |
| **Interactive REPL** | CLI interactive mode with slash commands for play, save, list, query, and seed control |
| **Concurrent Serving** | Server `--concurrency` for parallel request handling |
| **Inference Interruption** | Press `Ctrl+C` in CLI or disconnect from the server to stop generation as soon as possible — output up to that point remains valid |
| **Model Quantization** | Quantize GGUF models to smaller formats (Q2_K through F16) with the built-in `quantize` tool |
| **Streaming TTS** | Real-time speech generation with low-latency audio delivery via callback — delivers audio chunks as they are synthesized, before the full utterance completes |
| **DiT KV Cache** | Reuses attention key/values of already-emitted positions per diffusion step during streaming, so each new chunk computes only its fresh positions — configurable fixed (device), offloadable (CPU), and uncached slot categories to trade memory vs. speed |
| **Flash Attention** | LLM and Flow flash attention support (`--llm-flash-attn`, `--flow-flash-attn`) for reduced memory and faster inference when the backend supports it |
| **Memory Pool** | Preallocate a process-wide arena for internal C++ containers (`--memory-pool`, `COSYVOICE_MEMORY_POOL_BYTES`) to reduce allocator overhead under load |
| **Weight Fusion** | Fuse compatible LLM attention/MLP and DiT attention weights at load time (`--llm-weight-fusion`, `--dit-weight-fusion`) for fewer, larger matrix multiplications |
| **F32 Accumulation Control** | Control which newly built graphs force F32 ggml accumulation (`--force-f32`, `/force-f32`, `POST /model/force-f32`, `cosyvoice_set_force_f32_mask`); defaults to Attention and Flash Attention without changing weight, activation, or KV-cache storage types |
| **Scheduler Reservation** | Pre-reserve Flow scheduler and intermediate buffers at model load (`--sched-reserve`, `COSYVOICE_SCHED_RESERVE`) so long streaming requests do not reallocate mid-generation; the model fails early if the reservation cannot fit |
| **Chunk Tokens Control** | Tune streaming latency vs. overhead tradeoff via `--chunk-tokens` — smaller chunks reduce first-chunk latency, larger chunks reduce RTF |
| **KV Cache Quantization** | Reduce LLM memory usage via `--llm-kv-cache-type` (f32 / f16 / bf16 / f8_e4m3 / q8_0 / ...). Supports asymmetric quantization with separate K/V types (e.g. `k=q8_0,v=q4_0`). |
| **Prompt Speech Reuse** | Pre-encode reference voice once, reuse across multiple synthesis runs — no ONNX overhead |
| **Audio Backend Plugins** | Choose MINIAUDIO (default) or FFMPEG for multi-format encoding (WAV, MP3, AAC, FLAC, OPUS, M4A) |
| **UMA Detection** | Detects unified memory architecture and reports the result (e.g. `uma: yes/no`) for reference; does not alter buffer policy |
| **Inference Buffer Policies** | `shared` / `balanced` / `dedicated` buffer modes to trade off memory vs. throughput |
| **Text Splitting & Fade-in** | Smart text splitting for long inputs and configurable output fade-in postprocessing |
| **Multiple Backends** | CPU, CUDA, Metal, Vulkan, SYCL (see [Backend Test Status](#backend-test-status)) |
| **Adaptive SIMD Dispatch** | CPU DSP hot paths are compiled into per-ISA tiers (scalar, SSE4.2, AVX, AVX2+FMA3, AVX-512, AVX10.1) and selected at runtime — see [docs/SIMD.md](docs/SIMD.md) |
| **Cross-Platform** | Windows (x64, arm64), Linux (x86_64, arm64), macOS (arm64) — all tested in CI |

## Quick Start

### Pre-built Releases

On every platform a release contains the `cosyvoice` binaries and the frontend/audio dependencies, but **never** GGML — that comes from a `llama.cpp` release:

1. Download `cosyvoice-cli` or `cosyvoice-server` from this repository's [Releases page](https://github.com/Lourdle/cosyvoice.cpp/releases).
2. Download a `llama.cpp` release that matches your hardware and OS and ships compatible GGML libraries.
3. Copy **all** GGML libraries from that release into the same directory as the `cosyvoice` executables — `ggml*.dll` / `libggml*.so*` / `libggml*.dylib`, **including the CPU variant modules** (`ggml-cpu-<isa>.dll`, `libggml-cpu-<isa>.so`). Backends are discovered at runtime from the executable's directory, so omitting the variants leaves the binaries without a CPU backend. On Windows, also copy `libomp.dll` from the same release — the GGML CPU DLLs link against it — and install the VC++ 2015-2022 redistributable (`MSVCP140.dll`, `VCRUNTIME140*.dll`).
4. Run from that directory. On macOS copy the dylibs with `cp -a` (or extract the archive) so the versioned symlink chain stays intact — `libggml.dylib` is a symlink to `libggml.<version>.dylib`.

Sanity check: run `cosyvoice-cli --list-backends`. It prints the backends that were actually loaded from that directory, and the names it prints are what `--backend` accepts. An empty list — or a list without your GPU backend — means the GGML libraries are in the wrong place or too old.

> **System libraries:** the `audio=FFMPEG` variants link `libav*`/`libswresample` dynamically, and those are **not** bundled — drop the four shared libraries next to the executables (`DEPENDENCIES.txt` names them). On Windows and Linux take them from the matching FFmpeg 9.1 LGPL shared build in [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds/releases/latest); on macOS use the LGPLv3 shared build in [ispysoftware/agentdvr-ffmpeg-build](https://github.com/ispysoftware/agentdvr-ffmpeg-build/releases/tag/v9.1), or just install Homebrew `ffmpeg` 9.x (a GPLv3 build) and let dyld fall back to it. ICU is bundled into the `icu=ON` variants on Linux and Windows; on macOS install Homebrew `icu4c`. The `no_icu` variants need nothing beyond GGML. Every archive contains a `DEPENDENCIES.txt` that records the exact library names and versions the build linked against (plus the glibc/libstdc++/macOS floor), so check it instead of guessing.

> **Prebuilt binaries:** the Linux artifacts are built on Ubuntu 24.04 with Clang 20 (glibc 2.39 floor; glibc-only, so musl systems such as Alpine must build from source), the macOS artifacts with the macOS 26 SDK and a 14.0 deployment target. FFmpeg is never bundled (9.1, LGPL shared: BtbN on Windows/Linux, the LGPLv3 build from `ispysoftware/agentdvr-ffmpeg-build` on macOS — the linked names are the major sonames, so a Homebrew `ffmpeg` 9.x install satisfies them too); ICU is bundled on Linux and Windows (its version is recorded in `DEPENDENCIES.txt`) and comes from Homebrew on macOS. The exact dependencies of each artifact are listed in the `DEPENDENCIES.txt` shipped inside its archive (see the release notes for the summary). These floors apply only to the prebuilt artifacts; building from source is not tied to them (see [Build from Source](#build-from-source)), except that on macOS an older deployment target also requires an ONNX Runtime built for it (`COSYVOICE_ORT_VERSION` / `ORT_PREBUILT_DIR`).

> **Known issue with pre-built GGML CUDA backend (Issue [#15](https://github.com/Lourdle/cosyvoice.cpp/issues/15)):** Some users have reported noise in generated audio when using pre-built GGML binaries from `llama.cpp` releases with the CUDA backend. Testing confirmed this issue with pre-compiled GGML CUDA builds, while self-compiled GGML from source did not exhibit the problem. If you encounter noise when using the CUDA backend with pre-built GGML, we recommend building both this project and GGML from source. Alternatively, use the **Vulkan backend** — it works with the pre-built GGML releases out of the box.

### Build from Source

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

Outputs in `build/bin` (executables) and `build/lib` (libraries). See [docs/BUILD.md](docs/BUILD.md) for build options, backend configuration, and troubleshooting.

## Basic Usage

```bash
# Zero-shot TTS via frontend + TTS in one command
cosyvoice-cli --model model.gguf \
  --speech-tokenizer speech_tokenizer.onnx --campplus campplus.onnx \
  --prompt-audio ref.wav --prompt-text "ref text" \
  --text "target text" --output out.wav

# Reuse a pre-encoded prompt_speech (skip the ONNX frontend)
cosyvoice-cli --model model.gguf --prompt-speech prompt_speech.gguf \
  --text "hello" --output out.wav

# OpenAI-compatible API server with WebUI
cosyvoice-server --model model.gguf \
  --voice-prompt alloy=prompt_alloy.gguf --host 0.0.0.0 --port 8080

# Quantize a GGUF model
quantize -f model.gguf -o model-q4k.gguf -t Q4_K
```

Full commands, options, and the inference pipeline are documented in [docs/TOOLS.md](docs/TOOLS.md).

## Pre-converted Models

Download ready-to-use GGUF models (no conversion needed), including pre-quantized variants (Q2_K through F16):

- **ModelScope**: <https://modelscope.cn/models/Lourdle/Fun-CosyVoice3-0.5B-2512-GGUF>
- **Hugging Face**: <https://huggingface.co/Lourdle/Fun-CosyVoice3-0.5B-2512-GGUF>

To convert upstream model weights yourself, see [docs/CONVERT.md](docs/CONVERT.md).

## Backend Test Status

Current backend test results are as follows:

| Backend | Status | Notes |
|---|---:|---|
| CPU | Working | Tested on Windows, Linux, and Mac. |
| CUDA | Working | Tested on Ada Lovelace GPUs (Windows & Linux). |
| Metal | Working | Thanks to @[jasagiri](https://github.com/jasagiri) for help and code contributions. |
| SYCL | Working | Verified on Intel Raptor Lake integrated GPU on Windows 11 x64. |
| Vulkan | Working | Tested on NVIDIA Ada Lovelace GPUs and Intel Raptor Lake iGPU. |
| OpenCL | Working | Verified on Android 16, Qualcomm Snapdragon 8 Elite. Many ops are missing and fall back to CPU; frequent GPU-CPU context switching overhead results in no significant speedup over CPU. |
| Others | Untested | |

## Documentation

- **Build guide / troubleshooting:** [docs/BUILD.md](docs/BUILD.md)
- **Tooling guide (CLI, server, quantization, inference pipeline):** [docs/TOOLS.md](docs/TOOLS.md)
- **Streaming / DiT KV cache / buffer policies:** [docs/STREAMING.md](docs/STREAMING.md)
- **Model conversion to GGUF:** [docs/CONVERT.md](docs/CONVERT.md)
- **Environment variables:** [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md)
- **API index:** [docs/API.md](docs/API.md)
- **SIMD tier architecture (developer reference):** [docs/SIMD.md](docs/SIMD.md)
- **Developer guide (tools/tests conventions):** [docs/DEVELOPING.md](docs/DEVELOPING.md)
- **Android build guide:** [docs/build-android.md](docs/build-android.md)
- **Tests:** [tests/README.md](tests/README.md)

## AI Usage Disclosure
- Most core library code is written by the author.
- Most tooling (cli, quantize, server) and documentation content is drafted and edited with AI assistance.
- Small mistakes or implementation drift may still exist; when in doubt, treat source code and header files as the ground truth, and feel free to open an issue or PR.

## Third-Party Notices
- See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party dependency and adapted-code license details.

## Licensing
- **Repository code**: MIT (`LICENSE`).
- **Upstream reference**: the original CosyVoice project code and models are under Apache-2.0.
- **GGUF model artifacts**: published model files remain under Apache-2.0; see [MODEL_LICENSE.md](MODEL_LICENSE.md).
- **Implementation note**: this repository is an independent C++/GGML re-implementation based on model architecture and inference behavior, and is not an official fork or release.

## Contributing
Contributions are welcome — backend stability fixes, cross-platform correctness improvements, performance and memory optimizations, and documentation/tooling improvements. If the root cause is in GGML, please submit fixes/patches upstream to GGML.
