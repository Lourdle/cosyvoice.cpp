# Tooling Guide

## Inference Pipeline

This project supports two equivalent inference paths:

```mermaid
flowchart TD
    subgraph E2E ["End-to-end (Frontend + TTS)"]
        A["Reference Audio<br/>+ Transcript"] --> B["Frontend (ONNX)<br/>SpeechTokenizer + Campplus"]
        B --> C["prompt_speech<br/>(encoded prompt-speech features)"]
        C --> D["TTS<br/>(LLM + Flow + HiFT)"]
        E["Target Text"] --> D
        D --> F["Output Audio"]
    end

    subgraph REUSE["Reuse Saved prompt_speech"]
        G["Saved prompt_speech.gguf<br/>(from --frontend-only<br/>or --prompt-speech-output)"] --> H["TTS<br/>(LLM + Flow + HiFT)"]
        I["Target Text"] --> H
        H --> J["Output Audio"]
    end
```

- **Path 1 (end-to-end)**: The frontend encodes the reference audio into `prompt_speech` (speech tokens, speaker embedding, mel features) together with the transcript; TTS then synthesizes with the target text.
  - `zero-shot` mode requires `--prompt-text`; `instruct` and `cross-lingual` modes ignore it.
- **Path 2 (reuse)**: Run frontend once via `--frontend-only` / `--prompt-speech-output`, then skip it for all subsequent synthesis. This avoids re-running the ONNX model each time.

For details on streaming TTS, the DiT KV cache, and inference buffer policies, see [STREAMING.md](STREAMING.md).

## Quantization Tool (`tools/quantize`)
Executable name: `quantize`

Basic usage:
```bash
quantize -f input.gguf -o output-q4k.gguf -t Q4_K
```

Show help:
```bash
quantize --help
```

Supported quantization types:
- `F16`, `Q8_0`, `Q6_K`, `Q5_1`, `Q5_K`, `Q5_0`, `Q4_K`, `Q4_1`, `Q4_0`, `MXFP4`, `Q3_K`, `Q2_K`, `Q2_0`, `Q1_0`, `F8_E4M3`
- `IQ4_NL`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M` (importance-matrix quantization, see [IQ Quantization](#iq-quantization-importance-matrix))
- `COPY`

`F8_E4M3` weights require a backend with F8 matrix multiplication kernels (CPU and CUDA). Loading an `F8_E4M3` model on a backend without them (for example Metal, Vulkan, or SYCL) fails with an error. `F8_E4M3` stores values without per-block scaling, so small-magnitude weights lose most of their precision; on CosyVoice3-2512 the generated audio collapses to near-silence. Treat it as experimental and prefer `Q8_0`/`Q6_K`.

### Options

| Option | Description |
|--------|-------------|
| `-h, --help` | Show help message |
| `-f, --file <arg>` | Input GGUF file path |
| `-o, --output-file <arg>` | Output GGUF file path |
| `-t, --type <arg>` | Default quantization type |
| `-c, --custom-string <arg> <arg>` | Custom metadata key-value pair (repeatable) |
| `-M, --tensor-map <arg>` | JSON file mapping tensor name regex to quantization type |
| `-I, --imatrix <arg>` | Importance-matrix GGUF file used by IQ quantization types |
| `-F, --imatrix-format <arg>` | Importance-matrix layout: `native` (default) or `llama` |

### Tensor Map (Selective Quantization)

Use `-M/--tensor-map` to apply different quantization types to different tensors.
Unlisted tensors use the `--type` default.

JSON format (PCRE2 regex patterns as keys):
```json
{
    "blk\\.\\d+\\.attn_(q|k|v|o)\\.weight": "Q4_K",
    "token_embd\\.weight": "Q8_0",
    "output\\.weight": "COPY"
}
```

#### Pattern Matching Priority

A tensor may match multiple patterns. The winning pattern is determined by:

1. **Literal (exact) patterns** always beat regex patterns.
   - `"tensor0": "Q5_K"` (literal) wins over `"tensor.*": "Q4_K"` for tensor `tensor0`.
2. **Among regex patterns, the longest textual pattern wins** (more specific).
   - `"layers\\..*\\.mlp\\.down_proj\\.weight": "Q5_K"` beats `"layers.*": "Q4_K"` for `layers.0.mlp.down_proj.weight`.
3. Ties are broken by JSON insertion order.

Patterns that never match any tensor produce a warning.

#### Pre-built Profiles

Ready-to-use tensor maps are available under `tools/quantize/profiles/`, organized by model:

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

The `IQ*` profiles are meant to be combined with `-I imatrix.gguf`. `IQ3_XXS` is the recommended
starting point; the `IQ1_*`/`IQ2_*` profiles are experimental and can noticeably degrade speech quality.

Use each profile together with `-t` naming its main type (e.g. `-t Q4_K` with `Q4_K_S.json`, `-t IQ3_XXS`
with `IQ3_XXS.json`): matrices not listed in the profile default to that type, mirroring llama.cpp's
`MOSTLY_*` presets. The exception is `IQ2_S.json`, which pairs with `-t IQ2_XS` — as in llama.cpp, the
`IQ2_S` preset defaults to `IQ2_XS` and no `IQ2_S` tensor appears in the result. Likewise, pair
`IQ2_M.json` with `-t IQ2_S`, and `IQ3_XS.json`/`IQ3_M.json` with `-t IQ3_S`.

Example:
```bash
quantize -f model.gguf -o model-q4_k_s.gguf -t Q4_K -M tools/quantize/profiles/cosyvoice3-2512/Q4_K_S.json
```

#### IQ Quantization (Importance Matrix)

`IQ1_*`/`IQ2_*`/`IQ3_*` types need an importance matrix: per-weight statistics of the activation magnitudes collected from a calibration run. `IQ4_*` types work without one.

Collect the matrix with the [importance matrix tool](#importance-matrix-tool-toolsimatrix), then pass it with `-I/--imatrix`:

```bash
cosyvoice-imatrix -m model.gguf -p prompt_speech.gguf -F calibration.txt -o imatrix.gguf
quantize -f model.gguf -o model-iq3_xxs.gguf -t IQ3_XXS \
  -M tools/quantize/profiles/cosyvoice3-2512/IQ3_XXS.json -I imatrix.gguf
```

Notes:
- Quantizing a tensor to `IQ1_*`/`IQ2_*`/`IQ3_*` without statistics for that tensor is an error.
- Tensors whose row length is not a multiple of the 256-value IQ block size fall back to `IQ4_NL`, and then to `F16`; each rollback is reported.

#### Generic GGUF and llama.cpp compatibility

`quantize` is a generic GGUF quantizer: any standard GGUF model whose tensors to quantize are F32 can be quantized, including models produced for llama.cpp. Only the bundled tensor maps under `profiles/` are model-specific.

Two importance-matrix layouts exist:

- `native` (default): one F32 tensor per weight, named exactly like the model tensor, shape `[n_columns, 2]` (row 0 = sums of squared activations, row 1 = row counts). This is the layout written by `cosyvoice-imatrix`.
- `llama`: llama.cpp's layout, `<name>.in_sum2` and `<name>.counts` tensors per weight. Read it with `-F/--imatrix-format llama` when using an importance matrix produced by `llama-imatrix`.

The layouts are not interchangeable, and `cosyvoice-imatrix` always writes `native`: the `.in_sum2` suffix would push the longest CosyVoice3-2512 tensor names past ggml's 64-byte tensor-name limit.

Custom metadata strings are supported with repeated `-c/--custom-string`.

## Importance Matrix Tool (`tools/imatrix`)
Executable name: `cosyvoice-imatrix`

Collects per-tensor activation statistics for IQ quantization and writes them to a GGUF importance matrix.

Full-pipeline collection (LLM and Flow/DiT statistics):

```bash
cosyvoice-imatrix -m model.gguf -p prompt_speech.gguf -F calibration.txt -o imatrix.gguf
```

Full-pipeline collection from a mixed-mode corpus:

```bash
cosyvoice-imatrix -m model.gguf -p prompt_speech.gguf -C corpus.tsv -o imatrix.gguf
```

Fast LLM-only collection (no Flow/DiT statistics):

```bash
cosyvoice-imatrix -m model.gguf -F calibration.txt --llm-only -o imatrix-llm.gguf
```

### Options

| Option | Description |
|--------|-------------|
| `-h, --help` | Show help message |
| `-m, --model <arg>` | Input F32 GGUF model file path |
| `-o, --output-file <arg>` | Output importance-matrix GGUF file path. Default: `imatrix.gguf` |
| `-b, --backend <arg>` | GGML backend name. Default: `auto` (best available) |
| `-t, --threads <arg>` | CPU threads for the backend. Default: `4` |
| `-s, --seed <arg>` | Sampler and noise generator seed. Default: `42` |
| `-f, --force-f32 <arg>` | F32 accumulation mask for newly built graphs. Accepts `none`, `default`, `all`, a comma list of `llm`, `flow`, `hift`, `attention`, `flash-attention`, or a decimal/`0x` mask; names are case-insensitive and unknown names or bits are rejected. Default: `default` (`attention,flash-attention`) |
| `-T, --text <arg>` | Zero-shot calibration text (repeatable) |
| `-F, --text-file <arg>` | Calibration text file, one zero-shot sample per non-empty line (repeatable) |
| `-C, --corpus-file <arg>` | Mixed-mode calibration corpus (repeatable). TSV lines: `zs<TAB>text`, `xl<TAB>text` or `instr<TAB>instruction<TAB>text`; UTF-8, `#` comments allowed |
| `-p, --prompt-speech <arg>` | Prompt speech GGUF file path. Required unless `--llm-only` is given |
| `-l, --llm-only` | Collect only LLM statistics through fast prefill passes |
| `-c, --chunk-size <arg>` | Tokens per LLM prefill chunk in `--llm-only` mode. Default: the context batch size |
| `-n, --max-new-tokens <arg>` | Cap on generated speech tokens per sample in full mode (`0` = no cap). Default: `400` |

### Corpus file format

`-C/--corpus-file` assigns a mode per sample, mirroring the high-level TTS behavior:

- `zs<TAB>text`: zero-shot (prompt text and prompt speech tokens are used).
- `xl<TAB>text`: cross-lingual (prompt text and prompt speech tokens are dropped; the prompt voice is kept).
- `instr<TAB>instruction<TAB>text`: instruct (the model's instruction prefix plus `instruction` are used).
- Empty lines and lines starting with `#` are ignored. Files must be UTF-8 (BOM optional, LF/CRLF both work).

A multilingual corpus for CosyVoice3-2512 lives under `tools/imatrix/calibration/cosyvoice3-2512/`
(`zh_cn`, `zh_hk`, `zh_tw`, `en`, `ja`, `ko`, `de`, `es`, `fr`, `it`, `ru`, `mixed`, `instruct`).
These samples are intended for a zh-CN `prompt_speech.gguf` generated from the upstream CosyVoice
zero-shot example (Chinese audio `asset/zero_shot_prompt.wav` plus its transcript) by running the
frontend (`--frontend-only` / `--prompt-speech-output`); it is not shipped with the model.
Chinese samples (including the traditional Hong Kong and Taiwan ones) use `zs`, other languages and
non-Chinese mixed samples use `xl`, and `instruct` samples use the same voice with instructions.

### Notes

- `--llm-only` is much faster but yields no Flow/DiT statistics; quantizing those tensors to `IQ1_*`/`IQ2_*`/`IQ3_*` then fails.
- More and representative calibration text improves IQ quality; use text in the same language(s) as the target speech.
- `-F` and `-C` files are read as UTF-8 with no transcoding; convert GBK/UTF-16 corpora first.

## Server Tool (`tools/server`)
Executable name: `cosyvoice-server`

> Inference stops as soon as possible when the client disconnects.

The server runs in **two modes**:

| Mode | Selector | Description |
|---|---|---|
| **WebUI** (default) | no `--api` flag, or explicit `--webui` | Serves a full-featured web interface for model/speaker management, TTS generation, and speaker extraction. |
| **API** | `--api` flag | Headless OpenAI Speech-compatible API server. |

The default mode is `WebUI` (unless the server was compiled with `COSYVOICE_SERVER_DEFAULT_MODE=API`). When the default is `API` and insufficient arguments are given for API mode, the server falls back to WebUI instead of exiting with an error.

### Quick Start

#### WebUI mode (default)
```bash
# No arguments — WebUI opens with a browser-based model loader
cosyvoice-server

# With pre-loaded model and optional voices
cosyvoice-server \
  --model model.gguf \
  --voice-prompt alloy=prompt_alloy.gguf \
  --host 0.0.0.0 \
  --port 8080
```

Open http://127.0.0.1:8080 in your browser. When no `--model` is given, the WebUI provides a model loader on first use.

#### API mode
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

### WebUI Features

The WebUI provides a modern single-page application with the following capabilities:

#### Authentication
- **API key login**: When `--api-key` is set, the WebUI shows a browser-friendly sign-in page before granting access.
- **Cookie-based session**: Once authenticated, a session cookie keeps you logged in across page reloads.

#### Model Management
- **Load a model** at runtime: enter a `.gguf` file path, select backend and threads, then click "Load Model".
- **Unload a model**: releases the model from memory without restarting the server; if a generation is running it is stopped first and in-flight requests are awaited.
- **Parameter configuration**: LLM/DiT KV cache types, buffer policy, max LLM length, flash attention and weight fusion toggles, load-time force F32 accumulation mask, DiT KV cache slots — configurable before loading.
- **Runtime F32 accumulation controls**: after loading, toggle LLM / Flow / HiFT / Attention / Flash Attention checkboxes and click **Apply Force F32** to update the model-wide mask immediately for newly built graphs (existing and in-flight graphs are unchanged). The load-time mask defaults to the server's `--force-f32` value.
- **Strict seed mode**: toggle strict seed following (identical audio for the same sampler seed) in the Advanced Model Config panel before loading; reflects the effective `--strict-seed` server value and takes effect on the next model load.
- **Dynamic backend selection**: queries available GGML backends at startup (Auto / CPU / CUDA / Vulkan / Metal).

#### Speaker (Voice) Management
- **Register from `.gguf` prompt speech**: provide a name and path to a pre-extracted `prompt_speech.gguf` file.
- **Extract from audio file**: upload an audio file (via file selection or drag-and-drop), enter the prompt text, and extract — requires ONNX frontend models.
- **Record and extract**: record audio directly from the browser microphone, trim the waveform, and extract a voice embedding.
- **Audio trimmer**: visual waveform with start/end markers for fine-grained selection before extraction.
- **Save speaker**: export a registered speaker's prompt speech as a `.gguf` file.
- **Delete speaker**: remove a registered speaker from the server.
- **Persistent state**: speaker names and settings are recovered from `localStorage` across page reloads.

#### TTS Generation
- **Text input** with configurable voice, mode (zero-shot / instruct / cross-lingual), and output format.
- **Streaming TTS**: enable streaming mode for progressive playback as audio chunks arrive. Configurable chunk token count.
- **Stop generation**: a Stop button appears during generation; clicking it halts synthesis (streamed audio so far is kept and remains playable/downloadable).
- **Advanced sampling controls**: temperature, top-k, top-p, repetition window, tau-r, seed (with "lock for session").
- **Instruct mode**: enter instructions to control speaking style (requires an instruct-capable model).
- **Audio playback**: generated audio plays directly in the browser with a live waveform visualizer. Streaming mode uses MediaSource for true progressive playback.
- **Download**: save generated audio as a file.
- **History panel**: recent generations are cached up to 20 entries; click to replay or re-download.
- **Multiple output formats**: `wav`, `mp3`, `flac`, `opus`, `aac`, `m4a`, `pcm` (subset depends on FFmpeg runtime). Streaming via the WebUI browser player requires MP3, Opus, AAC or FLAC (the MediaSource API does not support WAV progressive playback; WAV streaming via the API works through chunked transfer with a placeholder header).
- **Theme toggle**: light / dark mode, persisted in `localStorage`.

#### Drag & Drop
- Audio files can be dragged onto the Extract tab or the speaker registration area.

### Core Options

| Option | Description |
|--------|-------------|
| `--help, -h` | Show help message and exit. |
| `--model, -m <file>` | CosyVoice model file (`.gguf`). |
| `--backend-path <dir>` | GGML backend directory. If omitted, the server will load the GGML backend from the executable's directory. |
| `--backend <name>` | GGML backend device name (e.g. `cpu`, `cuda0`, `mtl0` — run `cosyvoice-cli --list-backends` for the exact names on your machine). Default: `auto` (best available). Mutually exclusive with `--cpu`/`--cuda`. |
| `--cpu` | Use CPU backend (equivalent to `--backend cpu`). Mutually exclusive with `--cuda`/`--backend`. |
| `--cuda` | Use CUDA backend (equivalent to `--backend cuda0`). Mutually exclusive with `--cpu`/`--backend`. |
| `--simd-level <auto\|scalar\|sse42\|avx\|avx2\|avx10-256\|avx512>` | Cap the CPU DSP SIMD tier (x86-64 only). `scalar` disables SIMD at runtime; higher levels allow every tier up to that class. Default: `auto` (or the `COSYVOICE_SIMD_LEVEL` env var). This option is not available on non-x86 builds. |
| `--served-model-name <name>` | Exposed model id used by API/WebUI requests. If omitted, the server will use the model architecture from `cosyvoice_get_architecture()` when available, and fall back to a name derived from the model filename otherwise. |
| `--host <host>` | Listen host. Default: `127.0.0.1`. |
| `--port <port>` | Listen port. Default: `8080`. |
| `--api-key <key>` | Require `Authorization: Bearer <key>` on all API routes (`POST /v1/audio/speech`, etc.). When set, the WebUI is also protected behind a login page that accepts the same API key. |
| `--concurrency, -c <value>` | Concurrent request slots. Default: `1` (API mode only; WebUI mode is single-slot). |

### Mode Selection

| Option | Description |
|--------|-------------|
| `--webui` | Launch WebUI mode (default; `--model` and voice mappings optional). Mutual exclusive with `--api`. |
| `--api` | Enable OpenAI-compatible API mode. `--api` requires `--model` and `--voice-prompt`. Mutually exclusive with `--webui`. |

### Voice Mapping

| Option | Description |
|--------|-------------|
| `--voice-prompt <voice=prompt_speech.gguf>` | Map one `voice` name to one `prompt_speech` file (repeatable). |
| `--voice <voice>` | Voice name for single mapping mode. Default: `alloy`. |
| `--prompt-speech <file>` | Prompt speech file for single mapping mode (combines with `--voice` as shorthand for `--voice-prompt alloy=file`). |

In **API mode**, at least one voice mapping is required. In **WebUI mode**, voice mappings are optional — speakers can be registered at runtime.

### WebUI Frontend Options

These options point to ONNX models for speaker extraction (from audio files or microphone recording):

| Option | Description |
|--------|-------------|
| `--frontend-model <dir>` | Frontend ONNX model directory. |
| `--speech-tokenizer <file>` | Speech tokenizer ONNX model file. |
| `--campplus <file>` | Campplus ONNX model file. |

If provided at startup, the WebUI pre-populates the frontend configuration fields. The frontend can also be loaded at runtime through the WebUI.

### Runtime Tuning Options

| Option | Description |
|--------|-------------|
| `--max-llm-len <value>` | Maximum LLM sequence length. Default: `4096`. |
| `--threads, -j <value>` | CPU thread count. Default: `0` (hardware concurrency). |
| `--memory-pool <size>` | Preallocate the process-wide C++ container pool. Accepts bytes or a `K`/`M`/`G` suffix (e.g. `4MiB`); `0` defers to `COSYVOICE_MEMORY_POOL_BYTES`, `-1` disables. Default: `4MiB` (or `COSYVOICE_MEMORY_POOL_BYTES`, which wins when valid). |
| `--sched-reserve <frames\|auto\|off>` | Pre-reserve the Flow scheduler and intermediate buffers at model load for a worst-case mel length. `auto`/`0` derives `n_max_seq * token_mel_ratio`; `N > 0` is clamped to that maximum; `off` disables. Default: `auto` in API mode, off in WebUI mode (or `COSYVOICE_SCHED_RESERVE`, which takes precedence when valid). The model fails to load if the reservation cannot fit. Skipped when a DiT KV cache is configured. When active, the startup banner reports the resolved frame count and estimated MiB per worker. |
| `--inference-buffer-policy <shared\|balanced\|dedicated>` | Inference buffer policy. Default: `dedicated`. |
| `--llm-kv-cache-type <f32\|f16\|bf16\|f8_e4m3\|q8_0\|q5_1\|q5_0\|q4_1\|q4_0\|k=<type>,v=<type>[,fallback=<type>]>` | LLM KV cache type. Single type (e.g. `q8_0`) uses the same format for K and V. Default: `k=q8_0,v=q4_0,fallback=q8_0`. |
| `--dit-kv-cache-type <f32\|f16\|bf16\|f8_e4m3\|q8_0\|q5_1\|q5_0\|q4_1\|q4_0\|k=<type>,v=<type>[,fallback=<type>]>` | DiT (flow matching) KV cache type. Same format as LLM KV cache. Default: `k=q8_0,v=q4_0,fallback=q8_0`. |
| `--dit-kv-fixed-slots <value>` | Number of fixed (non-offloadable) DiT KV cache slots. Each fixed step gets a dedicated device slot; they map to the tail of the diffusion steps. Default: `0` (disabled). |
| `--dit-kv-offloadable-slots <value>` | Number of CPU-offloadable DiT KV cache slots. All offloadable steps share a single device scratch slot and copy KV to/from one CPU buffer per slot. Default: `0` (disabled). A value of `1` is normalized to a fixed slot. `fixed + offloadable` is clamped to the diffusion step count. |
| `--dit-kv-actual-fixed-slots <value>` | Physical device KV slots backing the fixed DiT KV slots. Adjacent fixed steps are grouped and share one cache, reducing resident DiT KV memory. `0` = no sharing (one slot per fixed step); clamped to `[1, --dit-kv-fixed-slots]`. Default: `0`. |
| `--dit-kv-actual-offloadable-slots <value>` | Physical CPU KV buffers backing the offloadable DiT KV slots. Adjacent offloadable steps are grouped and share one buffer (loaded at the group's first step, stored at its last). `0` = no sharing; clamped to `[1, --dit-kv-offloadable-slots]`. Default: `0`. |
| `--dit-kv-cache-length <value>` | Maximum sequence length for the DiT KV cache. Default: `0` (auto, `max-llm-len * 10`). |
| `--diffusion-steps <value>` | Number of flow-matching diffusion steps per chunk. `0`/negative uses the model's `decoder.diffusion_steps` metadata (default `10`); clamped to `50`. |
| `--llm-flash-attn <0\|1>` | Enable/disable LLM flash attention. Default: `1` (enabled). |
| `--flow-flash-attn <0\|1>` | Enable/disable Flow/DiT flash attention. Default: `1` (enabled). |
| `--force-f32 <value>` | Default F32 accumulation mask. Accepts `none`/`0`, `default` (`attention,flash-attention`; default), `all`, a comma-separated list of `llm`, `flow`, `hift`, `attention`, `flash-attention`, or a decimal/`0x` integer mask; names are case-insensitive and unknown names or bits are rejected. `llm`/`flow`/`hift` cover the entire module graph and take precedence over the attention bits for that module; `attention` covers non-flash attention QK scores only; `flash-attention` covers flash attention. Controls ggml accumulator precision for newly built graphs only (no change to weight, activation, or KV cache storage types). Startup models use this mask; WebUI `/model/load` can override it and `POST /model/force-f32` can update it at runtime. |
| `--llm-weight-fusion <0\|1>` | Enable/disable LLM attention and gate/up weight fusion. Default: `1` (enabled). |
| `--dit-weight-fusion <0\|1>` | Enable/disable DiT attention weight fusion. Default: `1` (enabled). |
| `--stream` | Enable streaming TTS for all requests by default (WebUI and API). |
| `--chunk-tokens <value>` | Number of tokens per streaming chunk. Smaller chunks → lower first-chunk latency but higher overhead and RTF; larger chunks → lower RTF but higher first-chunk latency. Default: model-defined (varies by model). |
| `--seed <value>` | Default random seed for the built-in sampler (when request does not provide a seed). |
| `--strict-seed <0\|1>` | Strictly guarantee identical audio for the same sampler seed. Disable for a slightly faster prefill pass. Default: `1` (enabled). |

### Sampling Default Overrides (Server-level)

| Option | Description |
|--------|-------------|
| `--temperature <value>` | Sampling temperature (`> 0`). |
| `--top-k <value>` | Sampling top-k (`>= 0`). |
| `--top-p <value>` | Sampling top-p in `[0, 1]`. |
| `--win-size <value>` | Repetition window size (`> 0`). |
| `--tau-r <value>` | Repetition penalty coefficient (`>= 0`). |
| `--min-token-text-ratio <value>` | Minimum token/text ratio (`>= 0`). |
| `--max-token-text-ratio <value>` | Maximum token/text ratio (`>= 0`, and not less than `--min-token-text-ratio`). |

### Text Normalization & Splitting

| Option | Description |
|--------|-------------|
| `--disable-text-normalization` | Disable ICU text normalization (only when `COSYVOICE_NO_ICU=OFF`). |
| `--disable-text-splitting` | Disable fragment splitting in TTS context. |
| `--disable-fast-split` | Disable fast token-based splitting in TTS context. |

### Output Postprocess

| Option | Description |
|--------|-------------|
| `--disable-fade-in` | Disable the default 20 ms fade-in on output audio. |

### Log Options

| Option | Description |
|--------|-------------|
| `--verbose, -v` | Verbose logs (advanced sampling, memory, full timings). |
| `--quiet, -q` | Suppress non-error logs. |

---

### WebUI HTTP API Reference

The WebUI exposes the following REST endpoints, consumed by the frontend JavaScript:

#### `GET /`

Serves the WebUI HTML page with server-side injected configuration (available backends, frontend model paths, API key status, etc.). When `--api-key` is configured and no valid session cookie is present, the request is redirected to the login page instead.

#### `POST /api/auth/login`

Authenticates the user and sets a session cookie. Requires a JSON body:

```json
{"api_key": "sk-local-demo"}
```

Returns `200` on success (sets `Set-Cookie: cosyvoice_auth_token`), or `401` on mismatch. This endpoint is always accessible regardless of authentication state.

#### `GET /ping`

Simple liveness check. Returns `pong`.

#### `GET /backends`

Returns a JSON array of available GGML backends:
```json
[
  {"name": "auto", "description": "Choose the best available backend automatically"},
  {"name": "CPU", "description": "...", "has_device_id": false},
  {"name": "CUDA0", "description": "...", "has_device_id": true}
]
```

#### `GET /formats`

Returns a JSON array of supported audio output format names:
```json
["wav", "pcm", "mp3", "flac", "opus"]
```
The set depends on the linked FFmpeg runtime.

#### `GET /status`

Returns server status as JSON:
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
When a model is loaded, `force_f32_mask` is the canonical scope list and `force_f32_mask_value` is the raw bitmask (`1` = LLM, `2` = Flow, `4` = HiFT, `8` = non-flash attention, `16` = flash attention).

#### `GET /speaker`

Returns a JSON array of registered speaker names:
```json
["alloy", "nova"]
```

#### `POST /speaker` — Register a speaker

Two content types are supported:

**JSON** (register from `.gguf` prompt speech):
```json
{"type": "gguf", "name": "alloy", "path": "/data/prompts/alloy.gguf"}
```

**Multipart** (extract from audio):
```
POST /speaker?type=extract
Content-Type: multipart/form-data
Fields: name, text, audio (file)
```

Returns `200` on success, `409` if name exists, `503` if no model loaded.

#### `DELETE /speaker/:name`

Unregisters the named speaker. Returns `200` on success, `404` if not found.

#### `POST /speaker/save`

Exports a speaker's prompt speech to a `.gguf` file on the server filesystem.

JSON body:
```json
{"name": "alloy", "path": "/data/exports/alloy_export.gguf"}
```

#### `POST /tts`

Generates speech. JSON body:

```json
{
  "text": "Hello from CosyVoice",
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
  "instruction": "Speak with a warm and calm style.",
  "fadein": true,
  "stream": false,
  "chunk_tokens": 0
}
```

Returns raw audio bytes with the appropriate `Content-Type` header (`audio/wav`, `audio/mpeg`, etc.).

When `stream` is `true` (or the server was started with `--stream`), the response is delivered as a chunked HTTP transfer. Audio chunks are streamed incrementally as they are generated. All output formats support streaming at the server level. When using the WebUI, the browser player requires MP3, Opus, AAC or FLAC (the MediaSource API does not support WAV progressive playback). When `stream` is `false` (default), the full audio is buffered and returned as a single blob.

#### `POST /tts/stop`

Stops the active TTS generation (WebUI mode only). Issues a cooperative stop request to the model slot and blocks until the in-flight generation has actually stopped. Audio already delivered in a streaming response remains playable; the WebUI shows a **Stop** button during generation and keeps the partial result in the history panel.

Returns `{"success": true}` on `200`, or `409` with `{"error": "No model loaded"}` when no model is loaded.

#### `GET /model/defaults`

Returns default model parameters as JSON (field set varies based on loaded model):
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
  ...
}
```

DiT KV cache defaults are populated from the effective configuration after model load. `chunk_tokens` reflects the currently configured value (0 = model default). `default_force_f32_mask` / `default_force_f32_mask_string` report the server's `--force-f32` default inherited by new loads.

#### `POST /model/load`

Loads a model into the server at runtime. JSON body:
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

Additional fields:
- `llm_use_flash_attn`, `flow_use_flash_attn`: `true`/`false` toggles for flash attention.
- `llm_weight_fusion`, `dit_weight_fusion`: `true`/`false` toggles for attention weight fusion. Default to the server's `--llm-weight-fusion` / `--dit-weight-fusion` values; the load-time values are reported by `GET /status` (`llm_weight_fusion`, `dit_weight_fusion`), while `GET /model/defaults` reports the server defaults as `default_llm_weight_fusion` / `default_dit_weight_fusion`. Fixed at load time — unload and reload the model to change them.
- `force_f32_mask`: optional F32 accumulation mask for the loaded model. Accepts either a string using the same syntax as `--force-f32` or an integer bitmask (`1` LLM, `2` Flow, `4` HiFT, `8` non-flash attention, `16` flash attention). Defaults to the server's `--force-f32` value. The response includes `force_f32_mask` and `force_f32_mask_value`; the mask can also be changed later without reloading via `POST /model/force-f32`.
- Scheduler reservation is not a request field: WebUI model loads inherit the process-wide `--sched-reserve` (or `COSYVOICE_SCHED_RESERVE`) value set at server startup. WebUI mode defaults to no reservation, so pass the option (or a valid `COSYVOICE_SCHED_RESERVE`) to enable it. A load fails and reports an error if the reservation cannot fit. The loaded-model info and `GET /status` report `sched_reserve_frames` and `sched_reserve_mib`, and the server console logs the resolved reservation on load.
- `strict_seed_mode`: `true`/`false` toggle for strict seed following (identical audio for the same sampler seed). Defaults to the server's `--strict-seed` value; the effective value is reported by `GET /model/defaults` (`strict_seed_mode`) and `GET /status` (`strict_seed`). Fixed at load time — unload and reload the model to change it.
- `dit_kv_cache_type`: DiT KV cache type (same format as `k_cache_type`).
- `dit_kv_fixed_slots`: Number of fixed DiT KV cache slots (0 = disabled). Each fixed step gets a dedicated device slot, mapped to the tail of the diffusion steps.
- `dit_kv_offloadable_slots`: Number of CPU-offloadable DiT KV cache slots (0 = disabled). All offloadable steps share one device scratch slot plus one CPU buffer each. `1` is normalized to a fixed slot; `fixed + offloadable` is clamped to the diffusion step count.
- `dit_kv_actual_fixed_slots`: Physical device KV slots backing the fixed slots (0 = no sharing); adjacent fixed steps share one cache. Clamped to `[1, dit_kv_fixed_slots]`.
- `dit_kv_actual_offloadable_slots`: Physical CPU KV buffers backing the offloadable slots (0 = no sharing); adjacent offloadable steps share one buffer. Clamped to `[1, dit_kv_offloadable_slots]`.
- `dit_kv_cache_length`: Maximum DiT KV cache sequence length (0 = auto, `max_llm_len * 10`).
- `diffusion_steps`: Number of flow-matching diffusion steps. `0`/negative keeps the model's `decoder.diffusion_steps` metadata (default `10`); positive values are clamped to `50`. The response includes the effective `diffusion_steps`.
- `chunk_tokens`: Tokens per streaming chunk (0 = model default).

#### `POST /model/force-f32`

Updates the runtime F32 accumulation mask for the loaded model. JSON body:
```json
{"force_f32_mask": "attention,flash-attention"}
```
`force_f32_mask` accepts either a string using the same syntax as `--force-f32` or an integer bitmask (`1` = LLM, `2` = Flow, `4` = HiFT, `8` = non-flash attention, `16` = flash attention); unknown names or bits are rejected. Returns `{"success": true, "force_f32_mask": "...", "force_f32_mask_value": N}` on `200`. Returns `409` when no model is loaded and `400` for invalid JSON, a missing field, or an invalid value; on error the current mask is unchanged.

The setting is shared by all worker slots and duplicated contexts, and applies only to graphs built after the call — existing and in-flight graphs are unchanged; cached LLM graphs are rebuilt when a relevant bit changes. It only controls ggml accumulator precision and does not change weight, activation, or KV cache storage types. Per-request overrides in `/v1/audio/speech` are intentionally not provided to avoid mutable model-level state racing across concurrent requests.

#### `POST /model/unload`

Unloads the current model. JSON body not required. If a TTS generation is in progress, the server first issues a stop request and waits for all in-flight `/tts` requests (including streaming providers) to finish before releasing model resources.

#### `GET /frontend/model`

Returns the current frontend ONNX model configuration as JSON.

#### `POST /frontend/model/load`

Loads frontend ONNX models at runtime. JSON body:
```json
{
  "speech_tokenizer": "/data/models/speech_tokenizer.onnx",
  "campplus": "/data/models/campplus.onnx"
}
```

#### `POST /frontend/model/unload`

Unloads frontend ONNX models.

---

### API Mode Endpoints (OpenAI-compatible)

- `GET /healthz`
- `GET /v1/models`
- `POST /v1/audio/speech`

Authentication behavior:
- If `--api-key` is provided: requests must include `Authorization: Bearer <api_key>`.
- If `--api-key` is omitted: authentication is disabled.

#### Speech request behavior (`POST /v1/audio/speech`):
- Required fields: `model`, `input`, `voice`.
- Optional standard fields: `instructions`, `speed`, `response_format`.
- Optional extension fields: `seed`, `temperature`, `top_k`, `top_p`, `win_size`, `tau_r`, `min_token_text_ratio`, `max_token_text_ratio`, `stream` (boolean), `chunk_tokens` (uint32).
- Seed precedence: request `seed` extension > server `--seed` > random seed per request.
- Mode selection is automatic: non-empty `instructions` -> instruct mode; otherwise zero-shot mode.
- Supported `response_format`: `wav`, `pcm`, plus FFmpeg-backed formats `mp3`, `aac`, `flac`, `m4a`, and `opus` when the linked FFmpeg runtime actually provides the required encoders. The server prints the runtime-supported subset in its help text.
- `m4a` is a project-specific extension, not part of the OpenAI Speech standard.
- `wav` is supported through the audio encoder in normal builds, and through an internal PCM16 WAV fallback when audio helpers are disabled.
- `pcm` returns raw 16-bit little-endian mono PCM payload.
- If a requested format is not available at runtime the server will return an error explaining the unsupported format; clients should fall back to `wav` or `pcm`.
- **Streaming**: When `stream` is `true` (or the server was started with `--stream`), the API returns a chunked transfer response. Each chunk contains raw audio bytes — no SSE framing. The client must read the stream until exhaustion. All response formats support streaming — there is no format restriction on the API side. WAV sends a placeholder header first, followed by raw PCM16 chunks.

OpenAI Python client example:
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="sk-local-demo")

audio = client.audio.speech.create(
    model="cosyvoice-3",
    voice="alloy",
    input="Hello from cosyvoice-server",
    instructions="Speak with a warm and calm style.",
    response_format="mp3",
)

with open("out.mp3", "wb") as f:
    f.write(audio.read())
```

Non-standard extension fields (OpenAI SDK `extra_body`):
- Standard OpenAI Speech requests usually use: `model`, `input`, `voice`, optional `instructions/speed/response_format`.
- `cosyvoice-server` additionally supports request-level extensions:
  - `seed`, `temperature`, `top_k`, `top_p`, `win_size`, `tau_r`, `min_token_text_ratio`, `max_token_text_ratio`
  - `stream` (boolean): enable streaming TTS.
  - `chunk_tokens` (uint32): tokens per streaming chunk (0 = model default).
- With the OpenAI Python SDK, pass these via `extra_body`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="sk-local-demo")

# Non-streaming request with sampling overrides
audio = client.audio.speech.create(
    model="cosyvoice-3",
    voice="alloy",
    input="Hello from cosyvoice-server",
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

# Streaming request (read raw stream manually)
import httpx
response = httpx.post(
    "http://127.0.0.1:8080/v1/audio/speech",
    json={
        "model": "cosyvoice-3",
        "voice": "alloy",
        "input": "Hello from streaming TTS",
        "response_format": "mp3",
        "stream": True,
    },
    headers={"Authorization": "Bearer sk-local-demo"},
)
with open("out.mp3", "wb") as f:
    for chunk in response.iter_bytes():
        f.write(chunk)
```

Validation rules for these extensions:
- `seed`: uint32 (`[0, 4294967295]`)
- `temperature`: `> 0`
- `top_k`: `>= 0`
- `top_p`: `[0, 1]`
- `win_size`: `> 0`
- `tau_r`: `>= 0`
- `min_token_text_ratio`: `>= 0`
- `max_token_text_ratio`: `>= 0` and `>= min_token_text_ratio` (when both are set)
- `stream`: boolean
- `chunk_tokens`: uint32 (`[0, 4294967295]`)

If validation fails, the server returns OpenAI-style `400` with an error object.

### Request/Response Format Handling

Both modes (WebUI and API) share the same audio encoding logic:

| Format | Content-Type | Backend |
|--------|-------------|---------|
| `wav` | `audio/wav` | Audio encoder or internal PCM16 WAV fallback |
| `pcm` | `audio/L16` | Raw PCM16 little-endian bytes |
| `mp3` | `audio/mpeg` | FFmpeg encoder (runtime-dependent) |
| `flac` | `audio/flac` | FFmpeg encoder (runtime-dependent) |
| `opus` | `audio/opus` | FFmpeg encoder (runtime-dependent) |
| `aac` | `audio/aac` | FFmpeg encoder (runtime-dependent) |
| `m4a` | `audio/mp4` | FFmpeg encoder (runtime-dependent) |

### Helper Scripts

#### `tools/server/synthesize_via_api.py`

Uses OpenAI SDK directly and maps extension CLI flags to `extra_body` automatically.

- Dependency: `pip install openai`
- Standard request example:

```bash
python tools/server/synthesize_via_api.py \
  --base-url http://127.0.0.1:8080 \
  --model cosyvoice-3 \
  --voice alloy \
  --text "Hello from API" \
  --response-format wav \
  --output out.wav
```

- Batch generation (single process, sequential requests):

```bash
python tools/server/synthesize_via_api.py \
  --base-url http://127.0.0.1:8080 \
  --model cosyvoice-3 \
  --voice alloy \
  --text "Batch request sample" \
  --response-format wav \
  --output samples/out.wav \
  --requests 5
```

When `--requests > 1`, outputs are saved as `out_001.wav`, `out_002.wav`, ...

- With non-standard extension fields:

```bash
python tools/server/synthesize_via_api.py \
  --base-url http://127.0.0.1:8080 \
  --model cosyvoice-3 \
  --voice alloy \
  --text "Hello with sampling overrides" \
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

- Streaming request with real-time playback (requires `pyaudio`):

```bash
python tools/server/synthesize_via_api.py \
  --base-url http://127.0.0.1:8080 \
  --model cosyvoice-3 \
  --voice alloy \
  --text "Streaming TTS demo" \
  --response-format wav \
  --stream
```

Additional options for streaming:
- `--stream`: Enable streaming TTS. Audio plays in real-time via pyaudio (WAV format) or saves progressively.
- `--chunk-tokens <value>`: Tokens per streaming chunk (0 = model default).
- `--no-play`: Disable real-time playback even with `--stream` (useful for saving streaming output to file).

## CLI Tool (`tools/cli`)
Executable name: `cosyvoice-cli`

> Press `Ctrl+C` during inference to interrupt generation (stops as soon as possible).

Show help:
```bash
cosyvoice-cli --help
```

### A) TTS from an existing prompt_speech file
```bash
cosyvoice-cli \
  --model model.gguf \
  --prompt-speech prompt_speech.gguf \
  --text "Hello from CosyVoice" \
  --output out.wav
```

### B) End-to-end frontend + TTS (extract prompt_speech on the fly)
```bash
cosyvoice-cli \
  --model model.gguf \
  --speech-tokenizer speech_tokenizer.onnx \
  --campplus campplus.onnx \
  --prompt-audio ref.wav \
  --prompt-text "reference transcript" \
  --text "target text" \
  --output out.wav
```

### C) Frontend-only mode (generate prompt_speech and exit)
```bash
cosyvoice-cli \
  --frontend-only \
  --speech-tokenizer speech_tokenizer.onnx \
  --campplus campplus.onnx \
  --prompt-audio ref.wav \
  --prompt-text "reference transcript" \
  --prompt-speech-output prompt_speech.gguf
```

### D) Interactive mode (REPL)
```bash
cosyvoice-cli \
  --model model.gguf \
  --prompt-speech prompt_speech.gguf \
  --interactive
```

When neither `--text` nor `--output` is provided, interactive mode is enabled automatically.
Type text at the `> ` prompt to synthesize, or use slash commands:

- `/play [code]`: Play cached audio (requires audio support; disabled with `COSYVOICE_CLI_NO_PLAYBACK=ON`). Press `Ctrl+C` to stop playback.
- Press `Ctrl+C` during TTS generation to gracefully stop synthesis mid-generation via the stop-request API — output up to that point remains valid.
- `/save <file> [code]`: Save cached audio to file.
- `/list`: List cached audio.
- `/query [code]`: Show audio details.
- `/delete [code]`: Delete cached audio.
- `/clear`: Clear cached audio.
- `/seed [value]`: Show or set next seed.
- `/seed-policy <auto|fixed|random>`: Show or set seed policy.
- `/force-f32 [value]`: Show the current F32 accumulation mask, or apply a new mask (same syntax as `--force-f32`; invalid values are rejected without changing the current mask).
- `/stream`: Toggle streaming playback (audio plays progressively during generation).
- `/chunk-tokens [value]`: Show or set tokens per streaming chunk.
- `/help`: Show command list.
- `/exit`: Exit interactive mode. `Ctrl+C` also exits.

Each successful generation prints a stats line: streaming shows the time from request start to the first audio chunk (`first-packet`), non-streaming shows the whole-utterance time (`total`):

```
Generated audio 3 (4.20s, rtf=0.85, first-packet=312.4ms), seed=42.
Generated audio 4 (4.20s, rtf=0.85, total=3570.0ms), seed=42.
```

The `[code]` parameter defaults to the last synthesized audio when omitted.

### Option Reference

Core options:
- `--help, -h`: Show help message and exit.
- `--interactive`: Run in interactive REPL mode.
- `--model, -m <file>`: CosyVoice model file (`.gguf`) used for TTS.
- `--backend-path <dir>`: GGML backend directory. If omitted, the CLI will load the GGML backend from the executable's directory.
- `--backend <name>`: GGML backend device name (e.g. `cpu`, `cuda0`, `mtl0` — run `cosyvoice-cli --list-backends` for the exact names on your machine). Default: `auto` (best available). Mutually exclusive with `--cpu`/`--cuda`.
- `--cpu`: Use CPU backend (equivalent to `--backend cpu`). Mutually exclusive with `--cuda`/`--backend`.
- `--cuda`: Use CUDA backend (equivalent to `--backend cuda0`). Mutually exclusive with `--cpu`/`--backend`.
- `--list-backends`: Print the GGML backends discovered at runtime (the ones actually loaded from the executable's directory, or `--backend-path`) and exit. The names printed are exactly what `--backend` accepts. Useful to confirm that the GGML libraries are in the right place and new enough; the server exposes the same list over HTTP via `GET /backends`.
- `--simd-level <auto|scalar|sse42|avx|avx2|avx10-256|avx512>`: Cap the CPU DSP SIMD tier (x86-64 only). `scalar` disables SIMD at runtime without a rebuild; higher levels allow every tier up to that class. Default: `auto` (or the `COSYVOICE_SIMD_LEVEL` env var). Applies to the frontend DSP path (`--frontend-only`) as well. Not available on non-x86 builds.
- `--text, -t <text>`: Text to synthesize.
- `--output, -o <file>`: Output audio path.
  - Normal build: format is inferred from file extension.
  - `COSYVOICE_NO_AUDIO=ON`: output is always WAV.
- `--speed, -s <value>`: Speech speed multiplier. Default: `1.0`. Must be `> 0`.
- `--seed <value>`: Random seed for sampling and internal noise generation. Must be an unsigned 32-bit integer. Default: random.
- `--seed-policy <auto|fixed|random>`: Seed strategy. `auto` = `fixed` if `--seed` is given, otherwise `random`. Default: `auto`. Ignored in `--frontend-only` mode (warning will be printed).
- `--strict-seed <0|1>`: Strictly guarantee identical audio for the same sampler seed, at the cost of a small extra prefill pass. Disable for a slightly faster prefill (strict seed reproducibility is then no longer guaranteed). Default: `1` (enabled).
- `--max-llm-len <value>`: Maximum input token count for LLM (`n_max_seq`). Default: `4096`. Must be a positive integer.
- `--threads, -j <value>`: CPU thread count for model inference. Must be an unsigned 32-bit integer. Default: `0` (use current hardware concurrency).
- `--memory-pool <size>`: Preallocate the process-wide pool for internal C++ containers. Accepts a byte count or a `K`/`M`/`G` binary suffix (e.g. `4MiB`); `0` defers to `COSYVOICE_MEMORY_POOL_BYTES`, `-1` disables. Default: `4MiB` (or the env var, which wins when valid). Applied when the runtime is initialized (before model load); ignored by `--list-backends` and `--frontend-only`.
- `--sched-reserve <frames|auto|off>`: Pre-reserve the Flow scheduler and intermediate buffers at model load for a worst-case mel length. `auto`/`0` derives `n_max_seq * token_mel_ratio`; `N > 0` is clamped to that maximum; `off` disables the reservation. Default: off (or the `COSYVOICE_SCHED_RESERVE` env var, which takes precedence when valid). Applied when loading a model; ignored by `--list-backends` and `--frontend-only`. The model fails to load if the reservation cannot fit; the reservation is skipped when a DiT KV cache is configured. When active, the CLI prints a `sched_reserve` line (frames and estimated MiB) in the model info; use `--sched-reserve off` to remove it.
- `--llm-kv-cache-type <f32|f16|bf16|f8_e4m3|q8_0|q5_1|q5_0|q4_1|q4_0|k=<type>,v=<type>[,fallback=<type>]>`: LLM KV cache type. Single type (e.g. `q8_0`) uses the same format for K and V. Use separate K/V types (e.g. `k=q8_0,v=q4_0`) for different formats. Default: `k=q8_0,v=q4_0,fallback=q8_0`. For 16-bit storage, prefer `f16` (more mantissa bits and wider backend support); use `bf16` only when `f16` overflows on models with very large activations, trading precision for fp32-like range.
- `--inference-buffer-policy <shared|balanced|dedicated>`: Inference buffer policy. Only effective in interactive mode; non-interactive mode always uses `shared` for minimal memory footprint and fastest single-shot synthesis. Default: `dedicated`.
- `--mode <zero-shot|instruct|cross-lingual>`: TTS mode. Default: auto-detect from `--instruction`.
- `--instruction, -i <text>`: Instruction text for instruct mode.
- `--dit-kv-cache-type <f32|f16|bf16|f8_e4m3|q8_0|q5_1|q5_0|q4_1|q4_0|k=<type>,v=<type>[,fallback=<type>]>`: DiT KV cache type (interactive only). Same format as `--llm-kv-cache-type`. Default: `k=q8_0,v=q4_0,fallback=q8_0`.
- `--dit-kv-fixed-slots <value>`: Number of fixed (non-offloadable) DiT KV cache slots (interactive only). Each fixed step occupies a dedicated device slot; fixed steps map to the tail of the diffusion steps. Default: `0` (disabled).
- `--dit-kv-offloadable-slots <value>`: Number of CPU-offloadable DiT KV cache slots (interactive only). All offloadable steps share a single device scratch slot and copy KV to/from one CPU buffer per slot. Default: `0` (disabled). A value of `1` is normalized to a fixed slot; `fixed + offloadable` is clamped to the diffusion step count.
- `--dit-kv-actual-fixed-slots <value>`: Physical device KV slots backing the fixed DiT KV slots (interactive only). Adjacent fixed steps are grouped and share one cache, reducing resident DiT KV memory. `0` = no sharing (one slot per fixed step); clamped to `[1, --dit-kv-fixed-slots]`. Default: `0`.
- `--dit-kv-actual-offloadable-slots <value>`: Physical CPU KV buffers backing the offloadable DiT KV slots (interactive only). Adjacent offloadable steps are grouped and share one buffer (loaded at the group's first step, stored at its last). `0` = no sharing; clamped to `[1, --dit-kv-offloadable-slots]`. Default: `0`.
- `--dit-kv-cache-length <value>`: Maximum DiT KV cache sequence length (interactive only). Default: `0` (auto, `max-llm-len * 10`).
- `--diffusion-steps <value>`: Number of flow-matching diffusion steps per chunk. `0`/negative uses the model's `decoder.diffusion_steps` metadata (default `10`); clamped to `50`.
- `--stream`: Enable streaming playback in interactive mode (audio plays progressively during generation).
- `--chunk-tokens <value>`: Tokens per streaming chunk (interactive only). Smaller chunks → lower first-chunk latency but higher overhead and RTF; larger chunks → lower RTF but higher first-chunk latency. Default: model-defined.
- `--llm-flash-attn <0|1>`: Enable/disable LLM flash attention. Default: `1` (enabled).
- `--flow-flash-attn <0|1>`: Enable/disable Flow/DiT flash attention. Default: `1` (enabled).
- `--force-f32 <value>`: F32 accumulation mask applied to newly built graphs. Accepts `none`/`0`, `default` (`attention,flash-attention`; default), `all`, a comma-separated list of `llm`, `flow`, `hift`, `attention`, `flash-attention`, or a decimal/`0x` integer mask; names are case-insensitive and unknown names or bits are rejected. `llm`/`flow`/`hift` cover the entire module graph and take precedence over the attention bits for that module; `attention` covers non-flash attention QK scores only; `flash-attention` covers flash attention. Only ggml accumulator precision is affected (weight, activation, and KV cache storage types are unchanged). Applied after model load; in interactive mode `/force-f32` can update it at runtime. Ignored by `--frontend-only` and `--list-backends` (warning will be printed).
- `--llm-weight-fusion <0|1>`: Enable/disable fusion of compatible LLM attention q/k/v and gate/up weights. Default: `1` (enabled). Only applied when loading a model; ignored by `--frontend-only` and `--list-backends`. Fusion is skipped for in-place CPU loads; see `COSYVOICE_NO_MMAP_ZEROCOPY`. `COSYVOICE_LLM_WEIGHT_FUSION=0` still force-disables it.
- `--dit-weight-fusion <0|1>`: Enable/disable fusion of compatible DiT attention q/k/v weights. Default: `1` (enabled). Only applied when loading a model; ignored by `--frontend-only` and `--list-backends`. Fusion is skipped for in-place CPU loads; see `COSYVOICE_NO_MMAP_ZEROCOPY`. `COSYVOICE_DIT_WEIGHT_FUSION=0` still force-disables it.

Sampling override options:
- `--temperature <value>`: Sampling temperature, must be `> 0`.
- `--top-k <value>`: Top-k sampling size, must be `>= 0`.
- `--top-p <value>`: Top-p sampling threshold, must be in `[0, 1]`.
- `--win-size <value>`: Repetition window size, must be `> 0`.
- `--tau-r <value>`: Repetition penalty coefficient, must be `>= 0`.
- `--min-token-text-ratio <value>`: Minimum generated token/text ratio, must be `>= 0`.
- `--max-token-text-ratio <value>`: Maximum generated token/text ratio, must be `>= 0` and not less than `--min-token-text-ratio` when both are set.

Log options:
- `--verbose, -v`: Show detailed runtime sections (context, advanced sampling, memory, full timings).
- `--quiet, -q`: Suppress non-error logs.
- `--quiet` and `--verbose` cannot be used together.

Frontend options (available when frontend is compiled, i.e. `COSYVOICE_NO_FRONTEND=OFF`):
- `--frontend-only`: Run frontend only, save `prompt_speech`, then exit.
- `--speech-tokenizer <file>`: Frontend speech tokenizer ONNX file.
- `--campplus <file>`: Frontend campplus ONNX file.
- `--prompt-audio <file>`: Reference audio file for frontend.
  - If built with `COSYVOICE_NO_AUDIO=ON`, use:
    - `--prompt-audio-16k <16k_pcm_file>`: 16 kHz float PCM file.
    - `--prompt-audio-24k <24k_pcm_file>`: 24 kHz float PCM file.
- `--prompt-text <text>`: Transcript of the reference audio.
- `--prompt-speech-output <file>`: Save generated `prompt_speech` to file.

Prompt source options:
- `--prompt-speech <file>`: Use a saved `prompt_speech` file.
- Choose exactly one source:
  - a saved `--prompt-speech`, or
  - frontend inputs (`--speech-tokenizer`, `--campplus`, audio input, optional/required `--prompt-text` depending on mode).
- Using `--prompt-speech` and frontend inputs together is rejected.
- Typical reuse workflow: generate and save `prompt_speech.gguf` with `--frontend-only`, then run future synthesis with `--prompt-speech` directly.

Text normalization:
- `--disable-text-normalization`: Disable ICU text normalization before tokenization.
- This option exists only when ICU is enabled (`COSYVOICE_NO_ICU=OFF`).
- `--disable-text-splitting`: Disable fragment splitting before synthesis.
- `--disable-fast-split`: Disable fast token-based fragment synthesis.
- `--disable-fade-in`: Disable the default 20 ms output fade-in.

Runtime logs:
- Basic request info (model path, mode, prompt source, output, speed, resolved CPU thread count, seed source) is shown before model loading.
- During model loading, a spinner (`| / - \\`) is shown in the console.
- Backend info now includes UMA (unified memory architecture) detection result and effective buffer policy. The UMA result is informational only and does not change the buffer policy.
- Default output is concise and formatted with sections.
- `--verbose` shows full runtime details, including context/memory breakdown and full timing stages.
- `--quiet` suppresses runtime info and timings (errors still print).
- Sampling lines include source directly inline, e.g. `temperature : 1.0000 (model default)`.
- Memory in `--verbose` shows post-generation values with deltas against pre-generation snapshot.

Required vs optional:
- Required for normal TTS: `--model`, `--text`, `--output`, and one prompt source (`--prompt-speech` OR frontend inputs).
- Required for `--frontend-only`: `--speech-tokenizer`, `--campplus`, audio input, `--prompt-speech-output`.
- Optional parameters use defaults from CLI or model metadata:
  - CLI defaults: `--speed=1.0`, `--max-llm-len=4096`, `--threads=0` (hardware concurrency), `--llm-kv-cache-type=k=q8_0,v=q4_0,fallback=q8_0`, `--mode=auto`, `--memory-pool=4MiB` (or `COSYVOICE_MEMORY_POOL_BYTES`), `--sched-reserve=off` (or `COSYVOICE_SCHED_RESERVE`), `--force-f32=default` (`attention,flash-attention`), `--llm-weight-fusion=1`, `--dit-weight-fusion=1`.
  - Sampling defaults (`temperature`, `top_k`, `top_p`, `win_size`, `tau_r`, token/text ratios) come from model config unless overridden by CLI.

## CLI Quick Reference

### Required arguments by scenario

| Scenario | Required |
|---|---|
| TTS with existing prompt_speech | `--model`, `--prompt-speech`, `--text`, `--output` |
| End-to-end frontend + TTS | `--model`, `--speech-tokenizer`, `--campplus`, `--prompt-audio` (or `--prompt-audio-16k` + `--prompt-audio-24k`), `--text`, `--output` |
| Frontend-only | `--frontend-only`, `--speech-tokenizer`, `--campplus`, audio input, `--prompt-speech-output` |
| Interactive mode | `--model`, one prompt source, no `--text`/`--output` required |

### Defaults at a glance

| Option | Default | Source |
|---|---|---|
| `--mode` | `auto` | CLI |
| `--speed` | `1.0` | CLI |
| `--max-llm-len` | `4096` | CLI |
| `--threads` | `0` (hardware concurrency) | CLI |
| `--memory-pool` | `4MiB` (or `COSYVOICE_MEMORY_POOL_BYTES`) | CLI |
| `--sched-reserve` | off (or `COSYVOICE_SCHED_RESERVE`) | CLI |
| `--llm-kv-cache-type` | `k=q8_0,v=q4_0,fallback=q8_0` | CLI |
| `--inference-buffer-policy` | `dedicated` (interactive) / `shared` (non-interactive) | CLI |
| `--seed` | random | runtime |
| `--strict-seed` | `1` (enabled) | CLI |
| `--simd-level` | `auto` (or `COSYVOICE_SIMD_LEVEL`) | CLI |
| `--stream` | `false` | CLI |
| `--chunk-tokens` | model-defined | model |
| `--dit-kv-cache-type` | `k=q8_0,v=q4_0,fallback=q8_0` | CLI |
| `--dit-kv-fixed-slots` | `0` (disabled) | CLI |
| `--dit-kv-offloadable-slots` | `0` (disabled) | CLI |
| `--dit-kv-actual-fixed-slots` | `0` (no sharing) | CLI |
| `--dit-kv-actual-offloadable-slots` | `0` (no sharing) | CLI |
| `--dit-kv-cache-length` | `0` (auto, `max-llm-len * 10`) | CLI |
| `--diffusion-steps` | `0` (model `decoder.diffusion_steps` metadata, default `10`; max `50`) | CLI |
| `--llm-flash-attn` | `1` (enabled) | CLI |
| `--flow-flash-attn` | `1` (enabled) | CLI |
| `--force-f32` | `default` (`attention,flash-attention`) | CLI |
| `--llm-weight-fusion` | `1` (enabled) | CLI |
| `--dit-weight-fusion` | `1` (enabled) | CLI |
| `temperature`, `top_k`, `top_p`, `win_size`, `tau_r`, `min/max_token_text_ratio` | model metadata | model |

### Typical command templates

```bash
# Reuse prompt_speech
cosyvoice-cli --model model.gguf --prompt-speech prompt_speech.gguf --text "hello" --output out.wav

# Frontend + TTS in one command
cosyvoice-cli --model model.gguf --speech-tokenizer speech_tokenizer.onnx --campplus campplus.onnx --prompt-audio ref.wav --prompt-text "ref text" --text "target" --output out.wav

# Frontend-only (prepare prompt_speech for later reuse)
cosyvoice-cli --frontend-only --speech-tokenizer speech_tokenizer.onnx --campplus campplus.onnx --prompt-audio ref.wav --prompt-text "ref text" --prompt-speech-output prompt_speech.gguf

# Interactive mode
cosyvoice-cli --model model.gguf --prompt-speech prompt_speech.gguf --interactive
```

### Validation and Mode Behavior

- `--frontend-only` requires: `--speech-tokenizer`, `--campplus`, audio input, and `--prompt-speech-output`.
- Normal TTS requires: `--model`, `--text`, `--output`, and one prompt source.
- If `--prompt-speech` is not provided:
  - frontend inputs are required;
  - `--prompt-text` is required in `zero-shot` mode;
  - `--prompt-text` is ignored in `instruct` and `cross-lingual` modes.
- `--mode` behavior:
  - `auto`: resolves to `instruct` when `--instruction` is provided, otherwise `zero-shot`.
  - `instruct` without `--instruction`: warning, then fallback to `zero-shot`.
  - `zero-shot` with `--instruction`: warning, and `--instruction` is ignored.
  - unrecognized mode value: warning, then auto-detect.
- If frontend is not available (`COSYVOICE_NO_FRONTEND=ON`), `--prompt-speech` is mandatory.
- In `--frontend-only` mode, `--seed` is accepted but ignored (warning will be printed).
- In `--frontend-only` mode, `--seed-policy` is accepted but ignored (warning will be printed).
- In `--frontend-only` mode, `--threads` is accepted but ignored (warning will be printed).
- In `--frontend-only` mode, `--memory-pool` is accepted but ignored (warning will be printed).
- In `--frontend-only` mode, `--sched-reserve` is accepted but ignored (warning will be printed).
- In `--frontend-only` mode, `--llm-weight-fusion` and `--dit-weight-fusion` are accepted but ignored (warning will be printed).
- In `--frontend-only` mode, `--force-f32` is accepted but ignored (warning will be printed).
- In `--frontend-only` mode, sampling override options are accepted but ignored (warning will be printed).
