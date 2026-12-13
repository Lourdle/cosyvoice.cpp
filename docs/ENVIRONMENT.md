# Environment Variables

The runtime library (`cosyvoice`) and its tools read a small set of environment variables. All of them are optional and read on a best-effort basis; invalid values are ignored with a warning where applicable.

| Variable | Scope | Purpose |
|---|---|---|
| `COSYVOICE_SIMD_LEVEL` | Library load | Cap the CPU DSP SIMD dispatch tier (x86-64 only) |
| `COSYVOICE_MAX_WEIGHT_BUFFER_SIZE` | Model load | Override the largest per-buffer weight allocation, in bytes |
| `COSYVOICE_NO_MMAP_ZEROCOPY` | Model load | Disable zero-copy host weights (file mapping or `zero_copy` memory buffer, CPU backends) |
| `COSYVOICE_LLM_WEIGHT_FUSION` | Model load | Fuse compatible LLM q/k/v and gate/up weights into larger matrices (0 disables) |
| `COSYVOICE_DIT_WEIGHT_FUSION` | Model load | Fuse compatible DiT attention q/k/v weights into larger matrices (0 disables) |
| `COSYVOICE_LOG_VERBOSE` | Logging | Print INFO/DEBUG log output in Release builds |
| `COSYVOICE_HIFT_PHASE_LOG` | Streaming TTS | Log HiFT streaming frame accounting |
| `COSYVOICE_DUMP_MEL` | Streaming TTS | Append new mel frames to a file for continuity debugging |
| `COSYVOICE_STAGE_TIMING` | TTS inference | Log per-stage inference timings |
| `COSYVOICE_SCHED_RESERVE` | Model load | Pre-reserve the Flow buffers for a worst-case mel length |
| `COSYVOICE_MEMORY_POOL_BYTES` | Runtime init | Preallocate a process-wide pool for internal C++ containers, in bytes (`0` disables; unset leaves it to the tool default) |

## `COSYVOICE_SIMD_LEVEL`

Read **once at library load** by every consumer of the library (also affecting `cosyvoice-cli`, `cosyvoice-server`, and `quantize`). Caps the runtime CPU DSP dispatch tier on x86-64. See [SIMD.md — Runtime control API](SIMD.md#runtime-control-api) for the full semantics.

Accepted values (case-insensitive):

- `auto` — no cap; use the fastest tier the CPU supports (default).
- `scalar` (alias `none`) — disable SIMD at runtime.
- `sse42` (alias `sse4.2`) — cap at the SSE4.2-class tier.
- `avx` — cap at the AVX-class tier.
- `avx2` — cap at the AVX2-class tier.
- `avx10-256` (aliases `avx10_256`, `avx10.1-256`, `avx10_1_256`) — hide the 512-bit tiers; AVX10-256 stays available.
- `avx512` (alias `avx-512`) — allow everything (same as `auto`).

Invalid values are silently ignored. Changing the variable after the library is loaded has no effect. Precedence: an explicit `cosyvoice_set_simd_level()` call (e.g. `--simd-level` on the CLI/server) > the environment variable > `AUTO`.

Example:

```bash
COSYVOICE_SIMD_LEVEL=avx2 cosyvoice-cli --model model.gguf --prompt-speech prompt_speech.gguf --text "hello" --output out.wav
```

Only applicable on x86-64. Non-x86 builds (including SIMDe-on-ARM64) fix the tier at compile time and ignore this variable.

## `COSYVOICE_NO_MMAP_ZEROCOPY`

Read at model load. When a model is loaded from a file, CPU backends use the file mapping in place: weight tensors point into the mapped GGUF instead of being copied into a separate CPU buffer. The same in-place path is used by `cosyvoice_load_model_from_memory()` when `zero_copy` is true. This saves roughly one model-sized copy of resident memory and speeds up loading. Set this variable to any value other than `0` to force the previous copy behavior.

- Only applies when the active device is the CPU backend and it supports `buffer_from_host_ptr`; GPU loads always copy the weights to the device.
- While the context is alive the mapped file stays open. On Windows the file is opened with `FILE_SHARE_DELETE`, so it can still be renamed or deleted; the deletion takes effect when the context is released, and the original mapping stays readable until then.
- When weights are used in place from an in-memory buffer, that buffer must stay valid and unchanged until the context is released.

## `COSYVOICE_LLM_WEIGHT_FUSION`

Read at model load. When the LLM weights are copied to the backend, the loader concatenates compatible attention q/k/v projections and MLP gate/up projections into single matrices. Attention fusion uses `qkv` when all three projections share a type; otherwise it selects the first available pair in `qk_v`, `qv_k`, `q_kv` order. Each fused group is evaluated with one matrix multiplication and the individual projections are views into its output; if q/k/v all have distinct types, they remain separate. This is enabled by default when the copy path is used and falls back to separate projections for layouts or types that cannot be fused. The `llm_weight_fusion` model parameter is the primary switch; setting the variable to `0` force-disables fusion, while any other value leaves the parameter unchanged. On the CLI, use `--llm-weight-fusion <0|1>`; `cosyvoice-server` accepts the same option and applies it to startup loads and, by default, to WebUI model loads. The variable still force-disables when set to `0`.

Fusion does not apply to in-place CPU loads (a file mapping, or an in-memory buffer loaded with `zero_copy`, while `COSYVOICE_NO_MMAP_ZEROCOPY` is unset and the CPU backend supports `buffer_from_host_ptr`), because the copy is what makes the concatenated matrix possible. Setting `COSYVOICE_NO_MMAP_ZEROCOPY=1` restores fusion on CPU at the cost of copying the weights once. The loader logs the number of fused groups and the attention layout counts at INFO level when verbose logging is enabled.

## `COSYVOICE_DIT_WEIGHT_FUSION`

Read at model load. Controls the DiT (Flow/CFM estimator) attention projections independently of the LLM. When the DiT weights are copied to the backend, compatible q/k/v projections are concatenated into one matrix and each projection becomes a row view of a single matrix multiplication. The layout rules match the LLM: `qkv` when all three projections share a type, otherwise the first available pair in `qk_v`, `qv_k`, `q_kv` order, leaving unfusable projections separate. The `dit_weight_fusion` model parameter is the primary switch; setting the variable to `0` force-disables DiT fusion, while any other value leaves the parameter unchanged. Fusion is enabled by default on the copy path and is skipped for in-place mmap loads for the same reason as the LLM variant. On the CLI, use `--dit-weight-fusion <0|1>`; `cosyvoice-server` accepts the same option and applies it to startup loads and, by default, to WebUI model loads. The variable still force-disables when set to `0`.

## `COSYVOICE_MAX_WEIGHT_BUFFER_SIZE`

Set at model load. Overrides the largest weight buffer the loader asks a backend to allocate, in bytes. It exists to exercise the multi-buffer weights path and to work around backends whose drivers impose an allocation limit. The value is parsed as a decimal byte count; `0` removes the cap entirely.

- Setting a value smaller than the largest tensor causes a startup error explaining that the buffer limit is too small.
- Setting a value that is *very small* (below 64 MiB) emits a warning that many device buffers will be created, which can slow loading and fragment device memory.
- An invalid (non-numeric) value is ignored with a warning.

This complements the limit a backend reports through `ggml_backend_get_max_size`; on backends that report no limit (such as CPU and CUDA, which return `SIZE_MAX`) it is the only way to force the multi-buffer allocation path.

Example:

```bash
# Force 256 MiB weight buffers
COSYVOICE_MAX_WEIGHT_BUFFER_SIZE=268435456 cosyvoice-cli --model model.gguf --prompt-speech prompt_speech.gguf --text "hello" --output out.wav
```

## `COSYVOICE_LOG_VERBOSE`

Controls whether INFO/DEBUG messages from the library are printed. Debug builds (`_DEBUG`) enable it by default; Release builds keep it off unless the variable is set (any value, even an empty one) or one of the diagnostics below (`COSYVOICE_STAGE_TIMING`, `COSYVOICE_HIFT_PHASE_LOG`) is set. Warning and error messages are always printed.

All output goes through the active GGML log callback; the default callback prints these levels to stdout.

## `COSYVOICE_HIFT_PHASE_LOG`

Setting the variable to any value (even an empty one) enables HiFT streaming frame accounting — the code only checks that the variable is *set* (`getenv` returns non-null), so to disable it the variable must be unset. While streaming, each chunk logs a line with `prompt_frames`, `input_frames`, `new_frames`, `cache_frames`, `emitted_frames`, and `emitted_total` through the GGML log callback at INFO. Setting this variable also enables verbose output (see `COSYVOICE_LOG_VERBOSE`). Intended for debugging HiFT cache/streaming seams.

Example:

```bash
COSYVOICE_HIFT_PHASE_LOG=1 cosyvoice-cli --model model.gguf --prompt-speech prompt_speech.gguf --text "hello" --output out.wav --stream
```

## `COSYVOICE_DUMP_MEL`

Set to a file path. During streaming TTS, each chunk appends its newly-generated mel frames to that file in a simple binary format so the chunked mel sequence can be inspected for continuity across streaming joins:

```
[uint32 n_new_frames][uint32 mel_dimension][float32 * (n_new_frames * mel_dimension)]
```

The file is opened in append mode, so it accumulates across calls and runs. The variable must be **unset** to disable it — an empty string is still "set" (`getenv` returns non-null), in which case the code tries to open the empty path and silently does nothing.

Example:

```bash
COSYVOICE_DUMP_MEL=/tmp/mel.bin cosyvoice-cli --model model.gguf --prompt-speech prompt_speech.gguf --text "hello" --output out.wav --stream
```

This is a debugging aid; the format is not a stable API and may change without notice.

## `COSYVOICE_STAGE_TIMING`

Setting the variable to any value (even an empty one) enables per-stage inference timing. The library times the pipeline and prints each line through the GGML log callback at INFO; setting this variable also enables verbose output, so the lines are visible in Release builds.

- `stage timing: text: ...` — once per high-level TTS call: emoji stripping, text normalization and tokenization.
- `stage timing: ...` — once per synthesis round (one LLM job plus one vocoder pass): LLM prefill/decode/epilogue, flow encode, DiT diffusion, mel assembly and HiFT, including per-token/per-step averages and the number of graphs that had to be rebuilt. In streaming mode the line is prefixed with the chunk index; the first chunk's time is the time to first audio. `buffers=`/`t2w=` are the current scheduler compute buffer and Flow intermediate buffer sizes, so growth across rounds is visible.
- `stage timing: stream: ...` — summary of a streaming request: chunk count, total wall time and per-stage sums.
- `stage timing: sched re-reserved ...` — the graph scheduler had to reserve its compute buffers again, which synchronizes the backends; the line includes the buffer size before the re-reservation and the round line counts these events as `sched_reallocs`.
- `stage timing: token2wav re-allocated (dit context|mel): X -> Y MiB` — the intermediate Flow buffer was freed and allocated again at the new size while its contents grew; this only happens without a scheduler reservation (`COSYVOICE_SCHED_RESERVE` or `sched_reserve_frames`) or beyond the reserved length. The round line counts these events as `t2w_reallocs`.

While the variable is unset the instrumentation only costs one branch per stage boundary and never reads the clock.

Example:

```bash
COSYVOICE_STAGE_TIMING=1 cosyvoice-cli --model model.gguf --prompt-speech prompt_speech.gguf --text "hello" --output out.wav --stream
```

## `COSYVOICE_SCHED_RESERVE`

Pre-reserves the Flow (DiT) buffers at model load for a worst-case mel length: the scheduler compute buffers, the intermediate buffer that carries the DiT step state and the accumulated mel between steps, and the host-side mel cache. The backend scheduler re-plans its allocation whenever the graph layout changes and only ever grows its buffers, so on the default (non-KV) Flow path a streaming request reallocates them chunk after chunk as the accumulated mel grows. Reserving up front moves those allocations to load time and keeps them out of the inference path. Only the Flow path is covered; the LLM and HiFT graphs keep the previous behavior.

The value is a mel frame count:

- unset — does not override the model parameter; `cosyvoice_model_params_t::sched_reserve_frames` decides (default `0`, disabled).
- negative or not a number — ignored (an invalid value logs a warning); the model parameter decides.
- `0` — use the length derived from the context parameters: `n_max_seq * token_mel_ratio` (the longest mel the model can emit).
- `N > 0` — reserve for `N` mel frames, clamped to the derived maximum.

The reserved length is a fixed cost in compute memory: the scheduler buffers are pre-grown to that worst case even for short requests (roughly 0.7 MiB per frame with the reference model). Size it to the longest audio you expect; longer requests still work and simply grow the buffers as before. The reservation is skipped when a DiT KV cache is configured (`dit_kv_fixed_slots`/`dit_kv_offloadable_slots`), because that path already keeps the per-chunk graph size bounded.

On the CLI, use `--sched-reserve <frames|auto|off>` (`auto` is the same as `0`; `off` disables the reservation); `cosyvoice-server` accepts the same option and applies it to startup loads and to WebUI model loads. The CLI defaults to no reservation, the server defaults to `auto` in API mode, and WebUI mode defaults to no reservation; `--sched-reserve off` explicitly disables it in API mode, and a frame count or `auto` enables it where it is off. When a reservation is active, the tools print a concise summary without requiring verbose logging: the CLI adds a `sched_reserve` line to its model info, `cosyvoice-server` adds one to its startup banner (per worker), and the WebUI shows the frame count and estimated MiB in the loaded-model info and `GET /status` (`sched_reserve_frames`/`sched_reserve_mib`). When the variable is also present with `--sched-reserve`, the tool prints a warning: a valid value takes precedence, while an invalid value is ignored and the option is used instead. If the reservation cannot be satisfied, loading fails with an error instead of continuing without it: the CLI exits, and the server refuses to start in API mode or reports the load failure in WebUI mode, so the memory problem surfaces at load time rather than mid-request.

`sched_reserve_frames` is the primary switch for API callers: `0` disables the reservation, `COSYVOICE_SCHED_RESERVE_AUTO` derives it, and `N > 0` requests `N` frames. A valid `COSYVOICE_SCHED_RESERVE` takes precedence over it, and the CLI/server `--sched-reserve` option simply writes the model parameter (`off` writes `0`). No reservation is performed when the variable is unset (or invalid) and the model parameter is `0`; the CLI and WebUI mode use that default, while API server mode defaults to `COSYVOICE_SCHED_RESERVE_AUTO`.

Example:

```bash
COSYVOICE_SCHED_RESERVE=2048 cosyvoice-cli --model model.gguf --prompt-speech prompt_speech.gguf --text "hello" --output out.wav --stream
```

## `COSYVOICE_MEMORY_POOL_BYTES`

Preallocates a process-wide memory pool for the library's per-request C++ scratch containers (tokenizer scratch and outputs, text chunking, text normalization, and TTS/worker working buffers). Loaded model, vocabulary, prompt, and other persistent state use the system allocator. The pool is backed by a `std::pmr::synchronized_pool_resource` with an arena reserved at runtime initialization. Requests up to 32 KiB are served from the pool; larger or over-aligned requests go directly to the system allocator. When the arena is exhausted the pool continues from the system heap, so the value is not a hard memory cap.

The value is a size in bytes:

- unset — the variable contributes nothing; the pool stays disabled unless `memory_pool_bytes` (or a tool default) enables it.
- `0` — disable the pool.
- `N > 0` — enable the pool with an `N`-byte initial arena; the size is rounded up to the arena alignment (64 KiB).
- negative or not a number — ignored with a warning.

The variable is applied when the runtime is initialized, or on the first pooled allocation when `cosyvoice_init_runtime()` is never called, so it must be set before either happens. `memory_pool_bytes` takes precedence: `0` defers to a valid variable, `COSYVOICE_MEMORY_POOL_BYTES_DISABLED` (`-1`) forces the pool off, and any other value is applied with a warning when the variable is also set. Enabling the pool after pooled containers have already allocated is rejected with a warning and leaves the system allocator active.

`cosyvoice-cli` and `cosyvoice-server` default `--memory-pool` to 4 MiB (measured single-request scratch peaks stay below 1 MiB), so the pool is on unless the variable holds a valid value or the option overrides it. Pass `--memory-pool -1` to disable it and `--memory-pool 0` to defer to the variable.

Pool setup is process-lifetime: the arena is not returned to the OS and is reused for the life of the process. The pool does not cover ggml/backend tensors, ICU-internal allocations, or `tools/`/`tests/` code. The startup banner and any warnings are printed once during runtime initialization.

Example:

```bash
COSYVOICE_MEMORY_POOL_BYTES=33554432 COSYVOICE_LOG_VERBOSE=1 cosyvoice-cli --model model.gguf --prompt-speech prompt_speech.gguf --text "hello" --output out.wav --stream
```
