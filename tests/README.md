# Tests

Model-backed tests that exercise the runtime directly, without the HTTP server.
They load a CosyVoice 3 GGUF model (and, for TTS, a `prompt_speech.gguf`) from
disk and print pass/fail results to stdout. They are manual tools: they need a
real model, a working backend, and enough VRAM/RAM, so they are opt-in at
configure time and are not run by a plain `ctest`. `test-gguf-parser` and
`test-force-f32-mask` are the exceptions: they build their own inputs and need
no model or backend.

## Build

```sh
cmake -S . -B build -DCOSYVOICE_BUILD_TESTS=ON
cmake --build build --config Release --target test-llm-graph-reuse test-llm-weight-fusion test-dit-weight-fusion test-tts-stream test-kv-offload test-llm-prefill-stop test-mmap-zerocopy test-mmap-delete test-memory-zerocopy test-gguf-parser test-force-f32-mask test-force-f32-runtime test-sched-reserve
```

The executables land in `build/bin/<config>/` next to the shared library they
load (`cosyvoice`, `ggml`, and the backend DLLs).

## Requirements

- A CosyVoice 3 model in GGUF format (e.g. `CosyVoice3-2512_F32.gguf` or a
  quantized variant such as `CosyVoice3-2512_Q4_K_M.gguf`).
- A `prompt_speech.gguf` produced by the frontend export / `--prompt-speech-output`
  flow (only for `test-tts-stream` and `test-dit-weight-fusion`).
- A backend that supports the model. `CUDA0` for NVIDIA GPUs, `CPU`, or `MTL0`
  on Apple Silicon. Use the name printed by the backend registry at startup if
  unsure.

## `test-force-f32-mask`

Model-free regression for force-f32 mask argument parsing and formatting. It
checks the accepted names (`none`, `default`, `all`, `llm`, `flow`, `hift`,
`attention`, `flash-attention` and the `flash_attention` alias),
case-insensitive matching, whitespace handling, decimal and `0x` masks,
duplicate list entries, and canonical formatting. It also verifies that empty
values, unknown names, unknown bits, malformed numbers, and out-of-range values
are rejected without modifying the output mask.

```sh
build/bin/test-force-f32-mask
```

## `test-force-f32-runtime`

Model-backed regression for the model-wide force-f32 runtime API. It loads a
model, checks the default mask and invalid-mask rejection, verifies that a
duplicated context shares mask updates with the original, and runs LLM decode
and prefill passes after changing the mask to exercise graph rebuilds.

```sh
build/bin/test-force-f32-runtime /path/to/CosyVoice3-2512_Q4_K_M.gguf CPU
```

## `test-gguf-parser`

Synthetic regression for `gguf_parser`. It builds minimal GGUF buffers in
memory - with full control over the header, tensor record, declared alignment,
and available data bytes - and checks that valid files parse while malformed
ones are rejected. Covered cases include bad magic, unsupported version,
truncated headers, tensor data that does not fit the buffer, offset gaps,
non-power-of-two alignment, oversized tensor/KV counts, dimensions whose
element count or byte size would overflow, and null or empty buffers. It also
verifies the tensor names, types, sizes, and data pointers produced for a valid
file. Passing model paths additionally parses each file from a mapping,
cross-checks the stored byte size against `ggml_nbytes`, and validates the real
GGUF layout without a backend.

```sh
build/bin/test-gguf-parser
build/bin/test-gguf-parser /path/to/CosyVoice3-2512_Q4_K_M.gguf
```

## `test-llm-graph-reuse`

Regression for embedding-index lifetime in reused LLM graphs. It compares
repeated single-token decoding (which reuses the Flash Attention graph) against
fresh full-prefix evaluations. It needs a GGUF with non-F32 speech embeddings,
such as Q4_K_M, but no reference recording, ONNX assets, or network access.

```sh
build/bin/test-llm-graph-reuse /path/to/CosyVoice3-2512_Q4_K_M.gguf MTL0
build/bin/test-llm-graph-reuse /path/to/CosyVoice3-2512_Q4_K_M.gguf CPU
```

The test fails if a reused graph changes the next-token distribution by more
than the allowed backend rounding tolerance, or if the top token changes. CPU
uses a tight bound; GPU backends use a looser bound because prefill and
single-token decode select different matmul kernels. In particular, it catches
the unprotected `emb_pos` tensor being overwritten after its first use.

## `test-llm-weight-fusion`

Regression for LLM weight fusion. It loads the model twice, runs a full LLM
forward pass with fusion disabled and enabled, and compares the logits. It then
compares the probabilities from incremental decoding, prefill-logits, and
KV-cache prefill followed by decode. The test sets
`COSYVOICE_NO_MMAP_ZEROCOPY=1` so the CPU path copies the weights and can
exercise the fused attention and gate/up layouts. It also checks that the
enabled run reported fused weight groups. Pass the optional fourth argument to
require a specific attention layout (`qkv`, `qk_v`, `qv_k`, or `q_kv`) and verify
that only that layout was fused. Set `COSYVOICE_LOG_VERBOSE=1` to see the
loader's fusion summary.

```sh
build/bin/test-llm-weight-fusion CosyVoice3-2512_Q4_K_M.gguf CPU qk_v
build/bin/test-llm-weight-fusion CosyVoice3-2512_Q5_K_S.gguf CPU qkv
build/bin/test-llm-weight-fusion CosyVoice3-2512_F32.gguf CPU qkv
```

The test fails if the two logit buffers differ by more than the allowed
backend rounding tolerance. Quantized models select the available attention
layout from the q/k/v tensor types. The bundled Q4_K_M profile produces `qk_v`,
Q5_K_S produces `qkv`; `qv_k` and `q_kv` models can be generated from the F32
model with a tensor map that keeps one projection at a different type:

```sh
printf '%s\n' '{"layers\\..*\\.self_attn\\.k_proj\\.weight":"Q8_0"}' > qv_k.json
printf '%s\n' '{"layers\\..*\\.self_attn\\.q_proj\\.weight":"Q8_0"}' > q_kv.json
build/bin/quantize -f CosyVoice3-2512_F32.gguf -o CosyVoice3-2512_Q5_1_qv_k.gguf -t Q5_1 -M qv_k.json
build/bin/quantize -f CosyVoice3-2512_F32.gguf -o CosyVoice3-2512_Q5_1_q_kv.gguf -t Q5_1 -M q_kv.json
build/bin/test-llm-weight-fusion CosyVoice3-2512_Q5_1_qv_k.gguf CPU qv_k
build/bin/test-llm-weight-fusion CosyVoice3-2512_Q5_1_q_kv.gguf CPU q_kv
```

`Q5_1` is used as the default type because `ne0=896` is not divisible by the
K-block sizes; the mapped projection uses `Q8_0` to make its type distinct.
F32 models exercise the fully fused attention path.

## `test-dit-weight-fusion`

Regression for DiT attention weight fusion. It loads the model twice with
`llm_weight_fusion = false` and only `dit_weight_fusion` toggled, runs the same
fixed token sequence and prompt speech through `cosyvoice_token2wav`, and compares
the block-0 attention projections, the estimator output of the first diffusion step,
and the resulting waveform. The projection check captures the scheduler output of
the first DiT block and verifies that each packed q/k/v row slice matches the
corresponding separate projection.

```sh
build/bin/test-dit-weight-fusion CosyVoice3-2512_Q4_K_M.gguf CPU prompt_speech.gguf qk_v
build/bin/test-dit-weight-fusion CosyVoice3-2512_Q5_K_S.gguf CPU prompt_speech.gguf qkv
build/bin/test-dit-weight-fusion CosyVoice3-2512_Q5_1_qv_k.gguf CPU prompt_speech.gguf qkv
build/bin/test-dit-weight-fusion CosyVoice3-2512_Q5_1_q_kv.gguf CPU prompt_speech.gguf qkv
build/bin/test-dit-weight-fusion CosyVoice3-2512_F32.gguf CPU prompt_speech.gguf qkv
```

The optional fourth argument is the DiT attention layout expected in the fusion
log (`qkv`, `qk_v`, `qv_k`, or `q_kv`). DiT layouts depend on the attention
weight types, not on the LLM layout: the bundled Q4_K_M model produces `qk_v`
because q/k use Q4_K and V uses Q6_K, while Q5_K_S and all F16/F32 DiT variants
produce `qkv` even when the LLM uses a different layout.

On CPU the fused and separate projections, the estimator output, and the final
waveforms are bit-identical. A backend may choose a different matrix-multiplication
kernel once the output width changes, so on other backends the test requires the
block-0 projections to agree to `1e-3` and the estimator output to agree within
`5%` relative, and it does not assert waveform equality: the diffusion sampler and
the HiFT vocoder amplify a last-place projection difference into an
audible-scale waveform difference. Backends that keep an exact block-0 projection
(for example CUDA with F32 weights) are still checked for an exact waveform.

## `test-tts-stream`

Streaming TTS regression and listening tool. It synthesizes the same text twice
with the same seed and prompt — once through the streaming callback path and
once in a single non-streaming pass — then reports how the streamed audio lines
up with the full render, and saves both to wav so they can be compared by ear.

The tool exists mainly to check streaming seams (chunk boundaries) without
starting the HTTP server: it prints the per-chunk sizes, the sample step across
every seam, and the RMS/max deviation from the non-streaming reference.

A streaming chunk with fewer mel frames than the HiFT overlap window is kept in
the cache and vocoded with the next chunk, so small chunks stay safe.

### Usage

All arguments are positional. Provide `text` (the 5th argument or later) and
omit trailing arguments to use their defaults.

```sh
test-tts-stream [model.gguf] [backend] [chunk_tokens] [out_prefix] text \
                [instruction] [prompt_speech.gguf] \
                [speed] [seed] [diffusion_steps] [threads] [reset|continue] \
                [no-save]
```

| Argument | Default | Meaning |
|---|---|---|
| `model.gguf` | `CosyVoice3-2512_F32.gguf` | Model to load. |
| `backend` | `CUDA0` | Backend name (`CUDA0`, `CPU`, `MTL0`, ...). |
| `chunk_tokens` | `28` | Streaming LLM chunk size. |
| `out_prefix` | `cfv` | Writes `<prefix>_stream.wav` and `<prefix>_ns.wav`. |
| `text` | — (required) | Text to synthesize. |
| `instruction` | — | Instruction text; enables instruct mode. Omit or pass `-` for zero-shot. |
| `prompt_speech.gguf` | `prompt_speech.gguf` | Prompt speech file. |
| `speed` | `1.0` | Playback speed; `1.0` disables time stretching. |
| `seed` | `42` | Sampler seed (strict, reproducible). |
| `diffusion_steps` | `4` | Flow diffusion steps; `0` uses the GGUF value. |
| `threads` | `4` | CPU threads for the backend. |
| `reset\|continue` | `reset` | Sampler RNG policy across sessions. |
| `no-save` | off | Skip writing the wav files. |

Because text and instruction are positional, quote values that contain spaces.
A literal `-` for the instruction selects zero-shot mode, which is handy when
later optional arguments are also set.

### Output

```
stream: <N> samples (<s> s), <K> chunks in <ms>
  chunk 0: <n0> samples
  ...
non-stream: <N> samples (<s> s) in <ms>
max step overall: <step> @ sample <i> (<ms>)
seam 0: step=<step> rms64=<rms>
diff vs non-stream (n=<N>): rms=<rms> max=<max> @ sample <i> (<ms>)
saved <prefix>_stream.wav / <prefix>_ns.wav
```

- `chunk k` — samples emitted by each streaming callback.
- `seam k` — absolute sample-to-sample step right at the boundary after chunk
  `k`. A large step with a quiet `rms64` in the neighbourhood is a click.
- `max step overall` — the largest sample step anywhere in the streamed audio,
  including natural speech transients.
- `diff vs non-stream` — RMS and max deviation from the single-pass render.
  Streaming and non-streaming audio differ by design (the shared flow decoder
  attends over chunks while streaming), so this is a regression baseline rather
  than a pass/fail threshold.

### DiT KV cache overrides

These opt-in environment variables override the DiT KV cache settings for a
single `test-tts-stream` run without changing model defaults:

| Variable | Field |
|---|---|
| `COSYVOICE_TEST_DIT_KV_FIXED` | `dit_kv_fixed_slots` |
| `COSYVOICE_TEST_DIT_KV_OFFLOAD` | `dit_kv_offloadable_slots` |
| `COSYVOICE_TEST_DIT_KV_ACTUAL_FIXED` | `dit_kv_actual_fixed_slots` |
| `COSYVOICE_TEST_DIT_KV_ACTUAL_OFFLOAD` | `dit_kv_actual_offloadable_slots` |
| `COSYVOICE_TEST_DIT_KV_LEN` | `dit_kv_cache_length` |
| `COSYVOICE_TEST_DIT_KV_TYPE` | `dit_kv_cache_type` (single type only: `f32`, `f16`, `bf16`, `q8_0`, `q5_1`, `q5_0`, `q4_1`, `q4_0`) |

Values are read with `get_env_var()` and parsed with `std::from_chars`; unset
variables keep the default, and invalid values are ignored with a warning. The
non-streaming reference does not use the DiT KV cache.

### Examples

```sh
# Instruct mode, defaults, chunk 28.
build/bin/test-tts-stream CosyVoice3-2512_F32.gguf CUDA0 28 out \
    "今天天气不错，我们出去走走吧。" "清晰地說中文。"

# Zero-shot, smaller chunks, custom seed, keep the wavs.
build/bin/test-tts-stream CosyVoice3-2512_F32.gguf CUDA0 14 out \
    "今天天气不错，我们出去走走吧。" - "" 1.0 7

# CPU run with a quantized model and no wav output.
build/bin/test-tts-stream CosyVoice3-2512_Q4_K_M.gguf CPU 28 out \
    "Hello world." - "" 1.0 42 0 8 no-save
```

## `test-kv-offload`

Regression for the KV cache offload paths. It runs in two phases:

1. Dedicated buffer policy with two offloadable DiT KV slots — checks that the
   offloaded DiT cache is reported by `cosyvoice_get_memory_usage()` and is
   released by `cosyvoice_empty_buffer_cache()`.
2. Balanced buffer policy (LLM KV cache offload slot) — clears the buffer cache,
   twice, and synthesizes again. This catches the freed-context use and the
   double free on destruction that used to happen after
   `cosyvoice_empty_buffer_cache()`.

```sh
build/bin/test-kv-offload /path/to/CosyVoice3-2512_Q4_K_M.gguf CPU prompt_speech.gguf "你好。"
```

The model is loaded twice (once per phase), so the DiT KV cache length and the
LLM sequence length are kept small. It raises `max_token_text_ratio` so even a
short input reaches the offload path instead of truncating; it prints `PASS` on
success.

## `test-llm-prefill-stop`

Regression for stopping the LLM while it prefills a prompt. It runs a short
decode twice - once before and once after a long prefill that is interrupted by
`cosyvoice_request_stop()` from another thread - and requires identical tokens.
The interrupted prefill must report failure, generate no tokens, and leave the
LLM KV cache empty so the next job starts from a clean state.

```sh
build/bin/test-llm-prefill-stop /path/to/CosyVoice3-2512_Q4_K_M.gguf CPU prompt_speech.gguf
```

Unlike the TTS tests, it drives the low-level LLM API and needs neither the flow
decoder nor the vocoder. The stop is requested 100 ms after the long prefill
starts; the test fails if the prefill already finished by then.

## `test-mmap-zerocopy`

Regression for using the model file mapping in place on CPU backends. It loads
the model twice - once with the default zero-copy path and once with
`COSYVOICE_NO_MMAP_ZEROCOPY=1` forcing the copy path - and requires
bit-identical audio for the same text and seed.

```sh
build/bin/test-mmap-zerocopy /path/to/CosyVoice3-2512_Q4_K_M.gguf CPU prompt_speech.gguf "你好。"
```

It also prints the `parameters` memory usage of both loads; the zero-copy load
reports at least the size of the model file because the mapping backs the
weights. Only CPU backends use the zero-copy path, so pass `CPU` as the backend;
the test exits with code 2 for any other backend.

## `test-memory-zerocopy`

Regression for using a caller-owned in-memory model buffer in place on CPU
backends. It reads the model file into memory at an intentionally unaligned
offset and loads it twice through `cosyvoice_load_model_from_memory()` - once
with `zero_copy` set and once with the copy path - and requires bit-identical
audio for the same text and seed. The unaligned offset checks that the loader
aligns the weight view instead of aborting on the backend alignment assert. The
zero-copy load also duplicates the context, releases the original handle, and
synthesizes from the duplicate to check that the shared in-place buffer outlives
the first handle.

It also rejects truncated buffers on both weight paths, including one call with a
caller-supplied backend (the loader consumes it on failure), and loads once with
`params == NULL` and `zero_copy` set to cover the default-parameter path.

```sh
build/bin/test-memory-zerocopy /path/to/CosyVoice3-2512_Q4_K_M.gguf CPU prompt_speech.gguf "你好。"
```

It also prints the `parameters` memory usage of both loads; on CPU with the
zero-copy path active the first load reports at least the size of the in-memory
buffer (the buffer backs the weights) and more than the copy path. Other
backends, and runs with `COSYVOICE_NO_MMAP_ZEROCOPY` set, fall back to copying,
so only the audio comparison applies there. The buffer must stay alive until the
context is freed, which the test does; it does not need to be aligned.

## `test-mmap-delete`

Checks that deleting the model file while a zero-copy context is alive is safe.
It copies the given model to a work file, loads the copy on a CPU backend,
synthesizes once, deletes the work file, and synthesizes again. The second pass
must succeed and produce bit-identical audio, and the work file name must be
gone once the context is released. On Windows this relies on the mapping being
opened with `FILE_SHARE_DELETE`.

```sh
build/bin/test-mmap-delete model-Q4_0.gguf work.gguf CPU prompt_speech.gguf "你好。"
```

The work file is copied from the source model when it does not exist yet, so it
can be pointed at any writable location with room for one model copy. If the work
file already exists it is used as is, which allows hard-linking it to the model on
space-constrained drives.

## `test-memory-pool`

Regression for the process-wide memory pool and runtime initialization. It does
not need a model. Run without arguments to verify that a `params` struct size
that is not accepted by this build is rejected without consuming the one-time
initialization, initialize the pool early, verify that a second initialization
is rejected, and normalize text from four threads; run with `late` to make a
pooled allocation first and verify that a later initialization is rejected;
run with `zero` to verify that `memory_pool_bytes == 0` falls back to the
environment (or disables the pool); run with `disabled` to verify that
`COSYVOICE_MEMORY_POOL_BYTES_DISABLED` initializes with the system allocator.
All modes consume the one-time initialization.

Run the `late` mode to verify that pooled allocations made before runtime
initialization prevent a later pool setup; `COSYVOICE_MEMORY_POOL_BYTES` is read
only during `cosyvoice_init_runtime()` and is not applied on first pooled
allocation. The `zero` mode can also be run with the variable set to `0`, a byte
count, or an invalid value to check the fallback behavior. The `disabled` mode
can be run with the variable set to a byte count to check that
`memory_pool_bytes` still wins.

```sh
build/bin/test-memory-pool
build/bin/test-memory-pool late
build/bin/test-memory-pool zero
build/bin/test-memory-pool disabled
```

Each mode prints `PASS` on success.

## `test-sched-reserve`

Regression for `cosyvoice_model_params_t::sched_reserve_frames` and the
`COSYVOICE_SCHED_RESERVE` precedence. It loads the model once per case with a
small `n_max_seq` and checks the effective value reported by
`cosyvoice_get_model_params()`:

- an unknown `params_size` is rejected before the weights are loaded;
- `COSYVOICE_SCHED_RESERVE_AUTO` derives a positive frame count;
- a small `N > 0` is used as-is;
- an `N` above the derived maximum is clamped below `N`;
- a valid environment variable overrides the model parameter;
- an invalid environment variable is ignored and the model parameter wins;
- `0` with no environment variable disables the reservation.

```sh
build/bin/test-sched-reserve /path/to/CosyVoice3-2512_Q4_K_M.gguf CPU 8
```

The model is loaded several times, so a small, quantized model keeps the run
fast. It prints `PASS` on success.
