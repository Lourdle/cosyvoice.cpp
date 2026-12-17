# Third-Party Notices

This project includes bundled third-party components under `vendor/` and also
contains code adapted/referenced from external open-source projects.

Release archives redistribute prebuilt third-party binaries and statically
linked vendor code. Every archive therefore ships the repository `LICENSE`,
this file, and a `licenses/` directory with the full license texts of the
redistributed binaries (ONNX Runtime; ICU in the `icu=ON` Linux/Windows
variants) and of the statically linked or header-only code compiled into the
binaries (`cpp-httplib`, PCRE2, nlohmann/json, KissFFT, the llama.cpp
tokenizer, and sse_mathfun; ARM64 archives also ship SIMDe). Vendors whose
license requires no attribution (miniaudio) are noted below but do not need a
separate file.

## GGML

- Upstream: https://github.com/ggml-org/ggml
- Local path: `vendor/ggml` (auto-cloned by the build if absent)
- Usage in this project: **core dependency** — the tensor compute library that
  backs the LLM, Flow (DiT), and HiFT inference and all accelerator backends
  (CUDA / Metal / Vulkan / SYCL). GGML is the foundation split out of the
  llama.cpp project.
- Local modifications: none — the tree is used as unmodified upstream code.
- Upstream copyright: Copyright (C) 2020-2026 Georgi Gerganov and GGML contributors
- License: MIT
- License text location: `LICENSE` at the root of the upstream repository (it ships
  with the upstream clone the build fetches). `vendor/ggml/` is git-ignored and may be a
  shallow local copy without the LICENSE file — if you redistribute, restore the
  full upstream tree (delete `vendor/ggml` and let CMake re-clone) and ship the
  MIT text with your binary.
- Redistribution: release archives do **not** bundle GGML; the executables load
  `libggml*` / `ggml*.dll` supplied by the user, and `DEPENDENCIES.txt` names
  the libraries to install. If you bundle those libraries yourself, ship the
  upstream MIT text alongside them.

## llama.cpp (tokenizer implementation reference)

- Upstream: https://github.com/ggml-org/llama.cpp
- Usage in this project: tokenizer implementation is adapted/modified from llama.cpp
- Upstream copyright: Copyright (c) 2023-2026 The ggml authors
- License: MIT
- License text location: `LICENSE` in the upstream repository, copied into
  `vendor/licenses/llama.cpp/`; release archives ship it as
  `licenses/llama.cpp/LICENSE`.
- Note: the runtime compute library (GGML) shipped alongside llama.cpp is
  listed in its own section above.

## ONNX Runtime

- Upstream: https://github.com/microsoft/onnxruntime
- Usage in this project: frontend speech pipeline (SpeechTokenizer +
  CampPlus speaker embedding) via the C API; prebuilt binaries are fetched
  into `<build>/_deps/onnxruntime` at configure time or supplied via
  `ORT_PREBUILT_DIR`.
- License: MIT
- License text location: `LICENSE` in the released ONNX Runtime package
  (also at https://github.com/microsoft/onnxruntime/blob/main/LICENSE);
  release archives bundle it, together with upstream's
  `ThirdPartyNotices.txt`, under `licenses/onnxruntime/`.

## ICU (International Components for Unicode)

- Upstream: https://github.com/unicode-org/icu
- Usage in this project: optional text normalization frontend; prebuilt
  binaries are fetched into `<build>/_deps/icu` or supplied via
  `ICU_PREBUILT_DIR`. Disable with `-DCOSYVOICE_NO_ICU=ON`.
- Sourcing: resolution order is `ICU_PREBUILT_DIR` → `find_package(ICU)` (system
  ICU) → upstream download. Release builds remove the runner's `libicu-dev` so
  the download branch runs: Windows downloads the upstream MSVC build, Linux
  downloads the upstream `Ubuntu24.04-x64` build (arm64 Linux builds the same
  release from source), macOS uses Homebrew `icu4c`. The release version is
  recorded in each archive's `DEPENDENCIES.txt`.
- Redistribution: the `icu=ON` release artifacts for Linux and Windows bundle
  the ICU runtime libraries (`libicu{uc,i18n,data}.so.<major>` /
  `icu{uc,in,dt}<major>.dll`)
  unmodified, with the upstream license text shipped under `licenses/icu/LICENSE`
  inside the archive.
- License: Unicode License v3 (permissive, MIT-style)
- License text location: https://www.unicode.org/license.txt

## SIMDe (SIMD Everywhere)

- Upstream: https://github.com/simd-everywhere/simde
- Usage in this project: optional header-only dependency that emulates the
  SSE4.2+FMA3 SIMD tier on non-x86 ISAs (ARM64/NEON); auto-detected or
  supplied via `SIMDE_INCLUDE_DIR`. x86 builds never use it; the ARM64
  release archives compile it in.
- License: MIT
- License text location: `COPYING` in the SIMDe checkout; ARM64 release
  archives ship it as `licenses/simde/COPYING` and record the resolved commit
  in `DEPENDENCIES.txt`.

## miniaudio

- Upstream: https://github.com/mackron/miniaudio
- Local path: `vendor/miniaudio/miniaudio.h`
- License: dual-licensed by upstream as Public Domain (The Unlicense) or MIT-0
- License text location: embedded at the end of `vendor/miniaudio/miniaudio.h`

## PCRE2

- Upstream: https://github.com/PCRE2Project/pcre2
- Local path: `vendor/pcre2`
- License: BSD-3-Clause WITH PCRE2-exception
- License text location: `vendor/pcre2/LICENCE.md`; release archives ship it
  under `licenses/pcre2/LICENCE.md`.

### Note on PCRE2 JIT / SLJIT

PCRE2 documents that `deps/sljit` carries its own license when present.
Release builds keep PCRE2's JIT disabled (`PCRE2_SUPPORT_JIT=OFF`), so
`deps/sljit` is not compiled; if you enable JIT, retain and distribute the
corresponding sljit license as well.

## KissFFT (FFT reference/adaptation)

- Upstream: https://github.com/mborgerding/kissfft
- Local usage: `src/fft.cpp`, `src/fft.h`, `src/simd/simd-kernels-impl.h`
- Usage in this project: FFT core logic and the radix-2/3/4/5 and generic
  butterflies reference/adapt the KissFFT mixed-radix design
  (`src/simd/simd-kernels-impl.h`); SIMD optimization/integration is implemented in
  this project.
- Upstream copyright: Copyright (c) 2003-2010 Mark Borgerding
- License: BSD-3-Clause
- License text location: `COPYING` and `LICENSES/BSD-3-Clause` in the
  upstream repository, copied into `vendor/licenses/kissfft/`; release
  archives ship both as `licenses/kissfft/COPYING` and
  `licenses/kissfft/LICENSES/BSD-3-Clause`.

## cpp-httplib

- Upstream: https://github.com/yhirose/cpp-httplib
- Local path: `vendor/cpp-httplib`
- License: MIT
- License text location: `vendor/cpp-httplib/LICENSE` (also in the header
  comment of `vendor/cpp-httplib/httplib.h`); release archives ship the
  former under `licenses/cpp-httplib/LICENSE`.

## nlohmann/json

- Upstream: https://github.com/nlohmann/json
- Local path: `vendor/nlohmann`
- License: MIT, plus the licenses of the code embedded in the amalgamated
  `json.hpp`: the Abseil-derived `detail/meta/cpp_future.hpp` carries
  Apache-2.0 code (Copyright 2018 The Abseil Authors), Hedley is CC0-1.0,
  and the dtoa implementation is MIT (Copyright (c) 2009 Florian Loitsch).
- License text location: the texts are stored next to the header in
  `vendor/nlohmann/` (`LICENSE.MIT`, `LICENSE.dtoa`, `LICENSES/`); release
  archives ship them as `licenses/nlohmann/LICENSE.MIT`,
  `licenses/nlohmann/LICENSE.dtoa`,
  `licenses/nlohmann/LICENSES/Apache-2.0.txt`, and
  `licenses/nlohmann/LICENSES/CC0-1.0.txt`. The vendored `json.hpp` itself
  only carries SPDX identifiers and copyright lines, not the full texts.

## sse_mathfun / AVX_mathfun (portable SIMD math reference)

- Upstream: http://gruntthepeon.free.fr/ssemath/ (Julien Pommier)
- Local usage: `src/simd/simd-math.h`
- Usage in this project: the polynomial approximations for log/log10/sin/cos
  follow the Cephes-derived algorithms popularized by sse_mathfun.h /
  AVX_mathfun.h; re-implemented in this project on top of portable SSE/AVX
  intrinsics (also usable via SIMDe on ARM64).
- License: zlib
- License text location: copied into `vendor/licenses/sse_mathfun/zlib.txt`;
  release archives ship it as `licenses/sse_mathfun/zlib.txt`.

## FFmpeg (optional audio backend)

- Upstream: https://ffmpeg.org
- Usage in this project: optional audio backend (`COSYVOICE_AUDIO_BACKEND=FFMPEG`) for
  multi-format audio encoding/decoding. FFmpeg is not part of this repository and is
  never bundled: it is linked dynamically, and the archive's `DEPENDENCIES.txt` names
  the shared libraries to place next to the executables.
- How it is obtained: resolution order is `FFMPEG_PREBUILT_DIR` → system FFmpeg
  (`pkg-config`, then headers/libraries) → pinned prebuilt download. On Windows
  and Linux, CMake resolves the newest 9.1 LGPL shared build from
  https://github.com/BtbN/FFmpeg-Builds/releases/latest (`winarm64`/`win64`,
  `ffmpeg-n9.1-*-lgpl-shared-9.1.zip`; `linuxarm64`/`linux64`,
  `ffmpeg-n9.1-*-lgpl-shared-9.1.tar.xz`), so the linked sonames do not follow
  the build host. On macOS the same step downloads the LGPLv3 shared build
  published by https://github.com/ispysoftware/agentdvr-ffmpeg-build
  (`ffmpeg9.1-lgpl-macos-arm64-notarized.zip`; only arm64 is wired up), which is
  configured without `--enable-gpl`, plus the matching `ffmpeg-9.1` release
  tarball from https://ffmpeg.org/releases for the public headers (the AgentDVR
  archive ships runtime libraries only; `libavutil/avconfig.h` is generated at
  configure time). The release workflow does not install Homebrew's `ffmpeg`
  formula (a `--enable-gpl --enable-version3` build), so the release artifacts
  never link it; it only serves as the runtime fallback. A source build that
  leaves a system FFmpeg visible to `pkg-config` still links that build unless
  `FFMPEG_PREBUILT_DIR` is set.
- Redistribution: the release artifacts do **not** bundle FFmpeg on any platform; the
  archive's `DEPENDENCIES.txt` names the four libraries to copy next to the executables.
  On macOS the references are the major sonames (`@rpath/libavcodec.63.dylib` and the
  other three), so a copy from that zip and a Homebrew install are interchangeable and a
  9.x update that does not bump the soname keeps working.
- License: the default builds are LGPL (BtbN: LGPL-2.1-or-later; the macOS AgentDVR
  build: LGPLv3) and contain no GPL-only components. A GPL-enabled FFmpeg is only
  involved if you build or supply one yourself (see below).

### Redistributing with the default LGPL build

The repository code stays MIT-licensed. When you redistribute a package that includes
the default LGPL FFmpeg shared libraries, you must:

1. Ship this notices file and the LGPL license text that comes with FFmpeg
2. Keep FFmpeg replaceable by a modified version of your own — dynamic linking already
   achieves this — and make the source of any FFmpeg modifications you make available
3. Preserve the copyright notices that ship with FFmpeg

### Redistributing with a GPL-enabled FFmpeg (optional)

If you build or ship a GPL-enabled FFmpeg, you must:

1. License the combined work under GPL-2.0-or-later or a compatible license
2. Provide the complete corresponding source of the combined work to all recipients
3. State clearly that a GPL-enabled FFmpeg is included

Complying with FFmpeg's licenses is the responsibility of the user/distributor, not of
this project's maintainers.

### Further reading

- https://ffmpeg.org/legal.html
- https://github.com/FFmpeg/FFmpeg/blob/master/LICENSE.md
