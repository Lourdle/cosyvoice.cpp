#pragma once

#include "cosyvoice.h"
#include "cosyvoice-lowlevel.h"
#include "tool_common.h"

#ifndef COSYVOICE_NO_FRONTEND
    #include "cosyvoice-frontend.h"
#endif
#ifndef COSYVOICE_NO_AUDIO
    #include "cosyvoice-audio.h"
#endif

#include <charconv>
#include <cstdio>
#include <format>
#include <memory>

inline void print_build_info(const char* program)
{
    std::printf("%s %s (commit %s) | platform %s | compiler %s | config %s\n",
        program,
        cosyvoice_get_version_string(),
        cosyvoice_get_build_commit(),
        cosyvoice_get_build_platform(),
        cosyvoice_get_build_compiler(),
        cosyvoice_get_build_config());
}

template <typename T, auto deleter>
struct tool_deleter { void operator()(T* ptr) const noexcept { deleter(ptr); } };

using cosyvoice_context_handle = std::unique_ptr<cosyvoice_context, tool_deleter<cosyvoice_context, &cosyvoice_free>>;
#ifndef COSYVOICE_NO_FRONTEND
using cosyvoice_frontend_handle = std::unique_ptr<cosyvoice_frontend_context, tool_deleter<cosyvoice_frontend_context, &cosyvoice_frontend_free>>;
#endif
using cosyvoice_prompt_speech_handle = std::unique_ptr<cosyvoice_prompt_speech, tool_deleter<cosyvoice_prompt_speech, &cosyvoice_prompt_speech_free>>;
using cosyvoice_prompt_handle = std::unique_ptr<cosyvoice_prompt, tool_deleter<cosyvoice_prompt, &cosyvoice_prompt_free>>;
using cosyvoice_tts_context_handle = std::unique_ptr<cosyvoice_tts_context, tool_deleter<cosyvoice_tts_context, &cosyvoice_tts_context_free>>;
#ifndef COSYVOICE_NO_AUDIO
using audio_buffer_handle = std::unique_ptr<float, tool_deleter<float, &cosyvoice_audio_free>>;
using cosyvoice_audio_encoder_handle = std::unique_ptr<cosyvoice_audio_encoder, tool_deleter<cosyvoice_audio_encoder, &cosyvoice_audio_encoder_destroy>>;
#endif

#ifdef COSYVOICE_SIMD_CONTROL_SUPPORTED
// CPU DSP SIMD tier name parsing, shared by the CLI and the server. The name
// set must stay in sync with the internal env-var mapping in
// src/simd/cosyvoice-simd.cpp (COSYVOICE_SIMD_LEVEL).
inline bool parse_simd_level_arg(const std::string& value, cosyvoice_simd_level_t* result)
{
    const auto lowered = to_lower(value);
    if (lowered == "auto")
        *result = COSYVOICE_SIMD_LEVEL_AUTO;
    else if (lowered == "scalar" || lowered == "none")
        *result = COSYVOICE_SIMD_LEVEL_SCALAR;
    else if (lowered == "sse42" || lowered == "sse4.2")
        *result = COSYVOICE_SIMD_LEVEL_SSE42;
    else if (lowered == "avx")
        *result = COSYVOICE_SIMD_LEVEL_AVX;
    else if (lowered == "avx2")
        *result = COSYVOICE_SIMD_LEVEL_AVX2;
    else if (lowered == "avx10-256" || lowered == "avx10_256" ||
             lowered == "avx10.1-256" || lowered == "avx10_1_256")
        *result = COSYVOICE_SIMD_LEVEL_AVX10_1_256;
    else if (lowered == "avx512" || lowered == "avx-512")
        *result = COSYVOICE_SIMD_LEVEL_AVX512;
    else
        return false;
    return true;
}

inline const char* simd_level_to_string(cosyvoice_simd_level_t level)
{
    switch (level)
    {
    case COSYVOICE_SIMD_LEVEL_AUTO:
        return "auto";
    case COSYVOICE_SIMD_LEVEL_SCALAR:
        return "scalar";
    case COSYVOICE_SIMD_LEVEL_SSE42:
        return "sse42";
    case COSYVOICE_SIMD_LEVEL_AVX:
        return "avx";
    case COSYVOICE_SIMD_LEVEL_AVX2:
        return "avx2";
    case COSYVOICE_SIMD_LEVEL_AVX10_1_256:
        return "avx10-256";
    case COSYVOICE_SIMD_LEVEL_AVX512:
        return "avx512";
    default:
        return "unknown";
    }
}

inline std::string simd_caps_to_string(uint32_t caps)
{
    std::string result;
    auto add = [&](uint32_t bit, const char* name)
    {
        if (caps & bit)
        {
            if (!result.empty())
                result += ",";
            result += name;
        }
    };
    add(COSYVOICE_SIMD_CAP_SSE42, "sse42");
    add(COSYVOICE_SIMD_CAP_AVX, "avx");
    add(COSYVOICE_SIMD_CAP_FMA3, "fma3");
    add(COSYVOICE_SIMD_CAP_AVX2, "avx2");
    add(COSYVOICE_SIMD_CAP_AVX512, "avx512");
    add(COSYVOICE_SIMD_CAP_AVX10_1_256, "avx10-256");
    add(COSYVOICE_SIMD_CAP_AVX10_1_512, "avx10-512");
    return result.empty() ? "none (scalar)" : result;
}
#endif

inline bool parse_kv_cache_type_arg(const std::string& value, cosyvoice_kv_cache_type_t* result)
{
    // Check for separate K/V format: "k=<type>,v=<type>" or "k=<type>,v=<type>,fallback=<type>"
    auto k_pos = value.find("k=");
    auto v_pos = value.find("v=");
    if (k_pos != std::string::npos && v_pos != std::string::npos)
    {
        auto k_start = k_pos + 2;
        auto k_end = value.find_first_of(",", k_start);
        auto k_str = value.substr(k_start, k_end - k_start);
        auto v_start = v_pos + 2;
        auto v_end = value.find_first_of(",", v_start);
        auto v_str = value.substr(v_start, v_end - v_start);

        cosyvoice_kv_cache_type_t k_type, v_type;

        if (!parse_kv_cache_type_arg(k_str, &k_type) ||
            !parse_kv_cache_type_arg(v_str, &v_type))
            return false;

        // Parse optional fallback
        auto f_pos = value.find("fallback=");
        cosyvoice_kv_cache_type_t fallback_type;
        if (f_pos != std::string::npos)
        {
            auto f_start = f_pos + 9;
            auto f_end = value.find_first_of(",", f_start);
            auto f_str = value.substr(f_start, f_end - f_start);
            if (!parse_kv_cache_type_arg(f_str, &fallback_type))
                return false;
        }
        else
        {
            fallback_type = v_type; // default fallback = V type
        }

        *result = COSYVOICE_MAKE_SEPARATE_KV_CACHE(k_type, v_type, fallback_type);
        return true;
    }

    // Unified type.
    const auto lowered = to_lower(value);
    if (lowered == "f32")
        *result = COSYVOICE_KV_CACHE_TYPE_F32;
    else if (lowered == "f16")
        *result = COSYVOICE_KV_CACHE_TYPE_F16;
    else if (lowered == "q8_0")
        *result = COSYVOICE_KV_CACHE_TYPE_Q8_0;
    else if (lowered == "q5_1")
        *result = COSYVOICE_KV_CACHE_TYPE_Q5_1;
    else if (lowered == "q5_0")
        *result = COSYVOICE_KV_CACHE_TYPE_Q5_0;
    else if (lowered == "q4_1")
        *result = COSYVOICE_KV_CACHE_TYPE_Q4_1;
    else if (lowered == "q4_0")
        *result = COSYVOICE_KV_CACHE_TYPE_Q4_0;
    else if (lowered == "bf16")
        *result = COSYVOICE_KV_CACHE_TYPE_BF16;
    else if (lowered == "f8_e4m3")
        *result = COSYVOICE_KV_CACHE_TYPE_F8_E4M3;
    else
        return false;
    return true;
}

inline bool parse_inference_buffer_policy_arg(const std::string& value, cosyvoice_inference_buffer_policy_t* result)
{
    const auto lowered = to_lower(value);
    if (lowered == "shared")
        *result = COSYVOICE_INFERENCE_BUFFER_POLICY_SHARED;
    else if (lowered == "balanced")
        *result = COSYVOICE_INFERENCE_BUFFER_POLICY_BALANCED;
    else if (lowered == "dedicated")
        *result = COSYVOICE_INFERENCE_BUFFER_POLICY_DEDICATED;
    else
        return false;
    return true;
}

inline bool parse_force_f32_mask_arg(std::string_view value, uint32_t* result)
{
    const auto text = trim_copy(std::string(value));
    if (text.empty())
        return false;

    const auto lowered = to_lower(text);
    uint32_t mask = 0;

    if (lowered == "none")
        mask = 0;
    else if (lowered == "default")
        mask = COSYVOICE_FORCE_F32_DEFAULT;
    else if (lowered == "all")
        mask = COSYVOICE_FORCE_F32_ALL;
    else
    {
        const bool is_hex = lowered.size() > 2 && lowered[0] == '0' && lowered[1] == 'x';
        const bool is_numeric = is_hex || (!lowered.empty() && std::isdigit(static_cast<unsigned char>(lowered[0])) != 0);
        if (is_numeric)
        {
            const std::string_view digits = is_hex ? std::string_view(lowered).substr(2) : std::string_view(lowered);
            if (digits.empty())
                return false;
            const auto [ptr, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), mask, is_hex ? 16 : 10);
            if (ec != std::errc{} || ptr != digits.data() + digits.size())
                return false;
        }
        else
        {
            size_t start = 0;
            while (true)
            {
                const auto comma = lowered.find(',', start);
                const auto token = trim_copy(lowered.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
                if (token.empty())
                    return false;

                if (token == "llm")
                    mask |= COSYVOICE_FORCE_F32_LLM;
                else if (token == "flow")
                    mask |= COSYVOICE_FORCE_F32_FLOW;
                else if (token == "hift")
                    mask |= COSYVOICE_FORCE_F32_HIFT;
                else if (token == "attention")
                    mask |= COSYVOICE_FORCE_F32_ATTENTION;
                else if (token == "flash-attention" || token == "flash_attention")
                    mask |= COSYVOICE_FORCE_F32_FLASH_ATTENTION;
                else
                    return false;

                if (comma == std::string::npos)
                    break;
                start = comma + 1;
            }
        }
    }

    if ((mask & ~COSYVOICE_FORCE_F32_ALL) != 0)
        return false;
    *result = mask;
    return true;
}

inline std::string force_f32_mask_to_string(uint32_t mask)
{
    if (mask == 0)
        return "none";

    std::string result;
    auto add = [&](uint32_t bit, const char* name)
    {
        if ((mask & bit) == 0)
            return;
        if (!result.empty())
            result += ",";
        result += name;
    };
    add(COSYVOICE_FORCE_F32_LLM, "llm");
    add(COSYVOICE_FORCE_F32_FLOW, "flow");
    add(COSYVOICE_FORCE_F32_HIFT, "hift");
    add(COSYVOICE_FORCE_F32_ATTENTION, "attention");
    add(COSYVOICE_FORCE_F32_FLASH_ATTENTION, "flash-attention");

    const uint32_t unknown = mask & ~COSYVOICE_FORCE_F32_ALL;
    if (unknown != 0)
    {
        if (!result.empty())
            result += ",";
        result += std::format("0x{:X}", unknown);
    }
    return result;
}

inline const char* inference_buffer_policy_to_string(cosyvoice_inference_buffer_policy_t policy)
{
    switch (policy)
    {
    case COSYVOICE_INFERENCE_BUFFER_POLICY_SHARED:
        return "shared";
    case COSYVOICE_INFERENCE_BUFFER_POLICY_BALANCED:
        return "balanced";
    case COSYVOICE_INFERENCE_BUFFER_POLICY_DEDICATED:
        return "dedicated";
    default:
        return "unknown";
    }
}

// Scheduler reservations are per worker and only surface in the loader's
// verbose INFO logs, so the tools print a concise summary whenever one is
// active. Returns an empty string when nothing is reserved.
inline std::string describe_sched_reserve(cosyvoice_context_t ctx, uint32_t reserved_frames)
{
    if (!ctx || reserved_frames == 0)
        return {};

    cosyvoice_memory_usage_t usage = {};
    cosyvoice_get_memory_usage(ctx, &usage);
    return std::format("{} mel frames (sched {:.1f} MiB, token2wav {:.1f} MiB)",
        reserved_frames,
        bytes_to_mib(usage.buffers + usage.cpu_buffers),
        bytes_to_mib(usage.token2wav));
}

inline std::string kv_cache_type_to_string(cosyvoice_kv_cache_type_t type)
{
    if (COSYVOICE_IS_SEPARATE_KV_CACHE(type))
    {
        auto fallback = COSYVOICE_KV_CACHE_FALLBACK(type);
        auto result = std::format("k={},v={}",
            kv_cache_type_to_string(COSYVOICE_K_CACHE_TYPE(type)),
            kv_cache_type_to_string(COSYVOICE_V_CACHE_TYPE(type)));
        if (fallback != COSYVOICE_V_CACHE_TYPE(type))
            result += std::format(",fallback={}", kv_cache_type_to_string(fallback));
        return result;
    }

    switch (type)
    {
    case COSYVOICE_KV_CACHE_TYPE_F32:
        return "f32";
    case COSYVOICE_KV_CACHE_TYPE_F16:
        return "f16";
    case COSYVOICE_KV_CACHE_TYPE_Q8_0:
        return "q8_0";
    case COSYVOICE_KV_CACHE_TYPE_Q5_1:
        return "q5_1";
    case COSYVOICE_KV_CACHE_TYPE_Q5_0:
        return "q5_0";
    case COSYVOICE_KV_CACHE_TYPE_Q4_1:
        return "q4_1";
    case COSYVOICE_KV_CACHE_TYPE_Q4_0:
        return "q4_0";
    case COSYVOICE_KV_CACHE_TYPE_BF16:
        return "bf16";
    case COSYVOICE_KV_CACHE_TYPE_F8_E4M3:
        return "f8_e4m3";
    default:
        return "unknown";
    }
}
