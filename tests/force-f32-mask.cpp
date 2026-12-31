// Model-free regression for force-f32 mask parsing and formatting.
#include "tool_common_cosyvoice.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

namespace
{
int failures = 0;

void check(bool condition, const char* what)
{
    if (!condition)
    {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

void expect_valid(std::string_view input, uint32_t expected, const char* canonical)
{
    uint32_t mask = 0xA5A5A5A5u;
    const bool ok = parse_force_f32_mask_arg(input, &mask);
    if (!ok || mask != expected)
    {
        std::fprintf(stderr, "FAIL: parse \"%.*s\": ok=%d mask=0x%X expected=0x%X\n",
            static_cast<int>(input.size()), input.data(), ok ? 1 : 0, mask, expected);
        ++failures;
        return;
    }

    const std::string text = force_f32_mask_to_string(mask);
    if (text != canonical)
    {
        std::fprintf(stderr, "FAIL: format 0x%X: \"%s\" expected \"%s\"\n",
            mask, text.c_str(), canonical);
        ++failures;
    }
}

void expect_invalid(std::string_view input)
{
    uint32_t mask = 0xA5A5A5A5u;
    const bool ok = parse_force_f32_mask_arg(input, &mask);
    if (ok)
    {
        std::fprintf(stderr, "FAIL: parse \"%.*s\" should be rejected (mask=0x%X)\n",
            static_cast<int>(input.size()), input.data(), mask);
        ++failures;
        return;
    }
    if (mask != 0xA5A5A5A5u)
    {
        std::fprintf(stderr, "FAIL: parse \"%.*s\" modified result on failure\n",
            static_cast<int>(input.size()), input.data());
        ++failures;
    }
}
} // namespace

int tool_entry(int argc, char** argv)
{
    (void)argc;
    (void)argv;
    std::printf("force-f32 mask argument regression\n");

    expect_valid("none", 0, "none");
    expect_valid("0", 0, "none");
    expect_valid("0x0", 0, "none");
    expect_valid("default", COSYVOICE_FORCE_F32_DEFAULT, "attention,flash-attention");
    expect_valid("DEFAULT", COSYVOICE_FORCE_F32_DEFAULT, "attention,flash-attention");
    expect_valid("  default  ", COSYVOICE_FORCE_F32_DEFAULT, "attention,flash-attention");
    expect_valid("all", COSYVOICE_FORCE_F32_ALL, "llm,flow,hift,attention,flash-attention");
    expect_valid("ALL", COSYVOICE_FORCE_F32_ALL, "llm,flow,hift,attention,flash-attention");
    expect_valid("31", COSYVOICE_FORCE_F32_ALL, "llm,flow,hift,attention,flash-attention");
    expect_valid("0x1f", COSYVOICE_FORCE_F32_ALL, "llm,flow,hift,attention,flash-attention");
    expect_valid("0X1F", COSYVOICE_FORCE_F32_ALL, "llm,flow,hift,attention,flash-attention");
    expect_valid("llm", COSYVOICE_FORCE_F32_LLM, "llm");
    expect_valid("flow", COSYVOICE_FORCE_F32_FLOW, "flow");
    expect_valid("hift", COSYVOICE_FORCE_F32_HIFT, "hift");
    expect_valid("attention", COSYVOICE_FORCE_F32_ATTENTION, "attention");
    expect_valid("flash-attention", COSYVOICE_FORCE_F32_FLASH_ATTENTION, "flash-attention");
    expect_valid("flash_attention", COSYVOICE_FORCE_F32_FLASH_ATTENTION, "flash-attention");
    expect_valid(" Flash_Attention ", COSYVOICE_FORCE_F32_FLASH_ATTENTION, "flash-attention");
    expect_valid("attention,flash-attention", COSYVOICE_FORCE_F32_DEFAULT, "attention,flash-attention");
    expect_valid("llm, flow ,hift,attention,flash-attention", COSYVOICE_FORCE_F32_ALL, "llm,flow,hift,attention,flash-attention");
    expect_valid("llm,LLM,llm", COSYVOICE_FORCE_F32_LLM, "llm");
    expect_valid("3", COSYVOICE_FORCE_F32_LLM | COSYVOICE_FORCE_F32_FLOW, "llm,flow");
    expect_valid("0x18", COSYVOICE_FORCE_F32_DEFAULT, "attention,flash-attention");
    expect_valid(" 16 ", COSYVOICE_FORCE_F32_FLASH_ATTENTION, "flash-attention");
    expect_valid("0x10", COSYVOICE_FORCE_F32_FLASH_ATTENTION, "flash-attention");

    expect_invalid("");
    expect_invalid("   ");
    expect_invalid(",");
    expect_invalid("none,");
    expect_invalid(",llm");
    expect_invalid("llm,,flow");
    expect_invalid("unknown");
    expect_invalid("llm,unknown");
    expect_invalid("flash");
    expect_invalid("llm 1");
    expect_invalid("0x");
    expect_invalid("0x1g");
    expect_invalid("0b1");
    expect_invalid("32");
    expect_invalid("0x20");
    expect_invalid("0x1f0");
    expect_invalid("4294967296");
    expect_invalid("999999999999999999999999");
    expect_invalid("-1");
    expect_invalid("+1");
    expect_invalid("1.0");

    check(force_f32_mask_to_string(COSYVOICE_FORCE_F32_ALL) == "llm,flow,hift,attention,flash-attention",
        "format all bits");
    check(force_f32_mask_to_string(COSYVOICE_FORCE_F32_ALL | 0x20u) == "llm,flow,hift,attention,flash-attention,0x20",
        "format unknown bits after known bits");
    check(force_f32_mask_to_string(0x2A0u) == "0x2A0", "format unknown bits only");

    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
