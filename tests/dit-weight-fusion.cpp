// Model-backed regression for DiT attention weight fusion. The packed q/k/v
// projection must reproduce the output of the separate projections. The waveform
// is only compared bit-exactly where both runs take the same matrix-multiplication
// path (CPU, and CUDA with F32 weights): a wider fused output can make a backend
// pick a different kernel, and the DiT amplifies that last-place difference by
// orders of magnitude across its blocks.
#include "cosyvoice.h"
#include "cosyvoice-lowlevel.h"
#include "tool_common.h"
#include <ggml-backend.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

static std::string fusion_log;
static ggml_log_callback default_log_callback = nullptr;
static void* default_log_user_data = nullptr;

static void capture_log(ggml_log_level level, const char* text, void*)
{
    if (text && std::strstr(text, "dit: fusing "))
        fusion_log.assign(text);
    if (default_log_callback)
        default_log_callback(level, text, default_log_user_data);
}

static bool parse_layout_count(std::string_view log, std::string_view layout, size_t& count)
{
    const auto prefix = std::format("{}=", layout);
    const auto pos = log.find(prefix);
    if (pos == std::string_view::npos)
        return false;

    const auto digits = log.substr(pos + prefix.size());
    const auto end = digits.find_first_not_of("0123456789");
    const auto number = digits.substr(0, end);
    const auto [ptr, error] = std::from_chars(number.data(), number.data() + number.size(), count);
    return error == std::errc{} && ptr == number.data() + number.size();
}

static void set_env(const char* name, const char* value)
{
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value)
        setenv(name, value, 1);
    else
        unsetenv(name);
#endif
}

struct run_result
{
    std::vector<float> samples;
    std::string fusion_log;
    bool fused = false;

    // Block-0 attention projections captured from the scheduler. The fused run
    // stores the packed q/k/v rows in `qkv`; the separate run stores `q`, `k`
    // and `v` individually.
    std::vector<float> qkv;
    std::vector<float> q;
    std::vector<float> k;
    std::vector<float> v;

    // The estimator output (the predicted mel) of the first diffusion step. It
    // sits at the end of the DiT, so it measures how much the projection drift
    // grows across the blocks before the vocoder amplifies it.
    std::vector<float> mel;
    int64_t projection_rows = 0;
    int64_t projection_cols = 0;
};

struct capture_state
{
    run_result* result = nullptr;
};

// Copies the output of a freshly evaluated node into `target`.
static void capture_tensor(ggml_tensor* t, std::vector<float>& target)
{
    target.resize(static_cast<size_t>(ggml_nelements(t)));
    ggml_backend_tensor_get(t, target.data(), 0, target.size() * sizeof(float));
}

static bool capture_projection(ggml_tensor* t, bool ask, void* ptr)
{
    auto& result = *static_cast<capture_state*>(ptr)->result;

    std::vector<float>* target = nullptr;
    bool is_projection = false;
    if (t->op == GGML_OP_MUL_MAT && t->src[0])
    {
        const std::string_view name(t->src[0]->name);
        constexpr std::string_view prefix = "decoder.estimator.transformer_blocks.0.attn.";

        is_projection = name == "decoder.estimator.proj_out.weight";
        if (name.substr(0, prefix.size()) == prefix)
        {
            if (name.ends_with(".to_qkv.weight") || name.ends_with(".to_qk.weight")
                || name.ends_with(".to_qv.weight") || name.ends_with(".to_kv.weight"))
                target = &result.qkv;
            else if (name.ends_with(".to_q.weight"))
                target = &result.q;
            else if (name.ends_with(".to_k.weight"))
                target = &result.k;
            else if (name.ends_with(".to_v.weight"))
                target = &result.v;
        }
        else if (is_projection)
        {
            target = &result.mel;
        }
    }

    // Only the first evaluation of each node is needed; do not make the
    // scheduler stop on the later diffusion steps.
    if (!target || !target->empty())
        return ask ? false : true;
    if (ask)
        return true;

    capture_tensor(t, *target);
    if (target == &result.q || target == &result.qkv)
    {
        result.projection_rows = t->ne[0];
        result.projection_cols = t->ne[1] * t->ne[2] * t->ne[3];
    }
    return true;
}

static bool run_token2wav(
    const char* model,
    const char* backend_name,
    const char* prompt_speech_path,
    bool fusion,
    run_result& result)
{
    set_env("COSYVOICE_NO_MMAP_ZEROCOPY", "1");
    set_env("COSYVOICE_LLM_WEIGHT_FUSION", nullptr);
    set_env("COSYVOICE_DIT_WEIGHT_FUSION", nullptr);
    fusion_log.clear();

    auto backend = ggml_backend_init_by_name(backend_name, nullptr);
    if (!backend)
        return false;

    cosyvoice_model_params_t params;
    cosyvoice_init_default_model_params(&params, sizeof(params));
    // Exercise only the DiT fusion; LLM fusion is covered by its own test.
    params.llm_weight_fusion = false;
    params.dit_weight_fusion = fusion;
    params.strict_seed_mode = true;
    params.seed = 42;
    params.diffusion_steps = 4;

    std::fprintf(stderr, "fusion=%d: loading model\n", fusion ? 1 : 0);
    auto ctx = cosyvoice_load_model_ext(model, &params, sizeof(params), backend, 4);
    if (!ctx)
        return false;
    std::unique_ptr<cosyvoice_context, decltype(&cosyvoice_free)> ctx_owner(ctx, cosyvoice_free);
    result.fusion_log = fusion_log;
    result.fused = !result.fusion_log.empty();

    capture_state capture{ &result };
    cosyvoice_set_sched_eval_callback(ctx, capture_projection, &capture);

    const auto prompt_speech = cosyvoice_prompt_speech_load_from_file(prompt_speech_path);
    if (!prompt_speech)
        return false;
    std::unique_ptr<cosyvoice_prompt_speech, decltype(&cosyvoice_prompt_speech_free)>
        prompt_speech_owner(prompt_speech, cosyvoice_prompt_speech_free);

    const auto prompt = cosyvoice_prompt_init_from_prompt_speech(ctx, prompt_speech);
    if (!prompt)
        return false;
    std::unique_ptr<cosyvoice_prompt, decltype(&cosyvoice_prompt_free)> prompt_owner(prompt, cosyvoice_prompt_free);

    const int tokens[] = { 2, 17, 42, 99, 128, 256, 512, 1024 };
    cosyvoice_generated_speech speech = {};
    if (!cosyvoice_token2wav(ctx, tokens, static_cast<uint32_t>(std::size(tokens)), 1.f, prompt, &speech))
        return false;

    result.samples.assign(speech.data, speech.data + speech.length);
    return true;
}

int tool_entry(int argc, char** argv)
{
    if (argc < 4 || argc > 5)
    {
        std::fprintf(stderr, "Usage: %s MODEL.gguf BACKEND PROMPT_SPEECH.gguf [qkv|qk_v|qv_k|q_kv]\n", argv[0]);
        return 2;
    }

    cosyvoice_init_runtime(nullptr, 0);
    ggml_log_get(&default_log_callback, &default_log_user_data);
    ggml_log_set(capture_log, nullptr);

    run_result separate;
    run_result fused;
    if (!run_token2wav(argv[1], argv[2], argv[3], false, separate)
        || !run_token2wav(argv[1], argv[2], argv[3], true, fused))
    {
        std::fprintf(stderr, "Failed to run token2wav.\n");
        return 2;
    }

    if (separate.fused || !fused.fused)
    {
        std::fprintf(stderr, "Fusion log mismatch: disabled=%d enabled=%d.\n",
            separate.fused ? 1 : 0, fused.fused ? 1 : 0);
        return 1;
    }

    if (argc == 5)
    {
        const std::string_view expected_layout = argv[4];
        constexpr std::string_view layouts[] = { "qkv", "qk_v", "qv_k", "q_kv" };
        if (std::find(std::begin(layouts), std::end(layouts), expected_layout) == std::end(layouts))
        {
            std::fprintf(stderr, "Unknown layout \"%.*s\".\n",
                static_cast<int>(expected_layout.size()), expected_layout.data());
            return 2;
        }

        for (const auto layout : layouts)
        {
            size_t count = 0;
            if (!parse_layout_count(fused.fusion_log, layout, count))
            {
                std::fprintf(stderr, "Fusion log does not report the %.*s layout: %s\n",
                    static_cast<int>(layout.size()), layout.data(), fused.fusion_log.c_str());
                return 1;
            }

            const bool expected = layout == expected_layout;
            if (expected ? count == 0 : count != 0)
            {
                std::fprintf(stderr, "Unexpected %.*s fusion count: %zu.\n",
                    static_cast<int>(layout.size()), layout.data(), count);
                return 1;
            }
        }
    }

    // Compare the packed projection against the separate ones. This is not
    // sensitive to the diffusion sampler and works on every backend.
    double projection_error = 0.0;
    {
        const size_t rows = static_cast<size_t>(separate.projection_rows);
        const size_t cols = static_cast<size_t>(separate.projection_cols);
        const size_t parts = rows && cols ? fused.qkv.size() / (rows * cols) : 0;
        std::fprintf(stderr, "block0 projection: rows=%zu cols=%zu parts=%zu separate=(q:%zu k:%zu v:%zu) fused=%zu\n",
            rows, cols, parts, separate.q.size(), separate.k.size(), separate.v.size(), fused.qkv.size());

        // The fused run keeps exactly the projections its layout leaves unpacked,
        // so which of q/k/v survived identifies the layout and the order of the
        // packed rows without trusting the command line.
        struct packed_part
        {
            const char* name;
            const std::vector<float>* source;
        };
        std::vector<packed_part> mapping{ { "q", &separate.q }, { "k", &separate.k }, { "v", &separate.v } };
        if (!fused.q.empty())
            mapping = { { "k", &separate.k }, { "v", &separate.v } };
        else if (!fused.k.empty())
            mapping = { { "q", &separate.q }, { "v", &separate.v } };
        else if (!fused.v.empty())
            mapping = { { "q", &separate.q }, { "k", &separate.k } };

        if (rows == 0 || cols == 0 || fused.qkv.empty())
        {
            std::fprintf(stderr, "Failed to capture the fused block-0 projection.\n");
            return 1;
        }
        if (parts != mapping.size() || fused.qkv.size() != mapping.size() * rows * cols)
        {
            std::fprintf(stderr, "Fused block holds %zu part(s), expected %zu.\n", parts, mapping.size());
            return 1;
        }

        for (size_t part = 0; part != mapping.size(); ++part)
        {
            const auto& expected = *mapping[part].source;
            if (expected.size() != rows * cols)
            {
                std::fprintf(stderr, "block0 %s: separate capture holds %zu elements, expected %zu.\n",
                    mapping[part].name, expected.size(), rows * cols);
                return 1;
            }

            double max_diff = 0.0;
            double max_value = 0.0;
            for (size_t c = 0; c != cols; ++c)
                for (size_t r = 0; r != rows; ++r)
                {
                    const auto e = static_cast<double>(expected[r + rows * c]);
                    const auto f = static_cast<double>(fused.qkv[(part * rows + r) + parts * rows * c]);
                    max_diff = std::max(max_diff, std::abs(e - f));
                    max_value = std::max(max_value, std::abs(e));
                }
            std::fprintf(stderr, "block0 %s: max_abs_diff=%g max_abs=%g\n", mapping[part].name, max_diff, max_value);
            projection_error = std::max(projection_error, max_diff);
        }
    }

    // The estimator output is the end of the DiT, so it covers every fused
    // projection plus the sampler. Backends other than CPU may pick a different
    // matrix-multiplication kernel when the output width changes, and the
    // resulting last-place differences grow by orders of magnitude across the
    // 22 blocks, so only their relative error is checked.
    double mel_error = 0.0;
    double mel_rel_error = 0.0;
    if (separate.mel.size() != fused.mel.size())
    {
        std::fprintf(stderr, "Failed to capture the estimator output: %zu vs %zu elements.\n",
            separate.mel.size(), fused.mel.size());
        return 1;
    }
    double mel_max_value = 0.0;
    for (size_t i = 0; i != separate.mel.size(); ++i)
    {
        const double a = separate.mel[i];
        const double b = fused.mel[i];
        mel_error = std::max(mel_error, std::abs(a - b));
        mel_max_value = std::max(mel_max_value, std::abs(a));
    }
    mel_rel_error = mel_max_value > 0.0 ? mel_error / mel_max_value : mel_error;
    std::fprintf(stderr, "estimator output: elements=%zu max_abs_diff=%g max_abs=%g rel=%g\n",
        separate.mel.size(), mel_error, mel_max_value, mel_rel_error);

    if (separate.samples.size() != fused.samples.size())
    {
        std::fprintf(stderr, "Waveform length mismatch: %zu vs %zu samples.\n",
            separate.samples.size(), fused.samples.size());
        return 1;
    }

    double max_abs_error = 0.0;
    double sum_sq = 0.0;
    for (size_t i = 0; i != separate.samples.size(); ++i)
    {
        const double a = separate.samples[i];
        const double b = fused.samples[i];
        if (!std::isfinite(a) || !std::isfinite(b))
        {
            std::fprintf(stderr, "Non-finite sample at index %zu.\n", i);
            return 1;
        }
        const auto diff = std::abs(a - b);
        max_abs_error = std::max(max_abs_error, diff);
        sum_sq += diff * diff;
    }
    const auto rms_error = std::sqrt(sum_sq / separate.samples.size());

    // The diffusion sampler and the vocoder amplify rounding differences by
    // several orders of magnitude, so the waveform is only expected to stay
    // bit-exact where the fused and split matmuls accumulate identically: on CPU,
    // and on any backend whose kernel choice does not depend on the output width
    // (which is detected here through an exact block-0 projection).
    const bool is_cpu = std::string_view(argv[2]).starts_with("CPU");
    const bool exact = is_cpu || projection_error == 0.0;
    const bool projection_ok = projection_error <= (is_cpu ? 0.0 : 1e-3);
    const bool mel_ok = exact ? mel_error <= 1e-5 : mel_rel_error <= 5e-2;
    const bool waveform_ok = exact ? max_abs_error <= 1e-5 : true;
    if (!projection_ok)
        std::fprintf(stderr, "Block-0 projection mismatch: %g\n", projection_error);
    if (!mel_ok)
        std::fprintf(stderr, "Estimator output mismatch: abs=%g rel=%g\n", mel_error, mel_rel_error);
    if (!waveform_ok)
        std::fprintf(stderr, "Waveform mismatch: max_abs_error=%g\n", max_abs_error);

    std::printf("samples=%zu max_abs_error=%.9g rms_error=%.9g projection_error=%.9g mel_error=%.9g mel_rel_error=%.9g\n",
        fused.samples.size(), max_abs_error, rms_error, projection_error, mel_error, mel_rel_error);
    return projection_ok && mel_ok && waveform_ok ? 0 : 1;
}
