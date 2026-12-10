// Model-backed regression for the scheduler reservation model parameter.
//
// The test loads the model with different sched_reserve_frames values and
// COSYVOICE_SCHED_RESERVE combinations, then checks the effective value
// reported by cosyvoice_get_model_params():
//   - an unknown params_size is rejected before the weights are loaded;
//   - COSYVOICE_SCHED_RESERVE_AUTO derives a positive frame count;
//   - a small N > 0 is used as-is;
//   - an N above the derived maximum is clamped below N;
//   - a valid environment variable overrides the model parameter;
//   - an invalid environment variable is ignored and the model parameter wins;
//   - 0 with no environment variable disables the reservation.
//
// The model is loaded once per case (six load attempts in total, one of which
// is rejected before the weights are loaded), so n_max_seq is kept small to
// bound the reservation buffers.
//
// Usage (positional; leave trailing arguments out to take defaults):
//   test-sched-reserve [model.gguf] [backend] [threads]
//
//   model     GGUF model to load.             default: CosyVoice3-2512_F32.gguf
//   backend   Backend name (CPU/CUDA0/MTL0).  default: CPU
//   threads   CPU threads.                    default: 8
#include "cosyvoice.h"
#include "cosyvoice-lowlevel.h"
#include "common.h"
#include "tool_common.h"
#include <ggml-backend.h>

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <system_error>

namespace
{
struct options
{
    const char* model = "CosyVoice3-2512_F32.gguf";
    const char* device = "CPU";
    uint32_t threads = 8;
};

template <typename T>
bool parse(const char* s, T& out)
{
    if (!s || !*s) return false;
    const char* end = s + std::strlen(s);
    const auto [ptr, ec] = std::from_chars(s, end, out);
    return ec == std::errc{} && ptr == end;
}

void clear_sched_env()
{
#ifdef _WIN32
    _putenv_s("COSYVOICE_SCHED_RESERVE", "");
#else
    unsetenv("COSYVOICE_SCHED_RESERVE");
#endif
}

void set_sched_env(const char* value)
{
#ifdef _WIN32
    _putenv_s("COSYVOICE_SCHED_RESERVE", value);
#else
    setenv("COSYVOICE_SCHED_RESERVE", value, 1);
#endif
}

cosyvoice_model_params_t reservation_params(uint32_t requested)
{
    cosyvoice_model_params_t params = {};
    cosyvoice_init_default_model_params(&params, sizeof(params));
    params.n_max_seq = 64;
    params.n_batch = 16;
    params.inference_buffer_policy = COSYVOICE_INFERENCE_BUFFER_POLICY_DEDICATED;
    params.sched_reserve_frames = requested;
    return params;
}

// Load the model once and return the effective sched_reserve_frames.
// Returns false on an unexpected load failure; `backend_unavailable` reports a
// missing backend separately so the caller can skip the test.
bool load_reservation(
    const options& opt,
    uint32_t requested,
    const char* env,
    uint32_t* effective,
    bool& backend_unavailable)
{
    backend_unavailable = false;
    if (env)
        set_sched_env(env);
    else
        clear_sched_env();

    cosyvoice_model_params_t params = reservation_params(requested);
    ggml_backend_t backend = ggml_backend_init_by_name(opt.device, nullptr);
    if (!backend)
    {
        backend_unavailable = true;
        return false;
    }

    const cosyvoice_context_t ctx =
        cosyvoice_load_model_ext(opt.model, &params, sizeof(params), backend, opt.threads);
    if (!ctx)
        return false;

    cosyvoice_model_params_t actual = {};
    const bool ok = cosyvoice_get_model_params(ctx, &actual, sizeof(actual));
    cosyvoice_free(ctx);
    if (!ok)
        return false;

    *effective = actual.sched_reserve_frames;
    return true;
}

enum class check
{
    exact,
    positive,
    clamped,
};

int run_case(
    const options& opt,
    const char* name,
    uint32_t requested,
    const char* env,
    check kind,
    uint32_t expected,
    bool& ok)
{
    uint32_t effective = 0;
    bool backend_unavailable = false;
    if (!load_reservation(opt, requested, env, &effective, backend_unavailable))
    {
        if (backend_unavailable)
        {
            std::fprintf(stderr, "%s: backend %s unavailable\n", name, opt.device);
            return 2;
        }
        std::printf("%s: FAIL failed to load %s\n", name, opt.model);
        ok = false;
        return 1;
    }

    bool pass = false;
    switch (kind)
    {
    case check::exact:
        pass = effective == expected;
        std::printf("%s: %s (sched_reserve_frames=%u, expected %u)\n",
            name, pass ? "PASS" : "FAIL", effective, expected);
        break;
    case check::positive:
        pass = effective > 0;
        std::printf("%s: %s (sched_reserve_frames=%u, expected >0)\n",
            name, pass ? "PASS" : "FAIL", effective);
        break;
    case check::clamped:
        pass = effective > 0 && effective < expected;
        std::printf("%s: %s (sched_reserve_frames=%u, expected 0 < n < %u)\n",
            name, pass ? "PASS" : "FAIL", effective, expected);
        break;
    }
    if (!pass)
        ok = false;
    return pass ? 0 : 1;
}
}

int tool_entry(int argc, char** argv)
{
    options opt;
    if (argc > 1 && *argv[1]) opt.model = argv[1];
    if (argc > 2 && *argv[2]) opt.device = argv[2];
    if (argc > 3 && *argv[3] && !parse(argv[3], opt.threads))
    {
        std::fprintf(stderr, "invalid thread count: %s\n", argv[3]);
        return 2;
    }

    if (!open_ifstream_utf8(opt.model))
    {
        std::fprintf(stderr, "cannot open model: %s\n", opt.model);
        return 2;
    }

    cosyvoice_init_runtime(nullptr, 0);

    // An unknown params_size must be rejected before the weights are loaded.
    {
        clear_sched_env();
        cosyvoice_model_params_t params = reservation_params(0);
        ggml_backend_t backend = ggml_backend_init_by_name(opt.device, nullptr);
        if (!backend)
        {
            std::fprintf(stderr, "params-size: backend %s unavailable\n", opt.device);
            return 2;
        }
        const cosyvoice_context_t rejected = cosyvoice_load_model_ext(
            opt.model, &params, sizeof(params) - 1, backend, opt.threads);
        if (rejected)
        {
            std::printf("params-size: FAIL expected rejection\n");
            cosyvoice_free(rejected);
            return 1;
        }
        std::printf("params-size: PASS\n");
    }

    bool ok = true;
    int rc = run_case(opt, "auto", COSYVOICE_SCHED_RESERVE_AUTO, nullptr, check::positive, 0, ok);
    if (rc == 2) return 2;
    rc = run_case(opt, "fixed", 16, nullptr, check::exact, 16, ok);
    if (rc == 2) return 2;
    rc = run_case(opt, "clamped", 100000, nullptr, check::clamped, 100000, ok);
    if (rc == 2) return 2;
    rc = run_case(opt, "env-wins", 16, "32", check::exact, 32, ok);
    if (rc == 2) return 2;
    rc = run_case(opt, "invalid-env", 16, "abc", check::exact, 16, ok);
    if (rc == 2) return 2;
    rc = run_case(opt, "disabled", 0, nullptr, check::exact, 0, ok);
    if (rc == 2) return 2;

    clear_sched_env();
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
