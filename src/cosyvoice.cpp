#include "cosyvoice-internal.h"
#include "cosyvoice-tokenizer.h"
#include "cosyvoice-model.h"
#include "cosyvoice-loader.h"
#include "common.h"

#include <ggml-backend.h>
#include "ggml-version.h"
#include "cosyvoice-build-info.h"

#ifndef COSYVOICE_BUILD_CONFIG
    #define COSYVOICE_BUILD_CONFIG "unknown"
#endif

#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <format>
#include <mutex>
#include <string_view>
#include <system_error>
#include <thread>

static_assert(COSYVOICE_TARGET_VERSION == COSYVOICE_VERSION,
    "COSYVOICE_TARGET_VERSION must match the version in include/cosyvoice.h");

uint32_t cosyvoice_generate_random_seed()
{
    std::random_device rd;
    uint32_t seed;
    if (rd.entropy() == 0)
        seed = static_cast<uint32_t>(std::chrono::system_clock::now().time_since_epoch().count());
    else
        seed = rd();

    std::mt19937 gen(seed);
    std::uniform_int_distribution<uint32_t> dist(0, UINT32_MAX);
    gen.seed(dist(gen) ^ gen() ^ seed);
    return dist(gen);
}

uint32_t cosyvoice_get_version()
{
    return COSYVOICE_VERSION;
}

const char* cosyvoice_get_version_string()
{
    return EXPAND_AND_STRINGIFY(COSYVOICE_VERSION_MAJOR) "."
           EXPAND_AND_STRINGIFY(COSYVOICE_VERSION_MINOR) "."
           EXPAND_AND_STRINGIFY(COSYVOICE_VERSION_PATCH);
}

uint32_t cosyvoice_get_target_version()
{
    return COSYVOICE_TARGET_VERSION;
}

const char* cosyvoice_get_build_commit()
{
    return COSYVOICE_BUILD_COMMIT;
}

const char* cosyvoice_get_build_platform()
{
    return COSYVOICE_BUILD_PLATFORM;
}

const char* cosyvoice_get_build_compiler()
{
    return COSYVOICE_BUILD_COMPILER;
}

const char* cosyvoice_get_build_config()
{
    return COSYVOICE_BUILD_CONFIG;
}

use_count_guard::use_count_guard(cosyvoice_model* model) : worker(model->worker)
{
    worker->use_count.fetch_add(1, std::memory_order_relaxed);
}

use_count_guard::use_count_guard(cosyvoice_context* ctx)
{
    auto* model = dynamic_cast<cosyvoice_model*>(ctx);
    worker = model->worker;
    if(worker->use_count.load(std::memory_order_acquire) != 0)
    {
        std::unique_lock<std::mutex> lock(worker->cv_mutex);
        worker->cv.wait(lock, [this]() {
            return worker->use_count.load(std::memory_order_acquire) == 0;
        });
    }
    worker->use_count.fetch_add(1, std::memory_order_relaxed);
}

use_count_guard::~use_count_guard()
{
    if (worker->use_count.fetch_sub(1, std::memory_order_release) == 1)
        worker->cv.notify_all();
}

#ifdef _WIN32
    #define NOMINMAX
    #include <Windows.h>

static void debug_output(const char* text)
{
    bool has_utf8 = false;
    int cbMultiByte = 0;
    for (auto p = text; *p; ++p)
    {
        if (static_cast<uint8_t>(*p) >= uint8_t(0x80))
            has_utf8 = true;
        ++cbMultiByte;
    }
    if (has_utf8)
    {
        const int cchWideChar = MultiByteToWideChar(CP_UTF8, 0, text, cbMultiByte, nullptr, 0);
        if (cchWideChar > 0)
        {
            wstring output(static_cast<size_t>(cchWideChar), L'\0');
            if (MultiByteToWideChar(CP_UTF8, 0, text, cbMultiByte, output.data(), cchWideChar) == cchWideChar)
            {
                OutputDebugStringW(output.c_str());
                return;
            }
        }
    }
    OutputDebugStringA(text);
}
#else
static inline void debug_output(const char*) {}
#endif

struct cosyvoice_internal_context : cosyvoice_context
{
    virtual ~cosyvoice_internal_context() = default;
};

struct cosyvoice_context_3 : cosyvoice_internal_context, cosyvoice_tokenizer, cosyvoice_model_3
{
    cosyvoice_context_3(const cosyvoice_model_params_t& params, ggml_backend_t backend) :
        cosyvoice_model_3(backend, params) {}
};

namespace
{
    constexpr std::size_t kRuntimeParamsSizes[] = {
        sizeof(cosyvoice_runtime_params_t)
    };

    bool known_runtime_params_size(std::size_t size)
    {
        for (const auto known : kRuntimeParamsSizes)
            if (size == known)
                return true;
        return false;
    }

    constexpr std::size_t kModelParamsSizes[] = { sizeof(cosyvoice_model_params_t) };

    bool known_model_params_size(std::size_t size)
    {
        for (const auto known : kModelParamsSizes)
            if (size == known)
                return true;
        return false;
    }

    bool parse_ggml_version_major(const char* version, uint32_t& major)
    {
        if (!version)
            return false;

        std::string_view view(version);
        if (!view.empty() && (view.front() == 'v' || view.front() == 'V'))
            view.remove_prefix(1);

        uint32_t parsed = 0;
        const auto* first = view.data();
        const auto* last = view.data() + view.size();
        const auto [ptr, ec] = std::from_chars(first, last, parsed);
        if (ec != std::errc{} || ptr == first)
            return false;

        major = parsed;
        return true;
    }

    std::mutex g_runtime_init_mutex;
    std::atomic<bool> g_runtime_initialized{false};
}

bool cosyvoice_init_default_model_params(cosyvoice_model_params_t* params, size_t params_size)
{
    if (!params)
        return false;

    if (!known_model_params_size(params_size))
    {
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_WARN, std::format(
            "ignoring cosyvoice_init_default_model_params: unknown params struct size {}.\n",
            params_size).c_str());
        return false;
    }

    cosyvoice_model_params_t defaults = {};
    defaults.strict_seed_mode = true;
    defaults.llm_use_flash_attn = true;
    defaults.flow_use_flash_attn = true;
    defaults.llm_kv_cache_type = COSYVOICE_KV_CACHE_TYPE_Q8_0;
    defaults.llm_allow_kv_cache_fallback = true;
    defaults.llm_weight_fusion = true;
    defaults.dit_weight_fusion = true;
    defaults.inference_buffer_policy = COSYVOICE_INFERENCE_BUFFER_POLICY_DEDICATED;
    defaults.n_batch = 256;
    defaults.n_max_seq = COSYVOICE_DEFAULT_LLM_MAX_SEQ_LEN;
    defaults.seed = cosyvoice_generate_random_seed();
    defaults.builtin_sampler_rng_policy = COSYVOICE_BUILTIN_SAMPLER_RNG_POLICY_RESET_PER_SESSION;
    defaults.sampler = nullptr;
    defaults.sampler_ctx = nullptr;
    defaults.n_workers = 1;
    defaults.dit_kv_cache_type = COSYVOICE_MAKE_SEPARATE_KV_CACHE(
        COSYVOICE_KV_CACHE_TYPE_Q8_0, COSYVOICE_KV_CACHE_TYPE_Q4_0, COSYVOICE_KV_CACHE_TYPE_Q8_0);
    defaults.dit_allow_kv_cache_fallback = true;
    defaults.dit_kv_fixed_slots = 0;
    defaults.dit_kv_offloadable_slots = 0;
    defaults.dit_kv_cache_length = 0;
    defaults.diffusion_steps = 0;
    defaults.dit_kv_actual_fixed_slots = 0;
    defaults.dit_kv_actual_offloadable_slots = 0;
    defaults.sched_reserve_frames = 0;

    std::memcpy(params, &defaults, params_size);
    return true;
}

bool cosyvoice_init_runtime(const cosyvoice_runtime_params_t* params, size_t params_size)
{
    std::lock_guard lock(g_runtime_init_mutex);

    ggml_log_set(cosyvoice_log_callback_default, nullptr);

    if (params && !known_runtime_params_size(params_size))
    {
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_WARN, std::format(
            "memory pool: ignoring cosyvoice_init_runtime: unknown params struct size {}.\n",
            params_size).c_str());
        return false;
    }

    if (g_runtime_initialized.load(std::memory_order_acquire))
    {
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_WARN, "memory pool: runtime is already initialized.\n");
        return false;
    }

#ifdef GGML_VERSION_MAJOR
    constexpr uint32_t compiled_ggml_major = GGML_VERSION_MAJOR;
#else
    uint32_t compiled_ggml_major = 0;
    if (!parse_ggml_version_major(GGML_VERSION, compiled_ggml_major))
    {
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_WARN, std::format(
            "ggml: ignoring cosyvoice_init_runtime: cannot parse compiled GGML_VERSION \"{}\"\n",
            GGML_VERSION).c_str());
        return false;
    }
#endif

    uint32_t runtime_ggml_major = 0;
    const char* runtime_ggml_version = ggml_version();
    if (!parse_ggml_version_major(runtime_ggml_version, runtime_ggml_major)
        || compiled_ggml_major != runtime_ggml_major)
    {
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_WARN, std::format(
            "ggml: ignoring cosyvoice_init_runtime: version mismatch (compiled major {}, runtime major {}, compiled \"{}\", runtime \"{}\")\n",
            compiled_ggml_major, runtime_ggml_major,
            GGML_VERSION, runtime_ggml_version ? runtime_ggml_version : "<null>").c_str());
        return false;
    }

    const char* backend_path = nullptr;
    size_t requested_bytes = 0;
    if (params)
    {
        requested_bytes = params->memory_pool_bytes;
        if (params_size >= offsetof(cosyvoice_runtime_params_t, backend_path) + sizeof(params->backend_path))
            backend_path = params->backend_path;
    }

    g_runtime_initialized.store(true, std::memory_order_release);

    if (backend_path != COSYVOICE_BACKEND_PATH_SKIP)
        ggml_backend_load_all_from_path(backend_path);
    ggml_time_init();

    ggml_init_params init_params{};
    ggml_context* ctx = ggml_init(init_params);
    ggml_free(ctx);

    return cosyvoice_memory_pool_configure(requested_bytes);
}

bool cosyvoice_runtime_is_initialized()
{
    return g_runtime_initialized.load(std::memory_order_acquire);
}

void cosyvoice_log_callback_default(ggml_log_level level, const char* text, void* user_data)
{
    (void)user_data;
#ifdef _DEBUG
    constexpr bool verbose = true;
#else
    static const bool verbose = get_env_var("COSYVOICE_LOG_VERBOSE").has_value()
        || get_env_var("COSYVOICE_STAGE_TIMING").has_value();
#endif

#ifdef _WIN32
    UINT uCodePage = GetConsoleOutputCP();
    if (uCodePage != CP_UTF8)
        SetConsoleOutputCP(CP_UTF8);
#endif
    switch (level)
    {
    case GGML_LOG_LEVEL_NONE:
    case GGML_LOG_LEVEL_INFO:
    case GGML_LOG_LEVEL_DEBUG:
        if (verbose)
        {
            fputs(text, stdout);
            fflush(stdout);
        }
        if (level == GGML_LOG_LEVEL_DEBUG)
            debug_output(text);
        break;
    case GGML_LOG_LEVEL_WARN:
        fprintf(stdout, "\033[93m%s\033[0m", text);
        debug_output(text);
        fflush(stdout);
        break;
    case GGML_LOG_LEVEL_ERROR:
        fprintf(stderr, "\033[31m%s\033[0m", text);
        debug_output(text);
        fflush(stderr);
    }

#ifdef _WIN32
    if (uCodePage != CP_UTF8)
        SetConsoleOutputCP(uCodePage);
#endif
}

static bool host_zero_copy_eligible(ggml_backend_t backend)
{
    if (const auto env = get_env_var("COSYVOICE_NO_MMAP_ZEROCOPY"); env && !env->empty() && *env != "0")
        return false;

    auto* dev = ggml_backend_get_device(backend);
    if (!dev) return false;

    ggml_backend_dev_props props = {};
    ggml_backend_dev_get_props(dev, &props);
    return props.type == GGML_BACKEND_DEVICE_TYPE_CPU && props.caps.buffer_from_host_ptr;
}

// Resolve the backend-aligned view of a host buffer that backs the weights in place.
// The base must be aligned for `ggml_backend_dev_buffer_from_host_ptr()`, and every
// parsed tensor must fall inside the buffer. The caller buffer is otherwise left as-is.
static bool host_alias_view(
    const void* data,
    size_t size,
    const gguf_parser& parser,
    size_t alignment,
    const void** out_alias,
    size_t* out_size)
{
    if (!data || size == 0 || alignment == 0)
        return false;

    const auto address = reinterpret_cast<uintptr_t>(data);
    const size_t pad = (alignment - address % alignment) % alignment;
    if (pad >= size)
        return false;

    const auto* base = static_cast<const char*>(data);
    const auto* alias = base + pad;
    const auto* end = base + size;
    for (const auto& tensor : parser.info)
    {
        const auto* tensor_data = static_cast<const char*>(tensor.t.data);
        if (tensor_data < alias || tensor_data > end)
            return false;
        if (tensor.nbytes > static_cast<size_t>(end - tensor_data))
            return false;
    }

    *out_alias = alias;
    *out_size = size - pad;
    return true;
}

static cosyvoice_context_t cosyvoice_load_impl(
    const void* data,
    size_t size,
    const cosyvoice_model_params_t& params,
    ggml_backend_t backend,
    uint32_t n_threads,
    file_mmap* mmap_owner,
    bool zero_copy)
{
    gguf_parser parser;
    gguf_loader loader(parser, data, size);
    if (!loader)
    {
        // A caller-supplied backend is consumed even when loading fails.
        ggml_backend_free(backend);
        return nullptr;
    }

    ggml_backend_ptr backend_guard(backend ? backend : ggml_backend_init_best());
    if (!backend_guard)
        return nullptr;

    cosyvoice_context_3* ctx = nullptr;
    try
    {
        ctx = new cosyvoice_context_3(params, backend_guard.get());
        backend_guard.release();
        if (host_zero_copy_eligible(ctx->worker->backend.get()))
        {
            const void* host_data = nullptr;
            size_t host_size = 0;
            if (mmap_owner)
            {
                ctx->shared->mmap = std::move(*mmap_owner);
                host_data = ctx->shared->mmap.data();
                host_size = ctx->shared->mmap.size();
            }
            else if (zero_copy)
            {
                host_data = data;
                host_size = size;
            }

            if (host_data)
            {
                const size_t alignment = ggml_backend_buft_get_alignment(
                    ggml_backend_get_default_buffer_type(ctx->worker->backend.get()));

                const void* alias = nullptr;
                size_t alias_size = 0;
                if (host_alias_view(host_data, host_size, parser, alignment, &alias, &alias_size))
                {
                    ctx->shared->host_alias = alias;
                    ctx->shared->host_alias_size = alias_size;
                    cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_INFO, format_pooled(
                        "weights: using {} bytes in place from host memory\n", alias_size).c_str());
                }
                else
                {
                    cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_WARN,
                        "weights: the host buffer cannot be used in place; copying the weights instead.\n");
                }
            }
        }

        ctx->cosyvoice_model_3::load(loader);
        ctx->cosyvoice_tokenizer::load(loader);

        auto ggml_backend_set_n_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(ggml_backend_get_device(ctx->worker->cpu_backend.get())), "ggml_backend_set_n_threads"));
        if (n_threads == 0)
            n_threads = std::max<uint32_t>(1, std::thread::hardware_concurrency() / params.n_workers);
        if (n_threads != 0)
            ggml_backend_set_n_threads(ctx->worker->cpu_backend.get(), n_threads);
    }
    catch (const std::exception& e)
    {
        // Loading can fail on allocation limits or bad metadata. Report it and
        // return nullptr instead of letting the exception cross the C API.
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_ERROR,
            std::format("failed to load model: {}\n", e.what()).c_str());
        delete ctx;
        return nullptr;
    }

    return ctx;
}

static bool resolve_model_params(
    const cosyvoice_model_params_t* params,
    size_t params_size,
    cosyvoice_model_params_t* resolved)
{
    if (!cosyvoice_init_default_model_params(resolved, sizeof(*resolved)))
        return false;

    if (!params)
        return true;

    if (!known_model_params_size(params_size))
    {
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_WARN, std::format(
            "ignoring model parameters: unknown params struct size {}.\n",
            params_size).c_str());
        return false;
    }

    std::memcpy(resolved, params, params_size);
    return true;
}

static bool check_runtime_initialized_for_model_load(ggml_backend_t backend)
{
    if (cosyvoice_runtime_is_initialized())
        return true;

    cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_ERROR,
        "cosyvoice: runtime is not initialized; call cosyvoice_init_runtime() before loading a model.\n");
    ggml_backend_free(backend);
    return false;
}

static cosyvoice_context_t cosyvoice_load_model_impl(
    const void* data,
    size_t size,
    const cosyvoice_model_params_t* params,
    size_t params_size,
    ggml_backend_t backend,
    uint32_t n_threads,
    file_mmap* mmap_owner,
    bool zero_copy)
{
    cosyvoice_model_params_t resolved;
    if (!resolve_model_params(params, params_size, &resolved))
    {
        ggml_backend_free(backend);
        return nullptr;
    }

    return cosyvoice_load_impl(data, size, resolved, backend, n_threads, mmap_owner, zero_copy);
}

cosyvoice_context_t cosyvoice_load_model_ext(
    const char* filename,
    const cosyvoice_model_params_t* params,
    size_t params_size,
    ggml_backend_t backend,
    uint32_t n_threads)
{
    if (!check_runtime_initialized_for_model_load(backend))
        return nullptr;

    file_mmap mmap(filename);
    if (!mmap)
    {
        ggml_backend_free(backend);
        return nullptr;
    }
    return cosyvoice_load_model_impl(mmap.data(), mmap.size(), params, params_size, backend, n_threads, &mmap, false);
}

cosyvoice_context_t cosyvoice_load_model_from_memory(
    const void* data,
    size_t size,
    bool zero_copy,
    const cosyvoice_model_params_t* params,
    size_t params_size,
    ggml_backend_t backend,
    uint32_t n_threads)
{
    if (!check_runtime_initialized_for_model_load(backend))
        return nullptr;

    return cosyvoice_load_model_impl(data, size, params, params_size, backend, n_threads, nullptr, zero_copy);
}

cosyvoice_context_t cosyvoice_load_model_with_params(
    const char* filename,
    const cosyvoice_model_params_t* params,
    size_t params_size)
{
    return cosyvoice_load_model_ext(filename, params, params_size, nullptr, 0);
}

cosyvoice_context_t cosyvoice_load_model(const char* filename)
{
    cosyvoice_model_params_t params;
    if (!cosyvoice_init_default_model_params(&params, sizeof(params)))
        return nullptr;
    return cosyvoice_load_model_with_params(filename, &params, sizeof(params));
}

cosyvoice_context_t cosyvoice_duplicate_context(cosyvoice_context_t ctx)
{
    if (auto cv3_ctx = dynamic_cast<cosyvoice_context_3*>(ctx); cv3_ctx)
    {
        try
        {
            return new cosyvoice_context_3(*cv3_ctx);
        }
        catch (const std::exception& e)
        {
            cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_ERROR,
                std::format("failed to duplicate context: {}\n", e.what()).c_str());
        }
    }
    return nullptr;
}

void cosyvoice_free(cosyvoice_context_t ctx)
{
    delete static_cast<cosyvoice_internal_context*>(ctx);
}

cosyvoice_tokenizer_context_t cosyvoice_tokenizer_load_from_file(const char* filename)
{
    file_mmap mmap(filename);
    if (!mmap)
        return nullptr;

    gguf_parser parser;
    if (!parser.parse(
        static_cast<const uint8_t*>(mmap.data()), mmap.size(), nullptr))
        return nullptr;

    gguf_metadata_loader loader(&parser);
    cosyvoice_tokenizer* ctx = nullptr;
    try
    {
        ctx = new cosyvoice_tokenizer();
        ctx->load(loader);
    }
    catch (const std::exception& e)
    {
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_ERROR,
            std::format("failed to load tokenizer: {}\n", e.what()).c_str());
        delete ctx;
        return nullptr;
    }
    return ctx;
}

cosyvoice_tokenizer_context_t cosyvoice_tokenizer_load(const void* data, size_t size)
{
    gguf_parser parser;
    if (!parser.parse(
        static_cast<const uint8_t*>(data), size, nullptr))
        return nullptr;

    gguf_metadata_loader loader(&parser);
    cosyvoice_tokenizer* ctx = nullptr;
    try
    {
        ctx = new cosyvoice_tokenizer();
        ctx->load(loader);
    }
    catch (const std::exception& e)
    {
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_ERROR,
            std::format("failed to load tokenizer: {}\n", e.what()).c_str());
        delete ctx;
        return nullptr;
    }
    return ctx;
}

bool cosyvoice_llm_prefill(
    cosyvoice_context_t ctx,
    ggml_type type,
    const void* data,
    uint32_t n_tokens
)
{
    return ctx->llm_prefill(type, data, n_tokens);
}

bool cosyvoice_llm_decode(cosyvoice_context_t ctx, ggml_type type, const void* data)
{
    return ctx->llm_decode(type, data);
}

bool cosyvoice_llm_prefill_logits(
    cosyvoice_context_t ctx,
    ggml_type type,
    const void* data,
    uint32_t n_tokens
)
{
    return ctx->llm_prefill_logits(type, data, n_tokens);
}

void cosyvoice_llm_prepare_probs(cosyvoice_context_t ctx, bool allow_stop_tokens)
{
    ctx->llm_prepare_probs(allow_stop_tokens);
}

uint32_t cosyvoice_llm_get_kv_cache_len(cosyvoice_context_t ctx)
{
    return ctx->llm_get_kv_cache_len();
}

bool cosyvoice_llm_set_kv_cache_len(cosyvoice_context_t ctx, uint32_t len)
{
    return ctx->llm_set_kv_cache_len(len);
}

void cosyvoice_llm_offload_kv_cache(cosyvoice_context_t ctx)
{
    ctx->llm_offload_kv_cache();
}

void cosyvoice_llm_load_kv_cache(cosyvoice_context_t ctx)
{
    ctx->llm_load_kv_cache();
}

int cosyvoice_llm_sample_token(cosyvoice_context_t ctx)
{
    return ctx->llm_sample_token();
}

bool cosyvoice_llm_is_stop_token(cosyvoice_context_t ctx, int token_id)
{
    return ctx->llm_is_stop_token(token_id);
}

void cosyvoice_llm_accept_token(cosyvoice_context_t ctx, int token_id)
{
    ctx->llm_accept_token(token_id);
}

void cosyvoice_llm_clear_accepted_tokens(cosyvoice_context_t ctx)
{
    ctx->llm_clear_accepted_tokens();
}

uint32_t cosyvoice_llm_get_n_accepted_tokens(cosyvoice_context_t ctx)
{
    return ctx->llm_get_n_accepted_tokens();
}

const int* cosyvoice_llm_get_accepted_tokens(cosyvoice_context_t ctx)
{
    return ctx->llm_get_accepted_tokens();
}

uint32_t cosyvoice_llm_get_n_emitted_tokens(cosyvoice_context_t ctx)
{
    return ctx->llm_get_n_emitted_tokens();
}

const int* cosyvoice_llm_get_emitted_tokens(cosyvoice_context_t ctx)
{
    return ctx->llm_get_emitted_tokens();
}

bool cosyvoice_llm_job(cosyvoice_context_t ctx, const int* text, uint32_t text_len, cosyvoice_prompt_t prompt)
{
    return ctx->llm_job(text, text_len, prompt);
}

bool cosyvoice_llm_job_ext(cosyvoice_context_t ctx, const int* text, uint32_t text_len, cosyvoice_prompt_t prompt, uint32_t max_new_tokens, bool* final)
{
    return ctx->llm_job_ext(text, text_len, prompt, max_new_tokens, final);
}

bool cosyvoice_token2wav(cosyvoice_context_t ctx, const int* token_ids, uint32_t n_tokens, float speed, cosyvoice_prompt_t prompt, cosyvoice_generated_speech_ptr generated_speech)
{
    return ctx->token2wav(token_ids, n_tokens, speed, prompt, generated_speech);
}

bool cosyvoice_token2wav_ext(cosyvoice_context_t ctx, const int* token_ids, uint32_t n_tokens, float speed, cosyvoice_prompt_t prompt, bool streaming, bool finalize, cosyvoice_generated_speech_ptr result)
{
    return ctx->token2wav_ext(token_ids, n_tokens, speed, prompt, streaming, finalize, result);
}

static bool check_length(cosyvoice_prompt_t prompt, uint32_t text_len, uint32_t n_max_seq)
{
    // Defensive guard: bail out before llm_prefill / llm_decode would refuse the request because
    // the prefill layout exceeds n_max_seq. Without this, llm_job throws and emits an error log
    // for every doomed call; rejecting up-front lets the caller know the input is too long.
    //
    // The guard only looks at the predicted *fresh* prefill length, not the current KV-cache
    // length. llm_job internally truncates the cache back to either SOS or SOS+prompt_text
    // before re-prefilling, so a large residual cache from a previous call (e.g. when callers
    // synthesize chunked text via tts_job) is not a real budget consumer.
    const uint32_t prompt_text_len = static_cast<uint32_t>(prompt->prompt_text.size());
    const uint32_t prompt_speech_len = prompt->llm_prompt_speech_tokens.second;
    // Worst-case prefill: SOS(1) + prompt_text + text + (task_token(1) + prompt_speech_tokens) when present.
    uint64_t prefill_len = 1ull + prompt_text_len + text_len;
    if (prompt_speech_len != 0)
        prefill_len += 1ull + prompt_speech_len;
    if (prefill_len + 1 > n_max_seq)
        return false;
    return true;
}

bool cosyvoice_tts(cosyvoice_context_t ctx, const int* text, uint32_t text_len, float speed, cosyvoice_prompt_t prompt, cosyvoice_generated_speech_ptr result)
{
    use_count_guard guard(ctx);

    {
        cosyvoice_model_params_t params;
        ctx->get_model_params(&params);
        if (!check_length(prompt, text_len, params.n_max_seq))
        {
            result->data = nullptr;
            result->length = 0;
            return false;
        }
    }

    if (!ctx->invoke_stage_callback(COSYVOICE_STAGE_LLM_BEGIN, 0))
    {
        result->data = nullptr;
        result->length = 0;
        return false;
    }

    if (ctx->llm_job(text, text_len, prompt))
    {
        if (!ctx->invoke_stage_callback(COSYVOICE_STAGE_LLM_END, static_cast<int32_t>(ctx->llm_get_n_emitted_tokens())))
        {
            result->data = nullptr;
            result->length = 0;
            return false;
        }

        if (!ctx->invoke_stage_callback(COSYVOICE_STAGE_TOKEN2WAV_BEGIN, 0))
        {
            result->data = nullptr;
            result->length = 0;
            return false;
        }

        if (ctx->token2wav(ctx->llm_get_emitted_tokens(), ctx->llm_get_n_emitted_tokens(), speed, prompt, result))
        {
            if (!ctx->invoke_stage_callback(COSYVOICE_STAGE_TOKEN2WAV_END, 0))
            {
                result->data = nullptr;
                result->length = 0;
                return false;
            }

            // Check if stop was requested during token2wav
            if (ctx->is_stop_requested())
            {
                result->data = nullptr;
                result->length = 0;
                return false;
            }
            return true;
        }
    }
    result->data = nullptr;
    result->length = 0;
    return false;
}

bool cosyvoice_tts_stream(cosyvoice_context_t ctx, const int* text, uint32_t text_len, float speed, cosyvoice_prompt_t prompt, cosyvoice_tts_audio_callback_t callback, void* user_data)
{
    {
        cosyvoice_model_params_t params;
        ctx->get_model_params(&params);
        if (!check_length(prompt, text_len, params.n_max_seq))
            return false;
    }

    {
        use_count_guard guard(ctx);

        ctx->llm_clear_accepted_tokens();
        uint32_t n_tokens = 0;
        bool final = false;
        bool first_chunk = true;
        uint32_t emitted_total = 0;
        do
        {
            const auto chunk_tokens = ctx->get_chunk_tokens() + (first_chunk ? ctx->get_pre_lookahead_len() : 0);
            first_chunk = false;

            if (ctx->is_stop_requested())
                return false;

            if (!final)
            {
                if (!ctx->invoke_stage_callback(COSYVOICE_STAGE_LLM_BEGIN, 0))
                    goto cleanup;
                if (!ctx->llm_job_ext(text, text_len, prompt, chunk_tokens + 1, &final))
                    goto cleanup;
                if (!ctx->invoke_stage_callback(COSYVOICE_STAGE_LLM_END, static_cast<int32_t>(ctx->llm_get_n_emitted_tokens())))
                    goto cleanup;
            }

            // Chunk accounting is on the vocoder-emitted count so the loop
            // survives an LLM chunk that produces mostly filtered silence:
            // `llm_job_ext` returns `final=false` on a chunk budget and grows
            // `emitted_total` by at least the tokens that pass the filter, so
            // we always have something new to render before we can exit.
            emitted_total = ctx->llm_get_n_emitted_tokens();
            n_tokens = std::min(n_tokens + chunk_tokens, emitted_total);

            if (!ctx->invoke_stage_callback(COSYVOICE_STAGE_TOKEN2WAV_BEGIN, 0))
                goto cleanup;

            cosyvoice_generated_speech result = {};
            if (!ctx->token2wav_ext(ctx->llm_get_emitted_tokens(), n_tokens, speed, prompt, true, final && n_tokens == emitted_total, &result))
                goto cleanup;

            if (!ctx->invoke_stage_callback(COSYVOICE_STAGE_TOKEN2WAV_END, 0))
                goto cleanup;

            if (result.data && result.length > 0
                && !callback(result.data, result.length, user_data))
                goto cleanup;
        } while (!final || n_tokens != emitted_total);

        return true;

    cleanup:
        if (ctx->is_stop_requested())
            return false;
    }

    ctx->request_stop();
    return false;
}

uint32_t cosyvoice_get_chunk_tokens(cosyvoice_context_t ctx)
{
    return ctx->get_chunk_tokens();
}

void cosyvoice_set_chunk_tokens(cosyvoice_context_t ctx, uint32_t n_tokens)
{
    return ctx->set_chunk_tokens(n_tokens);
}

ggml_status cosyvoice_get_last_status(cosyvoice_context_t ctx)
{
    return ctx->get_last_status();
}

void cosyvoice_get_memory_usage(cosyvoice_context_t ctx, cosyvoice_memory_usage_t* usage)
{
    ctx->get_memory_usage(usage);
}

void cosyvoice_get_total_memory_usage(cosyvoice_context_t ctx, cosyvoice_memory_usage_t* usage)
{
    return ctx->get_total_memory_usage(usage);
}

void cosyvoice_empty_buffer_cache(cosyvoice_context_t ctx)
{
    ctx->empty_buffer_cache();
}

void cosyvoice_request_stop(cosyvoice_context_t ctx)
{
    ctx->request_stop();
}

bool cosyvoice_is_stop_requested(cosyvoice_context_t ctx)
{
    return ctx->is_stop_requested();
}

void cosyvoice_set_noise_callback(cosyvoice_context_t ctx, cosyvoice_noise_callback_t callback, void* callback_ctx)
{
    ctx->set_noise_callback(callback, callback_ctx);
}

void cosyvoice_get_noise_callback(cosyvoice_context_t ctx, cosyvoice_noise_callback_t* callback, void** callback_ctx)
{
    ctx->get_noise_callback(callback, callback_ctx);
}

void cosyvoice_set_sched_eval_callback(cosyvoice_context_t ctx, cosyvoice_sched_eval_callback_t callback, void* callback_ctx)
{
    ctx->set_sched_eval_callback(callback, callback_ctx);
}

void cosyvoice_set_stage_callback(cosyvoice_context_t ctx, cosyvoice_stage_callback_t callback, void* user_data)
{
    ctx->set_stage_callback(callback, user_data);
}

bool cosyvoice_llm_full_forward(cosyvoice_context_t ctx, enum ggml_type type, const void* data, uint32_t n_tokens, float* logits, uint64_t logits_capacity, uint32_t* n_vocab)
{
    return ctx->llm_full_forward(type, data, n_tokens, logits, logits_capacity, n_vocab);
}

uint32_t cosyvoice_get_hift_rand_ini_len(cosyvoice_context_t ctx)
{
    return ctx->get_hift_rand_ini_len();
}

void cosyvoice_set_hift_rand_ini(cosyvoice_context_t ctx, const float* data)
{
    ctx->set_hift_rand_ini(data);
}

const ggml_tensor* cosyvoice_get_word_token_embed_weight(cosyvoice_context_t ctx)
{
    return ctx->get_word_token_embed_weight();
}

const ggml_tensor* cosyvoice_get_speech_token_embed_weight(cosyvoice_context_t ctx)
{
    return ctx->get_speech_token_embed_weight();
}

uint32_t cosyvoice_tokenize(cosyvoice_tokenizer_context_t ctx, const char* text, cosyvoice_tokenization_result_t result, bool parse_special)
{
    return ctx->tokenize(text, result, parse_special);
}

uint32_t cosyvoice_tokenize_ext(cosyvoice_tokenizer_context_t ctx, const char* text, uint32_t text_len, cosyvoice_tokenization_result_t result, bool parse_special)
{
    return ctx->tokenize(text, text_len, result, parse_special);
}

void cosyvoice_tokenizer_free(cosyvoice_tokenizer_context_t ctx)
{
    delete dynamic_cast<cosyvoice_tokenizer*>(ctx);
}

cosyvoice_tokenizer_context_t cosyvoice_get_tokenizer(cosyvoice_context_t ctx)
{
    return ctx;
}

void cosyvoice_get_default_generation_config(cosyvoice_context_t ctx, cosyvoice_generation_config_t* config)
{
    return ctx->get_default_generation_config(config);
}

void cosyvoice_get_generation_config(cosyvoice_context_t ctx, cosyvoice_generation_config_t* config)
{
    ctx->get_generation_config(config);
}

bool cosyvoice_set_generation_config(cosyvoice_context_t ctx, const cosyvoice_generation_config_t* config)
{
    return ctx->set_generation_config(config);
}

uint32_t cosyvoice_get_sample_rate(cosyvoice_context_t ctx)
{
    return ctx->get_sample_rate();
}

int cosyvoice_get_diffusion_steps(cosyvoice_context_t ctx)
{
    return ctx->get_diffusion_steps();
}

bool cosyvoice_get_model_params(cosyvoice_context_t ctx, cosyvoice_model_params_t* params, size_t params_size)
{
    if (!ctx || !params)
        return false;

    if (!known_model_params_size(params_size))
    {
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_WARN, std::format(
            "ignoring cosyvoice_get_model_params: unknown params struct size {}.\n",
            params_size).c_str());
        return false;
    }

    cosyvoice_model_params_t effective;
    ctx->get_model_params(&effective);
    std::memcpy(params, &effective, params_size);
    return true;
}

uint32_t cosyvoice_get_n_workers(cosyvoice_context_t ctx)
{
    return ctx->get_n_workers();
}

uint32_t cosyvoice_get_worker_no(cosyvoice_context_t ctx)
{
    return ctx->get_worker_no();
}

bool cosyvoice_set_worker_no(cosyvoice_context_t ctx, uint32_t worker_no)
{
    return ctx->set_worker_no(worker_no);
}

const char* cosyvoice_get_architecture(cosyvoice_context_t ctx)
{
    return ctx->get_architecture();
}

bool cosyvoice_is_backend_uma(cosyvoice_context_t ctx)
{
    return ctx->is_backend_uma();
}

uint32_t cosyvoice_get_force_f32_mask(cosyvoice_context_t ctx)
{
    return ctx->get_force_f32_mask();
}

bool cosyvoice_set_force_f32_mask(cosyvoice_context_t ctx, uint32_t mask)
{
    return ctx->set_force_f32_mask(mask);
}

void cosyvoice_llm_set_sampler(cosyvoice_context_t ctx, cosyvoice_llm_sampler_t sampler, void* sampler_ctx)
{
    return ctx->llm_set_sampler(sampler, sampler_ctx);
}

void cosyvoice_llm_get_sampler(cosyvoice_context_t ctx, cosyvoice_llm_sampler_t* sampler, void** sampler_ctx)
{
    return ctx->llm_get_sampler(sampler, sampler_ctx);
}

cosyvoice_builtin_sampler_rng_policy_t cosyvoice_get_builtin_sampler_rng_policy(cosyvoice_context_t ctx)
{
    return ctx->get_builtin_sampler_rng_policy();
}

bool cosyvoice_set_sampler_seed(cosyvoice_context_t ctx, uint32_t seed)
{
    return ctx->set_sampler_seed(seed);
}

uint32_t cosyvoice_get_sampler_seed(cosyvoice_context_t ctx)
{
    return ctx->get_sampler_seed();
}

bool cosyvoice_set_builtin_sampler_rng_policy(cosyvoice_context_t ctx, cosyvoice_builtin_sampler_rng_policy_t policy)
{
    return ctx->set_builtin_sampler_rng_policy(policy);
}

cosyvoice_tokenization_result_t cosyvoice_tokenization_result_create()
{
    return cosyvoice_tokenization_result_t(new cosyvoice_tokenization_result_impl());
}

void cosyvoice_tokenization_result_free(cosyvoice_tokenization_result_t result)
{
    delete static_cast<cosyvoice_tokenization_result_impl*>(result);
}

int* cosyvoice_tokenization_result_get_tokens(cosyvoice_tokenization_result_t result)
{
    return result->get_tokens();
}

uint32_t cosyvoice_tokenization_result_get_n_tokens(cosyvoice_tokenization_result_t result)
{
    return result->get_n_tokens();
}

const char* cosyvoice_get_instruction_prefix(cosyvoice_context_t ctx)
{
    return ctx->get_instruction_prefix();
}

void cosyvoice_call_ggml_log_callback(ggml_log_level level, const char* message)
{
    ggml_log_callback callback;
    void* user_data;
    ggml_log_get(&callback, &user_data);
    callback(level, message, user_data);
}

bool cosyvoice_save_wav(const char* filename, const float* data, uint32_t data_len, uint32_t sample_rate)
{
    auto f = open_ofstream_utf8(filename);
    if (!f) return false;

    struct {
        char     riff[4] = { 'R', 'I', 'F', 'F' };
        uint32_t riff_size;
        char     wave[4] = { 'W', 'A', 'V', 'E' };
        char     fmt[4] = { 'f', 'm', 't', ' ' };
        uint32_t fmt_size = 16;
        uint16_t audio_format = 3; // float
        uint16_t num_channels = 1;
        uint32_t sample_rate;
        uint32_t byte_rate;
        uint16_t block_align;
        uint16_t bits_per_sample = 32;
        char     data[4] = { 'd', 'a', 't', 'a' };
        uint32_t data_size;
    } header = { .sample_rate = sample_rate };
    header.byte_rate = sample_rate * header.num_channels * header.bits_per_sample / 8;
    header.block_align = header.num_channels * header.bits_per_sample / 8;
    header.data_size = static_cast<uint32_t>(data_len * header.num_channels * header.bits_per_sample / 8);
    header.riff_size = 4 + (8 + header.fmt_size) + (8 + header.data_size);

    f.write(reinterpret_cast<const char*>(&header), static_cast<std::streamsize>(sizeof(header)));
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(sizeof(float) * data_len));
    return f.good();
}
