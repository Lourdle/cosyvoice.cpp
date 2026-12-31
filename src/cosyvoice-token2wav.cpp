#include "cosyvoice-internal.h"
#include "cosyvoice-model.h"
#include "ggml-cpu-flag.h"
#include "common.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <span>
#include <vector>

static void set_graph_backends(ggml_cgraph* gf, ggml_backend_sched_t sched, ggml_backend_t backend, ggml_backend_t cpu_backend, ggml_backend_op_capabilities op_caps, int end = 0)
{
    auto is_virtual = [](ggml_op op) {
        return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
    };

    for (auto node : ggml_cgraph_node_iterator(gf, end))
    {
        if (node->data)
            continue;

        ggml_backend_t target_backend;
        if (ggml_cpu_fallback(node))
            target_backend = cpu_backend;
        else
        {
            auto op = node->op;
            auto src = node;
            if (is_virtual(op))
            {
                src = node;
                while (src && is_virtual(src->op))
                    src = src->src[0];
                op = src->op;
            }

            switch (op)
            {
            case GGML_OP_CUSTOM:
                target_backend = cpu_backend;
                break;
            case GGML_OP_PAD:
                target_backend = op_caps.pad ? backend : cpu_backend;
                break;
            case GGML_OP_PAD_REFLECT_1D:
                target_backend = op_caps.pad_reflect_1d ? backend : cpu_backend;
                break;
            case GGML_OP_CUMSUM:
                target_backend = op_caps.cumsum ? backend : cpu_backend;
                break;
            case GGML_OP_LEAKY_RELU:
                target_backend = op_caps.leaky_relu ? backend : cpu_backend;
                break;
            case GGML_OP_SIN:
                target_backend = op_caps.sin ? backend : cpu_backend;
                break;
            case GGML_OP_COS:
                target_backend = op_caps.cos ? backend : cpu_backend;
                break;
            case GGML_OP_ARANGE:
                target_backend = op_caps.arange ? backend : cpu_backend;
                break;
            case GGML_OP_ACC:
                target_backend = op_caps.acc ? backend : cpu_backend;
                break;
            case GGML_OP_UNARY:
                switch (ggml_get_unary_op(src))
                {
                case GGML_UNARY_OP_ELU:
                    target_backend = op_caps.elu ? backend : cpu_backend;
                    break;
                case GGML_UNARY_OP_ABS:
                    target_backend = op_caps.abs ? backend : cpu_backend;
                    break;
                case GGML_UNARY_OP_FLOOR:
                    target_backend = op_caps.floor ? backend : cpu_backend;
                    break;
                default:
                    target_backend = backend;
                }
                break;
            case GGML_OP_CPY:
                if (node->type == GGML_TYPE_I32 && node->src[0]->type == GGML_TYPE_F32)
                {
                    target_backend = cpu_backend;
                    break;
                }
            default:
                target_backend = backend;
            }
        }
        ggml_backend_sched_set_tensor_backend(sched, node, target_backend);
    }
}

// Pre-reserves the Flow buffers for a worst-case mel length: the scheduler
// compute buffers plus the intermediate buffer that carries the DiT step state
// and the accumulated mel. When a graph needs more space than the reserved
// one, the scheduler frees the whole buffer and allocates it again at the new
// size (plus a backend synchronization), and the intermediate buffer grows the
// same way as the per-chunk mel length does, so a streaming request repeats
// those free+alloc pairs. Reserving up front moves them to load time. `frames`
// bounds the mel length of the measured graphs. Must be called with the
// worker to reserve selected as the current worker.
bool cosyvoice_model_3::reserve_token2wav_sched(uint32_t frames)
{
    if (frames == 0)
        return true;

    const auto& flow = cv3_shared->flow;
    const auto force_f32_mask = shared->force_f32_mask.load(std::memory_order_relaxed);
    const auto ratio = static_cast<uint32_t>(std::max(1, flow.token_mel_ratio));
    const auto lookahead = static_cast<uint32_t>(std::max(0, flow.pre_lookahead_layer.pre_lookahead_len));
    const auto base_tokens = static_cast<int64_t>((frames + ratio - 1) / ratio) + lookahead + 1;

    auto sched = worker->sched.get();
    auto backend = worker->backend.get();
    auto cpu_backend = worker->cpu_backend.get();
    auto ctx = worker->ctx0.get();
    auto buft = ggml_backend_get_default_buffer_type(backend);
    const auto alignment = ggml_backend_buft_get_alignment(buft);

    struct variant_t
    {
        bool streaming;
        uint32_t encode_cut;
        int64_t step_cut;
        bool mask;
    };

    // The masked streaming layout keeps every tensor of the other layouts (the
    // same mel-length-dependent intermediates plus the mask) and is the largest
    // one; the plain layout is what a non-streaming request builds first.
    // Reserving both leaves no buffer growth for any other layout.
    const variant_t variants[] = {
        { true,  ratio, ratio, true  },
        { false, 0,     0,     false },
    };

    const auto begin = ggml_time_us();
    const auto before = ggml_backend_sched_get_buffer_size(sched, backend);
    const auto before_cpu = ggml_backend_sched_get_buffer_size(sched, cpu_backend);
    int64_t reserved_frames = 0;
    size_t ditctx_need = 0;
    bool ok = true;

    for (const auto& variant : variants)
    {
        ggml_reset(ctx);
        ggml_backend_sched_reset(sched);

        // A one-frame prompt keeps the encoder padding independent of the real
        // prompt; `frames` dominates every measured tensor size.
        ggml_tensor* token = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, base_tokens);
        ggml_tensor* prompt_token = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_tensor* prompt_feat = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, flow.decoder.estimator.mel_dim, 1);
        ggml_tensor* embedding = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, flow.spk_embed_affine_layer.weight->ne[0], 1);
        ggml_set_input(token);
        ggml_set_input(prompt_token);
        ggml_set_input(prompt_feat);
        ggml_set_input(embedding);

        auto encode = flow.build_cgraph_encode(
            ctx, token, prompt_token, prompt_feat, embedding, shared->op_caps,
            variant.encode_cut, variant.streaming);
        reserved_frames = std::max<int64_t>(reserved_frames, encode.mu->ne[1]);

        auto ditctx = flow.decoder.prepare_context(ctx, encode.mu, encode.spks, encode.conds);

        // The intermediate buffer starts with the DiT context region; mirror
        // the aligned placement the runtime does when reusing the buffer.
        size_t ctx_need = 0;
        for (auto tensor : { ditctx.x, ditctx.mu_in, ditctx.spks_in, ditctx.cond_in, ditctx.history })
            ctx_need += get_aligned_size(ggml_backend_buft_get_alloc_size(buft, tensor), alignment);
        ditctx_need = std::max(ditctx_need, ctx_need);

        auto gf = new_cgraph(ctx);
        ggml_tensor* t_leaf = nullptr;
        ggml_tensor* position_ids = nullptr;
        ggml_tensor* attn_mask = nullptr;
        auto feat = flow.decoder.build_cgraph_one_step(
            ctx, ditctx, 1, shared->op_caps, variant.step_cut, t_leaf, position_ids, gf,
            nullptr, variant.mask ? &attn_mask : nullptr,
            variant.streaming ? ditctx.history : nullptr, nullptr, force_f32_mask);
        ggml_build_forward_expand(gf, feat);
        if (force_f32_mask & COSYVOICE_FORCE_F32_FLOW)
            cosyvoice_force_graph_f32(gf);
        set_graph_backends(gf, sched, backend, cpu_backend, shared->op_caps);

        if (!ggml_backend_sched_reserve(sched, gf))
        {
            ok = false;
            cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_WARN,
                "sched reserve: failed to reserve a Flow graph.\n");
            ggml_backend_sched_reset(sched);
        }
    }

    // The intermediate buffer holds the DiT step state (sized by the mel
    // length) and, after it, the whole accumulated mel; both reach their worst
    // case together on a single non-streaming pass of `frames` frames.
    auto speech_feat = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, flow.decoder.estimator.mel_dim, frames);
    auto token2wav_need = ditctx_need
        + get_aligned_size(ggml_backend_buft_get_alloc_size(buft, speech_feat), alignment);

    const auto token2wav_before = cv3_worker->token2wav_buffer
        ? ggml_backend_buffer_get_size(cv3_worker->token2wav_buffer.get())
        : 0;

    // In the shared policies this buffer backs the LLM KV cache too, which has
    // to keep fitting, so never shrink below the existing allocation.
    if (shared->params.inference_buffer_policy != COSYVOICE_INFERENCE_BUFFER_POLICY_DEDICATED)
        token2wav_need = std::max(token2wav_need, token2wav_before);

    if (!cv3_worker->token2wav_buffer || token2wav_need > token2wav_before)
    {
        auto* new_buffer = ggml_backend_buft_alloc_buffer(buft, token2wav_need);
        if (!new_buffer)
        {
            ok = false;
            cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_ERROR,
                "sched reserve: failed to allocate the token2wav buffer.\n");
        }
        else
            reset_shared_buffer(new_buffer);
    }

    // The streaming mel cache grows every chunk; reserve the worst-case
    // capacity once so the per-chunk resize never reallocates.
    worker->flow_cache.reserve(static_cast<size_t>(frames) * flow.decoder.estimator.mel_dim);

    // The graphs were built in the worker context, so drop the cached LLM graph
    // and the mask state: the next call has to rebuild them instead of using
    // tensors that the next graph build would overwrite.
    worker->gf = nullptr;
    worker->llm_input = nullptr;
    worker->llm_probs = nullptr;
    if (worker->causal_mask)
    {
        worker->causal_mask->buffer = nullptr;
        worker->causal_mask->data = nullptr;
    }

    const auto after = ggml_backend_sched_get_buffer_size(sched, backend);
    const auto after_cpu = ggml_backend_sched_get_buffer_size(sched, cpu_backend);
    const auto token2wav_after = cv3_worker->token2wav_buffer
        ? ggml_backend_buffer_get_size(cv3_worker->token2wav_buffer.get())
        : 0;
    const auto cpu_text = cpu_backend != backend
        ? format_pooled(" (cpu {:.1f} -> {:.1f} MiB)", before_cpu / 1048576.0, after_cpu / 1048576.0)
        : string();
    cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_INFO, format_pooled(
        "sched reserve: {} mel frames, buffers {:.1f} -> {:.1f} MiB{}, token2wav {:.1f} -> {:.1f} MiB, {:.1f} ms{}.\n",
        reserved_frames,
        before / 1048576.0, after / 1048576.0, cpu_text,
        token2wav_before / 1048576.0, token2wav_after / 1048576.0,
        (ggml_time_us() - begin) / 1000.0,
        ok ? "" : " (failed)").c_str());

    return ok;
}

void cosyvoice_model_3::empty_buffer_cache()
{
    cosyvoice_model::empty_buffer_cache();
    if (shared->sched_reserve_frames > 0)
        reserve_token2wav_sched(static_cast<uint32_t>(shared->sched_reserve_frames));
}

bool cosyvoice_model_3::token2wav(const int* token_ids, uint32_t n_tokens, float speed, cosyvoice_prompt_t prompt, cosyvoice_generated_speech_ptr result)
{
    return token2wav_ext(token_ids, n_tokens, speed, prompt, false, true, result);
}

struct dit_sched_config
{
    struct graph_config_t
    {
        bool rebuild;
        bool cache_kv;
        bool offload;
        bool load;
        bool store;
        bool slide;
        bool slice;
        bool mask;
        int phys_slot;
        int off_group;
        int64_t cut_len;
    };

    static constexpr int n_max = CausalConditionalCFM::MAX_DIFFUSION_STEPS;
    int n;
    graph_config_t graph_config[n_max];

    const auto& operator[](int i) const { return graph_config[i]; }

    dit_sched_config(const cosyvoice_model_params_t& params, int64_t cut_len, uint32_t offset, bool streaming, bool kv_slidable, int diffusion_steps)
        : n(diffusion_steps)
    {
        if (!streaming)
        {
            for (int i = 0; i != n; ++i)
            {
                graph_config[i].rebuild = false;
                graph_config[i].cache_kv = false;
                graph_config[i].offload = false;
                graph_config[i].load = false;
                graph_config[i].store = false;
                graph_config[i].slide = false;
                graph_config[i].slice = false;
                graph_config[i].mask = false;
                graph_config[i].phys_slot = 0;
                graph_config[i].off_group = 0;
                graph_config[i].cut_len = 0;
            }

            graph_config[0].rebuild = true;
            graph_config[1].rebuild = true;
            graph_config[n - 1].rebuild = true;
            graph_config[n - 1].cut_len = cut_len;
        }
        else
        {
            if (offset != 0) cut_len = 0;

            const auto n_offloadable_steps = params.dit_kv_offloadable_slots;
            const auto n_fixed_steps = params.dit_kv_fixed_slots;
            const auto n_no_cache_steps = static_cast<uint32_t>(n) - n_offloadable_steps - n_fixed_steps;
            const auto n_actual_fixed = params.dit_kv_actual_fixed_slots;
            const auto n_actual_offloadable = params.dit_kv_actual_offloadable_slots;
            // Device slot 0 is the scratch buffer for the whole offloadable region;
            // fixed steps map onto `scratch_slot + group`, so the slot index is
            // non-decreasing and increases by at most one per step.
            const auto scratch_slot = n_offloadable_steps != 0 ? 1 : 0;
            const auto o_start = n_no_cache_steps;
            const auto o_end = n_no_cache_steps + n_offloadable_steps;
            const auto f_start = o_end;

            // Adjacent steps mapped to the same group share one physical KV cache.
            const auto off_group_of = [&](int i)
            {
                return (i - static_cast<int>(o_start)) * n_actual_offloadable / n_offloadable_steps;
            };
            const auto phys_slot_of = [&](int i)
            {
                if (i < static_cast<int>(o_end)) return 0;
                return scratch_slot + static_cast<int>((i - static_cast<int>(f_start)) * n_actual_fixed / n_fixed_steps);
            };

            for (int i = 0; i != n; ++i)
            {
                graph_config[i].rebuild = i <= 1
                    || (offset != 0 && static_cast<uint32_t>(i) == n_no_cache_steps - 1)
                    || static_cast<uint32_t>(i) == n_no_cache_steps
                    || (i == n - 1 && cut_len != 0)
                    || (!kv_slidable && static_cast<uint32_t>(i) >= n_no_cache_steps);
                graph_config[i].cache_kv = static_cast<uint32_t>(i) >= n_no_cache_steps;
                graph_config[i].offload = i >= static_cast<int>(o_start) && i < static_cast<int>(o_end);
                graph_config[i].phys_slot = graph_config[i].cache_kv ? phys_slot_of(i) : 0;
                graph_config[i].off_group = graph_config[i].offload ? off_group_of(i) : 0;
                graph_config[i].load = graph_config[i].offload && offset != 0
                    && (i == static_cast<int>(o_start) || off_group_of(i - 1) != off_group_of(i));
                graph_config[i].store = graph_config[i].offload
                    && (i == static_cast<int>(o_end) - 1 || off_group_of(i + 1) != off_group_of(i));
                // The reference applies the fixed 50-frame chunk mask on every
                // streaming step, cached ones included; without it a cached step
                // lets each query attend keys from later chunks, which the model
                // never saw in training.
                graph_config[i].mask = true;
                graph_config[i].cut_len = i == n - 1 && offset == 0 ? cut_len : 0;
                if (static_cast<uint32_t>(i) == n_no_cache_steps - 1 && offset != 0)
                    graph_config[i].cut_len = offset;
                graph_config[i].slice = offset != 0 && n_no_cache_steps != 0 && static_cast<uint32_t>(i) == n_no_cache_steps;
                graph_config[i].slide = kv_slidable && graph_config[i].cache_kv && i != n - 1
                    && phys_slot_of(i + 1) == graph_config[i].phys_slot + 1;
            }
        }
    }
};

// Cached steps of the same physical slot/offload group share one KV prefix, so
// they also share the convolution history that precedes the next chunk.
static int dit_history_group(const dit_sched_config& config, int step, uint32_t n_actual_offloadable)
{
    if (config[step].offload)
        return config[step].off_group;
    if (config[step].cache_kv)
        return static_cast<int>(n_actual_offloadable) + config[step].phys_slot;
    return -1;
}

static bool dit_history_group_end(const dit_sched_config& config, int step, uint32_t n_actual_offloadable)
{
    const auto group = dit_history_group(config, step, n_actual_offloadable);
    if (group < 0)
        return false;
    if (step + 1 == config.n)
        return true;
    return dit_history_group(config, step + 1, n_actual_offloadable) != group;
}

static void stage_timing_token2wav_realloc(cosyvoice_worker_context* worker, const char* reason, size_t before, size_t after)
{
    ++worker->stage_round.token2wav_reallocs;
    stage_timing_log(format_pooled(
        "stage timing: token2wav re-allocated ({}): {:.1f} -> {:.1f} MiB\n",
        reason, before / 1048576.0, after / 1048576.0).c_str());
}

static void stage_timing_print(cosyvoice_worker_context* worker, const cosyvoice_3_worker_context* cv3_worker, bool streaming, bool finalize)
{
    if (!stage_timing_enabled())
        return;

    const auto& r = worker->stage_round;
    auto& s = worker->stage_stream;

    double round_ms = 0;
    if (r.active)
    {
        round_ms = stage_timing_ms(worker->stage_round_begin, ggml_time_us());
        if (streaming)
        {
            s.llm_prefill_ms += r.llm_prefill_ms;
            s.llm_decode_ms += r.llm_decode_ms;
            s.llm_epilogue_ms += r.llm_epilogue_ms;
            s.flow_encode_ms += r.flow_encode_ms;
            s.dit_ms += r.dit_ms;
            s.dit_build_ms += r.dit_build_ms;
            s.dit_compute_ms += r.dit_compute_ms;
            s.mel_ms += r.mel_ms;
            s.hift_ms += r.hift_ms;
            s.round_ms += round_ms;
            if (worker->stage_chunk_index == 0)
                s.first_ms = round_ms;
        }
    }

    auto line = streaming
        ? format_pooled("stage timing: chunk {}: ", worker->stage_chunk_index)
        : string("stage timing: ");
    if (r.active)
    {
        append_format(line, "prefill={:.1f}ms ({} graphs) decode={:.1f}ms ({} tokens, avg {:.1f}ms, {} graphs) epilogue={:.1f}ms ",
            r.llm_prefill_ms, r.llm_prefill_builds,
            r.llm_decode_ms, r.llm_decode_calls,
            r.llm_decode_calls != 0 ? r.llm_decode_ms / r.llm_decode_calls : 0.0,
            r.llm_decode_builds,
            r.llm_epilogue_ms);
    }
    const auto dit_other_ms = r.dit_ms - r.dit_build_ms - r.dit_compute_ms;
    append_format(line, "flow={:.1f}ms dit={:.1f}ms ({} steps, avg {:.1f}ms, {} graphs, build={:.1f}ms, compute={:.1f}ms, other={:.1f}ms) mel={:.1f}ms hift={:.1f}ms ({} frames)",
        r.flow_encode_ms,
        r.dit_ms, r.dit_steps, r.dit_steps != 0 ? r.dit_ms / r.dit_steps : 0.0, r.dit_builds,
        r.dit_build_ms, r.dit_compute_ms, dit_other_ms,
        r.mel_ms,
        r.hift_ms, r.hift_frames);
    if (r.active)
        append_format(line, " round={:.1f}ms buffers={:.1f}MiB t2w={:.1f}MiB", round_ms,
            ggml_backend_sched_get_buffer_size(worker->sched.get(), worker->backend.get()) / 1048576.0,
            cv3_worker->token2wav_buffer.get()
                ? ggml_backend_buffer_get_size(cv3_worker->token2wav_buffer.get()) / 1048576.0
                : 0.0);
    if (r.sched_rereserves != 0)
        append_format(line, " sched_reallocs={}", r.sched_rereserves);
    if (r.token2wav_reallocs != 0)
        append_format(line, " t2w_reallocs={}", r.token2wav_reallocs);
    line += '\n';
    stage_timing_log(line.c_str());

    if (streaming && finalize)
        stage_timing_log(format_pooled(
            "stage timing: stream: chunks={} total={:.1f}ms (first chunk {:.1f}ms) prefill={:.1f}ms decode={:.1f}ms flow={:.1f}ms dit={:.1f}ms (build={:.1f}ms, compute={:.1f}ms) mel={:.1f}ms hift={:.1f}ms\n",
            worker->stage_chunk_index + 1, s.round_ms, s.first_ms,
            s.llm_prefill_ms, s.llm_decode_ms, s.flow_encode_ms, s.dit_ms, s.dit_build_ms, s.dit_compute_ms, s.mel_ms, s.hift_ms).c_str());

    worker->stage_round.active = false;
    ++worker->stage_chunk_index;
}

bool cosyvoice_model_3::token2wav_ext(const int* token_ids, uint32_t n_tokens, float speed, cosyvoice_prompt_t prompt, bool streaming, bool finalize, cosyvoice_generated_speech_ptr result)
{
    use_count_guard _guard(this);

    const auto& params = shared->params;
    const auto force_f32_mask = shared->force_f32_mask.load(std::memory_order_relaxed);
    auto& sched = worker->sched;
    auto& flow = cv3_shared->flow;
    auto& hift = cv3_shared->hift;
    auto& ctx0 = worker->ctx0;
    auto& ctx1 = cv3_worker->ctx1;
    auto& backend = worker->backend;
    auto& cpu_backend = worker->cpu_backend;
    auto& token2wav_buffer = cv3_worker->token2wav_buffer;
    auto op_caps = shared->op_caps;
    auto kv_cache = &worker->dit_kv_cache;

    if (streaming)
    {
        const auto frames_per_token = flow.token_mel_ratio;
        if (frames_per_token > 0 && DiT::static_chunk_size % frames_per_token == 0)
        {
            const auto block_tokens = DiT::static_chunk_size / frames_per_token;
            const auto lookahead = static_cast<int64_t>(flow.pre_lookahead_layer.pre_lookahead_len);
            const auto prompt_tokens = static_cast<int64_t>(prompt->flow_prompt_speech_tokens.second);
            const auto encoded_tokens = prompt_tokens + static_cast<int64_t>(n_tokens) - lookahead;
            if (!finalize)
            {
                // The flow decoder masks attention on the model's fixed
                // `static_chunk_size`-frame grid, and the reference streaming loop only
                // renders whole chunks, keeping the remaining tokens for the next round.
                // Trim the same way: a chunk boundary inside a mask block would write
                // half-filled K/V into the DiT KV cache and leave the cached prefix
                // permanently offset from the mask grid.
                const auto aligned_tokens = encoded_tokens / block_tokens * block_tokens;
                if (aligned_tokens <= prompt_tokens
                    || aligned_tokens * frames_per_token <= static_cast<int64_t>(worker->offset))
                {
                    // No complete chunk since the last render.
                    result->data = nullptr;
                    result->length = 0;
                    return true;
                }
                n_tokens = static_cast<uint32_t>(aligned_tokens - prompt_tokens + lookahead);
            }
        }
    }

    if (!streaming || worker->offset == 0)
    {
        kv_cache->cur_len = 0;
        worker->chunk_boundaries.clear();
        worker->flow_cache.clear();
        worker->dit_conv_history.clear();
        worker->wav_offset = 0;
        worker->stage_chunk_index = 0;
        worker->stage_stream = {};
    }

    ggml_reset(ctx0.get());
    ggml_reset(ctx1.get());
    ggml_backend_sched_reset(sched.get());

    ggml_tensor* token = ggml_new_tensor_1d(ctx0.get(), GGML_TYPE_I32, n_tokens);
    ggml_tensor* prompt_token = ggml_new_tensor_1d(ctx0.get(), GGML_TYPE_I32, prompt->flow_prompt_speech_tokens.second);
    ggml_tensor* prompt_feat = ggml_new_tensor_2d(ctx0.get(), GGML_TYPE_F32, prompt->prompt_speech_feat.shape[1], prompt->prompt_speech_feat.shape[0]);
    ggml_tensor* embedding = ggml_new_tensor_2d(ctx0.get(), GGML_TYPE_F32, prompt->flow_embedding.shape[1], prompt->flow_embedding.shape[0]);
    ggml_set_input(token);
    ggml_set_input(prompt_token);
    ggml_set_input(prompt_feat);
    ggml_set_input(embedding);

    // Phase 1: Flow encode
    const stage_mark flow_encode_mark;
    ggml_cgraph* gf = new_cgraph(ctx0.get());
    auto [mu, spks, conds, cut_len] = flow.build_cgraph_encode(ctx0.get(), token, prompt_token, prompt_feat, embedding, op_caps, (flow.decoder.diffusion_steps - params.dit_kv_fixed_slots - params.dit_kv_offloadable_slots) == 0 && streaming ? worker->offset : 0, streaming && !finalize);
    const auto seq_len = mu->ne[1];
    auto ditctx = flow.decoder.prepare_context(ctx1.get(), mu, spks, conds);
    // End of the region occupied by the DiT context tensors, so the mel tensor
    // can be placed after them instead of on top of them.
    char* ditctx_buffer_end = nullptr;
    do
    {
        auto buft = ggml_backend_get_default_buffer_type(backend.get());
        auto size = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx1.get(), buft);

        if (!token2wav_buffer || size > ggml_backend_buffer_get_size(token2wav_buffer.get()))
        {
            const auto before = token2wav_buffer ? ggml_backend_buffer_get_size(token2wav_buffer.get()) : 0;
            reset_shared_buffer(ggml_backend_alloc_ctx_tensors_from_buft(ctx1.get(), buft));
            // The fresh buffer was allocated for exactly the DiT context tensors,
            // so their region ends at the end of the buffer.
            ditctx_buffer_end = reinterpret_cast<char*>(ggml_backend_buffer_get_base(token2wav_buffer.get())) + size;
            if (stage_timing_enabled())
                stage_timing_token2wav_realloc(worker, "dit context", before, ggml_backend_buffer_get_size(token2wav_buffer.get()));
            break;
        }

        auto alignment = ggml_backend_buffer_get_alignment(token2wav_buffer.get());
        auto buffer_base = reinterpret_cast<char*>(ggml_backend_buffer_get_base(token2wav_buffer.get()));
        for (auto tensor : std::span(reinterpret_cast<ggml_tensor**>(&ditctx), sizeof(ditctx) / sizeof(ggml_tensor*)))
        {
            ggml_backend_tensor_alloc(token2wav_buffer.get(), tensor, buffer_base);
            size = ggml_backend_buffer_get_alloc_size(token2wav_buffer.get(), tensor);
            size = get_aligned_size(size, alignment);
            buffer_base += size;
        }
        ditctx_buffer_end = buffer_base;
    } while (false);
    worker->stage_round.flow_encode_ms += flow_encode_mark.elapsed_ms();

    const auto stream_offset = streaming ? worker->offset : 0;
    dit_sched_config config(params, cut_len, stream_offset, streaming, kv_cache->can_reuse(), flow.decoder.diffusion_steps);

    uint32_t noise_len = static_cast<uint32_t>(ggml_nelements(ditctx.x));
    uint32_t noise_req = noise_len;
    int64_t full_len;
    if (streaming)
    {
        if (static_cast<uint32_t>(flow.decoder.diffusion_steps) == params.dit_kv_fixed_slots + params.dit_kv_offloadable_slots)
        {
            full_len = worker->offset + seq_len;
            noise_req = static_cast<uint32_t>(full_len * ditctx.x->ne[0]);
        }
        else
            full_len = seq_len;

        worker->offset = finalize ? 0 : full_len;
        worker->chunk_boundaries.push_back(full_len);

        const auto chunk_len = full_len - (worker->chunk_boundaries.size() > 1 ? worker->chunk_boundaries.rbegin()[1] : 0);
        if (kv_cache->cur_len + chunk_len >= params.dit_kv_cache_length)
        {
            // Keep the cached prefix on the mask grid: a shift inside a block
            // would mix frames from different blocks under one mask row.
            const auto block = static_cast<uint32_t>(DiT::static_chunk_size);
            const auto room = chunk_len < params.dit_kv_cache_length
                ? params.dit_kv_cache_length - chunk_len
                : 0;
            kv_cache->cur_len = room / block * block;
        }
    }
    else
        full_len = seq_len;

    worker->stage_round.hift_frames = static_cast<uint32_t>(full_len);

    const stage_mark dit_mark;
    float* noise_buffer = shared->noise_callback(COSYVOICE_NOISE_CALLBACK_STAGE_BEFORE_FLOW, noise_req, nullptr, shared->noise_callback_ctx);
    ggml_backend_tensor_set_async(backend.get(), ditctx.x, noise_buffer + noise_req - noise_len, 0, ditctx.x->nb[2]);

    // Phase 2: Flow decode steps
    ggml_tensor* t_leaf;
    ggml_tensor* position_ids;
    ggml_tensor* attn_mask;
    ggml_tensor* projected = nullptr;

    const auto history_hidden = static_cast<size_t>(ditctx.history->ne[0]);
    const auto history_frames = static_cast<size_t>(ditctx.history->ne[1]);
    const auto history_batch = static_cast<size_t>(ditctx.history->ne[2]);
    const auto history_count = history_hidden * history_frames * history_batch;

    size_t history_slots = 0;
    for (int step = 0; step != config.n; ++step)
    {
        const auto group = dit_history_group(config, step, params.dit_kv_actual_offloadable_slots);
        if (group >= 0)
            history_slots = std::max(history_slots, static_cast<size_t>(group + 1));
    }
    const auto history_total = history_slots * history_count;
    if (stream_offset == 0)
        worker->dit_conv_history.assign(history_total, 0.f);
    else if (worker->dit_conv_history.size() != history_total)
        worker->dit_conv_history.resize(history_total, 0.f);

    const auto use_history = [&](int step)
    {
        return config[step].cache_kv && stream_offset != 0;
    };
    const auto history_group = [&](int step)
    {
        return dit_history_group(config, step, params.dit_kv_actual_offloadable_slots);
    };
    auto history_slot = [&](int group) -> float*
    {
        GGML_ASSERT(group >= 0 && static_cast<size_t>(group + 1) * history_count <= worker->dit_conv_history.size());
        return worker->dit_conv_history.data() + static_cast<size_t>(group) * history_count;
    };
    const auto upload_history = [&](int step)
    {
        if (!use_history(step))
            return;
        auto* history = history_slot(history_group(step));
        ggml_backend_tensor_set_async(backend.get(), ditctx.history, history, 0, history_count * sizeof(float));
    };
    const auto update_history = [&](int step)
    {
        if (!dit_history_group_end(config, step, params.dit_kv_actual_offloadable_slots))
            return;
        GGML_ASSERT(projected != nullptr);
        const auto rows = static_cast<size_t>(projected->ne[1]);
        const auto current_count = history_hidden * rows * history_batch;
        std::vector<float> current(current_count);
        ggml_backend_tensor_get(projected, current.data(), 0, current_count * sizeof(float));

        auto* history = history_slot(history_group(step));
        for (size_t b = 0; b != history_batch; ++b)
        {
            auto dst = history + b * history_hidden * history_frames;
            auto src = current.data() + b * history_hidden * rows;
            if (rows >= history_frames)
                memcpy(dst, src + (rows - history_frames) * history_hidden, history_frames * history_hidden * sizeof(float));
            else
            {
                const auto shift = history_frames - rows;
                memmove(dst, dst + rows * history_hidden, shift * history_hidden * sizeof(float));
                memcpy(dst + shift * history_hidden, src, rows * history_hidden * sizeof(float));
            }
        }
    };

    // The first flow step is fused with the flow encoder, so it can only be
    // cancelled, not skipped.
    if (!invoke_stage_callback(COSYVOICE_STAGE_FLOW_STEP, 0))
    {
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_INFO, "token2wav cancelled before the flow decode steps.\n");
        return false;
    }
    if (config[0].cache_kv)
        kv_cache->bind_slot(config[0].phys_slot);
    const stage_mark dit_build_mark;
    auto feat = flow.decoder.build_cgraph_one_step(ctx0.get(), ditctx, 1, op_caps, config[0].cut_len, t_leaf, position_ids, gf, config[0].cache_kv ? kv_cache : nullptr, config[0].mask ? &attn_mask : nullptr,
        use_history(0) ? ditctx.history : nullptr, config[0].cache_kv ? &projected : nullptr, force_f32_mask);
    ggml_build_forward_expand(gf, feat);
    if (force_f32_mask & COSYVOICE_FORCE_F32_FLOW)
        cosyvoice_force_graph_f32(gf);
    set_graph_backends(gf, sched.get(), backend.get(), cpu_backend.get(), op_caps);
    ggml_backend_sched_synchronize(sched.get());
    if (!ggml_backend_sched_alloc_graph(sched.get(), gf))
    {
        worker->status = GGML_STATUS_ALLOC_FAILED;
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_ERROR, "failed to allocate the token2wav graph.\n");
        return false;
    }
    ++worker->stage_round.dit_builds;
    worker->stage_round.dit_build_ms += dit_build_mark.elapsed_ms();

    auto stage_build_after = [&](int step)
    {
        if (!op_caps.fill) ggml_set_zero(t_leaf);

        const auto base = config[step].cache_kv ? kv_cache->cur_len : 0;
        for (int64_t i = 0; i < position_ids->ne[1]; ++i)
        {
            auto cur_row = reinterpret_cast<int32_t*>(position_ids->data) + i * position_ids->ne[0];
            for (int32_t j = 0; j < position_ids->ne[0]; ++j)
                cur_row[j] = j + base;
        }

        if (config[step].mask)
        {
            // Match the reference streaming mask: fixed static chunks counted
            // from mel position 0 (prompt included), each query attending all
            // left context plus the whole chunk it belongs to. Row `i` of the
            // mask is the query at absolute mel position `query_base + i`.
            const int64_t block = DiT::static_chunk_size;
            const int64_t query_base = config[step].cache_kv ? static_cast<int64_t>(kv_cache->cur_len) : 0;
            const int64_t n_kv = attn_mask->ne[0];
            for (int64_t i = 0; i < attn_mask->ne[1]; ++i)
            {
                const int64_t pos = query_base + i;
                auto block_end = (pos / block + 1) * block;
                if (block_end > n_kv) block_end = n_kv;
                auto row = reinterpret_cast<ggml_fp16_t*>(attn_mask->data) + i * n_kv;
                for (int64_t j = 0; j < n_kv; ++j)
                    row[j] = j < block_end ? 0 : 0xFC00;
            }
        }

        if (config[step].cache_kv)
            kv_cache->set_input_v_idxs(backend.get(), reinterpret_cast<const int32_t*>(position_ids->data), static_cast<uint32_t>(position_ids->ne[0] * position_ids->ne[1]), static_cast<uint32_t>(position_ids->ne[0]));
    };

    stage_build_after(0);

    memcpy(token->data, token_ids, token->nb[1]);
    memcpy(prompt_token->data, prompt->flow_prompt_speech_tokens.first.get(), prompt_token->nb[1]);
    memcpy(prompt_feat->data, prompt->prompt_speech_feat.data, prompt_feat->nb[2]);
    memcpy(embedding->data, prompt->flow_embedding.data, embedding->nb[2]);

    auto load_kv = [&](int step) -> bool
    {
        if (!config[step].load) return true;

        const auto kv_len = kv_cache->cur_len;
        const bool ok = kv_cache->load_slot(backend.get(), sched.get(), config[step].off_group);
        kv_cache->cur_len = kv_len;
        return ok;
    };

    if (!load_kv(0)) return false;
    upload_history(0);

    const stage_mark dit_compute_mark;
    worker->status = ggml_backend_sched_graph_compute(sched.get(), gf);
    worker->stage_round.dit_compute_ms += dit_compute_mark.elapsed_ms();
    shared->noise_callback(COSYVOICE_NOISE_CALLBACK_STAGE_AFTER_FLOW, noise_req, noise_buffer, shared->noise_callback_ctx);
    if (params.inference_buffer_policy != COSYVOICE_INFERENCE_BUFFER_POLICY_DEDICATED)
        llm_set_kv_cache_len(0);
    if (worker->status != GGML_STATUS_SUCCESS)
        return false;
    update_history(0);

    auto stage_compute_after = [&](int step) -> bool
    {
        if (config[step].offload)
        {
            memcpy(ditctx.x->ne, feat->ne, sizeof(ditctx.x->ne));
            memcpy(ditctx.x->nb, feat->nb, sizeof(ditctx.x->nb));
            ggml_backend_tensor_copy_async(backend.get(), backend.get(), feat, ditctx.x);
            if (step != flow.decoder.diffusion_steps - 1 && config[step + 1].rebuild)
                ggml_backend_sched_reset(sched.get());
            // Only the last step of an offload group round-trips to CPU; earlier
            // steps leave their state in the scratch slot for the group to overwrite.
            if (config[step].store && full_len < params.dit_kv_cache_length)
            {
                if (!kv_cache->offload_slot(backend.get(), sched.get(), config[step].off_group, kv_cache->cur_len + static_cast<uint32_t>(position_ids->ne[0])))
                    return false;
            }
        }
        if (config[step].slide)
            kv_cache->slide_kv_slot();

        return true;
    };

    if (!stage_compute_after(0)) return false;

    for (auto tensor : std::span(&ditctx.mu_in, 3))
    {
        tensor->op = GGML_OP_NONE;
        tensor->view_src = nullptr;
        tensor->view_offs = 0;
        memset(tensor->src, 0, sizeof(tensor->src));
    }
    ++worker->stage_round.dit_steps;

    for (int step = 1; step != flow.decoder.diffusion_steps; ++step)
    {
        if (!invoke_stage_callback(COSYVOICE_STAGE_FLOW_STEP, step))
        {
            if (streaming)
            {
                cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_INFO, "token2wav cancelled during the flow decode steps.\n");
                return false;
            }
            continue;
        }

        if (is_stop_requested())
        {
            ggml_reset(ctx0.get());
            ggml_backend_sched_reset(sched.get());
            cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_INFO, "token2wav stopped during DiT steps.\n");
            return false;
        }

        ++worker->stage_round.dit_steps;

        if (config[step].slice)
        {
            const auto cut_len = config[step - 1].cut_len;
            GGML_ASSERT(cut_len >= 0 && cut_len <= ditctx.cond_in->ne[1] && cut_len <= ditctx.mu_in->ne[1]);
            reinterpret_cast<char*&>(ditctx.cond_in->data) += static_cast<size_t>(ditctx.cond_in->nb[1]) * cut_len;
            ditctx.cond_in->ne[1] -= cut_len;
            reinterpret_cast<char*&>(ditctx.mu_in->data) += static_cast<size_t>(ditctx.mu_in->nb[1]) * cut_len;
            ditctx.mu_in->ne[1] -= cut_len;

            memcpy(ditctx.x->ne, feat->ne, sizeof(ditctx.x->ne));
            memcpy(ditctx.x->nb, feat->nb, sizeof(ditctx.x->nb));
        }
        if (!config[step - 1].offload)
            ggml_backend_tensor_copy_async(backend.get(), backend.get(), feat, ditctx.x);

        if (config[step].rebuild)
        {
            if (config[step].cache_kv)
                kv_cache->bind_slot(config[step].phys_slot);
            ggml_reset(ctx0.get());
            ggml_backend_sched_reset(sched.get());

            if (config[step].load)
            {
                if (!load_kv(step)) return false;
                if (!kv_cache->can_reuse())
                    ggml_backend_sched_reset(sched.get());
            }

            const stage_mark step_build_mark;
            gf = new_cgraph(ctx0.get());
            projected = nullptr;
            feat = flow.decoder.build_cgraph_one_step(ctx0.get(), ditctx, step + 1, op_caps, config[step].cut_len, t_leaf, position_ids, gf, config[step].cache_kv ? kv_cache : nullptr, config[step].mask ? &attn_mask : nullptr,
                use_history(step) ? ditctx.history : nullptr, config[step].cache_kv ? &projected : nullptr, force_f32_mask);
            ggml_build_forward_expand(gf, feat);
            if (force_f32_mask & COSYVOICE_FORCE_F32_FLOW)
                cosyvoice_force_graph_f32(gf);
            set_graph_backends(gf, sched.get(), backend.get(), cpu_backend.get(), op_caps);
            if (!ggml_backend_sched_alloc_graph(sched.get(), gf))
            {
                worker->status = GGML_STATUS_ALLOC_FAILED;
                cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_ERROR, "failed to allocate the token2wav graph.\n");
                return false;
            }
            ++worker->stage_round.dit_builds;
            worker->stage_round.dit_build_ms += step_build_mark.elapsed_ms();
            stage_build_after(step);
        }
        else
        {
            auto scale_node = feat->src[1];
            GGML_ASSERT(scale_node->op == GGML_OP_SCALE);
            // Match the rebuild branch, which advances this iteration to step + 1.
            auto [t, dt] = flow.decoder.get_t_and_dt(step + 1);
            reinterpret_cast<float*>(t_leaf->op_params)[op_caps.fill ? 0 : 1] = t;
            reinterpret_cast<float*>(scale_node->op_params)[0] = dt;

            if (!load_kv(step)) return false;
        }

        const stage_mark step_compute_mark;
        upload_history(step);
        worker->status = ggml_backend_sched_graph_compute(sched.get(), gf);
        worker->stage_round.dit_compute_ms += step_compute_mark.elapsed_ms();
        if (worker->status != GGML_STATUS_SUCCESS)
            return false;
        update_history(step);

        if (!stage_compute_after(step)) return false;
    }
    worker->stage_round.dit_ms += dit_mark.elapsed_ms();

    // Phase 3: Copy flow output to speech_feat (persistent buffer)
    const stage_mark mel_mark;
    ggml_reset(ctx1.get());
    const auto cache_length = streaming ? static_cast<int64_t>(worker->flow_cache.size() / feat->ne[0]) : 0;
    ggml_tensor* speech_feat = ggml_new_tensor_2d(ctx1.get(), feat->type, feat->ne[0], feat->ne[1] + cache_length);
    // Place the mel after the DiT context tensors. Both live in the same buffer
    // and the DiT tensors are much smaller than the mel when the DiT KV cache is
    // in use; sharing the base would let the mel overwrite the flow state and the
    // first frames of the token conditioning, which the next chunk would then
    // read back as its input.
    const auto buffer_base = reinterpret_cast<char*>(ggml_backend_buffer_get_base(token2wav_buffer.get()));
    const auto mel_offset = ditctx_buffer_end ? static_cast<size_t>(ditctx_buffer_end - buffer_base) : 0;
    const auto mel_size = ggml_backend_buffer_get_alloc_size(token2wav_buffer.get(), speech_feat);
    if (mel_offset != 0 && mel_offset + mel_size <= ggml_backend_buffer_get_size(token2wav_buffer.get()))
        ggml_backend_tensor_alloc(token2wav_buffer.get(), speech_feat, ditctx_buffer_end);
    else
    {
        // Size the replacement buffer for the DiT context region plus the mel, so
        // the next call can keep both of them without overlapping. The DiT context
        // is already consumed on this call, so the mel goes to the base here.
        const auto before = ggml_backend_buffer_get_size(token2wav_buffer.get());
        reset_shared_buffer(ggml_backend_buft_alloc_buffer(
            ggml_backend_buffer_get_type(token2wav_buffer.get()),
            mel_offset + mel_size));
        ggml_backend_tensor_alloc(token2wav_buffer.get(), speech_feat,
            ggml_backend_buffer_get_base(token2wav_buffer.get()));
        if (stage_timing_enabled())
            stage_timing_token2wav_realloc(worker, "mel", before, ggml_backend_buffer_get_size(token2wav_buffer.get()));
    }
    if (cache_length != 0)
    {
        auto speech_feat_view = ggml_view_2d(ctx0.get(), speech_feat, speech_feat->ne[0], feat->ne[1], speech_feat->nb[1], speech_feat->nb[1] * cache_length);
        speech_feat_view->buffer = speech_feat->buffer;
        ggml_backend_tensor_set_async(backend.get(), speech_feat, worker->flow_cache.data(), 0, speech_feat->nb[2] - feat->nb[2]);
        ggml_backend_tensor_copy_async(backend.get(), backend.get(), feat, speech_feat_view);
    }
    else
        ggml_backend_tensor_copy_async(backend.get(), backend.get(), feat, speech_feat);

    const int64_t mel_new_frames = feat->ne[1];

    if (streaming && !finalize)
    {
        // Keep the whole new mel: every chunk re-runs the vocoder over the
        // accumulated mel and hands out only the tail past the already-emitted
        // prefix, so the next chunk renders its frames with the complete left
        // context (this is what removes the boundary clicks; the reference
        // streaming implementation works the same way).
        const auto byte_size = static_cast<size_t>(mel_new_frames * feat->nb[1]);
        worker->flow_cache.resize(static_cast<size_t>((cache_length + mel_new_frames) * feat->ne[0]));
        if (byte_size != 0)
            ggml_backend_tensor_get_async(backend.get(), feat,
                worker->flow_cache.data() + static_cast<size_t>(cache_length * feat->ne[0]), 0, byte_size);
    }

    if (config[flow.decoder.diffusion_steps - 1].cache_kv)
        if (finalize)
            kv_cache->cur_len = 0;
        else
            kv_cache->cur_len += static_cast<uint32_t>(position_ids->ne[0]);
    worker->stage_round.mel_ms += mel_mark.elapsed_ms();

    ggml_reset(ctx0.get());
    ggml_backend_sched_reset(sched.get());
    gf = new_cgraph(ctx0.get());

    speech_feat = ggml_permute(ctx0.get(), speech_feat, 1, 0, 2, 3);
    if (auto ne0 = static_cast<int64_t>(speech_feat->ne[0] / speed); ne0 != speech_feat->ne[0])
        speech_feat = ggml_interpolate(ctx0.get(), speech_feat,
            ne0, speech_feat->ne[1], speech_feat->ne[2], speech_feat->ne[3],
            GGML_SCALE_MODE_BILINEAR);
    else
        speech_feat = ggml_cont(ctx0.get(), speech_feat);

    // No cross-chunk oscillator phase state: streaming re-runs the vocoder
    // over the full accumulated mel, so the frame-rate rad cumsum starts from
    // zero and continues the previous chunks' phase by construction — the
    // reference implementation relies on the same property.
    //
    // A non-finalized HiFT graph trims its causal overlap from the end, so it
    // needs at least one full overlap window of mel. Shorter chunks keep their
    // mel cached and emit nothing; the next chunk re-renders from the origin.
    if (streaming && !finalize && speech_feat->ne[0] < shared->hift_overlap)
    {
        result->data = nullptr;
        result->length = 0;
        return true;
    }

    const stage_mark hift_mark;
    if (!invoke_stage_callback(COSYVOICE_STAGE_HIFT_BEGIN, 0))
    {
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_INFO, "token2wav cancelled before the HiFT vocoder.\n");
        return false;
    }
    auto [generated_speech, noise] = hift.build_cgraph(ctx0.get(), speech_feat, finalize, nullptr);
    ggml_build_forward_expand(gf, generated_speech);
    if (force_f32_mask & COSYVOICE_FORCE_F32_HIFT)
        cosyvoice_force_graph_f32(gf);
    set_graph_backends(gf, sched.get(), backend.get(), cpu_backend.get(), op_caps);

    if (!ggml_backend_sched_alloc_graph(sched.get(), gf))
    {
        worker->status = GGML_STATUS_ALLOC_FAILED;
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_ERROR, "failed to allocate the token2wav graph.\n");
        return false;
    }

    for (auto node : ggml_cgraph_node_iterator(gf))
        if (node->op == GGML_OP_IM2COL && node->ne[1] > 0xFFFF)
            node->op = GGML_OP_NONE;

    noise_len = static_cast<uint32_t>(ggml_nelements(noise));
    noise_req = static_cast<uint32_t>(hift.f0_predictor.condnet_8.output_length(
        hift.f0_predictor.condnet_6.output_length(
            hift.f0_predictor.condnet_4.output_length(
                hift.f0_predictor.condnet_2.output_length(
                    hift.f0_predictor.condnet_0.output_length(speech_feat->ne[0],
                        finalize), true), true), true), true) * hift.scale_factor * noise->ne[0]);
    noise_req = std::max(noise_req, noise_len);
    noise_buffer = shared->noise_callback(COSYVOICE_NOISE_CALLBACK_STAGE_BEFORE_HIFT, noise_req, nullptr, shared->noise_callback_ctx);
    ggml_backend_tensor_set_async(backend.get(), noise, noise_buffer + noise_req - noise_len, 0, noise->nb[2]);

    const auto render_len = static_cast<uint32_t>(generated_speech->ne[0]);
    worker->status = ggml_backend_sched_graph_compute(sched.get(), gf);
    shared->noise_callback(COSYVOICE_NOISE_CALLBACK_STAGE_AFTER_HIFT, noise_req, noise_buffer, shared->noise_callback_ctx);

    if (worker->status != GGML_STATUS_SUCCESS)
        return false;

    if (streaming)
    {
        // Every chunk re-renders the accumulated mel. The same samples can come
        // out differently because the CUDA GEMM kernels are chosen from the
        // sequence length, and the vocoder amplifies that difference over the
        // last frames of the rendered prefix. Leave a short tail of every
        // non-final render uncommitted and take it from the next render, whose
        // prefix is still numerically close there. The join then sits between
        // two consecutive samples of nearly identical renders instead of
        // switching inside the divergent tail. The final call holds nothing and
        // flushes the tail.
        const auto& source = reinterpret_cast<const float*>(generated_speech->data);
        const uint32_t emitted = worker->wav_offset;
        if (render_len <= emitted)
        {
            result->data = nullptr;
            result->length = 0;
            worker->wav_offset = std::max(worker->wav_offset, render_len);
            return true;
        }

        // 10 frames (200 ms) is longer than the vocoder's 8-frame causal
        // overlap, so the join lands before the tail where the two renders
        // diverge.
        constexpr uint32_t hold_frames = 10;
        const uint32_t hold = finalize ? 0
            : std::min(static_cast<uint32_t>(hift.scale_factor) * hold_frames, render_len - emitted);
        const uint32_t out_len = render_len - emitted - hold;
        worker->hift_output.assign(source + emitted, source + render_len - hold);
        worker->wav_offset = render_len - hold;
        result->data = worker->hift_output.data();
        result->length = out_len;
    }
    else
    {
        result->data = reinterpret_cast<float*>(generated_speech->data) + worker->wav_offset;
        result->length = worker->wav_offset < render_len ? render_len - worker->wav_offset : 0;
        worker->wav_offset += result->length;
    }
    worker->stage_round.hift_ms += hift_mark.elapsed_ms();

    stage_timing_print(worker, cv3_worker, streaming, finalize);

    return worker->status == GGML_STATUS_SUCCESS;
}
