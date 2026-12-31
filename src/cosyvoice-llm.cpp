#include "cosyvoice-internal.h"
#include "cosyvoice-model.h"
#include "cosyvoice-kv-cache.h"
#include "simd/simd-kernels.h"

#include <algorithm>
#include <cstring>
#include <span>
#include <ranges>

static void build_causal_mask(ggml_fp16_t* mask, uint32_t n_batch, uint32_t seq_len)
{
    uint32_t visible_prefix_end = seq_len - n_batch;
    for (uint32_t i = 0; i != n_batch; ++i)
    {
        for (uint32_t j = 0; j != seq_len; ++j)
            *mask++ = j > visible_prefix_end ? 0xFC00 /* -inf */ : 0;
        ++visible_prefix_end;
    }
}

// Splits a [dim, seq] projection into [head_dim, heads, seq] without a copy. The
// source may be a row slice of a fused projection, so the strides come from the
// source itself and the head range must stay inside one row.
static ggml_tensor* head_view(ggml_context* ctx, ggml_tensor* x, int64_t dim, int num_heads)
{
    GGML_ASSERT(num_heads > 0 && dim == x->ne[0] && dim % num_heads == 0);
    const auto head_dim = dim / num_heads;
    GGML_ASSERT(head_dim * x->nb[0] <= x->nb[1]);
    return ggml_view_3d(ctx, x, head_dim, num_heads, x->ne[1], head_dim * x->nb[0], x->nb[1], 0);
}

static constexpr uint32_t cosyvoice_llm_precision_mask =
    COSYVOICE_FORCE_F32_LLM | COSYVOICE_FORCE_F32_ATTENTION | COSYVOICE_FORCE_F32_FLASH_ATTENTION;

static ggml_tensor* build_qwen2_decoder_layer(const Qwen2DecoderLayer& layer, ggml_context* ctx0, ggml_cgraph* gf, ggml_tensor* hidden_states, ggml_tensor* position_ids, cosyvoice_kv_cache& kv_cache, ggml_tensor* attention_mask, float rope_theta, float rms_norm_eps, int num_attention_heads, int num_key_value_heads, int layer_idx, bool last_token_only, bool fattn, uint32_t force_f32_mask)
{
    auto residual = hidden_states;
    hidden_states = layer.input_layernorm.build_cgraph(ctx0, hidden_states, rms_norm_eps);

    // For the next-token distribution only the final position is needed, so
    // shrink the query source to the last column up front: K/V still consume
    // the full batch to fill the cache, but the Q projection and everything
    // after the attention run on a single column.
    ggml_tensor* q_source = hidden_states;
    ggml_tensor* q_positions = position_ids;
    if (last_token_only)
    {
        q_source = ggml_view_2d(
            ctx0, hidden_states,
            hidden_states->ne[0], 1,
            hidden_states->nb[1], hidden_states->nb[1] * (hidden_states->ne[1] - 1));
        q_positions = ggml_view_1d(
            ctx0, position_ids, 1,
            position_ids->nb[0] * (position_ids->ne[0] - 1));
        residual = ggml_view_2d(
            ctx0, residual,
            residual->ne[0], 1,
            residual->nb[1], residual->nb[1] * (residual->ne[1] - 1));
        attention_mask = nullptr;
    }

    ggml_tensor* query_states;
    ggml_tensor* key_states;
    ggml_tensor* value_states;
    if (last_token_only)
    {
        auto kv = layer.self_attn.build_kv(ctx0, hidden_states);
        key_states = kv.first;
        value_states = kv.second;
        query_states = layer.self_attn.build_q(ctx0, q_source);
    }
    else
    {
        auto qkv = layer.self_attn.build_qkv(ctx0, hidden_states);
        query_states = qkv[0];
        key_states = qkv[1];
        value_states = qkv[2];
    }

    query_states = head_view(ctx0, query_states, query_states->ne[0], num_attention_heads);
    key_states = head_view(ctx0, key_states, key_states->ne[0], num_key_value_heads);
    value_states = head_view(ctx0, value_states, value_states->ne[0], num_key_value_heads);

    query_states = ggml_rope_ext(ctx0, query_states, q_positions, nullptr, static_cast<int>(query_states->ne[0]), GGML_ROPE_TYPE_NEOX, 0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    key_states = ggml_rope_ext(ctx0, key_states, position_ids, nullptr, static_cast<int>(key_states->ne[0]), GGML_ROPE_TYPE_NEOX, 0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    kv_cache.update_cache(ctx0, gf, key_states, value_states, position_ids, static_cast<int>(layer_idx));
    query_states = ggml_permute(ctx0, query_states, 0, 2, 1, 3);

    ggml_tensor* attn_output = cosyvoice_attention_forward(ctx0, query_states, key_states, value_states, attention_mask, fattn, force_f32_mask);
    attn_output = ggml_reshape_2d(
        ctx0, attn_output,
        attn_output->ne[0] * attn_output->ne[1],
        attn_output->ne[2]);
    attn_output = layer.self_attn.o_proj.build_cgraph(ctx0, attn_output);

    hidden_states = ggml_add(ctx0, residual, attn_output);

    residual = hidden_states;
    hidden_states = layer.post_attention_layernorm.build_cgraph(ctx0, hidden_states, rms_norm_eps);
    hidden_states = layer.mlp.build_cgraph(ctx0, hidden_states);
    hidden_states = ggml_add(ctx0, residual, hidden_states);
    return hidden_states;
}

static void set_graph_backend(ggml_cgraph* gf, ggml_backend_sched_t sched, ggml_backend_t backend, ggml_backend_t cpu_backend, ggml_tensor* cpu_pivot = nullptr)
{
    bool cpu = false;
    for (auto node : ggml_cgraph_node_iterator(gf))
    {
        if (node == cpu_pivot)
            cpu = true;

        ggml_backend_sched_set_tensor_backend(sched, node, cpu ? cpu_backend : backend);
    }
}

// Build the logits -> softmax -> top-k -> nucleus-probs tail starting from the
// final hidden-states tensor. Assigns `worker->llm_probs` on success.
static void build_probs_tail(
    cosyvoice_worker_context* worker,
    cosyvoice_model_shared* shared,
    cosyvoice_model_3_shared* cv3_shared,
    ggml_context* ctx0,
    ggml_cgraph* gf,
    ggml_tensor* hidden_states)
{
    const auto& llm = cv3_shared->llm;

    hidden_states = llm.norm.build_cgraph(ctx0, hidden_states, llm.rms_norm_eps);

    auto logits = llm.llm_decoder.build_cgraph(ctx0, hidden_states);
    auto probs = ggml_soft_max_ext(ctx0, logits, nullptr, 1.f / worker->config.temperature, 0.f);

    if (shared->op_caps.top_k)
    {
        auto top_k = ggml_top_k(ctx0, probs, worker->config.sampling.top_k);

        probs = ggml_reshape_2d(ctx0, probs, 1, probs->ne[0]);
        probs = ggml_get_rows(ctx0, probs, top_k);
        top_k = ggml_reshape_2d(ctx0, top_k, 1, top_k->ne[0]);
        top_k->type = GGML_TYPE_F32;
        probs = ggml_concat(ctx0, top_k, probs, 0);

        ggml_build_forward_expand(gf, probs);
        set_graph_backend(gf, worker->sched.get(), worker->backend.get(), worker->cpu_backend.get());
    }
    else
    {
        auto sched = worker->sched.get();
        auto cpu_backend = worker->cpu_backend.get();

        probs = ggml_dup(ctx0, probs);
        auto cpu_pivot = probs;
        auto top_k = ggml_top_k(ctx0, probs, worker->config.sampling.top_k);

        probs = ggml_reshape_2d(ctx0, probs, 1, probs->ne[0]);
        probs = ggml_get_rows(ctx0, probs, top_k);
        top_k = ggml_reshape_2d(ctx0, top_k, 1, top_k->ne[0]);
        top_k->type = GGML_TYPE_F32;
        probs = ggml_concat(ctx0, top_k, probs, 0);
        ggml_build_forward_expand(gf, probs);
        set_graph_backend(gf, sched, worker->backend.get(), cpu_backend, cpu_pivot);
    }

    worker->llm_probs = probs;
}

// Copy the computed probs out of the backend into host memory, mirroring the
// layout expected by llm_prepare_probs(). The candidates land in `nucleus_raw`
// and stay untouched: llm_prepare_probs() derives the sampling nucleus from
// this snapshot, so preparing twice for one logits state is a no-op.
static void fetch_llm_probs(
    cosyvoice_worker_context* worker,
    cosyvoice_model_shared* shared,
    cosyvoice_model_3_shared* cv3_shared)
{
    const auto llm_probs = worker->llm_probs;
    GGML_ASSERT(llm_probs);

    auto probs = reinterpret_cast<cosyvoice_llm_token_prob_t*>(worker->nucleus_raw.get());
    auto backend = shared->op_caps.top_k ? worker->backend.get() : worker->cpu_backend.get();
    ggml_backend_tensor_get_async(backend, llm_probs, probs, 0, ggml_nbytes(llm_probs));
    ggml_backend_tensor_get_async(
        backend,
        llm_probs->src[1]->src[0]->src[0],
        worker->probs.get(),
        0,
        sizeof(float) * cv3_shared->llm.llm_decoder.weight->ne[1]);
    ggml_backend_synchronize(backend);
    worker->raw_probs_masked = false;
}

// Copy host data into an LLM graph tensor on the backend that the scheduler
// assigned to it. The tensor must already be allocated, so the scheduler's
// tensor->backend mapping exists; a missing mapping is a programming error.
static void set_llm_tensor_async(
    cosyvoice_worker_context* worker,
    ggml_tensor* tensor,
    const void* data,
    size_t offset,
    size_t size)
{
    auto* backend = ggml_backend_sched_get_tensor_backend(worker->sched.get(), tensor);
    GGML_ASSERT(backend != nullptr);
    ggml_backend_tensor_set_async(backend, tensor, data, offset, size);
}

bool cosyvoice_model_3::llm_prefill(
    ggml_type type,
    const void* data,
    uint32_t n_tokens
)
{
    const auto force_f32_mask = shared->force_f32_mask.load(std::memory_order_relaxed);
    auto kv_cache = &worker->llm_kv_cache;
    auto total_len = n_tokens + kv_cache->cur_len;
    if (total_len > shared->params.n_max_seq - 1) return false;
    if (n_tokens > shared->params.n_batch) return false;

    auto causal_mask = n_tokens == 1 ? nullptr : worker->causal_mask;
    if (causal_mask)
    {
        causal_mask->ne[0] = total_len;
        causal_mask->ne[1] = n_tokens;
        causal_mask->nb[1] = total_len * sizeof(ggml_fp16_t);
        causal_mask->nb[3] = causal_mask->nb[2] = causal_mask->ne[1] * causal_mask->nb[1];
    }

    auto& position_ids = worker->position_ids;
    position_ids->ne[0] = n_tokens;

    auto& gf = worker->gf;
    auto& llm_input = worker->llm_input;
    auto& llm_probs = worker->llm_probs;
    if (gf && llm_input && !llm_probs
        && llm_input->type == type && n_tokens == llm_input->ne[1]
        && kv_cache->can_reuse() && !causal_mask
        && worker->llm_graph_precision_mask == (force_f32_mask & cosyvoice_llm_precision_mask))
    {
        set_llm_tensor_async(worker, position_ids, shared->full_position_ids.get() + kv_cache->cur_len, 0, n_tokens * sizeof(int32_t));
        set_llm_tensor_async(worker, llm_input, data, 0, ggml_nbytes(llm_input));
        kv_cache->shift_kv_node_pos(n_tokens);
    }
    else
    {
        ++worker->stage_round.llm_prefill_builds;
        auto ctx0 = worker->ctx0.get();
        auto& llm = cv3_shared->llm;
        ggml_reset(ctx0);
        ggml_backend_sched_reset(worker->sched.get());

        gf = ggml_new_graph(ctx0);
        llm_input = ggml_new_tensor_2d(
            ctx0,
            type,
            llm.speech_embedding_weight->ne[0],
            n_tokens);
        llm_probs = nullptr;

        ggml_tensor* emb_pos = nullptr;
        auto hidden_states = llm_input;
        if (type != GGML_TYPE_F32)
        {
            emb_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
            // Written once, then reused with the graph. Keep later intermediates
            // from overwriting these embedding indices in the allocator buffer.
            ggml_set_output(emb_pos);
            hidden_states = ggml_get_rows(ctx0, llm_input, emb_pos);
        }

        auto num_attention_heads = llm.num_attention_heads;
        auto num_key_value_heads = llm.num_key_value_heads;
        for (auto end = static_cast<int>(llm.layers.size() - 1), i = 0; i != end; ++i)
            hidden_states = build_qwen2_decoder_layer(
                llm.layers[i],
                ctx0, gf,
                hidden_states, position_ids, *kv_cache, causal_mask,
                llm.rope_theta,
                llm.rms_norm_eps,
                num_attention_heads, num_key_value_heads,
                i, false, shared->params.llm_use_flash_attn, force_f32_mask);

        // Final layer.
        const auto& layer = llm.layers.back();

        hidden_states = layer.input_layernorm.build_cgraph(ctx0, hidden_states, llm.rms_norm_eps);

        auto [key_states, value_states] = layer.self_attn.build_kv(ctx0, hidden_states);

        key_states = head_view(ctx0, key_states, key_states->ne[0], num_key_value_heads);
        value_states = head_view(ctx0, value_states, value_states->ne[0], num_key_value_heads);

        key_states = ggml_rope_ext(ctx0, key_states, position_ids, nullptr, static_cast<int>(key_states->ne[0]), GGML_ROPE_TYPE_NEOX, 0, llm.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        kv_cache->update_cache(ctx0, gf, key_states, value_states, position_ids, static_cast<int>(llm.layers.size() - 1));
        if (force_f32_mask & COSYVOICE_FORCE_F32_LLM)
            cosyvoice_force_graph_f32(gf);
        worker->llm_graph_precision_mask = force_f32_mask & cosyvoice_llm_precision_mask;

        if (causal_mask)
        {
            causal_mask->buffer = nullptr;
            causal_mask->data = nullptr;
        }
        set_graph_backend(gf, worker->sched.get(), worker->backend.get(), worker->cpu_backend.get());
        if (!ggml_backend_sched_alloc_graph(worker->sched.get(), gf))
        {
            worker->status = GGML_STATUS_ALLOC_FAILED;
            cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_ERROR, "failed to allocate the LLM graph.\n");
            return false;
        }
        if (causal_mask)
            build_causal_mask(reinterpret_cast<ggml_fp16_t*>(causal_mask->data), n_tokens, total_len);
        set_llm_tensor_async(worker, position_ids, shared->full_position_ids.get() + kv_cache->cur_len, 0, n_tokens * sizeof(int32_t));
        if (emb_pos)
            set_llm_tensor_async(worker, emb_pos, shared->full_position_ids.get(), 0, n_tokens * sizeof(int32_t));
        kv_cache->set_input_v_idxs(worker->backend.get(), shared->full_position_ids.get() + kv_cache->cur_len, n_tokens, n_tokens);
        set_llm_tensor_async(worker, llm_input, data, 0, ggml_nbytes(llm_input));
        kv_cache->cur_len += n_tokens;
    }

    worker->status = ggml_backend_sched_graph_compute(worker->sched.get(), gf);
    return worker->status == GGML_STATUS_SUCCESS;
}

bool cosyvoice_model_3::llm_prefill_logits(
    ggml_type type,
    const void* data,
    uint32_t n_tokens
)
{
    if (n_tokens == 1) return llm_decode(type, data);

    const auto force_f32_mask = shared->force_f32_mask.load(std::memory_order_relaxed);
    auto kv_cache = &worker->llm_kv_cache;
    auto total_len = n_tokens + kv_cache->cur_len;
    if (total_len > shared->params.n_max_seq - 1) return false;
    if (n_tokens > shared->params.n_batch) return false;

    auto causal_mask = worker->causal_mask;
    causal_mask->ne[0] = total_len;
    causal_mask->ne[1] = n_tokens;
    causal_mask->nb[1] = total_len * sizeof(ggml_fp16_t);
    causal_mask->nb[3] = causal_mask->nb[2] = causal_mask->ne[1] * causal_mask->nb[1];

    auto& position_ids = worker->position_ids;
    position_ids->ne[0] = n_tokens;

    auto& gf = worker->gf;
    auto& llm_input = worker->llm_input;
    auto& llm_probs = worker->llm_probs;

    auto ctx0 = worker->ctx0.get();
    auto& llm = cv3_shared->llm;
    ggml_reset(ctx0);
    ggml_backend_sched_reset(worker->sched.get());

    ++worker->stage_round.llm_prefill_builds;
    gf = ggml_new_graph(ctx0);
    llm_input = ggml_new_tensor_2d(
        ctx0,
        type,
        llm.speech_embedding_weight->ne[0],
        n_tokens);
    llm_probs = nullptr;

    ggml_tensor* emb_pos = nullptr;
    auto hidden_states = llm_input;
    if (type != GGML_TYPE_F32)
    {
        emb_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_output(emb_pos);
        hidden_states = ggml_get_rows(ctx0, llm_input, emb_pos);
    }

    auto num_attention_heads = llm.num_attention_heads;
    auto num_key_value_heads = llm.num_key_value_heads;
    for (auto end = static_cast<int>(llm.layers.size()), i = 0; i != end; ++i)
        hidden_states = build_qwen2_decoder_layer(
            llm.layers[i],
            ctx0, gf,
            hidden_states, position_ids, *kv_cache, causal_mask,
            llm.rope_theta,
            llm.rms_norm_eps,
            num_attention_heads, num_key_value_heads,
            i, i + 1 == end, shared->params.llm_use_flash_attn, force_f32_mask);

    build_probs_tail(worker, shared, cv3_shared, ctx0, gf, hidden_states);
    if (force_f32_mask & COSYVOICE_FORCE_F32_LLM)
        cosyvoice_force_graph_f32(gf);
    worker->llm_graph_precision_mask = force_f32_mask & cosyvoice_llm_precision_mask;

    causal_mask->buffer = nullptr;
    causal_mask->data = nullptr;
    set_graph_backend(gf, worker->sched.get(), worker->backend.get(), worker->cpu_backend.get());
    if (!ggml_backend_sched_alloc_graph(worker->sched.get(), gf))
    {
        worker->status = GGML_STATUS_ALLOC_FAILED;
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_ERROR, "failed to allocate the LLM graph.\n");
        return false;
    }
    build_causal_mask(reinterpret_cast<ggml_fp16_t*>(causal_mask->data), n_tokens, total_len);
    set_llm_tensor_async(worker, position_ids, shared->full_position_ids.get() + kv_cache->cur_len, 0, n_tokens * sizeof(int32_t));
    if (emb_pos)
        set_llm_tensor_async(worker, emb_pos, shared->full_position_ids.get(), 0, n_tokens * sizeof(int32_t));
    kv_cache->set_input_v_idxs(worker->backend.get(), shared->full_position_ids.get() + kv_cache->cur_len, n_tokens, n_tokens);
    set_llm_tensor_async(worker, llm_input, data, 0, ggml_nbytes(llm_input));
    kv_cache->cur_len += n_tokens;
    worker->status = ggml_backend_sched_graph_compute(worker->sched.get(), gf);
    if (worker->status == GGML_STATUS_SUCCESS)
    {
        fetch_llm_probs(worker, shared, cv3_shared);
        return true;
    }
    return false;
}

// Full forward pass over the given embedding rows without sampling: every
// layer (including the final layer) consumes all rows, then the output
// projection produces logits. The rows are processed on top of the current
// LLM KV-cache contents; callers replaying a suffix truncate the cache first
// and call again with the next slice for batches larger than n_batch.
bool cosyvoice_model_3::llm_full_forward(
    ggml_type type,
    const void* data,
    uint32_t n_tokens,
    float* logits_out,
    uint64_t logits_capacity,
    uint32_t* n_vocab)
{
    const auto& llm = cv3_shared->llm;
    const auto vocab = static_cast<uint32_t>(llm.llm_decoder.weight->ne[1]);
    if (n_vocab)
        *n_vocab = vocab;
    if (!data || n_tokens == 0)
        return false;
    if (logits_out && logits_capacity < static_cast<uint64_t>(n_tokens) * vocab)
        return false;

    const auto force_f32_mask = shared->force_f32_mask.load(std::memory_order_relaxed);
    auto* kv_cache = &worker->llm_kv_cache;

    const auto total_len = n_tokens + kv_cache->cur_len;
    if (total_len > shared->params.n_max_seq - 1) return false;
    if (n_tokens > shared->params.n_batch) return false;

    auto* ctx0 = worker->ctx0.get();
    ggml_reset(ctx0);
    ggml_backend_sched_reset(worker->sched.get());

    ++worker->stage_round.llm_prefill_builds;
    auto& gf = worker->gf;
    auto& llm_input = worker->llm_input;
    worker->llm_probs = nullptr;
    gf = ggml_new_graph(ctx0);
    llm_input = ggml_new_tensor_2d(ctx0, type, llm.speech_embedding_weight->ne[0], n_tokens);

    ggml_tensor* emb_pos = nullptr;
    auto* hidden_states = llm_input;
    if (type != GGML_TYPE_F32)
    {
        emb_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_output(emb_pos);
        hidden_states = ggml_get_rows(ctx0, llm_input, emb_pos);
    }

    auto* causal_mask = worker->causal_mask;
    causal_mask->ne[0] = total_len;
    causal_mask->ne[1] = n_tokens;
    causal_mask->nb[1] = total_len * sizeof(ggml_fp16_t);
    causal_mask->nb[3] = causal_mask->nb[2] = causal_mask->ne[1] * causal_mask->nb[1];

    auto& position_ids = worker->position_ids;
    position_ids->ne[0] = n_tokens;

    const auto num_attention_heads = llm.num_attention_heads;
    const auto num_key_value_heads = llm.num_key_value_heads;
    const int n_layers = static_cast<int>(llm.layers.size());
    for (int i = 0; i != n_layers; ++i)
        hidden_states = build_qwen2_decoder_layer(
            llm.layers[i],
            ctx0, gf,
            hidden_states, position_ids, *kv_cache, causal_mask,
            llm.rope_theta,
            llm.rms_norm_eps,
            num_attention_heads, num_key_value_heads,
            i, /*last_token_only=*/false, shared->params.llm_use_flash_attn, force_f32_mask);

    hidden_states = llm.norm.build_cgraph(ctx0, hidden_states, llm.rms_norm_eps);
    auto* logits = llm.llm_decoder.build_cgraph(ctx0, hidden_states);
    ggml_build_forward_expand(gf, logits);
    if (force_f32_mask & COSYVOICE_FORCE_F32_LLM)
        cosyvoice_force_graph_f32(gf);
    worker->llm_graph_precision_mask = force_f32_mask & cosyvoice_llm_precision_mask;

    causal_mask->buffer = nullptr;
    causal_mask->data = nullptr;
    set_graph_backend(gf, worker->sched.get(), worker->backend.get(), worker->cpu_backend.get());
    if (!ggml_backend_sched_alloc_graph(worker->sched.get(), gf))
    {
        worker->status = GGML_STATUS_ALLOC_FAILED;
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_ERROR, "failed to allocate the LLM replay graph.\n");
        return false;
    }
    build_causal_mask(reinterpret_cast<ggml_fp16_t*>(causal_mask->data), n_tokens, total_len);
    set_llm_tensor_async(worker, position_ids, shared->full_position_ids.get() + kv_cache->cur_len, 0, n_tokens * sizeof(int32_t));
    if (emb_pos)
        set_llm_tensor_async(worker, emb_pos, shared->full_position_ids.get(), 0, n_tokens * sizeof(int32_t));
    kv_cache->set_input_v_idxs(worker->backend.get(), shared->full_position_ids.get() + kv_cache->cur_len, n_tokens, n_tokens);
    set_llm_tensor_async(worker, llm_input, data, 0, ggml_nbytes(llm_input));
    kv_cache->cur_len += n_tokens;

    worker->status = ggml_backend_sched_graph_compute(worker->sched.get(), gf);
    if (worker->status != GGML_STATUS_SUCCESS)
        return false;

    if (logits_out)
        ggml_backend_tensor_get(logits, logits_out, 0, ggml_nbytes(logits));
    return true;
}

bool cosyvoice_model_3::llm_decode(ggml_type type, const void* data)
{
    const auto force_f32_mask = shared->force_f32_mask.load(std::memory_order_relaxed);
    auto kv_cache = &worker->llm_kv_cache;
    if (kv_cache->cur_len + 1 > shared->params.n_max_seq) return false;

    auto& position_ids = worker->position_ids;
    position_ids->ne[0] = 1;

    auto& gf = worker->gf;
    auto& llm_input = worker->llm_input;
    auto& llm_probs = worker->llm_probs;
    if (gf && llm_input && llm_probs
        && llm_input->type == type && 1 == llm_input->ne[1]
        && kv_cache->can_reuse()
        && worker->llm_graph_precision_mask == (force_f32_mask & cosyvoice_llm_precision_mask))
    {
        set_llm_tensor_async(worker, position_ids, shared->full_position_ids.get() + kv_cache->cur_len, 0, sizeof(int32_t));
        set_llm_tensor_async(worker, llm_input, data, 0, ggml_nbytes(llm_input));
        kv_cache->shift_kv_node_pos(1);
    }
    else
    {
        ++worker->stage_round.llm_decode_builds;
        auto ctx0 = worker->ctx0.get();
        auto& llm = cv3_shared->llm;
        ggml_reset(ctx0);
        ggml_backend_sched_reset(worker->sched.get());

        gf = ggml_new_graph(ctx0);
        llm_input = ggml_new_tensor_1d(
            ctx0,
            type,
            llm.speech_embedding_weight->ne[0]);
        llm_probs = nullptr;

        ggml_tensor* emb_pos = nullptr;
        auto hidden_states = llm_input;
        if (type != GGML_TYPE_F32)
        {
            emb_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
            ggml_set_output(emb_pos);
            hidden_states = ggml_get_rows(ctx0, llm_input, emb_pos);
        }

        auto num_attention_heads = llm.num_attention_heads;
        auto num_key_value_heads = llm.num_key_value_heads;
        for (auto end = static_cast<int>(llm.layers.size()), i = 0; i != end; ++i)
            hidden_states = build_qwen2_decoder_layer(
                llm.layers[i],
                ctx0, gf,
                hidden_states, position_ids, *kv_cache, nullptr,
                llm.rope_theta,
                llm.rms_norm_eps,
                num_attention_heads, num_key_value_heads,
                i, false, shared->params.llm_use_flash_attn, force_f32_mask);

        build_probs_tail(worker, shared, cv3_shared, ctx0, gf, hidden_states);
        if (force_f32_mask & COSYVOICE_FORCE_F32_LLM)
            cosyvoice_force_graph_f32(gf);
        worker->llm_graph_precision_mask = force_f32_mask & cosyvoice_llm_precision_mask;

        if (!ggml_backend_sched_alloc_graph(worker->sched.get(), gf))
        {
            worker->status = GGML_STATUS_ALLOC_FAILED;
            cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_ERROR, "failed to allocate the LLM graph.\n");
            return false;
        }
        set_llm_tensor_async(worker, position_ids, shared->full_position_ids.get() + kv_cache->cur_len, 0, sizeof(int32_t));
        if (emb_pos)
            set_llm_tensor_async(worker, emb_pos, shared->full_position_ids.get(), 0, sizeof(int32_t));
        kv_cache->set_input_v_idxs(worker->backend.get(), shared->full_position_ids.get() + kv_cache->cur_len, 1, 1);
        set_llm_tensor_async(worker, llm_input, data, 0, ggml_nbytes(llm_input));
        ++kv_cache->cur_len;
    }

    worker->status = ggml_backend_sched_graph_compute(worker->sched.get(), gf);
    if (worker->status == GGML_STATUS_SUCCESS)
    {
        fetch_llm_probs(worker, shared, cv3_shared);
        return true;
    }
    return false;
}



void cosyvoice_model_3::llm_prepare_probs(bool allow_stop_tokens)
{
    GGML_ASSERT(worker->llm_probs);
    GGML_ASSERT(worker->nucleus_raw);

    // Always rebuild the nucleus from the immutable top-k snapshot of the last
    // computed logits. Filtering the already normalized nucleus in place would
    // re-apply top_p to values that sum to one, collapsing the distribution to a
    // single candidate whenever the first probability exceeds top_p.
    auto probs = reinterpret_cast<cosyvoice_llm_token_prob_t*>(worker->nucleus_probs.get());
    const auto raw_probs = reinterpret_cast<const cosyvoice_llm_token_prob_t*>(worker->nucleus_raw.get());
    int k = worker->config.sampling.top_k;
    memcpy(probs, raw_probs, static_cast<size_t>(k) * sizeof(*probs));

    const float top_p = worker->config.sampling.top_p;
    std::sort(probs, probs + k, [](const cosyvoice_llm_token_prob_t& a, const cosyvoice_llm_token_prob_t& b)
        { return a.prob > b.prob; });

    float p = 0.f;
    for (int i = 0; i != k; ++i)
    {
        if (!allow_stop_tokens && llm_is_stop_token(probs[i].token_id))
            probs[i].prob = 0.f;
        p += probs[i].prob;
        if (p >= top_p)
        {
            k = i + 1;
            break;
        }
    }

    if (p <= 0.f)
    {
        // Every candidate was masked (e.g. only stop tokens were available); keep
        // an empty nucleus so sampling fails instead of dividing by zero.
        worker->nucleus_probs_len = 0;
        return;
    }

    worker->nucleus_probs_len = k;
    for (int i = 0; i != k; ++i)
        probs[i].prob /= p;

    if (!allow_stop_tokens && !worker->raw_probs_masked)
    {
        auto vocab_probs = worker->probs.get();
        auto vocab_size = static_cast<uint32_t>(get_speech_token_embed_weight()->ne[1]);
        for (auto token_id : cv3_shared->stop_tokens)
            vocab_probs[token_id] = 0;

        const float sum = simd_dispatch<sum_kernel>(vocab_probs, vocab_size);
        simd_dispatch<div_kernel>(vocab_probs, vocab_size, sum);
        worker->raw_probs_masked = true;
    }
}

int cosyvoice_llm_sampler(
    cosyvoice_llm_token_prob_t* nucleus_probs,
    int k,
    float* probs,
    uint32_t size,
    const cosyvoice_sampling_params_t* sampling_params,
    int* accepted_tokens,
    uint32_t n_accepted_tokens,
    cosyvoice_worker_context* workers,
    uint32_t worker_no)
{
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float fallback_random = dist(workers[worker_no].sampler_rng);
    float nucleus_random = fallback_random;
    for (int i = 0; i != k; ++i)
    {
        nucleus_random -= nucleus_probs[i].prob;
        if (nucleus_random <= 0.0f)
        {
            int sampled_token = nucleus_probs[i].token_id;
            int repeat_count = 0;
            for (auto t : std::ranges::views::reverse(std::span(accepted_tokens, n_accepted_tokens)) | std::ranges::views::take(sampling_params->win_size))
                if (t == sampled_token)
                    ++repeat_count;
            if (repeat_count < sampling_params->win_size * sampling_params->tau_r) return sampled_token;

            for (i = 0; i != static_cast<int>(size); ++i)
            {
                fallback_random -= probs[i];
                if (fallback_random <= 0.0f)
                    return i;
            }
            break;
        }
    }
    return -1;
}
