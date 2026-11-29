#include "cosyvoice-internal.h"
#include "cosyvoice-model.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <format>
#include <stdexcept>
#include <vector>

namespace
{
struct prefill_stopped {};
}

bool cosyvoice_model_3::llm_job(const int* text, uint32_t text_len, cosyvoice_prompt_t prompt)
{
    llm_clear_accepted_tokens();
    return llm_job_ext(text, text_len, prompt, UINT32_MAX, nullptr);
}

// CosyVoice3-specific acceptance: append every sampled token to the raw LLM
// history, and mirror into the vocoder-emitted list with the FSQ silence
// filter applied (at most `cosyvoice_max_silent_run` consecutive silent
// tokens survive). Keeping the two lists separate is what lets the streaming
// loop report progress in vocoder tokens while `n > limit` stays in raw LLM
// tokens.
void cosyvoice_model_3::llm_accept_token(int token)
{
    worker->tokens.push_back(token);
    const bool silent = cv3_shared->silent_tokens.count(token) != 0;
    worker->silent_run = silent ? worker->silent_run + 1 : 0;
    if (worker->silent_run <= cosyvoice_max_silent_run)
        worker->emitted_tokens.push_back(token);
}

bool cosyvoice_model_3::llm_job_ext(const int* text, uint32_t text_len, cosyvoice_prompt_t prompt, uint32_t max_new_tokens, bool* final)
{
    use_count_guard _guard(this);
    const auto& params = shared->params;
    auto& sched = worker->sched;
    const auto& llm = cv3_shared->llm;
    auto& batch_buffer = worker->batch_buffer;
    auto& prompt_crc32 = worker->prompt_crc32;
    auto last_prompt_crc32 = prompt_crc32;
    bool stop_reached = false;
    bool callback_stopped = false;
    bool truncated = false;

    worker->stage_round = {};
    worker->stage_round.active = true;
    if (stage_timing_enabled())
        worker->stage_round_begin = ggml_time_us();
    const stage_mark prefill_mark;

    if (params.inference_buffer_policy == COSYVOICE_INFERENCE_BUFFER_POLICY_BALANCED)
    {
        ggml_backend_sched_reset(sched.get());
        if (!worker->llm_kv_cache.load_cache(worker->backend.get(), sched.get()))
        {
            cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_ERROR, "failed to load the LLM KV cache.\n");
            return false;
        }
    }

    try
    {
        const auto n_batch = params.n_batch;
        const auto speech_type = llm.speech_embedding_weight->type;
        const auto speech_row_size = static_cast<uint32_t>(llm.speech_embedding_weight->nb[1]);
        const auto speech_emb = reinterpret_cast<const char*>(llm.speech_embedding_weight->data);
        const auto token_emb = reinterpret_cast<const char*>(llm.embed_tokens_weight->data);
        const char* cur;
        uint32_t offset = 0;

        if (llm_get_n_accepted_tokens() == 0 || llm_get_kv_cache_len() == 0)
        {
            GGML_ASSERT(text);

            // Re-derive the vocoder-emitted list from the raw history so the
            // silent-run filter stays consistent with the accepted tokens even
            // when the fresh branch is entered with a warm token buffer (e.g.
            // after an external KV cache reset). For a truly fresh session this
            // is a no-op; the loop below then keeps both lists in sync via
            // llm_accept_token.
            worker->emitted_tokens.clear();
            worker->silent_run = 0;
            for (const int t : worker->tokens)
            {
                const bool silent = cv3_shared->silent_tokens.count(t) != 0;
                worker->silent_run = silent ? worker->silent_run + 1 : 0;
                if (worker->silent_run <= cosyvoice_max_silent_run)
                    worker->emitted_tokens.push_back(t);
            }

            const auto token_type = llm.embed_tokens_weight->type;
            const auto token_row_size = static_cast<uint32_t>(llm.embed_tokens_weight->nb[1]);

            auto prefill_embedding = [&](const char* data, int token_id, uint32_t row_size, ggml_type type)
            {
                if (is_stop_requested())
                    throw prefill_stopped{};

                memcpy(batch_buffer.get() + offset++ * row_size, data + token_id * row_size, row_size);

                if (offset == n_batch)
                {
                    if (!llm_prefill(type, batch_buffer.get(), n_batch))
                        throw std::runtime_error("Failed to prefill LLM KV cache.\n");
                    offset = 0;
                }
            };

            if (llm_get_kv_cache_len() == 0)
            {
                if (speech_type == token_type)
                    prefill_embedding(speech_emb, llm.sos_token_id, speech_row_size, speech_type);
                else
                    llm_prefill(speech_type, speech_emb + llm.sos_token_id * speech_row_size, 1);
            prefill_prompt:
                for (const auto& i : prompt->prompt_text)
                    prefill_embedding(token_emb, i, token_row_size, token_type);
                prompt_crc32 = prompt->prompt_crc32;

                if (params.strict_seed_mode && offset != 0)
                {
                    if (is_stop_requested())
                        throw prefill_stopped{};
                    if (!llm_prefill(token_type, batch_buffer.get(), offset))
                        throw std::runtime_error("Failed to prefill LLM KV cache.\n");
                    offset = 0;
                }
            }
            else if (prompt_crc32 != prompt->prompt_crc32
                || !llm_set_kv_cache_len(1 + static_cast<uint32_t>(prompt->prompt_text.size())))
            {
                // The first token is assumed to be the SOS token already stored in the KV cache.
                llm_set_kv_cache_len(1);
                goto prefill_prompt;
            }

            for (uint32_t i = 0; i != text_len; ++i)
                prefill_embedding(token_emb, text[i], token_row_size, token_type);

            if (token_type != speech_type)
            {
                if (offset != 0)
                {
                    if (is_stop_requested())
                        throw prefill_stopped{};
                    if (!llm_prefill(token_type, batch_buffer.get(), offset))
                        throw std::runtime_error("Failed to prefill LLM KV cache.\n");
                }
                offset = 0;
            }

            if (prompt->llm_prompt_speech_tokens.second != 0)
            {
                prefill_embedding(speech_emb, llm.task_token_id, speech_row_size, speech_type);

                const auto end = prompt->llm_prompt_speech_tokens.second - 1;
                for (uint32_t i = 0; i != end; ++i)
                    prefill_embedding(speech_emb, prompt->llm_prompt_speech_tokens.first[i], speech_row_size, speech_type);
                cur = speech_emb + prompt->llm_prompt_speech_tokens.first[end] * speech_row_size;
            }
            else cur = speech_emb + llm.task_token_id * speech_row_size;

            if (const auto n_acc = llm_get_n_accepted_tokens(); n_acc > 0)
            {
                const auto* acc_tokens = llm_get_accepted_tokens();
                const auto end = n_acc - 1;
                prefill_embedding(cur, 0, speech_row_size, speech_type);
                for (uint32_t i = 0; i < end; ++i)
                    prefill_embedding(speech_emb, acc_tokens[i], speech_row_size, speech_type);
                cur = speech_emb + acc_tokens[end] * speech_row_size;
            }

            // Prefill the remaining tokens together with `cur` (the input of
            // the first decode step) in a single fused pass that also computes
            // the logits of the next token.
            if (is_stop_requested())
                throw prefill_stopped{};
            memcpy(batch_buffer.get() + offset * speech_row_size, cur, speech_row_size);
            if (!llm_prefill_logits(speech_type, batch_buffer.get(), offset + 1))
                throw std::runtime_error("Failed to prefill LLM KV cache and compute logits.\n");
        }
        else
        {
            // Continue from existing KV cache — get last accepted token's embedding
            const auto last_token_id = llm_get_accepted_tokens()[llm_get_n_accepted_tokens() - 1];
            cur = speech_emb + last_token_id * speech_row_size;
            if (!llm_decode(speech_type, cur))
                throw std::runtime_error("Failed to decode LLM output.\n");
        }

        // First call: min/max from text input
        const auto min_len = static_cast<uint32_t>(text_len * worker->config.min_token_text_ratio);
        const auto max_len = static_cast<uint32_t>(text_len * worker->config.max_token_text_ratio);
        const uint32_t accepted_before = llm_get_n_accepted_tokens();
        // Widen before adding: accepted + UINT32_MAX would wrap for a continuation
        // that asks for "unlimited" new tokens.
        const uint64_t requested = static_cast<uint64_t>(accepted_before) + max_new_tokens;
        const auto limit = static_cast<uint32_t>(std::min<uint64_t>(requested, max_len));
        // max_new_tokens is the per-call (streaming chunk) budget; only the
        // text-length ratio cap is a hard truncation.
        const bool hard_cap = limit == max_len;

        // FSQ silent/breath filtering: llm_accept_token (overridden below) keeps a
        // running silent-run counter and mirrors tokens into emitted_tokens with
        // the ≤5-consecutive-silence filter applied. `n` in this loop counts raw
        // LLM steps, so `n > limit` still caps by sampled-token budget.

        worker->stage_round.llm_prefill_ms += prefill_mark.elapsed_ms();
        const stage_mark decode_mark;

        bool hit_limit = false;
        for (uint32_t n = llm_get_n_accepted_tokens();; ++n)
        {
            llm_prepare_probs(n > min_len);
            const auto token_id = llm_sample_token();
            if (token_id == -1)
                throw std::runtime_error("Failed to sample token from LLM output. This might be wrong with the model or caused by an issue with the sampling parameters.\n");
            if (n > min_len && llm_is_stop_token(token_id))
            {
                stop_reached = true;
                break;
            }

            // Every sampled token enters the model history (and the vocoder
            // filter inside llm_accept_token); there is no separate "excess
            // silence" fast path any more, so `n` and `tokens.size()` stay in
            // lockstep. The vocoder-emitted list is what advances per chunk.
            llm_accept_token(token_id);

            // Report the current vocoder-emitted count. Returning false stops
            // generation (like hitting a token budget) and keeps the tokens
            // accepted so far.
            if (!invoke_stage_callback(COSYVOICE_STAGE_LLM_TOKEN, static_cast<int32_t>(llm_get_n_emitted_tokens())))
            {
                callback_stopped = true;
                break;
            }

            if (is_stop_requested())
            {
                worker->llm_input = nullptr;
                cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_INFO, "LLM generation stopped by user.\n");
                if (params.builtin_sampler_rng_policy == COSYVOICE_BUILTIN_SAMPLER_RNG_POLICY_RESET_PER_SESSION)
                    reset_builtin_sampler_rng();
                return false;
            }

            if (n > limit)
            {
                hit_limit = true;
                break;
            }

            cur = speech_emb + token_id * speech_row_size;
            ++worker->stage_round.llm_decode_calls;
            if (!llm_decode(speech_type, cur))
                throw std::runtime_error("Failed to decode LLM output.\n");
        }

        truncated = hit_limit && hard_cap;
        if (truncated && !stop_reached && !callback_stopped && accepted_before < max_len)
        {
            auto message = std::format(
                "LLM reached the maximum token-to-text ratio ({} tokens); synthesis was truncated.\n",
                max_len);
            cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_WARN, message.c_str());
        }

        worker->stage_round.llm_decode_ms += decode_mark.elapsed_ms();
    }
    catch (const prefill_stopped&)
    {
        worker->llm_input = nullptr;
        // The KV cache holds a partial prompt. Drop it so the next job starts
        // from a clean state instead of appending to the partial prefill.
        llm_set_kv_cache_len(0);
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_INFO, "LLM prefill stopped by user.\n");
        if (params.builtin_sampler_rng_policy == COSYVOICE_BUILTIN_SAMPLER_RNG_POLICY_RESET_PER_SESSION)
            reset_builtin_sampler_rng();
        return false;
    }
    catch (const std::exception& e)
    {
        worker->llm_input = nullptr;
        llm_set_kv_cache_len(0);
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_ERROR, e.what());
        if (params.builtin_sampler_rng_policy == COSYVOICE_BUILTIN_SAMPLER_RNG_POLICY_RESET_PER_SESSION)
            reset_builtin_sampler_rng();
        return false;
    }

    const stage_mark epilogue_mark;
    worker->llm_input = nullptr;
    // Hard truncation by max_token_text_ratio is also a completion: no further
    // llm_job_ext call will produce useful audio, so signal it via `final` and
    // let the caller stop streaming. The WARN above tells the difference.
    const bool generation_complete = stop_reached || callback_stopped || truncated;
    if (final)
        *final = generation_complete;

    if (params.inference_buffer_policy == COSYVOICE_INFERENCE_BUFFER_POLICY_BALANCED && text != nullptr && max_new_tokens == UINT32_MAX && last_prompt_crc32 != prompt_crc32)
    {
        llm_set_kv_cache_len(1 + static_cast<uint32_t>(prompt->prompt_text.size()));
        llm_offload_kv_cache();
        if (worker->status != GGML_STATUS_SUCCESS) return false;
    }
    else if (params.inference_buffer_policy == COSYVOICE_INFERENCE_BUFFER_POLICY_BALANCED && max_new_tokens != UINT32_MAX && !generation_complete)
    {
        llm_offload_kv_cache();
        if (worker->status != GGML_STATUS_SUCCESS) return false;
    }

    // Reset RNG on stop (matches non-streaming behavior)
    if (stop_reached && params.builtin_sampler_rng_policy == COSYVOICE_BUILTIN_SAMPLER_RNG_POLICY_RESET_PER_SESSION)
        reset_builtin_sampler_rng();

    worker->stage_round.llm_epilogue_ms += epilogue_mark.elapsed_ms();

    return true;
}
