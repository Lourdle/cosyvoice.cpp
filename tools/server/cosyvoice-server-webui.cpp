#include "cosyvoice-server.h"
#include "resource.h"
#include "tool_common_cosyvoice.h"
#include "common.h"

#include <ggml-backend.h>

#include <atomic>
#include <format>
#include <memory>
#include <string>
#include <vector>

#ifndef COSYVOICE_NO_AUDIO
    #include "cosyvoice-audio.h"
#endif

#ifndef COSYVOICE_NO_FRONTEND
    #include "cosyvoice-frontend.h"
#endif

#ifndef COSYVOICE_USE_PCH
import nlohmann_json;
import httplib;
#endif

#include "server_common.h"

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static std::string get_cookie_value(const Request& req, const std::string& name)
{
    const auto cookie_header = req.get_header_value("Cookie");
    if (cookie_header.empty())
        return {};

    size_t start = 0;
    while (start < cookie_header.size())
    {
        auto end = cookie_header.find(';', start);
        auto part = cookie_header.substr(start, end - start);

        // Trim leading/trailing spaces
        while (!part.empty() && part.front() == ' ')
            part.erase(0, 1);
        while (!part.empty() && part.back() == ' ')
            part.pop_back();

        auto eq = part.find('=');
        if (eq != std::string::npos)
        {
            auto key = part.substr(0, eq);
            auto val = part.substr(eq + 1);
            if (key == name)
                return val;
        }

        if (end == std::string::npos)
            break;
        start = end + 1;
    }
    return {};
}

// ---------------------------------------------------------------------------
// Dynamic speaker registration (helpers called from route handlers)
// ---------------------------------------------------------------------------

static bool parse_force_f32_json_value(const nlohmann::json& value, uint32_t* result)
{
    if (value.is_string())
        return parse_force_f32_mask_arg(value.get<std::string>(), result);

    uint32_t mask = 0;
    if (value.is_number_unsigned())
    {
        const uint64_t v = value.get<uint64_t>();
        if (v > UINT32_MAX)
            return false;
        mask = static_cast<uint32_t>(v);
    }
    else if (value.is_number_integer())
    {
        const int64_t v = value.get<int64_t>();
        if (v < 0 || v > static_cast<int64_t>(UINT32_MAX))
            return false;
        mask = static_cast<uint32_t>(v);
    }
    else
        return false;

    if ((mask & ~COSYVOICE_FORCE_F32_ALL) != 0)
        return false;
    *result = mask;
    return true;
}

static bool register_speaker_from_gguf(
    server_runtime& runtime,
    const std::string& name,
    const std::string& path)
{
    if (runtime.model_slots.empty())
        return false;

    auto model_ctx = runtime.model_slots[0].get();

    cosyvoice_prompt_speech_handle ps(cosyvoice_prompt_speech_load_from_file(path.c_str()));
    if (!ps)
        return false;

    cosyvoice_prompt_handle prompt(cosyvoice_prompt_init_from_prompt_speech(model_ctx, ps.get()));
    if (!prompt)
        return false;

    cosyvoice_tts_context_handle session(cosyvoice_tts_context_new(model_ctx, prompt.get()));
    if (!session)
        return false;

    // Apply TTS context settings from server defaults
#ifndef COSYVOICE_NO_ICU
    cosyvoice_tts_context_set_text_normalization_enabled(session.get(), runtime.text_normalization_enabled);
#endif
    cosyvoice_tts_context_set_split_text_enabled(session.get(), runtime.split_text_enabled);
    cosyvoice_tts_context_set_fast_split_text_enabled(session.get(), runtime.fast_split_text_enabled);
    cosyvoice_tts_context_set_fade_in_enabled(session.get(), runtime.fade_in_enabled);
    voice_runtime voice;
    voice.name         = name;
    voice.prompt_speech = std::move(ps);
    voice.prompt        = std::move(prompt);

    runtime.voice_names.push_back(name);
    runtime.voices.emplace(name, std::move(voice));
    runtime.voice_sessions[0].emplace_back(name, std::move(session));
    return true;
}

#ifndef COSYVOICE_NO_AUDIO
#ifndef COSYVOICE_NO_FRONTEND
static bool register_speaker_from_audio(
    server_runtime& runtime,
    const std::string& name,
    const std::string& prompt_text,
    const void* audio_data,
    size_t audio_size)
{
    if (runtime.model_slots.empty())
        return false;

    // Decode audio from memory
    using cosyvoice_audio_decoder_handle = std::unique_ptr<cosyvoice_audio_decoder, tool_deleter<cosyvoice_audio_decoder, &cosyvoice_audio_decoder_destroy>>;
    cosyvoice_audio_decoder_handle decoder(cosyvoice_audio_decoder_create());
    if (!decoder)
        return false;

    if (!cosyvoice_audio_decoder_decode(decoder.get(), audio_data, static_cast<uint32_t>(audio_size)))
        return false;

    float* audio_float = nullptr;
    uint32_t audio_length = 0;
    uint32_t audio_sample_rate = 0;
    cosyvoice_audio_decoder_get_decoded_data(decoder.get(), &audio_float, &audio_length, &audio_sample_rate);
    if (!audio_float || audio_length == 0 || audio_sample_rate == 0)
        return false;

    // Use pre-loaded frontend if available, otherwise load on-the-fly
    cosyvoice_frontend_context_t frontend = runtime.frontend_ctx.get();
    bool own_frontend = false;
    if (!frontend)
    {
        frontend = cosyvoice_frontend_load_from_files(
            runtime.speech_tokenizer.c_str(),
            runtime.campplus.c_str());
        if (!frontend)
            return false;
        own_frontend = true;
    }

    // Extract prompt speech
    cosyvoice_prompt_speech_handle ps(
        cosyvoice_frontend_prompt_speech(
            frontend,
            audio_float,
            audio_length,
            audio_sample_rate,
            prompt_text.c_str()));

    if (own_frontend)
        cosyvoice_frontend_free(frontend);

    if (!ps)
        return false;

    // Create prompt from extracted features
    auto model_ctx = runtime.model_slots[0].get();
    cosyvoice_prompt_handle prompt(cosyvoice_prompt_init_from_prompt_speech(model_ctx, ps.get()));
    if (!prompt)
        return false;

    cosyvoice_tts_context_handle session(cosyvoice_tts_context_new(model_ctx, prompt.get()));
    if (!session)
        return false;

    voice_runtime voice;
    voice.name          = name;
    voice.prompt_speech = std::move(ps);
    voice.prompt        = std::move(prompt);

    runtime.voice_names.push_back(name);
    runtime.voices.emplace(name, std::move(voice));
    runtime.voice_sessions[0].emplace_back(name, std::move(session));
    return true;
}
#endif // !COSYVOICE_NO_FRONTEND
#endif // !COSYVOICE_NO_AUDIO

// ---------------------------------------------------------------------------
// Route handlers - WebUI mode
// ---------------------------------------------------------------------------

int cosyvoice_server_webui_run(server_runtime& runtime)
{
    Server server;
    // Use default task queue (no explicit override)

    server.set_exception_handler([](const Request&, Response& res, std::exception_ptr ep)
    {
        (void)ep;
        res.status = 500;

        static const char json[] = R"({"error":"Internal server error"})";
        res.set_content(json, "application/json");
    });

    // ---- Pre-routing auth handler (checks cookie for WebUI, Bearer for API) ----
    server.set_pre_routing_handler([&runtime](const Request& req, Response& res) -> HandlerResponse
    {
        // No API key configured - no auth needed
        if (runtime.api_key.empty())
            return HandlerResponse::Unhandled;

        // Login endpoint is always accessible
        if (req.method == "POST" && req.path == "/api/auth/login")
            return HandlerResponse::Unhandled;

        // Health check is always accessible
        if (req.method == "GET" && req.path == "/ping")
            return HandlerResponse::Unhandled;

        // For OpenAI-compatible API paths (/v1/*), use Bearer token auth
        if (req.path.rfind("/v1/", 0) == 0 || req.path == "/healthz")
        {
            if (require_auth(req, runtime, res))
                return HandlerResponse::Unhandled;
            return HandlerResponse::Handled;
        }

        // Check auth cookie (WebUI)
        const std::string token = get_cookie_value(req, "cosyvoice_auth_token");
        if (!token.empty() && token == runtime.api_key)
            return HandlerResponse::Unhandled;

        // Not authenticated
        if (req.method == "GET" && req.path == "/")
        {
            // Serve the login page from embedded resource
            size_t size = 0;
            const void* data = server_resource_load(IDR_WEBUI_LOGIN_HTML, &size);
            if (data)
            {
                res.status = 200;
                res.set_content(std::string(static_cast<const char*>(data), size), "text/html; charset=utf-8");
            }
            else
            {
                res.status = 200;
                res.set_content("CosyVoice - Login page resource not found.", "text/plain");
            }
            return HandlerResponse::Handled;
        }

        // All other routes - 401
        res.status = 401;
        nlohmann::json err = {{"error", "Authentication required."}};
        res.set_content(err.dump(), "application/json");
        return HandlerResponse::Handled;
    });

    // ---- POST /api/auth/login - authenticate and set session cookie ----
    server.Post("/api/auth/login", [&runtime](const Request& req, Response& res)
    {
        nlohmann::json body;
        try { body = nlohmann::json::parse(req.body); }
        catch (...)
        {
            res.status = 400;
            nlohmann::json err = {{"error", "Invalid JSON body"}};
            res.set_content(err.dump(), "application/json");
            return;
        }

        const std::string key = body.value("api_key", "");
        if (key.empty() || key != runtime.api_key)
        {
            res.status = 401;
            nlohmann::json err = {{"error", "Invalid API key"}};
            res.set_content(err.dump(), "application/json");
            log_message(runtime.log_level, server_log_level::concise, "WEBUI",
                "Login failed: invalid API key from %s", req.remote_addr.c_str());
            return;
        }

        // Set session cookie (no Expires = session cookie, deleted when browser closes)
        res.set_header("Set-Cookie", "cosyvoice_auth_token=" + runtime.api_key + "; HttpOnly; SameSite=Lax; Path=/");
        nlohmann::json ok = {{"success", true}};
        res.status = 200;
        res.set_content(ok.dump(), "application/json");
        log_message(runtime.log_level, server_log_level::concise, "WEBUI",
            "Login successful from %s", req.remote_addr.c_str());
    });

    // ---- GET / - serve the WebUI HTML ----
    server.Get("/", [&runtime](const Request&, Response& res)
    {
        res.status = 200;

        size_t size = 0;
        const void* data = server_resource_load(IDR_WEBUI_HTML, &size);
        if (!data)
        {
            res.set_content("CosyVoice WebUI\nEmbedded resource not found.\n", "text/plain");
            return;
        }

        std::string html(static_cast<const char*>(data), size);

        // Build injected config
        nlohmann::json cfg;
        cfg["frontendModel"]   = runtime.frontend_model;
        cfg["speechTokenizer"] = runtime.speech_tokenizer;
        cfg["campplus"]        = runtime.campplus;
        cfg["apiKeyRequired"]  = !runtime.api_key.empty();
        cfg["modelLoaded"]     = !runtime.model_slots.empty();
        cfg["defaultMaxLlmLen"] = static_cast<uint32_t>(COSYVOICE_DEFAULT_LLM_MAX_SEQ_LEN);

        std::string script = "\n<script>window.__COSYVOICE_CONFIG__ = " + cfg.dump() + ";</script>\n";

        // Insert config before the external JS reference
        const std::string js_marker = "<script src=\"/cosyvoice-webui.js\">";
        const auto pos = html.find(js_marker);
        if (pos != std::string::npos)
            html.insert(pos, script);

        res.set_content(std::move(html), "text/html");
    });

    // ---- GET /cosyvoice-webui.css - serve embedded CSS ----
    server.Get("/cosyvoice-webui.css", [](const Request&, Response& res)
    {
        size_t size = 0;
        const void* data = server_resource_load(IDR_WEBUI_CSS, &size);
        if (!data)
        {
            res.status = 404;
            res.set_content("/* Not found */", "text/css");
            return;
        }
        res.status = 200;
        res.set_content(std::string(static_cast<const char*>(data), size), "text/css");
    });

    // ---- GET /cosyvoice-webui.js - serve embedded JavaScript ----
    server.Get("/cosyvoice-webui.js", [](const Request&, Response& res)
    {
        size_t size = 0;
        const void* data = server_resource_load(IDR_WEBUI_JS, &size);
        if (!data)
        {
            res.status = 404;
            res.set_content("// Not found", "application/javascript");
            return;
        }
        res.status = 200;
        res.set_content(std::string(static_cast<const char*>(data), size), "application/javascript");
    });

    // ---- Simple ping endpoint (always works) ----
    server.Get("/ping", [](const Request&, Response& res)
    {
        res.set_content("pong", "text/plain");
    });

    // ---- GET /backends - list available GGML backends ----
    server.Get("/backends", [](const Request&, Response& res)
    {
        nlohmann::json list = nlohmann::json::array();

        // "auto" pseudo-entry
        nlohmann::json auto_entry;
        auto_entry["name"]        = "auto";
        auto_entry["description"] = "Choose the best available backend automatically";
        list.push_back(auto_entry);

        size_t nd = ggml_backend_dev_count();
        for (size_t i = 0; i < nd; i++)
        {
            auto dev = ggml_backend_dev_get(i);
            struct ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev, &props);

            nlohmann::json entry;
            entry["name"]        = props.name ? props.name : "unknown";
            entry["description"] = props.description ? props.description : "";
            entry["has_device_id"] = props.device_id ? true : false;
            list.push_back(entry);
        }

        res.status = 200;
        res.set_content(list.dump(), "application/json");
    });

    // ---- GET /formats - list supported audio output formats ----
    server.Get("/formats", [](const Request&, Response& res)
    {
        nlohmann::json list = nlohmann::json::array();
        list.push_back("wav");
        list.push_back("pcm");
#ifndef COSYVOICE_NO_AUDIO
        // Query each format via the API (does NOT require an audio encoder)
        static const struct { const char* name; cosyvoice_audio_encoding_format_t fmt; } fmts[] = {
            {"mp3",  COSYVOICE_AUDIO_ENCODING_FORMAT_MP3},
            {"opus", COSYVOICE_AUDIO_ENCODING_FORMAT_OPUS},
            {"flac", COSYVOICE_AUDIO_ENCODING_FORMAT_FLAC},
            {"aac",  COSYVOICE_AUDIO_ENCODING_FORMAT_AAC},
            {"m4a",  COSYVOICE_AUDIO_ENCODING_FORMAT_M4A},
        };
        for (auto& f : fmts)
            if (cosyvoice_audio_encoding_format_supported(f.fmt))
                list.push_back(f.name);
#endif
        res.status = 200;
        res.set_content(list.dump(), "application/json");
    });

    // ---- GET /status - server status ----
    server.Get("/status", [&runtime](const Request&, Response& res)
    {
        // Use manual JSON building - avoids an issue with nlohmann::json in this handler
        std::string json = "{\"status\":\"ok\"";
        json += ",\"model_loaded\":";
        json += runtime.model_slots.empty() ? "false" : "true";
        json += ",\"model\":";
        if (runtime.model_slots.empty())
            json += "null";
        else
            json += "\"" + runtime.served_model_name + "\"";
        json += std::format(",\"sample_rate\":{}", runtime.sample_rate);
        json += ",\"strict_seed\":" + std::string(runtime.strict_seed_mode ? "true" : "false");
        if (!runtime.model_slots.empty())
        {
            cosyvoice_model_params_t actual_params;
            cosyvoice_get_model_params(runtime.model_slots.front().get(), &actual_params, sizeof(actual_params));
            json += std::format(",\"max_llm_len\":{}", actual_params.n_max_seq);
            json += ",\"k_cache_type\":\"" + kv_cache_type_to_string(actual_params.llm_k_cache_type) + "\"";
            json += ",\"v_cache_type\":\"" + kv_cache_type_to_string(actual_params.llm_v_cache_type) + "\"";
            json += ",\"buffer_policy\":\"" + std::string(inference_buffer_policy_to_string(actual_params.inference_buffer_policy)) + "\"";
            json += ",\"llm_use_flash_attn\":" + std::string(actual_params.llm_use_flash_attn ? "true" : "false");
            json += ",\"flow_use_flash_attn\":" + std::string(actual_params.flow_use_flash_attn ? "true" : "false");
            json += ",\"llm_weight_fusion\":" + std::string(actual_params.llm_weight_fusion ? "true" : "false");
            json += ",\"dit_weight_fusion\":" + std::string(actual_params.dit_weight_fusion ? "true" : "false");
            const uint32_t force_f32_mask = cosyvoice_get_force_f32_mask(runtime.model_slots.front().get());
            json += ",\"force_f32_mask\":\"" + force_f32_mask_to_string(force_f32_mask) + "\"";
            json += std::format(",\"force_f32_mask_value\":{}", force_f32_mask);
            auto arch = cosyvoice_get_architecture(runtime.model_slots.front().get());
            if (arch && *arch)
                json += ",\"model_arch\":\"" + std::string(arch) + "\"";
            json += std::format(",\"diffusion_steps\":{}", cosyvoice_get_diffusion_steps(runtime.model_slots.front().get()));
            json += std::format(",\"sched_reserve_frames\":{}", actual_params.sched_reserve_frames);
            if (actual_params.sched_reserve_frames != 0)
            {
                cosyvoice_memory_usage_t mem = {};
                cosyvoice_get_memory_usage(runtime.model_slots.front().get(), &mem);
                json += std::format(",\"sched_reserve_mib\":{:.1f}",
                    bytes_to_mib(mem.buffers + mem.cpu_buffers + mem.token2wav));
            }
            else
                json += ",\"sched_reserve_mib\":0";
        }
#if !defined(COSYVOICE_NO_FRONTEND)
        bool fe_avail = runtime.frontend_ctx ? true : false;
#else
        bool fe_avail = false;
#endif
        json += ",\"frontend_available\":" + std::string(fe_avail ? "true" : "false");
        json += ",\"speakers\":[";
        for (size_t i = 0; i < runtime.voice_names.size(); ++i)
        {
            if (i > 0) json += ",";
            json += "\"" + runtime.voice_names[i] + "\"";
        }
        json += "]}";

        res.status = 200;
        res.set_content(std::move(json), "application/json");
    });

    // ---- GET /speaker - list registered speakers ----
    server.Get("/speaker", [&runtime](const Request&, Response& res)
    {
        nlohmann::json payload = runtime.voice_names;
        res.status = 200;
        res.set_content(payload.dump(), "application/json");
    });

    // ---- POST /speaker - register a new speaker ----
    server.Post("/speaker", [&runtime](const Request& req, Response& res)
    {
        // Detect multipart vs JSON
        bool is_multipart = req.has_header("Content-Type") &&
            req.get_header_value("Content-Type").find("multipart/form-data") != std::string::npos;

        std::string type, name, path, text;

        if (is_multipart)
        {
            // ?type=extract (always extract when multipart)
            type = "extract";

            // Get form fields
            name = req.form.get_field("name");
            text = req.form.get_field("text");
        }
        else
        {
            // JSON body
            nlohmann::json body;
            try { body = nlohmann::json::parse(req.body); }
            catch (...)
            {
                res.status = 400;
                nlohmann::json err = {{"error", "Invalid JSON body"}};
                res.set_content(err.dump(), "application/json");
                return;
            }

            type = body.value("type", "gguf");
            name = body.value("name", "");
            path = body.value("path", "");
            text = body.value("text", "");
        }

        if (name.empty())
        {
            res.status = 400;
            nlohmann::json err = {{"error", "Missing 'name' field"}};
            res.set_content(err.dump(), "application/json");
            return;
        }

        // Check if name already exists
        if (runtime.voices.find(name) != runtime.voices.end())
        {
            res.status = 409;
            nlohmann::json err = {{"error", "Speaker '" + name + "' already exists"}};
            res.set_content(err.dump(), "application/json");
            return;
        }

        // Model must be loaded to register speakers
        if (runtime.model_slots.empty())
        {
            res.status = 503;
            nlohmann::json err = {{"error", "No model loaded. Start with --model to enable speaker registration."}};
            res.set_content(err.dump(), "application/json");
            return;
        }

        if (type == "gguf")
        {
            if (path.empty())
            {
                res.status = 400;
                nlohmann::json err = {{"error", "Missing 'path' field for gguf type"}};
                res.set_content(err.dump(), "application/json");
                return;
            }
            if (!register_speaker_from_gguf(runtime, name, path))
            {
                res.status = 500;
                nlohmann::json err = {{"error", "Failed to load prompt speech from: " + path}};
                res.set_content(err.dump(), "application/json");
                return;
            }
        }
        else if (type == "extract")
        {
#if !defined(COSYVOICE_NO_AUDIO) && !defined(COSYVOICE_NO_FRONTEND)
            if (!req.form.has_file("audio"))
            {
                res.status = 400;
                nlohmann::json err = {{"error", "Missing 'audio' file in multipart upload"}};
                res.set_content(err.dump(), "application/json");
                return;
            }

            // Get the uploaded file data
            const auto& audio_entry = *req.form.files.find("audio");
            const auto& audio_formdata = audio_entry.second;
            if (!register_speaker_from_audio(
                    runtime, name, text,
                    audio_formdata.content.data(), audio_formdata.content.size()))
            {
                res.status = 500;
                nlohmann::json err = {{"error", "Failed to extract speaker features from audio"}};
                res.set_content(err.dump(), "application/json");
                return;
            }
#else
            (void)text;
            res.status = 501;
            nlohmann::json err = {{"error",
                "Audio extraction is not available. "
                "This build has COSYVOICE_NO_AUDIO or COSYVOICE_NO_FRONTEND defined."}};
            res.set_content(err.dump(), "application/json");
            return;
#endif
        }
        else
        {
            res.status = 400;
            nlohmann::json err = {{"error", "Unknown type '" + type + "'. Use 'gguf' or 'extract'."}};
            res.set_content(err.dump(), "application/json");
            return;
        }

        nlohmann::json ok = {{"success", true}, {"name", name}};
        res.status = 200;
        res.set_content(ok.dump(), "application/json");
        log_message(runtime.log_level, server_log_level::concise, "WEBUI",
            "Speaker registered: %s (type=%s, total=%zu)", name.c_str(), type.c_str(), runtime.voice_names.size());
    });

    // ---- DELETE /speaker/<name> - remove a speaker ----
    server.Delete(R"(/speaker/(.*))", [&runtime](const Request& req, Response& res)
    {
        std::string name = req.matches[1];

        auto it = runtime.voices.find(name);
        if (it == runtime.voices.end())
        {
            res.status = 404;
            nlohmann::json err = {{"error", "Speaker '" + name + "' not found"}};
            res.set_content(err.dump(), "application/json");
            return;
        }

        // Remove from voices map
        runtime.voices.erase(it);

        // Remove from voice_names
        for (auto nit = runtime.voice_names.begin(); nit != runtime.voice_names.end(); ++nit)
        {
            if (*nit == name)
            {
                runtime.voice_names.erase(nit);
                break;
            }
        }

        // Remove from sessions
        for (auto& sessions : runtime.voice_sessions)
        {
            for (auto sit = sessions.begin(); sit != sessions.end(); ++sit)
            {
                if (sit->first == name)
                {
                    sessions.erase(sit);
                    break;
                }
            }
        }

        nlohmann::json ok = {{"success", true}};
        res.status = 200;
        res.set_content(ok.dump(), "application/json");
        log_message(runtime.log_level, server_log_level::concise, "WEBUI",
            "Speaker removed: %s (remaining=%zu)", name.c_str(), runtime.voice_names.size());
    });

    // ---- POST /speaker/save - save speaker prompt speech to a server-side path ----
    server.Post("/speaker/save", [&runtime](const Request& req, Response& res)
    {
        nlohmann::json body;
        try { body = nlohmann::json::parse(req.body); }
        catch (...)
        {
            res.status = 400;
            nlohmann::json err = {{"error", "Invalid JSON body"}};
            res.set_content(err.dump(), "application/json");
            return;
        }

        std::string name = body.value("name", "");
        std::string path = body.value("path", "");
        if (name.empty())
        {
            res.status = 400;
            nlohmann::json err = {{"error", "Missing 'name' field"}};
            res.set_content(err.dump(), "application/json");
            return;
        }
        if (path.empty())
        {
            res.status = 400;
            nlohmann::json err = {{"error", "Missing 'path' field"}};
            res.set_content(err.dump(), "application/json");
            return;
        }

        auto it = runtime.voices.find(name);
        if (it == runtime.voices.end())
        {
            res.status = 404;
            nlohmann::json err = {{"error", "Speaker '" + name + "' not found"}};
            res.set_content(err.dump(), "application/json");
            return;
        }

        if (!cosyvoice_prompt_speech_save_to_file(it->second.prompt_speech.get(), path.c_str()))
        {
            res.status = 500;
            nlohmann::json err = {{"error", "Failed to save prompt speech to: " + path}};
            res.set_content(err.dump(), "application/json");
            return;
        }

        nlohmann::json ok = {{"success", true}, {"path", path}};
        res.status = 200;
        res.set_content(ok.dump(), "application/json");
        log_message(runtime.log_level, server_log_level::concise, "WEBUI",
            "Speaker prompt speech saved: %s -> %s", name.c_str(), path.c_str());
    });

    server.Post("/tts", [&runtime](const Request& req, Response& res)
    {
        request_log_context log_ctx = make_request_log_context(req, "/tts");
        log_request_start(runtime.log_level, log_ctx);

        // Parse JSON body
        nlohmann::json body;
        try { body = nlohmann::json::parse(req.body); }
        catch (...)
        {
            res.status = 400;
            nlohmann::json err = {{"error", "Invalid JSON body"}};
            res.set_content(err.dump(), "application/json");
            log_request_done(runtime.log_level, log_ctx, request_log_status::bad_request, res.status, 0, res.body.size(), "invalid_json");
            return;
        }

        // Validate
        if (runtime.model_slots.empty())
        {
            res.status = 503;
            nlohmann::json err = {{"error", "No model loaded"}};
            res.set_content(err.dump(), "application/json");
            log_request_done(runtime.log_level, log_ctx, request_log_status::failed, res.status, 0, res.body.size(), "no_model");
            return;
        }

        // Track this request as in-flight so /tts/stop and /model/unload can
        // stop it and wait for it to finish before releasing model resources.
        auto tts_scope = std::make_shared<tts_request_scope>(runtime);

        const std::string text  = body.value("input", body.value("text", ""));
        if (text.empty())
        {
            res.status = 400;
            nlohmann::json err = {{"error", "Missing 'text' or 'input' field"}};
            res.set_content(err.dump(), "application/json");
            log_request_done(runtime.log_level, log_ctx, request_log_status::bad_request, res.status, 0, res.body.size(), "missing_text");
            return;
        }

        const std::string voice = body.value("voice", "");
        if (voice.empty())
        {
            res.status = 400;
            nlohmann::json err = {{"error", "Missing 'voice' field"}};
            res.set_content(err.dump(), "application/json");
            log_request_done(runtime.log_level, log_ctx, request_log_status::bad_request, res.status, 0, res.body.size(), "missing_voice");
            return;
        }

        auto voice_it = runtime.voices.find(voice);
        if (voice_it == runtime.voices.end())
        {
            res.status = 400;
            nlohmann::json err = {{"error", "Unknown voice '" + voice + "'. Available: " + join_strings(runtime.voice_names, ", ")}};
            res.set_content(err.dump(), "application/json");
            log_request_done(runtime.log_level, log_ctx, request_log_status::bad_request, res.status, 0, res.body.size(), "unknown_voice");
            return;
        }

        // Get TTS context using shared inline helper (WebUI: slot 0)
        cosyvoice_tts_context_t tts_ctx = get_slot_voice_session(runtime, 0, voice);
        if (!tts_ctx)
        {
            res.status = 500;
            nlohmann::json err = {{"error", "TTS context not initialized for voice '" + voice + "'"}};
            res.set_content(err.dump(), "application/json");
            log_request_done(runtime.log_level, log_ctx, request_log_status::failed, res.status, 0, res.body.size(), "no_tts_ctx");
            return;
        }

        // Fill request context fields for detailed logging
        log_ctx.voice = voice;
        log_ctx.response_format = body.value("format", "wav");
        log_ctx.has_instructions = body.contains("instructions") || body.contains("instruction");
        log_ctx.has_seed = body.contains("seed");
        if (log_ctx.has_seed)
            log_ctx.seed = body["seed"].get<uint32_t>();
        log_ctx.stream = body.value("stream", false);
        log_request_details(runtime.log_level, log_ctx);

        // Speed
        float speed = body.value("speed", 1.0f);
        if (speed <= 0.0f) speed = 1.0f;

        // Chunk tokens (applied before streaming/blocking either way)
        if (body.contains("chunk_tokens"))
        {
            uint32_t ct = body["chunk_tokens"].get<uint32_t>();
            if (ct > 0)
                cosyvoice_set_chunk_tokens(runtime.model_slots[0].get(), ct);
        }
        else if (runtime.has_chunk_tokens)
            cosyvoice_set_chunk_tokens(runtime.model_slots[0].get(), runtime.chunk_tokens);

        // Apply TTS context flags (optional overrides per request)
        if (body.contains("fade_in"))
            cosyvoice_tts_context_set_fade_in_enabled(tts_ctx, body["fade_in"].get<bool>());
        if (body.contains("text_normalization"))
            cosyvoice_tts_context_set_text_normalization_enabled(tts_ctx, body["text_normalization"].get<bool>());
        if (body.contains("split_text"))
            cosyvoice_tts_context_set_split_text_enabled(tts_ctx, body["split_text"].get<bool>());
        if (body.contains("fast_split"))
            cosyvoice_tts_context_set_fast_split_text_enabled(tts_ctx, body["fast_split"].get<bool>());

        // Apply generation overrides (shared function)
        uint32_t applied_seed = 0;
        {
            auto model_ctx = runtime.model_slots[0].get();

            generation_config_overrides go;
            if (body.contains("temperature")) { go.has_temperature = true; go.temperature = body["temperature"].get<float>(); }
            if (body.contains("top_k"))       { go.has_top_k = true; go.top_k = body["top_k"].get<int>(); }
            if (body.contains("top_p"))       { go.has_top_p = true; go.top_p = body["top_p"].get<float>(); }
            if (body.contains("win_size"))    { go.has_win_size = true; go.win_size = body["win_size"].get<int>(); }
            if (body.contains("tau_r"))       { go.has_tau_r = true; go.tau_r = body["tau_r"].get<float>(); }
            if (body.contains("seed"))        { go.has_seed = true; go.seed = body["seed"].get<uint32_t>(); }

            std::string gen_error;
            if (!apply_generation_overrides(go, runtime, model_ctx, &applied_seed, &gen_error))
            {
                res.status = 400;
                nlohmann::json err = {{"error", gen_error}};
                res.set_content(err.dump(), "application/json");
                log_request_done(runtime.log_level, log_ctx, request_log_status::bad_request, res.status, applied_seed, res.body.size(), "generation_override");
                return;
            }
        }

        // ---- Determine streaming vs blocking ----
        const bool stream = body.value("stream", false);
        const bool is_streaming = stream || runtime.stream;

        // Determine output format
        const std::string format_str = body.value("format", "wav");
        auto fmt = parse_response_format(format_str);
        if (fmt == response_audio_format::unknown)
            fmt = response_audio_format::wav;

        const std::string mode         = body.value("mode", "auto");
        const std::string instructions = body.value("instructions", body.value("instruction", ""));

        // ---- Streaming path ----
        if (is_streaming)
        {
            auto content_type = response_format_to_content_type(fmt);
            // Copy shared state needed inside the provider.
            // The provider runs AFTER the route handler returns, so any
            // reference to local variables is dangling — capture by value only.
            auto& rt = runtime;
            auto* vctx = tts_ctx;
            auto log_ctx_copy = log_ctx;
            auto text_copy    = text;      // value copy for provider
            auto instr_copy   = instructions; // value copy for provider
            auto conn_checker = req.is_connection_closed;  // copy the socket-checker function

            res.set_chunked_content_provider(content_type,
                [&rt, vctx, text_copy, instr_copy, speed, mode, fmt, log_ctx_copy, applied_seed, conn_checker, tts_scope]
                (size_t /*offset*/, DataSink& sink) -> bool
                {
                    auto model_ctx = get_slot_model_context(rt, 0);
                    connection_monitor mon(conn_checker, rt.stop_pool, model_ctx);

                    std::atomic<bool> aborted{false};
                    std::string stream_error;

                    streaming_callback_context cb_ctx;
                    cb_ctx.sink    = &sink;
                    cb_ctx.encoder = nullptr;
#ifndef COSYVOICE_NO_AUDIO
                    cb_ctx.encoder = rt.audio_encoder.get();
#endif
                    cb_ctx.format      = fmt;
                    cb_ctx.sample_rate = rt.sample_rate;
                    cb_ctx.error_out   = &stream_error;
                    cb_ctx.aborted     = &aborted;

                    auto stream_cb = [](const float* audio, uint32_t n, void* ud) -> bool
                    {
                        return stream_audio_chunk(static_cast<streaming_callback_context*>(ud), audio, n);
                    };

                    bool ok = false;
                    if (mode == "cross_lingual")
                        ok = cosyvoice_tts_cross_lingual_stream(vctx, text_copy.c_str(), speed, stream_cb, &cb_ctx);
                    else if (mode == "instruct" || (mode == "auto" && !instr_copy.empty()))
                        ok = cosyvoice_tts_instruct_stream(vctx, text_copy.c_str(), instr_copy.c_str(), speed, stream_cb, &cb_ctx);
                    else
                        ok = cosyvoice_tts_zero_shot_stream(vctx, text_copy.c_str(), speed, stream_cb, &cb_ctx);

                    mon.join();

                    // stream_audio_chunk attaches the WAV header to the first audio
                    // chunk, so a failure that yields no audio has written nothing.
                    // A hard failure (as opposed to a client abort) cancels the
                    // transfer, so a truncated synthesis is never read as complete.
                    if (!ok && !aborted)
                    {
                        log_request_done(rt.log_level, log_ctx_copy,
                            request_log_status::failed, 200, applied_seed, 0, "stream_tts_failed");
                        return false;
                    }

                    log_request_done(rt.log_level, log_ctx_copy,
                        request_log_status::ok, 200, applied_seed, 0, "stream_tts");
                    sink.done();
                    return true;
                },
                [](bool /*success*/) { /* resource releaser - no-op; tts_scope is owned by the provider capture */ });

            return;
        }

        // ---- Non-streaming (blocking) path ----
        {
            // Monitor client connection and stop generation if client disconnects
            cosyvoice_context_t ns_model_ctx = runtime.model_slots[0].get();
            connection_monitor mon([&req]{ return req.is_connection_closed(); }, runtime.stop_pool, ns_model_ctx);

            cosyvoice_generated_speech generated = {};
            bool ok = false;

            if (mode == "cross_lingual")
            {
                ok = cosyvoice_tts_cross_lingual(tts_ctx, text.c_str(), speed, &generated);
            }
            else if (mode == "instruct" || (mode == "auto" && !instructions.empty()))
            {
                ok = cosyvoice_tts_instruct(tts_ctx, text.c_str(), instructions.c_str(), speed, &generated);
            }
            else // "zero_shot" or "auto"
            {
                ok = cosyvoice_tts_zero_shot(tts_ctx, text.c_str(), speed, &generated);
            }

            mon.join();

            if (!ok || !generated.data || generated.length == 0)
            {
                res.status = 500;
                nlohmann::json err = {{"error", "TTS generation failed"}};
                res.set_content(err.dump(), "application/json");
                log_request_done(runtime.log_level, log_ctx, request_log_status::failed, res.status, applied_seed, res.body.size(), "generation_failed");
                return;
            }

            // Encode output using shared utilities
            std::string audio_payload;
            std::string encoding_error;
            if (!build_audio_payload(fmt, generated, runtime, &audio_payload, &encoding_error))
            {
                res.status = 500;
                nlohmann::json err = {{"error", "Audio encoding failed: " + encoding_error}};
                res.set_content(err.dump(), "application/json");
                log_request_done(runtime.log_level, log_ctx, request_log_status::failed, res.status, applied_seed, res.body.size(), "audio_encode_failed");
                return;
            }

            log_message(runtime.log_level, server_log_level::concise, "WEBUI",
                "TTS generated: voice=%s, text_len=%zu, format=%s, samples=%u",
                voice.c_str(), text.size(), format_str.c_str(), generated.length);

            res.status = 200;
            res.set_content(std::move(audio_payload), response_format_to_content_type(fmt));
            log_request_done(runtime.log_level, log_ctx, request_log_status::ok, res.status, applied_seed, audio_payload.size(), "tts");
        }
    });

    // ---- POST /tts/stop - stop the active TTS generation ----
    server.Post("/tts/stop", [&runtime](const Request&, Response& res)
    {
        if (runtime.model_slots.empty())
        {
            res.status = 409;
            nlohmann::json err = {{"error", "No model loaded"}};
            res.set_content(err.dump(), "application/json");
            return;
        }

        // Blocks until the active job (if any) has stopped
        cosyvoice_request_stop(runtime.model_slots[0].get());

        log_message(runtime.log_level, server_log_level::concise, "WEBUI",
            "TTS stop requested");

        nlohmann::json ok = {{"success", true}};
        res.status = 200;
        res.set_content(ok.dump(), "application/json");
    });

    // ---- GET /frontend/model - return frontend model paths ----
    server.Get("/frontend/model", [&runtime](const Request&, Response& res)
    {
        nlohmann::json payload;
        payload["speech_tokenizer"] = runtime.speech_tokenizer;
        payload["campplus"]         = runtime.campplus;
        res.status = 200;
        res.set_content(payload.dump(), "application/json");
    });

    // ---- PUT /frontend/model - update frontend model paths ----
    server.Put("/frontend/model", [&runtime](const Request& req, Response& res)
    {
        nlohmann::json body;
        try { body = nlohmann::json::parse(req.body); }
        catch (...)
        {
            res.status = 400;
            nlohmann::json err = {{"error", "Invalid JSON body"}};
            res.set_content(err.dump(), "application/json");
            return;
        }

        if (body.contains("speech_tokenizer"))
            runtime.speech_tokenizer = body["speech_tokenizer"].get<std::string>();
        if (body.contains("campplus"))
            runtime.campplus = body["campplus"].get<std::string>();

        nlohmann::json ok = {{"success", true}};
        res.status = 200;
        res.set_content(ok.dump(), "application/json");
    });

    // ---- POST /frontend/model/load - load ONNX frontend models into memory ----
#if !defined(COSYVOICE_NO_FRONTEND)
    server.Post("/frontend/model/load", [&runtime](const Request& req, Response& res)
    {
        nlohmann::json body;
        try { body = nlohmann::json::parse(req.body); }
        catch (...)
        {
            res.status = 400;
            nlohmann::json err = {{"error", "Invalid JSON body"}};
            res.set_content(err.dump(), "application/json");
            return;
        }

        std::string tokenizer_path = body.value("speech_tokenizer", runtime.speech_tokenizer);
        std::string campplus_path  = body.value("campplus", runtime.campplus);

        if (tokenizer_path.empty() || campplus_path.empty())
        {
            res.status = 400;
            nlohmann::json err = {{"error", "Both speech_tokenizer and campplus paths are required"}};
            res.set_content(err.dump(), "application/json");
            return;
        }

        auto frontend = cosyvoice_frontend_load_from_files(tokenizer_path.c_str(), campplus_path.c_str());
        if (!frontend)
        {
            res.status = 500;
            nlohmann::json err = {{"error", "Failed to load frontend ONNX models"}};
            res.set_content(err.dump(), "application/json");
            return;
        }

        runtime.frontend_ctx.reset(frontend);
        runtime.speech_tokenizer = tokenizer_path;
        runtime.campplus         = campplus_path;

        log_message(runtime.log_level, server_log_level::concise, "WEBUI",
            "Frontend ONNX models loaded: speech_tokenizer=%s, campplus=%s",
            runtime.speech_tokenizer.c_str(), runtime.campplus.c_str());

        nlohmann::json ok2 = {{"success", true}};
        res.status = 200;
        res.set_content(ok2.dump(), "application/json");
    });
#else
    server.Post("/frontend/model/load", [](const Request&, Response& res)
    {
        res.status = 501;
        nlohmann::json err = {{"error", "Frontend support is not available in this build (COSYVOICE_NO_FRONTEND)."}};
        res.set_content(err.dump(), "application/json");
    });
#endif

    // ---- POST /frontend/model/unload - unload ONNX frontend models ----
#if !defined(COSYVOICE_NO_FRONTEND)
    server.Post("/frontend/model/unload", [&runtime](const Request&, Response& res)
    {
        if (!runtime.frontend_ctx)
        {
            res.status = 409;
            nlohmann::json err2 = {{"error", "No frontend model is currently loaded."}};
            res.set_content(err2.dump(), "application/json");
            return;
        }

        runtime.frontend_ctx.reset();
        log_message(runtime.log_level, server_log_level::concise, "WEBUI",
            "Frontend ONNX models unloaded");

        nlohmann::json ok2 = {{"success", true}};
        res.status = 200;
        res.set_content(ok2.dump(), "application/json");
    });
#else
    server.Post("/frontend/model/unload", [](const Request&, Response& res)
    {
        res.status = 501;
        nlohmann::json err = {{"error", "Frontend support is not available in this build (COSYVOICE_NO_FRONTEND)."}};
        res.set_content(err.dump(), "application/json");
    });
#endif

    // ---- POST /model/load - dynamically load a GGUF model ----
    server.Post("/model/load", [&runtime](const Request& req, Response& res)
    {
        request_log_context log_ctx = make_request_log_context(req, "/model/load");
        log_request_start(runtime.log_level, log_ctx);

        // Must not already have a model loaded
        if (!runtime.model_slots.empty())
        {
            res.status = 409;
            nlohmann::json err = {{"error", "A model is already loaded. Unload it first via POST /model/unload."}};
            res.set_content(err.dump(), "application/json");
            log_request_done(runtime.log_level, log_ctx, request_log_status::bad_request, res.status, 0, res.body.size(), "model_loaded");
            return;
        }

        nlohmann::json body;
        try { body = nlohmann::json::parse(req.body); }
        catch (...)
        {
            res.status = 400;
            nlohmann::json err = {{"error", "Invalid JSON body"}};
            res.set_content(err.dump(), "application/json");
            log_request_done(runtime.log_level, log_ctx, request_log_status::bad_request, res.status, 0, res.body.size(), "invalid_json");
            return;
        }

        std::string model_path = body.value("model", "");
        if (model_path.empty())
        {
            res.status = 400;
            nlohmann::json err = {{"error", "Missing 'model' field"}};
            res.set_content(err.dump(), "application/json");
            log_request_done(runtime.log_level, log_ctx, request_log_status::bad_request, res.status, 0, res.body.size(), "missing_model");
            return;
        }

        std::string backend_type = body.value("backend", "auto");
        uint32_t    n_threads    = body.value("n_threads", 0u);

        // Select backend
        ggml_backend_t backend = nullptr;
        if (backend_type == "auto" || backend_type.empty())
            backend = ggml_backend_init_best();
        else
        {
            // Try matching by the full device name or backend name
            backend = ggml_backend_init_by_name(backend_type.c_str(), nullptr);

            // Fallback: iterate devices and try matching by name/description prefix
            if (!backend)
            {
                size_t nd = ggml_backend_dev_count();
                for (size_t i = 0; i < nd; i++)
                {
                    auto dev = ggml_backend_dev_get(i);
                    struct ggml_backend_dev_props props;
                    ggml_backend_dev_get_props(dev, &props);
                    if (props.name && (backend_type == props.name ||
                        (props.description && backend_type == props.description)))
                    {
                        backend = ggml_backend_dev_init(dev, nullptr);
                        break;
                    }
                }
            }
        }

        if (!backend)
        {
            res.status = 500;
            nlohmann::json err = {{"error", "Failed to initialize backend: " + backend_type}};
            res.set_content(err.dump(), "application/json");
            log_request_done(runtime.log_level, log_ctx, request_log_status::failed, res.status, 0, res.body.size(), "backend_init");
            return;
        }

        // Build model params with defaults
        cosyvoice_model_params_t params = {};
        params.dit_allow_kv_cache_fallback = true;
        cosyvoice_init_default_model_params(&params, sizeof(params));
        params.sched_reserve_frames = runtime.sched_reserve_frames;

        if (runtime.has_seed)
            params.seed = runtime.seed;
        params.n_workers = 1;
        bool strict_seed_mode = runtime.strict_seed_mode;
        if (body.contains("strict_seed_mode"))
            strict_seed_mode = body["strict_seed_mode"].get<bool>();
        params.strict_seed_mode = strict_seed_mode;

        // Apply optional advanced config from request
        if (body.contains("llm_kv_cache_type"))
        {
            cosyvoice_kv_cache_type_t kv_type;
            if (parse_kv_cache_type_arg(body["llm_kv_cache_type"].get<std::string>(), &kv_type))
                params.llm_kv_cache_type = kv_type;
        }
        if (body.contains("dit_kv_cache_type"))
        {
            cosyvoice_kv_cache_type_t kv_type;
            if (parse_kv_cache_type_arg(body["dit_kv_cache_type"].get<std::string>(), &kv_type))
                params.dit_kv_cache_type = kv_type;
        }
        if (body.contains("dit_kv_fixed_slots"))
        {
            uint32_t v = body["dit_kv_fixed_slots"].get<uint32_t>();
            params.dit_kv_fixed_slots = v;
        }
        if (body.contains("dit_kv_offloadable_slots"))
        {
            uint32_t v = body["dit_kv_offloadable_slots"].get<uint32_t>();
            params.dit_kv_offloadable_slots = v;
        }
        if (body.contains("dit_kv_actual_fixed_slots"))
        {
            uint32_t v = body["dit_kv_actual_fixed_slots"].get<uint32_t>();
            params.dit_kv_actual_fixed_slots = v;
        }
        if (body.contains("dit_kv_actual_offloadable_slots"))
        {
            uint32_t v = body["dit_kv_actual_offloadable_slots"].get<uint32_t>();
            params.dit_kv_actual_offloadable_slots = v;
        }
        if (body.contains("dit_kv_cache_length"))
        {
            uint32_t v = body["dit_kv_cache_length"].get<uint32_t>();
            params.dit_kv_cache_length = v;
        }
        if (body.contains("diffusion_steps"))
        {
            int v = body["diffusion_steps"].get<int>();
            params.diffusion_steps = v;
        }
        if (body.contains("inference_buffer_policy"))
        {
            cosyvoice_inference_buffer_policy_t policy;
            if (parse_inference_buffer_policy_arg(body["inference_buffer_policy"].get<std::string>(), &policy))
                params.inference_buffer_policy = policy;
        }
        if (body.contains("max_llm_len"))
        {
            uint32_t v = body["max_llm_len"].get<uint32_t>();
            if (v > 0) params.n_max_seq = v;
        }
        if (body.contains("llm_use_flash_attn"))
            params.llm_use_flash_attn = body["llm_use_flash_attn"].get<bool>();
        if (body.contains("flow_use_flash_attn"))
            params.flow_use_flash_attn = body["flow_use_flash_attn"].get<bool>();

        // Inherit the server startup weight-fusion defaults unless the request overrides them.
        bool llm_weight_fusion = runtime.llm_weight_fusion;
        if (body.contains("llm_weight_fusion"))
            llm_weight_fusion = body["llm_weight_fusion"].get<bool>();
        params.llm_weight_fusion = llm_weight_fusion;

        bool dit_weight_fusion = runtime.dit_weight_fusion;
        if (body.contains("dit_weight_fusion"))
            dit_weight_fusion = body["dit_weight_fusion"].get<bool>();
        params.dit_weight_fusion = dit_weight_fusion;

        // Inherit the server startup force-f32 default unless the request overrides it.
        uint32_t force_f32_mask = runtime.force_f32_mask;
        if (body.contains("force_f32_mask"))
        {
            if (!parse_force_f32_json_value(body["force_f32_mask"], &force_f32_mask))
            {
                res.status = 400;
                nlohmann::json err = {{"error", "Invalid 'force_f32_mask' value. Use none, default, all, a comma list of llm,flow,hift,attention,flash-attention, or a decimal/0x mask."}};
                res.set_content(err.dump(), "application/json");
                log_request_done(runtime.log_level, log_ctx, request_log_status::bad_request, res.status, 0, res.body.size(), "invalid_force_f32");
                return;
            }
        }

        // Load the model - check result FIRST, then store
        uint32_t chunk_tokens_val = 0;
        if (body.contains("chunk_tokens"))
            chunk_tokens_val = body["chunk_tokens"].get<uint32_t>();
        auto loaded_ctx = cosyvoice_load_model_ext(
            model_path.c_str(),
            &params,
            sizeof(params),
            backend,
            n_threads);

        if (!loaded_ctx)
        {
            res.status = 500;
            nlohmann::json err = {{"error", "Failed to load model: " + model_path}};
            res.set_content(err.dump(), "application/json");
            log_request_done(runtime.log_level, log_ctx, request_log_status::failed, res.status, 0, res.body.size(), "model_load_failed");
            return;
        }

        if (!cosyvoice_set_force_f32_mask(loaded_ctx, force_f32_mask))
        {
            cosyvoice_free(loaded_ctx);
            res.status = 400;
            nlohmann::json err = {{"error", "Invalid 'force_f32_mask' value."}};
            res.set_content(err.dump(), "application/json");
            log_request_done(runtime.log_level, log_ctx, request_log_status::bad_request, res.status, 0, res.body.size(), "invalid_force_f32");
            return;
        }

        runtime.model_slots.emplace_back(loaded_ctx);

        // Log model details
        {
            cosyvoice_model_params_t p;
            cosyvoice_get_model_params(loaded_ctx, &p, sizeof(p));
            const auto sched_info = p.sched_reserve_frames == 0
                ? std::string()
                : std::format(", sched reserve: {}", describe_sched_reserve(loaded_ctx, p.sched_reserve_frames));
            const auto force_f32_info = std::format("{} (0x{:X})",
                force_f32_mask_to_string(force_f32_mask), force_f32_mask);
            log_message(runtime.log_level, server_log_level::concise, "WEBUI",
                "Model loaded: %s (arch=%s, backend=%s, threads=%u, kv_cache_type=%s, buffer=%s, max_llm_len=%u, steps=%d, force_f32=%s)%s",
                model_path.c_str(),
                cosyvoice_get_architecture(loaded_ctx) ? cosyvoice_get_architecture(loaded_ctx) : "?",
                backend_type.c_str(),
                n_threads ? n_threads : (uint32_t)0,
                kv_cache_type_to_string(p.llm_kv_cache_type).c_str(),
                inference_buffer_policy_to_string(p.inference_buffer_policy),
                p.n_max_seq,
                cosyvoice_get_diffusion_steps(loaded_ctx),
                force_f32_info.c_str(),
                sched_info.c_str());
        }

        // Set served model name
        {
            auto arch = cosyvoice_get_architecture(runtime.model_slots.front().get());
            if (arch && *arch)
                runtime.served_model_name = arch;
            else
            {
                const auto last_sep = model_path.find_last_of("/\\");
                const size_t start = last_sep == std::string::npos ? 0 : last_sep + 1;
                const auto last_dot = model_path.find_last_of('.');
                const size_t end = (last_dot == std::string::npos || last_dot < start) ? model_path.size() : last_dot;
                runtime.served_model_name = (end <= start) ? "cosyvoice" : model_path.substr(start, end - start);
            }
        }

        // Sample rate
        runtime.sample_rate = cosyvoice_get_sample_rate(runtime.model_slots.front().get());

        // Save effective DiT KV cache params
        {
            cosyvoice_model_params_t effective;
            cosyvoice_get_model_params(loaded_ctx, &effective, sizeof(effective));
            runtime.dit_kv_fixed_slots       = effective.dit_kv_fixed_slots;
            runtime.dit_kv_offloadable_slots = effective.dit_kv_offloadable_slots;
            runtime.dit_kv_cache_length      = effective.dit_kv_cache_length;
            runtime.dit_kv_actual_fixed_slots = effective.dit_kv_actual_fixed_slots;
            runtime.dit_kv_actual_offloadable_slots = effective.dit_kv_actual_offloadable_slots;
            runtime.diffusion_steps          = effective.diffusion_steps;
            runtime.strict_seed_mode         = effective.strict_seed_mode;
        }

        // Apply chunk_tokens if specified
        if (chunk_tokens_val > 0)
        {
            for (auto& slot : runtime.model_slots)
                cosyvoice_set_chunk_tokens(slot.get(), chunk_tokens_val);
        }

        // Get default generation config
        cosyvoice_get_default_generation_config(runtime.model_slots.front().get(), &runtime.default_generation_config);
        for (auto& slot : runtime.model_slots)
            cosyvoice_set_generation_config(slot.get(), &runtime.default_generation_config);

    #ifndef COSYVOICE_NO_AUDIO
        runtime.audio_encoder.reset(cosyvoice_audio_encoder_create(runtime.sample_rate));
    #endif

        // Initialize empty voice sessions (WebUI: concurrency = 1)
        runtime.voice_sessions.clear();
        runtime.voice_sessions.reserve(1);
        runtime.voice_sessions.emplace_back();

        nlohmann::json ok = {
            {"success", true},
            {"model",    runtime.served_model_name},
            {"sample_rate", runtime.sample_rate},
            {"diffusion_steps", cosyvoice_get_diffusion_steps(runtime.model_slots.front().get())},
            {"force_f32_mask", force_f32_mask_to_string(force_f32_mask)},
            {"force_f32_mask_value", force_f32_mask}
        };
        res.status = 200;
        res.set_content(ok.dump(), "application/json");

        log_request_done(runtime.log_level, log_ctx, request_log_status::ok, res.status, 0, res.body.size(), "model_loaded");
    });

    // ---- POST /model/force-f32 - update the runtime F32 accumulation mask ----
    server.Post("/model/force-f32", [&runtime](const Request& req, Response& res)
    {
        request_log_context log_ctx = make_request_log_context(req, "/model/force-f32");
        log_request_start(runtime.log_level, log_ctx);

        if (runtime.model_slots.empty())
        {
            res.status = 409;
            nlohmann::json err = {{"error", "No model is currently loaded."}};
            res.set_content(err.dump(), "application/json");
            log_request_done(runtime.log_level, log_ctx, request_log_status::bad_request, res.status, 0, res.body.size(), "no_model");
            return;
        }

        nlohmann::json body;
        try { body = nlohmann::json::parse(req.body); }
        catch (...)
        {
            res.status = 400;
            nlohmann::json err = {{"error", "Invalid JSON body"}};
            res.set_content(err.dump(), "application/json");
            log_request_done(runtime.log_level, log_ctx, request_log_status::bad_request, res.status, 0, res.body.size(), "invalid_json");
            return;
        }

        if (!body.contains("force_f32_mask"))
        {
            res.status = 400;
            nlohmann::json err = {{"error", "Missing 'force_f32_mask' field"}};
            res.set_content(err.dump(), "application/json");
            log_request_done(runtime.log_level, log_ctx, request_log_status::bad_request, res.status, 0, res.body.size(), "missing_force_f32");
            return;
        }

        uint32_t force_f32_mask = 0;
        if (!parse_force_f32_json_value(body["force_f32_mask"], &force_f32_mask))
        {
            res.status = 400;
            nlohmann::json err = {{"error", "Invalid 'force_f32_mask' value. Use none, default, all, a comma list of llm,flow,hift,attention,flash-attention, or a decimal/0x mask."}};
            res.set_content(err.dump(), "application/json");
            log_request_done(runtime.log_level, log_ctx, request_log_status::bad_request, res.status, 0, res.body.size(), "invalid_force_f32");
            return;
        }

        if (!cosyvoice_set_force_f32_mask(runtime.model_slots[0].get(), force_f32_mask))
        {
            res.status = 400;
            nlohmann::json err = {{"error", "Invalid 'force_f32_mask' value."}};
            res.set_content(err.dump(), "application/json");
            log_request_done(runtime.log_level, log_ctx, request_log_status::bad_request, res.status, 0, res.body.size(), "invalid_force_f32");
            return;
        }

        log_message(runtime.log_level, server_log_level::concise, "WEBUI",
            "Force F32 mask updated: %s (0x%X)",
            force_f32_mask_to_string(force_f32_mask).c_str(), force_f32_mask);

        nlohmann::json ok = {
            {"success", true},
            {"force_f32_mask", force_f32_mask_to_string(force_f32_mask)},
            {"force_f32_mask_value", force_f32_mask}
        };
        res.status = 200;
        res.set_content(ok.dump(), "application/json");
        log_request_done(runtime.log_level, log_ctx, request_log_status::ok, res.status, 0, res.body.size(), "force_f32_updated");
    });

    // ---- POST /model/unload - unload the current model ----
    server.Post("/model/unload", [&runtime](const Request& req, Response& res)
    {
        request_log_context log_ctx = make_request_log_context(req, "/model/unload");
        log_request_start(runtime.log_level, log_ctx);

        if (runtime.model_slots.empty())
        {
            res.status = 409;
            nlohmann::json err = {{"error", "No model is currently loaded."}};
            res.set_content(err.dump(), "application/json");
            log_request_done(runtime.log_level, log_ctx, request_log_status::bad_request, res.status, 0, res.body.size(), "no_model");
            return;
        }

        // Stop any active TTS generation first, then wait for in-flight
        // requests (including streaming providers) to finish before releasing
        // model resources.
        cosyvoice_request_stop(runtime.model_slots[0].get());
        {
            std::unique_lock<std::mutex> lock(runtime.tts_mutex);
            runtime.tts_cv.wait(lock, [&runtime] { return runtime.active_tts == 0; });
        }

        // Order matters: TTS sessions -> voices -> model context
        runtime.voice_sessions.clear();
        runtime.voices.clear();
        runtime.voice_names.clear();
        runtime.model_slots.clear();

        runtime.sample_rate = 0;
        runtime.served_model_name.clear();
        runtime.default_generation_config = {};

    #ifndef COSYVOICE_NO_AUDIO
        runtime.audio_encoder.reset();
    #endif

        log_message(runtime.log_level, server_log_level::concise, "WEBUI",
            "Model unloaded");

        // Re-initialize empty voice sessions vector
        runtime.voice_sessions.reserve(1);
        runtime.voice_sessions.emplace_back();

        nlohmann::json ok = {{"success", true}};
        res.status = 200;
        res.set_content(ok.dump(), "application/json");
        log_request_done(runtime.log_level, log_ctx, request_log_status::ok, res.status, 0, res.body.size(), "model_unloaded");
    });

    // ---- GET /model/defaults - return defaults for all configurable parameters ----
    // Works even without a loaded model (sensible fallbacks for generation params).
    server.Get("/model/defaults", [&runtime](const Request&, Response& res)
    {
        nlohmann::json d;

        // Model loading defaults (always available, from compiled constants)
        d["default_max_llm_len"]   = static_cast<uint32_t>(COSYVOICE_DEFAULT_LLM_MAX_SEQ_LEN);
        d["default_k_cache_type"]  = "q8_0";
        d["default_v_cache_type"]  = "q4_0";
        d["default_buffer_policy"] = "dedicated";
        d["default_backend"]       = "auto";
        d["default_n_threads"]     = 0;
        d["strict_seed_mode"]      = runtime.strict_seed_mode;
        d["default_llm_weight_fusion"] = runtime.llm_weight_fusion;
        d["default_dit_weight_fusion"] = runtime.dit_weight_fusion;
        d["default_force_f32_mask"] = runtime.force_f32_mask;
        d["default_force_f32_mask_string"] = force_f32_mask_to_string(runtime.force_f32_mask);

        // Default DiT KV types (overridden below when model is loaded)
        d["default_dit_k_cache_type"]  = "q8_0";
        d["default_dit_v_cache_type"]  = "q4_0";
        d["default_dit_kv_fixed_slots"]       = 0;
        d["default_dit_kv_offloadable_slots"] = 0;
        d["default_dit_kv_actual_fixed_slots"] = 0;
        d["default_dit_kv_actual_offloadable_slots"] = 0;
        d["default_dit_kv_cache_length"]      = 0;
        d["default_diffusion_steps"]          = 0;

        // Generation defaults (model-dependent or sensible fallbacks)
        if (!runtime.model_slots.empty())
        {
            auto ctx = runtime.model_slots.front().get();

            d["temperature"]    = runtime.default_generation_config.temperature;
            d["top_k"]          = runtime.default_generation_config.sampling.top_k;
            d["top_p"]          = runtime.default_generation_config.sampling.top_p;
            d["win_size"]       = runtime.default_generation_config.sampling.win_size;
            d["tau_r"]          = runtime.default_generation_config.sampling.tau_r;
            d["chunk_tokens"]   = cosyvoice_get_chunk_tokens(ctx);

            // Use effective DiT params saved in runtime after model load
            d["default_dit_kv_fixed_slots"]       = runtime.dit_kv_fixed_slots;
            d["default_dit_kv_offloadable_slots"] = runtime.dit_kv_offloadable_slots;
            d["default_dit_kv_actual_fixed_slots"] = runtime.dit_kv_actual_fixed_slots;
            d["default_dit_kv_actual_offloadable_slots"] = runtime.dit_kv_actual_offloadable_slots;
            d["default_dit_kv_cache_length"]      = runtime.dit_kv_cache_length;
            d["default_diffusion_steps"]          = runtime.diffusion_steps;
        }
        else
        {
            d["temperature"]    = 0.8;
            d["top_k"]          = 10;
            d["top_p"]          = 0.8;
            d["win_size"]       = 100;
            d["tau_r"]          = 0.0;
            d["chunk_tokens"]   = 0;
        }
    #ifndef COSYVOICE_NO_ICU
        d["text_normalization"] = runtime.text_normalization_enabled;
    #else
        d["text_normalization"] = false;
    #endif
        d["split_text"]         = runtime.split_text_enabled;
        d["fast_split"]         = runtime.fast_split_text_enabled;
        d["fade_in"]            = runtime.fade_in_enabled;
        res.status = 200;
        res.set_content(d.dump(), "application/json");
    });

    // ---- Register OpenAI-compatible API routes (if model is loaded) ----
    if (!runtime.model_slots.empty())
        cosyvoice_server_register_api_routes(server, runtime);

    // ---- Error handler (404) ----
    server.set_error_handler([](const Request& req, Response& res)
    {
        if (!res.body.empty())
            return;

        nlohmann::json err = {
            {"error", "Not found"},
            {"path", req.path}
        };
        res.status = 404;
        res.set_content(err.dump(), "application/json");
    });

    // ---- Startup banner ----
    log_message(runtime.log_level, server_log_level::concise, "WEBUI",
        "CosyVoice WebUI starting: host=%s, port=%u",
        runtime.host.c_str(), static_cast<unsigned>(runtime.port));

    print_info_log(runtime.log_level, "  host               : %s\n", runtime.host.c_str());
    print_info_log(runtime.log_level, "  port               : %u\n", static_cast<unsigned>(runtime.port));
    print_info_log(runtime.log_level, "  model loaded       : %s\n",
        runtime.model_slots.empty() ? "no" : runtime.served_model_name.c_str());
    print_info_log(runtime.log_level, "  api_key_required   : %s\n",
        runtime.api_key.empty() ? "no" : "yes");
    if (runtime.sample_rate > 0)
        print_info_log(runtime.log_level, "  sample_rate        : %u\n", runtime.sample_rate);
    if (!runtime.model_slots.empty())
        print_info_log(runtime.log_level, "  diffusion_steps    : %s\n",
            std::format("requested: {}, actual: {}{}",
                runtime.diffusion_steps,
                cosyvoice_get_diffusion_steps(runtime.model_slots.front().get()),
                runtime.diffusion_steps > 0 ? " (user override)" : "").c_str());
    {
        const auto speakers_str = join_strings(runtime.voice_names, ", ");
        print_info_log(runtime.log_level, "  speakers           : %s\n", speakers_str.empty() ? "-" : speakers_str.c_str());
    }
#ifdef COSYVOICE_SIMD_CONTROL_SUPPORTED
    print_cosyvoice_simd_banner(runtime.log_level);
#endif
    if (!runtime.model_slots.empty())
    {
        cosyvoice_model_params_t ap;
        cosyvoice_get_model_params(runtime.model_slots.front().get(), &ap, sizeof(ap));
        print_info_log(runtime.log_level, "  llm_use_flash_attn : %s\n", ap.llm_use_flash_attn ? "yes" : "no");
        print_info_log(runtime.log_level, "  flow_use_flash_attn: %s\n", ap.flow_use_flash_attn ? "yes" : "no");
    }
    {
        const uint32_t force_f32_mask = runtime.model_slots.empty()
            ? runtime.force_f32_mask
            : cosyvoice_get_force_f32_mask(runtime.model_slots.front().get());
        print_info_log(runtime.log_level, "  force_f32_mask     : %s (0x%X)\n",
            force_f32_mask_to_string(force_f32_mask).c_str(), force_f32_mask);
    }
    print_info_log(runtime.log_level, "  stream             : %s\n", runtime.stream ? "enabled" : "disabled");
    if (runtime.has_chunk_tokens)
        print_info_log(runtime.log_level, "  chunk_tokens       : %u\n", runtime.chunk_tokens);
#if !defined(COSYVOICE_NO_FRONTEND)
    print_info_log(runtime.log_level, "  frontend_available : %s\n",
        runtime.frontend_ctx ? "yes" : "no");
#endif

    if (!server.listen(runtime.host.c_str(), runtime.port))
    {
        print_error_log("Error: failed to start WebUI server at %s:%u.\n",
            runtime.host.c_str(),
            static_cast<unsigned>(runtime.port));
        return 1;
    }

    return 0;
}
