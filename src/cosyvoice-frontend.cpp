#include "cosyvoice-internal.h"
#include "cosyvoice-frontend.h"
#include "cosyvoice-audio.h"
#include "fft.h"
#include "common.h"
#include "simd/simd-kernels.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace
{
constexpr uint32_t kSampleRate24k = 24000;
constexpr uint32_t kSampleRate16k = 16000;
constexpr int kSpeechFeatWin = 1920;
constexpr int kSpeechFeatHop = 480;
constexpr int kSpeechFeatPad = 720;
constexpr int kSpeechTokenWin = 400;
constexpr int kSpeechTokenHop = 160;
constexpr int kSpeechTokenPad = kSpeechTokenWin / 2;
constexpr int kSpkWin = 400;
constexpr int kSpkShift = 160;
constexpr int kSpkFft = 512;

#ifndef COSYVOICE_NO_AUDIO
struct audio_buffer_deleter
{
    void operator()(float* data) const { cosyvoice_audio_free(data); }
};
using audio_buffer_ptr = std::unique_ptr<float, audio_buffer_deleter>;
#endif
}

static void log_error(std::string_view message)
{
    if (message.empty())
        message = "frontend initialization failed";

    std::string text(message);
    cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_ERROR, text.c_str());
    if (text.back() != '\n')
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_ERROR, "\n");
}

static Ort::Session create_ort_session(const OrtEnv* env, const void* data, size_t size, const OrtSessionOptions* options)
{
    OrtSession* session = nullptr;
    Ort::ThrowOnError(Ort::GetApi().CreateSessionFromArray(env, data, size, options, &session));
    return Ort::Session(session);
}

struct cosyvoice_frontend_context
{
    cosyvoice_frontend_context(const void* speech_tokenizer, size_t speech_tokenizer_length, const void* campplus, size_t campplus_length, const OrtEnv* env, const OrtSessionOptions* session_options);

    matrix extract_speech_feat(float* speech, uint32_t len);
    tokens_t extract_speech_token(float* signal, uint32_t len);
    matrix extract_spk_embedding(float* speech, uint32_t len);

#ifndef COSYVOICE_NO_AUDIO
    cosyvoice_prompt_speech_t frontend_prompt_speech(float* speech, uint32_t len, uint32_t sample_rate);
    cosyvoice_prompt_speech_t frontend_vc_prompt_speech(float* speech, uint32_t len, uint32_t sample_rate);
#endif

    cosyvoice_prompt_speech_t frontend_prompt_speech(float* speech_24k, float* speech_16k, uint32_t speech_24k_len, uint32_t speech_16k_len);
    cosyvoice_prompt_speech_t frontend_vc_prompt_speech(float* speech_24k, float* speech_16k, uint32_t speech_24k_len, uint32_t speech_16k_len);

    matrix mel_basis, hann_window, mel_basis2, hann_window2, mel_basis_spk, povey_window;
    fft_context_ptr fft_ctx, fft_ctx2, fft_ctx_spk;
    std::unique_ptr<Ort::Env> owned_env;
    Ort::Session speech_tokenizer_session{ nullptr };
    Ort::Session campplus_session{ nullptr };
};

cosyvoice_frontend_context_t cosyvoice_frontend_load_from_files(const char* speech_tokenizer, const char* campplus)
{
    file_mmap speech_tok(speech_tokenizer);
    if (!speech_tok) return nullptr;

    file_mmap campp(campplus);
    if (!campp) return nullptr;

    return cosyvoice_frontend_load(speech_tok.data(), speech_tok.size(), campp.data(), campp.size(), nullptr, nullptr);
}

cosyvoice_frontend_context_t cosyvoice_frontend_load(const void* speech_tokenizer_data, size_t speech_tokenizer_size, const void* campplus_data, size_t campplus_size, const OrtEnv* env, const OrtSessionOptions* session_options)
{
    try
    {
        if (!speech_tokenizer_data || speech_tokenizer_size == 0 || !campplus_data || campplus_size == 0)
            throw std::invalid_argument("invalid frontend model data");

        return new cosyvoice_frontend_context(
            speech_tokenizer_data,
            speech_tokenizer_size,
            campplus_data,
            campplus_size,
            env,
            session_options);
    }
    catch (const std::exception& e)
    {
        log_error(e.what() ? e.what() : "");
        return nullptr;
    }
}

static void prepare_prompt_text(cosyvoice_prompt_speech_t prompt_speech, const char* prompt_text)
{
    if (!prompt_speech)
        return;

    prompt_speech->text.second = prompt_text ? static_cast<uint32_t>(strlen(prompt_text)) : 0;
    if (prompt_speech->text.second != 0)
    {
        prompt_speech->text.first.reset(new char[prompt_speech->text.second]);
        memcpy(prompt_speech->text.first.get(), prompt_text, prompt_speech->text.second);
    }
    prompt_speech->calculate_crc32();
}

#ifndef COSYVOICE_NO_AUDIO
cosyvoice_prompt_speech_t cosyvoice_frontend_prompt_speech(cosyvoice_frontend_context_t ctx, float* speech, uint32_t len, uint32_t sample_rate, const char* prompt_text)
{
    if (!ctx || !speech || len == 0 || sample_rate == 0)
    {
        log_error("invalid frontend prompt speech input");
        return nullptr;
    }

    try
    {
        auto prompt_speech = ctx->frontend_prompt_speech(speech, len, sample_rate);
        prepare_prompt_text(prompt_speech, prompt_text);
        return prompt_speech;
    }
    catch (const std::exception& e)
    {
        log_error(e.what() ? e.what() : "");
        return nullptr;
    }
}
#endif

cosyvoice_prompt_speech_t cosyvoice_frontend_prompt_speech_direct(cosyvoice_frontend_context_t ctx, float* speech_16k, uint32_t speech_16k_len, float* speech_24k, uint32_t speech_24k_len, const char* prompt_text)
{
    if (!ctx || !speech_16k || !speech_24k || speech_16k_len == 0 || speech_24k_len == 0)
    {
        log_error("invalid frontend prompt speech input");
        return nullptr;
    }

    try
    {
        auto prompt_speech = ctx->frontend_prompt_speech(speech_24k, speech_16k, speech_24k_len, speech_16k_len);
        prepare_prompt_text(prompt_speech, prompt_text);
        return prompt_speech;
    }
    catch (const std::exception& e)
    {
        log_error(e.what() ? e.what() : "");
        return nullptr;
    }
}

void cosyvoice_frontend_free(cosyvoice_frontend_context_t ctx)
{
    delete ctx;
}

matrix cosyvoice_frontend_context::extract_speech_feat(float* speech, uint32_t len)
{
    if (!speech || len < static_cast<uint32_t>(kSpeechFeatPad))
        throw std::invalid_argument("speech is too short for speech feature extraction");

    matrix signal(1, len + 2 * kSpeechFeatPad);
    // Replicate pad to match PyTorch stft center=False + F.pad reflect behavior
    // matcha.utils.audio.mel_spectrogram uses F.pad with mode='reflect'
    // PyTorch reflect: left[i] = y[pad-1-i] for i in 0..pad-1
    // i.e. y[pad-1], y[pad-2], ..., y[0]  (includes index 0)
    // This matches PyTorch F.pad mode='reflect' for 1D tensors
    for (size_t i = 0; i != kSpeechFeatPad; ++i)
    {
        signal.data[i] = speech[kSpeechFeatPad - 1 - i];                        // left padding (reflect, includes speech[0])
        signal.data[i + len + kSpeechFeatPad] = speech[len - 1 - i];            // right padding (reflect, includes speech[len-1])
    }
    memcpy(signal.data + kSpeechFeatPad, speech, len * sizeof(float));

    const auto win_size = hann_window.shape[1];

    // Unfold
    signal.shape[0] = (signal.shape[1] - win_size) / kSpeechFeatHop + 1;
    signal.shape[1] = win_size;
    signal.stride = kSpeechFeatHop;

    // Apply window
    matrix windowed_frames(signal.shape[0], signal.shape[1]);
    for (uint32_t i = 0; i != windowed_frames.shape[0]; ++i)
        simd_dispatch<apply_window_kernel>(signal.data + i * signal.stride,
            hann_window.data,
            windowed_frames.data + i * windowed_frames.stride,
            windowed_frames.shape[1]);

    matrix mel_spectrum(windowed_frames.shape[0], windowed_frames.shape[1]);
    for (size_t i = 0; i != windowed_frames.shape[0]; ++i)
        fft(windowed_frames.data + i * windowed_frames.stride, mel_spectrum.data + i * mel_spectrum.stride, *fft_ctx);
    mel_spectrum = mel_spectrum.slice(0, mel_spectrum.shape[0], 0, mel_spectrum.shape[1] / 2 + 1);

    matrix mel(mel_spectrum.shape[0], mel_basis.shape[0]);
    auto basis_len = mel_basis.shape[1];
    for (uint32_t i = 0; i != mel.shape[0]; ++i)
    {
        auto mel_spectrum_cur_row = mel_spectrum.data + i * mel_spectrum.stride;

        for (uint32_t j = 0; j != mel.shape[1]; ++j)
            mel(i, j) = simd_dispatch<mel_dot_kernel>(mel_spectrum_cur_row,
                mel_basis.data + j * mel_basis.stride,
                basis_len);
    }

    simd_dispatch<log_map_kernel>(mel.data, mel.shape[0] * mel.shape[1], 1e-5f);

    return mel;
}

tokens_t cosyvoice_frontend_context::extract_speech_token(float* signal, uint32_t len)
{
    if (!signal || len < static_cast<uint32_t>(kSpeechTokenHop))
        throw std::invalid_argument("speech is too short for speech tokenization");

    // Center replicate pad (match PyTorch stft center=True default)
    // PyTorch stft with center=True uses replicate (repeat) padding, not reflect
    // pad = n_fft // 2 = 200 on each side
    // Total padded length = T + 400
    matrix padded_signal(1, len + kSpeechTokenWin);
    for (uint32_t i = 0; i != kSpeechTokenPad; ++i)
    {
        padded_signal.data[i] = signal[0];                                          // replicate left edge
        padded_signal.data[i + len + kSpeechTokenPad] = signal[len - 1];            // replicate right edge
    }
    memcpy(padded_signal.data + kSpeechTokenPad, signal, len * sizeof(float));

    // Unfold: match PyTorch stft center=True behavior, then [..., :-1] trim
    // PyTorch: stft center=True -> 592 frames, [..., :-1] -> 591 frames
    // C++: replicate pad -> T+400, unfold -> T/160 = 591 frames (matching [..., :-1])
    padded_signal.shape[0] = len / kSpeechTokenHop;
    padded_signal.shape[1] = kSpeechTokenWin;
    padded_signal.stride = kSpeechTokenHop;

    // Apply window
    matrix mel_spectrum(padded_signal.shape[0], padded_signal.shape[1]);
    for (uint32_t i = 0; i != mel_spectrum.shape[0]; ++i)
        simd_dispatch<apply_window_kernel>(padded_signal.data + i * padded_signal.stride,
            hann_window2.data,
            mel_spectrum.data + i * mel_spectrum.stride,
            mel_spectrum.shape[1]);

    for (uint32_t i = 0; i != mel_spectrum.shape[0]; ++i)
        fft(mel_spectrum.data + i * mel_spectrum.stride, mel_spectrum.data + i * mel_spectrum.stride, *fft_ctx2);
    mel_spectrum = mel_spectrum.slice(0, mel_spectrum.shape[0], 0, mel_spectrum.shape[1] / 2 + 1);

    matrix mel(mel_basis2.shape[0], mel_spectrum.shape[0]);
    auto basis_len = mel_basis2.shape[1];
    for (uint32_t i = 0; i != mel.shape[0]; ++i)
    {
        auto mel_dataptr = mel.data + i * mel.stride;
        auto mel_basis_dataptr = mel_basis2.data + i * mel_basis2.stride;

        for (uint32_t j = 0; j != mel.shape[1]; ++j)
            mel_dataptr[j] = simd_dispatch<mel_dot_sq_kernel>(mel_spectrum.data + j * mel_spectrum.stride,
                mel_basis_dataptr,
                basis_len);
    }

    const size_t mel_len = mel.shape[0] * mel.shape[1];
    const float max_value = simd_dispatch<log10_map_kernel>(mel.data, mel_len, 1e-10f);
    simd_dispatch<spec_normalize_kernel>(mel.data, mel_len, max_value - 8.f);

    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    int64_t input1_shape[3] = { 1, static_cast<int64_t>(mel.shape[0]), static_cast<int64_t>(mel.shape[1]) };
    int64_t input2_shape[1] = { 1 };
    int32_t data = static_cast<int32_t>(mel.shape[1]);
    Ort::Value inputs[] =
    {
        Ort::Value::CreateTensor(
            memory_info,
            mel.data,
            mel.shape[0] * mel.shape[1] * sizeof(float),
            input1_shape,
            3,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT),
        Ort::Value::CreateTensor(
            memory_info,
            &data,
            sizeof(int32_t),
            input2_shape,
            1,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32)
    };

    auto input_names = speech_tokenizer_session.GetInputNames();
    auto output_names = speech_tokenizer_session.GetOutputNames();
    if (input_names.size() < 2 || output_names.empty())
        throw std::runtime_error("unexpected speech tokenizer signature");

    const char* input_names_ptrs[] = { input_names[0].c_str(), input_names[1].c_str() };
    const char* output_names_ptrs[] = { output_names[0].c_str() };
    auto output = speech_tokenizer_session.Run(
        Ort::RunOptions{ nullptr },
        input_names_ptrs,
        inputs,
        2,
        output_names_ptrs,
        1
    );
    auto& output_tensor = output[0];
    auto info = output_tensor.GetTensorTypeAndShapeInfo();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32)
        throw std::runtime_error("unexpected speech tokenizer output type");

    size_t count = 1;
    for (int64_t dim : info.GetShape())
    {
        if (dim <= 0 || count > std::numeric_limits<size_t>::max() / static_cast<size_t>(dim))
            throw std::runtime_error("invalid speech tokenizer output shape");
        count *= static_cast<size_t>(dim);
    }
    if (count > std::numeric_limits<uint32_t>::max())
        throw std::runtime_error("speech tokenizer output is too large");

    auto tokens = std::make_shared<int[]>(count);
    memcpy(tokens.get(), output_tensor.GetTensorData<int32_t>(), count * sizeof(int32_t));
    return std::make_pair(tokens, static_cast<uint32_t>(count));
}

matrix cosyvoice_frontend_context::extract_spk_embedding(float* speech, uint32_t len)
{
    if (!speech || len < static_cast<uint32_t>(kSpkWin))
        throw std::invalid_argument("speech is too short for speaker embedding extraction");

    // Unfold
    matrix frames((len - kSpkWin) / kSpkShift + 1, kSpkWin);
    for (uint32_t i = 0; i != frames.shape[0]; ++i)
    {
        auto speech_frame = speech + i * kSpkShift;
        const float mean = simd_dispatch<sum_kernel>(speech_frame, kSpkWin) / kSpkWin;
        simd_dispatch<sub_mean_kernel>(frames.data + i * frames.stride, speech_frame, kSpkWin, mean);
    }

    matrix prev(frames.shape[0], frames.shape[1]);
    for (uint32_t i = 0; i != frames.shape[0]; ++i)
    {
        prev(i, 0) = frames(i, 0);
        memcpy(prev.data + i * prev.stride + 1, frames.data + i * frames.stride, (frames.shape[1] - 1) * sizeof(float));
    }

    const size_t numal = frames.shape[0] * frames.shape[1];
    simd_dispatch<preemph_gain_kernel>(frames.data, prev.data, povey_window.data, numal, kSpkWin);

    matrix spectrum(frames.shape[0], kSpkFft / 2 + 1);
    auto buffer = std::make_unique<float[]>(kSpkFft);
    // Zero-pad frame (win_size=400) to kSpkFft (512) for FFT
    auto fft_input = std::make_unique<float[]>(kSpkFft);
    memset(fft_input.get() + kSpkWin, 0, (kSpkFft - kSpkWin) * sizeof(float));
    for (uint32_t i = 0; i != frames.shape[0]; ++i)
    {
        memcpy(fft_input.get(), frames.data + i * frames.stride, kSpkWin * sizeof(float));
        fft(fft_input.get(), buffer.get(), *fft_ctx_spk);
        simd_dispatch<square_store_kernel>(buffer.get(),
            spectrum.data + i * spectrum.stride,
            kSpkFft / 2 + 1);
    }

    matrix feat(spectrum.shape[0], mel_basis_spk.shape[0]);
    for (uint32_t i = 0; i != feat.shape[1]; ++i)
    {
        auto mel_basis_spk_dataptr = mel_basis_spk.data + i * mel_basis_spk.stride;
        for (uint32_t j = 0; j != feat.shape[0]; ++j)
        {
            auto spectrum_dataptr = spectrum.data + j * spectrum.stride;
            const float sum = simd_dispatch<mel_dot_kernel>(spectrum_dataptr, mel_basis_spk_dataptr, spectrum.shape[1]);
            feat(j, i) = std::log(std::max(1e-10f, sum));
        }
    }

    for (uint32_t i = 0; i != feat.shape[1]; ++i)
        simd_dispatch<column_mean_sub_kernel>(feat.data + i, feat.shape[0], feat.stride);

    auto input_names = campplus_session.GetInputNames();
    auto output_names = campplus_session.GetOutputNames();
    if (input_names.empty() || output_names.empty())
        throw std::runtime_error("unexpected campplus signature");

    const char* input_names_ptrs[] = { input_names[0].c_str() };
    const char* output_names_ptrs[] = { output_names[0].c_str() };
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    int64_t input_shape[3] = { 1, static_cast<int64_t>(feat.shape[0]), static_cast<int64_t>(feat.shape[1]) };
    Ort::Value input_tensor = Ort::Value::CreateTensor(
        memory_info,
        feat.data,
        feat.shape[0] * feat.shape[1] * sizeof(float),
        input_shape,
        3,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    auto output = campplus_session.Run(
        Ort::RunOptions{ nullptr },
        input_names_ptrs,
        &input_tensor,
        1,
        output_names_ptrs,
        1
    );
    auto& output_tensor = output[0];
    auto info = output_tensor.GetTensorTypeAndShapeInfo();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::runtime_error("unexpected campplus output type");

    size_t count = 1;
    for (int64_t dim : info.GetShape())
    {
        if (dim <= 0 || count > std::numeric_limits<size_t>::max() / static_cast<size_t>(dim))
            throw std::runtime_error("invalid campplus output shape");
        count *= static_cast<size_t>(dim);
    }
    if (count > std::numeric_limits<uint32_t>::max())
        throw std::runtime_error("campplus output is too large");

    matrix embedding(1, static_cast<uint32_t>(count));
    memcpy(embedding.data, output_tensor.GetTensorData<void*>(), count * sizeof(float));
    return embedding;
}

static cosyvoice_prompt_speech_t make_prompt_speech(matrix feat, tokens_t tokens, matrix embedding)
{
    auto prompt = std::make_unique<cosyvoice_prompt_speech>();
    prompt->feat = std::move(feat);
    prompt->tokens = std::move(tokens);
    prompt->embedding = std::move(embedding);
    return prompt.release();
}

static cosyvoice_prompt_speech_t cosyvoice_frontend_prompt_speech_finalize(cosyvoice_prompt_speech_t prompt_speech)
{
    if (!prompt_speech)
        return nullptr;

    auto token_len = std::min(prompt_speech->feat.shape[0] / 2, prompt_speech->tokens.second);
    if (token_len * 2 != prompt_speech->feat.shape[0])
    {
        matrix new_speech_feat(2 * token_len, prompt_speech->feat.shape[1]);
        for (uint32_t i = 0; i != new_speech_feat.shape[0]; ++i)
            memcpy(new_speech_feat.data + i * new_speech_feat.stride, prompt_speech->feat.data + i * prompt_speech->feat.stride, new_speech_feat.stride * sizeof(float));
        prompt_speech->feat = new_speech_feat;
        prompt_speech->tokens.second = token_len;
    }
    return prompt_speech;
}

#ifndef COSYVOICE_NO_AUDIO
cosyvoice_prompt_speech_t cosyvoice_frontend_context::frontend_prompt_speech(float* speech, uint32_t len, uint32_t sample_rate)
{
    return cosyvoice_frontend_prompt_speech_finalize(
        frontend_vc_prompt_speech(speech, len, sample_rate)
    );
}

cosyvoice_prompt_speech_t cosyvoice_frontend_context::frontend_vc_prompt_speech(float* speech, uint32_t len, uint32_t sample_rate)
{
    if (!speech || len == 0 || sample_rate == 0)
        throw std::invalid_argument("invalid frontend prompt speech input");

    float* speech_24k = speech;
    uint32_t speech_24k_len = len;
    audio_buffer_ptr speech_24k_owner;
    if (sample_rate != kSampleRate24k)
    {
        if (!cosyvoice_audio_resample(speech, len, sample_rate, &speech_24k, &speech_24k_len, kSampleRate24k))
            throw std::runtime_error("failed to resample speech to 24 kHz");
        speech_24k_owner.reset(speech_24k);
    }

    matrix speech_feat = extract_speech_feat(speech_24k, speech_24k_len);
    speech_24k_owner.reset();

    float* speech_16k = speech;
    uint32_t speech_16k_len = len;
    audio_buffer_ptr speech_16k_owner;
    if (sample_rate != kSampleRate16k)
    {
        if (!cosyvoice_audio_resample(speech, len, sample_rate, &speech_16k, &speech_16k_len, kSampleRate16k))
            throw std::runtime_error("failed to resample speech to 16 kHz");
        speech_16k_owner.reset(speech_16k);
    }

    tokens_t speech_tokens = extract_speech_token(speech_16k, speech_16k_len);
    matrix embedding = extract_spk_embedding(speech_16k, speech_16k_len);
    return make_prompt_speech(std::move(speech_feat), std::move(speech_tokens), std::move(embedding));
}
#endif

cosyvoice_prompt_speech_t cosyvoice_frontend_context::frontend_prompt_speech(float* speech_24k, float* speech_16k, uint32_t speech_24k_len, uint32_t speech_16k_len)
{
    return cosyvoice_frontend_prompt_speech_finalize(
        frontend_vc_prompt_speech(speech_24k, speech_16k, speech_24k_len, speech_16k_len)
    );
}

cosyvoice_prompt_speech_t cosyvoice_frontend_context::frontend_vc_prompt_speech(float* speech_24k, float* speech_16k, uint32_t speech_24k_len, uint32_t speech_16k_len)
{
    if (!speech_24k || !speech_16k || speech_24k_len == 0 || speech_16k_len == 0)
        throw std::invalid_argument("invalid frontend prompt speech input");

    matrix speech_feat = extract_speech_feat(speech_24k, speech_24k_len);

    tokens_t speech_tokens = extract_speech_token(speech_16k, speech_16k_len);
    matrix embedding = extract_spk_embedding(speech_16k, speech_16k_len);
    return make_prompt_speech(std::move(speech_feat), std::move(speech_tokens), std::move(embedding));
}

inline
static float hz_to_mel(float frequencies) {
    constexpr auto f_min = 0.0f;
    constexpr auto f_sp = 200.0f / 3.0f;
    constexpr auto min_log_hz = 1000.0f;

    if (frequencies >= min_log_hz)
    {
        constexpr auto min_log_mel = (min_log_hz - f_min) / f_sp;
        const auto logstep = std::log(6.4f) / 27;
        return min_log_mel + std::log(frequencies / min_log_hz) / logstep;
    }
    else
        return (frequencies - f_min) / f_sp;
}

static matrix build_mel_basis(float sr, int n_fft, int n_mels, float fmin, float fmax)
{
    matrix mel_f(1, n_mels + 2);
    {
        auto mel_fmin = hz_to_mel(fmin);
        auto mel_fmax = hz_to_mel(fmax);
        auto step = (mel_fmax - mel_fmin) / (n_mels + 1);
        mel_f.data[0] = mel_fmin;
        for (int i = 1, end = n_mels + 2; i != end; ++i)
            mel_f.data[i] = mel_f.data[i - 1] + step;

        constexpr auto f_min = 0.0f;
        constexpr auto f_sp = 200.0f / 3;
        constexpr auto min_log_hz = 1000.0f;
        constexpr auto min_log_mel = (min_log_hz - f_min) / f_sp;

        const auto logstep = std::log(6.4f) / 27;

        for (int i = 0; i != mel_f.shape[0]; ++i)
            for (int j = 0; j != mel_f.shape[1]; ++j)
            {
                auto& value = mel_f(i, j);
                if (value >= min_log_mel)
                    value = min_log_hz * std::exp(logstep * (value - min_log_mel));
                else
                    value = value * f_sp + f_min;
            }
    }

    matrix fdiff(1, mel_f.shape[1] - 1);
    for (uint32_t i = 0; i != fdiff.shape[1]; ++i)
        fdiff.data[i] = mel_f.data[i + 1] - mel_f.data[i];

    matrix fftfreqs(1, n_fft / 2 + 1);
    for (int i = 0, end = n_fft / 2 + 1; i != end; ++i)
        fftfreqs.data[i] = i * sr / n_fft;

    matrix ramps(mel_f.shape[1], fftfreqs.shape[1]);
    for (uint32_t i = 0; i != ramps.shape[0]; ++i)
        for (uint32_t j = 0; j != ramps.shape[1]; ++j)
            ramps(i, j) = mel_f.data[i] - fftfreqs.data[j];

    matrix basis(n_mels, n_fft / 2 + 1);
    for (uint32_t i = 0; i != basis.shape[0]; ++i)
    {
        const float* lower_row = ramps.data + static_cast<size_t>(i) * ramps.stride;
        const float* upper_row = ramps.data + static_cast<size_t>(i + 2) * ramps.stride;
        const float lower_denom = fdiff.data[i];
        const float upper_denom = fdiff.data[i + 1];
        const float enorm = 2.0f / (mel_f.data[i + 2] - mel_f.data[i]);

        for (uint32_t j = 0; j != basis.shape[1]; ++j)
        {
            float lower = lower_row[j] / lower_denom;
            lower = -lower;
            const float upper = upper_row[j] / upper_denom;
            basis(i, j) = std::max(0.0f, std::min(lower, upper)) * enorm;
        }
    }

    return basis;
}

static matrix build_hann_window(int win_length, int n_fft, bool periodic = true)
{
    matrix window(1, std::max(win_length, n_fft));
    int left = 0;
    if (win_length < n_fft)
    {
        left = (n_fft - win_length) / 2;
        for (int i = 0; i != left; ++i)
            window.data[i] = 0.f;
        for (int i = left + win_length; i != n_fft; ++i)
            window.data[i] = 0.f;
    }
    int N = win_length;
    if (!periodic)
        N -= 1;
    for (int i = 0; i != win_length; ++i)
        window.data[i + left] = (1.0f - std::cos(2.0f * 3.14159265358979323846f * i / N)) / 2.f;
    return window;
}

cosyvoice_frontend_context::cosyvoice_frontend_context(const void* speech_tokenizer, size_t speech_tokenizer_length, const void* campplus, size_t campplus_length, const OrtEnv* env, const OrtSessionOptions* session_options)
{
    Ort::SessionOptions default_options;
    const OrtSessionOptions* options = session_options;
    if (!options)
        options = static_cast<OrtSessionOptions*>(default_options);

    const OrtEnv* session_env = env;
    if (!session_env)
    {
        owned_env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "cosyvoice-frontend");
        session_env = static_cast<OrtEnv*>(*owned_env);
    }

    speech_tokenizer_session = create_ort_session(session_env, speech_tokenizer, speech_tokenizer_length, options);
    campplus_session = create_ort_session(session_env, campplus, campplus_length, options);

    hann_window = build_hann_window(kSpeechFeatWin, kSpeechFeatWin);
    hann_window2 = build_hann_window(kSpeechTokenWin, kSpeechTokenWin);
    povey_window = build_hann_window(kSpkWin, kSpkWin, false);

    fft_ctx = create_fft_context(kSpeechFeatWin);
    fft_ctx2 = create_fft_context(kSpeechTokenWin);
    fft_ctx_spk = create_fft_context(kSpkFft);

    mel_basis = build_mel_basis(static_cast<float>(kSampleRate24k), kSpeechFeatWin, 80, 0.0f, 12000.0f);
    mel_basis2 = build_mel_basis(static_cast<float>(kSampleRate16k), kSpeechTokenWin, 128, 0.0f, 8000.0f);
    mel_basis_spk = matrix(80, kSpkFft / 2 + 1);

    for (int i = 0; i != kSpkWin; ++i)
        povey_window.data[i] = std::pow(povey_window.data[i], 0.85f);

    constexpr float nyquist = 8000.f;
    constexpr auto high = nyquist;
    constexpr int num_fft_bins = 256;
    constexpr int num_mel_bins = 80;
    constexpr float fft_bin_width = static_cast<float>(kSampleRate16k) / kSpkFft;

    const auto mel_low = 1127.0f * std::log(1.0f + 20.f / 700.f);
    const auto mel_high = 1127.0f * std::log(1.0f + high / 700.0f);
    const auto mel_delta = (mel_high - mel_low) / (num_mel_bins + 1);

    float left_mel[num_mel_bins];
    float center_mel[num_mel_bins];
    float right_mel[num_mel_bins];
    for (int i = 0; i != num_mel_bins; ++i)
    {
        left_mel[i] = mel_low + mel_delta * i;
        center_mel[i] = mel_low + mel_delta * (i + 1);
        right_mel[i] = mel_low + mel_delta * (i + 2);
    }

    float mel[num_fft_bins];
    for (int i = 0; i != num_fft_bins; ++i)
        mel[i] = 1127.f * std::log(1.0f + i * fft_bin_width / 700.f);
    for (uint32_t i = 0; i != mel_basis_spk.shape[0]; ++i)
    {
        const float up_scaling = center_mel[i] - left_mel[i];
        const float down_scaling = right_mel[i] - center_mel[i];
        for (uint32_t j = 0; j != num_fft_bins; ++j)
        {
            const auto up = (mel[j] - left_mel[i]) / up_scaling;
            const auto down = (right_mel[i] - mel[j]) / down_scaling;
            mel_basis_spk(i, j) = std::max(0.f, std::min(up, down));
        }
        mel_basis_spk(i, num_fft_bins) = 0.f;
    }
}
