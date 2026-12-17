#include "cosyvoice-memory.h"
#include "stft.h"
#include "simd/simd-kernels.h"

#include <cmath>
#include <cstring>
#include <functional>

struct stft_context
{
    int nfft;
    ggml_tensor* dft;
};

void delete_stft_context(stft_context* ctx)
{
    delete ctx;
}

stft_context_ptr create_stft_context(int nfft, ggml_context* ctx, std::function<void(ggml_tensor*, void*, size_t)> set_data)
{
    const int f = nfft / 2 + 1;
    const int rows = 2 * f;
    vector<float> dft(static_cast<size_t>(rows) * nfft);
    float* const dft_ptr = dft.data();

    constexpr float pi = 3.14159265358979323846f;
    for (int k = 0; k != f; ++k)
    {
        for (int n = 0; n != nfft; ++n)
        {
            const float phase = 2.0f * pi * k * n / nfft;
            dft_ptr[(2 * k) * nfft + n] = std::cos(phase);
            dft_ptr[(2 * k + 1) * nfft + n] = -std::sin(phase);
        }
    }

    auto sctx = new stft_context;
    sctx->nfft = nfft;
    sctx->dft = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nfft, rows);
    set_data(sctx->dft, dft_ptr, sizeof(float) * static_cast<size_t>(rows) * nfft);
    return stft_context_ptr(sctx);
}

ggml_tensor* ggml_stft(ggml_context* ctx, ggml_tensor* a, ggml_tensor* b, int hop_len, bool center, stft_context* sctx)
{
    GGML_ASSERT(ggml_is_vector(a));
    GGML_ASSERT(ggml_is_vector(b));
    GGML_ASSERT(ggml_is_contiguous(a));

    if (center)
    {
        const auto pad_amount = sctx->nfft / 2;
        a = ggml_pad_reflect_1d(ctx, a, pad_amount, pad_amount);
    }
    else
        a = ggml_dup(ctx, a);

    const auto win_size = b->ne[0];
    const auto n_frames = (a->ne[0] - win_size) / hop_len + 1;

    a = ggml_dup_inplace(ctx, a);
    a->ne[0] = win_size;
    a->ne[1] = n_frames;
    a->nb[1] = hop_len * a->nb[0];
    a->op = GGML_OP_VIEW;

    b = ggml_repeat(ctx, b, a);
    a = ggml_mul(ctx, a, b);

    auto result = ggml_mul_mat(ctx, sctx->dft, a);
    result = ggml_reshape_3d(ctx, result, 2, sctx->nfft / 2 + 1, n_frames);
    return ggml_permute(ctx, result, 2, 1, 0, 3);
}

struct istft_context
{
    int nfft;
    ggml_tensor* idft_real;
    ggml_tensor* idft_imag;
};

void delete_istft_context(istft_context* ctx)
{
    delete ctx;
}

istft_context_ptr create_istft_context(int nfft, ggml_context* ctx, std::function<void(ggml_tensor*, void*, size_t)> set_data)
{
    const int f = nfft / 2 + 1;
    const int stride = f * nfft;
    vector<float> idft(stride * 2);
    auto* const idft_real = idft.data();
    auto* const idft_imag = idft_real + stride;
    for (int y = 0; y != f; ++y)
        for (int x = 0; x != nfft; ++x)
        {
            const float phase = 2.0f * 3.14159265358979323846f * x * y / nfft;
            const int offset = x * f + y;
            idft_real[offset] = std::cos(phase);
            idft_imag[offset] = phase;
        }

    for (int x = 0, y = f - 1; x != nfft; ++x)
    {
        const auto offset1 = x * f;
        const auto offset2 = offset1 + y;
        idft_real[offset1] /= nfft;
        idft_real[offset2] /= nfft;
        idft_imag[offset2] = 0.0f;
    }

    for (int y = 1, endy = f - 1; y != endy; ++y)
        for (int x = 0; x != nfft; ++x)
        {
            const int idx = x * f + y;
            auto& real = idft_real[idx];
            auto& imag = idft_imag[idx];

            real = 2.0f * real / nfft;
            imag = -2.0f * std::sin(imag) / nfft;
        }

    auto ictx = new istft_context;
    ictx->nfft = nfft;
    ictx->idft_real = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, f, nfft);
    ictx->idft_imag = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, f, nfft);
    set_data(ictx->idft_real, idft_real, sizeof(float) * stride);
    set_data(ictx->idft_imag, idft_imag, sizeof(float) * stride);
    return istft_context_ptr(ictx);
}

static void ggml_istft_finalize_op(struct ggml_tensor* dst, int ith, int nth, void* userdata)
{
    auto idx = dst->src[0];
    auto idx_data = reinterpret_cast<int32_t*>(idx->data);
    auto frames = reinterpret_cast<float*>(dst->src[1]->data);
    auto w_sq = reinterpret_cast<float*>(dst->src[2]->data);
    auto dst_data = reinterpret_cast<float*>(dst->data);
    auto denom_data = reinterpret_cast<float*>(dst->src[3]->data);

    const auto offset = userdata ? reinterpret_cast<intptr_t>(userdata) : 0;
    const auto out_len = dst->ne[0];
    auto win_len = dst->src[2]->ne[0];

    const auto begin = (out_len * ith) / nth;
    const auto end = (out_len * (ith + 1)) / nth;

    memset(dst_data + begin, 0, (end - begin) * sizeof(float));
    memset(denom_data + begin, 0, (end - begin) * sizeof(float));
    const auto n = ggml_nelements(idx);
    for (int64_t i = 0; i != n; ++i) {
        const auto cur = idx_data[i] - offset;
        if (cur < begin || cur >= end)
            continue;

        dst_data[cur] += frames[i];
        denom_data[cur] += w_sq[i % win_len];
    }

    simd_dispatch<safe_divide_kernel>(dst_data + begin, denom_data + begin, end - begin, 1e-8f);
}

ggml_tensor* ggml_istft(ggml_context* ctx, ggml_tensor* a, ggml_tensor* b, ggml_tensor* c, int hop_len, bool center, istft_context* ictx)
{
    GGML_ASSERT(ggml_are_same_shape(a, b));
    GGML_ASSERT(a->ne[1] == ictx->nfft / 2 + 1);

    a = ggml_cont(ctx, ggml_permute(ctx, a, 1, 0, 2, 3));
    b = ggml_cont(ctx, ggml_permute(ctx, b, 1, 0, 2, 3));

    auto frames = ggml_add(ctx,
        ggml_mul_mat(ctx, ictx->idft_real, a),
        ggml_mul_mat(ctx, ictx->idft_imag, b));
    frames = ggml_mul(ctx, frames, c);

    auto t_idx = ggml_arange(ctx, 0, static_cast<float>(b->ne[1] * hop_len), static_cast<float>(hop_len));
    auto n_idx = ggml_arange(ctx, 0, static_cast<float>(ictx->nfft), 1.f);
    t_idx = ggml_reshape_2d(ctx, t_idx, 1, t_idx->ne[0]);
    t_idx = ggml_repeat_4d(ctx, t_idx, ictx->nfft, t_idx->ne[1], 1, 1);
    n_idx = ggml_repeat_4d(ctx, n_idx, n_idx->ne[0], a->ne[1], 1, 1);
    auto idx = ggml_add(ctx, t_idx, n_idx);
    idx = ggml_cast(ctx, idx, GGML_TYPE_I32);

    auto w_sq = ggml_mul(ctx, c, c);
    auto out_len_full = (b->ne[1] - 1) * hop_len + (center ? 0 : ictx->nfft);
    ggml_tensor* args[] = { idx, frames, w_sq, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out_len_full) };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, out_len_full, 1, 1, 1, args, 4, ggml_istft_finalize_op, GGML_N_TASKS_MAX, reinterpret_cast<void*>(intptr_t(center ? ictx->nfft / 2 : 0)));
}
