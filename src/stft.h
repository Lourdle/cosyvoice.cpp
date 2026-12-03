#pragma once

#include <ggml.h>

#include <functional>
#include <memory>

struct stft_context;
void delete_stft_context(stft_context* ctx);
struct stft_context_deleter { void operator()(stft_context* ctx) const { delete_stft_context(ctx); } };
using stft_context_ptr = std::unique_ptr<stft_context, stft_context_deleter>;
stft_context_ptr create_stft_context(int nfft, ggml_context* ctx, std::function<void(ggml_tensor*, void*, size_t)> set_data);

ggml_tensor* ggml_stft(ggml_context* ctx, ggml_tensor* a, ggml_tensor* b, int hop_len, bool center, stft_context* sctx);

struct istft_context;
void delete_istft_context(istft_context* ctx);
struct istft_context_deleter { void operator()(istft_context* ctx) const { delete_istft_context(ctx); } };
using istft_context_ptr = std::unique_ptr<istft_context, istft_context_deleter>;
istft_context_ptr create_istft_context(int nfft, ggml_context* ctx, std::function<void(ggml_tensor*, void*, size_t)> set_data);

ggml_tensor* ggml_istft(ggml_context* ctx, ggml_tensor* a, ggml_tensor* b, ggml_tensor* c, int hop_len, bool center, istft_context* ictx);
