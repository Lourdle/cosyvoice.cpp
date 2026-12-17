#include "cosyvoice-model.h"
#include "cosyvoice-loader.h"
#include "cosyvoice-kv-cache.h"

#include <array>
#include <tuple>
#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <format>
#include <span>
#include <ranges>

namespace
{
#if defined(__APPLE__) && defined(__aarch64__)
constexpr bool backend_looks_uma(ggml_backend_t backend, ggml_backend_buffer* buffer) { return true; }
#else
constexpr size_t kUmaProbeBytes = 128ull * 1024ull * 1024ull;
constexpr size_t kUmaProbeMinBytes = 64ull * 1024ull * 1024ull;
constexpr int kUmaProbeIters = 4;

struct transfer_fit
{
    double bandwidth_bytes_per_us = 0.0;
    double overhead_us = 0.0;
};

static transfer_fit fit_transfer(size_t size_1, double time_1_us, size_t size_2, double time_2_us)
{
    transfer_fit result;
    if (size_1 <= size_2 || time_1_us <= time_2_us)
        return result;

    const auto bw = static_cast<double>(size_1 - size_2) / (time_1_us - time_2_us);
    if (bw <= 0.0)
        return result;

    result.bandwidth_bytes_per_us = bw;
    result.overhead_us = time_1_us - static_cast<double>(size_1) / bw;
    if (result.overhead_us < 0.0)
        result.overhead_us = 0.0;
    return result;
}

template <typename F>
static double measure_min_us(F&& fn)
{
    double min_us = (std::numeric_limits<double>::max)();
    for (int i = 0; i != kUmaProbeIters; ++i) {
        const auto start = ggml_time_us();
        fn();
        const auto elapsed = ggml_time_us() - start;
        if (elapsed > 0 && static_cast<double>(elapsed) < min_us)
            min_us = static_cast<double>(elapsed);
    }
    return min_us < (std::numeric_limits<double>::max)() ? min_us : 0.0;
}

bool backend_looks_uma(ggml_backend_t backend, ggml_backend_buffer* buffer)
{
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(ggml_backend_get_device(backend), &props);
    if (props.type == GGML_BACKEND_DEVICE_TYPE_IGPU || props.type == GGML_BACKEND_DEVICE_TYPE_CPU)
        return true;
    if (strncmp(props.name, "Vulkan", 6) == 0 && props.type == GGML_BACKEND_DEVICE_TYPE_GPU)
        return false;

    constexpr auto size_1 = kUmaProbeBytes - (kUmaProbeBytes % sizeof(float));
    constexpr auto size_2 = kUmaProbeMinBytes - (kUmaProbeMinBytes % sizeof(float));
    if constexpr (size_1 == 0 || size_2 == 0 || size_1 <= size_2)
        return false;

    if (!backend || !buffer)
        return false;

    const auto buffer_size = ggml_backend_buffer_get_size(buffer);
    if (buffer_size < kUmaProbeBytes)
    {
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_INFO, format_pooled(
            "UMA probe: skipped (buffer of {} bytes is smaller than the {} byte probe)\n",
            buffer_size, kUmaProbeBytes).c_str());
        return false;
    }

    ggml_tensor tensor =
    {
        .type = GGML_TYPE_I8,
        .ne = { static_cast<int64_t>(size_1), 1, 1, 1 },
        .nb = { 1, size_1, size_1, size_1 }
    };
    ggml_backend_tensor_alloc(buffer, &tensor, ggml_backend_buffer_get_base(buffer));
    auto host_src = std::make_unique<char[]>(size_1 * 2);

    auto* src = host_src.get();
    auto* dst = src + size_1;

    memcpy(dst, src, size_1);

    const auto memcpy_1_us = measure_min_us([&] { memcpy(dst, src, size_1); });
    const auto memcpy_2_us = measure_min_us([&] { memcpy(dst, src, size_2); });

    ggml_backend_tensor_set(&tensor, src, 0, size_1);
    const auto backend_1_us = measure_min_us([&] { ggml_backend_tensor_set(&tensor, src, 0, size_1); });

    ggml_backend_tensor_set(&tensor, src, 0, size_2);
    const auto backend_2_us = measure_min_us([&] { ggml_backend_tensor_set(&tensor, src, 0, size_2); });

    if (memcpy_1_us <= 0.0 || memcpy_2_us <= 0.0 || backend_1_us <= 0.0 || backend_2_us <= 0.0)
        return false;

    const auto memcpy_fit = fit_transfer(size_1, memcpy_1_us, size_2, memcpy_2_us);
    const auto backend_fit = fit_transfer(size_1, backend_1_us, size_2, backend_2_us);
    if (memcpy_fit.bandwidth_bytes_per_us <= 0.0 || backend_fit.bandwidth_bytes_per_us <= 0.0)
        return false;

    constexpr double mib_per_us_to_mib_per_s = 1000000.0 / (1024.0 * 1024.0);
    const auto memcpy_mib_s = memcpy_fit.bandwidth_bytes_per_us * mib_per_us_to_mib_per_s;
    const auto backend_mib_s = backend_fit.bandwidth_bytes_per_us * mib_per_us_to_mib_per_s;
    const auto uma = backend_fit.bandwidth_bytes_per_us >= memcpy_fit.bandwidth_bytes_per_us * 0.7;
    cosyvoice_call_ggml_log_callback(
        GGML_LOG_LEVEL_INFO,
        format_pooled(
            "UMA probe: memcpy={:.1f} MiB/s (overhead {:.1f} us), backend={:.1f} MiB/s (overhead {:.1f} us), guess: UMA={}\n",
            memcpy_mib_s,
            memcpy_fit.overhead_us,
            backend_mib_s,
            backend_fit.overhead_us,
            uma
        ).c_str()
    );

    return uma;
}
#endif
}

// Query the backend for the exact operation shape that the inference graphs use
// (F8_E4M3 weight x F32 activation), so backends that lack the kernels are
// rejected without hardcoding backend names. The context is borrowed from the
// worker and must outlive the probe.
static bool supports_mul_mat(ggml_backend_t backend, ggml_context* ctx, ggml_type type)
{
    auto weight = ggml_new_tensor_2d(ctx, type, 256, 256);
    auto input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 8);
    auto result = ggml_mul_mat(ctx, weight, input);
    return ggml_backend_supports_op(backend, result);
}

#define LOAD_SUBMODULE_EX(name, module) do {\
    auto& _module = module;\
    _module.OnLoad(loader, combine_prefix(prefix, name));\
} while (false)
#define LOAD_SUBMODULE(name) LOAD_SUBMODULE_EX(#name, name)

#define LOAD_TENSOR_EX(name, obj) do {\
    this->obj = loader.get_gguf_tensor(prefix, name);\
    loader.register_tensor(prefix, name, &this->obj);\
} while (false)
#define LOAD_TENSOR(name) LOAD_TENSOR_EX(#name, name)

#define LOAD_OPTIONAL_TENSOR_EX(name, obj) do {\
    this->obj = loader.get_gguf_tensor(prefix, name, true);\
    if (this->obj)\
        loader.register_tensor(prefix, name, &this->obj);\
} while (false)
#define LOAD_OPTIONAL_TENSOR(name) LOAD_OPTIONAL_TENSOR_EX(#name, name)

#define LOAD_METADATA(name) GGML_ASSERT(loader.get_metadata(prefix, #name, name))
#define LOAD_METADATA_NOPREFIX(name) GGML_ASSERT(loader.get_metadata(#name, name))

static void load_adaln_linear(gguf_loader& loader, std::string_view prefix, Linear& linear, std::span<const int64_t> plus_one_chunks)
{
    linear.weight = loader.get_gguf_tensor(prefix, "weight");
    loader.register_tensor(prefix, "weight", &linear.weight);

    const int64_t c = linear.weight->ne[0];
    const int64_t n = linear.weight->ne[1];
    GGML_ASSERT(c > 0 && n % c == 0);

    std::vector<float> data(static_cast<size_t>(n), 0.f);
    const auto bias = loader.get_gguf_tensor(prefix, "bias", true);
    if (bias)
    {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_nelements(bias) == n);
        std::memcpy(data.data(), ggml_get_data(bias), sizeof(float) * static_cast<size_t>(n));
    }

    for (const int64_t chunk : plus_one_chunks)
    {
        GGML_ASSERT(chunk >= 0 && (chunk + 1) * c <= n);
        for (int64_t i = chunk * c; i != (chunk + 1) * c; ++i)
            data[static_cast<size_t>(i)] += 1.f;
    }

    loader.register_derived_tensor(prefix, "bias", &linear.bias, { n, 1, 1, 1 }, std::move(data));
}

static bool is_under_prefix(std::string_view name, std::string_view prefix)
{
    return name == prefix ||
        (name.size() > prefix.size() && name[prefix.size()] == '.' && name.starts_with(prefix));
}

void gguf_loader::unregister_module(std::string_view prefix)
{
    std::erase_if(tensors, [&](const auto& entry)
    {
        return is_under_prefix(entry.first, prefix);
    });
    std::erase_if(derived_tensors, [&](const auto& entry)
    {
        return is_under_prefix(entry.name, prefix);
    });
}

static bool can_fuse_weight_group(std::span<ggml_tensor*> weights, bool require_same_rows)
{
    if (weights.empty())
        return false;

    const auto* first = weights.front();
    if (!first || first->ne[0] <= 0 || first->ne[1] <= 0 || first->ne[2] != 1 || first->ne[3] != 1)
        return false;

    const auto type = first->type;
    const auto row_size = ggml_row_size(type, first->ne[0]);

    for (const auto* weight : weights)
    {
        if (!weight
            || weight->type != type
            || weight->ne[0] != first->ne[0]
            || weight->ne[1] <= 0
            || weight->ne[2] != 1
            || weight->ne[3] != 1)
            return false;
        if (require_same_rows && weight->ne[1] != first->ne[1])
            return false;
        if (!ggml_is_contiguous(weight)
            || weight->nb[1] != row_size
            || ggml_nbytes(weight) != row_size * static_cast<size_t>(weight->ne[1]))
            return false;
    }

    return true;
}

void BasicModule::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    LOAD_TENSOR(weight);
    LOAD_OPTIONAL_TENSOR(bias);
}

void LayerNorm::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    LOAD_OPTIONAL_TENSOR(weight);
    LOAD_OPTIONAL_TENSOR(bias);
}

void CausalConvPositionEmbedding::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    LOAD_SUBMODULE_EX("conv1.0", conv1);
    LOAD_SUBMODULE_EX("conv2.0", conv2);
}

void InputEmbedding::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    LOAD_SUBMODULE(proj);
    LOAD_SUBMODULE(conv_pos_embed);
}

void TimestepEmbedding::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    LOAD_SUBMODULE_EX("time_mlp.0", time_mlp_0);
    LOAD_SUBMODULE_EX("time_mlp.2", time_mlp_2);
}

void AdaLayerNormZero::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    constexpr std::array<int64_t, 2> plus_one_chunks = { 1, 4 };
    load_adaln_linear(loader, combine_prefix(prefix, "linear"), linear, plus_one_chunks);
    LOAD_SUBMODULE(norm);
}

namespace
{
struct linear_fusion_source
{
    std::string_view prefix;
    const Linear* linear;
};

constexpr int64_t LOADER_INFO_LLM_WEIGHT_FUSION = 1;
constexpr int64_t LOADER_INFO_DIT_WEIGHT_FUSION = 2;
}

static bool try_register_fused_projection(
    gguf_loader& loader,
    std::string_view prefix,
    std::string_view fused_name,
    const vector<linear_fusion_source>& sources,
    Linear& target);

void Attention::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    const std::array<string, 3> subprefixes{
        combine_prefix(prefix, "to_q"),
        combine_prefix(prefix, "to_k"),
        combine_prefix(prefix, "to_v"),
    };

    proj.separate.to_q.OnLoad(loader, subprefixes[0]);
    proj.separate.to_k.OnLoad(loader, subprefixes[1]);
    proj.separate.to_v.OnLoad(loader, subprefixes[2]);
    to_out.OnLoad(loader, combine_prefix(prefix, "to_out.0"));

    qkv_layout = AttentionQkvLayout::separate;
    q_rows = proj.separate.to_q.weight->ne[1];
    k_rows = proj.separate.to_k.weight->ne[1];
    v_rows = proj.separate.to_v.weight->ne[1];

    if (!loader.get_info(LOADER_INFO_DIT_WEIGHT_FUSION, 0))
        return;

    const vector<linear_fusion_source> qkv_sources{
        { subprefixes[0], &proj.separate.to_q },
        { subprefixes[1], &proj.separate.to_k },
        { subprefixes[2], &proj.separate.to_v },
    };
    if (try_register_fused_projection(loader, prefix, "to_qkv", qkv_sources, proj.qkv.to_qkv))
    {
        qkv_layout = AttentionQkvLayout::qkv;
        return;
    }

    const vector<linear_fusion_source> qk_sources{
        { subprefixes[0], &proj.separate.to_q },
        { subprefixes[1], &proj.separate.to_k },
    };
    if (try_register_fused_projection(loader, prefix, "to_qk", qk_sources, proj.qk_v.to_qk))
    {
        qkv_layout = AttentionQkvLayout::qk_v;
        return;
    }

    const vector<linear_fusion_source> qv_sources{
        { subprefixes[0], &proj.separate.to_q },
        { subprefixes[2], &proj.separate.to_v },
    };
    if (try_register_fused_projection(loader, prefix, "to_qv", qv_sources, proj.qv_k.to_qv))
    {
        qkv_layout = AttentionQkvLayout::qv_k;
        return;
    }

    const vector<linear_fusion_source> kv_sources{
        { subprefixes[1], &proj.separate.to_k },
        { subprefixes[2], &proj.separate.to_v },
    };
    if (try_register_fused_projection(loader, prefix, "to_kv", kv_sources, proj.q_kv.to_kv))
    {
        qkv_layout = AttentionQkvLayout::q_kv;
        return;
    }
}

void FeedForward::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    LOAD_SUBMODULE_EX("ff.0.0", ff_0_0);
    LOAD_SUBMODULE_EX("ff.2", ff_2);
}

void DiTBlock::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    LOAD_SUBMODULE(attn_norm);
    LOAD_SUBMODULE(attn);
    LOAD_SUBMODULE(ff_norm);
    LOAD_SUBMODULE(ff);
}

void AdaLayerNorm_Final::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    constexpr std::array<int64_t, 1> plus_one_chunks = { 0 };
    load_adaln_linear(loader, combine_prefix(prefix, "linear"), linear, plus_one_chunks);
    LOAD_SUBMODULE(norm);
}

void DiT::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    LOAD_SUBMODULE(time_embed);
    LOAD_SUBMODULE(input_embed);

    int heads;
    int depth;
    LOAD_METADATA(heads);
    LOAD_METADATA(depth);
    LOAD_METADATA(mel_dim);

    transformer_blocks.resize(depth);
    for (int i = 0; i != depth; ++i)
    {
        auto& block = transformer_blocks[i];
        auto name = format_pooled("{}.transformer_blocks.{}", prefix, i);
        block.OnLoad(loader, name);
        block.attn.heads = heads;
    }

    LOAD_SUBMODULE(norm_out);
    LOAD_SUBMODULE(proj_out);
}

void CausalConditionalCFM::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    LOAD_SUBMODULE(estimator);

    LOAD_METADATA(inference_cfg_rate);

    t_span.resize(diffusion_steps + 1);
    for (int i = 0; i <= diffusion_steps; ++i)
        t_span[i] = 1.f - std::cos(0.5f * 3.14159265358979323846f * i / diffusion_steps);
}

void PreLookaheadLayer::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    LOAD_METADATA(pre_lookahead_len);

    LOAD_SUBMODULE(conv1);
    LOAD_SUBMODULE(conv2);
}

void CausalMaskedDiffWithDiT::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    LOAD_METADATA(token_mel_ratio);

    LOAD_TENSOR_EX("input_embedding.weight", input_embedding);
    LOAD_SUBMODULE(spk_embed_affine_layer);
    LOAD_SUBMODULE(pre_lookahead_layer);
    LOAD_SUBMODULE(decoder);
}

void CausalConvRNNF0Predictor::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    LOAD_SUBMODULE_EX("condnet.0", condnet_0);
    LOAD_SUBMODULE_EX("condnet.2", condnet_2);
    LOAD_SUBMODULE_EX("condnet.4", condnet_4);
    LOAD_SUBMODULE_EX("condnet.6", condnet_6);
    LOAD_SUBMODULE_EX("condnet.8", condnet_8);
    LOAD_SUBMODULE(classifier);
}

void SourceModuleHnNSF::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    LOAD_SUBMODULE(l_linear);
}

void Snake::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    // alpha is clamped against division by zero at load time, so the graph can use a
    // plain reciprocal. Both the clamped alpha and its inverse are derived copies: the
    // source tensor may live in the read-only file mapping, and the upload path then
    // does not need a special epsilon adjustment.
    auto* source = loader.get_gguf_tensor(prefix, "alpha");
    GGML_ASSERT(source->type == GGML_TYPE_F32);

    const auto* data = static_cast<const float*>(ggml_get_data(source));
    const auto count = static_cast<size_t>(ggml_nelements(source));
    const std::array<int64_t, GGML_MAX_DIMS> inv_ne = { 1, static_cast<int64_t>(count), 1, 1 };

    std::array<int64_t, GGML_MAX_DIMS> alpha_ne{};
    std::copy_n(source->ne, GGML_MAX_DIMS, alpha_ne.begin());

    std::vector<float> alpha_data(count);
    std::vector<float> inv_alpha_data(count);
    for (size_t i = 0; i != count; ++i)
    {
        alpha_data[i] = std::abs(data[i]) < no_div_by_zero ? no_div_by_zero : data[i];
        inv_alpha_data[i] = 1.0f / alpha_data[i];
    }

    loader.register_derived_tensor(prefix, "alpha", &alpha, alpha_ne, std::move(alpha_data), true);
    loader.register_derived_tensor(prefix, "inv_alpha", &inv_alpha, inv_ne, std::move(inv_alpha_data));
}

void ResBlock::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    int64_t id;
    GGML_ASSERT(loader.find_metadata_key(combine_prefix(prefix, "dilations"), id));
    GGML_ASSERT(loader.parser.arr_type(id) == GGUF_TYPE_INT32);

    const auto n_dilations = loader.parser.arr_n(id);
    const int* dilations = reinterpret_cast<const int*>(loader.parser.arr_data(id));
    convs.resize(n_dilations);
    for (size_t i = 0; i != n_dilations; ++i)
    {
        auto& [snk1, conv1, snk2, conv2] = convs[i];
        conv1.causal_type = CausalConv1d::causal_type_t::left;
        conv1.d = dilations[i];
        conv2.causal_type = CausalConv1d::causal_type_t::left;
        conv2.d = 1;

        LOAD_SUBMODULE_EX(format_pooled("convs1.{}", i), conv1);
        LOAD_SUBMODULE_EX(format_pooled("convs2.{}", i), conv2);
        LOAD_SUBMODULE_EX(format_pooled("activations1.{}", i), snk1);
        LOAD_SUBMODULE_EX(format_pooled("activations2.{}", i), snk2);
    }
}

void CausalHiFTGenerator::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    LOAD_SUBMODULE(f0_predictor);
    LOAD_SUBMODULE(m_source);
    LOAD_SUBMODULE(conv_pre);
    conv_pre.causal_type = CausalConv1d::causal_type_t::right;

    int num_kernels;
    GGML_ASSERT(loader.get_metadata("sample_rate", reinterpret_cast<uint32_t&>(sampling_rate)));
    LOAD_METADATA(num_kernels);
    LOAD_METADATA(nb_harmonics);
    LOAD_METADATA(nsf_alpha);
    LOAD_METADATA(nsf_voiced_threshold);
    LOAD_METADATA(nsf_sigma);
    LOAD_METADATA(lrelu_slope);
    LOAD_METADATA(audio_limit);
    GGML_ASSERT(loader.get_metadata(prefix, "istft_params.n_fft", nfft));
    GGML_ASSERT(loader.get_metadata(prefix, "istft_params.hop_len", hop_len));

    int64_t id;
    GGML_ASSERT(loader.find_metadata_key(combine_prefix(prefix, "upsample_rates"), id));
    GGML_ASSERT(loader.parser.arr_type(id) == GGUF_TYPE_INT32);

    auto layers = loader.parser.arr_n(id);
    auto upsample_rates = reinterpret_cast<const int*>(loader.parser.arr_data(id));

    ups.resize(layers);
    scale_factor = hop_len;
    for (size_t i = 0; i != layers; ++i)
    {
        auto& up = ups[i];
        int upsample_rate = upsample_rates[i];
        scale_factor *= upsample_rate;
        up.s = upsample_rate;
        LOAD_SUBMODULE_EX(format_pooled("ups.{}", i), up);
    }
    
    source_downs.resize(layers);
    source_resblocks.resize(layers);
    for (size_t i = 0; i != layers - 1; ++i)
    {
        auto down = new CausalConv1dDownSample;
        down->s = 1;
        for (const auto rate : std::ranges::reverse_view(std::span(upsample_rates + 1 + i, layers - i - 1)))
            down->s *= rate;
        source_downs[i].reset(down);

        LOAD_SUBMODULE_EX(format_pooled("source_downs.{}", i), *down);
        LOAD_SUBMODULE_EX(format_pooled("source_resblocks.{}", i), source_resblocks[i]);
    }
    // Final block.
    {
        const auto layer_idx = layers - 1;
        auto conv = new CausalConv1d;
        conv->d = 1;
        conv->causal_type = CausalConv1d::causal_type_t::left;
        source_downs[layer_idx].reset(conv);

        LOAD_SUBMODULE_EX(format_pooled("source_downs.{}", layer_idx), *conv);
        LOAD_SUBMODULE_EX(format_pooled("source_resblocks.{}", layer_idx), source_resblocks[layer_idx]);
    }

    layers *= num_kernels;
    resblocks.resize(layers);
    for (size_t i = 0; i != layers; ++i)
        LOAD_SUBMODULE_EX(format_pooled("resblocks.{}", i), resblocks[i]);

    LOAD_SUBMODULE(conv_post);
    conv_post.causal_type = CausalConv1d::causal_type_t::left;
}

static void append_tensor_bytes(std::vector<uint8_t>& bytes, const ggml_tensor* tensor)
{
    const auto size = ggml_nbytes(tensor);
    const auto old = bytes.size();
    bytes.resize(old + size);
    std::memcpy(bytes.data() + old, ggml_get_data(tensor), size);
}

static bool can_fuse_linears(
    const vector<linear_fusion_source>& sources,
    bool require_same_rows,
    ggml_type* type,
    int64_t* ne0,
    int64_t* total_rows)
{
    vector<ggml_tensor*> weights;
    weights.reserve(sources.size());
    for (const auto& source : sources)
        weights.push_back(source.linear->weight);

    if (!can_fuse_weight_group(std::span(weights), require_same_rows))
        return false;

    *type = weights.front()->type;
    *ne0 = weights.front()->ne[0];
    *total_rows = 0;
    for (auto* weight : weights)
        *total_rows += weight->ne[1];
    return true;
}

static std::vector<uint8_t> fused_weight_bytes(const vector<linear_fusion_source>& sources)
{
    std::vector<uint8_t> bytes;
    size_t total = 0;
    for (const auto& source : sources)
        total += ggml_nbytes(source.linear->weight);

    bytes.reserve(total);
    for (const auto& source : sources)
        append_tensor_bytes(bytes, source.linear->weight);
    return bytes;
}

static std::vector<float> fused_bias_bytes(const vector<linear_fusion_source>& sources, int64_t total_rows)
{
    bool any_bias = false;
    std::vector<float> bias(static_cast<size_t>(total_rows), 0.0f);
    int64_t offset = 0;

    for (const auto& source : sources)
    {
        const auto rows = source.linear->weight->ne[1];
        const auto* tensor = source.linear->bias;
        if (tensor)
        {
            GGML_ASSERT(tensor->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_nelements(tensor) == rows);
            std::memcpy(bias.data() + offset, ggml_get_data(tensor), sizeof(float) * static_cast<size_t>(rows));
            any_bias = true;
        }

        offset += rows;
    }

    if (!any_bias)
        return {};
    return bias;
}

static void register_fused_linear(
    gguf_loader& loader,
    std::string_view prefix,
    std::string_view name,
    Linear& target,
    ggml_type type,
    int64_t ne0,
    int64_t total_rows,
    std::vector<uint8_t>&& weight_bytes,
    std::vector<float>&& bias_data)
{
    target.weight = nullptr;
    target.bias = nullptr;

    loader.register_derived_tensor(
        prefix,
        format_pooled("{}.weight", name).c_str(),
        &target.weight,
        type,
        { ne0, total_rows, 1, 1 },
        std::move(weight_bytes),
        true);

    if (!bias_data.empty())
    {
        loader.register_derived_tensor(
            prefix,
            format_pooled("{}.bias", name).c_str(),
            &target.bias,
            { total_rows, 1, 1, 1 },
            std::move(bias_data),
            true);
    }
}

static bool try_register_fused_projection(
    gguf_loader& loader,
    std::string_view prefix,
    std::string_view fused_name,
    const vector<linear_fusion_source>& sources,
    Linear& target)
{
    ggml_type type;
    int64_t ne0;
    int64_t total_rows;
    if (!can_fuse_linears(sources, false, &type, &ne0, &total_rows))
        return false;

    auto weight_bytes = fused_weight_bytes(sources);
    auto bias_data = fused_bias_bytes(sources, total_rows);

    for (const auto& source : sources)
        loader.unregister_module(source.prefix);

    register_fused_linear(
        loader,
        prefix,
        fused_name,
        target,
        type,
        ne0,
        total_rows,
        std::move(weight_bytes),
        std::move(bias_data));
    return true;
}

void Qwen2MLP::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    LOAD_SUBMODULE(gate_proj);
    LOAD_SUBMODULE(up_proj);
    LOAD_SUBMODULE(down_proj);

    gate_up_fused = false;
    if (!loader.get_info(LOADER_INFO_LLM_WEIGHT_FUSION, 0))
        return;

    const std::array<string, 2> subprefixes{
        combine_prefix(prefix, "gate_proj"),
        combine_prefix(prefix, "up_proj"),
    };
    const vector<linear_fusion_source> sources{
        { subprefixes[0], &gate_proj },
        { subprefixes[1], &up_proj },
    };

    ggml_type type;
    int64_t ne0;
    int64_t total_rows;
    if (!can_fuse_linears(sources, true, &type, &ne0, &total_rows))
        return;

    auto weight_bytes = fused_weight_bytes(sources);
    std::vector<float> bias_data;

    for (const auto& source : sources)
        loader.unregister_module(source.prefix);

    register_fused_linear(
        loader,
        prefix,
        "gate_up_proj",
        gate_up_proj,
        type,
        ne0,
        total_rows,
        std::move(weight_bytes),
        std::move(bias_data));
    gate_up_fused = true;
}

void Qwen2RMSNorm::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    LOAD_TENSOR(weight);
}

void Qwen2Attention::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    const std::array<string, 3> subprefixes{
        combine_prefix(prefix, "q_proj"),
        combine_prefix(prefix, "k_proj"),
        combine_prefix(prefix, "v_proj"),
    };
    auto o_name = combine_prefix(prefix, "o_proj");

    proj.separate.q_proj.OnLoad(loader, subprefixes[0]);
    proj.separate.k_proj.OnLoad(loader, subprefixes[1]);
    proj.separate.v_proj.OnLoad(loader, subprefixes[2]);
    o_proj.OnLoad(loader, o_name);

    qkv_layout = AttentionQkvLayout::separate;
    q_rows = proj.separate.q_proj.weight->ne[1];
    k_rows = proj.separate.k_proj.weight->ne[1];
    v_rows = proj.separate.v_proj.weight->ne[1];

    if (!loader.get_info(LOADER_INFO_LLM_WEIGHT_FUSION, 0))
        return;

    const vector<linear_fusion_source> qkv_sources{
        { subprefixes[0], &proj.separate.q_proj },
        { subprefixes[1], &proj.separate.k_proj },
        { subprefixes[2], &proj.separate.v_proj },
    };
    if (try_register_fused_projection(loader, prefix, "qkv", qkv_sources, proj.qkv.qkv_proj))
    {
        qkv_layout = AttentionQkvLayout::qkv;
        return;
    }

    const vector<linear_fusion_source> qk_sources{
        { subprefixes[0], &proj.separate.q_proj },
        { subprefixes[1], &proj.separate.k_proj },
    };
    if (try_register_fused_projection(loader, prefix, "qk", qk_sources, proj.qk_v.qk_proj))
    {
        qkv_layout = AttentionQkvLayout::qk_v;
        return;
    }

    const vector<linear_fusion_source> qv_sources{
        { subprefixes[0], &proj.separate.q_proj },
        { subprefixes[2], &proj.separate.v_proj },
    };
    if (try_register_fused_projection(loader, prefix, "qv", qv_sources, proj.qv_k.qv_proj))
    {
        qkv_layout = AttentionQkvLayout::qv_k;
        return;
    }

    const vector<linear_fusion_source> kv_sources{
        { subprefixes[1], &proj.separate.k_proj },
        { subprefixes[2], &proj.separate.v_proj },
    };
    if (try_register_fused_projection(loader, prefix, "kv", kv_sources, proj.q_kv.kv_proj))
    {
        qkv_layout = AttentionQkvLayout::q_kv;
        return;
    }
}

void Qwen2DecoderLayer::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    LOAD_SUBMODULE(self_attn);
    LOAD_SUBMODULE(mlp);
    LOAD_SUBMODULE(input_layernorm);
    LOAD_SUBMODULE(post_attention_layernorm);
}

void CosyVoice3LM::OnLoad(gguf_loader& loader, std::string_view prefix)
{
    LOAD_TENSOR_EX("embed_tokens.weight", embed_tokens_weight);
    LOAD_TENSOR_EX("speech_embedding.weight", speech_embedding_weight);
    LOAD_SUBMODULE(norm);
    LOAD_SUBMODULE(llm_decoder);

    int num_hidden_layers;
    LOAD_METADATA(num_hidden_layers);
    LOAD_METADATA(num_attention_heads);
    LOAD_METADATA(num_key_value_heads);
    LOAD_METADATA(rms_norm_eps);
    LOAD_METADATA(rope_theta);
    LOAD_METADATA(sos_token_id);
    LOAD_METADATA(task_token_id);

    GGML_ASSERT(embed_tokens_weight->ne[0] == speech_embedding_weight->ne[0]);
    layers.resize(num_hidden_layers);

    auto layers_prefix = combine_prefix(prefix, "layers");
    for (int i = 0; i != num_hidden_layers; ++i)
    {
        auto& layer = layers[i];
        auto name = format_pooled("{}.{}", layers_prefix, i);
        LOAD_SUBMODULE_EX(name, layer);
    }
}

static ggml_type cosyvoice_kv_cache_type_to_ggml(cosyvoice_kv_cache_type_t t)
{
    switch (t)
    {
    case COSYVOICE_KV_CACHE_TYPE_F32: return GGML_TYPE_F32;
    case COSYVOICE_KV_CACHE_TYPE_F16: return GGML_TYPE_F16;
    case COSYVOICE_KV_CACHE_TYPE_Q8_0: return GGML_TYPE_Q8_0;
    case COSYVOICE_KV_CACHE_TYPE_Q5_1: return GGML_TYPE_Q5_1;
    case COSYVOICE_KV_CACHE_TYPE_Q5_0: return GGML_TYPE_Q5_0;
    case COSYVOICE_KV_CACHE_TYPE_Q4_1: return GGML_TYPE_Q4_1;
    case COSYVOICE_KV_CACHE_TYPE_Q4_0: return GGML_TYPE_Q4_0;
    case COSYVOICE_KV_CACHE_TYPE_BF16: return GGML_TYPE_BF16;
    case COSYVOICE_KV_CACHE_TYPE_F8_E4M3: return GGML_TYPE_F8_E4M3;
    default: GGML_ABORT("unexpected kv cache type");
    }
}

static cosyvoice_kv_cache_type_t cosyvoice_ggml_to_kv_cache_type(ggml_type t)
{
    switch (t)
    {
    case GGML_TYPE_F32: return COSYVOICE_KV_CACHE_TYPE_F32;
    case GGML_TYPE_F16: return COSYVOICE_KV_CACHE_TYPE_F16;
    case GGML_TYPE_Q8_0: return COSYVOICE_KV_CACHE_TYPE_Q8_0;
    case GGML_TYPE_Q5_1: return COSYVOICE_KV_CACHE_TYPE_Q5_1;
    case GGML_TYPE_Q5_0: return COSYVOICE_KV_CACHE_TYPE_Q5_0;
    case GGML_TYPE_Q4_1: return COSYVOICE_KV_CACHE_TYPE_Q4_1;
    case GGML_TYPE_Q4_0: return COSYVOICE_KV_CACHE_TYPE_Q4_0;
    case GGML_TYPE_BF16: return COSYVOICE_KV_CACHE_TYPE_BF16;
    case GGML_TYPE_F8_E4M3: return COSYVOICE_KV_CACHE_TYPE_F8_E4M3;
    default: GGML_ABORT("unexpected ggml type for kv cache");
    }
}

static ggml_type cosyvoice_get_kv_fallback_type(ggml_type t)
{
    switch (t)
    {
    case GGML_TYPE_Q4_0: return GGML_TYPE_Q4_1;
    case GGML_TYPE_Q4_1: return GGML_TYPE_Q5_0;
    case GGML_TYPE_Q5_0: return GGML_TYPE_Q5_1;
    case GGML_TYPE_Q5_1: return GGML_TYPE_Q8_0;
    case GGML_TYPE_Q8_0: return GGML_TYPE_F16;
    case GGML_TYPE_F16:  return GGML_TYPE_F32;
    case GGML_TYPE_BF16: return GGML_TYPE_F16;
    case GGML_TYPE_F8_E4M3: return GGML_TYPE_Q8_0;
    default: GGML_ABORT("fatal error");
    }
}

union kv_cache_type_union
{
    struct
    {
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__) || defined(_BYTE_ORDER) && (_BYTE_ORDER == _BIG_ENDIAN) || defined(__BIG_ENDIAN__) && !defined(__LITTLE_ENDIAN__) || defined(__ARMEB__) || defined(__MIPSEB__) || defined(__sparc__)
        uint32_t                    kv_cache_separate_buffers : 1;
        cosyvoice_kv_cache_type_t : 16;
        cosyvoice_kv_cache_type_t   kv_cache_fallback : 5;
        cosyvoice_kv_cache_type_t   v_cache_type : 5;
        cosyvoice_kv_cache_type_t   k_cache_type : 5;
#else
        cosyvoice_kv_cache_type_t   k_cache_type : 5;
        cosyvoice_kv_cache_type_t   v_cache_type : 5;
        cosyvoice_kv_cache_type_t   kv_cache_fallback : 5;
        cosyvoice_kv_cache_type_t : 16;
        uint32_t                    kv_cache_separate_buffers : 1;
#endif
    };
    cosyvoice_kv_cache_type_t       kv_cache_type;
};

static std::tuple<ggml_type, ggml_type> cosyvoice_check_kv_cache_types(
    ggml_context* ctx, ggml_backend_t backend,
    bool& fattn, int num_attn_heads, int num_kv_heads,
    int64_t q_rows, int64_t k_rows, int64_t v_rows,
    bool kv_fallback, kv_cache_type_union& kv_type_union)
{
    ggml_type k_type, v_type;

    if (fattn)
    {
        auto fattn_check = [&](ggml_type check_k, ggml_type check_v) -> bool
        {
            const auto k_head_dim = k_rows / num_kv_heads;
            const auto v_head_dim = v_rows / num_kv_heads;

            auto position_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
            auto q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, q_rows / num_attn_heads, 1, num_attn_heads, 1);
            auto k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k_head_dim * num_kv_heads, 1, 1);
            auto v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, v_head_dim * num_kv_heads, 1, 1);
            auto cached_k = ggml_new_tensor_3d(ctx, check_k, k_head_dim * num_kv_heads, 1, 1);
            auto cached_v = ggml_new_tensor_3d(ctx, check_v, v_head_dim * num_kv_heads, 1, 1);

            cached_k = ggml_set_rows(ctx, cached_k, k, position_ids);
            cached_v = ggml_set_rows(ctx, cached_v, v, position_ids);
            if (!ggml_backend_supports_op(backend, cached_k) || !ggml_backend_supports_op(backend, cached_v))
                return false;

            cached_k = ggml_view_4d(ctx, cached_k, k_head_dim, num_kv_heads, 1, 1, cached_k->nb[1] / num_kv_heads, cached_k->nb[1], cached_k->nb[2], 0);
            cached_k = ggml_permute(ctx, cached_k, 0, 2, 1, 3);
            cached_v = ggml_view_4d(ctx, cached_v, v_head_dim, num_kv_heads, 1, 1, cached_v->nb[1] / num_kv_heads, cached_v->nb[1], cached_v->nb[2], 0);
            cached_v = ggml_permute(ctx, cached_v, 0, 2, 1, 3);

            auto o = ggml_flash_attn_ext(ctx, q, cached_k, cached_v, nullptr, 1.f / std::sqrt(static_cast<float>(k_head_dim)), 0.f, 0.f);
            return ggml_backend_supports_op(backend, o);
        };

        fattn = fattn_check(GGML_TYPE_F32, GGML_TYPE_F32);
        if (fattn)
        {
            if (kv_fallback)
            {
                ggml_type cur_type;

                do
                {
                    if (kv_type_union.kv_cache_separate_buffers)
                    {
                        if (k_type = cosyvoice_kv_cache_type_to_ggml(kv_type_union.k_cache_type),
                            v_type = cosyvoice_kv_cache_type_to_ggml(kv_type_union.v_cache_type);
                            fattn_check(k_type, v_type))
                        {
                            kv_type_union.kv_cache_type = COSYVOICE_MAKE_SEPARATE_KV_CACHE(
                                kv_type_union.k_cache_type,
                                kv_type_union.v_cache_type,
                                kv_type_union.v_cache_type);
                            break;
                        }

                        cur_type = cosyvoice_kv_cache_type_to_ggml(kv_type_union.kv_cache_fallback);
                    }
                    else
                        cur_type = cosyvoice_kv_cache_type_to_ggml(kv_type_union.kv_cache_type);

                    do
                    {
                        if (fattn_check(cur_type, cur_type))
                        {
                            k_type = cur_type;
                            v_type = cur_type;
                            kv_type_union.kv_cache_type = cosyvoice_ggml_to_kv_cache_type(cur_type);
                            break;
                        }

                        cur_type = cosyvoice_get_kv_fallback_type(cur_type);
                    } while (cur_type != GGML_TYPE_F32);

                    if (kv_type_union.kv_cache_separate_buffers)
                        kv_type_union.kv_cache_type = COSYVOICE_MAKE_SEPARATE_KV_CACHE(
                            cosyvoice_ggml_to_kv_cache_type(k_type),
                            cosyvoice_ggml_to_kv_cache_type(v_type),
                            cosyvoice_ggml_to_kv_cache_type(v_type));
                } while (false);
            }
            else if (kv_type_union.kv_cache_separate_buffers)
            {
                k_type = cosyvoice_kv_cache_type_to_ggml(kv_type_union.k_cache_type);
                v_type = cosyvoice_kv_cache_type_to_ggml(kv_type_union.v_cache_type);
                fattn = fattn_check(k_type, v_type);
                if (fattn)
                    kv_type_union.kv_cache_type = COSYVOICE_MAKE_SEPARATE_KV_CACHE(
                        kv_type_union.k_cache_type,
                        kv_type_union.v_cache_type,
                        kv_type_union.v_cache_type);
            }
            else
            {
                k_type = cosyvoice_kv_cache_type_to_ggml(kv_type_union.kv_cache_type);
                v_type = k_type;
                fattn = fattn_check(k_type, v_type);
            }
        }
    }

    if (!fattn)
    {
        ggml_type cur_type;
        auto attn_check = [&](ggml_type check_k, ggml_type check_v) -> bool
        {
            if (ggml_is_quantized(check_v)) return false;

            const auto k_head_dim = k_rows / num_kv_heads;
            const auto v_head_dim = v_rows / num_kv_heads;

            auto position_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
            auto q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, q_rows / num_attn_heads, 1, num_attn_heads, 1);
            auto k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k_head_dim * num_kv_heads, 1, 1);
            auto cached_k = ggml_new_tensor_3d(ctx, check_k, k_head_dim * num_kv_heads, 1, 1);

            // K: head-merged cache rows scattered by position ids, then viewed back into
            // heads and permuted (see cosyvoice_kv_cache::update_cache)
            cached_k = ggml_set_rows(ctx, cached_k, k, position_ids);
            cached_k = ggml_view_4d(ctx, cached_k, k_head_dim, num_kv_heads, 1, 1, cached_k->nb[1] / num_kv_heads, cached_k->nb[1], cached_k->nb[2], 0);
            cached_k = ggml_permute(ctx, cached_k, 0, 2, 1, 3);

            // V: stored transposed and updated element-wise through the flattened cache
            // via v_idxs (see cosyvoice_kv_cache::update_cache)
            auto v = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, v_head_dim * num_kv_heads);
            auto cached_v = ggml_new_tensor_2d(ctx, check_v, 1, v_head_dim * num_kv_heads);
            auto v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, v_head_dim * num_kv_heads);
            auto v_flat = ggml_reshape_2d(ctx, v, 1, ggml_nelements(v));
            auto cached_v_flat = ggml_reshape_2d(ctx, cached_v, 1, ggml_nelements(cached_v));
            cached_v = ggml_set_rows(ctx, cached_v_flat, v_flat, v_idxs);
            cached_v = ggml_view_4d(ctx, cached_v, 1, v_head_dim, num_kv_heads, 1, cached_v->nb[1], v_head_dim * cached_v->nb[1], cached_v->nb[2], 0);

            if (!ggml_backend_supports_op(backend, cached_k) || !ggml_backend_supports_op(backend, cached_v))
                return false;

            auto s = ggml_mul_mat(ctx, cached_k, q);
            auto o = ggml_mul_mat(ctx, cached_v, s);
            return ggml_backend_supports_op(backend, o) && ggml_backend_supports_op(backend, s);
        };

        do
        {
            if (kv_type_union.kv_cache_separate_buffers)
            {
                if (k_type = cosyvoice_kv_cache_type_to_ggml(kv_type_union.k_cache_type),
                    v_type = cosyvoice_kv_cache_type_to_ggml(kv_type_union.v_cache_type);
                    attn_check(k_type, v_type))
                {
                    kv_type_union.kv_cache_type = COSYVOICE_MAKE_SEPARATE_KV_CACHE(
                        kv_type_union.k_cache_type,
                        kv_type_union.v_cache_type,
                        kv_type_union.v_cache_type);
                    break;
                }
                else if (kv_fallback && attn_check(k_type, GGML_TYPE_F16))
                {
                    k_type = cosyvoice_kv_cache_type_to_ggml(kv_type_union.k_cache_type);
                    v_type = GGML_TYPE_F16;
                    kv_type_union.kv_cache_type = COSYVOICE_MAKE_SEPARATE_KV_CACHE(
                        kv_type_union.k_cache_type,
                        COSYVOICE_KV_CACHE_TYPE_F16,
                        COSYVOICE_KV_CACHE_TYPE_F16);
                    break;
                }
                else
                    cur_type = cosyvoice_kv_cache_type_to_ggml(kv_type_union.kv_cache_fallback);
            }
            else
                cur_type = cosyvoice_kv_cache_type_to_ggml(kv_type_union.kv_cache_type);

            if (kv_type_union.kv_cache_separate_buffers)
            {
                v_type = ggml_is_quantized(cur_type) ? GGML_TYPE_F16 : cur_type;
                do
                {
                    if (attn_check(cur_type, v_type))
                    {
                        k_type = cur_type;
                        break;
                    }

                    GGML_ASSERT(kv_fallback);
                    cur_type = cosyvoice_get_kv_fallback_type(cur_type);
                } while (cur_type != GGML_TYPE_F32);

                kv_type_union.kv_cache_type = COSYVOICE_MAKE_SEPARATE_KV_CACHE(
                    cosyvoice_ggml_to_kv_cache_type(cur_type),
                    cosyvoice_ggml_to_kv_cache_type(v_type),
                    cosyvoice_ggml_to_kv_cache_type(v_type));

                k_type = cur_type;
            }
            else
            {
                if (attn_check(cur_type, cur_type))
                {
                    k_type = cur_type;
                    v_type = cur_type;
                    kv_type_union.kv_cache_type = cosyvoice_ggml_to_kv_cache_type(cur_type);
                    break;
                }
                else
                {
                    GGML_ASSERT(kv_fallback);
                    cur_type = GGML_TYPE_F16;
                }
                k_type = cur_type;
                v_type = cur_type;
                kv_type_union.kv_cache_type = cosyvoice_ggml_to_kv_cache_type(cur_type);
            }
        } while (false);
    }

    return { k_type, v_type };
}

void cosyvoice_model_3::load(gguf_loader& loader)
{
    auto& flow = cv3_shared->flow;
    auto& hift = cv3_shared->hift;
    auto& llm = cv3_shared->llm;

    {
        // Resolve the effective number of diffusion steps before the flow submodule
        // is loaded (which sizes t_span) and before the DiT KV slots are clamped.
        // Precedence: params override (v4) > GGUF metadata > default 10, clamped to [1, MAX].
        int32_t md_steps = 10;
        loader.get_metadata("decoder", "diffusion_steps", md_steps);

        const int32_t req_steps = shared->params.diffusion_steps;
        int diffusion_steps = req_steps > 0 ? req_steps : md_steps;
        if (diffusion_steps < 1)
            diffusion_steps = 1;
        if (diffusion_steps > CausalConditionalCFM::MAX_DIFFUSION_STEPS)
        {
            cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_WARN,
                format_pooled("decoder.diffusion_steps {} clamped to the maximum of {}.\n", diffusion_steps, CausalConditionalCFM::MAX_DIFFUSION_STEPS).c_str());
            diffusion_steps = CausalConditionalCFM::MAX_DIFFUSION_STEPS;
        }
        flow.decoder.diffusion_steps = diffusion_steps;

        auto& n_fixed_slots = shared->params.dit_kv_fixed_slots;
        auto& n_offloadable_slots = shared->params.dit_kv_offloadable_slots;
        if (n_fixed_slots > static_cast<uint32_t>(diffusion_steps))
            n_fixed_slots = diffusion_steps;
        if (n_offloadable_slots + n_fixed_slots > static_cast<uint32_t>(diffusion_steps))
            n_offloadable_slots = diffusion_steps - n_fixed_slots;

        // Physical slot counts backing the logical slots. 0 disables sharing (one
        // physical slot per logical slot); a positive value merges adjacent steps
        // into that many groups, each sharing one KV cache.
        auto& actual_fixed = shared->params.dit_kv_actual_fixed_slots;
        auto& actual_offloadable = shared->params.dit_kv_actual_offloadable_slots;
        if (actual_fixed == 0 || actual_fixed > n_fixed_slots)
            actual_fixed = n_fixed_slots;
        if (actual_offloadable == 0 || actual_offloadable > n_offloadable_slots)
            actual_offloadable = n_offloadable_slots;
    }


    // Weight fusion copies rows out of the GGUF file into new tensors, which is
    // incompatible with zero-copy weight views over host memory.
    const auto weight_fusion_requested = [](const char* env_name, bool requested)
    {
        const auto env = get_env_var(env_name);
        const bool disabled_by_env = env && !env->empty() && *env == "0";
        return requested && !disabled_by_env;
    };

    loader.set_info(LOADER_INFO_LLM_WEIGHT_FUSION,
        (weight_fusion_requested("COSYVOICE_LLM_WEIGHT_FUSION", shared->params.llm_weight_fusion) && !shared->host_alias) ? 1 : 0);
    loader.set_info(LOADER_INFO_DIT_WEIGHT_FUSION,
        (weight_fusion_requested("COSYVOICE_DIT_WEIGHT_FUSION", shared->params.dit_weight_fusion) && !shared->host_alias) ? 1 : 0);

    flow.OnLoad(loader, {});
    hift.OnLoad(loader, {});
    llm.OnLoad(loader, {});

    std::array<size_t, 4> attention_group_counts{};
    size_t fusion_group_count = 0;
    size_t gate_up_group_count = 0;
    for (const auto& layer : llm.layers)
    {
        const auto layout = layer.self_attn.qkv_layout;
        if (layout != AttentionQkvLayout::separate)
        {
            ++fusion_group_count;
            ++attention_group_counts[static_cast<size_t>(layout) - static_cast<size_t>(AttentionQkvLayout::qkv)];
        }
        if (layer.mlp.gate_up_fused)
        {
            ++fusion_group_count;
            ++gate_up_group_count;
        }
    }

    if (fusion_group_count != 0)
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_INFO, format_pooled(
            "llm: fusing {} weight groups (attention qkv={} qk_v={} qv_k={} q_kv={}, gate_up={})\n",
            fusion_group_count,
            attention_group_counts[0], attention_group_counts[1],
            attention_group_counts[2], attention_group_counts[3],
            gate_up_group_count).c_str());

    std::array<size_t, 4> dit_attention_group_counts{};
    size_t dit_fusion_group_count = 0;
    for (const auto& block : flow.decoder.estimator.transformer_blocks)
    {
        const auto layout = block.attn.qkv_layout;
        if (layout != AttentionQkvLayout::separate)
        {
            ++dit_fusion_group_count;
            ++dit_attention_group_counts[static_cast<size_t>(layout) - static_cast<size_t>(AttentionQkvLayout::qkv)];
        }
    }

    if (dit_fusion_group_count != 0)
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_INFO, format_pooled(
            "dit: fusing {} attention weight groups (qkv={} qk_v={} qv_k={} q_kv={})\n",
            dit_fusion_group_count,
            dit_attention_group_counts[0], dit_attention_group_counts[1],
            dit_attention_group_counts[2], dit_attention_group_counts[3]).c_str());

    auto& tensors = loader.tensors;

    ggml_init_params params =
    {
        .mem_size = (tensors.size() + loader.derived_tensors.size() + 6 + 2 * shared->params.n_workers) * ggml_tensor_overhead(),
        .mem_buffer = nullptr,
        .no_alloc = true
    };

    // init sinusodal position embedding
    constexpr int dim = 256;
    constexpr int half_dim = dim / 2;

    auto emb_buffer = std::make_unique<float[]>(half_dim);
    const auto emb = std::log(10000.f) / (half_dim - 1);

    for (int i = 0; i != half_dim; ++i)
        emb_buffer[i] = std::exp(i * -emb) * 1000;

    auto backend = worker->backend.get();
    auto cpu_backend = worker->cpu_backend.get();
    auto buft = ggml_backend_get_default_buffer_type(backend);
    auto alignment = ggml_backend_buft_get_alignment(buft);

    const auto has_f8_weights = std::any_of(tensors.begin(), tensors.end(),
        [](const auto& entry) { return (*entry.second)->type == GGML_TYPE_F8_E4M3; })
        || std::any_of(loader.derived_tensors.begin(), loader.derived_tensors.end(),
            [](const auto& derived) { return derived.type == GGML_TYPE_F8_E4M3; });
    if (has_f8_weights && !supports_mul_mat(backend, worker->ctx0.get(), GGML_TYPE_F8_E4M3))
    {
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(ggml_backend_get_device(backend), &props);
        throw std::runtime_error(std::format(
            "The model contains F8_E4M3 weight tensors, but the {} backend does not support "
            "matrix multiplication with F8_E4M3 weights. Re-quantize the model with a type "
            "supported by this backend (for example F16 or Q8_0).\n",
            props.name));
    }

    // When the weights point into host memory (a file mapping or a caller-owned buffer
    // from a zero-copy in-memory load), they can be used in place: the host buffer below
    // wraps that memory and tensors point into it without an upload. Only the CPU device
    // advertises buffer_from_host_ptr; GPUs keep using the copy path. The alias was
    // aligned and range-checked against the parsed tensors before loading started.

    if (shared->host_alias)
    {
        size_t max_tensor_size = 0;
        for (const auto& [name, tensor] : tensors)
            max_tensor_size = std::max(max_tensor_size, ggml_nbytes(*tensor));

        shared->host_buffer.reset(ggml_backend_dev_buffer_from_host_ptr(
            ggml_backend_get_device(backend),
            const_cast<void*>(shared->host_alias),
            shared->host_alias_size,
            max_tensor_size));
        if (!shared->host_buffer)
            throw std::runtime_error("Failed to map the model weights from host memory.\n");
    }

    auto query_alloc_size = [&](ggml_type type, const std::array<int64_t, GGML_MAX_DIMS>& ne)
    {
        ggml_init_params probe_params =
        {
            .mem_size = 4 * ggml_tensor_overhead(),
            .mem_buffer = nullptr,
            .no_alloc = true
        };
        ggml_context_ptr probe(ggml_init(probe_params));
        if (!probe)
            throw std::runtime_error("Failed to create a probe context for a derived tensor.\n");
        auto tensor = ggml_new_tensor(probe.get(), type, GGML_MAX_DIMS, ne.data());
        return ggml_backend_buft_get_alloc_size(buft, tensor);
    };

    size_t mem_size = get_aligned_size(sizeof(float) * half_dim, alignment)
        + get_aligned_size(sizeof(float) * (hift.nfft / 2 + 1), alignment)
        + get_aligned_size(sizeof(float) * (hift.nfft / 2 + 1) * hift.nfft, alignment) * 2
        + get_aligned_size(sizeof(float) * (hift.nfft / 2 + 1) * hift.nfft, alignment) * 2
        + get_aligned_size(sizeof(int) * shared->params.n_batch, alignment) * shared->params.n_workers;
    for (const auto& [name, tensor] : tensors)
        if (tensor != &llm.embed_tokens_weight
            && tensor != &llm.speech_embedding_weight
            && !shared->host_alias)
            mem_size += get_aligned_size(ggml_backend_buft_get_alloc_size(buft, *tensor), alignment);
    for (const auto& derived : loader.derived_tensors)
        mem_size += get_aligned_size(query_alloc_size(derived.type, derived.ne), alignment);

    // Split the packed weights over as many buffers as needed: some backends
    // cannot create a single allocation above a device limit (reported through
    // get_max_size) and the packed set exceeds that limit on some drivers.
    const size_t device_total = mem_size;
    size_t max_buffer_size = ggml_backend_get_max_size(backend);

    // Debug knob: override the largest weight allocation so the multi-buffer
    // path can be exercised on backends that report no limit (CUDA and CPU
    // return SIZE_MAX). The value is in bytes; 0 removes the cap.
    if (const auto env = get_env_var("COSYVOICE_MAX_WEIGHT_BUFFER_SIZE"); env && !env->empty())
    {
        const auto* const end = env->data() + env->size();
        size_t requested = 0;
        const auto [ptr, ec] = std::from_chars(env->data(), end, requested);
        if (ec == std::errc{} && ptr == end)
        {
            max_buffer_size = requested != 0 ? requested : std::numeric_limits<size_t>::max();
            cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_INFO, format_pooled(
                "weights: max buffer size overridden to {} bytes (COSYVOICE_MAX_WEIGHT_BUFFER_SIZE)\n",
                max_buffer_size).c_str());

            constexpr size_t small_buffer_warn_bytes = 64ull * 1024ull * 1024ull;
            if (requested != 0 && requested < small_buffer_warn_bytes)
                cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_WARN, format_pooled(
                    "weights: COSYVOICE_MAX_WEIGHT_BUFFER_SIZE={} is very small; this creates many device "
                    "buffers and can slow down loading or fragment device memory.\n", requested).c_str());
        }
        else
            cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_WARN, format_pooled(
                "weights: ignoring invalid COSYVOICE_MAX_WEIGHT_BUFFER_SIZE=\"{}\"\n", *env).c_str());
    }

    vector<ggml_backend_buffer_ptr> device_buffers;
    size_t device_bytes_left = device_total;
    size_t device_buffer_used = 0;
    size_t device_buffer_capacity = 0;
    char* buffer_base = nullptr;

    auto alloc_device_bytes = [&](size_t size) -> char*
    {
        if (device_buffers.empty() || device_buffer_used + size > device_buffer_capacity)
        {
            if (device_buffer_capacity < device_bytes_left)
                device_bytes_left -= device_buffer_capacity;
            else
                device_bytes_left = 0;

            const auto capacity = std::max(std::min(max_buffer_size, device_bytes_left), size);
            auto buffer = ggml_backend_buft_alloc_buffer(buft, capacity);
            if (!buffer)
                throw std::runtime_error(std::format(
                    "Failed to allocate a {} byte buffer for the model weights (max {} bytes per buffer).\n",
                    capacity, max_buffer_size));

            device_buffers.emplace_back(buffer);
            buffer_base = reinterpret_cast<char*>(ggml_backend_buffer_get_base(device_buffers.back().get()));
            device_buffer_used = 0;
            device_buffer_capacity = capacity;
        }

        auto ptr = buffer_base + device_buffer_used;
        device_buffer_used += size;
        return ptr;
    };

    auto alloc_device_tensor = [&](ggml_tensor* tensor)
    {
        const auto size = get_aligned_size(ggml_backend_buft_get_alloc_size(buft, tensor), alignment);
        if (size > max_buffer_size)
            throw std::runtime_error(std::format(
                "Tensor '{}' needs {} bytes, which exceeds the maximum weight buffer size ({} bytes). "
                "The backend limit or COSYVOICE_MAX_WEIGHT_BUFFER_SIZE is too small for this model.\n",
                tensor->name, size, max_buffer_size));

        auto* ptr = alloc_device_bytes(size);
        ggml_backend_tensor_alloc(device_buffers.back().get(), tensor, ptr);
    };

    // The UMA probe uses the first buffer's base as scratch space, so it has to
    // run before the weights are uploaded.
    alloc_device_bytes(0);
    shared->backend_uma = backend_looks_uma(backend, device_buffers.front().get());

    shared->ctx.reset(ggml_init(params));

    mem_size = sizeof(float) * hift.nfft;
    if (!shared->host_alias)
        mem_size += ggml_backend_buft_get_alloc_size(ggml_backend_cpu_buffer_type(), llm.embed_tokens_weight)
            + ggml_backend_buft_get_alloc_size(ggml_backend_cpu_buffer_type(), llm.speech_embedding_weight);
    shared->cpu_buffer.reset(ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(cpu_backend), mem_size));
    auto cpu_buffer_base = reinterpret_cast<char*>(ggml_backend_buffer_get_base(shared->cpu_buffer.get()));

    auto set_tensor = [&](ggml_tensor* tensor, const void* data, size_t size, size_t offset = 0)
    {
        ggml_backend_tensor_set_async(backend, tensor, data, offset, size);
    };
    auto set_cpu_tensor = [&](ggml_tensor* tensor, const void* data, size_t size)
    {
        ggml_backend_tensor_set(tensor, data, 0, size);
        cpu_buffer_base += ggml_backend_buft_get_alloc_size(ggml_backend_get_default_buffer_type(cpu_backend), tensor);
    };
    flow.decoder.estimator.time_embed.time_embed.emb = ggml_new_tensor_1d(shared->ctx.get(), GGML_TYPE_F32, half_dim);
    alloc_device_tensor(flow.decoder.estimator.time_embed.time_embed.emb);
    set_tensor(flow.decoder.estimator.time_embed.time_embed.emb, emb_buffer.get(), sizeof(float) * half_dim);

    for (const auto& [name, tensor] : tensors)
    {
        size_t tensor_size = ggml_nbytes(*tensor);
        auto new_tensor = ggml_new_tensor(shared->ctx.get(), (*tensor)->type, GGML_MAX_DIMS, (*tensor)->ne);
        ggml_set_name(new_tensor, name.c_str());
        if (tensor == &llm.embed_tokens_weight
            || tensor == &llm.speech_embedding_weight)
        {
            if (shared->host_alias)
                ggml_backend_tensor_alloc(shared->host_buffer.get(), new_tensor, ggml_get_data(*tensor));
            else
            {
                ggml_backend_tensor_alloc(shared->cpu_buffer.get(), new_tensor, cpu_buffer_base);
                set_cpu_tensor(new_tensor, ggml_get_data(*tensor), tensor_size);
            }
        }
        else if (shared->host_alias)
            ggml_backend_tensor_alloc(shared->host_buffer.get(), new_tensor, ggml_get_data(*tensor));
        else
        {
            alloc_device_tensor(new_tensor);
            set_tensor(new_tensor, ggml_get_data(*tensor), tensor_size);
        }

        *tensor = new_tensor;
        ggml_set_param(*tensor);
    }

    for (const auto& derived : loader.derived_tensors)
    {
        auto tensor = ggml_new_tensor(shared->ctx.get(), derived.type, GGML_MAX_DIMS, derived.ne.data());
        ggml_set_name(tensor, derived.name.c_str());
        GGML_ASSERT(derived.data.size() == static_cast<size_t>(ggml_nbytes(tensor)));
        alloc_device_tensor(tensor);
        ggml_backend_tensor_set(tensor, derived.data.data(), 0, derived.data.size());
        *derived.dest = tensor;
        if (derived.is_parameter)
            ggml_set_param(tensor);
    }

    hift.window = ggml_new_tensor_1d(shared->ctx.get(), GGML_TYPE_F32, hift.nfft);
    ggml_set_param(hift.window);
    ggml_set_name(hift.window, "stft_window");
    ggml_backend_tensor_alloc(shared->cpu_buffer.get(), hift.window, cpu_buffer_base);
    for (int i = 0; i != hift.nfft; ++i)
        reinterpret_cast<float*>(hift.window->data)[i] = (1.0f - std::cos(2.0f * 3.14159265358979323846f * i / hift.nfft)) / 2.f;

    hift.sctx = create_stft_context(hift.nfft, shared->ctx.get(),
        [&](ggml_tensor* tensor, void* data, size_t size)
        {
            alloc_device_tensor(tensor);
            set_tensor(tensor, data, size);
            ggml_set_param(tensor);
            ggml_backend_synchronize(backend);
        });
    hift.ictx = create_istft_context(hift.nfft, shared->ctx.get(),
        [&](ggml_tensor* tensor, void* data, size_t size)
        {
            alloc_device_tensor(tensor);
            set_tensor(tensor, data, size);
            ggml_set_param(tensor);
            ggml_backend_synchronize(backend);
        });

    shared->full_position_ids.reset(new int[shared->params.n_max_seq]);
    for (int i = 0; i != static_cast<int>(shared->params.n_max_seq); ++i)
        shared->full_position_ids.get()[i] = i;

    for (uint32_t i = 0; i != shared->params.n_workers; ++i)
    {
        auto worker = workers + i;

        worker->position_ids = ggml_new_tensor_1d(shared->ctx.get(), GGML_TYPE_I32, shared->params.n_batch);
        ggml_set_name(worker->position_ids, format_pooled("position_ids.{}", i).c_str());
        alloc_device_tensor(worker->position_ids);
        ggml_set_param(worker->position_ids);

        worker->causal_mask = ggml_new_tensor_2d(shared->ctx.get(), GGML_TYPE_F16, shared->params.n_max_seq - 1, shared->params.n_batch);
        ggml_set_input(worker->causal_mask);
    }

    shared->noise_rng.seed(shared->params.seed);

    hift.m_source.l_sin_gen.rand_ini = ggml_new_tensor_1d(shared->ctx.get(), GGML_TYPE_F32, hift.nb_harmonics + 1);
    alloc_device_tensor(hift.m_source.l_sin_gen.rand_ini);

    if (device_buffers.size() > 1)
        cosyvoice_call_ggml_log_callback(
            GGML_LOG_LEVEL_INFO,
            format_pooled(
                "weights: packed into {} buffers ({} MiB total, backend max {} MiB per buffer)\n",
                device_buffers.size(), device_total >> 20, max_buffer_size >> 20
            ).c_str());

    shared->n_buffers = static_cast<uint32_t>(device_buffers.size());
    shared->buffers = std::make_unique<ggml_backend_buffer_ptr[]>(shared->n_buffers);
    std::move(device_buffers.begin(), device_buffers.end(), shared->buffers.get());

    auto rand_ini_buffer = std::make_unique<float[]>(hift.nb_harmonics + 1);
    rand_ini_buffer[0] = 0.f;
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (auto& i : std::span(rand_ini_buffer.get() + 1, hift.nb_harmonics))
        i = dist(shared->noise_rng);
    hift.set_rand_ini(rand_ini_buffer.get());

    int64_t id = loader.parser.find_key("stop_token_ids");
    auto stop_tok_data = reinterpret_cast<const int*>(loader.parser.arr_data(id));
    id = static_cast<int64_t>(loader.parser.arr_n(id));
    cv3_shared->stop_tokens.insert(stop_tok_data, stop_tok_data + id);

    // FSQ silent and breath tokens �?loaded from GGUF if available,
    // otherwise fall back to hardcoded defaults matching CosyVoice3.
    id = loader.parser.find_key("silent_token_ids");
    if (id != -1)
    {
        auto silent_tok_data = reinterpret_cast<const int*>(loader.parser.arr_data(id));
        id = static_cast<int64_t>(loader.parser.arr_n(id));
        cv3_shared->silent_tokens.insert(silent_tok_data, silent_tok_data + id);
    }
    else
    {
        static const int kDefaultSilentTokens[] = { 1, 2, 28, 29, 55, 248, 494, 2241, 2242, 2322, 2323 };
        cv3_shared->silent_tokens.insert(std::begin(kDefaultSilentTokens), std::end(kDefaultSilentTokens));
    }

    id = loader.parser.find_key("cosyvoice.instruction_prefix");
    if (id != -1)
    {
        const auto str = loader.parser.val_str(id);
        shared->instruction_prefix.reset(new char[str.size() + 1]);
        std::memcpy(shared->instruction_prefix.get(), str.data(), str.size());
        shared->instruction_prefix.get()[str.size()] = '\0';
    }

    shared->config.temperature = 1.f;
    shared->config.max_token_text_ratio = 20.f;
    shared->config.min_token_text_ratio = 2.f;

    auto& sampling = shared->config.sampling;
    LOAD_METADATA_NOPREFIX(sampling.top_k);
    LOAD_METADATA_NOPREFIX(sampling.top_p);
    LOAD_METADATA_NOPREFIX(sampling.win_size);
    LOAD_METADATA_NOPREFIX(sampling.tau_r);

    for (uint32_t i = 0; i != shared->params.n_workers; ++i)
        workers[i].config = shared->config;

    bool llm_use_flash_attn = shared->params.llm_use_flash_attn;
    auto [llm_k_type, llm_v_type] = cosyvoice_check_kv_cache_types(worker->ctx0.get(), worker->backend.get(),
        llm_use_flash_attn, cv3_shared->llm.num_attention_heads, cv3_shared->llm.num_key_value_heads,
        cv3_shared->llm.layers[0].self_attn.q_rows, cv3_shared->llm.layers[0].self_attn.k_rows, cv3_shared->llm.layers[0].self_attn.v_rows,
        shared->params.llm_allow_kv_cache_fallback, reinterpret_cast<kv_cache_type_union&>(shared->params.llm_kv_cache_type));
    shared->params.llm_use_flash_attn = llm_use_flash_attn;

    bool flow_use_flash_attn = shared->params.flow_use_flash_attn;
    auto [dit_k_type, dit_v_type] = shared->params.dit_kv_fixed_slots != 0 ?
        cosyvoice_check_kv_cache_types(worker->ctx0.get(), worker->backend.get(),
            flow_use_flash_attn, cv3_shared->flow.decoder.estimator.transformer_blocks[0].attn.heads, cv3_shared->flow.decoder.estimator.transformer_blocks[0].attn.heads,
            cv3_shared->flow.decoder.estimator.transformer_blocks[0].attn.q_rows,
            cv3_shared->flow.decoder.estimator.transformer_blocks[0].attn.k_rows,
            cv3_shared->flow.decoder.estimator.transformer_blocks[0].attn.v_rows,
            shared->params.dit_allow_kv_cache_fallback, reinterpret_cast<kv_cache_type_union&>(shared->params.dit_kv_cache_type))
        : std::tuple<ggml_type, ggml_type>();
    shared->params.flow_use_flash_attn = flow_use_flash_attn;

    for (auto& worker : std::span(workers, shared->params.n_workers))
    {
        worker.chunk_size = 25 + cv3_shared->flow.pre_lookahead_layer.pre_lookahead_len;
        worker.nucleus_probs_capacity = static_cast<uint32_t>(sampling.top_k * 2);
        worker.nucleus_probs.reset(new float[worker.nucleus_probs_capacity]);
        worker.nucleus_raw.reset(new float[worker.nucleus_probs_capacity]);
        worker.nucleus_probs_len = 0;
        worker.probs.reset(new float[llm.llm_decoder.weight->ne[1]]);
        worker.batch_buffer.reset(new char[shared->params.n_batch * std::max(llm.embed_tokens_weight->nb[1], llm.speech_embedding_weight->nb[1])]);

        worker.llm_kv_cache.build_kv_cache(
            backend,
            worker.llm_kv_buffer,
            static_cast<int>(llm.layers.size()),
            static_cast<int>(llm.layers[0].self_attn.k_rows / llm.num_key_value_heads),
            static_cast<int>(llm.layers[0].self_attn.v_rows / llm.num_key_value_heads),
            llm.num_key_value_heads,
            shared->params.n_max_seq,
            llm_k_type,
            llm_v_type,
            1,
            1,
            shared->params.inference_buffer_policy == COSYVOICE_INFERENCE_BUFFER_POLICY_DEDICATED ? 0 : 1,
            shared->params.llm_use_flash_attn
        );

        if (shared->params.dit_kv_fixed_slots + shared->params.dit_kv_offloadable_slots != 0)
        {
            const auto dit_blocks = flow.decoder.estimator.transformer_blocks;
            worker.dit_kv_cache.build_kv_cache(
                backend,
                worker.dit_kv_buffer,
                static_cast<int>(dit_blocks.size()),
                static_cast<int>(dit_blocks[0].attn.k_rows / dit_blocks[0].attn.heads),
                static_cast<int>(dit_blocks[0].attn.v_rows / dit_blocks[0].attn.heads),
                dit_blocks[0].attn.heads,
                shared->params.dit_kv_cache_length,
                dit_k_type,
                dit_v_type,
                2,
                shared->params.dit_kv_actual_fixed_slots + (shared->params.dit_kv_offloadable_slots != 0 ? 1 : 0),
                shared->params.dit_kv_actual_offloadable_slots,
                shared->params.flow_use_flash_attn
            );
        }
    }

    for (auto& block : flow.decoder.estimator.transformer_blocks)
        block.attn.fattn = shared->params.flow_use_flash_attn;

    for (uint32_t i = 0; i < shared->params.n_workers; ++i)
    {
        auto cv3_worker = cv3_workers + i;
        auto worker = workers + i;

        switch (shared->params.inference_buffer_policy)
        {
        case COSYVOICE_INFERENCE_BUFFER_POLICY_BALANCED:
        case COSYVOICE_INFERENCE_BUFFER_POLICY_SHARED:
            cv3_worker->token2wav_buffer.reset(worker->llm_kv_buffer.get());
        case COSYVOICE_INFERENCE_BUFFER_POLICY_DEDICATED:
            break;
        default:
            throw std::invalid_argument("unexpected policy");
        }
    }

    auto arch = loader.get_string("general.architecture");
    shared->architecture.reset(new char[arch.size() + 1]);
    std::memcpy(shared->architecture.get(), arch.data(), arch.size());
    shared->architecture.get()[arch.size()] = '\0';
    shared->hift_overlap = hift.overlap_length();

    // Optional: pre-reserve the Flow compute buffers for a worst-case mel
    // length. `COSYVOICE_SCHED_RESERVE` overrides the model parameter when it
    // parses to a non-negative frame count; `0`/`auto` derives the length from
    // the context parameters, and anything else is clamped to what the model
    // can emit.
    int64_t sched_reserve_frames = -1;
    const auto sched_env = get_env_var("COSYVOICE_SCHED_RESERVE");
    int64_t sched_env_value = 0;
    bool sched_env_valid = false;
    if (sched_env)
    {
        std::string_view value_text(*sched_env);
        while (!value_text.empty() && std::isspace(static_cast<unsigned char>(value_text.front())))
            value_text.remove_prefix(1);
        while (!value_text.empty() && std::isspace(static_cast<unsigned char>(value_text.back())))
            value_text.remove_suffix(1);

        int64_t value = 0;
        const auto parsed = std::from_chars(value_text.data(), value_text.data() + value_text.size(), value);
        if (value_text.empty() || parsed.ec != std::errc() || parsed.ptr != value_text.data() + value_text.size() || value < 0)
        {
            cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_WARN, format_pooled(
                "ignoring invalid COSYVOICE_SCHED_RESERVE=\"{}\": expected a non-negative mel frame count.\n",
                *sched_env).c_str());
        }
        else
        {
            sched_env_valid = true;
            sched_env_value = value;
        }
    }

    const bool dit_kv_configured =
        shared->params.dit_kv_fixed_slots + shared->params.dit_kv_offloadable_slots != 0;
    const auto derived_sched_frames =
        static_cast<int64_t>(shared->params.n_max_seq) * cv3_shared->flow.token_mel_ratio;
    const auto apply_sched_reserve = [&](int64_t value, const char* source)
    {
        sched_reserve_frames = value == 0 ? derived_sched_frames : std::min(value, derived_sched_frames);
        cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_INFO, format_pooled(
            "sched reserve: enabled for {} mel frames ({}).\n",
            sched_reserve_frames, source).c_str());
    };

    if (sched_env_valid)
    {
        if (dit_kv_configured)
        {
            // The KV-cached Flow path keeps the per-chunk graph size bounded already.
            cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_INFO,
                "sched reserve: disabled because a DiT KV cache is configured.\n");
        }
        else
        {
            if (shared->params.sched_reserve_frames != 0)
                cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_INFO,
                    "sched reserve: COSYVOICE_SCHED_RESERVE takes precedence over sched_reserve_frames.\n");
            apply_sched_reserve(sched_env_value,
                sched_env_value == 0 ? "derived from n_max_seq" : "from COSYVOICE_SCHED_RESERVE");
        }
    }
    else if (shared->params.sched_reserve_frames != 0)
    {
        if (dit_kv_configured)
        {
            cosyvoice_call_ggml_log_callback(GGML_LOG_LEVEL_INFO,
                "sched reserve: disabled because a DiT KV cache is configured.\n");
        }
        else if (shared->params.sched_reserve_frames == COSYVOICE_SCHED_RESERVE_AUTO)
        {
            apply_sched_reserve(0, "derived from n_max_seq");
        }
        else
        {
            apply_sched_reserve(shared->params.sched_reserve_frames, "from model params");
        }
    }
    shared->sched_reserve_frames = sched_reserve_frames;
    if (sched_reserve_frames > 0)
    {
        // The reservation works on the current worker pair and every worker
        // owns its own buffers, so walk the workers through set_worker_no()
        // and restore the previous selection afterwards.
        const auto worker_no = get_worker_no();
        bool reserved = true;
        for (uint32_t i = 0; i != shared->params.n_workers; ++i)
        {
            set_worker_no(i);
            if (!reserve_token2wav_sched(static_cast<uint32_t>(sched_reserve_frames)))
            {
                reserved = false;
                break;
            }
        }
        set_worker_no(worker_no);
        if (!reserved)
            throw std::runtime_error(format_pooled(
                "sched reserve failed for {} mel frames; lower COSYVOICE_SCHED_RESERVE/--sched-reserve or free memory before loading.\n",
                sched_reserve_frames).c_str());
    }

    ggml_backend_synchronize(backend);
}
