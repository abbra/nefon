#include "muse_glimmer_mtp1.cuh"
#include "ggml_quants.cuh"
#include "gguf_loader.hpp"
#include "muse_glimmer_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace hf {
namespace muse_glimmer {

namespace {

__global__ void mg_mtp1_rmsnorm_concat_kernel(
    const float* __restrict__ emb,
    const float* __restrict__ hidden,
    const float* __restrict__ w_enorm,
    const float* __restrict__ w_hnorm,
    float* __restrict__ concat_out,
    int H, float eps)
{
    __shared__ float s_sum[2];
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_w[2][8];

    float ss0 = 0.0f;
    float ss1 = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        const float ve = emb[i];
        const float vh = hidden[i];
        ss0 += ve * ve;
        ss1 += vh * vh;
    }
    for (int off = 16; off > 0; off >>= 1) {
        ss0 += __shfl_xor_sync(0xFFFFFFFFu, ss0, off);
        ss1 += __shfl_xor_sync(0xFFFFFFFFu, ss1, off);
    }
    if (lane == 0) {
        s_w[0][warp] = ss0;
        s_w[1][warp] = ss1;
    }
    __syncthreads();
    if (tid == 0) {
        float t0 = 0.0f, t1 = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) {
            t0 += s_w[0][w];
            t1 += s_w[1][w];
        }
        s_sum[0] = rsqrtf(t0 / float(H) + eps);
        s_sum[1] = rsqrtf(t1 / float(H) + eps);
    }
    __syncthreads();

    const float inv0 = s_sum[0];
    const float inv1 = s_sum[1];
    for (int i = tid; i < H; i += blockDim.x) {
        concat_out[i]     = emb[i] * inv0 * (w_enorm ? w_enorm[i] : 1.0f);
        concat_out[H + i] = hidden[i] * inv1 * (w_hnorm ? w_hnorm[i] : 1.0f);
    }
}

__global__ void mg_mtp1_add_residual_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int n)
{
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void mg_mtp1_silu_mul_kernel(
    float* __restrict__ gate,
    const float* __restrict__ up,
    int n)
{
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < n) {
        const float g = gate[i];
        gate[i] = (g / (1.0f + __expf(-g))) * up[i];
    }
}

} // namespace

void launch_mg_mtp1_rmsnorm_concat(
    const float* d_emb, const float* d_hidden,
    const float* w_enorm, const float* w_hnorm,
    float* d_concat, int H, float eps, cudaStream_t stream)
{
    mg_mtp1_rmsnorm_concat_kernel<<<1, 256, 0, stream>>>(
        d_emb, d_hidden, w_enorm, w_hnorm, d_concat, H, eps);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

MuseGlimmerMtp1::~MuseGlimmerMtp1() {
    release();
}

void MuseGlimmerMtp1::release() {
    arena_.release();
    w_enorm_ = w_hnorm_ = w_ffn_norm_ = w_out_norm_ = nullptr;
    w_fc_ = {};
    w_ffn_gate_ = {};
    w_ffn_up_ = {};
    w_ffn_down_ = {};
    d_tok_ = nullptr;
    d_emb_ = d_concat_ = d_x_ = d_x_norm_ = nullptr;
    d_ffn_gate_ = d_ffn_up_ = d_res_ = d_logits_ = nullptr;
    d_argmax_ = nullptr;
    d_x_bf16_ = d_w_bf16_ = d_y_bf16_ = nullptr;
    d_x_i8_ = nullptr;
    d_x_scale_ = d_x_sum_ = nullptr;
    target_ = nullptr;
    initialized_ = false;
}

void MuseGlimmerMtp1::init(const std::string& gguf_path, MuseGlimmerEngine& target_engine) {
    release();
    target_ = &target_engine;
    const auto& tcfg = target_engine.config();
    hidden_size_ = tcfg.hidden_size;
    rms_eps_ = tcfg.rms_norm_eps;
    const int H = hidden_size_;
    const int V = tcfg.vocab_size;

    GgufLoader gguf;
    gguf.open(gguf_path);
    const auto& g_info = gguf.get_tensor("mtp.ffn_gate.weight");
    ff_dim_ = (g_info.dims.size() >= 2) ? static_cast<int>(g_info.dims[1]) : H;
    const int FF = ff_dim_;

    auto tensor_bytes = [&](const std::string& name) -> size_t {
        const auto& ti = gguf.get_tensor(name);
        return (ti.nbytes + 255ULL) & ~255ULL;
    };

    size_t weight_bytes = 0;
    weight_bytes += size_t(H) * sizeof(float) * 4 + 4096; // enorm, hnorm, ffn_norm, out_norm
    weight_bytes += tensor_bytes("mtp.fc.weight");
    weight_bytes += tensor_bytes("mtp.ffn_gate.weight");
    weight_bytes += tensor_bytes("mtp.ffn_up.weight");
    weight_bytes += tensor_bytes("mtp.ffn_down.weight");

    const int lstride = std::max(V, target_engine.logits_stride());
    const int n_q8_blk = (H + 31) / 32;
    w_bf16_elems_ = size_t(std::max(H, FF)) * size_t(2 * H);
    size_t act_bytes = 0;
    act_bytes += 256; // d_tok_
    act_bytes += size_t(H) * sizeof(float) * 4 + 1024;    // d_emb_, d_x_, d_x_norm_, d_res_
    act_bytes += size_t(2 * H) * sizeof(float) + 256;    // d_concat_
    act_bytes += size_t(FF) * sizeof(float) * 2 + 512;   // d_ffn_gate_, d_ffn_up_
    act_bytes += size_t(lstride) * sizeof(float) + 512;  // d_logits_
    act_bytes += 256;                                    // d_argmax_
    act_bytes += size_t(2 * H) * sizeof(__nv_bfloat16) + 256;
    act_bytes += w_bf16_elems_ * sizeof(__nv_bfloat16) + 256;
    act_bytes += size_t(std::max(lstride, std::max(FF, H))) * sizeof(__nv_bfloat16) + 256;
    act_bytes += size_t(H) + size_t(n_q8_blk) * sizeof(float) * 2 + 1024;

    const size_t total_bytes = weight_bytes + act_bytes + (4ULL << 20);
    arena_.init(target_engine.device_id(), total_bytes);

    auto upload_f32 = [&](const std::string& name) -> float* {
        const auto& ti = gguf.get_tensor(name);
        float* ptr = arena_.alloc_typed<float>(size_t(H), name.c_str(), 256);
        if (ti.type == 0) {
            HF_CUDA_CHECK(cudaMemcpy(ptr, gguf.raw_ptr(name), size_t(H) * sizeof(float), cudaMemcpyHostToDevice));
        } else {
            std::vector<float> tmp(static_cast<size_t>(H));
            ggml_q::dequant_row_cpu(ti.type, gguf.raw_ptr(name), tmp.data(), H);
            HF_CUDA_CHECK(cudaMemcpy(ptr, tmp.data(), size_t(H) * sizeof(float), cudaMemcpyHostToDevice));
        }
        return ptr;
    };
    auto upload_quant = [&](const std::string& name, int rows, int cols) -> QuantWeight {
        const auto& ti = gguf.get_tensor(name);
        QuantWeight qw;
        qw.type = ti.type;
        qw.rows = rows;
        qw.cols = cols;
        qw.ptr = arena_.alloc(ti.nbytes, name.c_str(), 256);
        HF_CUDA_CHECK(cudaMemcpy(qw.ptr, gguf.raw_ptr(name), ti.nbytes, cudaMemcpyHostToDevice));
        return qw;
    };

    w_enorm_    = upload_f32("mtp.enorm.weight");
    w_hnorm_    = upload_f32("mtp.hnorm.weight");
    w_fc_       = upload_quant("mtp.fc.weight", H, 2 * H);
    w_ffn_norm_ = upload_f32("mtp.ffn_norm.weight");
    w_ffn_gate_ = upload_quant("mtp.ffn_gate.weight", FF, H);
    w_ffn_up_   = upload_quant("mtp.ffn_up.weight", FF, H);
    w_ffn_down_ = upload_quant("mtp.ffn_down.weight", H, FF);
    w_out_norm_ = upload_f32("mtp.out_norm.weight");

    d_tok_      = arena_.alloc_typed<int32_t>(1, "mtp1_tok", 256);
    d_emb_      = arena_.alloc_typed<float>(size_t(H), "mtp1_emb", 256);
    d_concat_   = arena_.alloc_typed<float>(size_t(2 * H), "mtp1_concat", 256);
    d_x_        = arena_.alloc_typed<float>(size_t(H), "mtp1_x", 256);
    d_x_norm_   = arena_.alloc_typed<float>(size_t(H), "mtp1_x_norm", 256);
    d_ffn_gate_ = arena_.alloc_typed<float>(size_t(FF), "mtp1_ffn_gate", 256);
    d_ffn_up_   = arena_.alloc_typed<float>(size_t(FF), "mtp1_ffn_up", 256);
    d_res_      = arena_.alloc_typed<float>(size_t(H), "mtp1_res", 256);
    d_logits_   = arena_.alloc_typed<float>(size_t(lstride), "mtp1_logits", 256);
    d_argmax_   = arena_.alloc_typed<int32_t>(1, "mtp1_argmax", 256);
    d_x_bf16_   = arena_.alloc_typed<__nv_bfloat16>(size_t(2 * H), "mtp1_x_bf16", 256);
    d_w_bf16_   = arena_.alloc_typed<__nv_bfloat16>(w_bf16_elems_, "mtp1_w_bf16", 256);
    d_y_bf16_   = arena_.alloc_typed<__nv_bfloat16>(size_t(std::max(lstride, std::max(FF, H))), "mtp1_y_bf16", 256);
    d_x_i8_     = arena_.alloc_typed<int8_t>(size_t(H), "mtp1_x_i8", 256);
    d_x_scale_  = arena_.alloc_typed<float>(size_t(n_q8_blk), "mtp1_x_sc", 256);
    d_x_sum_    = arena_.alloc_typed<float>(size_t(n_q8_blk), "mtp1_x_su", 256);

    arena_.freeze();
    initialized_ = true;
    std::printf("[MuseGlimmerMtp1] Initialized '%s': H=%d, FF_mtp=%d, arena=%.2f MiB\n",
                gguf_path.c_str(), H, FF, double(arena_.capacity()) / (1024.0 * 1024.0));
}

int64_t MuseGlimmerMtp1::predict_next(int64_t anchor_tok, const float* d_target_hidden) {
    if (!initialized_ || !target_ || !d_target_hidden) {
        throw std::runtime_error("MuseGlimmerMtp1::predict_next called before init or with null hidden");
    }
    const int H = hidden_size_;
    const int FF = ff_dim_;
    const int V = target_->config().vocab_size;
    cudaStream_t stream = target_->stream();
    cublasHandle_t cublas = target_->cublas();

    const int32_t tok32 = static_cast<int32_t>(anchor_tok);
    HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_, &tok32, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    if (target_->embed_is_q4k_t16()) {
        ggml_q::launch_ggml_q4k_t16_embed_lookup(
            target_->embed_ptr(), d_tok_, d_emb_, 1, V, H, stream,
            target_->embed_is_q4k_t16_kmaj(), target_->embed_is_q4k_uniform());
    } else {
        ggml_q::launch_ggml_embed_lookup(target_->embed_type(), target_->embed_ptr(), d_tok_, d_emb_, 1, H, stream);
    }
    launch_mg_mtp1_rmsnorm_concat(d_emb_, d_target_hidden, w_enorm_, w_hnorm_, d_concat_, H, rms_eps_, stream);

    ggml_q::launch_ggml_linear(w_fc_.type, w_fc_.ptr, d_concat_, d_res_, 1, H, 2 * H,
                               d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
    mg_mtp1_add_residual_kernel<<<(H + 255) / 256, 256, 0, stream>>>(d_target_hidden, d_res_, d_x_, H);

    launch_mg_rmsnorm(d_x_, w_ffn_norm_, d_x_norm_, 1, H, rms_eps_, stream);
    ggml_q::launch_ggml_linear(w_ffn_gate_.type, w_ffn_gate_.ptr, d_x_norm_, d_ffn_gate_, 1, FF, H,
                               d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
    ggml_q::launch_ggml_linear(w_ffn_up_.type, w_ffn_up_.ptr, d_x_norm_, d_ffn_up_, 1, FF, H,
                               d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
    mg_mtp1_silu_mul_kernel<<<(FF + 255) / 256, 256, 0, stream>>>(d_ffn_gate_, d_ffn_up_, FF);
    ggml_q::launch_ggml_linear(w_ffn_down_.type, w_ffn_down_.ptr, d_ffn_gate_, d_res_, 1, H, FF,
                               d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
    mg_mtp1_add_residual_kernel<<<(H + 255) / 256, 256, 0, stream>>>(d_x_, d_res_, d_x_, H);

    const float ls = target_->config().logit_scale;
    const float ls_mult = (ls > 0.0f) ? ls : 1.0f;
    const bool allow_q8 = ((H & 255) == 0 && std::getenv("NEFON_NO_Q8IN") == nullptr);
    if (target_->is_exl3()) {
        launch_mg_rmsnorm(d_x_, w_out_norm_, d_x_norm_, 1, H, rms_eps_, stream);
        if (ls != 1.0f && ls > 0.0f) {
            launch_mg_scale_f32(d_x_norm_, ls, size_t(H), stream);
        }
        target_->output_exl3_logits_f16_to(d_x_norm_, reinterpret_cast<__half*>(d_logits_), 1, stream);
        launch_mg_argmax_rows_f16(reinterpret_cast<const __half*>(d_logits_), 1, V, d_argmax_, stream, target_->logits_stride());
    } else if (target_->output_is_iq_t32()) {
        bool ok = false;
        if (allow_q8 && ggml_q::supports_iq_linear_q8_in(target_->output_type())) {
            launch_mg_rmsnorm_i8(d_x_, w_out_norm_, d_x_i8_, d_x_scale_, d_x_sum_, 1, H, rms_eps_, stream, ls_mult);
            ok = ggml_q::launch_ggml_iq_t32_linear_q8_in(
                target_->output_type(), target_->output_ptr(), d_x_i8_, d_x_scale_, d_logits_, 1, V, H, stream);
        }
        if (!ok) {
            launch_mg_rmsnorm(d_x_, w_out_norm_, d_x_norm_, 1, H, rms_eps_, stream);
            if (ls != 1.0f && ls > 0.0f) launch_mg_scale_f32(d_x_norm_, ls, size_t(H), stream);
            ggml_q::launch_f32_to_bf16(d_x_norm_, d_x_bf16_, size_t(H), stream);
            ggml_q::launch_ggml_iq_t32_linear_bf16_in(
                target_->output_type(), target_->output_ptr(), d_x_bf16_, d_logits_, 1, V, H,
                d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
        }
        launch_mg_argmax_rows_f32(d_logits_, 1, V, d_argmax_, stream, target_->logits_stride());
    } else if (target_->output_is_q4k_t16()) {
        bool ok = false;
        const bool out_unif = target_->output_is_q4k_uniform();
        const bool out_kmaj = target_->output_is_q4k_t16_kmaj();
        const bool out_x128 = out_unif && out_kmaj && (std::getenv("NEFON_NO_X128") == nullptr);
        if (allow_q8 && target_->output_type() == 12u) {
            launch_mg_rmsnorm_i8(d_x_, w_out_norm_, d_x_i8_, d_x_scale_, d_x_sum_, 1, H, rms_eps_, stream, ls_mult, out_x128);
            ok = ggml_q::launch_ggml_q4k_t16_linear_q8_in(
                target_->output_ptr(), d_x_i8_, d_x_scale_, d_x_sum_, d_logits_, 1, V, H, stream, out_kmaj, out_unif, out_x128);
        }
        if (!ok) {
            launch_mg_rmsnorm(d_x_, w_out_norm_, d_x_norm_, 1, H, rms_eps_, stream);
            if (ls != 1.0f && ls > 0.0f) launch_mg_scale_f32(d_x_norm_, ls, size_t(H), stream);
            ggml_q::launch_f32_to_bf16(d_x_norm_, d_x_bf16_, size_t(H), stream);
            ggml_q::launch_ggml_q4k_t16_linear_bf16_in(
                target_->output_ptr(), d_x_bf16_, d_logits_, 1, V, H,
                d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream, out_kmaj, out_unif);
        }
        launch_mg_argmax_rows_f32(d_logits_, 1, V, d_argmax_, stream, target_->logits_stride());
    } else {
        launch_mg_rmsnorm(d_x_, w_out_norm_, d_x_norm_, 1, H, rms_eps_, stream);
        if (ls != 1.0f && ls > 0.0f) {
            launch_mg_scale_f32(d_x_norm_, ls, size_t(H), stream);
        }
        ggml_q::launch_ggml_linear(target_->output_type(), target_->output_ptr(), d_x_norm_, d_logits_,
                                   1, V, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
        launch_mg_argmax_rows_f32(d_logits_, 1, V, d_argmax_, stream, target_->logits_stride());
    }

    int32_t out_tok = 0;
    HF_CUDA_CHECK(cudaMemcpyAsync(&out_tok, d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    return static_cast<int64_t>(out_tok);
}

} // namespace muse_glimmer
} // namespace hf
