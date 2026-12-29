#include "qwen4exp_engine.hpp"
#include "ggml_quants.cuh"
#include "qwen4exp_kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#if defined(_WIN32)
#include "win_compat.hpp"
#else
#include <sys/mman.h>
#endif
#include <unordered_map>
#include <unordered_set>

namespace hf {
namespace qwen4exp {

Qwen4ExpEngine::~Qwen4ExpEngine() {
    release();
}

void Qwen4ExpEngine::destroy_m1_graphs() {
    for (auto& ge : m1_graph_a_) {
        if (ge) { (void)cudaGraphExecDestroy(ge); ge = nullptr; }
    }
    for (auto& ge : m1_graph_b_) {
        if (ge) { (void)cudaGraphExecDestroy(ge); ge = nullptr; }
    }
    if (m1_head_graph_) { (void)cudaGraphExecDestroy(m1_head_graph_); m1_head_graph_ = nullptr; }
}

void Qwen4ExpEngine::set_moe_tail_skip(float thresh) {
    moe_pool_.set_tail_skip_thresh(thresh);
    // Re-capture Graph A on next M=1 step so resolve_m1_slots_kernel picks up the new threshold!
    for (auto& ge : m1_graph_a_) {
        if (ge) { (void)cudaGraphExecDestroy(ge); ge = nullptr; }
    }
}

void Qwen4ExpEngine::release() {
    join_ple_gather();
    clear_prefix_cache();
    destroy_m1_graphs();
    m1_graph_a_.clear();
    m1_graph_b_.clear();
    moe_pool_.release();
    if (h_ple_emb_pinned_) { (void)cudaFreeHost(h_ple_emb_pinned_); h_ple_emb_pinned_ = nullptr; }
    if (cublas_) { (void)cublasDestroy(cublas_); cublas_ = nullptr; }
    if (stream_) { (void)cudaStreamDestroy(stream_); stream_ = nullptr; }
    arena_.release();
    gguf_.close();
    layers_.clear();
    history_ids_.clear();
    h_ple_emb_.clear();
    ple_cache_keys_.clear();
    ple_cache_vals_.clear();
    cur_pos_ = 0;
    d_gdn_state_hist_ = nullptr;
    d_gdn_conv_hist_  = nullptr;
    d_ple_conv_hist_  = nullptr;
    d_idx_raw_hist_   = nullptr;
    d_kv_logit_bias_  = nullptr;
    d_photon_coarse_  = nullptr;
    enable_photon_    = false;
    initialized_ = false;
}

Qwen4ExpEngine::QuantWeight Qwen4ExpEngine::upload_tensor(const std::string& name, int rows, int cols) {
    const auto& ti = gguf_.get_tensor(name);
    const void* src = gguf_.raw_ptr(name);
    const size_t expected = ggml_q::row_bytes(ti.type, cols) * size_t(rows);
    const size_t nbytes = (ti.nbytes > 0) ? ti.nbytes : expected;
    if (expected > 0 && nbytes < expected) {
        throw std::runtime_error("Qwen4ExpEngine: tensor " + name + " size mismatch (" +
                                 std::to_string(nbytes) + " < " + std::to_string(expected) + ")");
    }
    void* dst = arena_.alloc(nbytes, name.c_str(), 256);
    HF_CUDA_CHECK(cudaMemcpy(dst, src, nbytes, cudaMemcpyHostToDevice));
    QuantWeight qw;
    qw.ptr  = dst;
    qw.type = ti.type;
    qw.rows = rows;
    qw.cols = cols;
    return qw;
}

Qwen4ExpEngine::QuantWeight Qwen4ExpEngine::upload_hc_tensor(const std::string& name, int rows, int cols, uint32_t target_type) {
    const auto& ti = gguf_.get_tensor(name);
    if ((target_type != uint32_t(GgmlType::Q8_0) && target_type != uint32_t(GgmlType::Q4_0)) ||
        ti.type != uint32_t(GgmlType::BF16) || ((cols & 31) != 0)) {
        return upload_tensor(name, rows, cols);
    }
    const uint16_t* src_bf16 = static_cast<const uint16_t*>(gguf_.raw_ptr(name));
    const int ng = cols >> 5;
    const bool is_q4 = (target_type == uint32_t(GgmlType::Q4_0));
    const size_t blk_bytes = is_q4 ? 18ULL : 34ULL;
    const size_t rb_q = size_t(ng) * blk_bytes;
    const size_t nbytes = size_t(rows) * rb_q;
    std::vector<uint8_t> h_q(nbytes);

    struct QuantCtx {
        const uint16_t* src;
        uint8_t* dst;
        int cols, ng;
        size_t rb;
        bool is_q4;
    } qctx{src_bf16, h_q.data(), cols, ng, rb_q, is_q4};

    auto quant_row = [](int r, void* vp) {
        const auto& c = *static_cast<const QuantCtx*>(vp);
        const uint16_t* srow = c.src + size_t(r) * size_t(c.cols);
        uint8_t* drow = c.dst + size_t(r) * c.rb;
        if (c.is_q4) {
            for (int g = 0; g < c.ng; ++g) {
                float vals[32];
                float amax = 0.0f;
                float max_s = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    uint32_t u = uint32_t(srow[g * 32 + j]) << 16;
                    float f;
                    std::memcpy(&f, &u, 4);
                    vals[j] = f;
                    float af = (f < 0.0f) ? -f : f;
                    if (af > amax) { amax = af; max_s = f; }
                }
                const float d = max_s / -8.0f;
                const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
                __half dh = __float2half(d);
                uint8_t* blk = drow + size_t(g) * 18ULL;
                std::memcpy(blk, &dh, 2);
                uint8_t* qs = blk + 2;
                for (int j = 0; j < 16; ++j) {
                    int q0 = int(vals[j] * id + 8.5f);
                    int q1 = int(vals[j + 16] * id + 8.5f);
                    q0 = (q0 < 0) ? 0 : (q0 > 15 ? 15 : q0);
                    q1 = (q1 < 0) ? 0 : (q1 > 15 ? 15 : q1);
                    qs[j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
            }
            return;
        }
        for (int g = 0; g < c.ng; ++g) {
            float vals[32];
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                uint32_t u = uint32_t(srow[g * 32 + j]) << 16;
                float f;
                std::memcpy(&f, &u, 4);
                vals[j] = f;
                float af = (f < 0.0f) ? -f : f;
                if (af > amax) amax = af;
            }
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            __half dh = __float2half(d);
            uint8_t* blk = drow + size_t(g) * 34ULL;
            std::memcpy(blk, &dh, 2);
            int8_t* qs = reinterpret_cast<int8_t*>(blk + 2);
            for (int j = 0; j < 32; ++j) {
                int q = int(std::lrintf(vals[j] * id));
                if (q > 127) q = 127;
                else if (q < -127) q = -127;
                qs[j] = static_cast<int8_t>(q);
            }
        }
    };
    parallel_for_host(rows, (rows >= 32) ? 12 : 1, quant_row, &qctx);

    void* dst = arena_.alloc(nbytes, name.c_str(), 256);
    HF_CUDA_CHECK(cudaMemcpy(dst, h_q.data(), nbytes, cudaMemcpyHostToDevice));
    QuantWeight qw;
    qw.ptr  = dst;
    qw.type = target_type;
    qw.rows = rows;
    qw.cols = cols;
    return qw;
}

float* Qwen4ExpEngine::upload_f32_tensor(const std::string& name) {
    const auto& ti = gguf_.get_tensor(name);
    size_t ne = 1;
    for (auto d : ti.dims) ne *= size_t(d);
    float* dst = arena_.alloc_typed<float>(ne, name.c_str());
    if (ti.type == uint32_t(GgmlType::F32)) {
        HF_CUDA_CHECK(cudaMemcpy(dst, gguf_.raw_ptr(name), ne * sizeof(float), cudaMemcpyHostToDevice));
    } else {
        std::vector<float> tmp(ne);
        ggml_q::dequant_row_cpu(ti.type, gguf_.raw_ptr(name), tmp.data(), int(ne));
        HF_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), ne * sizeof(float), cudaMemcpyHostToDevice));
    }
    return dst;
}

void Qwen4ExpEngine::init(const std::string& model_path, const Qwen4ExpInitOptions& opt) {
    release();
    opt_ = opt;
    HF_CUDA_CHECK(cudaSetDevice(opt.device_id));
    HF_CUDA_CHECK(cudaStreamCreate(&stream_));
    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("Qwen4ExpEngine: cublasCreate failed");
    }
    cublasSetStream(cublas_, stream_);

    // 1. Open multi-shard GGUF and parse qwen4exp config
    gguf_.open(model_path);
    cfg_ = Qwen4ExpConfig::from_gguf(gguf_);

    max_batch_slots_ = std::clamp(opt.max_batch_slots, 1, 4);
    active_slot_ = 0;
    const int total_req_seq = std::min(opt.max_seq_len > 0 ? opt.max_seq_len : 65536, cfg_.context_length);
    max_seq_len_ = std::max(1024, (total_req_seq / max_batch_slots_) & ~31);
    max_blocks_  = (max_seq_len_ + cfg_.idx_compress - 1) / cfg_.idx_compress;
    slot_cur_pos_.assign(size_t(max_batch_slots_), 0);
    slot_history_ids_.assign(size_t(max_batch_slots_), {});

    // 2. Allocate Static GPU Arena (leave ~640 MiB driver/desktop headroom when auto-sized)
    size_t free_b = 0, total_b = 0;
    HF_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    size_t arena_bytes = (opt.vram_arena_mib > 0)
                             ? (opt.vram_arena_mib << 20)
                             : ((free_b > (768ULL << 20)) ? (free_b - (640ULL << 20)) : (free_b * 9 / 10));
    arena_bytes = arena_bytes & ~((1ULL << 20) - 1);
    arena_.init(opt.device_id, arena_bytes);

    const int max_allowed_chunk = (arena_bytes >= (18ULL << 30)) ? 8192 : 4096;
    max_chunk_   = std::clamp(opt.prefill_chunk > 0 ? opt.prefill_chunk : max_allowed_chunk, 32, max_allowed_chunk);
    dense_chunk_ = std::min(max_chunk_, 1024);

    std::printf("[Qwen4ExpEngine] Loading %s: L=%d (%d GDN + %d QSA), H=%d, E=%d (top-%d), FF=%d, V=%d, max_seq=%d\n",
                gguf_.get_string("general.name", "Qwen3.8-Flash-Next").c_str(),
                cfg_.num_layers, cfg_.num_gdn_layers, cfg_.num_qsa_layers,
                cfg_.hidden_size, cfg_.num_experts, cfg_.top_k, cfg_.moe_intermediate,
                cfg_.vocab_size, max_seq_len_);

    // 3. Upload 100% of Dense Weights into VRAM (~4.1-4.6 GiB)
    const size_t used_before_dense = arena_.used();
    const int H = cfg_.hidden_size;
    const int F = cfg_.hc_flat_dim();
    const int R = cfg_.hc_rank;
    const int M_HC = cfg_.hc_mult;
    const int FF = cfg_.shared_intermediate;

    std::string hc_mode = opt.hc_quant;
    if (std::getenv("NEFON_QWEN4EXP_NO_HC_Q8") != nullptr) hc_mode = "bf16";
    if (std::getenv("NEFON_QWEN4EXP_HC_Q4") != nullptr)    hc_mode = "q4";
    uint32_t hc_target_type = uint32_t(GgmlType::Q8_0);
    if (hc_mode == "bf16" || hc_mode == "none") hc_target_type = uint32_t(GgmlType::BF16);
    else if (hc_mode == "q4" || hc_mode == "q4_0") hc_target_type = uint32_t(GgmlType::Q4_0);
    const uint32_t router_target_type =
        (hc_target_type == uint32_t(GgmlType::BF16)) ? uint32_t(GgmlType::BF16) : uint32_t(GgmlType::Q8_0);

    w_embd_   = upload_tensor("token_embd.weight", cfg_.vocab_size, H);
    w_output_ = upload_tensor("output.weight", cfg_.vocab_size, H);
    w_output_hc_.norm   = upload_f32_tensor("output_hc_norm.weight");
    w_output_hc_.down   = upload_hc_tensor("output_hc_down.weight", R, F, hc_target_type);
    w_output_hc_.up     = upload_hc_tensor("output_hc_up.weight", F, R, hc_target_type);
    w_output_hc_.inject = {};

    // PLE dense weights + NVMe mmap pointer to 51B N-gram table
    {
        const std::string pp = "blk." + std::to_string(cfg_.ple_layer_idx) + ".";
        w_ple_key_    = upload_tensor(pp + "ple_key.weight", F, H);
        w_ple_val_    = upload_tensor(pp + "ple_value.weight", H, H);
        w_ple_norm_k_ = upload_f32_tensor(pp + "ple_norm_key.weight");
        w_ple_norm_q_ = upload_f32_tensor(pp + "ple_norm_query.weight");
        w_ple_norm_c_ = upload_f32_tensor(pp + "ple_norm_conv.weight");

        const auto& tc = gguf_.get_tensor(pp + "ple_conv1d.weight");
        const size_t n_conv = size_t(F) * size_t(cfg_.ple_conv_k);
        w_ple_conv1d_ = arena_.alloc_typed<__half>(n_conv, "ple_conv1d");
        if (tc.type == uint32_t(GgmlType::F16)) {
            HF_CUDA_CHECK(cudaMemcpy(w_ple_conv1d_, gguf_.raw_ptr(pp + "ple_conv1d.weight"),
                                     n_conv * sizeof(__half), cudaMemcpyHostToDevice));
        } else {
            std::vector<float> tmp(n_conv);
            ggml_q::dequant_row_cpu(tc.type, gguf_.raw_ptr(pp + "ple_conv1d.weight"), tmp.data(), int(n_conv));
            std::vector<__half> tmp_h(n_conv);
            for (size_t i = 0; i < n_conv; ++i) tmp_h[i] = __float2half(tmp[i]);
            HF_CUDA_CHECK(cudaMemcpy(w_ple_conv1d_, tmp_h.data(), n_conv * sizeof(__half), cudaMemcpyHostToDevice));
        }

        if (gguf_.has_tensor("per_layer_token_embd.weight")) {
            const auto& tp = gguf_.get_tensor("per_layer_token_embd.weight");
            ple_table_mmap_ = static_cast<const uint8_t*>(gguf_.raw_ptr("per_layer_token_embd.weight"));
            ple_table_type_ = tp.type;
            ple_row_bytes_  = ggml_q::row_bytes(tp.type, cfg_.ple_head_dim);
            ple_total_rows_ = (tp.dims.size() >= 2) ? tp.dims[1] : 0;
            // Disable 128 KB kernel readahead on random 90-byte PLE lookups!
            if (ple_table_mmap_ && tp.nbytes > 0) {
                const uintptr_t addr = reinterpret_cast<uintptr_t>(ple_table_mmap_);
                const uintptr_t aligned = addr & ~uintptr_t(4095);
                const size_t len = tp.nbytes + size_t(addr - aligned);
                (void)madvise(reinterpret_cast<void*>(aligned), len, MADV_RANDOM);
            }
            std::printf("[Qwen4ExpEngine] PLE N-gram table: NVMe mmap (%lld rows x %d %s = %.2f GiB, 0 B VRAM/RAM)\n",
                        (long long)ple_total_rows_, cfg_.ple_head_dim, ggml_type_name(tp.type),
                        double(tp.nbytes) / (1024.0 * 1024.0 * 1024.0));
        }
    }

    layers_.resize(size_t(cfg_.num_layers));
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        const std::string pfx = "blk." + std::to_string(l) + ".";
        lw.is_qsa  = cfg_.is_qsa_layer(l);
        lw.ordinal = cfg_.layer_ordinal[l];

        lw.hc_attn.norm   = upload_f32_tensor(pfx + "hc_attn_norm.weight");
        lw.hc_attn.down   = upload_hc_tensor(pfx + "hc_attn_down.weight", R, F, hc_target_type);
        lw.hc_attn.up     = upload_hc_tensor(pfx + "hc_attn_up.weight", F, R, hc_target_type);
        lw.hc_attn.inject = upload_hc_tensor(pfx + "hc_attn_inject.weight", M_HC, F, hc_target_type);

        lw.hc_ffn.norm    = upload_f32_tensor(pfx + "hc_ffn_norm.weight");
        lw.hc_ffn.down    = upload_hc_tensor(pfx + "hc_ffn_down.weight", R, F, hc_target_type);
        lw.hc_ffn.up      = upload_hc_tensor(pfx + "hc_ffn_up.weight", F, R, hc_target_type);
        lw.hc_ffn.inject  = upload_hc_tensor(pfx + "hc_ffn_inject.weight", M_HC, F, hc_target_type);

        if (lw.is_qsa) {
            lw.qsa_q      = upload_tensor(pfx + "attn_q.weight", cfg_.qsa_q_out_dim(), H);
            lw.qsa_k      = upload_tensor(pfx + "attn_k.weight", cfg_.qsa_kv_out_dim(), H);
            lw.qsa_v      = upload_tensor(pfx + "attn_v.weight", cfg_.qsa_kv_out_dim(), H);
            lw.qsa_out    = upload_tensor(pfx + "attn_output.weight", H, cfg_.qsa_o_in_dim());
            lw.qsa_q_norm = upload_f32_tensor(pfx + "attn_q_norm.weight");
            lw.qsa_k_norm = upload_f32_tensor(pfx + "attn_k_norm.weight");
            lw.idx_q_proj = upload_tensor(pfx + "indexer.q_proj.weight", cfg_.idx_q_heads * cfg_.idx_head_dim, H);
            lw.idx_k_proj = upload_tensor(pfx + "indexer.k_proj.weight", cfg_.idx_head_dim, H);
            lw.idx_q_norm = upload_f32_tensor(pfx + "indexer.q_norm.weight");
            lw.idx_k_norm = upload_f32_tensor(pfx + "indexer.k_norm.weight");
        } else {
            lw.gdn_qkv     = upload_tensor(pfx + "attn_qkv.weight", cfg_.gdn_qkv_dim(), H);
            lw.gdn_gate    = upload_tensor(pfx + "attn_gate.weight", cfg_.gdn_v_dim(), H);
            lw.gdn_alpha   = upload_tensor(pfx + "ssm_alpha.weight", cfg_.gdn_num_v_heads, H);
            lw.gdn_beta    = upload_tensor(pfx + "ssm_beta.weight", cfg_.gdn_num_v_heads, H);
            lw.gdn_out     = upload_tensor(pfx + "ssm_out.weight", H, cfg_.gdn_v_dim());
            lw.gdn_conv1d  = upload_f32_tensor(pfx + "ssm_conv1d.weight");
            lw.gdn_a       = upload_f32_tensor(pfx + "ssm_a");
            lw.gdn_dt_bias = upload_f32_tensor(pfx + "ssm_dt.bias");
            lw.gdn_norm    = upload_f32_tensor(pfx + "ssm_norm.weight");
        }

        lw.router         = upload_hc_tensor(pfx + "ffn_gate_inp.weight", cfg_.num_experts, H, router_target_type);
        lw.shexp_gate_inp = upload_tensor(pfx + "ffn_gate_inp_shexp.weight", 1, H);
        lw.shexp_gate     = upload_tensor(pfx + "ffn_gate_shexp.weight", FF, H);
        lw.shexp_up       = upload_tensor(pfx + "ffn_up_shexp.weight", FF, H);
        lw.shexp_down     = upload_tensor(pfx + "ffn_down_shexp.weight", H, FF);
    }
    dense_vram_bytes_ = arena_.used() - used_before_dense;
    std::printf("[Qwen4ExpEngine] Uploaded all dense weights to VRAM: %.2f GiB (HC=%s, Router=%s)\n",
                double(dense_vram_bytes_) / (1024.0 * 1024.0 * 1024.0),
                ggml_type_name(hc_target_type), ggml_type_name(router_target_type));

    // 4. Allocate Recurrent States + QSA INT8/KVarN KV Cache in VRAM (partitioned across max_batch_slots_)
    gdn_state_elems_ = size_t(cfg_.num_gdn_layers) * cfg_.gdn_num_v_heads * cfg_.gdn_head_dim * cfg_.gdn_head_dim;
    gdn_conv_elems_  = size_t(cfg_.num_gdn_layers) * cfg_.gdn_qkv_dim() * cfg_.gdn_conv_state_len();
    ple_conv_elems_  = size_t(F) * cfg_.ple_conv_state_len();
    idx_raw_elems_   = size_t(cfg_.num_qsa_layers) * 4 * cfg_.idx_head_dim;
    d_gdn_state_base_      = arena_.alloc_typed<float>(size_t(max_batch_slots_) * gdn_state_elems_, "gdn_state");
    d_gdn_conv_state_base_ = arena_.alloc_typed<float>(size_t(max_batch_slots_) * gdn_conv_elems_, "gdn_conv_state");
    d_ple_conv_state_base_ = arena_.alloc_typed<float>(size_t(max_batch_slots_) * ple_conv_elems_, "ple_conv_state");
    d_gdn_state_      = d_gdn_state_base_;
    d_gdn_conv_state_ = d_gdn_conv_state_base_;
    d_ple_conv_state_ = d_ple_conv_state_base_;

    std::string kv_mode = opt.kv_cache_mode;
    if (kv_mode.empty() || kv_mode == "int8") {
        if (const char* env_kv = std::getenv("NEFON_KV_CACHE"); env_kv && env_kv[0]) {
            kv_mode = env_kv;
        }
    }
    if (kv_mode == "k4v2" || kv_mode == "kvarn-k4v2") kv_mode_ = 2;
    else if (kv_mode == "k4v4" || kv_mode == "kvarn-k4v4") kv_mode_ = 1;
    else kv_mode_ = 0;

    k_bytes_per_head_  = (kv_mode_ > 0)  ? size_t(cfg_.qsa_head_dim / 2) : size_t(cfg_.qsa_head_dim);
    v_bytes_per_head_  = (kv_mode_ == 2) ? size_t(cfg_.qsa_head_dim / 4) : k_bytes_per_head_;
    sc_halfs_per_head_ = (kv_mode_ > 0)  ? size_t((cfg_.qsa_head_dim / 32) * 2) : size_t(cfg_.qsa_head_dim / 32);

    k_slot_elems_  = size_t(cfg_.num_qsa_layers) * max_seq_len_ * cfg_.qsa_num_kv_heads * k_bytes_per_head_;
    v_slot_elems_  = size_t(cfg_.num_qsa_layers) * max_seq_len_ * cfg_.qsa_num_kv_heads * v_bytes_per_head_;
    sc_slot_elems_ = size_t(cfg_.num_qsa_layers) * max_seq_len_ * cfg_.qsa_num_kv_heads * sc_halfs_per_head_;
    ip_slot_elems_ = size_t(cfg_.num_qsa_layers) * max_blocks_ * cfg_.idx_head_dim;
    d_k_cache_base_  = arena_.alloc_typed<int8_t>(size_t(max_batch_slots_) * k_slot_elems_, kv_mode_ > 0 ? "qsa_k_k4" : "qsa_k_int8");
    d_v_cache_base_  = arena_.alloc_typed<int8_t>(size_t(max_batch_slots_) * v_slot_elems_, kv_mode_ == 2 ? "qsa_v_v2" : (kv_mode_ == 1 ? "qsa_v_v4" : "qsa_v_int8"));
    d_k_scales_base_ = arena_.alloc_typed<__half>(size_t(max_batch_slots_) * sc_slot_elems_, "qsa_k_scales");
    d_v_scales_base_ = arena_.alloc_typed<__half>(size_t(max_batch_slots_) * sc_slot_elems_, "qsa_v_scales");
    d_idx_pool_base_ = arena_.alloc_typed<__half>(size_t(max_batch_slots_) * ip_slot_elems_, "qsa_idx_pool");
    d_idx_raw_base_  = arena_.alloc_typed<__half>(size_t(max_batch_slots_) * idx_raw_elems_, "qsa_idx_raw");
    d_k_cache_  = d_k_cache_base_;
    d_v_cache_  = d_v_cache_base_;
    d_k_scales_ = d_k_scales_base_;
    d_v_scales_ = d_v_scales_base_;
    d_idx_pool_ = d_idx_pool_base_;
    d_idx_raw_  = d_idx_raw_base_;
    if (kv_mode_ > 0 || max_batch_slots_ > 1) {
        std::printf("[Qwen4ExpEngine] QSA KV cache: %s (%.1f MiB total, %d slot(s) x %d seq)\n",
                    kv_mode_ == 2 ? "KVarN K4V2" : (kv_mode_ == 1 ? "KVarN K4V4" : "INT8"),
                    double(size_t(max_batch_slots_) * (k_slot_elems_ + v_slot_elems_ + 2 * sc_slot_elems_ * sizeof(__half))) / (1024.0 * 1024.0),
                    max_batch_slots_, max_seq_len_);
    }

    if (opt_.enable_spec_verify) {
        d_gdn_state_hist_ = arena_.alloc_typed<float>(size_t(MAX_SPEC_K) * gdn_state_elems_, "gdn_state_hist");
        d_gdn_conv_hist_  = arena_.alloc_typed<float>(size_t(MAX_SPEC_K) * gdn_conv_elems_, "gdn_conv_hist");
        d_ple_conv_hist_  = arena_.alloc_typed<float>(size_t(MAX_SPEC_K) * ple_conv_elems_, "ple_conv_hist");
        d_idx_raw_hist_   = arena_.alloc_typed<__half>(size_t(MAX_SPEC_K) * idx_raw_elems_, "idx_raw_hist");
    }

    // 5. Allocate Activation & GEMM Scratch Buffers
    //    Super-chunk buffers (MS <= 4096) span full MoE batch; dense scratch (MD <= 512) is micro-batched!
    const int MS = max_chunk_;
    const int MD = dense_chunk_;
    d_tok_ids_      = arena_.alloc_typed<int32_t>(MS, "tok_ids");
    d_streams_      = arena_.alloc_typed<float>(size_t(MS) * F, "streams");
    d_normed_       = arena_.alloc_typed<float>(size_t(MD) * F, "normed");
    d_hc_t_         = arena_.alloc_typed<float>(size_t(MD) * R, "hc_t");
    d_hc_up_        = arena_.alloc_typed<float>(size_t(MD) * F, "hc_up");
    d_post_a_       = arena_.alloc_typed<float>(size_t(MS) * M_HC, "post_a");
    d_post_b_       = arena_.alloc_typed<float>(size_t(MS) * M_HC, "post_b");
    d_mixed_        = arena_.alloc_typed<float>(size_t(MS) * H, "mixed");
    d_sublayer_y_   = arena_.alloc_typed<float>(size_t(MS) * H, "sublayer_y");
    d_buf_a_        = arena_.alloc_typed<float>(size_t(MD) * std::max(cfg_.qsa_q_out_dim(), F), "buf_a");
    d_buf_b_        = arena_.alloc_typed<float>(size_t(MD) * std::max(cfg_.qsa_o_in_dim(), cfg_.gdn_v_dim()), "buf_b");
    d_buf_c_        = arena_.alloc_typed<float>(size_t(MD) * cfg_.qsa_o_in_dim(), "buf_c");
    d_buf_d_        = d_hc_up_; // aliased (PLE runs before HC_attn; saves 40 MiB VRAM!)
    d_kv_tmp_k_     = arena_.alloc_typed<float>(size_t(MD) * cfg_.qsa_kv_out_dim(), "kv_tmp_k");
    d_kv_tmp_v_     = arena_.alloc_typed<float>(size_t(MD) * cfg_.qsa_kv_out_dim(), "kv_tmp_v");
    d_gdn_alpha_    = arena_.alloc_typed<float>(size_t(MD) * cfg_.gdn_num_v_heads, "gdn_alpha");
    d_gdn_beta_     = arena_.alloc_typed<float>(size_t(MD) * cfg_.gdn_num_v_heads, "gdn_beta");
    d_gdn_g_        = arena_.alloc_typed<float>(size_t(MD) * cfg_.gdn_num_v_heads, "gdn_g");
    d_idx_q_        = arena_.alloc_typed<float>(size_t(MD) * cfg_.idx_q_heads * cfg_.idx_head_dim, "idx_q");
    d_idx_k_        = arena_.alloc_typed<float>(size_t(MD) * cfg_.idx_head_dim, "idx_k");
    d_idx_scores_   = arena_.alloc_typed<float>(size_t(MD) * max_blocks_, "idx_scores");
    d_idx_topk_     = arena_.alloc_typed<int32_t>(size_t(MD) * cfg_.idx_topk_blocks(), "idx_topk");
    d_idx_counts_   = arena_.alloc_typed<int32_t>(MD, "idx_counts");
    d_router_logits_= arena_.alloc_typed<float>(size_t(MD) * cfg_.num_experts, "router_logits");
    d_topk_ids_     = arena_.alloc_typed<int32_t>(size_t(MS) * cfg_.top_k, "topk_ids");
    d_topk_weights_ = arena_.alloc_typed<float>(size_t(MS) * cfg_.top_k, "topk_weights");
    d_shexp_logit_  = arena_.alloc_typed<float>(MD, "shexp_logit");
    d_shexp_gate_   = arena_.alloc_typed<float>(size_t(MD) * FF, "shexp_gate");
    d_shexp_up_     = arena_.alloc_typed<float>(size_t(MD) * FF, "shexp_up");
    d_shexp_out_    = arena_.alloc_typed<float>(size_t(MD) * H, "shexp_out");
    d_logits_       = arena_.alloc_typed<float>(size_t(MAX_SPEC_M) * cfg_.vocab_size, "logits");
    d_argmax_       = arena_.alloc_typed<int32_t>(MAX_SPEC_M, "argmax");

    const size_t x_bf_n = size_t(MD) * std::max(cfg_.qsa_q_out_dim(), F);
    w_bf16_elems_       = 54ULL << 20; // 54M BF16 = 108 MiB (fits all single-dequant GDN/QSA layer weights + 8K fused WMMA MoE!)
    d_x_bf16_           = arena_.alloc_typed<__nv_bfloat16>(x_bf_n, "x_bf16");
    d_w_bf16_           = arena_.alloc_typed<__nv_bfloat16>(w_bf16_elems_, "w_bf16");
    d_y_bf16_           = arena_.alloc_typed<__nv_bfloat16>(x_bf_n, "y_bf16");

    enable_photon_      = opt.enable_photon || (std::getenv("NEFON_QWEN4EXP_PHOTON") != nullptr &&
                                                std::strcmp(std::getenv("NEFON_QWEN4EXP_PHOTON"), "0") != 0);
    photon_compress_    = std::clamp(opt.photon_compress, 2, 8);
    if (const char* ec = std::getenv("NEFON_QWEN4EXP_PHOTON_C")) {
        int v = std::atoi(ec);
        if (v == 2 || v == 4 || v == 8) photon_compress_ = v;
    }
    photon_head_tokens_ = std::max(0, opt.photon_head_tokens);
    photon_tail_tokens_ = std::max(64, opt.photon_tail_tokens);
    photon_min_tokens_  = std::max(512, opt.photon_min_tokens);
    if (const char* et = std::getenv("NEFON_QWEN4EXP_PHOTON_THRESHOLD")) {
        int v = std::atoi(et);
        if (v >= 512) photon_min_tokens_ = v;
    }
    photon_coarse_cap_ = MS;
    if (enable_photon_) {
        d_kv_logit_bias_base_ = arena_.alloc_typed<float>(size_t(max_batch_slots_) * size_t(max_seq_len_), "photon_kv_bias");
        d_kv_logit_bias_ = d_kv_logit_bias_base_;
        d_photon_coarse_ = arena_.alloc_typed<__nv_bfloat16>(size_t(photon_coarse_cap_) * size_t(F), "photon_coarse_bf16");
        std::printf("[Qwen4ExpEngine] Training-Free Post-L2 PHOTON enabled: C=%d Mode-B (head=%d tail=%d thresh=%d, coarse_cap=%d, eff_max_ctx=%d)\n",
                    photon_compress_, photon_head_tokens_, photon_tail_tokens_, photon_min_tokens_,
                    photon_coarse_cap_, std::min(cfg_.context_length, max_seq_len_ * photon_compress_));
    }

    // 6. Dedicate 100% of remaining Static GPU Arena to Tier-0 MoE Hot-Expert Cache!
    const size_t moe_vram_rem = (arena_.capacity() > arena_.used() + 4096)
                                    ? ((arena_.capacity() - arena_.used() - 4096) & ~255ULL)
                                    : 0;
    void* moe_vram_base = arena_.alloc(moe_vram_rem, "moe_tier0_vram_cache", 256);
    moe_pool_.init(gguf_, cfg_, moe_vram_base, moe_vram_rem, opt.moe_ram_gib << 30,
                   opt.enable_ingraph_moe_cache, opt.moe_fill_ctas);

    float tail_skip = opt.moe_tail_skip;
    if (const char* env_ts = std::getenv("NEFON_QWEN4EXP_TAIL_SKIP")) {
        tail_skip = std::strtof(env_ts, nullptr);
    }
    if (tail_skip > 0.0f) {
        moe_pool_.set_tail_skip_thresh(tail_skip);
        std::printf("[Qwen4ExpEngine] VRAM-aware cold tail-skip enabled: thresh=%.4f\n", tail_skip);
    }

#if defined(__HIP_PLATFORM_AMD__)
    // On ROCm, 97 tiny hipGraphLaunch calls per token add ~0.67 ms vs eager GPU-side slot resolution;
    // keep opt-in via NEFON_QWEN4EXP_HIP_GRAPH=1 while keeping default-on on NVIDIA CUDA!
    use_m1_graphs_ = (std::getenv("NEFON_QWEN4EXP_HIP_GRAPH") != nullptr);
#else
    use_m1_graphs_ = (std::getenv("NEFON_QWEN4EXP_NO_HIP_GRAPH") == nullptr);
#endif
    m1_graph_a_.assign(size_t(cfg_.num_layers), nullptr);
    m1_graph_b_.assign(size_t(cfg_.num_layers), nullptr);
    m1_head_graph_ = nullptr;

    h_ple_emb_pinned_ = nullptr;
    if (cudaHostAlloc(&h_ple_emb_pinned_, size_t(MS) * size_t(H) * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        h_ple_emb_pinned_ = nullptr;
        h_ple_emb_.resize(size_t(MS) * size_t(H));
    }
    ple_cache_keys_.assign(size_t(PLE_CACHE_WORKERS) * size_t(PLE_CACHE_SLOTS), -1);
    ple_cache_vals_.assign(size_t(PLE_CACHE_WORKERS) * size_t(PLE_CACHE_SLOTS) * size_t(cfg_.ple_head_dim), 0.0f);
    prefix_max_slots_ = opt.prefix_cache_slots;
    if (const char* env_ps = std::getenv("NEFON_QWEN4EXP_PREFIX_SLOTS")) {
        prefix_max_slots_ = std::max(0, std::atoi(env_ps));
    }
    prefix_max_ram_bytes_ = (opt.prefix_ram_mib > 0 ? opt.prefix_ram_mib : 2048ULL) << 20;
    prefix_ram_used_ = 0;
    prefix_clock_ = 0;
    prefix_hits_ = 0;
    prefix_saves_ = 0;
    prefix_ring_.clear();
    for (int s = 0; s < max_batch_slots_; ++s) reset_slot(s);
    set_active_slot(0);
    initialized_ = true;
}

void Qwen4ExpEngine::set_active_slot(int slot) {
    if (slot < 0 || slot >= max_batch_slots_) return;
    if (slot == active_slot_) return;
    if (active_slot_ >= 0 && active_slot_ < int(slot_cur_pos_.size())) {
        slot_cur_pos_[active_slot_] = cur_pos_;
        slot_history_ids_[active_slot_] = std::move(history_ids_);
    }
    active_slot_ = slot;
    cur_pos_ = slot_cur_pos_[slot];
    history_ids_ = std::move(slot_history_ids_[slot]);
    d_gdn_state_      = d_gdn_state_base_      + size_t(slot) * gdn_state_elems_;
    d_gdn_conv_state_ = d_gdn_conv_state_base_ + size_t(slot) * gdn_conv_elems_;
    d_ple_conv_state_ = d_ple_conv_state_base_ + size_t(slot) * ple_conv_elems_;
    d_idx_raw_        = d_idx_raw_base_        + size_t(slot) * idx_raw_elems_;
    d_k_cache_        = d_k_cache_base_        + size_t(slot) * k_slot_elems_;
    d_v_cache_        = d_v_cache_base_        + size_t(slot) * v_slot_elems_;
    d_k_scales_       = d_k_scales_base_       + size_t(slot) * sc_slot_elems_;
    d_v_scales_       = d_v_scales_base_       + size_t(slot) * sc_slot_elems_;
    d_idx_pool_       = d_idx_pool_base_       + size_t(slot) * ip_slot_elems_;
    d_kv_logit_bias_  = d_kv_logit_bias_base_ ? (d_kv_logit_bias_base_ + size_t(slot) * size_t(max_seq_len_)) : nullptr;
    destroy_m1_graphs();
}

void Qwen4ExpEngine::reset_slot(int slot) {
    if (slot < 0 || slot >= max_batch_slots_) return;
    const int prev = active_slot_;
    set_active_slot(slot);
    reset();
    if (prev != slot) set_active_slot(prev);
}

int Qwen4ExpEngine::slot_cur_pos(int slot) const {
    if (slot < 0 || slot >= max_batch_slots_) return 0;
    return (slot == active_slot_) ? cur_pos_ : slot_cur_pos_[slot];
}

const std::vector<int64_t>& Qwen4ExpEngine::slot_history_ids(int slot) const {
    if (slot == active_slot_) return history_ids_;
    return slot_history_ids_[slot];
}

void Qwen4ExpEngine::set_visual_embedding_override(
    int64_t image_pad_id, int64_t video_pad_id, std::vector<float> rows)
{
    vis_image_pad_id_ = image_pad_id;
    vis_video_pad_id_ = video_pad_id;
    vis_rows_ = std::move(rows);
    vis_cursor_ = 0;
}

void Qwen4ExpEngine::clear_visual_embedding_override() {
    vis_image_pad_id_ = -1;
    vis_video_pad_id_ = -1;
    vis_rows_.clear();
    vis_cursor_ = 0;
}

void Qwen4ExpEngine::check_cancelled() {
    if (cancel_check_ && cancel_check_()) {
        join_ple_gather();
        if (stream_) (void)cudaStreamSynchronize(stream_);
        reset();
        throw Qwen4ExpCancelled{};
    }
}

void Qwen4ExpEngine::reset() {
    cur_pos_ = 0;
    history_ids_.clear();
    if (d_gdn_state_) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_gdn_state_, 0,
            size_t(cfg_.num_gdn_layers) * cfg_.gdn_num_v_heads * cfg_.gdn_head_dim * cfg_.gdn_head_dim * sizeof(float), stream_));
    }
    if (d_gdn_conv_state_) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_gdn_conv_state_, 0,
            size_t(cfg_.num_gdn_layers) * cfg_.gdn_qkv_dim() * cfg_.gdn_conv_state_len() * sizeof(float), stream_));
    }
    if (d_ple_conv_state_) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_ple_conv_state_, 0,
            size_t(cfg_.hc_flat_dim()) * cfg_.ple_conv_state_len() * sizeof(float), stream_));
    }
    if (d_idx_raw_) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_idx_raw_, 0,
            size_t(cfg_.num_qsa_layers) * 4 * cfg_.idx_head_dim * sizeof(__half), stream_));
    }
    if (d_kv_logit_bias_) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_kv_logit_bias_, 0, size_t(max_seq_len_) * sizeof(float), stream_));
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Qwen4ExpEngine::run_hc_mix(
    const HcWeights& hc, const float* y_prev, const float* post_prev,
    float* mixed_out, float* post_out, int M, int tok_offset)
{
    const int H = cfg_.hidden_size;
    const int F = cfg_.hc_flat_dim();
    const int R = cfg_.hc_rank;
    const int mult = cfg_.hc_mult;

    const bool is_q8_hc = (hc.down.type == uint32_t(GgmlType::Q8_0)) &&
                          (hc.up.type   == uint32_t(GgmlType::Q8_0)) &&
                          (!hc.inject.ptr || hc.inject.type == uint32_t(GgmlType::Q8_0)) &&
                          ((F & 31) == 0) && ((R & 31) == 0) && (R <= 1024);
    const bool is_q4_hc = (hc.down.type == uint32_t(GgmlType::Q4_0)) &&
                          (hc.up.type   == uint32_t(GgmlType::Q4_0)) &&
                          (!hc.inject.ptr || hc.inject.type == uint32_t(GgmlType::Q4_0)) &&
                          ((F & 31) == 0) && ((R & 31) == 0) && (R <= 1024);
    const bool is_bf16_hc = (hc.down.type == uint32_t(GgmlType::BF16)) &&
                            (hc.up.type   == uint32_t(GgmlType::BF16)) &&
                            (!hc.inject.ptr || hc.inject.type == uint32_t(GgmlType::BF16)) &&
                            ((F & 7) == 0) && ((R & 7) == 0) && (R <= 1024);

    // When M > dense_chunk_ (e.g., 4K super-chunk prefill), pre-dequantize hc.down, hc.up, hc.inject
    // ONCE into d_w_bf16_ (~13 MiB << 64 MiB!) instead of 8x redundantly inside the micro-batch loop!
    const size_t n_down = size_t(R) * size_t(F);
    const size_t n_up   = size_t(F) * size_t(R);
    const size_t n_inj  = size_t(mult) * size_t(F);
    const bool pre_deq_hc = (M > dense_chunk_) && (n_down + n_up + n_inj <= w_bf16_elems_);
    const void* down_ptr = hc.down.ptr;
    uint32_t down_type   = hc.down.type;
    const void* up_ptr   = hc.up.ptr;
    uint32_t up_type     = hc.up.type;
    const void* inj_ptr  = hc.inject.ptr;
    uint32_t inj_type    = hc.inject.type;
    if (pre_deq_hc) {
        __nv_bfloat16* w_d = d_w_bf16_;
        __nv_bfloat16* w_u = w_d + n_down;
        __nv_bfloat16* w_i = w_u + n_up;
        if (down_type != uint32_t(GgmlType::BF16)) {
            ggml_q::launch_ggml_dequant_bf16(down_type, down_ptr, w_d, R, F, stream_);
            down_ptr = w_d; down_type = uint32_t(GgmlType::BF16);
        }
        if (up_type != uint32_t(GgmlType::BF16)) {
            ggml_q::launch_ggml_dequant_bf16(up_type, up_ptr, w_u, F, R, stream_);
            up_ptr = w_u; up_type = uint32_t(GgmlType::BF16);
        }
        if (inj_ptr && inj_type != uint32_t(GgmlType::BF16)) {
            ggml_q::launch_ggml_dequant_bf16(inj_type, inj_ptr, w_i, mult, F, stream_);
            inj_ptr = w_i; inj_type = uint32_t(GgmlType::BF16);
        }
    }

    for (int off = 0; off < M; off += dense_chunk_) {
        const int m = std::min(dense_chunk_, M - off);
        const int t = tok_offset + off;
        float* st_s = d_streams_ + size_t(t) * size_t(F);
        const float* yp_s = y_prev ? (y_prev + size_t(t) * size_t(H)) : nullptr;
        const float* pp_s = post_prev ? (post_prev + size_t(t) * size_t(mult)) : nullptr;
        float* mx_s = mixed_out + size_t(off) * size_t(H);
        float* po_s = post_out ? (post_out + size_t(off) * size_t(mult)) : nullptr;

        launch_hc_apply_and_rmsnorm(st_s, yp_s, pp_s, hc.norm, d_normed_,
                                    m, H, mult, cfg_.rms_norm_eps, stream_);

        if (is_q8_hc && m == 1) {
            launch_hc_down_inject_q8_m1(
                hc.down.ptr, (hc.inject.ptr && po_s) ? hc.inject.ptr : nullptr,
                d_normed_, d_hc_t_, po_s, R, F, mult, stream_);
            launch_hc_up_mix_q8_m1(
                hc.up.ptr, d_hc_t_, d_normed_, mx_s, H, R, mult, stream_);
            continue;
        }
        if (is_q8_hc && m >= 2 && m <= 8) {
            launch_hc_down_inject_q8_small_m(
                hc.down.ptr, (hc.inject.ptr && po_s) ? hc.inject.ptr : nullptr,
                d_normed_, d_hc_t_, po_s, m, R, F, mult, stream_);
            launch_hc_up_mix_q8_small_m(
                hc.up.ptr, d_hc_t_, d_normed_, mx_s, m, H, R, mult, stream_);
            continue;
        }
        if (is_q4_hc && m == 1) {
            launch_hc_down_inject_q4_m1(
                hc.down.ptr, (hc.inject.ptr && po_s) ? hc.inject.ptr : nullptr,
                d_normed_, d_hc_t_, po_s, R, F, mult, stream_);
            launch_hc_up_mix_q4_m1(
                hc.up.ptr, d_hc_t_, d_normed_, mx_s, H, R, mult, stream_);
            continue;
        }
        if (is_q4_hc && m >= 2 && m <= 8) {
            launch_hc_down_inject_q4_small_m(
                hc.down.ptr, (hc.inject.ptr && po_s) ? hc.inject.ptr : nullptr,
                d_normed_, d_hc_t_, po_s, m, R, F, mult, stream_);
            launch_hc_up_mix_q4_small_m(
                hc.up.ptr, d_hc_t_, d_normed_, mx_s, m, H, R, mult, stream_);
            continue;
        }
        if (is_bf16_hc && m == 1) {
            launch_hc_down_inject_bf16_m1(
                hc.down.ptr, (hc.inject.ptr && po_s) ? hc.inject.ptr : nullptr,
                d_normed_, d_hc_t_, po_s, R, F, mult, stream_);
            launch_hc_up_mix_bf16_m1(
                hc.up.ptr, d_hc_t_, d_normed_, mx_s, H, R, mult, stream_);
            continue;
        }

        ggml_q::launch_ggml_linear(down_type, down_ptr, d_normed_, d_hc_t_,
                                   m, R, F, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        if (inj_ptr && po_s) {
            ggml_q::launch_ggml_linear(inj_type, inj_ptr, d_normed_, po_s,
                                       m, mult, F, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        }
        launch_hc_down_inject_act(d_hc_t_, (inj_ptr ? po_s : nullptr), m, R, mult, stream_);

        ggml_q::launch_ggml_linear(up_type, up_ptr, d_hc_t_, d_hc_up_,
                                   m, F, R, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        launch_hc_up_mix(d_hc_up_, d_normed_, mx_s, m, H, mult, stream_);
    }
}

void Qwen4ExpEngine::gather_ple_cpu(int past_len, int M) {
    if (!ple_table_mmap_ || cfg_.ple_multipliers.size() < size_t(cfg_.ple_ngram_size) ||
        cfg_.ple_head_offsets.size() < size_t(cfg_.ple_num_heads()) ||
        cfg_.ple_head_vocab_sizes.size() < size_t(cfg_.ple_num_heads())) {
        return;
    }

    const int NGRAM = cfg_.ple_ngram_size;       // 3
    const int HPN   = cfg_.ple_heads_per_ngram;  // 8
    const int HD    = cfg_.ple_head_dim;         // 160
    const int H     = cfg_.hidden_size;          // 2560
    const int64_t EOS = cfg_.ple_eos_id;
    float* dst_base = h_ple_emb_pinned_ ? h_ple_emb_pinned_ : h_ple_emb_.data();
    const int n_workers = (M >= 2) ? std::min(M, PLE_CACHE_WORKERS) : 1;

    auto worker_fn = [&](int w) {
        const int m_begin = (w * M) / n_workers;
        const int m_end   = ((w + 1) * M) / n_workers;
        int64_t* c_keys = ple_cache_keys_.data() + size_t(w) * size_t(PLE_CACHE_SLOTS);
        float*   c_vals = ple_cache_vals_.data() + size_t(w) * size_t(PLE_CACHE_SLOTS) * size_t(HD);
        constexpr uint32_t MASK = uint32_t(PLE_CACHE_SLOTS - 1);
        const int64_t* history = history_ids_.data();

        for (int m = m_begin; m < m_end; ++m) {
            const int p = past_len + m;
            int prev_eos = -1;
            const int scan_lo = std::max(0, p - (NGRAM - 1));
            for (int q = p - 1; q >= scan_lo; --q) {
                if (history[q] == EOS) { prev_eos = q; break; }
            }
            const int seg_start = prev_eos + 1;
            uint64_t mixed = static_cast<uint64_t>(history[p]) * static_cast<uint64_t>(cfg_.ple_multipliers[0]);
            float* dst_row = dst_base + size_t(m) * size_t(H);
            for (int s = 1; s < NGRAM; ++s) {
                const int64_t src_tok = (p - s >= seg_start && p - s >= 0) ? history[p - s] : EOS;
                mixed ^= static_cast<uint64_t>(src_tok) * static_cast<uint64_t>(cfg_.ple_multipliers[s]);
                const int lo = (s - 1) * HPN;
                for (int h = lo; h < lo + HPN; ++h) {
                    int64_t mod = static_cast<int64_t>(mixed) % cfg_.ple_head_vocab_sizes[h];
                    if (mod < 0) mod += cfg_.ple_head_vocab_sizes[h];
                    const int64_t row_id = mod + cfg_.ple_head_offsets[h];
                    float* dst_h = dst_row + h * HD;
                    const uint32_t slot = static_cast<uint32_t>((uint64_t(row_id) * 0x9e3779b97f4a7c15ULL) >> 53) & MASK;
                    if (c_keys[slot] == row_id) {
                        std::memcpy(dst_h, c_vals + size_t(slot) * size_t(HD), size_t(HD) * sizeof(float));
                    } else {
                        const uint8_t* src_ptr = ple_table_mmap_ + size_t(row_id) * ple_row_bytes_;
                        ggml_q::dequant_row_cpu(ple_table_type_, src_ptr, dst_h, HD);
                        c_keys[slot] = row_id;
                        std::memcpy(c_vals + size_t(slot) * size_t(HD), dst_h, size_t(HD) * sizeof(float));
                    }
                }
            }
        }
    };

    if (n_workers <= 1) {
        worker_fn(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(size_t(n_workers - 1));
        for (int w = 1; w < n_workers; ++w) threads.emplace_back(worker_fn, w);
        worker_fn(0);
        for (auto& t : threads) t.join();
    }
}

void Qwen4ExpEngine::begin_ple_gather_async(int past_len, int M) {
    join_ple_gather();
    if (M < 32 || !ple_table_mmap_ || cfg_.ple_layer_idx <= 0) return;
    ple_gather_active_ = true;
    ple_gather_thread_ = std::thread([this, past_len, M]() {
        gather_ple_cpu(past_len, M);
    });
}

void Qwen4ExpEngine::join_ple_gather() {
    if (ple_gather_thread_.joinable()) {
        ple_gather_thread_.join();
    }
    ple_gather_active_ = false;
}

void Qwen4ExpEngine::run_ple_layer(const int64_t* /*new_tokens*/, int past_len, int M, bool save_spec_hist) {
    if (!ple_table_mmap_ || cfg_.ple_multipliers.size() < size_t(cfg_.ple_ngram_size) ||
        cfg_.ple_head_offsets.size() < size_t(cfg_.ple_num_heads()) ||
        cfg_.ple_head_vocab_sizes.size() < size_t(cfg_.ple_num_heads())) {
        return;
    }

    const int H = cfg_.hidden_size;    // 2560
    const int F = cfg_.hc_flat_dim();  // 10240

    // 1. Finish overlapped Layer-0 CPU PLE gather (or run inline for small M < 32)
    if (ple_gather_active_) {
        join_ple_gather();
    } else {
        gather_ple_cpu(past_len, M);
    }

    // 2. Upload emb [M, 2560] -> d_mixed_ (pinned H2D @ ~25 GB/s!)
    const float* src_emb = h_ple_emb_pinned_ ? h_ple_emb_pinned_ : h_ple_emb_.data();
    HF_CUDA_CHECK(cudaMemcpyAsync(d_mixed_, src_emb, size_t(M) * size_t(H) * sizeof(float),
                                  cudaMemcpyHostToDevice, stream_));

    // Single-dequant w_ple_key_ + w_ple_val_ ONCE per super-chunk (32.8M BF16 <= 54M d_w_bf16_)!
    const size_t n_pk = size_t(F) * size_t(H);
    const size_t n_pv = size_t(H) * size_t(H);
    const bool pre_deq_ple = (M > dense_chunk_) && (n_pk + n_pv <= w_bf16_elems_);
    const void *pk_p = w_ple_key_.ptr, *pv_p = w_ple_val_.ptr;
    uint32_t pk_t = w_ple_key_.type, pv_t = w_ple_val_.type;
    if (pre_deq_ple) {
        if (pk_t != uint32_t(GgmlType::BF16)) {
            ggml_q::launch_ggml_dequant_bf16(pk_t, pk_p, d_w_bf16_, F, H, stream_);
            pk_p = d_w_bf16_; pk_t = uint32_t(GgmlType::BF16);
        }
        if (pv_t != uint32_t(GgmlType::BF16)) {
            ggml_q::launch_ggml_dequant_bf16(pv_t, pv_p, d_w_bf16_ + n_pk, H, H, stream_);
            pv_p = d_w_bf16_ + n_pk; pv_t = uint32_t(GgmlType::BF16);
        }
    }

    // 3-4. Micro-batched PLE projection + dilated conv in dense_chunk_ slices
    for (int off = 0; off < M; off += dense_chunk_) {
        const int m = std::min(dense_chunk_, M - off);
        const float* x_s = d_mixed_ + size_t(off) * size_t(H);
        float* st_s = d_streams_ + size_t(off) * size_t(F);
        ggml_q::launch_ggml_linear(pk_t, pk_p, x_s, d_buf_a_,
                                   m, F, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        ggml_q::launch_ggml_linear(pv_t, pv_p, x_s, d_sublayer_y_,
                                   m, H, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        launch_ple_norm_dot_gate(d_buf_a_, st_s, w_ple_norm_k_, w_ple_norm_q_,
                                 d_post_b_, m, H, cfg_.hc_mult, cfg_.rms_norm_eps, stream_);
        launch_ple_gate_and_conv_norm(d_post_b_, d_sublayer_y_, w_ple_norm_c_,
                                      d_buf_d_, d_normed_, m, H, cfg_.hc_mult, cfg_.rms_norm_eps, stream_);
        launch_ple_dilated_conv_add(d_normed_, d_buf_d_, w_ple_conv1d_, d_ple_conv_state_,
                                    st_s, m, F, cfg_.ple_conv_dilation(), stream_,
                                    (save_spec_hist && d_ple_conv_hist_ && off == 0) ? d_ple_conv_hist_ : nullptr,
                                    ple_conv_elems_);
    }
}

void Qwen4ExpEngine::run_layer_multi(
    int l, int M, int past_len, float coarse_c,
    const float*& pend_y, const float*& pend_post,
    float*& cur_post, float*& alt_post, bool save_spec_hist,
    double& t_hc, double& t_gdn, double& t_qsa, double& t_router_sh, double& t_moe,
    bool prof)
{
    const auto& lw = layers_[l];
    const int H = cfg_.hidden_size;
    const int FF = cfg_.shared_intermediate;
    auto now_ms = [&]() -> double {
        if (!prof) return 0.0;
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };

    double tp = now_ms();
    run_hc_mix(lw.hc_attn, pend_y, pend_post, d_mixed_, cur_post, M);
    t_hc += now_ms() - tp;
    tp = now_ms();

    if (lw.is_qsa) {
        const int qo = lw.ordinal;
        const int H_Q  = cfg_.qsa_num_q_heads;
        const int H_KV = cfg_.qsa_num_kv_heads;
        const int D    = cfg_.qsa_head_dim;
        const size_t k_layer_stride  = size_t(max_seq_len_) * H_KV * k_bytes_per_head_;
        const size_t v_layer_stride  = size_t(max_seq_len_) * H_KV * v_bytes_per_head_;
        const size_t sc_layer_stride = size_t(max_seq_len_) * H_KV * sc_halfs_per_head_;
        int8_t* k_lay  = d_k_cache_  + size_t(qo) * k_layer_stride;
        int8_t* v_lay  = d_v_cache_  + size_t(qo) * v_layer_stride;
        __half* ks_lay = d_k_scales_ + size_t(qo) * sc_layer_stride;
        __half* vs_lay = d_v_scales_ + size_t(qo) * sc_layer_stride;
        __half* ip_lay  = d_idx_pool_ + size_t(qo) * size_t(max_blocks_) * cfg_.idx_head_dim;
        const size_t ir_off = size_t(qo) * 4 * cfg_.idx_head_dim;
        __half* ir_lay  = d_idx_raw_ + ir_off;

        // Single-dequant QSA projections once per super-chunk (M > dense_chunk_) into d_w_bf16_!
        const int q_dim  = cfg_.qsa_q_out_dim();
        const int kv_dim = cfg_.qsa_kv_out_dim();
        const int o_dim  = cfg_.qsa_o_in_dim();
        const int ik_dim = cfg_.idx_head_dim;
        const int iq_dim = cfg_.idx_q_heads * cfg_.idx_head_dim;
        const size_t n_q  = size_t(q_dim)  * size_t(H);
        const size_t n_k  = size_t(kv_dim) * size_t(H);
        const size_t n_v  = size_t(kv_dim) * size_t(H);
        const size_t n_o  = size_t(H)      * size_t(o_dim);
        const size_t n_ik = size_t(ik_dim) * size_t(H);
        const size_t n_iq = size_t(iq_dim) * size_t(H);
        const bool pre_deq_qsa = (M > dense_chunk_) && (n_q + n_k + n_v + n_o + n_ik + n_iq <= w_bf16_elems_);
        const void *pq_ptr = lw.qsa_q.ptr, *pk_ptr = lw.qsa_k.ptr, *pv_ptr = lw.qsa_v.ptr;
        const void *po_ptr = lw.qsa_out.ptr, *pik_ptr = lw.idx_k_proj.ptr, *piq_ptr = lw.idx_q_proj.ptr;
        uint32_t pq_t = lw.qsa_q.type, pk_t = lw.qsa_k.type, pv_t = lw.qsa_v.type;
        uint32_t po_t = lw.qsa_out.type, pik_t = lw.idx_k_proj.type, piq_t = lw.idx_q_proj.type;
        if (pre_deq_qsa) {
            __nv_bfloat16* wp = d_w_bf16_;
            auto deq1 = [&](const void*& p, uint32_t& t, int rows, int cols) {
                if (t != uint32_t(GgmlType::BF16)) {
                    ggml_q::launch_ggml_dequant_bf16(t, p, wp, rows, cols, stream_);
                    p = wp; t = uint32_t(GgmlType::BF16);
                }
                wp += size_t(rows) * size_t(cols);
            };
            deq1(pq_ptr,  pq_t,  q_dim,  H);
            deq1(pk_ptr,  pk_t,  kv_dim, H);
            deq1(pv_ptr,  pv_t,  kv_dim, H);
            deq1(po_ptr,  po_t,  H,      o_dim);
            deq1(pik_ptr, pik_t, ik_dim, H);
            if (past_len + M > cfg_.qsa_sparse_threshold()) {
                deq1(piq_ptr, piq_t, iq_dim, H);
            }
        }

        for (int off = 0; off < M; off += dense_chunk_) {
            const int m = std::min(dense_chunk_, M - off);
            const int pl = past_len + off;
            const float* mx_s = d_mixed_ + size_t(off) * size_t(H);
            float* ys_s = d_sublayer_y_ + size_t(off) * size_t(H);

            ggml_q::launch_ggml_linear(pq_t, pq_ptr, mx_s, d_buf_a_,
                                       m, q_dim, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            ggml_q::launch_ggml_linear(pk_t, pk_ptr, mx_s, d_kv_tmp_k_,
                                       m, kv_dim, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            ggml_q::launch_ggml_linear(pv_t, pv_ptr, mx_s, d_kv_tmp_v_,
                                       m, kv_dim, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);

            launch_qsa_q_norm_rope(d_buf_a_, lw.qsa_q_norm, d_buf_b_, d_buf_c_,
                                   pl, m, H_Q, D, cfg_.qsa_rope_dim, cfg_.qsa_rope_theta, cfg_.rms_norm_eps, stream_);

            launch_qsa_kv_norm_rope_quant_store(d_kv_tmp_k_, d_kv_tmp_v_, lw.qsa_k_norm,
                                                k_lay, v_lay, ks_lay, vs_lay,
                                                pl, m, max_seq_len_, H_KV, D,
                                                cfg_.qsa_rope_dim, cfg_.qsa_rope_theta, cfg_.rms_norm_eps, stream_, kv_mode_);

            __half* ir_hist = (save_spec_hist && d_idx_raw_hist_ && off == 0) ? (d_idx_raw_hist_ + ir_off) : nullptr;
            ggml_q::launch_ggml_linear(pik_t, pik_ptr, mx_s, d_idx_k_,
                                       m, ik_dim, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            launch_qsa_idx_update_pool(d_idx_k_, lw.idx_k_norm, ir_lay, ip_lay,
                                       pl, m, max_blocks_, cfg_.idx_head_dim,
                                       cfg_.qsa_rope_dim, cfg_.qsa_rope_theta, cfg_.rms_norm_eps, stream_,
                                       ir_hist, idx_raw_elems_);

            const bool need_sparse = (pl + m > cfg_.qsa_sparse_threshold());
            if (need_sparse) {
                ggml_q::launch_ggml_linear(piq_t, piq_ptr, mx_s, d_idx_q_,
                                           m, iq_dim, H,
                                           d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                launch_qsa_idx_q_norm_rope(d_idx_q_, lw.idx_q_norm, d_idx_q_,
                                           pl, m, cfg_.idx_q_heads, cfg_.idx_head_dim,
                                           cfg_.qsa_rope_dim, cfg_.qsa_rope_theta, cfg_.rms_norm_eps, stream_);
                launch_qsa_idx_score_and_select(d_idx_q_, ip_lay, d_idx_scores_, d_idx_topk_, d_idx_counts_,
                                                pl, m, max_blocks_, cfg_.idx_topk_blocks(), stream_);
            }

            launch_qsa_attention_int8(d_buf_b_, d_buf_c_, k_lay, v_lay, ks_lay, vs_lay,
                                      need_sparse ? d_idx_topk_ : nullptr,
                                      need_sparse ? d_idx_counts_ : nullptr,
                                      d_buf_a_, pl, m, H_Q, H_KV, D,
                                      cfg_.idx_topk_blocks(), cfg_.idx_compress, stream_, d_kv_logit_bias_, kv_mode_);

            ggml_q::launch_ggml_linear(po_t, po_ptr, d_buf_a_, ys_s,
                                       m, H, o_dim,
                                       d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        }
    } else {
        const int go = lw.ordinal;
        const int C = cfg_.gdn_qkv_dim();
        const int VH = cfg_.gdn_num_v_heads;
        const int KH = cfg_.gdn_num_k_heads;
        const int GD = cfg_.gdn_head_dim;
        const size_t conv_off = size_t(go) * size_t(C) * size_t(cfg_.gdn_conv_state_len());
        const size_t ssm_off  = size_t(go) * size_t(VH) * size_t(GD) * size_t(GD);
        float* conv_st   = d_gdn_conv_state_ + conv_off;
        float* ssm_st    = d_gdn_state_      + ssm_off;

        // Single-dequant GDN projections once per super-chunk (M > dense_chunk_) into d_w_bf16_!
        const int v_dim = cfg_.gdn_v_dim();
        const size_t n_qkv  = size_t(C)     * size_t(H);
        const size_t n_gate = size_t(v_dim) * size_t(H);
        const size_t n_out  = size_t(H)     * size_t(v_dim);
        const size_t n_ab   = size_t(VH)    * size_t(H);
        const bool pre_deq_gdn = (M > dense_chunk_) && (n_qkv + n_gate + n_out + 2 * n_ab <= w_bf16_elems_);
        const void *pqkv_ptr = lw.gdn_qkv.ptr, *pgate_ptr = lw.gdn_gate.ptr, *pout_ptr = lw.gdn_out.ptr;
        const void *pa_ptr = lw.gdn_alpha.ptr, *pb_ptr = lw.gdn_beta.ptr;
        uint32_t pqkv_t = lw.gdn_qkv.type, pgate_t = lw.gdn_gate.type, pout_t = lw.gdn_out.type;
        uint32_t pa_t = lw.gdn_alpha.type, pb_t = lw.gdn_beta.type;
        if (pre_deq_gdn) {
            __nv_bfloat16* wp = d_w_bf16_;
            auto deq1 = [&](const void*& p, uint32_t& t, int rows, int cols) {
                if (t != uint32_t(GgmlType::BF16)) {
                    ggml_q::launch_ggml_dequant_bf16(t, p, wp, rows, cols, stream_);
                    p = wp; t = uint32_t(GgmlType::BF16);
                }
                wp += size_t(rows) * size_t(cols);
            };
            deq1(pqkv_ptr,  pqkv_t,  C,     H);
            deq1(pgate_ptr, pgate_t, v_dim, H);
            deq1(pout_ptr,  pout_t,  H,     v_dim);
            deq1(pa_ptr,    pa_t,    VH,    H);
            deq1(pb_ptr,    pb_t,    VH,    H);
        }

        for (int off = 0; off < M; off += dense_chunk_) {
            const int m = std::min(dense_chunk_, M - off);
            const float* mx_s = d_mixed_ + size_t(off) * size_t(H);
            float* ys_s = d_sublayer_y_ + size_t(off) * size_t(H);
            float* conv_hist = (save_spec_hist && d_gdn_conv_hist_ && off == 0)  ? (d_gdn_conv_hist_  + conv_off) : nullptr;
            float* ssm_hist  = (save_spec_hist && d_gdn_state_hist_ && off == 0) ? (d_gdn_state_hist_ + ssm_off)  : nullptr;

            ggml_q::launch_ggml_linear(pqkv_t, pqkv_ptr, mx_s, d_buf_a_,
                                       m, C, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            ggml_q::launch_ggml_linear(pgate_t, pgate_ptr, mx_s, d_buf_b_,
                                       m, v_dim, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);

            launch_gdn_conv1d_silu(d_buf_a_, lw.gdn_conv1d, conv_st, m, C, stream_,
                                   conv_hist, gdn_conv_elems_);
            if (m == 1 && coarse_c <= 1.0f && lw.gdn_alpha.type == uint32_t(GgmlType::BF16) &&
                lw.gdn_beta.type == uint32_t(GgmlType::BF16) && ((H & 7) == 0)) {
                launch_gdn_alpha_beta_gates_bf16_m1(
                    lw.gdn_alpha.ptr, lw.gdn_beta.ptr, mx_s, lw.gdn_a, lw.gdn_dt_bias,
                    d_gdn_g_, d_gdn_beta_, VH, H, stream_);
            } else {
                ggml_q::launch_ggml_linear(pa_t, pa_ptr, mx_s, d_gdn_alpha_,
                                           m, VH, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                ggml_q::launch_ggml_linear(pb_t, pb_ptr, mx_s, d_gdn_beta_,
                                           m, VH, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                launch_gdn_compute_gates(d_gdn_alpha_, d_gdn_beta_, lw.gdn_a, lw.gdn_dt_bias,
                                         d_gdn_g_, d_gdn_beta_, m, VH, stream_, coarse_c);
            }
            launch_gdn_recurrence(d_buf_a_, d_gdn_g_, d_gdn_beta_, ssm_st, d_buf_c_, m, KH, VH, GD, stream_,
                                  ssm_hist, gdn_state_elems_);
            launch_gdn_norm_and_gate(d_buf_c_, d_buf_b_, lw.gdn_norm, m, VH, GD, cfg_.rms_norm_eps, stream_);
            ggml_q::launch_ggml_linear(pout_t, pout_ptr, d_buf_c_, ys_s,
                                       m, H, v_dim,
                                       d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        }
    }

    if (lw.is_qsa) t_qsa += now_ms() - tp;
    else           t_gdn += now_ms() - tp;

    pend_y = d_sublayer_y_;
    pend_post = cur_post;
    std::swap(cur_post, alt_post);

    // --- MoE FFN Sublayer (Shared Expert + 3-Tier Offloaded 512-Expert Top-10 Routed MoE) ---
    tp = now_ms();
    run_hc_mix(lw.hc_ffn, pend_y, pend_post, d_mixed_, cur_post, M);
    t_hc += now_ms() - tp;
    tp = now_ms();

    const bool fused_router_sh = (M == 1) &&
        (lw.router.type == uint32_t(GgmlType::BF16)) &&
        (lw.shexp_gate_inp.type == uint32_t(GgmlType::BF16)) &&
        ((H & 7) == 0);
    if (fused_router_sh) {
        launch_router_and_shexp_gate_bf16_m1(
            lw.router.ptr, lw.shexp_gate_inp.ptr, d_mixed_,
            d_router_logits_, d_shexp_logit_, cfg_.num_experts, H, stream_);
        launch_moe_router_softmax_topk(d_router_logits_, d_topk_ids_, d_topk_weights_,
                                       1, cfg_.num_experts, cfg_.top_k, stream_);
    } else {
        const void* r_ptr = lw.router.ptr;
        uint32_t r_type   = lw.router.type;
        if (M > dense_chunk_ && r_type != uint32_t(GgmlType::BF16) &&
            size_t(cfg_.num_experts) * size_t(H) <= w_bf16_elems_) {
            ggml_q::launch_ggml_dequant_bf16(r_type, r_ptr, d_w_bf16_, cfg_.num_experts, H, stream_);
            r_ptr = d_w_bf16_; r_type = uint32_t(GgmlType::BF16);
        }
        for (int off = 0; off < M; off += dense_chunk_) {
            const int m = std::min(dense_chunk_, M - off);
            ggml_q::launch_ggml_linear(r_type, r_ptr,
                                       d_mixed_ + size_t(off) * size_t(H), d_router_logits_,
                                       m, cfg_.num_experts, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            launch_moe_router_softmax_topk(d_router_logits_,
                                           d_topk_ids_ + size_t(off) * size_t(cfg_.top_k),
                                           d_topk_weights_ + size_t(off) * size_t(cfg_.top_k),
                                           m, cfg_.num_experts, cfg_.top_k, stream_);
        }
    }
    moe_pool_.begin_route_async(d_topk_ids_, d_topk_weights_, M, stream_);

    if (M == 1) {
        if (!fused_router_sh) {
            ggml_q::launch_ggml_linear(lw.shexp_gate_inp.type, lw.shexp_gate_inp.ptr, d_mixed_, d_shexp_logit_,
                                       1, 1, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        }
        ggml_q::launch_ggml_gate_up_silu_single_m1(
            lw.shexp_gate.type, lw.shexp_gate.ptr,
            lw.shexp_up.type,   lw.shexp_up.ptr,
            d_mixed_, d_shexp_gate_, H, FF, stream_);
        ggml_q::launch_ggml_shexp_down_gated_m1(
            lw.shexp_down.type, lw.shexp_down.ptr,
            d_shexp_gate_, d_shexp_logit_, d_sublayer_y_, H, FF, /*add_to_y=*/false, stream_);
    } else {
        const size_t n_sh = size_t(FF) * size_t(H);
        const bool pre_deq_sh = (M > dense_chunk_) && (3 * n_sh <= w_bf16_elems_);
        const void *sg_p = lw.shexp_gate.ptr, *su_p = lw.shexp_up.ptr, *sd_p = lw.shexp_down.ptr;
        uint32_t sg_t = lw.shexp_gate.type, su_t = lw.shexp_up.type, sd_t = lw.shexp_down.type;
        if (pre_deq_sh) {
            if (sg_t != uint32_t(GgmlType::BF16)) {
                ggml_q::launch_ggml_dequant_bf16(sg_t, sg_p, d_w_bf16_, FF, H, stream_);
                sg_p = d_w_bf16_; sg_t = uint32_t(GgmlType::BF16);
            }
            if (su_t != uint32_t(GgmlType::BF16)) {
                ggml_q::launch_ggml_dequant_bf16(su_t, su_p, d_w_bf16_ + n_sh, FF, H, stream_);
                su_p = d_w_bf16_ + n_sh; su_t = uint32_t(GgmlType::BF16);
            }
            if (sd_t != uint32_t(GgmlType::BF16)) {
                ggml_q::launch_ggml_dequant_bf16(sd_t, sd_p, d_w_bf16_ + 2 * n_sh, H, FF, stream_);
                sd_p = d_w_bf16_ + 2 * n_sh; sd_t = uint32_t(GgmlType::BF16);
            }
        }
        for (int off = 0; off < M; off += dense_chunk_) {
            const int m = std::min(dense_chunk_, M - off);
            const float* mx_s = d_mixed_ + size_t(off) * size_t(H);
            float* ys_s = d_sublayer_y_ + size_t(off) * size_t(H);
            ggml_q::launch_ggml_linear(lw.shexp_gate_inp.type, lw.shexp_gate_inp.ptr, mx_s, d_shexp_logit_,
                                       m, 1, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            ggml_q::launch_ggml_linear(sg_t, sg_p, mx_s, d_shexp_gate_,
                                       m, FF, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            ggml_q::launch_ggml_linear(su_t, su_p, mx_s, d_shexp_up_,
                                       m, FF, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            launch_silu_mul_f32(d_shexp_gate_, d_shexp_up_, d_shexp_gate_, size_t(m) * size_t(FF), stream_);
            ggml_q::launch_ggml_linear(sd_t, sd_p, d_shexp_gate_, d_shexp_out_,
                                       m, H, FF, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            launch_shexp_gated_add(d_shexp_out_, d_shexp_logit_, ys_s, m, H, /*add_to_y=*/false, stream_);
        }
    }
    t_router_sh += now_ms() - tp;

    tp = now_ms();
    moe_pool_.finish_layer(l, d_mixed_, d_sublayer_y_,
                           M, /*add_to_y=*/true, d_w_bf16_, nullptr, cublas_, stream_,
                           /*is_spec_verify=*/save_spec_hist);
    t_moe += now_ms() - tp;

    pend_y = d_sublayer_y_;
    pend_post = cur_post;
    std::swap(cur_post, alt_post);
}

void Qwen4ExpEngine::forward_chunk(
    const int64_t* h_tokens, int M, bool compute_logits,
    float* h_logits_out, int32_t* argmax_out,
    bool all_token_logits, bool save_spec_hist)
{
    const int past_len = cur_pos_;
    if (past_len + M > max_seq_len_) {
        throw std::runtime_error("Qwen4ExpEngine: sequence length exceeds max_seq_len (" +
                                 std::to_string(past_len + M) + " > " + std::to_string(max_seq_len_) + ")");
    }
    if (d_kv_logit_bias_) {
        launch_photon_fill_f32(d_kv_logit_bias_ + past_len, 0.0f, M, stream_);
    }
    const int hist_past_len = static_cast<int>(history_ids_.size());
    for (int m = 0; m < M; ++m) history_ids_.push_back(h_tokens[m]);

    const int H = cfg_.hidden_size;
    const int FF = cfg_.shared_intermediate;

    const char* prof_env = std::getenv("NEFON_PROFILE_QWEN4EXP");
    const bool prof = (prof_env != nullptr) && ((M <= MAX_SPEC_M) || (std::strcmp(prof_env, "all") == 0) || (std::strcmp(prof_env, "prefill") == 0 && M > MAX_SPEC_M));
    const bool use_graphs = (M == 1) && use_m1_graphs_ && !prof;
    double t_ple = 0, t_hc = 0, t_gdn = 0, t_qsa = 0, t_router_sh = 0, t_moe = 0, t_head = 0;
    auto now_ms = [&]() -> double {
        if (!prof) return 0.0;
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    double tp = 0.0;

    // 1. Token embeddings -> expand to 4 FP32 streams + start async PLE CPU gather overlapped with Layer 0!
    struct PleJoinGuard {
        Qwen4ExpEngine* eng;
        ~PleJoinGuard() { eng->join_ple_gather(); }
    } ple_guard{this};
    begin_ple_gather_async(hist_past_len, M);

    std::vector<int32_t> tok32(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) tok32[m] = static_cast<int32_t>(h_tokens[m]);
    HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, tok32.data(), size_t(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream_));
    ggml_q::launch_ggml_embed_lookup(w_embd_.type, w_embd_.ptr, d_tok_ids_, d_mixed_, M, H, stream_);
    if (!vis_rows_.empty()) {
        const size_t total_vis_rows = vis_rows_.size() / size_t(H);
        int m = 0;
        while (m < M) {
            if (h_tokens[m] == vis_image_pad_id_ || h_tokens[m] == vis_video_pad_id_) {
                int span_end = m + 1;
                while (span_end < M &&
                       (h_tokens[span_end] == vis_image_pad_id_ || h_tokens[span_end] == vis_video_pad_id_)) {
                    ++span_end;
                }
                const int span_len = span_end - m;
                if (vis_cursor_ + size_t(span_len) <= total_vis_rows) {
                    HF_CUDA_CHECK(cudaMemcpyAsync(
                        d_mixed_ + size_t(m) * size_t(H),
                        vis_rows_.data() + vis_cursor_ * size_t(H),
                        size_t(span_len) * size_t(H) * sizeof(float),
                        cudaMemcpyHostToDevice, stream_));
                }
                vis_cursor_ += size_t(span_len);
                m = span_end;
            } else {
                ++m;
            }
        }
    }
    launch_expand_streams_f32(d_mixed_, d_streams_, M, H, cfg_.hc_mult, stream_);

    const float* pend_y = nullptr;
    const float* pend_post = nullptr;
    float* cur_post = d_post_a_;
    float* alt_post = d_post_b_;

    // 2. 48 Transformer Layers (36 GDN + 12 QSA, each followed by 512-expert MoE + Shared Expert)
    for (int l = 0; l < cfg_.num_layers; ++l) {
        if (M > 1 && !save_spec_hist && (l & 3) == 0) check_cancelled();
        const auto& lw = layers_[l];

        // PLE runs right before layer ple_layer_idx (after layer 0's FFN apply into streams!)
        if (l == cfg_.ple_layer_idx) {
            if (pend_y != nullptr) {
                launch_hc_apply_only(d_streams_, pend_y, pend_post, M, H, cfg_.hc_mult, stream_);
                pend_y = nullptr;
                pend_post = nullptr;
            }
            tp = now_ms();
            run_ple_layer(h_tokens, hist_past_len, M, save_spec_hist);
            t_ple += now_ms() - tp;
        }

        // --- Attention / GDN Sublayer + MoE FFN Sublayer ---
        // Fast M=1 path: GPU-side slot resolution + zero-CPU-wait VRAM-hit execution + static HIP Graphs!
        if (M == 1) {
            auto emit_router_and_resolve = [&]() {
                if (lw.router.type == uint32_t(GgmlType::Q8_0) &&
                    lw.shexp_gate_inp.type == uint32_t(GgmlType::BF16) && ((H & 31) == 0)) {
                    launch_router_and_shexp_gate_q8_m1(
                        lw.router.ptr, lw.shexp_gate_inp.ptr, d_mixed_,
                        d_router_logits_, d_shexp_logit_, cfg_.num_experts, H, stream_);
                } else if (lw.router.type == uint32_t(GgmlType::BF16) &&
                           lw.shexp_gate_inp.type == uint32_t(GgmlType::BF16) && ((H & 7) == 0)) {
                    launch_router_and_shexp_gate_bf16_m1(
                        lw.router.ptr, lw.shexp_gate_inp.ptr, d_mixed_,
                        d_router_logits_, d_shexp_logit_, cfg_.num_experts, H, stream_);
                } else {
                    ggml_q::launch_ggml_linear(lw.router.type, lw.router.ptr, d_mixed_, d_router_logits_,
                                               1, cfg_.num_experts, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                    ggml_q::launch_ggml_linear(lw.shexp_gate_inp.type, lw.shexp_gate_inp.ptr, d_mixed_, d_shexp_logit_,
                                               1, 1, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                }
                launch_moe_router_softmax_topk(d_router_logits_, d_topk_ids_, d_topk_weights_,
                                               1, cfg_.num_experts, cfg_.top_k, stream_);
                moe_pool_.resolve_m1_slots_gpu(l, d_topk_ids_, d_topk_weights_, stream_);
            };

            auto emit_gdn_full_a = [&]() {
                const int go = lw.ordinal;
                const int C = cfg_.gdn_qkv_dim();
                const int VH = cfg_.gdn_num_v_heads;
                const int KH = cfg_.gdn_num_k_heads;
                const int GD = cfg_.gdn_head_dim;
                float* conv_st = d_gdn_conv_state_ + size_t(go) * size_t(C) * size_t(cfg_.gdn_conv_state_len());
                float* ssm_st  = d_gdn_state_      + size_t(go) * size_t(VH) * size_t(GD) * size_t(GD);

                run_hc_mix(lw.hc_attn, pend_y, pend_post, d_mixed_, cur_post, 1);
                ggml_q::launch_ggml_linear(lw.gdn_qkv.type, lw.gdn_qkv.ptr, d_mixed_, d_buf_a_,
                                           1, C, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                ggml_q::launch_ggml_linear(lw.gdn_gate.type, lw.gdn_gate.ptr, d_mixed_, d_buf_b_,
                                           1, cfg_.gdn_v_dim(), H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                launch_gdn_conv1d_silu(d_buf_a_, lw.gdn_conv1d, conv_st, 1, C, stream_);
                if (lw.gdn_alpha.type == uint32_t(GgmlType::BF16) &&
                    lw.gdn_beta.type == uint32_t(GgmlType::BF16) && ((H & 7) == 0)) {
                    launch_gdn_alpha_beta_gates_bf16_m1(
                        lw.gdn_alpha.ptr, lw.gdn_beta.ptr, d_mixed_, lw.gdn_a, lw.gdn_dt_bias,
                        d_gdn_g_, d_gdn_beta_, VH, H, stream_);
                } else {
                    ggml_q::launch_ggml_linear(lw.gdn_alpha.type, lw.gdn_alpha.ptr, d_mixed_, d_gdn_alpha_,
                                               1, VH, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                    ggml_q::launch_ggml_linear(lw.gdn_beta.type, lw.gdn_beta.ptr, d_mixed_, d_gdn_beta_,
                                               1, VH, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                    launch_gdn_compute_gates(d_gdn_alpha_, d_gdn_beta_, lw.gdn_a, lw.gdn_dt_bias,
                                             d_gdn_g_, d_gdn_beta_, 1, VH, stream_);
                }
                launch_gdn_recurrence(d_buf_a_, d_gdn_g_, d_gdn_beta_, ssm_st, d_buf_c_, 1, KH, VH, GD, stream_);
                launch_gdn_norm_and_gate(d_buf_c_, d_buf_b_, lw.gdn_norm, 1, VH, GD, cfg_.rms_norm_eps, stream_);
                ggml_q::launch_ggml_linear(lw.gdn_out.type, lw.gdn_out.ptr, d_buf_c_, d_sublayer_y_,
                                           1, H, cfg_.gdn_v_dim(),
                                           d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                run_hc_mix(lw.hc_ffn, d_sublayer_y_, cur_post, d_mixed_, alt_post, 1);
                emit_router_and_resolve();
            };

            auto emit_graph_b = [&]() {
                ggml_q::launch_ggml_gate_up_silu_single_m1(
                    lw.shexp_gate.type, lw.shexp_gate.ptr,
                    lw.shexp_up.type,   lw.shexp_up.ptr,
                    d_mixed_, d_shexp_gate_, H, FF, stream_);
                ggml_q::launch_ggml_shexp_down_gated_m1(
                    lw.shexp_down.type, lw.shexp_down.ptr,
                    d_shexp_gate_, d_shexp_logit_, d_sublayer_y_, H, FF, /*add_to_y=*/false, stream_);
                moe_pool_.launch_m1_hits_gpu(l, d_mixed_, d_sublayer_y_, stream_);
            };

            if (!lw.is_qsa && use_graphs) {
                if (moe_pool_.ingraph_enabled()) {
                    // Unified single CUDA Graph per GDN layer: GDN + HC_ffn + Router + TopK +
                    // InGraphAssign + split-join __ldcs Fill + SharedExp + Hits + Misses + Book.
                    // All forked streams join back onto stream_ inside ONE graph (0 CPU sync!).
                    if (!m1_graph_a_[l]) {
                        cudaGraph_t g = nullptr;
                        HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
                        emit_gdn_full_a();
                        emit_graph_b();
                        HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
                        HF_CUDA_CHECK(cudaGraphInstantiate(&m1_graph_a_[l], g, nullptr, nullptr, 0));
                        HF_CUDA_CHECK(cudaGraphDestroy(g));
                    }
                    HF_CUDA_CHECK(cudaGraphLaunch(m1_graph_a_[l], stream_));
                    pend_y = d_sublayer_y_;
                    pend_post = alt_post;
                    continue;
                }
                // Capture Graph A (14 kernels -> 1 cudaGraphLaunch!) once per GDN layer
                if (!m1_graph_a_[l]) {
                    cudaGraph_t g = nullptr;
                    HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
                    emit_gdn_full_a();
                    HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
                    HF_CUDA_CHECK(cudaGraphInstantiate(&m1_graph_a_[l], g, nullptr, nullptr, 0));
                    HF_CUDA_CHECK(cudaGraphDestroy(g));
                }
                HF_CUDA_CHECK(cudaGraphLaunch(m1_graph_a_[l], stream_));
                moe_pool_.begin_route_m1_async(l, d_mixed_, stream_);
                if (!m1_graph_b_[l]) {
                    cudaGraph_t g = nullptr;
                    HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
                    emit_graph_b();
                    HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
                    HF_CUDA_CHECK(cudaGraphInstantiate(&m1_graph_b_[l], g, nullptr, nullptr, 0));
                    HF_CUDA_CHECK(cudaGraphDestroy(g));
                }
                HF_CUDA_CHECK(cudaGraphLaunch(m1_graph_b_[l], stream_));
                moe_pool_.finish_m1_layer(l, d_mixed_, d_sublayer_y_, stream_);
                pend_y = d_sublayer_y_;
                pend_post = alt_post; // after 2 swaps, cur_post stays d_post_a_, alt_post stays d_post_b_!
                continue;
            }

            // Eager M=1 (QSA layers, or when NEFON_PROFILE_QWEN4EXP / NO_HIP_GRAPH is set)
            tp = now_ms();
            run_hc_mix(lw.hc_attn, pend_y, pend_post, d_mixed_, cur_post, 1);
            t_hc += now_ms() - tp;
            tp = now_ms();

            if (lw.is_qsa) {
                const int qo = lw.ordinal;
                const int H_Q  = cfg_.qsa_num_q_heads;
                const int H_KV = cfg_.qsa_num_kv_heads;
                const int D    = cfg_.qsa_head_dim;
                const size_t k_layer_stride  = size_t(max_seq_len_) * H_KV * k_bytes_per_head_;
                const size_t v_layer_stride  = size_t(max_seq_len_) * H_KV * v_bytes_per_head_;
                const size_t sc_layer_stride = size_t(max_seq_len_) * H_KV * sc_halfs_per_head_;
                int8_t* k_lay  = d_k_cache_  + size_t(qo) * k_layer_stride;
                int8_t* v_lay  = d_v_cache_  + size_t(qo) * v_layer_stride;
                __half* ks_lay = d_k_scales_ + size_t(qo) * sc_layer_stride;
                __half* vs_lay = d_v_scales_ + size_t(qo) * sc_layer_stride;
                __half* ip_lay = d_idx_pool_ + size_t(qo) * size_t(max_blocks_) * cfg_.idx_head_dim;
                __half* ir_lay = d_idx_raw_  + size_t(qo) * 4 * cfg_.idx_head_dim;

                ggml_q::launch_ggml_linear(lw.qsa_q.type, lw.qsa_q.ptr, d_mixed_, d_buf_a_,
                                           1, cfg_.qsa_q_out_dim(), H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                ggml_q::launch_ggml_linear(lw.qsa_k.type, lw.qsa_k.ptr, d_mixed_, d_kv_tmp_k_,
                                           1, cfg_.qsa_kv_out_dim(), H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                ggml_q::launch_ggml_linear(lw.qsa_v.type, lw.qsa_v.ptr, d_mixed_, d_kv_tmp_v_,
                                           1, cfg_.qsa_kv_out_dim(), H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                launch_qsa_q_norm_rope(d_buf_a_, lw.qsa_q_norm, d_buf_b_, d_buf_c_,
                                       past_len, 1, H_Q, D, cfg_.qsa_rope_dim, cfg_.qsa_rope_theta, cfg_.rms_norm_eps, stream_);
                launch_qsa_kv_norm_rope_quant_store(d_kv_tmp_k_, d_kv_tmp_v_, lw.qsa_k_norm,
                                                    k_lay, v_lay, ks_lay, vs_lay,
                                                    past_len, 1, max_seq_len_, H_KV, D,
                                                    cfg_.qsa_rope_dim, cfg_.qsa_rope_theta, cfg_.rms_norm_eps, stream_, kv_mode_);
                ggml_q::launch_ggml_linear(lw.idx_k_proj.type, lw.idx_k_proj.ptr, d_mixed_, d_idx_k_,
                                           1, cfg_.idx_head_dim, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                launch_qsa_idx_update_pool(d_idx_k_, lw.idx_k_norm, ir_lay, ip_lay,
                                           past_len, 1, max_blocks_, cfg_.idx_head_dim,
                                           cfg_.qsa_rope_dim, cfg_.qsa_rope_theta, cfg_.rms_norm_eps, stream_);
                const bool need_sparse = (past_len + 1 > cfg_.qsa_sparse_threshold());
                if (need_sparse) {
                    ggml_q::launch_ggml_linear(lw.idx_q_proj.type, lw.idx_q_proj.ptr, d_mixed_, d_idx_q_,
                                               1, cfg_.idx_q_heads * cfg_.idx_head_dim, H,
                                               d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                    launch_qsa_idx_q_norm_rope(d_idx_q_, lw.idx_q_norm, d_idx_q_,
                                               past_len, 1, cfg_.idx_q_heads, cfg_.idx_head_dim,
                                               cfg_.qsa_rope_dim, cfg_.qsa_rope_theta, cfg_.rms_norm_eps, stream_);
                    launch_qsa_idx_score_and_select(d_idx_q_, ip_lay, d_idx_scores_, d_idx_topk_, d_idx_counts_,
                                                    past_len, 1, max_blocks_, cfg_.idx_topk_blocks(), stream_);
                }
                launch_qsa_attention_int8(d_buf_b_, d_buf_c_, k_lay, v_lay, ks_lay, vs_lay,
                                          need_sparse ? d_idx_topk_ : nullptr,
                                          need_sparse ? d_idx_counts_ : nullptr,
                                          d_buf_a_, past_len, 1, H_Q, H_KV, D,
                                          cfg_.idx_topk_blocks(), cfg_.idx_compress, stream_, d_kv_logit_bias_, kv_mode_);
                ggml_q::launch_ggml_linear(lw.qsa_out.type, lw.qsa_out.ptr, d_buf_a_, d_sublayer_y_,
                                           1, H, cfg_.qsa_o_in_dim(),
                                           d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                t_qsa += now_ms() - tp;
            } else {
                const int go = lw.ordinal;
                const int C = cfg_.gdn_qkv_dim();
                const int VH = cfg_.gdn_num_v_heads;
                const int KH = cfg_.gdn_num_k_heads;
                const int GD = cfg_.gdn_head_dim;
                float* conv_st = d_gdn_conv_state_ + size_t(go) * size_t(C) * size_t(cfg_.gdn_conv_state_len());
                float* ssm_st  = d_gdn_state_      + size_t(go) * size_t(VH) * size_t(GD) * size_t(GD);
                ggml_q::launch_ggml_linear(lw.gdn_qkv.type, lw.gdn_qkv.ptr, d_mixed_, d_buf_a_,
                                           1, C, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                ggml_q::launch_ggml_linear(lw.gdn_gate.type, lw.gdn_gate.ptr, d_mixed_, d_buf_b_,
                                           1, cfg_.gdn_v_dim(), H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                launch_gdn_conv1d_silu(d_buf_a_, lw.gdn_conv1d, conv_st, 1, C, stream_);
                if (lw.gdn_alpha.type == uint32_t(GgmlType::BF16) &&
                    lw.gdn_beta.type == uint32_t(GgmlType::BF16) && ((H & 7) == 0)) {
                    launch_gdn_alpha_beta_gates_bf16_m1(
                        lw.gdn_alpha.ptr, lw.gdn_beta.ptr, d_mixed_, lw.gdn_a, lw.gdn_dt_bias,
                        d_gdn_g_, d_gdn_beta_, VH, H, stream_);
                } else {
                    ggml_q::launch_ggml_linear(lw.gdn_alpha.type, lw.gdn_alpha.ptr, d_mixed_, d_gdn_alpha_,
                                               1, VH, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                    ggml_q::launch_ggml_linear(lw.gdn_beta.type, lw.gdn_beta.ptr, d_mixed_, d_gdn_beta_,
                                               1, VH, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                    launch_gdn_compute_gates(d_gdn_alpha_, d_gdn_beta_, lw.gdn_a, lw.gdn_dt_bias,
                                             d_gdn_g_, d_gdn_beta_, 1, VH, stream_);
                }
                launch_gdn_recurrence(d_buf_a_, d_gdn_g_, d_gdn_beta_, ssm_st, d_buf_c_, 1, KH, VH, GD, stream_);
                launch_gdn_norm_and_gate(d_buf_c_, d_buf_b_, lw.gdn_norm, 1, VH, GD, cfg_.rms_norm_eps, stream_);
                ggml_q::launch_ggml_linear(lw.gdn_out.type, lw.gdn_out.ptr, d_buf_c_, d_sublayer_y_,
                                           1, H, cfg_.gdn_v_dim(),
                                           d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                t_gdn += now_ms() - tp;
            }

            pend_y = d_sublayer_y_;
            pend_post = cur_post;
            std::swap(cur_post, alt_post);

            if (use_graphs) {
                if (moe_pool_.ingraph_enabled()) {
                    // QSA layer unified FFN graph: HC_ffn + Router + TopK + InGraphAssign +
                    // split-join __ldcs Fill + SharedExp + Hits + Misses + Book (0 CPU sync!).
                    if (!m1_graph_a_[l]) {
                        cudaGraph_t g = nullptr;
                        HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
                        run_hc_mix(lw.hc_ffn, pend_y, pend_post, d_mixed_, cur_post, 1);
                        emit_router_and_resolve();
                        emit_graph_b();
                        HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
                        HF_CUDA_CHECK(cudaGraphInstantiate(&m1_graph_a_[l], g, nullptr, nullptr, 0));
                        HF_CUDA_CHECK(cudaGraphDestroy(g));
                    }
                    HF_CUDA_CHECK(cudaGraphLaunch(m1_graph_a_[l], stream_));
                } else {
                    // QSA layer: capture HC_ffn + Router + TopK + ResolveSlots in Graph A, SharedExp + MoE hits in Graph B!
                    if (!m1_graph_a_[l]) {
                        cudaGraph_t g = nullptr;
                        HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
                        run_hc_mix(lw.hc_ffn, pend_y, pend_post, d_mixed_, cur_post, 1);
                        emit_router_and_resolve();
                        HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
                        HF_CUDA_CHECK(cudaGraphInstantiate(&m1_graph_a_[l], g, nullptr, nullptr, 0));
                        HF_CUDA_CHECK(cudaGraphDestroy(g));
                    }
                    HF_CUDA_CHECK(cudaGraphLaunch(m1_graph_a_[l], stream_));
                    moe_pool_.begin_route_m1_async(l, d_mixed_, stream_);
                    if (!m1_graph_b_[l]) {
                        cudaGraph_t g = nullptr;
                        HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
                        emit_graph_b();
                        HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
                        HF_CUDA_CHECK(cudaGraphInstantiate(&m1_graph_b_[l], g, nullptr, nullptr, 0));
                        HF_CUDA_CHECK(cudaGraphDestroy(g));
                    }
                    HF_CUDA_CHECK(cudaGraphLaunch(m1_graph_b_[l], stream_));
                    moe_pool_.finish_m1_layer(l, d_mixed_, d_sublayer_y_, stream_);
                }
            } else {
                tp = now_ms();
                run_hc_mix(lw.hc_ffn, pend_y, pend_post, d_mixed_, cur_post, 1);
                t_hc += now_ms() - tp;
                tp = now_ms();
                emit_router_and_resolve();
                moe_pool_.begin_route_m1_async(l, d_mixed_, stream_);
                ggml_q::launch_ggml_gate_up_silu_single_m1(
                    lw.shexp_gate.type, lw.shexp_gate.ptr,
                    lw.shexp_up.type,   lw.shexp_up.ptr,
                    d_mixed_, d_shexp_gate_, H, FF, stream_);
                ggml_q::launch_ggml_shexp_down_gated_m1(
                    lw.shexp_down.type, lw.shexp_down.ptr,
                    d_shexp_gate_, d_shexp_logit_, d_sublayer_y_, H, FF, /*add_to_y=*/false, stream_);
                t_router_sh += now_ms() - tp;
                tp = now_ms();
                moe_pool_.launch_m1_hits_gpu(l, d_mixed_, d_sublayer_y_, stream_);
                moe_pool_.finish_m1_layer(l, d_mixed_, d_sublayer_y_, stream_);
                t_moe += now_ms() - tp;
            }

            pend_y = d_sublayer_y_;
            pend_post = cur_post;
            std::swap(cur_post, alt_post);
            continue;
        }

        // --- Multi-Token Path (M > 1: Prefill & M=2..7 Speculative Verify) ---
        run_layer_multi(l, M, past_len, /*coarse_c=*/1.0f,
                        pend_y, pend_post, cur_post, alt_post, save_spec_hist,
                        t_hc, t_gdn, t_qsa, t_router_sh, t_moe, prof);
    }

    cur_pos_ += M;

    // 3. Final output_hc mix + LM head (ONLY last token for prefill/decode, or all M tokens for spec verify!)
    if (compute_logits) {
        tp = now_ms();
        const int n_out = (all_token_logits && M <= MAX_SPEC_M) ? M : 1;
        if (n_out == 1) {
            const bool fused_greedy_head = (h_logits_out == nullptr) && (argmax_out != nullptr) &&
                                           ((H & 255) == 0) && (H <= 6144) && (cfg_.vocab_size >= 256);
            if (use_graphs && !fused_greedy_head) {
                if (!m1_head_graph_) {
                    cudaGraph_t g = nullptr;
                    HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
                    run_hc_mix(w_output_hc_, pend_y, pend_post, d_mixed_, nullptr, 1, 0);
                    ggml_q::launch_ggml_gemv_f32(w_output_.type, w_output_.ptr, d_mixed_, d_logits_,
                                                 cfg_.vocab_size, H, stream_, false, 1.0f);
                    launch_argmax_f32(d_logits_, d_argmax_, cfg_.vocab_size, stream_);
                    HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
                    HF_CUDA_CHECK(cudaGraphInstantiate(&m1_head_graph_, g, nullptr, nullptr, 0));
                    HF_CUDA_CHECK(cudaGraphDestroy(g));
                }
                HF_CUDA_CHECK(cudaGraphLaunch(m1_head_graph_, stream_));
            } else {
                run_hc_mix(w_output_hc_, pend_y, pend_post, d_mixed_, nullptr, 1, M - 1);
                if (fused_greedy_head) {
                    ggml_q::launch_ggml_gemv_argmax_f32(w_output_.type, w_output_.ptr, d_mixed_,
                                                        d_logits_, d_argmax_, cfg_.vocab_size, H, stream_);
                } else {
                    ggml_q::launch_ggml_gemv_f32(w_output_.type, w_output_.ptr, d_mixed_, d_logits_,
                                                 cfg_.vocab_size, H, stream_, false, 1.0f);
                    launch_argmax_f32(d_logits_, d_argmax_, cfg_.vocab_size, stream_);
                }
            }
        } else {
            run_hc_mix(w_output_hc_, pend_y, pend_post, d_mixed_, nullptr, n_out, 0);
            ggml_q::launch_ggml_linear(w_output_.type, w_output_.ptr, d_mixed_, d_logits_,
                                       n_out, cfg_.vocab_size, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_,
                                       cublas_, stream_);
            launch_argmax_batch_f32(d_logits_, d_argmax_, n_out, cfg_.vocab_size, stream_);
        }
        t_head += now_ms() - tp;
        if (prof && (M > 1 || (cur_pos_ % 8 == 0))) {
            std::printf("\n[PROF M=%d pos=%d] PLE=%.2fms HC=%.2fms GDN=%.2fms QSA=%.2fms Router+Sh=%.2fms MoE=%.2fms Head=%.2fms Total=%.2fms\n",
                        M, cur_pos_, t_ple, t_hc, t_gdn, t_qsa, t_router_sh, t_moe, t_head,
                        t_ple + t_hc + t_gdn + t_qsa + t_router_sh + t_moe + t_head);
        }
        if (h_logits_out) {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_logits_out, d_logits_,
                                          size_t(n_out) * size_t(cfg_.vocab_size) * sizeof(float),
                                          cudaMemcpyDeviceToHost, stream_));
        }
        if (argmax_out) {
            HF_CUDA_CHECK(cudaMemcpyAsync(argmax_out, d_argmax_, size_t(n_out) * sizeof(int32_t),
                                          cudaMemcpyDeviceToHost, stream_));
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
}

void Qwen4ExpEngine::forward_photon_middle(const int64_t* h_tokens, int num_tokens) {
    if (num_tokens <= 0) return;
    if (!enable_photon_ || !d_photon_coarse_ || !d_kv_logit_bias_) {
        for (int off = 0; off < num_tokens; off += max_chunk_) {
            const int m = std::min(max_chunk_, num_tokens - off);
            forward_chunk(h_tokens + off, m, false, nullptr, nullptr);
        }
        return;
    }

    const int C = photon_compress_;
    const int H = cfg_.hidden_size;
    const int F = cfg_.hc_flat_dim();
    int split_layer = std::min(3, cfg_.num_layers);
    for (int l = 0; l < split_layer; ++l) {
        if (cfg_.is_qsa_layer(l)) { split_layer = l; break; }
    }
    if (split_layer <= 0 || num_tokens < C) {
        for (int off = 0; off < num_tokens; off += max_chunk_) {
            const int m = std::min(max_chunk_, num_tokens - off);
            forward_chunk(h_tokens + off, m, false, nullptr, nullptr);
        }
        return;
    }

    const char* prof_env = std::getenv("NEFON_PROFILE_QWEN4EXP");
    const bool prof = (prof_env != nullptr) &&
                      (std::strcmp(prof_env, "all") == 0 || std::strcmp(prof_env, "prefill") == 0);
    double t_ple = 0, t_hc = 0, t_gdn = 0, t_qsa = 0, t_router_sh = 0, t_moe = 0;
    auto now_ms = [&]() -> double {
        if (!prof) return 0.0;
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };

    const int sub_cap = std::max(C, (max_chunk_ / C) * C);
    const int max_fine_win = photon_coarse_cap_ * C;
    const float log_c = std::log(static_cast<float>(C));

    int win_off = 0;
    while (win_off < num_tokens) {
        check_cancelled();
        const int rem = num_tokens - win_off;
        const int win_fine = (std::min(max_fine_win, rem) / C) * C;
        if (win_fine < C) {
            forward_chunk(h_tokens + win_off, rem, false, nullptr, nullptr);
            break;
        }
        const int M_c = win_fine / C;
        const int start_kv = cur_pos_;
        if (start_kv + M_c > max_seq_len_) {
            throw std::runtime_error("Qwen4ExpEngine::forward_photon_middle: compact KV exceeds max_seq_len (" +
                                     std::to_string(start_kv + M_c) + " > " + std::to_string(max_seq_len_) + ")");
        }

        // Stage 1: Exact 1x embed + L0 -> L1.PLE -> L1 -> L2 + RMS-preserving C->1 stream pool
        for (int sub_off = 0; sub_off < win_fine; sub_off += sub_cap) {
            const int sub_m = std::min(sub_cap, win_fine - sub_off);
            const int64_t* sub_toks = h_tokens + win_off + sub_off;
            const int hist_past_len = static_cast<int>(history_ids_.size());
            for (int m = 0; m < sub_m; ++m) history_ids_.push_back(sub_toks[m]);

            struct PleJoinGuard {
                Qwen4ExpEngine* eng;
                ~PleJoinGuard() { eng->join_ple_gather(); }
            } ple_guard{this};
            begin_ple_gather_async(hist_past_len, sub_m);

            std::vector<int32_t> tok32(static_cast<size_t>(sub_m));
            for (int m = 0; m < sub_m; ++m) tok32[m] = static_cast<int32_t>(sub_toks[m]);
            HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, tok32.data(), size_t(sub_m) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream_));
            ggml_q::launch_ggml_embed_lookup(w_embd_.type, w_embd_.ptr, d_tok_ids_, d_mixed_, sub_m, H, stream_);
            launch_expand_streams_f32(d_mixed_, d_streams_, sub_m, H, cfg_.hc_mult, stream_);

            const float* pend_y = nullptr;
            const float* pend_post = nullptr;
            float* cur_post = d_post_a_;
            float* alt_post = d_post_b_;
            for (int l = 0; l < split_layer; ++l) {
                if (l == cfg_.ple_layer_idx) {
                    if (pend_y != nullptr) {
                        launch_hc_apply_only(d_streams_, pend_y, pend_post, sub_m, H, cfg_.hc_mult, stream_);
                        pend_y = nullptr;
                        pend_post = nullptr;
                    }
                    double tp = now_ms();
                    run_ple_layer(sub_toks, hist_past_len, sub_m, /*save_spec_hist=*/false);
                    t_ple += now_ms() - tp;
                }
                run_layer_multi(l, sub_m, start_kv, /*coarse_c=*/1.0f,
                                pend_y, pend_post, cur_post, alt_post, /*save_spec_hist=*/false,
                                t_hc, t_gdn, t_qsa, t_router_sh, t_moe, prof);
            }
            if (pend_y != nullptr) {
                launch_hc_apply_only(d_streams_, pend_y, pend_post, sub_m, H, cfg_.hc_mult, stream_);
            }
            const int sub_c = sub_m / C;
            launch_photon_rms_pool_streams_f32_to_bf16(
                d_streams_, d_photon_coarse_ + size_t(sub_off / C) * size_t(F),
                sub_c, C, H, cfg_.hc_mult, cfg_.rms_norm_eps, stream_);
        }

        // Stage 2: Unpack M_c coarse streams -> run L3..L47 at 1/C tokens with GDN jump gates & QSA +log(C) bias!
        launch_photon_bf16_to_f32(d_photon_coarse_, d_streams_, size_t(M_c) * size_t(F), stream_);
        launch_photon_fill_f32(d_kv_logit_bias_ + start_kv, log_c, M_c, stream_);

        const float* pend_y = nullptr;
        const float* pend_post = nullptr;
        float* cur_post = d_post_a_;
        float* alt_post = d_post_b_;
        for (int l = split_layer; l < cfg_.num_layers; ++l) {
            if ((l & 3) == 0) check_cancelled();
            run_layer_multi(l, M_c, start_kv, static_cast<float>(C),
                            pend_y, pend_post, cur_post, alt_post, /*save_spec_hist=*/false,
                            t_hc, t_gdn, t_qsa, t_router_sh, t_moe, prof);
        }
        cur_pos_ += M_c;
        win_off += win_fine;
    }

    if (prof) {
        std::printf("\n[PHOTON M_fine=%d -> M_c=%d C=%d kv_pos=%d] PLE=%.2fms HC=%.2fms GDN=%.2fms QSA=%.2fms Router+Sh=%.2fms MoE=%.2fms Total=%.2fms\n",
                    num_tokens, num_tokens / C, C, cur_pos_, t_ple, t_hc, t_gdn, t_qsa, t_router_sh, t_moe,
                    t_ple + t_hc + t_gdn + t_qsa + t_router_sh + t_moe);
    }
}

namespace {

// Stage-3 Question-Probed Sparse Exact Span Refresh for Training-Free Post-L2 PHOTON:
// Scores 64-token spans in the compressed middle [mid_begin .. mid_end) against the query
// at the end of `tail` using IDF-weighted unigram + bigram overlap (<1 ms on CPU for 128K),
// returning up to `max_tokens` exact tokens to refresh at 1x resolution right before `tail`.
std::vector<int64_t> select_photon_refresh_tokens(
    const int64_t* tokens,
    int num_tokens,
    int mid_begin,
    int mid_end,
    int max_spans,
    int max_tokens = 320)
{
    if (max_spans <= 0 || mid_end <= mid_begin + 64 || mid_end >= num_tokens) return {};

    constexpr int64_t kSpecialStart = 248000;
    const int tail_len = num_tokens - mid_end;
    const int q_begin = num_tokens - std::min(tail_len, 160);

    std::unordered_set<int64_t> q_unigrams;
    std::unordered_set<uint64_t> q_bigrams;
    int64_t prev_tok = -1;
    for (int i = q_begin; i < num_tokens; ++i) {
        const int64_t tok = tokens[i];
        if (tok < 0 || tok >= kSpecialStart) {
            prev_tok = -1;
            continue;
        }
        q_unigrams.insert(tok);
        if (prev_tok >= 0) {
            q_bigrams.insert((uint64_t(uint32_t(prev_tok)) << 32) | uint32_t(tok));
        }
        prev_tok = tok;
    }
    if (q_unigrams.empty()) return {};

    constexpr int kSpanSize = 64;
    const int mid_len = mid_end - mid_begin;
    const int num_spans = (mid_len + kSpanSize - 1) / kSpanSize;

    std::unordered_map<int64_t, uint32_t> df;
    df.reserve(q_unigrams.size() * 2);

    std::vector<std::vector<int64_t>> span_uni(static_cast<size_t>(num_spans));
    std::vector<std::vector<uint64_t>> span_bi(static_cast<size_t>(num_spans));
    std::unordered_set<int64_t> seen_u;
    std::unordered_set<uint64_t> seen_b;

    for (int s = 0; s < num_spans; ++s) {
        const int sb = mid_begin + s * kSpanSize;
        const int se = std::min(mid_end, sb + kSpanSize);
        seen_u.clear();
        seen_b.clear();
        int64_t prev = -1;
        for (int i = sb; i < se; ++i) {
            const int64_t tok = tokens[i];
            if (tok < 0 || tok >= kSpecialStart) {
                prev = -1;
                continue;
            }
            if (q_unigrams.count(tok) && seen_u.insert(tok).second) {
                span_uni[s].push_back(tok);
                df[tok] += 1;
            }
            if (prev >= 0) {
                const uint64_t bg = (uint64_t(uint32_t(prev)) << 32) | uint32_t(tok);
                if (q_bigrams.count(bg) && seen_b.insert(bg).second) {
                    span_bi[s].push_back(bg);
                }
            }
            prev = tok;
        }
    }

    auto idf_of = [&](int64_t tok) -> float {
        auto it = df.find(tok);
        if (it == df.end() || it->second == 0 || int(it->second) >= num_spans) return 0.0f;
        return std::log((float(num_spans) + 1.0f) / (float(it->second) + 1.0f));
    };

    std::vector<std::pair<float, int>> scored;
    scored.reserve(static_cast<size_t>(num_spans));
    for (int s = 0; s < num_spans; ++s) {
        if (span_uni[s].empty()) continue;
        float sc = 0.0f;
        for (int64_t tok : span_uni[s]) sc += idf_of(tok);
        for (uint64_t bg : span_bi[s]) {
            const int64_t a = int64_t(uint32_t(bg >> 32));
            const int64_t b = int64_t(uint32_t(bg & 0xFFFFFFFFu));
            sc += 2.0f * (idf_of(a) + idf_of(b));
        }
        if (sc > 1.5f) scored.emplace_back(sc, s);
    }
    if (scored.empty()) return {};

    const int take = std::min(max_spans, static_cast<int>(scored.size()));
    std::partial_sort(scored.begin(), scored.begin() + take, scored.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });

    std::vector<std::pair<int, int>> intervals;
    intervals.reserve(static_cast<size_t>(take));
    for (int i = 0; i < take; ++i) {
        const int s = scored[i].second;
        const int sb = mid_begin + s * kSpanSize;
        const int se = std::min(mid_end, sb + kSpanSize);
        const int eb = std::max(mid_begin, sb - 16);
        const int ee = std::min(mid_end, se + 16);
        intervals.emplace_back(eb, ee);
    }
    std::sort(intervals.begin(), intervals.end());

    std::vector<int64_t> out;
    out.reserve(static_cast<size_t>(max_tokens));
    int cur_b = intervals[0].first;
    int cur_e = intervals[0].second;
    auto flush_iv = [&](int b, int e) {
        for (int i = b; i < e && static_cast<int>(out.size()) < max_tokens; ++i) {
            out.push_back(tokens[i]);
        }
    };
    for (size_t i = 1; i < intervals.size(); ++i) {
        if (intervals[i].first <= cur_e) {
            cur_e = std::max(cur_e, intervals[i].second);
        } else {
            flush_iv(cur_b, cur_e);
            cur_b = intervals[i].first;
            cur_e = intervals[i].second;
        }
    }
    flush_iv(cur_b, cur_e);
    return out;
}

} // namespace

int32_t Qwen4ExpEngine::prefill(const int64_t* h_tokens, int num_tokens, float* h_logits_out) {
    if (num_tokens <= 0) return 0;
    int32_t argmax = 0;

    const int C = photon_compress_;
    const int head_len = (cur_pos_ < photon_head_tokens_) ? std::min(photon_head_tokens_ - cur_pos_, num_tokens) : 0;
    const int tail_min = std::min(photon_tail_tokens_, std::max(0, num_tokens - head_len));
    const int raw_mid  = num_tokens - head_len - tail_min;
    const int mid_len  = (raw_mid / C) * C;
    const int tail_len = num_tokens - head_len - mid_len;

    if (enable_photon_ && vis_rows_.empty() && num_tokens >= photon_min_tokens_ && mid_len >= C * 16 && tail_len >= 1) {
        for (int off = 0; off < head_len; off += max_chunk_) {
            const int m = std::min(max_chunk_, head_len - off);
            forward_chunk(h_tokens + off, m, false, nullptr, nullptr);
        }
        forward_photon_middle(h_tokens + head_len, mid_len);

        // Stage-3 Question-Probed Sparse Exact Span Refresh (<= 320 exact tokens, configurable via env)
        int refresh_spans = 4;
        if (const char* rs_env = std::getenv("NEFON_QWEN4EXP_PHOTON_REFRESH_SPANS")) {
            int v = std::atoi(rs_env);
            refresh_spans = (v <= 0) ? 0 : std::min(v, 16);
        }
        if (refresh_spans > 0) {
            auto refresh_toks = select_photon_refresh_tokens(
                h_tokens, num_tokens, head_len, head_len + mid_len, refresh_spans);
            if (!refresh_toks.empty() && cur_pos_ + int(refresh_toks.size()) + tail_len < max_seq_len_) {
                const size_t saved_hist = history_ids_.size();
                forward_chunk(refresh_toks.data(), static_cast<int>(refresh_toks.size()), false, nullptr, nullptr);
                history_ids_.resize(saved_hist);
            }
        }

        const int64_t* tail_ptr = h_tokens + head_len + mid_len;
        for (int off = 0; off < tail_len; off += max_chunk_) {
            const int m = std::min(max_chunk_, tail_len - off);
            const bool is_last = (off + m == tail_len);
            forward_chunk(tail_ptr + off, m, is_last, is_last ? h_logits_out : nullptr, is_last ? &argmax : nullptr);
        }
        return argmax;
    }

    for (int off = 0; off < num_tokens; off += max_chunk_) {
        const int m = std::min(max_chunk_, num_tokens - off);
        const bool is_last = (off + m == num_tokens);
        forward_chunk(h_tokens + off, m, is_last, is_last ? h_logits_out : nullptr, is_last ? &argmax : nullptr);
    }
    return argmax;
}

void Qwen4ExpEngine::prefill_no_logits(const int64_t* h_tokens, int num_tokens) {
    if (num_tokens <= 0) return;
    const int C = photon_compress_;
    const int head_len = (cur_pos_ < photon_head_tokens_) ? std::min(photon_head_tokens_ - cur_pos_, num_tokens) : 0;
    const int tail_min = std::min(photon_tail_tokens_, std::max(0, num_tokens - head_len));
    const int raw_mid  = num_tokens - head_len - tail_min;
    const int mid_len  = (raw_mid / C) * C;
    const int tail_len = num_tokens - head_len - mid_len;

    if (enable_photon_ && vis_rows_.empty() && num_tokens >= photon_min_tokens_ && mid_len >= C * 16) {
        for (int off = 0; off < head_len; off += max_chunk_) {
            const int m = std::min(max_chunk_, head_len - off);
            forward_chunk(h_tokens + off, m, false, nullptr, nullptr);
        }
        forward_photon_middle(h_tokens + head_len, mid_len);
        const int64_t* tail_ptr = h_tokens + head_len + mid_len;
        for (int off = 0; off < tail_len; off += max_chunk_) {
            const int m = std::min(max_chunk_, tail_len - off);
            forward_chunk(tail_ptr + off, m, false, nullptr, nullptr);
        }
        return;
    }

    for (int off = 0; off < num_tokens; off += max_chunk_) {
        const int m = std::min(max_chunk_, num_tokens - off);
        forward_chunk(h_tokens + off, m, false, nullptr, nullptr);
    }
}

void Qwen4ExpEngine::clear_prefix_cache() {
    prefix_ring_.clear();
    prefix_ram_used_ = 0;
}

Qwen4ExpPrefixCacheStats Qwen4ExpEngine::prefix_cache_stats() const {
    Qwen4ExpPrefixCacheStats s;
    s.enabled    = (prefix_max_slots_ > 0);
    s.live_slots = static_cast<int>(prefix_ring_.size());
    s.max_slots  = prefix_max_slots_;
    s.hits       = prefix_hits_;
    s.saves      = prefix_saves_;
    s.ram_bytes  = prefix_ram_used_;
    return s;
}

bool Qwen4ExpEngine::save_prefix_snapshot() {
    if (!initialized_ || prefix_max_slots_ <= 0 || cur_pos_ < 64 || history_ids_.empty()) {
        return false;
    }
    // Deduplicate if an identical prefix is already cached
    for (auto& snap : prefix_ring_) {
        if (snap.tokens.size() == history_ids_.size() &&
            std::equal(snap.tokens.begin(), snap.tokens.end(), history_ids_.begin())) {
            snap.last_use = ++prefix_clock_;
            return true;
        }
    }

    const int nq  = cfg_.num_qsa_layers;
    const int H_KV = cfg_.qsa_num_kv_heads;
    const int n_blocks = std::min(max_blocks_, (cur_pos_ + cfg_.idx_compress - 1) / cfg_.idx_compress);
    const size_t k_per_lay  = size_t(cur_pos_) * size_t(H_KV) * k_bytes_per_head_;
    const size_t v_per_lay  = size_t(cur_pos_) * size_t(H_KV) * v_bytes_per_head_;
    const size_t sc_per_lay = size_t(cur_pos_) * size_t(H_KV) * sc_halfs_per_head_;
    const size_t ip_per_lay = size_t(n_blocks) * size_t(cfg_.idx_head_dim);
    const size_t bias_elems = d_kv_logit_bias_ ? size_t(cur_pos_) : 0;

    const size_t snap_bytes =
        gdn_state_elems_ * sizeof(float) +
        gdn_conv_elems_  * sizeof(float) +
        ple_conv_elems_  * sizeof(float) +
        idx_raw_elems_   * sizeof(__half) +
        size_t(nq) * ((k_per_lay + v_per_lay) * sizeof(int8_t) +
                      2 * sc_per_lay * sizeof(__half) +
                      ip_per_lay     * sizeof(__half)) +
        bias_elems * sizeof(float) +
        history_ids_.size() * sizeof(int64_t);
    if (snap_bytes > prefix_max_ram_bytes_) return false;

    // Evict LRU entries until both slot count and host RAM budget fit
    while (!prefix_ring_.empty() &&
           (static_cast<int>(prefix_ring_.size()) >= prefix_max_slots_ ||
            prefix_ram_used_ + snap_bytes > prefix_max_ram_bytes_)) {
        auto victim = std::min_element(prefix_ring_.begin(), prefix_ring_.end(),
            [](const PrefixSnapshot& a, const PrefixSnapshot& b) { return a.last_use < b.last_use; });
        prefix_ram_used_ -= victim->bytes;
        prefix_ring_.erase(victim);
    }

    PrefixSnapshot snap;
    snap.tokens = history_ids_;
    snap.kv_pos = cur_pos_;
    snap.n_blocks = n_blocks;
    snap.last_use = ++prefix_clock_;
    snap.bytes = snap_bytes;
    snap.gdn_state.resize(gdn_state_elems_);
    snap.gdn_conv_state.resize(gdn_conv_elems_);
    snap.ple_conv_state.resize(ple_conv_elems_);
    snap.idx_raw.resize(idx_raw_elems_);
    snap.qsa_k.resize(size_t(nq) * k_per_lay);
    snap.qsa_v.resize(size_t(nq) * v_per_lay);
    snap.qsa_ks.resize(size_t(nq) * sc_per_lay);
    snap.qsa_vs.resize(size_t(nq) * sc_per_lay);
    snap.qsa_idx_pool.resize(size_t(nq) * ip_per_lay);
    if (bias_elems > 0) snap.kv_logit_bias.resize(bias_elems);

    HF_CUDA_CHECK(cudaMemcpyAsync(snap.gdn_state.data(), d_gdn_state_,
                                  gdn_state_elems_ * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(snap.gdn_conv_state.data(), d_gdn_conv_state_,
                                  gdn_conv_elems_ * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(snap.ple_conv_state.data(), d_ple_conv_state_,
                                  ple_conv_elems_ * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(snap.idx_raw.data(), d_idx_raw_,
                                  idx_raw_elems_ * sizeof(__half), cudaMemcpyDeviceToHost, stream_));
    if (bias_elems > 0) {
        HF_CUDA_CHECK(cudaMemcpyAsync(snap.kv_logit_bias.data(), d_kv_logit_bias_,
                                      bias_elems * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }

    const size_t k_stride  = size_t(max_seq_len_) * size_t(H_KV) * k_bytes_per_head_;
    const size_t v_stride  = size_t(max_seq_len_) * size_t(H_KV) * v_bytes_per_head_;
    const size_t sc_stride = size_t(max_seq_len_) * size_t(H_KV) * sc_halfs_per_head_;
    const size_t ip_stride = size_t(max_blocks_)  * size_t(cfg_.idx_head_dim);
    for (int qo = 0; qo < nq; ++qo) {
        HF_CUDA_CHECK(cudaMemcpyAsync(snap.qsa_k.data() + size_t(qo) * k_per_lay,
                                      d_k_cache_ + size_t(qo) * k_stride,
                                      k_per_lay * sizeof(int8_t), cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(snap.qsa_v.data() + size_t(qo) * v_per_lay,
                                      d_v_cache_ + size_t(qo) * v_stride,
                                      v_per_lay * sizeof(int8_t), cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(snap.qsa_ks.data() + size_t(qo) * sc_per_lay,
                                      d_k_scales_ + size_t(qo) * sc_stride,
                                      sc_per_lay * sizeof(__half), cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(snap.qsa_vs.data() + size_t(qo) * sc_per_lay,
                                      d_v_scales_ + size_t(qo) * sc_stride,
                                      sc_per_lay * sizeof(__half), cudaMemcpyDeviceToHost, stream_));
        if (ip_per_lay > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(snap.qsa_idx_pool.data() + size_t(qo) * ip_per_lay,
                                          d_idx_pool_ + size_t(qo) * ip_stride,
                                          ip_per_lay * sizeof(__half), cudaMemcpyDeviceToHost, stream_));
        }
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));

    prefix_ram_used_ += snap.bytes;
    ++prefix_saves_;
    prefix_ring_.push_back(std::move(snap));
    return true;
}

size_t Qwen4ExpEngine::restore_longest_prefix(const int64_t* prompt_ids, size_t prompt_len) {
    if (!initialized_ || !prompt_ids || prompt_len < 2 || prefix_ring_.empty()) return 0;

    int best_idx = -1;
    size_t best_len = 0;
    for (int i = 0; i < static_cast<int>(prefix_ring_.size()); ++i) {
        const auto& snap = prefix_ring_[i];
        const size_t slen = snap.tokens.size();
        if (slen > best_len && slen < prompt_len &&
            std::equal(snap.tokens.begin(), snap.tokens.end(), prompt_ids)) {
            best_len = slen;
            best_idx = i;
        }
    }
    if (best_idx < 0) return 0;

    auto& snap = prefix_ring_[best_idx];
    snap.last_use = ++prefix_clock_;

    const int nq  = cfg_.num_qsa_layers;
    const int H_KV = cfg_.qsa_num_kv_heads;
    const int kv_len = (snap.kv_pos > 0) ? snap.kv_pos : static_cast<int>(best_len);
    const size_t k_per_lay  = size_t(kv_len) * size_t(H_KV) * k_bytes_per_head_;
    const size_t v_per_lay  = size_t(kv_len) * size_t(H_KV) * v_bytes_per_head_;
    const size_t sc_per_lay = size_t(kv_len) * size_t(H_KV) * sc_halfs_per_head_;
    const size_t ip_per_lay = size_t(snap.n_blocks) * size_t(cfg_.idx_head_dim);
    const size_t k_stride   = size_t(max_seq_len_) * size_t(H_KV) * k_bytes_per_head_;
    const size_t v_stride   = size_t(max_seq_len_) * size_t(H_KV) * v_bytes_per_head_;
    const size_t sc_stride  = size_t(max_seq_len_) * size_t(H_KV) * sc_halfs_per_head_;
    const size_t ip_stride  = size_t(max_blocks_)  * size_t(cfg_.idx_head_dim);

    HF_CUDA_CHECK(cudaMemcpyAsync(d_gdn_state_, snap.gdn_state.data(),
                                  gdn_state_elems_ * sizeof(float), cudaMemcpyHostToDevice, stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_gdn_conv_state_, snap.gdn_conv_state.data(),
                                  gdn_conv_elems_ * sizeof(float), cudaMemcpyHostToDevice, stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_state_, snap.ple_conv_state.data(),
                                  ple_conv_elems_ * sizeof(float), cudaMemcpyHostToDevice, stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_idx_raw_, snap.idx_raw.data(),
                                  idx_raw_elems_ * sizeof(__half), cudaMemcpyHostToDevice, stream_));
    if (d_kv_logit_bias_) {
        if (snap.kv_logit_bias.size() == size_t(kv_len)) {
            HF_CUDA_CHECK(cudaMemcpyAsync(d_kv_logit_bias_, snap.kv_logit_bias.data(),
                                          size_t(kv_len) * sizeof(float), cudaMemcpyHostToDevice, stream_));
        } else {
            launch_photon_fill_f32(d_kv_logit_bias_, 0.0f, kv_len, stream_);
        }
    }

    for (int qo = 0; qo < nq; ++qo) {
        HF_CUDA_CHECK(cudaMemcpyAsync(d_k_cache_ + size_t(qo) * k_stride,
                                      snap.qsa_k.data() + size_t(qo) * k_per_lay,
                                      k_per_lay * sizeof(int8_t), cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_v_cache_ + size_t(qo) * v_stride,
                                      snap.qsa_v.data() + size_t(qo) * v_per_lay,
                                      v_per_lay * sizeof(int8_t), cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_k_scales_ + size_t(qo) * sc_stride,
                                      snap.qsa_ks.data() + size_t(qo) * sc_per_lay,
                                      sc_per_lay * sizeof(__half), cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_v_scales_ + size_t(qo) * sc_stride,
                                      snap.qsa_vs.data() + size_t(qo) * sc_per_lay,
                                      sc_per_lay * sizeof(__half), cudaMemcpyHostToDevice, stream_));
        if (ip_per_lay > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(d_idx_pool_ + size_t(qo) * ip_stride,
                                          snap.qsa_idx_pool.data() + size_t(qo) * ip_per_lay,
                                          ip_per_lay * sizeof(__half), cudaMemcpyHostToDevice, stream_));
        }
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));

    history_ids_ = snap.tokens;
    cur_pos_ = kv_len;
    ++prefix_hits_;
    return best_len;
}

namespace {
struct DiskPrefixHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t num_layers;
    uint32_t hidden_size;
    uint32_t vocab_size;
    uint32_t num_qsa;
    uint32_t num_gdn;
    uint32_t qsa_kv_heads;
    uint32_t qsa_head_dim;
    uint32_t use_k4v4;
    uint32_t photon_enabled;
    uint32_t photon_compress;
    uint32_t num_snaps;
};
constexpr uint64_t kDiskPrefixMagic = 0x3153534553583451ULL; // "Q4XSESS1"
} // namespace

bool Qwen4ExpEngine::save_prefix_ring_disk(const std::string& path) const {
    if (!initialized_ || path.empty() || prefix_ring_.empty()) return false;
    try {
        std::filesystem::path p(path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        const std::string tmp_path = path + ".tmp";
        std::ofstream os(tmp_path, std::ios::binary | std::ios::trunc);
        if (!os) return false;

        // Persist up to the 4 most-recently-used snapshots (<= 512 MiB total) so shutdown flush stays fast!
        std::vector<size_t> order(prefix_ring_.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return prefix_ring_[a].last_use > prefix_ring_[b].last_use;
        });
        std::vector<size_t> keep;
        size_t total_disk = 0;
        for (size_t idx : order) {
            if (keep.size() >= 4) break;
            if (!keep.empty() && total_disk + prefix_ring_[idx].bytes > (512ULL << 20)) continue;
            keep.push_back(idx);
            total_disk += prefix_ring_[idx].bytes;
        }
        if (keep.empty()) return false;

        DiskPrefixHeader hdr{};
        hdr.magic           = kDiskPrefixMagic;
        hdr.version         = 1;
        hdr.num_layers      = uint32_t(cfg_.num_layers);
        hdr.hidden_size     = uint32_t(cfg_.hidden_size);
        hdr.vocab_size      = uint32_t(cfg_.vocab_size);
        hdr.num_qsa         = uint32_t(cfg_.num_qsa_layers);
        hdr.num_gdn         = uint32_t(cfg_.num_gdn_layers);
        hdr.qsa_kv_heads    = uint32_t(cfg_.qsa_num_kv_heads);
        hdr.qsa_head_dim    = uint32_t(cfg_.qsa_head_dim);
        hdr.use_k4v4        = uint32_t(kv_mode_);
        hdr.photon_enabled  = enable_photon_ ? 1u : 0u;
        hdr.photon_compress = uint32_t(photon_compress_);
        hdr.num_snaps       = uint32_t(keep.size());
        os.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

        auto write_vec = [&](const auto& v) {
            uint64_t n = v.size();
            os.write(reinterpret_cast<const char*>(&n), sizeof(n));
            if (n > 0) os.write(reinterpret_cast<const char*>(v.data()), std::streamsize(n * sizeof(v[0])));
        };
        for (size_t idx : keep) {
            const auto& s = prefix_ring_[idx];
            uint64_t meta[4] = { uint64_t(s.kv_pos), uint64_t(s.n_blocks), s.last_use, uint64_t(s.bytes) };
            os.write(reinterpret_cast<const char*>(meta), sizeof(meta));
            write_vec(s.tokens);
            write_vec(s.gdn_state);
            write_vec(s.gdn_conv_state);
            write_vec(s.ple_conv_state);
            write_vec(s.idx_raw);
            write_vec(s.qsa_k);
            write_vec(s.qsa_v);
            write_vec(s.qsa_ks);
            write_vec(s.qsa_vs);
            write_vec(s.qsa_idx_pool);
            write_vec(s.kv_logit_bias);
        }
        os.flush();
        if (!os.good()) return false;
        os.close();
        std::error_code ec;
        std::filesystem::rename(tmp_path, path, ec);
        return !ec;
    } catch (...) {
        return false;
    }
}

size_t Qwen4ExpEngine::load_prefix_ring_disk(const std::string& path) {
    if (!initialized_ || path.empty() || prefix_max_slots_ <= 0) return 0;
    try {
        std::ifstream is(path, std::ios::binary);
        if (!is) return 0;
        DiskPrefixHeader hdr{};
        is.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!is || hdr.magic != kDiskPrefixMagic || hdr.version != 1 ||
            hdr.num_layers != uint32_t(cfg_.num_layers) ||
            hdr.hidden_size != uint32_t(cfg_.hidden_size) ||
            hdr.vocab_size != uint32_t(cfg_.vocab_size) ||
            hdr.num_qsa != uint32_t(cfg_.num_qsa_layers) ||
            hdr.num_gdn != uint32_t(cfg_.num_gdn_layers) ||
            hdr.qsa_kv_heads != uint32_t(cfg_.qsa_num_kv_heads) ||
            hdr.qsa_head_dim != uint32_t(cfg_.qsa_head_dim) ||
            hdr.use_k4v4 != uint32_t(kv_mode_) ||
            hdr.photon_enabled != (enable_photon_ ? 1u : 0u) ||
            (enable_photon_ && hdr.photon_compress != uint32_t(photon_compress_))) {
            return 0;
        }

        auto read_vec = [&](auto& v) -> bool {
            uint64_t n = 0;
            is.read(reinterpret_cast<char*>(&n), sizeof(n));
            if (!is || n > (512ULL << 20)) return false;
            v.resize(size_t(n));
            if (n > 0) is.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * sizeof(v[0])));
            return bool(is);
        };

        size_t loaded = 0;
        const uint32_t count = std::min<uint32_t>(hdr.num_snaps, uint32_t(prefix_max_slots_));
        for (uint32_t i = 0; i < count; ++i) {
            uint64_t meta[4] = {};
            is.read(reinterpret_cast<char*>(meta), sizeof(meta));
            if (!is) break;
            PrefixSnapshot s;
            s.kv_pos   = int(meta[0]);
            s.n_blocks = int(meta[1]);
            s.last_use = ++prefix_clock_;
            s.bytes    = size_t(meta[3]);
            if (!read_vec(s.tokens) || !read_vec(s.gdn_state) || !read_vec(s.gdn_conv_state) ||
                !read_vec(s.ple_conv_state) || !read_vec(s.idx_raw) || !read_vec(s.qsa_k) ||
                !read_vec(s.qsa_v) || !read_vec(s.qsa_ks) || !read_vec(s.qsa_vs) ||
                !read_vec(s.qsa_idx_pool) || !read_vec(s.kv_logit_bias)) {
                break;
            }
            if (s.kv_pos <= 0 || s.kv_pos > max_seq_len_ ||
                s.n_blocks < 0 || s.n_blocks > max_blocks_ ||
                s.tokens.empty() ||
                s.gdn_state.size() != gdn_state_elems_ ||
                s.gdn_conv_state.size() != gdn_conv_elems_ ||
                s.ple_conv_state.size() != ple_conv_elems_ ||
                s.idx_raw.size() != idx_raw_elems_) {
                continue;
            }
            const size_t nq     = size_t(cfg_.num_qsa_layers);
            const size_t h_kv   = size_t(cfg_.qsa_num_kv_heads);
            const size_t exp_k  = nq * size_t(s.kv_pos) * h_kv * k_bytes_per_head_;
            const size_t exp_v  = nq * size_t(s.kv_pos) * h_kv * v_bytes_per_head_;
            const size_t exp_sc = nq * size_t(s.kv_pos) * h_kv * sc_halfs_per_head_;
            const size_t exp_ip = nq * size_t(s.n_blocks) * size_t(cfg_.idx_head_dim);
            if (s.qsa_k.size() != exp_k ||
                s.qsa_v.size() != exp_v ||
                s.qsa_ks.size() != exp_sc ||
                s.qsa_vs.size() != exp_sc ||
                s.qsa_idx_pool.size() != exp_ip ||
                (!s.kv_logit_bias.empty() && s.kv_logit_bias.size() != size_t(s.kv_pos))) {
                continue;
            }
            if (prefix_ram_used_ + s.bytes > prefix_max_ram_bytes_) continue;
            prefix_ram_used_ += s.bytes;
            prefix_ring_.push_back(std::move(s));
            ++loaded;
        }
        if (loaded > 0) {
            std::printf("[Qwen4ExpEngine] Restored %zu prefix snapshot(s) (%.1f MiB) from %s\n",
                        loaded, double(prefix_ram_used_) / (1024.0 * 1024.0), path.c_str());
        }
        return loaded;
    } catch (...) {
        return 0;
    }
}

int32_t Qwen4ExpEngine::decode_step(int64_t token_id, float* h_logits_out) {
    int32_t argmax = 0;
    forward_chunk(&token_id, 1, true, h_logits_out, &argmax);
    return argmax;
}

void Qwen4ExpEngine::decode_batch(
    const int* slot_ids, const int64_t* token_ids, int B,
    float* h_logits_batch, int32_t* h_argmax_batch)
{
    if (B <= 0) return;
    if (B == 1) {
        set_active_slot(slot_ids[0]);
        const int32_t am = decode_step(token_ids[0], h_logits_batch);
        if (h_argmax_batch) h_argmax_batch[0] = am;
        return;
    }
    if (B > max_batch_slots_ || B > MAX_SPEC_M) {
        throw std::runtime_error("Qwen4ExpEngine::decode_batch: B exceeds max_batch_slots");
    }

    // Sync active_slot_ back into slot tables so all slots live uniformly in slot_cur_pos_/slot_history_ids_
    slot_cur_pos_[active_slot_] = cur_pos_;
    slot_history_ids_[active_slot_] = std::move(history_ids_);

    int past_pos[8] = {};
    int hist_pos[8] = {};
    int32_t tok32[8] = {};
    for (int b = 0; b < B; ++b) {
        const int s = slot_ids[b];
        past_pos[b] = slot_cur_pos_[s];
        if (past_pos[b] + 1 > max_seq_len_) {
            history_ids_ = std::move(slot_history_ids_[active_slot_]);
            throw std::runtime_error("Qwen4ExpEngine::decode_batch: slot exceeds max_seq_len");
        }
        hist_pos[b] = static_cast<int>(slot_history_ids_[s].size());
        slot_history_ids_[s].push_back(token_ids[b]);
        tok32[b] = static_cast<int32_t>(token_ids[b]);
        if (d_kv_logit_bias_base_) {
            launch_photon_fill_f32(d_kv_logit_bias_base_ + size_t(s) * size_t(max_seq_len_) + past_pos[b],
                                   0.0f, 1, stream_);
        }
    }

    const int H  = cfg_.hidden_size;
    const int F  = cfg_.hc_flat_dim();
    const int FF = cfg_.shared_intermediate;

    // 1. Batched token embeddings -> 4 FP32 streams [B, F]
    HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, tok32, size_t(B) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream_));
    ggml_q::launch_ggml_embed_lookup(w_embd_.type, w_embd_.ptr, d_tok_ids_, d_mixed_, B, H, stream_);
    launch_expand_streams_f32(d_mixed_, d_streams_, B, H, cfg_.hc_mult, stream_);

    const float* pend_y = nullptr;
    const float* pend_post = nullptr;
    float* cur_post = d_post_a_;
    float* alt_post = d_post_b_;

    // 2. 48 Transformer Layers: dense projections & MoE batched across ALL B tokens!
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];

        if (l == cfg_.ple_layer_idx) {
            if (pend_y != nullptr) {
                launch_hc_apply_only(d_streams_, pend_y, pend_post, B, H, cfg_.hc_mult, stream_);
                pend_y = nullptr;
                pend_post = nullptr;
            }
            if (ple_table_mmap_ && cfg_.ple_multipliers.size() >= size_t(cfg_.ple_ngram_size)) {
                const int NGRAM = cfg_.ple_ngram_size;
                const int HPN   = cfg_.ple_heads_per_ngram;
                const int HD    = cfg_.ple_head_dim;
                const int64_t EOS = cfg_.ple_eos_id;
                float* dst_base = h_ple_emb_pinned_ ? h_ple_emb_pinned_ : h_ple_emb_.data();
                int64_t* c_keys = ple_cache_keys_.data();
                float*   c_vals = ple_cache_vals_.data();
                constexpr uint32_t MASK = uint32_t(PLE_CACHE_SLOTS - 1);
                for (int b = 0; b < B; ++b) {
                    const auto& hvec = slot_history_ids_[slot_ids[b]];
                    const int p = hist_pos[b];
                    int prev_eos = -1;
                    const int scan_lo = std::max(0, p - (NGRAM - 1));
                    for (int q = p - 1; q >= scan_lo; --q) {
                        if (hvec[q] == EOS) { prev_eos = q; break; }
                    }
                    const int seg_start = prev_eos + 1;
                    uint64_t mixed = static_cast<uint64_t>(hvec[p]) * static_cast<uint64_t>(cfg_.ple_multipliers[0]);
                    float* dst_row = dst_base + size_t(b) * size_t(H);
                    for (int s = 1; s < NGRAM; ++s) {
                        const int64_t src_tok = (p - s >= seg_start && p - s >= 0) ? hvec[p - s] : EOS;
                        mixed ^= static_cast<uint64_t>(src_tok) * static_cast<uint64_t>(cfg_.ple_multipliers[s]);
                        const int lo = (s - 1) * HPN;
                        for (int h = lo; h < lo + HPN; ++h) {
                            int64_t mod = static_cast<int64_t>(mixed) % cfg_.ple_head_vocab_sizes[h];
                            if (mod < 0) mod += cfg_.ple_head_vocab_sizes[h];
                            const int64_t row_id = mod + cfg_.ple_head_offsets[h];
                            float* dst_h = dst_row + h * HD;
                            const uint32_t slot = static_cast<uint32_t>((uint64_t(row_id) * 0x9e3779b97f4a7c15ULL) >> 53) & MASK;
                            if (c_keys[slot] == row_id) {
                                std::memcpy(dst_h, c_vals + size_t(slot) * size_t(HD), size_t(HD) * sizeof(float));
                            } else {
                                const uint8_t* src_ptr = ple_table_mmap_ + size_t(row_id) * ple_row_bytes_;
                                ggml_q::dequant_row_cpu(ple_table_type_, src_ptr, dst_h, HD);
                                c_keys[slot] = row_id;
                                std::memcpy(c_vals + size_t(slot) * size_t(HD), dst_h, size_t(HD) * sizeof(float));
                            }
                        }
                    }
                }
                HF_CUDA_CHECK(cudaMemcpyAsync(d_mixed_, dst_base, size_t(B) * size_t(H) * sizeof(float),
                                              cudaMemcpyHostToDevice, stream_));
                ggml_q::launch_ggml_linear(w_ple_key_.type, w_ple_key_.ptr, d_mixed_, d_buf_a_,
                                           B, F, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                ggml_q::launch_ggml_linear(w_ple_val_.type, w_ple_val_.ptr, d_mixed_, d_sublayer_y_,
                                           B, H, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                launch_ple_norm_dot_gate(d_buf_a_, d_streams_, w_ple_norm_k_, w_ple_norm_q_,
                                         d_post_b_, B, H, cfg_.hc_mult, cfg_.rms_norm_eps, stream_);
                launch_ple_gate_and_conv_norm(d_post_b_, d_sublayer_y_, w_ple_norm_c_,
                                              d_buf_d_, d_normed_, B, H, cfg_.hc_mult, cfg_.rms_norm_eps, stream_);
                for (int b = 0; b < B; ++b) {
                    const int s = slot_ids[b];
                    launch_ple_dilated_conv_add(d_normed_ + size_t(b) * size_t(F),
                                                d_buf_d_ + size_t(b) * size_t(F),
                                                w_ple_conv1d_,
                                                d_ple_conv_state_base_ + size_t(s) * ple_conv_elems_,
                                                d_streams_ + size_t(b) * size_t(F),
                                                1, F, cfg_.ple_conv_dilation(), stream_);
                }
            }
        }

        // Batched Attention / GDN HC mix
        run_hc_mix(lw.hc_attn, pend_y, pend_post, d_mixed_, cur_post, B);

        if (lw.is_qsa) {
            const int qo = lw.ordinal;
            const int H_Q  = cfg_.qsa_num_q_heads;
            const int H_KV = cfg_.qsa_num_kv_heads;
            const int D    = cfg_.qsa_head_dim;
            const int q_dim  = cfg_.qsa_q_out_dim();
            const int kv_dim = cfg_.qsa_kv_out_dim();
            const int o_dim  = cfg_.qsa_o_in_dim();
            const int ik_dim = cfg_.idx_head_dim;
            const int iq_dim = cfg_.idx_q_heads * cfg_.idx_head_dim;
            const size_t k_layer_stride  = size_t(max_seq_len_) * H_KV * k_bytes_per_head_;
            const size_t v_layer_stride  = size_t(max_seq_len_) * H_KV * v_bytes_per_head_;
            const size_t sc_layer_stride = size_t(max_seq_len_) * H_KV * sc_halfs_per_head_;

            // Batched Q, K, V, idx_k projections (weights read ONCE for all B slots!)
            ggml_q::launch_ggml_linear(lw.qsa_q.type, lw.qsa_q.ptr, d_mixed_, d_buf_a_,
                                       B, q_dim, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            ggml_q::launch_ggml_linear(lw.qsa_k.type, lw.qsa_k.ptr, d_mixed_, d_kv_tmp_k_,
                                       B, kv_dim, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            ggml_q::launch_ggml_linear(lw.qsa_v.type, lw.qsa_v.ptr, d_mixed_, d_kv_tmp_v_,
                                       B, kv_dim, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            ggml_q::launch_ggml_linear(lw.idx_k_proj.type, lw.idx_k_proj.ptr, d_mixed_, d_idx_k_,
                                       B, ik_dim, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);

            bool any_sparse = false;
            for (int b = 0; b < B; ++b) {
                if (past_pos[b] + 1 > cfg_.qsa_sparse_threshold()) { any_sparse = true; break; }
            }
            if (any_sparse) {
                ggml_q::launch_ggml_linear(lw.idx_q_proj.type, lw.idx_q_proj.ptr, d_mixed_, d_idx_q_,
                                           B, iq_dim, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            }

            // Per-slot QSA norm/RoPE/KV-store/attention against each slot's private KV partition
            for (int b = 0; b < B; ++b) {
                const int s  = slot_ids[b];
                const int pl = past_pos[b];
                int8_t* k_lay  = d_k_cache_base_  + size_t(s) * k_slot_elems_  + size_t(qo) * k_layer_stride;
                int8_t* v_lay  = d_v_cache_base_  + size_t(s) * v_slot_elems_  + size_t(qo) * v_layer_stride;
                __half* ks_lay = d_k_scales_base_ + size_t(s) * sc_slot_elems_ + size_t(qo) * sc_layer_stride;
                __half* vs_lay = d_v_scales_base_ + size_t(s) * sc_slot_elems_ + size_t(qo) * sc_layer_stride;
                __half* ip_lay = d_idx_pool_base_ + size_t(s) * ip_slot_elems_ + size_t(qo) * size_t(max_blocks_) * cfg_.idx_head_dim;
                __half* ir_lay = d_idx_raw_base_  + size_t(s) * idx_raw_elems_ + size_t(qo) * 4 * cfg_.idx_head_dim;
                const float* bias_s = d_kv_logit_bias_base_ ? (d_kv_logit_bias_base_ + size_t(s) * size_t(max_seq_len_)) : nullptr;

                launch_qsa_q_norm_rope(d_buf_a_ + size_t(b) * size_t(q_dim), lw.qsa_q_norm,
                                       d_buf_b_ + size_t(b) * size_t(o_dim), d_buf_c_ + size_t(b) * size_t(o_dim),
                                       pl, 1, H_Q, D, cfg_.qsa_rope_dim, cfg_.qsa_rope_theta, cfg_.rms_norm_eps, stream_);
                launch_qsa_kv_norm_rope_quant_store(d_kv_tmp_k_ + size_t(b) * size_t(kv_dim),
                                                    d_kv_tmp_v_ + size_t(b) * size_t(kv_dim), lw.qsa_k_norm,
                                                    k_lay, v_lay, ks_lay, vs_lay,
                                                    pl, 1, max_seq_len_, H_KV, D,
                                                    cfg_.qsa_rope_dim, cfg_.qsa_rope_theta, cfg_.rms_norm_eps, stream_, kv_mode_);
                launch_qsa_idx_update_pool(d_idx_k_ + size_t(b) * size_t(ik_dim), lw.idx_k_norm, ir_lay, ip_lay,
                                           pl, 1, max_blocks_, cfg_.idx_head_dim,
                                           cfg_.qsa_rope_dim, cfg_.qsa_rope_theta, cfg_.rms_norm_eps, stream_);
                const bool need_sparse = (pl + 1 > cfg_.qsa_sparse_threshold());
                if (need_sparse) {
                    float* iq_b = d_idx_q_ + size_t(b) * size_t(iq_dim);
                    launch_qsa_idx_q_norm_rope(iq_b, lw.idx_q_norm, iq_b,
                                               pl, 1, cfg_.idx_q_heads, cfg_.idx_head_dim,
                                               cfg_.qsa_rope_dim, cfg_.qsa_rope_theta, cfg_.rms_norm_eps, stream_);
                    launch_qsa_idx_score_and_select(iq_b, ip_lay, d_idx_scores_, d_idx_topk_, d_idx_counts_,
                                                    pl, 1, max_blocks_, cfg_.idx_topk_blocks(), stream_);
                }
                // Write attention output into d_buf_a_[b * o_dim] (o_dim == q_dim/2, safe in-place after q_norm_rope!)
                launch_qsa_attention_int8(d_buf_b_ + size_t(b) * size_t(o_dim),
                                          d_buf_c_ + size_t(b) * size_t(o_dim),
                                          k_lay, v_lay, ks_lay, vs_lay,
                                          need_sparse ? d_idx_topk_ : nullptr,
                                          need_sparse ? d_idx_counts_ : nullptr,
                                          d_buf_a_ + size_t(b) * size_t(o_dim), pl, 1, H_Q, H_KV, D,
                                          cfg_.idx_topk_blocks(), cfg_.idx_compress, stream_, bias_s, kv_mode_);
            }
            ggml_q::launch_ggml_linear(lw.qsa_out.type, lw.qsa_out.ptr, d_buf_a_, d_sublayer_y_,
                                       B, H, o_dim, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        } else {
            const int go = lw.ordinal;
            const int C  = cfg_.gdn_qkv_dim();
            const int VH = cfg_.gdn_num_v_heads;
            const int KH = cfg_.gdn_num_k_heads;
            const int GD = cfg_.gdn_head_dim;
            const int v_dim = cfg_.gdn_v_dim();
            const size_t conv_off = size_t(go) * size_t(C) * size_t(cfg_.gdn_conv_state_len());
            const size_t ssm_off  = size_t(go) * size_t(VH) * size_t(GD) * size_t(GD);

            // Batched GDN projections (read ONCE for all B tokens!)
            ggml_q::launch_ggml_linear(lw.gdn_qkv.type, lw.gdn_qkv.ptr, d_mixed_, d_buf_a_,
                                       B, C, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            ggml_q::launch_ggml_linear(lw.gdn_gate.type, lw.gdn_gate.ptr, d_mixed_, d_buf_b_,
                                       B, v_dim, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            ggml_q::launch_ggml_linear(lw.gdn_alpha.type, lw.gdn_alpha.ptr, d_mixed_, d_gdn_alpha_,
                                       B, VH, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            ggml_q::launch_ggml_linear(lw.gdn_beta.type, lw.gdn_beta.ptr, d_mixed_, d_gdn_beta_,
                                       B, VH, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            launch_gdn_compute_gates(d_gdn_alpha_, d_gdn_beta_, lw.gdn_a, lw.gdn_dt_bias,
                                     d_gdn_g_, d_gdn_beta_, B, VH, stream_);

            // Per-slot conv1d + GDN state recurrence (1 token per slot)
            for (int b = 0; b < B; ++b) {
                const int s = slot_ids[b];
                float* conv_st = d_gdn_conv_state_base_ + size_t(s) * gdn_conv_elems_ + conv_off;
                float* ssm_st  = d_gdn_state_base_      + size_t(s) * gdn_state_elems_ + ssm_off;
                launch_gdn_conv1d_silu(d_buf_a_ + size_t(b) * size_t(C), lw.gdn_conv1d, conv_st, 1, C, stream_);
                launch_gdn_recurrence(d_buf_a_ + size_t(b) * size_t(C),
                                      d_gdn_g_ + size_t(b) * size_t(VH),
                                      d_gdn_beta_ + size_t(b) * size_t(VH),
                                      ssm_st, d_buf_c_ + size_t(b) * size_t(v_dim), 1, KH, VH, GD, stream_);
            }
            launch_gdn_norm_and_gate(d_buf_c_, d_buf_b_, lw.gdn_norm, B, VH, GD, cfg_.rms_norm_eps, stream_);
            ggml_q::launch_ggml_linear(lw.gdn_out.type, lw.gdn_out.ptr, d_buf_c_, d_sublayer_y_,
                                       B, H, v_dim, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        }

        pend_y = d_sublayer_y_;
        pend_post = cur_post;
        std::swap(cur_post, alt_post);

        // Batched MoE FFN (HC + Router + Shared Expert + Grouped 512-Expert MoE across ALL B tokens!)
        run_hc_mix(lw.hc_ffn, pend_y, pend_post, d_mixed_, cur_post, B);
        ggml_q::launch_ggml_linear(lw.router.type, lw.router.ptr, d_mixed_, d_router_logits_,
                                   B, cfg_.num_experts, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        launch_moe_router_softmax_topk(d_router_logits_, d_topk_ids_, d_topk_weights_,
                                       B, cfg_.num_experts, cfg_.top_k, stream_);
        moe_pool_.begin_route_async(d_topk_ids_, d_topk_weights_, B, stream_);

        ggml_q::launch_ggml_linear(lw.shexp_gate_inp.type, lw.shexp_gate_inp.ptr, d_mixed_, d_shexp_logit_,
                                   B, 1, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        ggml_q::launch_ggml_linear(lw.shexp_gate.type, lw.shexp_gate.ptr, d_mixed_, d_shexp_gate_,
                                   B, FF, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        ggml_q::launch_ggml_linear(lw.shexp_up.type, lw.shexp_up.ptr, d_mixed_, d_shexp_up_,
                                   B, FF, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        launch_silu_mul_f32(d_shexp_gate_, d_shexp_up_, d_shexp_gate_, size_t(B) * size_t(FF), stream_);
        ggml_q::launch_ggml_linear(lw.shexp_down.type, lw.shexp_down.ptr, d_shexp_gate_, d_shexp_out_,
                                   B, H, FF, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        launch_shexp_gated_add(d_shexp_out_, d_shexp_logit_, d_sublayer_y_, B, H, /*add_to_y=*/false, stream_);

        moe_pool_.finish_layer(l, d_mixed_, d_sublayer_y_,
                               B, /*add_to_y=*/true, d_w_bf16_, nullptr, cublas_, stream_,
                               /*is_spec_verify=*/true);

        pend_y = d_sublayer_y_;
        pend_post = cur_post;
        std::swap(cur_post, alt_post);
    }

    for (int b = 0; b < B; ++b) slot_cur_pos_[slot_ids[b]] += 1;
    cur_pos_ = slot_cur_pos_[active_slot_];
    history_ids_ = std::move(slot_history_ids_[active_slot_]);

    // 3. Batched output HC + LM Head (reads 248K x 2560 LM-Head ONCE for all B tokens!)
    run_hc_mix(w_output_hc_, pend_y, pend_post, d_mixed_, nullptr, B, 0);
    ggml_q::launch_ggml_linear(w_output_.type, w_output_.ptr, d_mixed_, d_logits_,
                               B, cfg_.vocab_size, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
    launch_argmax_batch_f32(d_logits_, d_argmax_, B, cfg_.vocab_size, stream_);
    if (h_logits_batch) {
        HF_CUDA_CHECK(cudaMemcpyAsync(h_logits_batch, d_logits_,
                                      size_t(B) * size_t(cfg_.vocab_size) * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream_));
    }
    if (h_argmax_batch) {
        HF_CUDA_CHECK(cudaMemcpyAsync(h_argmax_batch, d_argmax_, size_t(B) * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, stream_));
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

int Qwen4ExpEngine::lookup_ngram_draft(int64_t pending_token, int max_k, int64_t* out_draft) const {
    const int L = static_cast<int>(history_ids_.size());
    const int cap = std::min({max_k, MAX_SPEC_K, std::max(0, max_seq_len_ - cur_pos_ - 1)});
    if (L < 4 || cap < 2 || out_draft == nullptr) return 0;
    const int64_t p1 = history_ids_[L - 1];
    const int64_t p2 = history_ids_[L - 2];
    const int scan_lo4 = std::max(3, L - 32768);
    // Pass 1: High-precision 4-gram suffix match [p3, p2, p1, pending_token]
    if (L >= 5) {
        const int64_t p3 = history_ids_[L - 3];
        for (int i = L - 2; i >= scan_lo4; --i) {
            if (history_ids_[i] == pending_token &&
                history_ids_[i - 1] == p1 &&
                history_ids_[i - 2] == p2 &&
                history_ids_[i - 3] == p3) {
                const int avail = std::min(cap, L - (i + 1));
                if (avail >= 2) {
                    for (int j = 0; j < avail; ++j) out_draft[j] = history_ids_[i + 1 + j];
                    return avail;
                }
            }
        }
    }
    // Pass 2: 3-gram suffix match [p2, p1, pending_token] (code identifiers, JSON keys, Markdown)
    const int scan_lo3 = std::max(2, L - 16384);
    for (int i = L - 2; i >= scan_lo3; --i) {
        if (history_ids_[i] == pending_token &&
            history_ids_[i - 1] == p1 &&
            history_ids_[i - 2] == p2) {
            const int avail = std::min(cap, L - (i + 1));
            if (avail >= 2) {
                for (int j = 0; j < avail; ++j) out_draft[j] = history_ids_[i + 1 + j];
                return avail;
            }
        }
    }
    return 0;
}

void Qwen4ExpEngine::forward_verify_logits(
    int64_t pending_token, const int64_t* draft_ids, int draft_k,
    float* h_logits_all_out, int32_t* h_argmax_all_out)
{
    if (!has_spec_verify()) {
        throw std::runtime_error("Qwen4ExpEngine: speculative verification checkpoints disabled");
    }
    const int K = std::max(1, std::min(draft_k, MAX_SPEC_K));
    const int M = K + 1;
    int64_t toks[MAX_SPEC_M];
    toks[0] = pending_token;
    for (int i = 0; i < K; ++i) toks[i + 1] = draft_ids[i];
    forward_chunk(toks, M, true, h_logits_all_out, h_argmax_all_out,
                  /*all_token_logits=*/true, /*save_spec_hist=*/true);
}

void Qwen4ExpEngine::commit_verify_accept(int n_accepted, int draft_k, int base_pos) {
    const int K = std::max(1, std::min(draft_k, MAX_SPEC_K));
    const int acc = std::max(0, std::min(n_accepted, K));
    if (acc < K) {
        // Instant 0.12 ms exact D2D rollback to checkpoint `acc` (state right after token `acc`!)
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_gdn_state_, d_gdn_state_hist_ + size_t(acc) * gdn_state_elems_,
            gdn_state_elems_ * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_gdn_conv_state_, d_gdn_conv_hist_ + size_t(acc) * gdn_conv_elems_,
            gdn_conv_elems_ * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_ple_conv_state_, d_ple_conv_hist_ + size_t(acc) * ple_conv_elems_,
            ple_conv_elems_ * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_idx_raw_, d_idx_raw_hist_ + size_t(acc) * idx_raw_elems_,
            idx_raw_elems_ * sizeof(__half), cudaMemcpyDeviceToDevice, stream_));
    }
    cur_pos_ = base_pos + acc + 1;
    const size_t drop = static_cast<size_t>(K - acc);
    if (history_ids_.size() >= drop) {
        history_ids_.resize(history_ids_.size() - drop);
    }
}

Qwen4ExpVerifyResult Qwen4ExpEngine::verify_draft_tokens(
    int64_t pending_token, const int64_t* draft_ids, int draft_k)
{
    Qwen4ExpVerifyResult res;
    if (!has_spec_verify() || draft_k <= 0 || !draft_ids || cur_pos_ + draft_k + 1 > max_seq_len_) {
        res.tokens[0] = decode_step(pending_token);
        res.count = 1;
        return res;
    }
    const int K = std::min(draft_k, MAX_SPEC_K);
    const int base_pos = cur_pos_;
    int32_t argmax[MAX_SPEC_M] = {};
    forward_verify_logits(pending_token, draft_ids, K, nullptr, argmax);

    int n_acc = 0;
    while (n_acc < K && int64_t(argmax[n_acc]) == draft_ids[n_acc]) {
        res.tokens[n_acc] = argmax[n_acc];
        ++n_acc;
    }
    res.tokens[n_acc] = argmax[n_acc]; // correction or bonus token!
    res.count = n_acc + 1;
    res.n_drafts = K;
    res.n_accepted = n_acc;

    commit_verify_accept(n_acc, K, base_pos);
    return res;
}

} // namespace qwen4exp
} // namespace hf
