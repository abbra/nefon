#include "inkling2_kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        g_fail++;
    } else {
        std::printf("[PASS] %s\n", msg);
    }
}

void chk(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[CUDA/HIP ERR] %s: %d\n", what, int(err));
        g_fail++;
    }
}

__nv_bfloat16 to_bf16(float f) { return __float2bfloat16(f); }
float from_bf16(__nv_bfloat16 b) { return __bfloat162float(b); }

} // namespace

int main() {
    using namespace hf::inkling2;

    // 1. RMSNorm + Unweighted RMSNorm
    {
        const int T = 3, H = 256;
        std::vector<__nv_bfloat16> h_x(T * H), h_w(H), h_out(T * H);
        for (int i = 0; i < T * H; ++i) h_x[i] = to_bf16(std::sin(0.13f * i) * 2.5f);
        for (int i = 0; i < H; ++i) h_w[i] = to_bf16(0.5f + 0.01f * (i % 37));

        __nv_bfloat16 *d_x, *d_w, *d_out;
        chk(cudaMalloc(&d_x, T * H * 2), "malloc");
        chk(cudaMalloc(&d_w, H * 2), "malloc");
        chk(cudaMalloc(&d_out, T * H * 2), "malloc");
        chk(cudaMemcpy(d_x, h_x.data(), T * H * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_w, h_w.data(), H * 2, cudaMemcpyHostToDevice), "h2d");

        launch_rmsnorm_bf16(d_x, d_w, d_out, T, H, 1e-6f, nullptr);
        chk(cudaMemcpy(h_out.data(), d_out, T * H * 2, cudaMemcpyDeviceToHost), "d2h");

        float max_err = 0.0f;
        for (int t = 0; t < T; ++t) {
            float sq = 0.0f;
            for (int i = 0; i < H; ++i) {
                float v = from_bf16(h_x[t * H + i]);
                sq += v * v;
            }
            float inv = 1.0f / std::sqrt(sq / H + 1e-6f);
            for (int i = 0; i < H; ++i) {
                float ref = from_bf16(h_x[t * H + i]) * inv * from_bf16(h_w[i]);
                max_err = std::max(max_err, std::fabs(from_bf16(h_out[t * H + i]) - ref));
            }
        }
        check(max_err < 2e-2f, "RMSNorm BF16 matches FP32 reference");

        launch_unweighted_rmsnorm_bf16(d_x, d_out, T, H, 1e-6f, nullptr);
        chk(cudaMemcpy(h_out.data(), d_out, T * H * 2, cudaMemcpyDeviceToHost), "d2h");
        max_err = 0.0f;
        for (int t = 0; t < T; ++t) {
            float sq = 0.0f;
            for (int i = 0; i < H; ++i) {
                float v = from_bf16(h_x[t * H + i]);
                sq += v * v;
            }
            float inv = 1.0f / std::sqrt(sq / H + 1e-6f);
            for (int i = 0; i < H; ++i) {
                float ref = from_bf16(h_x[t * H + i]) * inv;
                max_err = std::max(max_err, std::fabs(from_bf16(h_out[t * H + i]) - ref));
            }
        }
        check(max_err < 2e-2f, "Unweighted RMSNorm BF16 matches FP32 reference");

        chk(cudaFree(d_x), "free");
        chk(cudaFree(d_w), "free");
        chk(cudaFree(d_out), "free");
    }

    // 2. LogScaledL2Clip (at pos = 16384 > n_floor = 8192)
    {
        const int T = 2, H = 4, D = 128;
        const float thresh = 22.627416997969522f;
        const float alpha = 0.1f, n_floor = 8192.0f;
        const int start_pos = 16384;
        std::vector<__nv_bfloat16> h_x(T * H * D), h_s(H * D), h_out(T * H * D);
        for (int i = 0; i < T * H * D; ++i) h_x[i] = to_bf16(3.0f * std::cos(0.17f * i));
        for (int i = 0; i < H * D; ++i) h_s[i] = to_bf16(1.2f + 0.05f * (i % 7));

        __nv_bfloat16 *d_x, *d_s, *d_out;
        chk(cudaMalloc(&d_x, T * H * D * 2), "malloc");
        chk(cudaMalloc(&d_s, H * D * 2), "malloc");
        chk(cudaMalloc(&d_out, T * H * D * 2), "malloc");
        chk(cudaMemcpy(d_x, h_x.data(), T * H * D * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_s, h_s.data(), H * D * 2, cudaMemcpyHostToDevice), "h2d");

        launch_l2_clip_bf16(d_x, d_s, d_out, T, H, D, thresh, true, start_pos, alpha, n_floor, nullptr);
        chk(cudaMemcpy(h_out.data(), d_out, T * H * D * 2, cudaMemcpyDeviceToHost), "d2h");

        float max_err = 0.0f;
        for (int t = 0; t < T; ++t) {
            float tau = 1.0f + alpha * std::log(std::max(float(start_pos + t + 1) / n_floor, 1.0f));
            for (int h = 0; h < H; ++h) {
                float sq = 0.0f;
                for (int d = 0; d < D; ++d) {
                    float v = from_bf16(h_x[(t * H + h) * D + d]) * from_bf16(h_s[h * D + d]);
                    sq += v * v;
                }
                float cf = std::min(thresh / (std::sqrt(sq) + 1e-6f), 1.0f);
                for (int d = 0; d < D; ++d) {
                    float v = from_bf16(h_x[(t * H + h) * D + d]) * from_bf16(h_s[h * D + d]);
                    float ref = from_bf16(to_bf16(v * cf)) * tau;
                    max_err = std::max(max_err, std::fabs(from_bf16(h_out[(t * H + h) * D + d]) - ref));
                }
            }
        }
        check(max_err < 3e-2f, "LogScaledL2Clip matches PyTorch reference");

        chk(cudaFree(d_x), "free");
        chk(cudaFree(d_s), "free");
        chk(cudaFree(d_out), "free");
    }

    // 3. Static Short Convolution (prefill T=5 + decode T=1)
    {
        const int T_all = 6, C = 128;
        std::vector<__nv_bfloat16> h_x(T_all * C), h_out(T_all * C);
        std::vector<float> h_w(C * 4);
        for (int i = 0; i < T_all * C; ++i) h_x[i] = to_bf16(std::sin(0.21f * i));
        for (int i = 0; i < C * 4; ++i) h_w[i] = 0.25f * std::cos(0.31f * i);

        __nv_bfloat16 *d_x, *d_out;
        float *d_w, *d_state;
        chk(cudaMalloc(&d_x, T_all * C * 2), "malloc");
        chk(cudaMalloc(&d_out, T_all * C * 2), "malloc");
        chk(cudaMalloc(&d_w, C * 4 * sizeof(float)), "malloc");
        chk(cudaMalloc(&d_state, C * 3 * sizeof(float)), "malloc");
        chk(cudaMemset(d_state, 0, C * 3 * sizeof(float)), "memset");
        chk(cudaMemcpy(d_x, h_x.data(), T_all * C * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_w, h_w.data(), C * 4 * sizeof(float), cudaMemcpyHostToDevice), "h2d");

        // Prefill 5 tokens, then decode 1 token
        launch_sconv_static_bf16(d_x, d_w, d_state, d_out, 5, C, nullptr);
        launch_sconv_static_bf16(d_x + 5 * C, d_w, d_state, d_out + 5 * C, 1, C, nullptr);
        chk(cudaMemcpy(h_out.data(), d_out, T_all * C * 2, cudaMemcpyDeviceToHost), "d2h");

        float max_err = 0.0f;
        for (int t = 0; t < T_all; ++t) {
            for (int c = 0; c < C; ++c) {
                float cur = from_bf16(h_x[t * C + c]);
                float acc = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    int lag = 3 - k;
                    float xval = (t - lag >= 0) ? from_bf16(h_x[(t - lag) * C + c]) : 0.0f;
                    acc += h_w[c * 4 + k] * xval;
                }
                float ref = (acc + cur) / std::sqrt(5.0f);
                max_err = std::max(max_err, std::fabs(from_bf16(h_out[t * C + c]) - ref));
            }
        }
        check(max_err < 1.5e-2f, "Static ShortConv prefill+decode matches PyTorch reference");

        chk(cudaFree(d_x), "free");
        chk(cudaFree(d_out), "free");
        chk(cudaFree(d_w), "free");
        chk(cudaFree(d_state), "free");
    }

    // 4. Dynamic Short Convolution (prefill T=4 + decode T=1)
    {
        const int T_all = 5, H = 4, D = 32, C = H * D;
        std::vector<__nv_bfloat16> h_x(T_all * C), h_dyn(T_all * H * 4), h_out(T_all * C);
        std::vector<float> h_sw(4 * C);
        for (int i = 0; i < T_all * C; ++i) h_x[i] = to_bf16(std::sin(0.19f * i));
        for (int i = 0; i < 4 * C; ++i) h_sw[i] = 0.2f * std::sin(0.11f * i);
        for (int i = 0; i < T_all * H * 4; ++i) h_dyn[i] = to_bf16(0.3f * std::cos(0.27f * i));

        __nv_bfloat16 *d_x, *d_dyn, *d_out;
        float *d_sw, *d_state;
        chk(cudaMalloc(&d_x, T_all * C * 2), "malloc");
        chk(cudaMalloc(&d_dyn, T_all * H * 4 * 2), "malloc");
        chk(cudaMalloc(&d_out, T_all * C * 2), "malloc");
        chk(cudaMalloc(&d_sw, 4 * C * sizeof(float)), "malloc");
        chk(cudaMalloc(&d_state, C * 3 * sizeof(float)), "malloc");
        chk(cudaMemset(d_state, 0, C * 3 * sizeof(float)), "memset");
        chk(cudaMemcpy(d_x, h_x.data(), T_all * C * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_dyn, h_dyn.data(), T_all * H * 4 * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_sw, h_sw.data(), 4 * C * sizeof(float), cudaMemcpyHostToDevice), "h2d");

        launch_sconv_dynamic_bf16(d_x, d_sw, d_dyn, d_state, d_out, 4, H, D, nullptr);
        launch_sconv_dynamic_bf16(d_x + 4 * C, d_sw, d_dyn + 4 * H * 4, d_state, d_out + 4 * C, 1, H, D, nullptr);
        chk(cudaMemcpy(h_out.data(), d_out, T_all * C * 2, cudaMemcpyDeviceToHost), "d2h");

        float max_err = 0.0f;
        for (int t = 0; t < T_all; ++t) {
            for (int c = 0; c < C; ++c) {
                int h = c / D;
                float cur = from_bf16(h_x[t * C + c]);
                float acc = 0.0f;
                for (int lag = 0; lag < 4; ++lag) {
                    float xval = (t - lag >= 0) ? from_bf16(h_x[(t - lag) * C + c]) : 0.0f;
                    float w = h_sw[lag * C + c] + from_bf16(h_dyn[(t * H + h) * 4 + lag]);
                    acc += w * xval;
                }
                float ref = (acc + cur) / 3.0f;
                max_err = std::max(max_err, std::fabs(from_bf16(h_out[t * C + c]) - ref));
            }
        }
        check(max_err < 1.5e-2f, "Dynamic ShortConv prefill+decode matches PyTorch reference");

        chk(cudaFree(d_x), "free");
        chk(cudaFree(d_dyn), "free");
        chk(cudaFree(d_out), "free");
        chk(cudaFree(d_sw), "free");
        chk(cudaFree(d_state), "free");
    }

    // 5. Block Attention Residual (B=3, Q=3, T=2, H=256)
    {
        const int B = 3, Q = 3, T = 2, H = 256;
        std::vector<float> h_blk(B * T * H), h_part(T * H), h_q(Q * H), h_out(Q * T * H);
        for (int i = 0; i < B * T * H; ++i) h_blk[i] = std::sin(0.07f * i) * 1.5f;
        for (int i = 0; i < T * H; ++i) h_part[i] = std::cos(0.13f * i) * 2.0f;
        for (int i = 0; i < Q * H; ++i) h_q[i] = std::sin(0.29f * i) * 0.5f;

        float *d_blk, *d_part, *d_q, *d_out;
        chk(cudaMalloc(&d_blk, h_blk.size() * 4), "malloc");
        chk(cudaMalloc(&d_part, h_part.size() * 4), "malloc");
        chk(cudaMalloc(&d_q, h_q.size() * 4), "malloc");
        chk(cudaMalloc(&d_out, h_out.size() * 4), "malloc");
        chk(cudaMemcpy(d_blk, h_blk.data(), h_blk.size() * 4, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_part, h_part.data(), h_part.size() * 4, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "h2d");

        launch_block_attn_res_f32(d_blk, d_part, d_q, d_out, B, T, H, Q, 1e-6f, nullptr);
        chk(cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost), "d2h");

        float max_err = 0.0f;
        for (int t = 0; t < T; ++t) {
            std::vector<std::vector<float>> normed(B + 1, std::vector<float>(H));
            for (int s = 0; s < B + 1; ++s) {
                const float* src = (s < B) ? &h_blk[(s * T + t) * H] : &h_part[t * H];
                float sq = 0.0f;
                for (int i = 0; i < H; ++i) sq += src[i] * src[i];
                float inv = 1.0f / std::sqrt(sq / H + 1e-6f);
                for (int i = 0; i < H; ++i) normed[s][i] = src[i] * inv;
            }
            for (int q = 0; q < Q; ++q) {
                std::vector<float> logits(B + 1);
                float mx = -1e30f;
                for (int s = 0; s < B + 1; ++s) {
                    float dot = 0.0f;
                    for (int i = 0; i < H; ++i) dot += h_q[q * H + i] * normed[s][i];
                    logits[s] = dot / std::sqrt(float(H));
                    mx = std::max(mx, logits[s]);
                }
                float denom = 0.0f;
                for (int s = 0; s < B + 1; ++s) { logits[s] = std::exp(logits[s] - mx); denom += logits[s]; }
                for (int i = 0; i < H; ++i) {
                    float ref = 0.0f;
                    for (int s = 0; s < B + 1; ++s) ref += (logits[s] / denom) * normed[s][i];
                    max_err = std::max(max_err, std::fabs(h_out[(q * T + t) * H + i] - ref));
                }
            }
        }
        check(max_err < 1e-5f, "BlockAttentionResidual (B=3, Q=3) matches FP32 reference");

        chk(cudaFree(d_blk), "free");
        chk(cudaFree(d_part), "free");
        chk(cudaFree(d_q), "free");
        chk(cudaFree(d_out), "free");
    }

    // 6. Top-K Router (128 experts, top-8, bias + route_scale=8.0)
    {
        const int T = 2, E = 128, K = 8;
        std::vector<float> h_logits(T * E), h_bias(E), h_w(T * K);
        std::vector<int32_t> h_idx(T * K);
        for (int i = 0; i < T * E; ++i) h_logits[i] = std::sin(0.37f * i) * 3.0f;
        for (int e = 0; e < E; ++e) h_bias[e] = 0.1f * std::cos(0.53f * e);

        float *d_logits, *d_bias, *d_w;
        int32_t *d_idx;
        chk(cudaMalloc(&d_logits, h_logits.size() * 4), "malloc");
        chk(cudaMalloc(&d_bias, h_bias.size() * 4), "malloc");
        chk(cudaMalloc(&d_w, h_w.size() * 4), "malloc");
        chk(cudaMalloc(&d_idx, h_idx.size() * 4), "malloc");
        chk(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * 4, cudaMemcpyHostToDevice), "h2d");

        launch_router_topk_f32(d_logits, d_bias, d_idx, d_w, T, E, K, 8.0f, nullptr);
        chk(cudaMemcpy(h_idx.data(), d_idx, h_idx.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        chk(cudaMemcpy(h_w.data(), d_w, h_w.size() * 4, cudaMemcpyDeviceToHost), "d2h");

        bool ok = true;
        for (int t = 0; t < T; ++t) {
            std::vector<std::pair<float, int>> sc(E);
            std::vector<float> raw_sc(E);
            for (int e = 0; e < E; ++e) {
                raw_sc[e] = 1.0f / (1.0f + std::exp(-h_logits[t * E + e]));
                sc[e] = {raw_sc[e] + h_bias[e], e};
            }
            std::sort(sc.begin(), sc.end(), [](auto a, auto b) { return a.first > b.first; });
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) sum += raw_sc[sc[k].second];
            for (int k = 0; k < K; ++k) {
                float ref_w = raw_sc[sc[k].second] / (sum + 1e-20f) * 8.0f;
                if (h_idx[t * K + k] != sc[k].second || std::fabs(h_w[t * K + k] - ref_w) > 1e-5f) {
                    std::fprintf(stderr, "  TopKRouter mismatch t=%d k=%d: got=(%d, %.7f) ref=(%d, %.7f)\n",
                                 t, k, h_idx[t * K + k], h_w[t * K + k], sc[k].second, ref_w);
                    ok = false;
                }
            }
        }
        check(ok, "TopKRouter (128 experts, top-8, bias, scale=8.0) matches reference");

        chk(cudaFree(d_logits), "free");
        chk(cudaFree(d_bias), "free");
        chk(cudaFree(d_w), "free");
        chk(cudaFree(d_idx), "free");
    }

    // 7. Inkling-2 Causal Attention (SWA ring wraparound + RelBias + Sink)
    {
        const int num_q_heads = 6, num_kv_heads = 2, D = 128;
        const int W = 8; // small ring buffer to test wraparound
        const int rel_extent = 8;
        const int total_seq = 12; // wraps past W=8!
        std::vector<__nv_bfloat16> h_q(total_seq * num_q_heads * D);
        std::vector<__nv_bfloat16> h_k(total_seq * num_kv_heads * D);
        std::vector<__nv_bfloat16> h_v(total_seq * num_kv_heads * D);
        std::vector<__nv_bfloat16> h_rel(total_seq * num_q_heads * rel_extent);
        std::vector<__nv_bfloat16> h_sink(total_seq * num_q_heads);

        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = to_bf16(0.5f * std::sin(0.11f * i));
        for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = to_bf16(0.5f * std::cos(0.13f * i));
        for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = to_bf16(0.7f * std::sin(0.17f * i));
        for (size_t i = 0; i < h_rel.size(); ++i) h_rel[i] = to_bf16(0.4f * std::cos(0.23f * i));
        for (size_t i = 0; i < h_sink.size(); ++i) h_sink[i] = to_bf16(1.2f + 0.2f * std::sin(float(i)));

        __nv_bfloat16 *d_q, *d_k, *d_v, *d_kc, *d_vc, *d_rel, *d_sink, *d_out;
        chk(cudaMalloc(&d_q, h_q.size() * 2), "malloc");
        chk(cudaMalloc(&d_k, h_k.size() * 2), "malloc");
        chk(cudaMalloc(&d_v, h_v.size() * 2), "malloc");
        chk(cudaMalloc(&d_kc, W * num_kv_heads * D * 2), "malloc");
        chk(cudaMalloc(&d_vc, W * num_kv_heads * D * 2), "malloc");
        chk(cudaMalloc(&d_rel, h_rel.size() * 2), "malloc");
        chk(cudaMalloc(&d_sink, h_sink.size() * 2), "malloc");
        chk(cudaMalloc(&d_out, num_q_heads * D * 2), "malloc");

        chk(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_rel, h_rel.data(), h_rel.size() * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * 2, cudaMemcpyHostToDevice), "h2d");

        // Write first 11 tokens as prefill, then 12th token as decode
        launch_kv_cache_write_bf16(d_k, d_v, d_kc, d_vc, 11, 0, num_kv_heads, D, W, true, nullptr);
        launch_kv_cache_write_bf16(
            d_k + 11 * num_kv_heads * D, d_v + 11 * num_kv_heads * D,
            d_kc, d_vc, 1, 11, num_kv_heads, D, W, true, nullptr);

        // Compute attention for token 11 (pos_q = 11, window = [4..11])
        launch_inkling2_attention_bf16(
            d_q + 11 * num_q_heads * D, d_kc, d_vc,
            d_rel + 11 * num_q_heads * rel_extent,
            d_sink + 11 * num_q_heads,
            d_out,
            1, 11, num_q_heads, num_kv_heads, D, rel_extent, W, W, nullptr);

        std::vector<__nv_bfloat16> h_out(num_q_heads * D);
        chk(cudaMemcpy(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost), "d2h");

        float max_err = 0.0f;
        const int pos_q = 11;
        const int gqa = num_q_heads / num_kv_heads;
        for (int qh = 0; qh < num_q_heads; ++qh) {
            int kvh = qh / gqa;
            std::vector<float> logits(W + 1);
            float mx = -1e30f;
            for (int idx = 0; idx < W; ++idx) {
                int pos_k = pos_q - W + 1 + idx; // 4..11
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) {
                    dot += from_bf16(h_q[(pos_q * num_q_heads + qh) * D + d]) *
                           from_bf16(h_k[(pos_k * num_kv_heads + kvh) * D + d]);
                }
                int dist = pos_q - pos_k;
                float sc = dot / std::sqrt(float(D)) + from_bf16(h_rel[(pos_q * num_q_heads + qh) * rel_extent + dist]);
                logits[idx] = sc;
                mx = std::max(mx, sc);
            }
            logits[W] = from_bf16(h_sink[pos_q * num_q_heads + qh]);
            mx = std::max(mx, logits[W]);
            float denom = 0.0f;
            for (int i = 0; i <= W; ++i) { logits[i] = std::exp(logits[i] - mx); denom += logits[i]; }
            for (int d = 0; d < D; ++d) {
                float ref = 0.0f;
                for (int idx = 0; idx < W; ++idx) {
                    int pos_k = pos_q - W + 1 + idx;
                    ref += (logits[idx] / denom) * from_bf16(h_v[(pos_k * num_kv_heads + kvh) * D + d]);
                }
                max_err = std::max(max_err, std::fabs(from_bf16(h_out[qh * D + d]) - ref));
            }
        }
        check(max_err < 1.5e-2f, "Inkling-2 SWA Ring Attention + RelBias + Sink matches FP32 reference");

        chk(cudaFree(d_q), "free");
        chk(cudaFree(d_k), "free");
        chk(cudaFree(d_v), "free");
        chk(cudaFree(d_kc), "free");
        chk(cudaFree(d_vc), "free");
        chk(cudaFree(d_rel), "free");
        chk(cudaFree(d_sink), "free");
        chk(cudaFree(d_out), "free");
    }

    // 7. Inkling-2 KVarN: Hoisted Inverse FWHT parity (S=32) + Multi-Slot Batched KVarN across 128-tok flush boundaries
    for (hf::kvarn::KVarNMode mode : {hf::kvarn::KVarNMode::K4V4, hf::kvarn::KVarNMode::K4V2}) {
        const int num_q_heads = 16;
        const int num_kv_heads = 2;
        const int D = 128;
        const int rel_extent = 16;
        const int max_slots = 4;
        const int slot_cap = 512; // 4 tiles per slot
        const int slot_tiles = slot_cap >> 7;
        const int v_bits = (mode == hf::kvarn::KVarNMode::K4V2) ? 2 : 4;
        const auto layout = hf::kvarn::KVarNTileLayout::make(D, 4, v_bits);
        const int kv_stride = num_kv_heads * D;

        // Heterogeneous initial lengths: slot 1 at 127 (sink->tile1 boundary), slot 2 at 255 (tile1 flush!)
        const int init_lens[4] = {45, 127, 255, 310};
        const int32_t h_slots[4] = {2, 0, 3, 1};
        const int32_t h_bpos[4]  = {init_lens[2], init_lens[0], init_lens[3], init_lens[1]};

        // Allocate batched KVarN pool
        __nv_bfloat16 *d_ks = nullptr, *d_vs = nullptr, *d_kt = nullptr, *d_vt = nullptr;
        uint8_t* d_tiles = nullptr;
        float *d_rot = nullptr, *d_split = nullptr;
        chk(cudaMalloc(&d_ks, size_t(max_slots) * 128 * kv_stride * sizeof(__nv_bfloat16)), "ks");
        chk(cudaMalloc(&d_vs, size_t(max_slots) * 128 * kv_stride * sizeof(__nv_bfloat16)), "vs");
        chk(cudaMalloc(&d_kt, size_t(max_slots) * 256 * kv_stride * sizeof(__nv_bfloat16)), "kt");
        chk(cudaMalloc(&d_vt, size_t(max_slots) * 256 * kv_stride * sizeof(__nv_bfloat16)), "vt");
        chk(cudaMalloc(&d_tiles, size_t(max_slots) * slot_tiles * num_kv_heads * layout.tile_bytes), "tiles");
        chk(cudaMalloc(&d_rot, size_t(max_slots) * num_kv_heads * 128 * D * sizeof(float)), "rot");
        chk(cudaMalloc(&d_split, 8ULL * num_q_heads * 32 * 130 * sizeof(float)), "split");
        chk(cudaMemset(d_ks, 0, size_t(max_slots) * 128 * kv_stride * sizeof(__nv_bfloat16)), "z");
        chk(cudaMemset(d_vs, 0, size_t(max_slots) * 128 * kv_stride * sizeof(__nv_bfloat16)), "z");
        chk(cudaMemset(d_kt, 0, size_t(max_slots) * 256 * kv_stride * sizeof(__nv_bfloat16)), "z");
        chk(cudaMemset(d_vt, 0, size_t(max_slots) * 256 * kv_stride * sizeof(__nv_bfloat16)), "z");
        chk(cudaMemset(d_tiles, 0, size_t(max_slots) * slot_tiles * num_kv_heads * layout.tile_bytes), "z");

        // Prefill each slot independently into its slice, and also prepare 1 decode token per slot
        std::vector<__nv_bfloat16> h_dec_k(size_t(max_slots) * kv_stride);
        std::vector<__nv_bfloat16> h_dec_v(size_t(max_slots) * kv_stride);
        std::vector<__nv_bfloat16> h_dec_q(size_t(max_slots) * num_q_heads * D);
        std::vector<__nv_bfloat16> h_dec_rel(size_t(max_slots) * num_q_heads * rel_extent);
        std::vector<__nv_bfloat16> h_dec_sink(size_t(max_slots) * num_q_heads);

        __nv_bfloat16 *d_ref_out[4] = {};
        __nv_bfloat16 *d_hoist_out = nullptr, *d_nohoist_out = nullptr;
        chk(cudaMalloc(&d_hoist_out, size_t(max_slots) * num_q_heads * D * sizeof(__nv_bfloat16)), "hoist");
        chk(cudaMalloc(&d_nohoist_out, size_t(max_slots) * num_q_heads * D * sizeof(__nv_bfloat16)), "nohoist");

        std::vector<std::vector<__nv_bfloat16>> slot_k_all(4), slot_v_all(4);
        for (int s = 0; s < max_slots; ++s) {
            const int L = init_lens[s];
            slot_k_all[s].resize(size_t(L + 1) * kv_stride);
            slot_v_all[s].resize(size_t(L + 1) * kv_stride);
            for (size_t i = 0; i < slot_k_all[s].size(); ++i) {
                slot_k_all[s][i] = to_bf16(0.2f * float(s + 1) + 0.5f * std::sin(0.031f * float(i + s * 113)));
                slot_v_all[s][i] = to_bf16(-0.15f * float(s + 1) + 0.5f * std::cos(0.027f * float(i + s * 71)));
            }
            __nv_bfloat16 *dk_p = nullptr, *dv_p = nullptr;
            chk(cudaMalloc(&dk_p, size_t(L) * kv_stride * sizeof(__nv_bfloat16)), "kp");
            chk(cudaMalloc(&dv_p, size_t(L) * kv_stride * sizeof(__nv_bfloat16)), "vp");
            chk(cudaMemcpy(dk_p, slot_k_all[s].data(), size_t(L) * kv_stride * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemcpy(dv_p, slot_v_all[s].data(), size_t(L) * kv_stride * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d");
            launch_kv_cache_write_kvarn(
                dk_p, dv_p,
                d_ks + size_t(s) * 128 * kv_stride,
                d_vs + size_t(s) * 128 * kv_stride,
                d_kt + size_t(s) * 256 * kv_stride,
                d_vt + size_t(s) * 256 * kv_stride,
                d_tiles + size_t(s) * slot_tiles * num_kv_heads * layout.tile_bytes,
                d_rot, max_slots, L, 0, num_kv_heads, slot_cap, mode, nullptr);
            chk(cudaFree(dk_p), "f");
            chk(cudaFree(dv_p), "f");
        }
        for (int m = 0; m < max_slots; ++m) {
            const int s = h_slots[m];
            const int L = init_lens[s];
            std::memcpy(h_dec_k.data() + size_t(m) * kv_stride,
                        slot_k_all[s].data() + size_t(L) * kv_stride,
                        size_t(kv_stride) * sizeof(__nv_bfloat16));
            std::memcpy(h_dec_v.data() + size_t(m) * kv_stride,
                        slot_v_all[s].data() + size_t(L) * kv_stride,
                        size_t(kv_stride) * sizeof(__nv_bfloat16));
            for (int i = 0; i < num_q_heads * D; ++i)
                h_dec_q[size_t(m) * num_q_heads * D + i] = to_bf16(0.4f * std::sin(0.05f * float(i + m * 37)));
            for (int i = 0; i < num_q_heads * rel_extent; ++i)
                h_dec_rel[size_t(m) * num_q_heads * rel_extent + i] = to_bf16(-0.05f * float(i % rel_extent));
            for (int i = 0; i < num_q_heads; ++i)
                h_dec_sink[size_t(m) * num_q_heads + i] = to_bf16(-1.0f + 0.05f * float(i));
        }

        __nv_bfloat16 *d_bk = nullptr, *d_bv = nullptr, *d_bq = nullptr, *d_brel = nullptr, *d_bsink = nullptr;
        int32_t *d_bslots = nullptr, *d_bpos = nullptr;
        chk(cudaMalloc(&d_bk, h_dec_k.size() * sizeof(__nv_bfloat16)), "bk");
        chk(cudaMalloc(&d_bv, h_dec_v.size() * sizeof(__nv_bfloat16)), "bv");
        chk(cudaMalloc(&d_bq, h_dec_q.size() * sizeof(__nv_bfloat16)), "bq");
        chk(cudaMalloc(&d_brel, h_dec_rel.size() * sizeof(__nv_bfloat16)), "brel");
        chk(cudaMalloc(&d_bsink, h_dec_sink.size() * sizeof(__nv_bfloat16)), "bsink");
        chk(cudaMalloc(&d_bslots, sizeof(h_slots)), "bslots");
        chk(cudaMalloc(&d_bpos, sizeof(h_bpos)), "bpos");
        chk(cudaMemcpy(d_bk, h_dec_k.data(), h_dec_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_bv, h_dec_v.data(), h_dec_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_bq, h_dec_q.data(), h_dec_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_brel, h_dec_rel.data(), h_dec_rel.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_bsink, h_dec_sink.data(), h_dec_sink.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_bslots, h_slots, sizeof(h_slots), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_bpos, h_bpos, sizeof(h_bpos), cudaMemcpyHostToDevice), "h2d");

        // Batched write + flush (slot 2 flushes tile 1 at pos=255!)
        launch_kv_cache_write_kvarn(
            d_bk, d_bv, d_ks, d_vs, d_kt, d_vt, d_tiles, d_rot, max_slots,
            max_slots, 0, num_kv_heads, slot_cap, mode, nullptr,
            nullptr, -1, d_bslots, d_bpos, slot_cap);

        // Batched attention with hoisted WHT (S=32) vs non-hoisted WHT (S=32)
        launch_inkling2_attention_kvarn(
            d_bq, d_ks, d_vs, d_kt, d_vt, d_tiles, d_brel, d_bsink, d_hoist_out,
            max_slots, 0, num_q_heads, num_kv_heads, rel_extent, slot_cap, mode, nullptr,
            nullptr, d_split, nullptr, 32, nullptr, d_bslots, d_bpos, slot_cap, /*hoist=*/1);
        launch_inkling2_attention_kvarn(
            d_bq, d_ks, d_vs, d_kt, d_vt, d_tiles, d_brel, d_bsink, d_nohoist_out,
            max_slots, 0, num_q_heads, num_kv_heads, rel_extent, slot_cap, mode, nullptr,
            nullptr, d_split, nullptr, 32, nullptr, d_bslots, d_bpos, slot_cap, /*hoist=*/0);

        // Reference: run single-slot attention on each slot's exact slice
        for (int m = 0; m < max_slots; ++m) {
            const int s = h_slots[m];
            chk(cudaMalloc(&d_ref_out[m], size_t(num_q_heads) * D * sizeof(__nv_bfloat16)), "ref");
            launch_inkling2_attention_kvarn(
                d_bq + size_t(m) * num_q_heads * D,
                d_ks + size_t(s) * 128 * kv_stride,
                d_vs + size_t(s) * 128 * kv_stride,
                d_kt + size_t(s) * 256 * kv_stride,
                d_vt + size_t(s) * 256 * kv_stride,
                d_tiles + size_t(s) * slot_tiles * num_kv_heads * layout.tile_bytes,
                d_brel + size_t(m) * num_q_heads * rel_extent,
                d_bsink + size_t(m) * num_q_heads,
                d_ref_out[m],
                1, init_lens[s], num_q_heads, num_kv_heads, rel_extent, slot_cap, mode, nullptr,
                nullptr, d_split, nullptr, 32, nullptr, nullptr, nullptr, 0, /*hoist=*/0);
        }
        chk(cudaDeviceSynchronize(), "sync");

        std::vector<__nv_bfloat16> h_hoist(size_t(max_slots) * num_q_heads * D);
        std::vector<__nv_bfloat16> h_nohoist(size_t(max_slots) * num_q_heads * D);
        chk(cudaMemcpy(h_hoist.data(), d_hoist_out, h_hoist.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "d2h");
        chk(cudaMemcpy(h_nohoist.data(), d_nohoist_out, h_nohoist.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "d2h");

        float max_hoist_diff = 0.0f, max_batch_diff = 0.0f;
        for (int m = 0; m < max_slots; ++m) {
            std::vector<__nv_bfloat16> h_ref(size_t(num_q_heads) * D);
            chk(cudaMemcpy(h_ref.data(), d_ref_out[m], h_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "d2h");
            for (int i = 0; i < num_q_heads * D; ++i) {
                const float vh = from_bf16(h_hoist[size_t(m) * num_q_heads * D + i]);
                const float vn = from_bf16(h_nohoist[size_t(m) * num_q_heads * D + i]);
                const float vr = from_bf16(h_ref[i]);
                max_hoist_diff = std::max(max_hoist_diff, std::fabs(vh - vn));
                max_batch_diff = std::max(max_batch_diff, std::fabs(vh - vr));
            }
            chk(cudaFree(d_ref_out[m]), "f");
        }
        std::printf("[test_inkling2_primitives] KVarN %s (B=4, S=32): hoist_diff=%.5f batch_vs_solo_diff=%.5f\n",
                    hf::kvarn::kvarn_mode_name(mode), max_hoist_diff, max_batch_diff);
        check(max_hoist_diff < 2e-2f && max_batch_diff < 2e-2f,
              "Inkling-2 Batched KVarN + Hoisted Inverse FWHT matches solo reference");

        chk(cudaFree(d_ks), "f"); chk(cudaFree(d_vs), "f");
        chk(cudaFree(d_kt), "f"); chk(cudaFree(d_vt), "f");
        chk(cudaFree(d_tiles), "f"); chk(cudaFree(d_rot), "f"); chk(cudaFree(d_split), "f");
        chk(cudaFree(d_hoist_out), "f"); chk(cudaFree(d_nohoist_out), "f");
        chk(cudaFree(d_bk), "f"); chk(cudaFree(d_bv), "f"); chk(cudaFree(d_bq), "f");
        chk(cudaFree(d_brel), "f"); chk(cudaFree(d_bsink), "f");
        chk(cudaFree(d_bslots), "f"); chk(cudaFree(d_bpos), "f");
    }

    // -------------------------------------------------------------------------
    // Test: Batched BF16 Global KV Write + Per-Slot kv_logit_bias (Fixed-Frame)
    // Verifies B=2 batched attention with distinct per-slot logit biases
    // (positive gist mass bias + -1e4f masked recalled tail) matches solo B=1
    // attention bit-closely and has zero cross-slot bias leakage.
    // -------------------------------------------------------------------------
    {
        const int num_q_heads = 24;
        const int num_kv_heads = 8;
        const int D = 128;
        const int rel_extent = 64;
        const int max_slots = 2;
        const int slot_cap = 256;
        const int kv_stride = num_kv_heads * D;
        const int init_lens[2] = {120, 180};
        const int32_t h_slots[2] = {0, 1};
        const int32_t h_bpos[2] = {init_lens[0], init_lens[1]};

        std::vector<__nv_bfloat16> h_k(size_t(max_slots) * slot_cap * kv_stride, to_bf16(0.0f));
        std::vector<__nv_bfloat16> h_v(size_t(max_slots) * slot_cap * kv_stride, to_bf16(0.0f));
        std::vector<float> h_bias(size_t(max_slots) * slot_cap, 0.0f);
        for (int s = 0; s < max_slots; ++s) {
            for (int p = 0; p < init_lens[s]; ++p) {
                for (int c = 0; c < kv_stride; ++c) {
                    const size_t idx = (size_t(s) * slot_cap + p) * kv_stride + c;
                    h_k[idx] = to_bf16(0.3f * std::sin(0.023f * float(p * 17 + c + s * 97)));
                    h_v[idx] = to_bf16(0.3f * std::cos(0.019f * float(p * 13 + c + s * 53)));
                }
                // Distinct per-slot bias pattern: gist mass bias + masked tail (-1e4f)
                if (s == 0 && p >= 16 && p < 48) h_bias[size_t(s) * slot_cap + p] = 0.85f;
                if (s == 0 && p >= 48 && p < 64) h_bias[size_t(s) * slot_cap + p] = -1e4f;
                if (s == 1 && p >= 20 && p < 60) h_bias[size_t(s) * slot_cap + p] = 1.15f;
                if (s == 1 && p >= 60 && p < 90) h_bias[size_t(s) * slot_cap + p] = -1e4f;
            }
        }
        std::vector<__nv_bfloat16> h_new_k(size_t(max_slots) * kv_stride);
        std::vector<__nv_bfloat16> h_new_v(size_t(max_slots) * kv_stride);
        std::vector<__nv_bfloat16> h_q(size_t(max_slots) * num_q_heads * D);
        std::vector<__nv_bfloat16> h_rel(size_t(max_slots) * num_q_heads * rel_extent);
        std::vector<__nv_bfloat16> h_sink(size_t(max_slots) * num_q_heads);
        for (int m = 0; m < max_slots; ++m) {
            for (int c = 0; c < kv_stride; ++c) {
                h_new_k[size_t(m) * kv_stride + c] = to_bf16(0.25f * std::sin(0.07f * float(c + m * 31)));
                h_new_v[size_t(m) * kv_stride + c] = to_bf16(-0.25f * std::cos(0.05f * float(c + m * 29)));
            }
            for (int i = 0; i < num_q_heads * D; ++i)
                h_q[size_t(m) * num_q_heads * D + i] = to_bf16(0.45f * std::sin(0.041f * float(i + m * 43)));
            for (int i = 0; i < num_q_heads * rel_extent; ++i)
                h_rel[size_t(m) * num_q_heads * rel_extent + i] = to_bf16(-0.02f * float(i % rel_extent));
            for (int i = 0; i < num_q_heads; ++i)
                h_sink[size_t(m) * num_q_heads + i] = to_bf16(-0.8f + 0.03f * float(i));
        }

        __nv_bfloat16 *d_k = nullptr, *d_v = nullptr, *d_nk = nullptr, *d_nv = nullptr;
        __nv_bfloat16 *d_q = nullptr, *d_rel = nullptr, *d_sink = nullptr, *d_bout = nullptr, *d_sout = nullptr;
        float *d_bias = nullptr, *d_split = nullptr;
        int32_t *d_bslots = nullptr, *d_bpos = nullptr;
        chk(cudaMalloc(&d_k, h_k.size() * sizeof(__nv_bfloat16)), "ff_k");
        chk(cudaMalloc(&d_v, h_v.size() * sizeof(__nv_bfloat16)), "ff_v");
        chk(cudaMalloc(&d_nk, h_new_k.size() * sizeof(__nv_bfloat16)), "ff_nk");
        chk(cudaMalloc(&d_nv, h_new_v.size() * sizeof(__nv_bfloat16)), "ff_nv");
        chk(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)), "ff_q");
        chk(cudaMalloc(&d_rel, h_rel.size() * sizeof(__nv_bfloat16)), "ff_rel");
        chk(cudaMalloc(&d_sink, h_sink.size() * sizeof(__nv_bfloat16)), "ff_sink");
        chk(cudaMalloc(&d_bout, size_t(max_slots) * num_q_heads * D * sizeof(__nv_bfloat16)), "ff_bout");
        chk(cudaMalloc(&d_sout, size_t(num_q_heads) * D * sizeof(__nv_bfloat16)), "ff_sout");
        chk(cudaMalloc(&d_bias, h_bias.size() * sizeof(float)), "ff_bias");
        chk(cudaMalloc(&d_split, 8ULL * num_q_heads * 16 * 130 * sizeof(float)), "ff_split");
        chk(cudaMalloc(&d_bslots, sizeof(h_slots)), "ff_bs");
        chk(cudaMalloc(&d_bpos, sizeof(h_bpos)), "ff_bp");
        chk(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_nk, h_new_k.data(), h_new_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_nv, h_new_v.data(), h_new_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_rel, h_rel.data(), h_rel.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_bslots, h_slots, sizeof(h_slots), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_bpos, h_bpos, sizeof(h_bpos), cudaMemcpyHostToDevice), "h2d");

        launch_kv_cache_write_bf16_batch(
            d_nk, d_nv, d_k, d_v, max_slots, d_bslots, d_bpos, slot_cap, num_kv_heads, D, nullptr);
        launch_inkling2_attention_bf16(
            d_q, d_k, d_v, d_rel, d_sink, d_bout,
            max_slots, 0, num_q_heads, num_kv_heads, D, rel_extent, slot_cap, 0, nullptr,
            nullptr, d_split, d_bias, 16, nullptr, d_bslots, d_bpos, slot_cap);

        std::vector<__nv_bfloat16> h_bout(size_t(max_slots) * num_q_heads * D);
        chk(cudaDeviceSynchronize(), "sync");
        chk(cudaMemcpy(h_bout.data(), d_bout, h_bout.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "d2h");

        float max_diff = 0.0f;
        for (int s = 0; s < max_slots; ++s) {
            launch_inkling2_attention_bf16(
                d_q + size_t(s) * num_q_heads * D,
                d_k + size_t(s) * slot_cap * kv_stride,
                d_v + size_t(s) * slot_cap * kv_stride,
                d_rel + size_t(s) * num_q_heads * rel_extent,
                d_sink + size_t(s) * num_q_heads,
                d_sout,
                1, init_lens[s], num_q_heads, num_kv_heads, D, rel_extent, slot_cap, 0, nullptr,
                nullptr, d_split, d_bias + size_t(s) * slot_cap, 16, nullptr, nullptr, nullptr, 0);
            chk(cudaDeviceSynchronize(), "sync");
            std::vector<__nv_bfloat16> h_sout(size_t(num_q_heads) * D);
            chk(cudaMemcpy(h_sout.data(), d_sout, h_sout.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "d2h");
            for (int i = 0; i < num_q_heads * D; ++i) {
                max_diff = std::max(max_diff, std::fabs(
                    from_bf16(h_bout[size_t(s) * num_q_heads * D + i]) - from_bf16(h_sout[i])));
            }
        }
        std::printf("[test_inkling2_primitives] Batched BF16 Fixed-Frame + per-slot logit_bias (B=2): max_diff=%.6f\n", max_diff);
        check(max_diff < 1e-3f, "Inkling-2 Batched BF16 KV write + per-slot logit bias matches solo reference");

        chk(cudaFree(d_k), "f"); chk(cudaFree(d_v), "f"); chk(cudaFree(d_nk), "f"); chk(cudaFree(d_nv), "f");
        chk(cudaFree(d_q), "f"); chk(cudaFree(d_rel), "f"); chk(cudaFree(d_sink), "f");
        chk(cudaFree(d_bout), "f"); chk(cudaFree(d_sout), "f"); chk(cudaFree(d_bias), "f");
        chk(cudaFree(d_split), "f"); chk(cudaFree(d_bslots), "f"); chk(cudaFree(d_bpos), "f");
    }

    return g_fail ? 1 : 0;
}
