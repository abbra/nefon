#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace hf {

// ============================================================================
// Issue #37: Host-Resident Cold EXL3 Routed Experts & Multi-Threaded SIMD Pool
//
// Keeps the top-N hottest routed experts per layer in GPU VRAM (`--vram-experts N`)
// and places the remaining `E - N` cold experts in DDR5 host RAM. During MoE
// forward, GPU executes the Shared Expert + hot routed experts while this pool
// concurrently computes cold routed experts via AVX2+FMA+F16C (x86_64) or a
// portable C++20 fallback (ARM64/other), matching GPU EXL3 math (< 1e-3 max_err).
// ============================================================================

struct CpuExl3LayerBlock {
    int num_experts      = 256;
    int num_vram_experts = 256;
    int num_host_experts = 0;
    int hidden_size      = 2048;
    int intermediate_size = 512;

    int gate_bits_x2 = 8;
    int up_bits_x2   = 8;
    int down_bits_x2 = 8;
    uint8_t gate_codebook = 2; // 1=MCG, 2=MUL1
    uint8_t up_codebook   = 2;
    uint8_t down_codebook = 2;
    size_t gate_trellis_stride = 0; // uint16 elements per expert
    size_t up_trellis_stride   = 0;
    size_t down_trellis_stride = 0;

    // Routing lookup tables [num_experts]:
    //   expert_to_vram[e] >= 0 => VRAM slot index (hot)
    //   expert_to_host[e] >= 0 => Host slot index (cold)
    std::vector<int32_t> expert_to_vram;
    std::vector<int32_t> expert_to_host;

    // Contiguous cold-expert weights in DDR5 Host RAM ([num_host_experts, ...]):
    std::vector<uint16_t> gate_trellis;
    std::vector<uint16_t> gate_suh; // FP16 raw bits [num_host_experts * hidden_size]
    std::vector<uint16_t> gate_svh; // FP16 raw bits [num_host_experts * intermediate_size]

    std::vector<uint16_t> up_trellis;
    std::vector<uint16_t> up_suh;
    std::vector<uint16_t> up_svh;

    std::vector<uint16_t> down_trellis;
    std::vector<uint16_t> down_suh; // FP16 raw bits [num_host_experts * intermediate_size]
    std::vector<uint16_t> down_svh; // FP16 raw bits [num_host_experts * hidden_size]

    size_t host_bytes() const noexcept {
        return (gate_trellis.size() + gate_suh.size() + gate_svh.size() +
                up_trellis.size()   + up_suh.size()   + up_svh.size()   +
                down_trellis.size() + down_suh.size() + down_svh.size()) * sizeof(uint16_t);
    }
};

class CpuExl3MoEPool {
public:
    CpuExl3MoEPool() = default;
    ~CpuExl3MoEPool();

    CpuExl3MoEPool(const CpuExl3MoEPool&) = delete;
    CpuExl3MoEPool& operator=(const CpuExl3MoEPool&) = delete;

    void init(int num_threads = 0); // 0 = auto (up to 32 hardware threads)
    void shutdown();
    int num_threads() const noexcept { return n_threads_; }

    // Evaluate a single EXL3 linear projection on CPU: y_out[M, N] = x[M, K] @ W_exl3^T.
    // Exposed for direct CPU vs GPU unit parity verification.
    static void eval_exl3_linear_cpu(
        const uint16_t* trellis,
        const uint16_t* suh_f16,
        const uint16_t* svh_f16,
        int K, int N, int bits_x2, bool is_mcg,
        const float* x_f32, float* y_f32, int M
    );

    // Execute all cold routed experts in `blk` for `M` tokens (top_k = 8 slots per token):
    //   - `x_f16`:       [M, H] FP16 raw bits on host
    //   - `topk_ids`:    [M * top_k] original expert IDs [0..num_experts-1]
    //   - `topk_weights`:[M * top_k] normalized softmax weights
    //   - `y_out_f32`:   [M, H] FP32 output buffer (zeroed and filled with cold expert sum)
    // Returns total number of cold expert-token pairs executed (0 if all routed experts were hot).
    int run_cold_experts(
        const CpuExl3LayerBlock& blk,
        const uint16_t* x_f16,
        const int32_t* topk_ids,
        const float* topk_weights,
        int M,
        int top_k,
        float* y_out_f32
    );

private:
    struct WorkItem {
        const CpuExl3LayerBlock* blk = nullptr;
        int host_slot = -1;
        int block_b   = 0;   // 128-col output block index
        int is_up     = 0;   // phase 1: 0=gate, 1=up
        int m_count   = 0;
        const int32_t* tok_rows = nullptr;
        float* x_rot_gate = nullptr;
        float* x_rot_up   = nullptr;
        float* gate_f32   = nullptr;
        float* up_f32     = nullptr;
        float* inter_rot  = nullptr;
        float* y_exp      = nullptr;
    };

    void worker_loop();
    void dispatch_phase(int phase);

    int n_threads_ = 0;
    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    bool stop_ = false;
    uint64_t epoch_ = 0;
    int active_phase_ = 0;
    std::atomic<int> next_idx_{0};
    std::atomic<int> workers_left_{0};

    std::vector<WorkItem> items_;

    struct ActiveExpert {
        int host_slot = -1;
        std::vector<int32_t> tok_rows;
        std::vector<float>   tok_wts;
        std::vector<float>   x_rot_gate;
        std::vector<float>   x_rot_up;
        std::vector<float>   gate_f32;
        std::vector<float>   up_f32;
        std::vector<float>   inter_rot;
        std::vector<float>   y_exp;
    };
    std::vector<ActiveExpert> active_;
    std::vector<float> x_f32_buf_;
};

// Shared process-wide persistent CPU EXL3 MoE worker pool (initialized lazily on first cold offload).
CpuExl3MoEPool& global_cpu_exl3_pool();

} // namespace hf
