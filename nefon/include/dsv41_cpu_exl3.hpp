#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include "dsv41_weights.cuh"

namespace hf {
namespace dsv41 {

// Single partial-shard cold expert task executed on CPU in parallel with GPU PCIe cold-miss DMA.
struct Tp4ColdShardTask {
    const Dsv41DenseLayerWeights* lw = nullptr;
    int expert_id = -1;
    int M = 0; // 1..8 tokens routed to this expert
    int32_t rows[8] = {};
    float   wts[8] = {};
};

// Persistent physical-core-pinned, hybrid spin-then-sleep AVX2+FMA+F16C CPU executor for cold EXL3
// routed experts (supports 2.5 bpw & 3.0 bpw zero-gather vpshufb + 4/5/6 bpw fallback, M <= 8).
// Designed for non-blocking async overlap with TP4 GPU PCIe cold-expert streaming.
class Dsv41CpuExl3Pool {
public:
    static constexpr int kMaxM = 8;

    Dsv41CpuExl3Pool() = default;
    ~Dsv41CpuExl3Pool();

    Dsv41CpuExl3Pool(const Dsv41CpuExl3Pool&) = delete;
    Dsv41CpuExl3Pool& operator=(const Dsv41CpuExl3Pool&) = delete;

    // num_threads == 0 => auto physical cores (12 when >=16 physical cores and avoid_tp4_rank_cores).
    void init(int num_threads = 0, bool avoid_tp4_rank_cores = true);
    void shutdown();

    int num_threads() const { return n_threads_; }
    bool active() const { return n_threads_ > 0 && !threads_.empty(); }

    // Non-blocking async dispatch of heterogeneous TP4 cold expert shards (e.g. inter=768 & inter=384,
    // 2.5 bpw & 3.0 bpw in the same batch). Writes weighted sum into h_y_out_f32[T, H].
    // Caller must keep h_x_f16 and h_y_out_f32 valid until wait_tp4_cold_shards() returns.
    // If accumulate == false, h_y_out_f32[0..T*H) is overwritten (zeroed then summed).
    void dispatch_tp4_cold_shards(
        const Tp4ColdShardTask* tasks, int n_tasks,
        const half* h_x_f16, int T, int H, float swiglu_limit,
        float* h_y_out_f32,
        bool accumulate = false
    );

    // Wait for an in-flight dispatch_tp4_cold_shards() batch to complete.
    void wait_tp4_cold_shards();

    // Synchronous convenience wrapper (dispatch + wait).
    void run_tp4_cold_shards(
        const Tp4ColdShardTask* tasks, int n_tasks,
        const half* h_x_f16, int T, int H, float swiglu_limit,
        float* h_y_out_f32,
        bool accumulate = false
    ) {
        dispatch_tp4_cold_shards(tasks, n_tasks, h_x_f16, T, H, swiglu_limit, h_y_out_f32, accumulate);
        wait_tp4_cold_shards();
    }

    // Legacy single-layer synchronous API (preserved for existing tests & callers; accumulates into y_out_f32).
    void run_cold_experts(
        const Dsv41DenseLayerWeights& lw,
        const float* x_f32, int T, int H, int inter, float swiglu_limit,
        const std::vector<int>& cold_experts,
        const std::vector<std::vector<int32_t>>& exp_rows,
        const std::vector<std::vector<float>>& exp_wts,
        float* y_out_f32
    );

private:
    struct Phase1Unit {
        int task_idx = 0;
        int blk = 0; // 128-output block in [0..inter/128)
        int is_w3 = 0; // 0 = w1 (gate), 1 = w3 (up)
    };

    void worker_loop(int tid, int pin_cpu);
    void execute_batch_worker(int tid);

    int n_threads_ = 0;
    std::vector<std::thread> threads_;

    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> job_epoch_{0};
    std::atomic<int> sleepers_{0};
    std::atomic<bool> batch_done_{true};
    std::atomic<bool> waiter_sleeping_{false};
    bool in_flight_ = false;

    // 5-phase lock-free worker barriers (0:prep13, 1:w1/w3, 2:swiglu+prep2, 3:w2, 4:accum)
    std::atomic<int> phase_next_[5] = {};
    std::atomic<int> phase_done_[5] = {};

    // Active batch descriptor (read-only by workers once job_epoch_ is published)
    std::vector<Tp4ColdShardTask> tasks_;
    std::vector<size_t> task_slot_off_;   // prefix sum of task[j].M
    std::vector<int> task_inter_;         // inter_features per task
    std::vector<size_t> task_gu_off_;     // float offset into yg_/yu_ per task (M * inter)
    std::vector<size_t> task_xd_off_;     // float offset into xd_ per task (M * inter * 2)
    std::vector<size_t> task_sd_off_;     // float offset into sd_ per task (M * (inter/128))
    std::vector<Phase1Unit> p1_units_;    // (task, blk, w1|w3) for 2x Phase-1 parallelism
    std::vector<Phase1Unit> p1b_units_;   // (task, blk, 0) for SwiGLU + w2 prep
    int n_slots_ = 0;
    int batch_T_ = 0;
    int batch_H_ = 0;
    float batch_swiglu_limit_ = 10.0f;
    bool batch_accumulate_ = false;
    const half* batch_x_f16_ = nullptr;
    const float* batch_x_f32_ = nullptr;  // used by legacy run_cold_experts
    float* batch_y_out_f32_ = nullptr;

    // Persistent scratch buffers (zero runtime heap churn after warmup)
    std::vector<float> xg_; // [n_slots, H * 2] permuted w1 inputs
    std::vector<float> xu_; // [n_slots, H * 2] permuted w3 inputs
    std::vector<float> sg_; // [n_slots] sum(xt) for AFFINE fixup
    std::vector<float> su_; // [n_slots] sum(xt) for AFFINE fixup
    std::vector<float> yg_; // sum_j (M_j * inter_j) gate outputs
    std::vector<float> yu_; // sum_j (M_j * inter_j) up outputs
    std::vector<float> xd_; // sum_j (M_j * inter_j * 2) permuted w2 inputs
    std::vector<float> sd_; // sum_j (M_j * (inter_j / 128)) per-block sum(xt)
    std::vector<float> yd_; // [n_slots, H] expert outputs before weighted sum
};

} // namespace dsv41
} // namespace hf
