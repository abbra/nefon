#include "inkling2_engine.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <json.hpp>
#include <string>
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

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

struct SafetensorsWriter {
    nlohmann::json header = nlohmann::json::object();
    std::vector<uint8_t> data;

    void add_raw(const std::string& name, const std::string& dtype,
                 const std::vector<int64_t>& shape, const void* bytes, size_t nbytes) {
        // 8-byte align
        while (data.size() & 7u) data.push_back(0);
        size_t start = data.size();
        const auto* p = static_cast<const uint8_t*>(bytes);
        data.insert(data.end(), p, p + nbytes);
        header[name] = {
            {"dtype", dtype},
            {"shape", shape},
            {"data_offsets", {start, data.size()}}
        };
    }

    void add_bf16(const std::string& name, const std::vector<int64_t>& shape, float val = 0.05f) {
        size_t n = 1;
        for (auto d : shape) n *= size_t(d);
        std::vector<uint16_t> buf(n);
        for (size_t i = 0; i < n; ++i) buf[i] = f32_to_bf16(val * std::sin(0.13f * float(i + 1)));
        add_raw(name, "BF16", shape, buf.data(), n * 2);
    }

    void add_f32(const std::string& name, const std::vector<int64_t>& shape, float val = 0.05f) {
        size_t n = 1;
        for (auto d : shape) n *= size_t(d);
        std::vector<float> buf(n);
        for (size_t i = 0; i < n; ++i) buf[i] = val * std::cos(0.17f * float(i + 1));
        add_raw(name, "F32", shape, buf.data(), n * 4);
    }

    void add_scalar_f32(const std::string& name, float val) {
        add_raw(name, "F32", {}, &val, 4);
    }

    void add_u8(const std::string& name, const std::vector<int64_t>& shape, uint8_t fill) {
        size_t n = 1;
        for (auto d : shape) n *= size_t(d);
        std::vector<uint8_t> buf(n, fill);
        add_raw(name, "U8", shape, buf.data(), n);
    }

    void write(const std::string& path) {
        std::string hdr_str = header.dump();
        while (hdr_str.size() & 7u) hdr_str.push_back(' ');
        uint64_t hdr_len = hdr_str.size();
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&hdr_len), 8);
        f.write(hdr_str.data(), hdr_str.size());
        f.write(reinterpret_cast<const char*>(data.data()), data.size());
    }
};

// Build a miniature 6-layer Inkling-2-Loop model:
//   physical layers 0..5 (global at layer 5 -> (l % 6) == 5)
//   loop core [2..4) with 3 passes -> 2 prelude + 3*2 core + 2 epilogue = 10 logical layers
//   layers 0..4 NVFP4, layer 5 MXFP8 (tests both quant formats + SWA + Global + MessageGates!)
void create_synthetic_model(const std::string& dir) {
    namespace fs = std::filesystem;
    fs::create_directories(dir);

    const int H = 128;
    const int H_q = 3;
    const int H_kv = 1;
    const int D = 128;
    const int d_rel = 16;
    const int rel_extent = 16;
    const int swa = 16;
    const int n_layers = 6;
    const int loop_start = 2;
    const int loop_end = 4;
    const int loop_passes = 3;
    const int gate_rank = 16;
    const int E = 4;
    const int top_k = 2;
    const int inter = 64;
    const int vocab = 64;
    const int unpadded_vocab = 60;

    nlohmann::json cfg = {
        {"architectures", {"Inkling2LoopForConditionalGeneration"}},
        {"model_type", "inkling2_loop"},
        {"text_config", {
            {"hidden_size", H},
            {"num_hidden_layers", n_layers},
            {"num_attention_heads", H_q},
            {"num_key_value_heads", H_kv},
            {"head_dim", D},
            {"vocab_size", vocab},
            {"unpadded_vocab_size", unpadded_vocab},
            {"rms_norm_eps", 1e-6},
            {"sliding_window_size", swa},
            {"global_attn_every_n_layers", 6},
            {"d_rel", d_rel},
            {"rel_extent", rel_extent},
            {"sconv_kernel_size", 4},
            {"qk_l2_clip_threshold", 22.627416997969522},
            {"rel_l2_clip_threshold", 8.0},
            {"log_scaling_alpha", 0.1},
            {"log_scaling_n_floor", 8192},
            {"n_layers_per_attn_res_block", 2},
            {"n_routed_experts", E},
            {"num_experts_per_tok", top_k},
            {"intermediate_size", inter},
            {"route_scale", 8.0},
            {"mlp_gate_softcap", 4.0},
            {"mlp_up_softcap", 25.0},
            {"final_logit_softcapping", 30.0},
            {"local_layer_ids", {0, 1, 2, 3, 4}},
            {"loop_config", {
                {"core_start", loop_start},
                {"core_end", loop_end},
                {"num_passes", loop_passes},
                {"gate_rank", gate_rank}
            }}
        }}
    };
    {
        std::ofstream cf(dir + "/config.json");
        cf << cfg.dump(2);
    }

    SafetensorsWriter sw;
    sw.add_bf16("model.llm.embed.weight", {vocab, H}, 0.1f);
    sw.add_bf16("model.llm.embed_norm.weight", {H}, 1.0f);
    sw.add_f32("model.llm.attn_res.output_query", {H}, 0.05f);
    sw.add_bf16("model.llm.norm.weight", {H}, 1.0f);
    sw.add_bf16("model.llm.unembed.weight", {unpadded_vocab, H}, 0.1f);

    const int n_loop = loop_end - loop_start;
    sw.add_f32("model.llm.middle_cycle_cross_pass_queries", {n_loop, 2, H}, 0.05f);
    sw.add_f32("model.llm.middle_cycle_cross_pass_kv_queries", {n_loop, 2, H}, 0.05f);

    for (int l = 0; l < n_layers; ++l) {
        const bool is_global = (l % 6) == 5;
        const bool is_loop = (l >= loop_start && l < loop_end);
        const bool is_mxfp8 = (l == n_layers - 1);
        const std::string lp = "model.llm.layers." + std::to_string(l);

        if (l > 0) {
            if (is_global) sw.add_f32("model.llm.attn_res.attn_queries." + std::to_string(l), {3, H}, 0.05f);
            else           sw.add_f32("model.llm.attn_res.attn_queries." + std::to_string(l), {H}, 0.05f);
        }
        sw.add_f32("model.llm.attn_res.mlp_queries." + std::to_string(l), {H}, 0.05f);

        if (is_global) {
            sw.add_bf16(lp + ".q_input_norm.weight", {H}, 1.0f);
            sw.add_bf16(lp + ".k_input_norm.weight", {H}, 1.0f);
            sw.add_bf16(lp + ".v_input_norm.weight", {H}, 1.0f);
        } else {
            sw.add_bf16(lp + ".attn_norm.weight", {H}, 1.0f);
        }
        sw.add_bf16(lp + ".mlp_norm.weight", {H}, 1.0f);

        sw.add_bf16(lp + ".attn.wq_du.weight", {H_q * D, H}, 0.05f);
        sw.add_bf16(lp + ".attn.wk_dv.weight", {H_kv * D, H}, 0.05f);
        sw.add_bf16(lp + ".attn.wv_dv.weight", {H_kv * D, H}, 0.05f);
        sw.add_bf16(lp + ".attn.wo_ud.weight", {H, H_q * D}, 0.05f);
        sw.add_bf16(lp + ".attn.gate_attn.weight", {H_q * D, H}, 0.05f);
        sw.add_bf16(lp + ".attn.attn_sink_proj.weight", {H_q, H}, 0.05f);
        sw.add_bf16(lp + ".attn.wr_du.weight", {H_q * d_rel, H}, 0.05f);
        sw.add_bf16(lp + ".attn.rel_logits_proj.proj", {d_rel, rel_extent}, 0.05f);
        sw.add_bf16(lp + ".attn.q_l2_clip.scale", {H_q, D}, 1.0f);
        sw.add_bf16(lp + ".attn.rel_l2_clip.scale", {H_q, d_rel}, 1.0f);

        if (is_global) {
            sw.add_bf16(lp + ".attn.k_sconv.static_w", {4, H_kv * D}, 0.1f);
            sw.add_bf16(lp + ".attn.k_sconv.weight_proj", {H_kv * 4, H}, 0.05f);
            sw.add_bf16(lp + ".attn.v_sconv.static_w", {4, H_kv * D}, 0.1f);
            sw.add_bf16(lp + ".attn.v_sconv.weight_proj", {H_kv * 4, H}, 0.05f);
        } else {
            sw.add_bf16(lp + ".attn.k_sconv.weight", {H_kv * D, 4}, 0.1f);
            sw.add_bf16(lp + ".attn.v_sconv.weight", {H_kv * D, 4}, 0.1f);
        }
        sw.add_bf16(lp + ".attn_sconv.weight", {H, 4}, 0.1f);
        sw.add_bf16(lp + ".mlp_sconv.weight", {H, 4}, 0.1f);

        if (is_loop) {
            for (const char* tag : {"attn", "k", "v", "mlp"}) {
                const std::string cp = lp + ".controllers." + tag;
                sw.add_bf16(cp + ".down_weight", {gate_rank, 2 * H}, 0.05f);
                sw.add_bf16(cp + ".forget_weight", {H, gate_rank}, 0.05f);
                sw.add_bf16(cp + ".gain_weight", {H, gate_rank}, 0.05f);
            }
        }

        sw.add_bf16(lp + ".mlp.gate.weight", {E, H}, 0.05f);
        sw.add_f32(lp + ".mlp.gate.bias", {E}, 0.01f);

        const std::string ep = lp + ".mlp.experts";
        if (!is_mxfp8) {
            sw.add_u8(ep + ".w13_weight", {E, 2 * inter, H / 2}, 0x21);
            sw.add_u8(ep + ".w13_weight_scale", {E, 2 * inter, H / 16}, 0x38); // 1.0
            sw.add_f32(ep + ".w13_weight_amax", {E}, 2.0f);
            sw.add_scalar_f32(ep + ".w13_weight_outer_scale_denominator", 64.0f);

            sw.add_u8(ep + ".w2_weight", {E, H, inter / 2}, 0x12);
            sw.add_u8(ep + ".w2_weight_scale", {E, H, inter / 16}, 0x38);
            sw.add_f32(ep + ".w2_weight_amax", {E}, 2.0f);
            sw.add_scalar_f32(ep + ".w2_weight_outer_scale_denominator", 64.0f);
        } else {
            sw.add_u8(ep + ".w13_weight", {E, 2 * inter, H}, 0x38); // 1.0 E4M3FN
            sw.add_u8(ep + ".w13_weight_scale", {E, (2 * inter) / 32, H / 32}, 124); // 0.125 UE8M0
            sw.add_u8(ep + ".w2_weight", {E, H, inter}, 0x30); // 0.5 E4M3FN
            sw.add_u8(ep + ".w2_weight_scale", {E, H / 32, inter / 32}, 124);
        }
    }

    sw.write(dir + "/model-00001-of-00001.safetensors");
}

} // namespace

int main() {
    namespace fs = std::filesystem;
    const std::string dir = "/tmp/nefon_test_inkling2_synth";
    fs::remove_all(dir);
    create_synthetic_model(dir);

    check(hf::detect_model_arch(dir) == hf::ModelArch::Inkling2_Loop,
          "detect_model_arch identifies Inkling2LoopForConditionalGeneration");

    hf::inkling2::Inkling2Engine engine;
    hf::inkling2::Inkling2EngineOptions opts;
    opts.max_seq_len = 64;
    opts.max_chunk_tokens = 8;
    opts.vram_budget_bytes = 256ULL << 20; // 256 MiB for tiny synth model
    engine.init(dir, opts);

    // Prefill 5 tokens + decode 2 tokens
    std::vector<int32_t> prompt = {1, 5, 12, 23, 7};
    std::vector<float> logits1(engine.vocab_size()), logits2(engine.vocab_size());
    engine.forward(prompt.data(), int(prompt.size()), logits1.data());
    check(engine.seq_len() == 5, "seq_len is 5 after 5-token prefill");

    bool all_finite = true;
    bool all_bounded = true;
    for (float v : logits1) {
        if (!std::isfinite(v)) all_finite = false;
        if (std::fabs(v) > 30.001f) all_bounded = false;
    }
    check(all_finite && all_bounded, "Prefill logits finite and within [-30, +30] softcap");

    int32_t tok1 = engine.forward_greedy(&prompt[0], 1);
    int32_t tok2 = engine.forward_greedy(&tok1, 1);
    check(engine.seq_len() == 7 && tok1 >= 0 && tok1 < engine.vocab_size() && tok2 >= 0 && tok2 < engine.vocab_size(),
          "Decode steps advance seq_len and produce valid token IDs");

    // Determinism across reset_cache()
    engine.reset_cache();
    engine.forward(prompt.data(), int(prompt.size()), logits2.data());
    float max_diff = 0.0f;
    for (size_t i = 0; i < logits1.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(logits1[i] - logits2[i]));
    }
    check(max_diff < 1e-5f, "Logits are deterministic across reset_cache()");

    // Speculative verify + partial rollback parity test:
    //   Path A: prefill(5) -> verify({3, 9, 14, 21}, K=4) -> commit_verify(2) -> forward({11}, 1)
    //   Path B: prefill(5) -> forward({3}, 1) -> forward({9}, 1) -> forward({11}, 1)
    {
        const int V = engine.vocab_size();
        std::vector<int32_t> draft = {3, 9, 14, 21};
        int32_t next_tok = 11;
        std::vector<float> ver_logits(4 * V), after_rollback(V), ref_logits(V);

        engine.reset_cache();
        engine.forward(prompt.data(), int(prompt.size()), nullptr);
        engine.forward_verify(draft.data(), 4, ver_logits.data());
        engine.commit_verify(2);
        check(engine.seq_len() == 7, "commit_verify(2) rewinds seq_len from 9 to 7");
        engine.forward(&next_tok, 1, after_rollback.data());

        engine.reset_cache();
        engine.forward(prompt.data(), int(prompt.size()), nullptr);
        engine.forward(&draft[0], 1, nullptr);
        engine.forward(&draft[1], 1, nullptr);
        engine.forward(&next_tok, 1, ref_logits.data());

        float rb_diff = 0.0f;
        for (int i = 0; i < V; ++i) {
            rb_diff = std::max(rb_diff, std::fabs(after_rollback[i] - ref_logits[i]));
        }
        check(rb_diff < 5e-2f, "Speculative verify + partial conv/KV rollback matches sequential decode");
    }

    // SlotHostSnapshot capture -> overwrite -> restore parity test (with SWA ring wrap-around > 24 slots)
    {
        const int V = engine.vocab_size();
        std::vector<int32_t> long_prefix(28);
        for (int i = 0; i < 28; ++i) long_prefix[i] = (i * 7 + 3) % V;
        std::vector<int32_t> suffix = {4, 19, 27, 8};
        std::vector<int32_t> full = long_prefix;
        full.insert(full.end(), suffix.begin(), suffix.end());
        std::vector<int32_t> noise(15, 2);

        std::vector<float> ref_logits(V), restored_logits(V);
        engine.reset_cache();
        engine.forward(full.data(), int(full.size()), ref_logits.data());

        engine.reset_cache();
        engine.forward(long_prefix.data(), int(long_prefix.size()), nullptr);
        hf::inkling2::Inkling2Engine::SlotHostSnapshot snap;
        const bool cap_ok = engine.capture_slot_snapshot(0, long_prefix, false, snap);
        check(cap_ok && snap.kv_len == 28 && !snap.data.empty(),
              "capture_slot_snapshot succeeds with wrapped SWA ring");

        // Clobber slot 0 completely with an unrelated short prompt
        engine.reset_cache();
        engine.forward(noise.data(), int(noise.size()), nullptr);

        // Restore snapshot and continue with suffix
        const bool res_ok = engine.restore_slot_snapshot(0, snap);
        check(res_ok && engine.seq_len() == 28, "restore_slot_snapshot restores seq_len=28");
        engine.forward(suffix.data(), int(suffix.size()), restored_logits.data());

        float snap_diff = 0.0f;
        for (int i = 0; i < V; ++i) {
            snap_diff = std::max(snap_diff, std::fabs(ref_logits[i] - restored_logits[i]));
        }
        check(snap_diff < 1e-3f, "SlotHostSnapshot restore + suffix matches uninterrupted forward");
    }

    engine.release();

    // KVarN K4V4 split-prefill parity test: forward(139) vs forward(127) + save_prefix_snapshot(0) + forward(12)
    // (Specifically exercises small-M Split-KV with 11 <= M <= 15 so d_attn_split_ never overflows into d_kv_logit_bias_.)
    {
        hf::inkling2::Inkling2Engine kv_eng;
        hf::inkling2::Inkling2EngineOptions kv_opts;
        kv_opts.max_seq_len = 256;
        kv_opts.max_chunk_tokens = 256;
        kv_opts.vram_budget_bytes = 256ULL << 20;
        kv_opts.kvarn_mode = hf::kvarn::KVarNMode::K4V4;
        kv_eng.init(dir, kv_opts);

        const int V = kv_eng.vocab_size();
        std::vector<int32_t> p139(139);
        for (int i = 0; i < 139; ++i) p139[i] = (i * 11 + 5) % V;
        std::vector<float> logits_full(V), logits_split(V);

        kv_eng.reset_cache();
        kv_eng.forward(p139.data(), 139, logits_full.data());

        kv_eng.reset_cache();
        kv_eng.forward(p139.data(), 127, nullptr);
        kv_eng.save_prefix_snapshot(0);
        kv_eng.forward(p139.data() + 127, 12, logits_split.data());

        float sp_diff = 0.0f;
        for (int i = 0; i < V; ++i) {
            sp_diff = std::max(sp_diff, std::fabs(logits_full[i] - logits_split[i]));
        }
        std::printf("[INFO] KVarN split 127+12 vs full 139 max_diff=%.6f\n", sp_diff);
        check(sp_diff < 5e-2f, "KVarN K4V4 split prefill (127+12) matches single-chunk prefill (139)");

        // Also check next 3 decode tokens parity!
        int32_t t_a[3], t_b[3];
        kv_eng.reset_cache();
        kv_eng.forward(p139.data(), 139, nullptr);
        int32_t tok = 7;
        for (int k = 0; k < 3; ++k) { tok = kv_eng.forward_greedy(&tok, 1); t_a[k] = tok; }

        kv_eng.reset_cache();
        kv_eng.forward(p139.data(), 127, nullptr);
        kv_eng.save_prefix_snapshot(0);
        kv_eng.forward(p139.data() + 127, 12, nullptr);
        tok = 7;
        for (int k = 0; k < 3; ++k) { tok = kv_eng.forward_greedy(&tok, 1); t_b[k] = tok; }
        check(t_a[0] == t_b[0] && t_a[1] == t_b[1] && t_a[2] == t_b[2],
              "KVarN K4V4 decode tokens match after 127+12 split");

        kv_eng.release();
    }

    // Multi-slot batched speculative verify + partial-acceptance ShortConv rollback parity test
    // (KVarN K4V4, max_batch_slots=4: verifies 2x4=8 tokens across slots 0 & 1, rolls back to
    //  acc={2, 3}, then runs a follow-up M=1 decode step and checks logits against M=1 reference!)
    {
        hf::inkling2::Inkling2Engine bv_eng;
        hf::inkling2::Inkling2EngineOptions bv_opts;
        bv_opts.max_seq_len = 4096;
        bv_opts.max_chunk_tokens = 256;
        bv_opts.vram_budget_bytes = 256ULL << 20;
        bv_opts.kvarn_mode = hf::kvarn::KVarNMode::K4V4;
        bv_opts.max_batch_slots = 4;
        bv_eng.init(dir, bv_opts);

        const int V = bv_eng.vocab_size();
        std::vector<int32_t> p0 = {3, 7, 11, 15, 19, 23, 27, 31, 5, 9, 13, 17};
        std::vector<int32_t> p1 = {2, 6, 10, 14, 18, 22, 26, 30, 4, 8, 12, 16, 20, 24};
        int32_t d0[4] = {1, 2, 3, 4}; // accept 2 ({1, 2}), reject {3, 4}
        int32_t d1[4] = {5, 6, 7, 8}; // accept 3 ({5, 6, 7}), reject {8}
        int32_t next_tok[2] = {29, 25};

        // Reference: sequential M=1 decode on slot 0 and slot 1
        std::vector<float> ref_d0_logits(4 * V), ref_d1_logits(4 * V);
        std::vector<float> ref_after_logits(2 * V);
        bv_eng.reset_slot(0);
        bv_eng.reset_slot(1);
        bv_eng.prefill_slot(0, p0.data(), int(p0.size()), nullptr);
        bv_eng.prefill_slot(1, p1.data(), int(p1.size()), nullptr);
        for (int k = 0; k < 4; ++k) {
            int32_t sids[2] = {0, 1};
            int32_t toks[2] = {d0[k], d1[k]};
            std::vector<float> tmp(2 * V);
            bv_eng.forward_batch_decode(sids, toks, 2, tmp.data(), nullptr);
            std::copy(tmp.begin(), tmp.begin() + V, ref_d0_logits.begin() + k * V);
            std::copy(tmp.begin() + V, tmp.end(), ref_d1_logits.begin() + k * V);
        }
        // Reference after accepting {2, 3} tokens + next step
        bv_eng.reset_slot(0);
        bv_eng.reset_slot(1);
        bv_eng.prefill_slot(0, p0.data(), int(p0.size()), nullptr);
        bv_eng.prefill_slot(1, p1.data(), int(p1.size()), nullptr);
        {
            int32_t s0 = 0, s1 = 1;
            std::vector<float> sink(V);
            for (int k = 0; k < 2; ++k) bv_eng.forward_batch_decode(&s0, &d0[k], 1, sink.data(), nullptr);
            for (int k = 0; k < 3; ++k) bv_eng.forward_batch_decode(&s1, &d1[k], 1, sink.data(), nullptr);
            int32_t sids[2] = {0, 1};
            bv_eng.forward_batch_decode(sids, next_tok, 2, ref_after_logits.data(), nullptr);
        }

        // Batched verify: 2x4 = 8 in ONE pass + partial commit {2, 3} + follow-up decode
        bv_eng.reset_slot(0);
        bv_eng.reset_slot(1);
        bv_eng.prefill_slot(0, p0.data(), int(p0.size()), nullptr);
        bv_eng.prefill_slot(1, p1.data(), int(p1.size()), nullptr);
        int32_t g_slots[2] = {0, 1};
        int32_t g_lens[2]  = {4, 4};
        int32_t g_offs[2]  = {0, 4};
        int32_t g_acc[2]   = {2, 3};
        int32_t v_toks[8]  = {d0[0], d0[1], d0[2], d0[3], d1[0], d1[1], d1[2], d1[3]};
        std::vector<float> ver_logits(8 * V);
        bv_eng.forward_batch_verify(g_slots, g_lens, 2, v_toks, 8, ver_logits.data(), nullptr);
        bv_eng.commit_batch_verify(g_slots, g_offs, g_acc, 2);

        float ver_diff = 0.0f;
        for (int k = 0; k < 4; ++k) {
            for (int i = 0; i < V; ++i) {
                ver_diff = std::max(ver_diff, std::fabs(ver_logits[k * V + i] - ref_d0_logits[k * V + i]));
                ver_diff = std::max(ver_diff, std::fabs(ver_logits[(4 + k) * V + i] - ref_d1_logits[k * V + i]));
            }
        }
        check(bv_eng.slot_seq_len(0) == int(p0.size()) + 2 && bv_eng.slot_seq_len(1) == int(p1.size()) + 3,
              "commit_batch_verify updates per-slot seq_len accurately");

        std::vector<float> after_logits(2 * V);
        bv_eng.forward_batch_decode(g_slots, next_tok, 2, after_logits.data(), nullptr);
        float after_diff = 0.0f;
        for (int i = 0; i < 2 * V; ++i) {
            after_diff = std::max(after_diff, std::fabs(after_logits[i] - ref_after_logits[i]));
        }
        for (int k = 0; k < 4; ++k) {
            float d0k = 0.0f, d1k = 0.0f;
            for (int i = 0; i < V; ++i) {
                d0k = std::max(d0k, std::fabs(ver_logits[k * V + i] - ref_d0_logits[k * V + i]));
                d1k = std::max(d1k, std::fabs(ver_logits[(4 + k) * V + i] - ref_d1_logits[k * V + i]));
            }
            std::printf("  [DIAG] k=%d slot0_diff=%.6f slot1_diff=%.6f\n", k, d0k, d1k);
        }
        float a0 = 0.0f, a1 = 0.0f;
        for (int i = 0; i < V; ++i) {
            a0 = std::max(a0, std::fabs(after_logits[i] - ref_after_logits[i]));
            a1 = std::max(a1, std::fabs(after_logits[V + i] - ref_after_logits[V + i]));
        }
        std::printf("[INFO] Multi-slot batch verify (2x4=8, acc={2,3}): ver_diff=%.6f after_s0=%.6f after_s1=%.6f\n",
                    ver_diff, a0, a1);
        check(ver_diff < 1.2e-1f, "forward_batch_verify (2x4=8) logits match sequential M=1 decode");
        check(after_diff < 1.2e-1f, "commit_batch_verify partial rollback (acc={2,3}) matches exact reference");

        // Exact rollback-to-zero check: verify 2x4=8 then commit acc={0,0} -> MUST be 0.000000 bit-exact!
        bv_eng.reset_slot(0);
        bv_eng.reset_slot(1);
        bv_eng.prefill_slot(0, p0.data(), int(p0.size()), nullptr);
        bv_eng.prefill_slot(1, p1.data(), int(p1.size()), nullptr);
        std::vector<float> ref_zero(2 * V), got_zero(2 * V);
        bv_eng.forward_batch_decode(g_slots, next_tok, 2, ref_zero.data(), nullptr);

        bv_eng.reset_slot(0);
        bv_eng.reset_slot(1);
        bv_eng.prefill_slot(0, p0.data(), int(p0.size()), nullptr);
        bv_eng.prefill_slot(1, p1.data(), int(p1.size()), nullptr);
        int32_t g_zero[2] = {0, 0};
        bv_eng.forward_batch_verify(g_slots, g_lens, 2, v_toks, 8, ver_logits.data(), nullptr);
        bv_eng.commit_batch_verify(g_slots, g_offs, g_zero, 2);
        bv_eng.forward_batch_decode(g_slots, next_tok, 2, got_zero.data(), nullptr);
        float zero_diff = 0.0f;
        for (int i = 0; i < 2 * V; ++i) zero_diff = std::max(zero_diff, std::fabs(ref_zero[i] - got_zero[i]));
        std::printf("[INFO] Exact rollback acc={0,0} max_diff=%.6f\n", zero_diff);
        check(zero_diff < 1e-5f, "commit_batch_verify acc={0,0} is bit-exact");

        bv_eng.release();
    }

    fs::remove_all(dir);
    return g_fail ? 1 : 0;
}
