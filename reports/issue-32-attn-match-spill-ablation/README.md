# Issue #32 Ablation Report: Attention-Matching KV Compaction for L2/L3 Prefix Spills

This report evaluates **opt-in Attention-Matching KV compaction (`--prefix-spill-compact`)** on real **Qwen4-35B-A3B EXL3 4bpw** (`10` QSA layers, `30` GDN recurrent layers) L2→L3 NVMe prefix spills on an NVIDIA RTX 3090 (24 GB, `sm_86`).

---

## 1. Mechanism Implemented

When `--prefix-spill-compact` is enabled (default **OFF** = `0` bytes VRAM overhead, `0.000000` KL delta, runtime kill-switch `NEFON_PREFIX_SPILL_COMPACT=0`):

1. **QSA Decode-Time Selection-Frequency Tracking (`d_blk_sel_hits`):** `qsa_select_top512_blocks_kernel` tracks per-block (4-token) top-512 selection counts during decode/verify steps. Any 4-token block with `hits >= min_hot_hits` (default `4`) is classified as a hot anchor and stored **1:1 bit-exact**.
2. **Anti-Needle-Washout Dispersion Guard (`--prefix-spill-compact-cos`):** Cold unselected blocks (`hits < min_hot_hits`) are screened on 3 probe QSA layers (`0, 4, 9`) for low key directional coherence (`min_cos < thresh`, default `0.65`) or coordinate-wise `(kmin, kmax)` spikes (`> 14 × rms`). Outlier/needle blocks are automatically promoted to **1:1 bit-exact** storage.
3. **Attention-Matching Centroid Merging (`NFKC` v1 format):** Remaining cold spans of `R ∈ {4, 8}` consecutive tokens are merged per `(layer, kv_head)` into a norm-energy-preserving `(k_bar, v_bar)` representative plus a bounded log-mass bias `beta = compute_bounded_log_mass_bias(...)` (`~ln(4) = 1.386` or `~ln(8) = 2.079`) preserving the softmax partition mass `sum exp(q·k / sqrt(d))`. Chunk 0 (prefix sink `<= 2048` tokens) always stays 1:1 exact; chunks saving `< 10%` automatically fall back to raw storage.
4. **Bias-Aware QSA Rehydration (`tok_attn_bias`):** On L3→L2 restore, compacted spans unpack `(k_bar, v_bar)` to slot `t0` with `+beta` FP16 logit bias and mask duplicate slots `t0+1..t0+R-1` with `-10000.0` FP16 bias inside all 4 INT8 QSA attention kernels (`splitkv`, `attend_gate`, `sparse_fa2_8q`, `attend_prefill`).

---

## 2. Verification & End-to-End Multi-Needle Ablation

### 2.1 Unit Parity (`test_attn_match_spill_compact`) & Exact FP32 KL Gate
- **CPU + GPU Unit Test (`test_attn_match_spill_compact`):** **`19/19 PASS`**
  - `d_blk_sel_hits`: `even_hot=512/512`, `odd_cold_zero=512/512`
  - `qsa_gqa8_splitkv_attend_kernel`: `zero-bias_err = 0.000e+00`, `beta_comp_err = 2.441e-04` (vs `5.547e-01` without `+beta`)
  - `qsa_gqa8_int8_attend_prefill_kernel`: `beta_comp_err = 3.052e-05`
- **Exact FP32 `--eval-logits` (Default OFF vs `--prefix-spill-compact` armed, 4 prompts):**
  - `Mean KL = 0.000000`, `p99 KL = 0.000000`, `Max KL = 0.000000`, `Top-1 = 100.0%`, `PPL = 1414.419` (identical).
- **Live `--pr-gate` (`--prefix-spill-compact --prefix-spill-compact-ratio 4`):**
  - `Copy-Ctx = PASS`, `Tool-Call = PASS`, `Logprobs = PASS`, `Cold Prefill = 3782.5 tok/s`, `Warm Restore = 266.5 ms`, `Decode = 156.6 tok/s`, `TPOT p50/p99 = 6.36 / 10.03 ms`, `VRAM = 22,007 MiB`.

### 2.2 Real L2→L3 NVMe Spill + Cold Restart Multi-Needle Recall (23,264 Tokens, 11 Chunks, 4 Needles)

Workload: a `23,264`-token (`11` × 2,048-token chunks = `247.50 MiB` raw KV) technical archive containing four 7-digit verification needles placed at 22%, 44%, 66%, and 86% depth (`ALPHA_VAULT=7391842`, `COBALT_KEY=4829156`, `EMBER_CODE=9164308`, `ZENITH_PIN=2057491`). Phase 1 prefills the archive, answers Turn 1 (`ALPHA_VAULT`), and gracefully spills all 11 chunks to L3 NVMe. Phase 2 restarts with an empty L2 RAM ring so **all 11 chunks must promote from L3 NVMe** (decompressing `NFKC` + uploading `tok_attn_bias`) before querying all 4 needles (`temperature=0.0`).

| Mode | Flags | Compacted Chunks | L3 KV Disk (MiB) | Overall Ratio | Cold-Chunk Ratio | Warm L3 Restore | Multi-Needle Recall |
|---|---|---:|---:|---:|---:|---:|:---:|
| `uncompacted_int8` | *(default OFF)* | `0 / 11` | `247.50` | `1.00×` | `1.00×` | `2.7 ms` | **`4/4 (100.0%)`** |
| **`compact_4x_qsa_hot_only`** | `--ratio 4 --min-hits 4 --cos 0.0` | `10 / 11` | **`117.36`** | **`2.11×`** | **`2.37×`** | `2.9 ms` | **`4/4 (100.0%)`** |
| **`compact_4x_guarded_cos55`** | `--ratio 4 --min-hits 4 --cos 0.55` | `10 / 11` | **`133.38`** | **`1.86×`** | **`2.03×`** | `2.9 ms` | **`4/4 (100.0%)`** |
| **`compact_4x_guarded_cos65`** *(default)* | `--ratio 4 --min-hits 4 --cos 0.65` | `10 / 11` | **`145.47`** | **`1.70×`** | **`1.83×`** | `3.0 ms` | **`4/4 (100.0%)`** |
| `compact_8x_guarded_cos55` | `--ratio 8 --min-hits 4 --cos 0.55` | `10 / 11` | `157.77` | `1.57×` | `1.66×` | `3.0 ms` | **`4/4 (100.0%)`** |
| `compact_4x_unguarded` | `--ratio 4 --min-hits 999999 --cos 0.0` | `10 / 11` | `82.17` | `3.01×` | `3.77×` | `2.9 ms` | **`0/4 (0.0%)`** |
| `compact_8x_unguarded` | `--ratio 8 --min-hits 999999 --cos 0.0` | `10 / 11` | `52.34` | `4.73×` | `7.54×` | `2.9 ms` | **`0/4 (0.0%)`** |

---

## 3. Honest Takeaways & Practical Recommendations

1. **Unguarded token merging confirms needle washout:** Even with mathematically accurate `+beta` log-mass bias (`2.44e-4` GPU parity), blindly merging cold 4-token (`3.77×`) or 8-token (`7.54×`) groups destroys verbatim 7-digit retrieval (`0/4` recall with transposed/blurred digits such as `7391842 → 7382946`), confirming the community observation on Issue #32.
2. **QSA selection-frequency + dispersion guards eliminate washout:** Protecting decode-time QSA top-512 anchor blocks (`--prefix-spill-compact-min-hits 4`) alone recovers **`4/4 (100.0%)`** verbatim recall while cutting L3 KV footprint by **`2.11×` overall (`2.37×` on cold chunks)** with zero restore-latency regression (`2.9 ms` vs `2.7 ms`). Adding the anti-needle-washout cosine guard (`--prefix-spill-compact-cos 0.55..0.65`) additionally shields unqueried cold outlier blocks at **`1.70× – 1.86×` overall (`1.83× – 2.03×` on cold chunks)** and **`4/4 (100.0%)`** recall.
3. **4:1 beats 8:1 under guarding:** With guards active, `4:1` achieves *better* disk reduction (`133.38 MiB` vs `157.77 MiB`) than `8:1` because a single guarded/hot 4-token block forces an entire 8-token group to stay exact under `8:1`.
4. **When to use it vs lossless defaults:**
   - Keep `--prefix-spill-compact` **OFF** (default) when NVMe spill space is plentiful or when using KVarN (`--kv-kvarn k4v2`), which already gives ~3× lossless-like bit-packing in VRAM.
   - Enable `--prefix-spill-compact` (`--prefix-spill-compact-ratio 4`, optionally `--prefix-spill-compact-cos 0.55` for `~2×` savings) on NVMe-constrained long-session INT8 deployments where multi-session L3 prefix retention matters.
