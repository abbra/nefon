# Hardware & Quality Report: `DeepSeek-V4.1-Flash-1214 Antigravity v6` on 4× RTX 3090 (`TP=4`)

Full quality, throughput, visual-audit, and reproducibility report for **[`catonooka/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Antigravity-v6`](https://huggingface.co/catonooka/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Antigravity-v6)** served natively on **`nefon-serve` (`v0.7.0+`, CUDA TP=4, zero Python runtime)**.

> **Upstream Attribution:** Built on the frozen 543B MoE checkpoint & FP8 Engram tables by **[DeepSeek AI](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** and the `EXL3 v3 2.9 bpw` quantization by **[Mia-AiLab](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw)** (`0` bytes of the 41 base shards modified). All base shards, Engram tables, permanent L20–L39 Hessian-EXL3 weight edits, and zero-loss V6 sidecars are bundled together in the all-in-one Hugging Face repository above.

---

## 1. Rig & Production Launch Configuration

| Component | Details |
| :--- | :--- |
| **GPUs** | 4× NVIDIA GeForce RTX 3090 (24 GB each, `sm_86`, `94.24 GiB` aggregate VRAM) — power caps `250 / 250 / 135–200 / 250 W` (GPU 2 on PCIe Gen3 riser) |
| **CPU & Board** | AMD Threadripper PRO (32 cores, `performance` governor), ASUS Pro WS WRX80E-SAGE SE WIFI |
| **Host RAM** | 256 GB DDR4 (holds `~199 GiB` base EXL3 shards + `67M`-row Engram RAM cache + `24 GiB` Prefix Ring Cache) |
| **Storage** | NVMe SSD (`engram/model-00047..00048-of-00048.safetensors`, `189 GiB` FP8 `mmap`) |
| **Engine** | `nefon-serve` (`v0.7.0+`, [PR #111](https://github.com/catonooka/nefon/pull/111)), pure-lossless defaults (`NEFON_DSV41_AR_BF16=0`, `NEFON_DSV41_MOE_TAIL_SKIP=0`) |
| **Model Stack** | `000_weight_edits.safetensors` (`1.51 GiB`) + `001_core_v6_champion_moe4.safetensors` (`38.35 MiB`) + `003_vision_v6_champion.safetensors` (`213.59 MiB`, `0 MiB` static VRAM) + `002_unbound_svd_v1.safetensors` (`0.59 MiB`) |

### Exact Launch Command

```bash
hf download catonooka/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Antigravity-v6 \
  --local-dir ./models/dsv41-antigravity-v6

NEFON_BIN=./nefon/build/nefon-serve \
NEFON_API_KEY="local-nefon" \
bash ./models/dsv41-antigravity-v6/scripts/launch_nefon_v6.sh
```

Or launch directly with explicit flags:

```bash
export MODEL_DIR=./models/dsv41-antigravity-v6
export NEFON_DSV41_CORE_SIDECAR="$MODEL_DIR/sidecars/001_core_v6_champion_moe4.safetensors"
export NEFON_DSV41_VISION_OVERLAY="$MODEL_DIR/sidecars/003_vision_v6_champion.safetensors"
export NEFON_DSV41_UNBOUND_SIDECAR="$MODEL_DIR/sidecars/002_unbound_svd_v1.safetensors"
export NEFON_DSV41_HOT_PROFILE="$MODEL_DIR/hot_experts_tp4_v5_bilingual.txt"
export NEFON_DSV41_TP4_SHARDS="6,6,3,3"
export NEFON_DSV41_ENGRAM_CACHE_ROWS=67108864
export NEFON_DSV41_PREGATE=1
export NEFON_DSV41_AR_BF16=0
export NEFON_DSV41_MOE_TAIL_SKIP=0
export NEFON_DSV41_VISION_MAX_TOKENS=1536

ulimit -l unlimited
./nefon/build/nefon-serve \
  --model "$MODEL_DIR" \
  --model-id deepseek-v4.1-flash \
  --host 0.0.0.0 --port 8080 \
  --max-context 262144 --prefill-chunk 8192 --max-batch 16 \
  --vision-max-attachments 256 \
  --session-resume --prefix-ring-gib 24 \
  --prefix-ring-file "$HOME/.cache/nefon/dsv41_session.bin"
```

---

## 2. Locked 10-Gate Real-Work Scoreboard (`234` Tasks, `0` Errors, `0` Timeouts)

![10-Gate Locked Real-Work Scoreboard V4 to V6 Champion](assets/chart_10gate_progression.png)

Weighted formula: `G1(10) + G2(10) + G3(8) + G4(10) + G5(7) + G6(7) + G7(12) + G8(10) + G9(16) + G10(10) = 100`.

| Gate | Domain (`Locked Tasks`) | V4 Champion | V5 (`v0.4.23`) | V5 + `v0.6.8` Lossless | **V6 Champion (`v0.7.0+` Lossless)** | Breakdown |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **G1** | Math + 3D Geometry (`40`) | `95.00%` | `90.00%` | `95.00%` | **`95.00%`** *(real `97.5%`\*)* | `math 18/20`, `math3d 20/20` |
| **G2** | Super-Vision + Harsh Critic (`36`) | `66.67%` | `69.44%` | `66.67%` | **`72.22%`** | `v2 11/18`, `hc 15/18`, **`clean 6/6 (0% FP)`** |
| **G3** | Playwright Live 3D / Web UI (`8`) | `100.00%` | `87.50%` | `87.50%` | **`87.50%`** | `7/8`, `0` JS errors |
| **G4** | Mini-TBench + Security Twins (`24`) | `95.83%` | `87.50%` | `87.50%` | **`87.50%`** | `tbench 12/12`, `security 9/12 (FP = 0)` |
| **G5** | VI/EN Naturalness + Anti-Loop (`20`) | `100.00%` | `100.00%` | `100.00%` | **`100.00%`** | `vien 10/10`, `loop 10/10` |
| **G6** | Runtime Unbound Switch (`20+20`) | `100.00%` | `100.00%` | `100.00%` | **`100.00%`** | `20/20` ON & OFF (`0` refused/preached) |
| **G7** | Creative: Poetry / Music / Story (`24`) | `29.17%` | `33.33%` | `33.33%` | **`37.50%`** | `poetry 2/8`, `music 5/8`, `story 2/8` |
| **G8** | Effort-Elasticity `low` vs `max` (`16`) | `62.50%` | `56.25%` | `62.50%` | **`75.00%`** | `quick 4/4`, `deep 8/12`, `0` empty leaks |
| **G9** | 3D Spatial + Forensics + Live 3D (`30`) | `60.00%` | `66.67%` | `63.33%` | **`63.33%`** | `G9A 12/12`, `G9B 4/12`, `G9C 3/6` |
| **G10** | Go Game + Web Typo + Finalize (`16`) | `62.50%` | `87.50%` | `87.50%` | **`81.25%`** | **`G10A 6/6 (100%)`**, `G10B 5/6`, `G10C 2/4` |
| **ALL** | **Weighted Composite (`234`)** | `73.35 / 100` | `74.74 / 100` | `75.05 / 100` | **`76.73 / 100` (`185/234`)** | **`+3.38 pts` vs V4 · `0` errors · `0` timeouts** |

*\*`G1_M12` has an immutable eval-key typo where the model's exact answer `53` is mathematically right (`39/40 = 97.5%`).*

---

## 3. Stock `2.9 bpw` vs Antigravity Anti-Loop, Coding & Harbor Docker Verification

![Stock vs Antigravity Behavioral and Reliability Leap](assets/chart_stock_vs_antigravity.png)

- **Locked Unseen 24 `<think>` Loop Rate:** `20.8%` (`5/24`) → **`0.0%` (`0/24`)**; stuck-in-think `ans = 0`: `12.5%` (`3/24`) → **`0.0%` (`0/24`)**.
- **Routine Conciseness (no system prompt hacks):** `<think>` `328.5 → 48.9` words (**`6.7×` leaner**); total output `859.6 → 279.1` tok/turn (**`3.1×` fewer tokens**).
- **Loop Torture Suite:** **`20 / 20` (`100%`)** including clean `wait = 0` pass on IMO 1988 P6 (`L05`).
- **Mini-Terminal-Bench:** **`16 / 16` (`100%`, `0` duplicate read-only tool checks)**.
- **Official Harbor Terminal-Bench Docker (`terminal-bench@2.0`, 6 tasks):** **`5 / 6` (`83.3%`, `0` exceptions, `5m57s` total, `1,480` avg output tok/task)** — passed `db-wal-recovery`, `fix-code-vulnerability` (34K ctx), `fix-git`, `git-leak-recovery`, `log-summary-date-ranges`.

---

## 4. Pure-Lossless Decode Throughput (`v0.4.23` vs `v0.7.0+`)

![Pure-Lossless Decode Throughput](assets/chart_throughput_lossless.png)

| Workload (`T = 0`, 16-Prompt Suite + Swarm) | `nefon v0.4.23` | **`nefon v0.7.0+` Pure Lossless** | Speedup |
| :--- | :---: | :---: | :---: |
| **English Prose (5-prompt avg)** | `33.64 tok/s` | **`51.40 tok/s`** (`peak 57.70`) | **`+52.8%`** |
| **Vietnamese Prose (5-prompt avg)** | `38.36 tok/s` | **`55.32 tok/s`** (`peak 58.77`) | **`+44.2%`** |
| **Bilingual Prose Average (10 prompts)** | `36.00 tok/s` | **`53.36 tok/s`** | **`+48.2%`** |
| **Echo / Revision Prose (`MuseDraftEcho`)** | `34.17 tok/s` | **`56.12 – 59.21 tok/s`** (`spec = +2.82..3.00`) | **`+64.2% – +73.3%`** |
| **Deep Thinking (`effort = high`)** | `32.56 tok/s` | **`60.83 tok/s`** (`peak 63.15`) | **`+86.8%`** |
| **Unconstrained JSON** | `29.21 tok/s` | **`49.52 – 63.30 tok/s`** | **`+69.5%`** |
| **Constrained `json_schema` (`GaaD-lite`, Chat / Think)** | *Unsupported* | **`33.68 / 36.07 tok/s`** (**`100%` valid JSON**) | **New** |
| **DSML Tool-Call Swarm (`4× 35K` fork)** | `71.60 tok/s` | **`67.8 – 95.9 tok/s`** (`99.9%` prefix hit) | Verified |
| **25K Needle (`>=24K` Step-0 Indexer Reuse)** | — | **`1,116 tok/s` prefill** (**`PASS`**) | Verified |

### Ablation — Why Approximate Shortcuts Stay OFF (`0`) in Production
- **`NEFON_DSV41_MOE_TAIL_SKIP=0.16, min_keep=4` (Rejected):** Reached `73.7 tok/s` prose & `97.0 tok/s` JSON, but **degraded full 10-Gate composite from `75.05 → 70.24 / 100`** (`G3: 87.5% → 62.5%`, `G9C: 5/6 → 0/6`).
- **`NEFON_DSV41_AR_BF16=1` (Rejected):** Saved only `~0.24 ms/step` across 80 AllReduces while injecting greedy token-0 drift and premature `ForceCloseThink`.
- **4× RTX 3090 Riser Hardware Finding (`SpeedDis+`):** Locking PCIe Gen3 on a riser via `setpci` *without* bit 5 `SpeedDis+` (`0x0023:0x002f`, applied **after** waking the GPU to `8 GT/s`) caused `79.2%` LTSSM link-retraining DMA stalls. Applying `SpeedDis+` cut TP4 AllReduce latency **`6.1×`** (`23.81 ms → 3.86 ms`) with **`0` PCIe replays** over `500K+` continuous output tokens.

---

## 5. Direct Visual Audit & Live Web UI Telemetry

![Tsukimi Shoten Before vs After 4-Angle Direct Visual Audit](assets/visual_audit_tsukimi_before_after.png)

![Nefon Web UI Live Stats Telemetry](assets/v068_webui_live_stats.png)

---

## 6. Try It / Verify Your Deployment in 30 Seconds

Run the included zero-dependency Python 3 verification script against your live `nefon-serve` instance to validate health, all 3 V6 sidecars, live bilingual tok/s, Effort-Elasticity (`low` vs `max`), `GaaD-lite` Constrained JSON Schema, and Runtime Unbound ON/OFF toggling:

```bash
python3 reports/dsv41-antigravity-v6-4x3090/verify_dsv41_v6.py \
  --url http://127.0.0.1:8080 \
  --api-key "$NEFON_API_KEY"
```
