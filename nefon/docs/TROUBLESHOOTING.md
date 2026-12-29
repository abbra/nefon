# Troubleshooting `nefon-serve`

## 1. Preflight Check (`--doctor`)

Always start with:

```bash
nefon-serve --doctor
```

## 2. `RLIMIT_MEMLOCK` Warning (< 1 GiB)

Pinned hugepage DMA (`cudaHostRegister`) requires sufficient locked-memory limits.
- **Interactive shell**: `ulimit -l unlimited` (or configure `/etc/security/limits.d/99-nefon.conf`).
- **systemd user service**: use `nefon-serve --install-service` (sets `LimitMEMLOCK=infinity`).

## 3. Out of Memory (OOM) / Busy GPU

- Run `nefon-serve --config nefon.json --dry-run` before starting to verify estimated weight + KV VRAM fits free GPU memory.
- If another process holds VRAM, `--doctor` will warn when `<80%` VRAM is free.
- On 16 GB GPUs or tight 24 GB setups, switch to `--preset low-vram` or `--kv-cache kvarn-k4v4` and lower `--max-context`.
- When running CTest on a busy GPU, use:
  ```bash
  python3 nefon/scripts/run_ctest_safe.py --build-dir nefon/build-hip --skip-if-busy
  ```

## 4. Prefix-Cache Misses (`X-Nefon-Prefix-Miss-Reason`)

Check the `X-Nefon-Prefix-Miss-Reason` HTTP response header or `/api/stats`:
- `hit`: full prefix reused.
- `cold_empty`: first request after startup or reset.
- `hit_swa_clamped`: prefix hit clamped back to the last sliding-window attention checkpoint (reuses prior prompt KV, re-prefills only the post-checkpoint suffix).
- `swa_window_miss`: sliding-window attention checkpoint reuse failed, forcing a full re-prefill.
- `photon_min_tokens`: short prefix (`<512`) skipped so PHOTON compresses cleanly.
- `session_switched`: a different `X-Nefon-Session-Id` overwrote the active KV history.
- `mismatch_at_<pos>`: prompt diverged at token `<pos>`. Start with `--log-prefix-diff` and inspect `last_prefix_diff` in `/api/stats` or stderr.

## 5. Reasoning Exhausts `max_tokens` Without Final Answer

- Set `--think-budget-ratio 0.65` (or `"think_budget_ratio": 0.65` in `nefon.json`) so reasoning is capped relative to `max_tokens` and leaves room for markup/tool calls.
- In the Web UI, click **Continue / Force Answer** on the truncated turn.

## 6. `ffmpeg` Not Found

Install `ffmpeg` via your distro package manager (`sudo dnf install ffmpeg` / `sudo apt install ffmpeg`) and re-run `nefon-serve --doctor` to confirm it is on `PATH`.
