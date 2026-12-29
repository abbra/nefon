# Client Integration Guide for `nefon-serve`

`nefon-serve` exposes both **OpenAI-compatible** (`/v1/chat/completions`, `/v1/models`) and **Anthropic Messages** (`/v1/messages`) APIs.

## 1. Claude Code (`ANTHROPIC_BASE_URL`)

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8902"
export ANTHROPIC_API_KEY="local"
claude --model muse-glimmer-1.5-30b
```

## 2. `omp` / OpenCode / Cline / Continue.dev

Point your OpenAI-compatible provider to:
- **Base URL**: `http://127.0.0.1:8902/v1`
- **Model**: `muse-glimmer-1.5-30b` (or your configured `--model-id` / `alias`)
- **API Key**: `local` (or your configured `NEFON_API_KEY`)

Recommended server flags for coding agents:
```bash
nefon-serve --model /path/to/model --preset auto --think-budget-ratio 0.65
```

## 3. Session Affinity & Ephemeral Side-Requests

- Send `X-Nefon-Session-Id: <id>` on multi-turn agent requests so prefix-cache miss telemetry distinguishes prompt edits (`mismatch_at_<pos>`) from concurrent session switches (`session_switched`).
- Send `X-Nefon-No-Cache: 1` on one-off background requests (e.g. title generation or summarization) so they don't overwrite session tracking.

## 4. `curl` Quick Test

```bash
curl -i http://127.0.0.1:8902/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "muse-glimmer-1.5-30b",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 64
  }'
```

Inspect `X-Nefon-Prefix-Hit`, `X-Nefon-Prefix-Miss-Reason`, and `X-Nefon-Spec-Acc` in the response headers, or run:

```bash
python3 nefon/scripts/smoke_clients.py --url http://127.0.0.1:8902 --model muse-glimmer-1.5-30b
```
