#!/usr/bin/env python3
"""Pull a HuggingFace model repo (or GGUF file) and companion files for nefon-serve.

Generates a ready-to-use nefon.json after downloading. Uses huggingface_hub if
installed, or falls back to stdlib urllib.request for HuggingFace Hub API/files.
"""

import argparse
import json
import os
import sys
import urllib.request


def hf_list_files(repo_id: str, token: str) -> list[str]:
    url = f"https://huggingface.co/api/models/{repo_id}/tree/main"
    headers = {"User-Agent": "nefon-pull/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    return [it["path"] for it in items if it.get("type") == "file"]


def select_companions(files: list[str], quant: str) -> list[str]:
    selected = []
    q_low = quant.lower()
    ggufs = [f for f in files if f.lower().endswith(".gguf")]
    if ggufs:
        main_ggufs = [f for f in ggufs if "mmproj" not in f.lower() and "dflash" not in f.lower() and "mtp" not in f.lower()]
        matched = [f for f in main_ggufs if q_low in f.lower()] if q_low else main_ggufs
        selected.extend(matched[:1] if matched else main_ggufs[:1])
        for f in ggufs:
            fl = f.lower()
            if "mmproj" in fl or "dflash" in fl or "mtp" in fl:
                selected.append(f)
    else:
        for f in files:
            if f.endswith((".json", ".safetensors", ".model", ".txt", ".hfe", ".hfd", ".hfp")):
                selected.append(f)
    return sorted(set(selected))


def download_file(repo_id: str, filename: str, dest_dir: str, token: str) -> str:
    os.makedirs(dest_dir, exist_ok=True)
    out_path = os.path.join(dest_dir, filename)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        print(f"  [skip] {filename} (already exists)")
        return out_path
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    headers = {"User-Agent": "nefon-pull/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    print(f"  [pull] {filename} ...")
    with urllib.request.urlopen(req, timeout=120) as resp, open(out_path, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Download a model + companions and write nefon.json")
    ap.add_argument("repo", help="HuggingFace repo ID (e.g. owner/model-name)")
    ap.add_argument("--dest", default="", help="Destination directory (default: models/<repo-name>)")
    ap.add_argument("--quant", default="q4_k", help="Preferred GGUF quant substring (default: q4_k)")
    ap.add_argument("--preset", default="auto", help="Preset for generated nefon.json (default: auto)")
    ap.add_argument("--port", type=int, default=8902, help="Port for generated nefon.json")
    ap.add_argument("--config-out", default="nefon.json", help="Path to write generated nefon.json")
    ap.add_argument("--dry-run", action="store_true", help="List selected files without downloading")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN", "")
    repo_name = args.repo.rstrip("/").split("/")[-1]
    dest_dir = args.dest or os.path.join("models", repo_name)

    files = hf_list_files(args.repo, token)
    chosen = select_companions(files, args.quant)
    print(f"Selected {len(chosen)} file(s) from {args.repo} -> {dest_dir}:")
    for f in chosen:
        print(f"  - {f}")

    if args.dry_run:
        return 0

    for f in chosen:
        download_file(args.repo, f, dest_dir, token)

    model_entry = dest_dir
    ggufs = [f for f in chosen if f.lower().endswith(".gguf") and "mmproj" not in f.lower() and "dflash" not in f.lower() and "mtp" not in f.lower()]
    if ggufs:
        model_entry = os.path.join(dest_dir, ggufs[0])

    cfg = {
        "model": model_entry,
        "alias": repo_name,
        "port": args.port,
        "preset": args.preset,
        "think_budget": 4096,
    }
    mmprojs = [f for f in chosen if "mmproj" in f.lower()]
    if mmprojs:
        cfg["mmproj"] = os.path.join(dest_dir, mmprojs[0])

    with open(args.config_out, "w", encoding="utf-8") as cf:
        json.dump(cfg, cf, indent=2)
        cf.write("\n")
    print(f"\nWrote {args.config_out}. Start with:\n  nefon-serve --config {args.config_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
