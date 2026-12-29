#!/usr/bin/env python3
"""Preflight VRAM-aware CTest runner for nefon."""

import argparse
import os
import re
import subprocess
import sys


def check_vram_free(build_dir: str) -> tuple[bool, str]:
    doctor_bin = os.path.join(build_dir, "nefon-serve")
    if not os.path.isfile(doctor_bin):
        return True, "nefon-serve not found; skipping VRAM preflight"
    proc = subprocess.run([doctor_bin, "--doctor"], capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    m = re.search(r"GPU\[\d+\]:.*\(([0-9.]+)\s+GiB free\s*/\s*([0-9.]+)\s+GiB total\)", out)
    if not m:
        return True, "GPU VRAM info unavailable"
    free_gib, total_gib = float(m.group(1)), float(m.group(2))
    pct_free = (free_gib / total_gib * 100.0) if total_gib > 0 else 0.0
    msg = f"GPU VRAM free: {free_gib:.2f} / {total_gib:.2f} GiB ({pct_free:.1f}%)"
    return pct_free >= 80.0, msg


def main() -> int:
    ap = argparse.ArgumentParser(description="Run nefon CTest suite with GPU VRAM preflight check")
    ap.add_argument("--build-dir", default="nefon/build-hip", help="CMake build directory")
    ap.add_argument("--skip-if-busy", action="store_true",
                    help="Exclude high-VRAM GPU tests if <80%% VRAM is free")
    args, extra = ap.parse_known_args()

    vram_ok, msg = check_vram_free(args.build_dir)
    print(f"[run_ctest_safe] {msg}")
    cmd = ["ctest", "--test-dir", args.build_dir, "--output-on-failure", "-LE", "model"]
    if not vram_ok:
        if args.skip_if_busy:
            print("[run_ctest_safe] Busy GPU detected; skipping high-VRAM tests (prefix_ring_cache, mtp_window_ring).")
            cmd.extend(["-E", "prefix_ring_cache|mtp_window_ring"])
        else:
            print("[run_ctest_safe] WARNING: <80% GPU VRAM free; high-VRAM tests (prefix_ring_cache, mtp_window_ring) may OOM.")
    cmd.extend(extra)
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
