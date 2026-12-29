#!/usr/bin/env python3
"""External nefon-serve tool provider: sysadmin man-page reader formatted as Markdown in JSON.

Usage:
  nefon-glimmer --ext-tools /home/abokovoy/src/nefon/nefon/scripts/ext_tools_man.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "man_page",
            "description": (
                "Read a local Linux/Unix manual page and return its content reformatted as Markdown "
                "inside JSON. Useful for checking exact CLI flags, syscalls, config files, and examples."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Manual page name (e.g. 'systemctl', 'ip', 'mount', 'sshd_config').",
                    },
                    "section": {
                        "type": "string",
                        "description": "Optional manual section (e.g. '1', '5', '8').",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum Markdown characters to return (500..32000, default 6000).",
                    },
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "man_apropos",
            "description": "Search local manual page titles and short descriptions by keyword (man -k / apropos).",
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {
                        "type": "string",
                        "description": "Search keyword or regex (e.g. 'firewall', 'systemd', 'cgroups').",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results to return (1..50, default 20).",
                    },
                },
                "required": ["keyword"],
            },
        },
    },
]

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_.:+-]{1,128}$")
_SAFE_SEC_RE = re.compile(r"^[0-9][A-Za-z0-9]{0,7}$")
_BS_RE = re.compile(r".\x08")


def _strip_overstrike(text: str) -> str:
    while "\x08" in text:
        new_text = _BS_RE.sub("", text)
        if new_text == text:
            text = text.replace("\x08", "")
            break
        text = new_text
    return text


def _man_to_markdown(raw: str, name: str, section: str | None) -> str:
    clean = _strip_overstrike(raw).replace("\r\n", "\n")
    lines = clean.splitlines()
    out: list[str] = []
    title = f"{name}({section})" if section else name
    if lines and lines[0].strip():
        hdr_clean = re.sub(r"\s{3,}", " — ", lines[0].strip())
        out.append(f"# {hdr_clean}")
        lines = lines[1:]
    else:
        out.append(f"# {title}")

    # Drop trailing page footer line if it matches header/footer boilerplate
    if lines and re.search(r"\b\d{4}-\d{2}-\d{2}\b|\bManual\b", lines[-1]) and len(lines[-1].strip()) < 100:
        lines = lines[:-1]

    in_synopsis = False
    para: list[str] = []

    def flush_para() -> None:
        if not para:
            return
        joined = " ".join(p.strip() for p in para)
        out.append(joined)
        out.append("")
        para.clear()

    for line in lines:
        stripped = line.strip()
        if not stripped:
            flush_para()
            continue
        # Top-level ALL-CAPS man section headers (at column 0)
        if not line.startswith(" ") and re.match(r"^[A-Z][A-Z0-9 _/-]{1,48}$", stripped):
            flush_para()
            out.append(f"## {stripped.title()}")
            out.append("")
            in_synopsis = stripped == "SYNOPSIS"
            continue

        # Option bullets like "       -v, --verbose"
        opt_m = re.match(r"^\s{4,10}(-[A-Za-z0-9?].*)$", line)
        if opt_m and not in_synopsis and len(stripped) < 120:
            flush_para()
            out.append(f"- `{stripped}`")
            continue

        if in_synopsis:
            flush_para()
            out.append(f"`{stripped}`")
            out.append("")
            continue

        para.append(stripped)

    flush_para()
    md = "\n".join(out)
    md = re.sub(r"\n{3,}", "\n\n", md).strip()
    return md


def call_man_page(args: dict) -> dict:
    name = str(args.get("name", "")).strip()
    section = str(args.get("section", "")).strip() if args.get("section") is not None else ""
    max_chars = int(args.get("max_chars", 6000) or 6000)
    max_chars = max(500, min(32000, max_chars))

    if not _SAFE_NAME_RE.match(name):
        return {"ok": False, "error": "Invalid man page name"}
    if section and not _SAFE_SEC_RE.match(section):
        return {"ok": False, "error": "Invalid man section"}

    cmd = ["man"]
    if section:
        cmd.append(section)
    cmd.append(name)

    env = os.environ.copy()
    env.update({
        "MANPAGER": "cat",
        "PAGER": "cat",
        "GROFF_NO_SGR": "1",
        "COLUMNS": "100",
        "LC_ALL": "C.UTF-8",
    })
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "man command timed out"}
    except FileNotFoundError:
        return {"ok": False, "error": "man binary not found"}

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "man page not found").strip()
        return {"ok": False, "name": name, "section": section or None, "error": err}

    md = _man_to_markdown(proc.stdout, name, section or None)
    truncated = len(md) > max_chars
    if truncated:
        md = md[:max_chars] + "\n\n... [truncated]"

    return {
        "ok": True,
        "name": name,
        "section": section or None,
        "truncated": truncated,
        "markdown": md,
    }


def call_man_apropos(args: dict) -> dict:
    keyword = str(args.get("keyword", "")).strip()
    max_results = int(args.get("max_results", 20) or 20)
    max_results = max(1, min(50, max_results))
    if not keyword or len(keyword) > 128 or any(c in keyword for c in "\n\r\0"):
        return {"ok": False, "error": "Invalid keyword"}

    env = os.environ.copy()
    env["LC_ALL"] = "C.UTF-8"
    try:
        proc = subprocess.run(["apropos", keyword], env=env, capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "apropos timed out"}
    except FileNotFoundError:
        return {"ok": False, "error": "apropos binary not found"}

    if proc.returncode != 0 and not proc.stdout.strip():
        return {"ok": True, "keyword": keyword, "results": [], "markdown": f"No manual entries matching `{keyword}`."}

    items = []
    md_lines = [f"### Manual pages matching `{keyword}`", ""]
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^(.+?)\s+\(([^)]+)\)\s+-\s+(.*)$", line)
        if m:
            page, sec, desc = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
            items.append({"name": page, "section": sec, "description": desc})
            md_lines.append(f"- **{page}({sec})**: {desc}")
        else:
            items.append({"raw": line})
            md_lines.append(f"- {line}")
        if len(items) >= max_results:
            break

    return {
        "ok": True,
        "keyword": keyword,
        "results": items,
        "markdown": "\n".join(md_lines),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Nefon external man-page tool provider")
    ap.add_argument("--list", action="store_true", help="Print supported tool schemas as JSON")
    ap.add_argument("--call", type=str, help="Execute tool by name, reading JSON args from stdin")
    ns = ap.parse_args()

    if ns.list:
        print(json.dumps(TOOLS))
        return 0

    if ns.call:
        raw_in = sys.stdin.read().strip()
        args = json.loads(raw_in) if raw_in else {}
        if ns.call == "man_page":
            out = call_man_page(args)
        elif ns.call == "man_apropos":
            out = call_man_apropos(args)
        else:
            out = {"ok": False, "error": f"Unknown tool: {ns.call}"}
        print(json.dumps(out, ensure_ascii=False))
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
