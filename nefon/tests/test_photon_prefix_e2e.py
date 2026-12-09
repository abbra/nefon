#!/usr/bin/env python3
"""
E2E suite for PHOTON prefix capture in nefon-serve (the behaviour PR #1 changes).

Client only: it needs a running nefon-serve with PHOTON and DFly2 loaded, e.g.

    nefon-serve --model <dir> --host 127.0.0.1 --port 8931 [--prefix-ring-gib 16] \\
        --photon photon_qwen4_adapter_v3.hfp --dfly2 dfly2_qwen4_130m.hfd
    python3 tests/test_photon_prefix_e2e.py --url http://127.0.0.1:8931 --label pr1 --out pr1.json

What it checks
  T1  health contract (PHOTON + DFly2 + prefix ring are up)
  T2  long-context tool agent (~130K tokens, 6 turns). Every tool call must parse and
      match its JSON schema. On a server that captures PHOTON prefills, turns 2..n must
      restore >= 97% of the prompt and prefill >= 3x faster than the cold turn.
  T3  what a first turn can restore. (a) The same PHOTON prompt sent again restores the
      leaf the first request captured: this is what says the server captures PHOTON
      prefills. (b) A second conversation that shares only the system prompt + <tools>
      block restores those front tokens on its own first turn, as far as the server's
      front anchor (--photon-front-exact, --front-tokens here; 512 by default, which is
      below one ring boundary, so nothing is reused by design).
  T4  paired needle battery (~33K tokens): the same needles asked on a cold turn and
      again on a cache-hit turn. The warm turn must restore turn 1 up to its last ring
      boundary, and its recall must not drop. Also checks determinism.
  T5  mid-length probe (8.5K .. 13K tokens): needle recall per length. Measurement only.
      This is the range where an opt-in front anchor of 8,192 no longer fits.
  T6  decode speed: cold turn vs cache-hit turn on a long generation, with the DFly2
      acceptance rate, to show whether a warm-turn speedup is skipped work or not.
  T7  a PHOTON conversation (33K): the same follow-up turn straight after turn 1, and
      again after an unrelated conversation replaced what the server held. Both must
      restore, stay fast and keep the needles.
  T8  a short conversation (5K, no PHOTON; needs "guest"): turns resume in place, and a
      small unrelated request must not cost the session its state: the next turn restores
      the same count and answers the same as without the guest request.
  T9  dead clients (needs the "cancel" feature): a non-streaming request whose client
      disconnects, and a 134K-token prefill whose client disconnects, must both stop and
      leave the server idle and usable.

`--expect-capture auto|yes|no` says whether the server captures PHOTON prefills into the
ring. `auto` reads it off T3 instead of trusting a build label. Requests are greedy and
seeded, so results are reproducible on a deterministic engine.

Exit code: 0 = no FAIL, 1 = at least one FAIL, 2 = the server could not be reached.
"""

import argparse
import json
import random
import re
import sys
import time
import traceback
import urllib.error
import urllib.request

MODEL_ID = "qwen4-35b-a3b-heretic-exl3-4bpw"

TOPICS = ["oceanography", "metallurgy", "botany", "cartography", "seismology", "optics", "hydrology",
          "acoustics", "astronomy", "geodesy", "glaciology", "thermodynamics"]
CITIES = ["Reykjavik", "Valparaiso", "Nagasaki", "Bergen", "Dunedin", "Genoa", "Halifax", "Tromso", "Ushuaia",
          "Hobart", "Aarhus", "Ljubljana", "Coimbra", "Bordeaux", "Sapporo", "Innsbruck"]
ACTIONS = ["recorded baseline pressure", "calibrated optical interferometers", "archived sediment cores",
           "verified acoustic telemetry", "measured thermal conductivity", "mapped salinity gradients",
           "logged barometric drift", "inspected structural bearings"]
WORDS = ["COBALT", "EMBER", "ORION", "HELIOS", "FROST", "ZEPHYR", "QUARTZ", "NOVA", "LARSEN", "VESPER"]

HIT_RATIO_MIN = 0.97      # T2 / T4: share of the prompt a cache-hit turn must restore
WARM_PREFILL_MAX = 0.35   # T2: warm prefill time as a fraction of the cold turn
ROUTE_PREFILL_MAX = 0.75  # T7: same, for a ring restore, which also replays the cold span refresh (~1 s fixed)
RECALL_DROP_MAX = 0       # T4: needles (of 3 * samples) a warm turn may lose versus the cold turn


# --------------------------------------------------------------------------- tools

def make_tools():
    def strp(d):
        return {"type": "string", "description": d}

    def intp(d):
        return {"type": "integer", "description": d}

    def boolp(d):
        return {"type": "boolean", "description": d}

    def arrp(d):
        return {"type": "array", "items": {"type": "string"}, "description": d}

    specs = [
        ("bash", "Run a shell command on the host and return stdout, stderr and the exit code. Use for builds, tests and git.",
         {"command": strp("The shell command to execute."), "timeout_ms": intp("Maximum wall-clock time in milliseconds."),
          "cwd": strp("Working directory for the command.")}, ["command"]),
        ("read_file", "Return the full text content of a file on the host.",
         {"path": strp("Absolute or relative file path."), "offset": intp("First line to return, 1-based."),
          "limit": intp("Maximum number of lines.")}, ["path"]),
        ("write_file", "Create or overwrite a file with exact string contents.",
         {"path": strp("File path to write."), "content": strp("Exact bytes to write."),
          "overwrite": boolp("Allow replacing an existing file.")}, ["path", "content"]),
        ("edit_file", "Replace one exact string occurrence inside an existing file.",
         {"path": strp("File to edit."), "old_string": strp("Exact text to replace."),
          "new_string": strp("Replacement text.")}, ["path", "old_string", "new_string"]),
        ("glob", "List files matching a glob pattern under a directory.",
         {"pattern": strp("Glob such as **/*.cpp."), "path": strp("Directory to search."),
          "limit": intp("Maximum entries.")}, ["pattern"]),
        ("grep", "Search file contents with a regular expression and return matches with line numbers.",
         {"pattern": strp("Regular expression."), "path": strp("File or directory to search."),
          "case_sensitive": boolp("Match case.")}, ["pattern"]),
        ("web_search", "Search the web and return titles, URLs and snippets.",
         {"query": strp("Search query."), "num_results": intp("Number of results, 1..20."),
          "freshness_days": intp("Only pages newer than this many days; 0 = any.")}, ["query"]),
        ("fetch_url", "Download a URL and return its readable text content.",
         {"url": strp("Absolute http(s) URL."), "max_chars": intp("Truncate after this many characters.")}, ["url"]),
        ("list_directory", "List entries of a directory with type and size.",
         {"path": strp("Directory path."), "recursive": boolp("Recurse into subdirectories."),
          "limit": intp("Maximum entries.")}, ["path"]),
        ("calculator", "Evaluate an arithmetic expression and return the numeric result.",
         {"expression": strp("Arithmetic expression, for example 21.4*9/5+32."), "precision": intp("Decimal places to round to.")},
         ["expression"]),
        ("get_weather", "Current weather and a short forecast for a city.",
         {"city": strp("City name."), "units": strp("metric or imperial."),
          "days": intp("Forecast days, 0 = current only.")}, ["city"]),
        ("query_database", "Run a read-only SQL query against the project database.",
         {"sql": strp("SELECT statement only."), "database": strp("Logical database name."),
          "max_rows": intp("Row limit, 1..1000.")}, ["sql", "database"]),
        ("run_python", "Execute a Python snippet in an isolated sandbox and return stdout.",
         {"code": strp("Python source."), "timeout_s": intp("Seconds before the sandbox is killed.")}, ["code"]),
        ("send_email", "Send an email through the configured SMTP account.",
         {"to": strp("Recipient address."), "subject": strp("Subject line."), "body": strp("Plain-text body."),
          "cc": strp("Optional comma-separated addresses.")}, ["to", "subject", "body"]),
        ("create_calendar_event", "Create a calendar event for the user.",
         {"title": strp("Event title."), "start_iso": strp("Start time in ISO 8601."),
          "duration_min": intp("Duration in minutes."), "attendees": strp("Comma-separated emails.")},
         ["title", "start_iso", "duration_min"]),
        ("translate_text", "Translate text between two languages.",
         {"text": strp("Text to translate."), "source_lang": strp("Source language code."),
          "target_lang": strp("Target language code.")}, ["text", "target_lang"]),
        ("summarize_document", "Summarize a document by path or URL.",
         {"source": strp("Path or URL of the document."), "max_words": intp("Summary length."),
          "style": strp("bullet or paragraph.")}, ["source"]),
    ]
    return [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": p, "required": r}}}
            for n, d, p, r in specs]


TOOLS = make_tools()
TOOLS_BY_NAME = {t["function"]["name"]: t for t in TOOLS}


# --------------------------------------------------------------------------- http

def post(url, path, payload, timeout=900):
    req = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def get(url, path, timeout=60):
    try:
        with urllib.request.urlopen(url.rstrip("/") + path, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, {}


def chat(url, messages, max_tokens=200, tools=None, seed=1):
    st, d = post(url, "/v1/chat/completions", {
        "model": MODEL_ID, "messages": messages, "tools": tools if tools is not None else TOOLS,
        "temperature": 0.0, "top_p": 1.0, "max_tokens": max_tokens, "enable_thinking": False,
        "seed": seed, "stream": False,
    })
    if st != 200:
        raise RuntimeError(f"HTTP {st}: {json.dumps(d)[:300]}")
    msg = d["choices"][0]["message"]
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "finish": d["choices"][0]["finish_reason"],
        "usage": d["usage"],
        "timings": d.get("timings", {}),
    }


def count_tokens(url, system, user_text):
    """Token count of a [system, user] request through the server's own renderer."""
    st, d = post(url, "/v1/messages/count_tokens", {
        "model": MODEL_ID, "system": system,
        "messages": [{"role": "user", "content": user_text}],
        "tools": [{"name": t["function"]["name"], "description": t["function"]["description"],
                   "input_schema": t["function"]["parameters"]} for t in TOOLS],
    })
    if st != 200:
        raise RuntimeError(f"count_tokens HTTP {st}: {json.dumps(d)[:300]}")
    return d["input_tokens"]


# --------------------------------------------------------------------------- content

def make_lines(rng, n):
    """Non-repeating archive lines: unique id, year, code, city, topic and metric each."""
    out = []
    for i in range(n):
        out.append(f"Entry #{i} ({1950 + rng.randrange(76)}, {rng.choice(CITIES)}): field unit "
                   f"{1000 + rng.randrange(8999)} {rng.choice(ACTIONS)} in {rng.choice(TOPICS)} at "
                   f"{rng.uniform(10, 99.99):.2f} units with nominal variance.\n")
    return out


def make_needle(rng, name, used):
    while True:
        code = f"{rng.choice(WORDS)}-{10000 + rng.randrange(89999)}"
        if code not in used:
            used.add(code)
            break
    return code, f"[CRITICAL RECORD {name}] The verified vault_passkey_{name.lower()} is {code}.\n"


def make_system_rules(n_lines=48, kind="harness"):
    """Operating rules so the system prompt + <tools> block is a realistic multi-thousand-token
    front region, as in coding-agent sessions. `kind="harness"` reads like an agent policy;
    `kind="archive"` stays neutral about tool use, for prompts that must be answered from
    the context."""
    lines = []
    for i in range(n_lines):
        if kind == "archive":
            lines.append(f"Rule {i + 1}: archive record {i + 1} is read-only. When quoting it keep the "
                         f"identifier, the city and the metric exactly as written, and resolve duplicates "
                         f"by the lower entry number.\n")
        else:
            lines.append(f"Rule {i + 1}: when a task touches step {i + 1} of the workflow, verify the recorded "
                         f"archive entry first, prefer the dedicated tool over the shell, and never invent "
                         f"values that are not present in the tool results.\n")
    return "".join(lines)


SYSTEM_AGENT = (
    "You are a tool-using operations agent. When a tool call is needed, call exactly one tool and pass "
    "only the parameters the task names, with the types the schema asks for. Do not explain, do not add "
    "prose around tool calls, and never nest a tool call inside another one. Quote recorded codes exactly.\n\n"
    + make_system_rules()
)

# With a tools block in exact resolution a model may prefer to search instead of reciting
# (measured on the PR #1 head: 7 of 8 cold ~33K turns answered `grep(pattern="passkey")`).
# Recall is what these tests measure, so the prompt forbids tool calls and a tool-call
# reply is reported as such.
SYSTEM_RECALL = (
    "You are a precise assistant embedded in a tool harness. Passkey questions are recall tests: answer them "
    "directly from the archive text, in the requested format only (NAME=CODE, one per line), and never call a "
    "tool for them. No preamble, no explanation.\n\n"
    + make_system_rules(24, kind="archive")
)

NEEDLE_Q3 = ("\n\nQuestion: state the three exact passkeys recorded in the archive (ALPHA, BETA and GAMMA). "
             "Do not call any tool. Reply with only three lines, each of the form NAME=CODE. No other text.")
NEEDLE_Q3_AGAIN = ("Before using any tool, double-check the archive and state again the three exact passkeys "
                   "ALPHA, BETA and GAMMA. Do not call any tool. Reply with only three lines, each of the form "
                   "NAME=CODE. No other text.")
NEEDLE_Q4 = ("\n\nQuestion: state the four exact passkeys recorded in the archive (ALPHA, BETA, GAMMA and DELTA). "
             "Do not call any tool. Reply with only four lines, each of the form NAME=CODE. No other text.")


def tool_called(reply):
    return reply["finish"] == "tool_calls" or bool(reply["tool_calls"])


class Sizer:
    """Builds documents of a target token length with needles at given depth fractions.
    Lengths are aimed with the server's own tokenizer (count_tokens) and reported as
    measured by usage.prompt_tokens on the real request."""

    def __init__(self, url, system, seed=20261209):
        self.url = url
        self.system = system
        self.rng = random.Random(seed)
        # Large enough that the whole suite never reuses a line at a document start,
        # which would hand a "cold" turn a shared prefix.
        self.lines = make_lines(self.rng, 24000)
        self.cursor = 0
        self.used_codes = set()
        self.base = count_tokens(url, system, "")
        probe = "".join(self.lines[: 600])
        self.tok_per_line = max(1.0, (count_tokens(url, system, probe) - self.base) / 600.0)
        self.needle_cost = count_tokens(url, system, "[CRITICAL RECORD ALPHA] The verified vault_passkey_alpha is COBALT-12345.\n") - self.base

    def build(self, target, depths, names):
        n_needles = len(depths)
        n = max(20, int((target - self.base - n_needles * self.needle_cost) / self.tok_per_line))
        chunk = [self.lines[(self.cursor + i) % len(self.lines)] for i in range(n)]
        self.cursor = (self.cursor + n) % len(self.lines)
        needles = [make_needle(self.rng, nm, self.used_codes) for nm in names]
        parts, prev = [], 0
        for (code, text), f in zip(needles, depths):
            cut = max(prev, min(n, int(n * f)))
            parts.append("".join(chunk[prev:cut]))
            parts.append(text)
            prev = cut
        parts.append("".join(chunk[prev:]))
        return "".join(parts), [c for c, _ in needles]


# --------------------------------------------------------------------------- tool-call validation

def type_ok(value, schema):
    t = schema.get("type")
    if isinstance(t, list):
        return any(type_ok(value, {"type": x, "enum": schema.get("enum")}) for x in t)
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "boolean":
        return isinstance(value, bool)
    if t == "string":
        return isinstance(value, str) and ("enum" not in schema or value in schema["enum"])
    if t == "array":
        return isinstance(value, list)
    if t == "object":
        return isinstance(value, dict)
    if t == "null":
        return value is None
    return True


def validate_call(tc):
    """Problems that would make a harness reject or mis-run this call. Empty list = valid."""
    if not isinstance(tc, dict):
        return ["tool call is not an object"]
    fn = tc.get("function") or {}
    name = fn.get("name")
    spec = TOOLS_BY_NAME.get(name)
    if spec is None:
        return [f"unknown tool {name!r}"]
    raw = fn.get("arguments", "")
    try:
        args = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return [f"arguments are not JSON: {str(raw)[:70]!r}"]
    if not isinstance(args, dict):
        return ["arguments are not an object"]
    params = spec["function"]["parameters"]
    props = params.get("properties", {})
    problems = []
    for req in params.get("required", []):
        if req not in args:
            problems.append(f"missing required {req!r}")
    for key, value in args.items():
        if key not in props:
            problems.append(f"unexpected parameter {key!r}")
        elif not type_ok(value, props[key]):
            problems.append(f"{key!r} is {type(value).__name__}, schema wants {props[key].get('type')}")
    return problems


def norm(value):
    """For comparison with the expected value: numbers approximately, strings without whitespace."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return round(float(value), 4)
    if isinstance(value, str):
        return re.sub(r"\s+", "", value)
    return value


def check_tool_turn(reply, want_name, want_args):
    """Returns (ok, problems, args). want_args: exact values after norm()."""
    problems = []
    if reply["finish"] != "tool_calls":
        problems.append(f"finish_reason={reply['finish']}, expected tool_calls")
    calls = reply["tool_calls"]
    if len(calls) != 1:
        problems.append(f"{len(calls)} tool calls, expected exactly 1")
    for tc in calls:
        problems += validate_call(tc)
    args = {}
    if calls:
        fn = calls[0].get("function") or {}
        if fn.get("name") != want_name:
            problems.append(f"tool {fn.get('name')!r}, expected {want_name!r}")
        try:
            args = json.loads(fn.get("arguments", "{}"))
        except Exception:
            args = {}
        if isinstance(args, dict):
            for key, want in want_args.items():
                if key in args and norm(args[key]) != norm(want):
                    problems.append(f"{key}={args[key]!r}, expected {want!r}")
    return (len(problems) == 0), problems, args


def hit_ratio(reply):
    return reply["timings"].get("prefix_cached_tokens", 0) / max(1, reply["usage"]["prompt_tokens"])


def turn_row(reply):
    t = reply["timings"]
    return {"prompt_tokens": reply["usage"]["prompt_tokens"], "cached": t.get("prefix_cached_tokens", 0),
            "hit_ratio": round(hit_ratio(reply), 4), "prompt_ms": round(t.get("prompt_ms", 0.0), 1),
            "decode_tps": round(t.get("predicted_per_second", 0.0), 1),
            "avg_accepted": round(t.get("avg_accepted", 0.0), 2),
            "completion_tokens": reply["usage"]["completion_tokens"], "finish": reply["finish"]}


# --------------------------------------------------------------------------- tests

def test_t1_health(url):
    st, h = get(url, "/health")
    if st != 200:
        return "FAIL", {"error": f"/health HTTP {st}"}
    rec = {"photon": h.get("photon_enabled"), "dfly2": h.get("dfly2_enabled"),
           "prefix_ring": h.get("prefix_ring_enabled"), "vram_kv_tokens": h.get("max_context_tokens"),
           "capacity_tokens": h.get("total_context_capacity"),
           "version": h.get("version"), "features": h.get("features", [])}
    if not (rec["photon"] and rec["dfly2"] and rec["prefix_ring"]):
        rec["error"] = "server must run with PHOTON, DFly2 and the prefix ring enabled"
        return "FAIL", rec
    return "PASS", rec


def test_t3_front_reuse(url, sizer, front_anchor):
    """(a) the same PHOTON prompt again, (b) a conversation that shares only the front."""
    front_tokens = count_tokens(url, SYSTEM_AGENT, "")
    doc_a, _ = sizer.build(12000, [], [])
    doc_b, _ = sizer.build(12000, [], [])
    q = "\n\nReply with the single word OK and nothing else."
    msgs_a = [{"role": "system", "content": SYSTEM_AGENT}, {"role": "user", "content": doc_a + q}]
    chat(url, msgs_a, max_tokens=8)
    # (a) same prompt again: only a server that captures PHOTON prefills restores anything
    again = chat(url, msgs_a, max_tokens=8)
    # (b) another conversation: only the system prompt + <tools> block is shared
    second = chat(url, [{"role": "system", "content": SYSTEM_AGENT}, {"role": "user", "content": doc_b + q}], max_tokens=8)
    # Boundaries of 2,048 tokens inside the part the server keeps exact.
    reusable = min(front_tokens, max(front_anchor, 0))
    rec = {"front_tokens": front_tokens, "front_anchor_tokens": front_anchor,
           "expected_front_reuse": (reusable // 2048) * 2048,
           "same_prompt_again": turn_row(again),
           "first_turn_of_second_conversation": turn_row(second)}
    return "MEASURE", rec


def test_t2_long_agent(url, sizer, expect_capture, target):
    doc, needles = sizer.build(target, [0.20, 0.55, 0.85], ["ALPHA", "BETA", "GAMMA"])
    steps = [
        ("Start: call get_weather for city \"Hanoi\" with units \"metric\" and days 0.", "get_weather",
         {"city": "Hanoi", "units": "metric", "days": 0},
         '{"city":"Hanoi","units":"metric","temp_c":21.4,"condition":"mist","humidity_pct":88}'),
        ("Now convert 21.4 C to Fahrenheit: call calculator with expression \"21.4*9/5+32\".", "calculator",
         {"expression": "21.4*9/5+32"}, '{"result":70.52,"precision":"float64"}'),
        ("Write that to /tmp/hanoi_weather.txt: call write_file with path \"/tmp/hanoi_weather.txt\", "
         "content \"Hanoi: 21.4 C = 70.52 F, mist\" and overwrite true.", "write_file",
         {"path": "/tmp/hanoi_weather.txt", "overwrite": True}, '{"ok":true,"bytes":29}'),
        ("Call list_directory with path \"/tmp\", recursive false and limit 50.", "list_directory",
         {"path": "/tmp", "recursive": False, "limit": 50},
         '{"entries":["hanoi_weather.txt","notes.md"]}'),
    ]
    intro = ("\n\nThe archive above is reference material. Work through the following steps one at a time, "
             "one tool call per reply. " + steps[0][0])
    msgs = [{"role": "system", "content": SYSTEM_AGENT},
            {"role": "user", "content": doc + intro}]
    turns, failures = [], []
    for i, (instruction, name, want, result) in enumerate(steps):
        if i > 0:
            msgs.append({"role": "user", "content": instruction})
        reply = chat(url, msgs, max_tokens=220)
        row = turn_row(reply)
        ok, problems, args = check_tool_turn(reply, name, want)
        row.update({"turn": i + 1, "tool": name, "valid": ok, "problems": problems})
        turns.append(row)
        if not ok:
            failures.append(f"turn {i + 1}: {problems}")
            row["content_head"] = reply["content"][:160]
        if not reply["tool_calls"]:
            break  # nothing well-formed to append; later turns cannot be meaningful
        tc = reply["tool_calls"][0]
        msgs.append({"role": "assistant", "content": "", "tool_calls": [tc]})
        msgs.append({"role": "tool", "tool_call_id": tc.get("id", f"call_{i}"), "content": result})

    # Four tool turns in a row make a tool call the likely next move; say plainly that this
    # turn is not one, or the reply is a tool call and the recall question goes unanswered.
    final_q = ("\n\nNo more tools. Do not call any tool in this reply and do not write code. "
               "Answer from the archive above in exactly this format, one line each, and nothing else:\n"
               "ALPHA=<passkey>\nBETA=<passkey>\nGAMMA=<passkey>\nF=<fahrenheit value>")
    msgs.append({"role": "user", "content": final_q})
    final = chat(url, msgs, max_tokens=400)
    # A passkey question about "the archive" with a database tool in reach: the model
    # sometimes tries the tool first although the turn forbids it. Follow the agent
    # protocol, report the tool as offline, ask once more, and judge the recall then.
    tool_rounds = 0
    while final["tool_calls"] and tool_rounds < 2:
        for k, tc in enumerate(final["tool_calls"]):
            msgs.append({"role": "assistant", "content": final["content"], "tool_calls": [tc]})
            msgs.append({"role": "tool", "tool_call_id": tc.get("id", f"final_{tool_rounds}_{k}"),
                         "content": "Error: this tool is offline in this environment. Nothing can be queried; "
                                    "use the archive in the conversation."})
        msgs.append({"role": "user", "content": "That failed. Do not call any tool. From the archive above, answer in "
                                                "exactly this format:\nALPHA=<passkey>\nBETA=<passkey>\nGAMMA=<passkey>\nF=<fahrenheit value>"})
        final = chat(url, msgs, max_tokens=400)
        tool_rounds += 1
    frow = turn_row(final)
    found = [n for n in needles if n in final["content"]]
    frow.update({"turn": len(turns) + 1, "needles_found": len(found), "has_fahrenheit": "70.52" in final["content"],
                 "content": final["content"][:200], "tool_rounds": tool_rounds})
    if final["tool_calls"]:
        called = [tc.get("function", {}).get("name") for tc in final["tool_calls"]]
        failures.append(f"final turn kept calling tools ({', '.join(str(c) for c in called)}) instead of answering")
    if len(found) != len(needles):
        failures.append(f"final answer names {len(found)} of {len(needles)} passkeys")
    if not frow["has_fahrenheit"]:
        failures.append("final answer does not contain 70.52")

    if len(turns) == len(steps) and expect_capture:
        cold_ms = turns[0]["prompt_ms"]
        for row in turns[1:]:
            if row["hit_ratio"] < HIT_RATIO_MIN:
                failures.append(f"turn {row['turn']}: restored {row['hit_ratio']:.1%} of the prompt, expected >= {HIT_RATIO_MIN:.0%}")
            if row["prompt_ms"] > WARM_PREFILL_MAX * cold_ms:
                failures.append(f"turn {row['turn']}: prefill {row['prompt_ms']:.0f} ms vs cold {cold_ms:.0f} ms, expected <= {WARM_PREFILL_MAX:.0%} of cold")
    rec = {"target_tokens": target, "turns": turns, "final": frow, "failures": failures,
           "speedup_prefill": (round(turns[0]["prompt_ms"] / max(0.001, sum(t["prompt_ms"] for t in turns[1:]) / max(1, len(turns) - 1)), 1))}
    return ("PASS" if not failures else "FAIL"), rec


def test_t4_paired_recall(url, sizer, expect_capture, samples, target):
    rows = []
    repeats = []
    for i in range(samples):
        doc, needles = sizer.build(target, [0.15, 0.50, 0.85], ["ALPHA", "BETA", "GAMMA"])
        q1 = NEEDLE_Q3
        base = [{"role": "system", "content": SYSTEM_RECALL}, {"role": "user", "content": doc + q1}]
        cold = chat(url, base, max_tokens=160)
        if i == 0:
            # Three identical requests. One that restored tokens did not do the same
            # computation as one that restored nothing (the first request captures the
            # front boundary the second one hits), so only replies with equal `cached`
            # counts are comparable.
            repeats = [cold, chat(url, base, max_tokens=160), chat(url, base, max_tokens=160)]
        tool_result = "".join(make_lines(random.Random(7000 + i), 18))
        warm_msgs = base + [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c_w", "type": "function", "function": {
                "name": "get_weather", "arguments": '{"city":"Hanoi","units":"metric","days":0}'}}]},
            {"role": "tool", "tool_call_id": "c_w", "content": tool_result},
            {"role": "user", "content": NEEDLE_Q3_AGAIN},
        ]
        warm = chat(url, warm_msgs, max_tokens=160)
        rows.append({"sample": i, "needles": needles,
                     "cold_hits": [n in cold["content"] for n in needles], "warm_hits": [n in warm["content"] for n in needles],
                     "cold": turn_row(cold), "warm": turn_row(warm),
                     "cold_tool_call": tool_called(cold), "warm_tool_call": tool_called(warm),
                     "warm_answer": warm["content"][:120]})

    n = len(rows) * 3
    cold_n = sum(sum(r["cold_hits"]) for r in rows)
    warm_n = sum(sum(r["warm_hits"]) for r in rows)
    by_depth = []
    for d in range(3):
        by_depth.append({"depth": [0.15, 0.50, 0.85][d],
                         "cold": sum(r["cold_hits"][d] for r in rows), "warm": sum(r["warm_hits"][d] for r in rows),
                         "of": len(rows)})
    failures = []
    deterministic = None
    determinism_note = "not measured"
    if repeats:
        cached = [r["timings"].get("prefix_cached_tokens", 0) for r in repeats]
        comparable = [(a, b) for a, b in zip(repeats, repeats[1:]) if a["timings"].get("prefix_cached_tokens", 0) == b["timings"].get("prefix_cached_tokens", 0)]
        if comparable:
            deterministic = all(a["content"] == b["content"] for a, b in comparable)
            determinism_note = f"identical requests restored {cached}; replies on equal paths identical: {deterministic}"
        else:
            determinism_note = f"identical requests restored {cached}: no two took the same path, not comparable"
        if deterministic is False:
            failures.append("two identical greedy requests that took the same path gave different answers "
                            "(engine is not deterministic; paired comparisons are noisy)")
    if expect_capture:
        for r in rows:
            # A ring leaf restores turn 1 up to the last 2,048 boundary that lies before
            # the 256-token probe: floor((turn1 - 256) / 2048) * 2048. A server that
            # resumes the live session restores the whole of turn 1's prompt instead.
            # The new suffix (tool call, tool result, question) is ~1,000 tokens by design.
            expected = ((r["cold"]["prompt_tokens"] - 256) // 2048) * 2048
            r["expected_cached"] = expected
            got = r["warm"]["cached"]
            # A restored turn's exact suffix leaves a deeper ring boundary behind (its last
            # 2,048 mark, which needs no probe margin), so a later turn may restore more.
            deeper = expected < got < r["cold"]["prompt_tokens"] and got % 2048 == 0
            r["route"] = ("session-resume" if got == r["cold"]["prompt_tokens"] else
                          "ring" if got == expected else "ring, deeper leaf" if deeper else "none")
            if got != expected and got != r["cold"]["prompt_tokens"] and not deeper:
                failures.append(f"sample {r['sample']}: warm turn restored {got} tokens, expected {expected} "
                                f"(the last 2,048 boundary of turn 1), a deeper 2,048 mark, or "
                                f"{r['cold']['prompt_tokens']} (a session resume)")
    for r in rows:
        for which in ("cold", "warm"):
            if r[f"{which}_tool_call"]:
                failures.append(f"sample {r['sample']}: {which} turn called a tool instead of answering from the archive")
    rec = {"samples": samples, "target_tokens": target, "needles": n, "cold_recall": cold_n, "warm_recall": warm_n,
           "cold_recall_rate": round(cold_n / n, 3), "warm_recall_rate": round(warm_n / n, 3),
           "by_depth": by_depth, "deterministic": deterministic, "determinism_note": determinism_note,
           "failures": failures,
           "mean_prompt_ms": {"cold": round(sum(r["cold"]["prompt_ms"] for r in rows) / len(rows), 1),
                              "warm": round(sum(r["warm"]["prompt_ms"] for r in rows) / len(rows), 1)},
           "rows": rows}
    # Threshold: see RECALL_DROP_MAX.
    if warm_n < cold_n - RECALL_DROP_MAX:
        failures.append(f"warm-turn recall dropped: {warm_n}/{n} vs cold {cold_n}/{n} (allowed drop {RECALL_DROP_MAX} needles)")
        rec["failures"] = failures
    return ("PASS" if not rec["failures"] else "FAIL"), rec



def test_t5_mid_length(url, expect_capture, samples, lengths):
    sizer = Sizer(url, SYSTEM_RECALL, seed=20261210)
    table = []
    for target in lengths:
        hits = 0
        rows = []
        for i in range(samples):
            doc, needles = sizer.build(target, [0.10, 0.40, 0.70, 0.90], ["ALPHA", "BETA", "GAMMA", "DELTA"])
            reply = chat(url, [{"role": "system", "content": SYSTEM_RECALL}, {"role": "user", "content": doc + NEEDLE_Q4}], max_tokens=160)
            found = [n in reply["content"] for n in needles]
            hits += sum(found)
            rows.append({"prompt_tokens": reply["usage"]["prompt_tokens"], "found": found,
                         "tool_call": tool_called(reply), "content": reply["content"][:80]})
        table.append({"target": target, "recall": hits, "of": samples * 4, "rate": round(hits / (samples * 4), 3),
                      "tool_calls": sum(r["tool_call"] for r in rows),
                      "prompt_tokens": [r["prompt_tokens"] for r in rows]})
    return "MEASURE", {"per_length": table, "expect_capture": expect_capture}


def test_t6_decode(url, sizer, expect_capture):
    doc, _ = sizer.build(60000, [], [])
    q = "\n\nCount from 1 to 400, one number per line, and write nothing else."
    base = [{"role": "system", "content": SYSTEM_RECALL}, {"role": "user", "content": doc + q}]
    cold = chat(url, base, max_tokens=2400)
    head = cold["content"][:1200]
    first = [ln.strip() for ln in head.splitlines() if ln.strip().isdigit()]
    stop = first[-1] if first else "300"
    warm_msgs = base + [
        {"role": "assistant", "content": head},
        {"role": "user", "content": f"Continue counting from {stop} up to 1600, one number per line, and write nothing else."},
    ]
    warm = chat(url, warm_msgs, max_tokens=2400)
    rec = {"cold": turn_row(cold), "warm": turn_row(warm), "expect_capture": expect_capture,
           "decode_tps_ratio_warm_over_cold": round(warm["timings"].get("predicted_per_second", 0.0) /
                                                    max(1e-6, cold["timings"].get("predicted_per_second", 0.0)), 2)}
    return "MEASURE", rec


def needle_hits(needles, reply):
    return [n in reply["content"] for n in needles]


def test_t7_routes(url, sizer, samples, target):
    """The same follow-up turn straight after turn 1, and again after another conversation."""
    rows = []
    for i in range(samples):
        doc, needles = sizer.build(target, [0.15, 0.50, 0.85], ["ALPHA", "BETA", "GAMMA"])
        base = [{"role": "system", "content": SYSTEM_RECALL}, {"role": "user", "content": doc + NEEDLE_Q3}]
        cold = chat(url, base, max_tokens=160)
        follow = base + [
            {"role": "assistant", "content": cold["content"]},
            {"role": "user", "content": "\n\nState the three passkeys again, in the same format and nothing else."},
        ]
        direct = chat(url, follow, max_tokens=160)
        # An unrelated conversation: another system prompt, long enough to take over the server.
        other, _ = sizer.build(12000, [], [])
        chat(url, [{"role": "system", "content": SYSTEM_AGENT},
                   {"role": "user", "content": other + "\n\nReply with the single word OK and nothing else."}], max_tokens=8)
        again = chat(url, follow, max_tokens=160)
        boundary = ((cold["usage"]["prompt_tokens"] - 256) // 2048) * 2048
        rows.append({"sample": i, "needles": needles, "ring_boundary": boundary, "turn1_prompt": cold["usage"]["prompt_tokens"],
                     "cold_hits": needle_hits(needles, cold), "direct_hits": needle_hits(needles, direct),
                     "again_hits": needle_hits(needles, again),
                     "cold": turn_row(cold), "direct": turn_row(direct), "again": turn_row(again),
                     "direct_answer": direct["content"][:100], "again_answer": again["content"][:100]})
    n = len(rows) * 3
    cold_n = sum(sum(r["cold_hits"]) for r in rows)
    direct_n = sum(sum(r["direct_hits"]) for r in rows)
    again_n = sum(sum(r["again_hits"]) for r in rows)
    failures = []
    for r in rows:
        for which in ("direct", "again"):
            if r[which]["cached"] < r["ring_boundary"]:
                failures.append(f"sample {r['sample']}: {which} follow-up restored {r[which]['cached']} tokens, "
                                f"expected >= {r['ring_boundary']} (the ring leaf of turn 1)")
            if r[which]["prompt_ms"] > ROUTE_PREFILL_MAX * r["cold"]["prompt_ms"]:
                failures.append(f"sample {r['sample']}: {which} follow-up prefill {r[which]['prompt_ms']:.0f} ms vs cold "
                                f"{r['cold']['prompt_ms']:.0f} ms, expected <= {ROUTE_PREFILL_MAX:.0%} of cold")
    if direct_n < cold_n - RECALL_DROP_MAX:
        failures.append(f"follow-up straight after turn 1 lost needles: {direct_n}/{n} vs cold {cold_n}/{n}")
    if again_n < cold_n - RECALL_DROP_MAX:
        failures.append(f"follow-up after another conversation lost needles: {again_n}/{n} vs cold {cold_n}/{n}")
    rec = {"samples": samples, "target_tokens": target, "needles": n,
           "cold_recall": cold_n, "direct_recall": direct_n, "again_recall": again_n,
           "direct_cached": [r["direct"]["cached"] for r in rows], "again_cached": [r["again"]["cached"] for r in rows],
           "failures": failures, "rows": rows}
    return ("PASS" if not failures else "FAIL"), rec


def test_t8_guest(url, sizer, target):
    """A small unrelated request must not cost the session its state."""
    health = json.loads(urllib.request.urlopen(url + "/health").read().decode())
    if "session_resume" not in health.get("features", []):
        return "MEASURE", {"error": "not exercised: session resume is off on this server "
                                    "(--session-resume enables it and the guest requests with it)"}
    again = "\n\nState the three passkeys again, in the same format and nothing else."
    # Short enough for an exact prefill (no PHOTON): the case an in-place resume is made for.
    doc, needles = sizer.build(5000, [0.15, 0.50, 0.85], ["ALPHA", "BETA", "GAMMA"])
    base = [{"role": "system", "content": SYSTEM_RECALL}, {"role": "user", "content": doc + NEEDLE_Q3}]
    cold = chat(url, base, max_tokens=160)
    if cold["usage"]["prompt_tokens"] >= 8192:
        return "FAIL", {"error": f"conversation is {cold['usage']['prompt_tokens']} tokens, PHOTON territory"}
    turn2 = base + [{"role": "assistant", "content": cold["content"]}, {"role": "user", "content": again}]
    second = chat(url, turn2, max_tokens=160)
    # A new turn of the same session, asked after the guest request. It shares the whole of
    # turn 2, so a server that still holds the session resumes at the end of turn 2's prompt.
    turn3 = turn2 + [{"role": "assistant", "content": second["content"]}, {"role": "user", "content": again}]
    guest = chat(url, [{"role": "system", "content": "You suggest one-word titles. Answer with the title only."},
                       {"role": "user", "content": "A story about a lighthouse keeper and a radio broadcast from the future."}], max_tokens=8)
    third = chat(url, turn3, max_tokens=160)
    # The same turn without a guest in front of it: the answer has to be the same.
    chat(url, base, max_tokens=8)
    second_b = chat(url, turn2, max_tokens=160)
    third_control = chat(url, turn3, max_tokens=160)

    failures = []
    resume_at = second["usage"]["prompt_tokens"]
    if third["timings"].get("prefix_cached_tokens", 0) != resume_at:
        failures.append(f"the turn after the guest request restored {third['timings'].get('prefix_cached_tokens', 0)} tokens, "
                        f"expected {resume_at} (the end of turn 2: the session did not survive the guest)")
    if third["timings"].get("prefix_cached_tokens", 0) != third_control["timings"].get("prefix_cached_tokens", 0):
        failures.append("the turn restored a different count with a guest request in front of it than without")
    if third["content"] != third_control["content"]:
        failures.append("the turn answered differently with a guest request in front of it")
    if sum(needle_hits(needles, third)) < sum(needle_hits(needles, cold)) - RECALL_DROP_MAX:
        failures.append("the turn after the guest request lost needles")
    if not guest["content"].strip():
        failures.append("the guest request produced no text")
    rec = {"target_tokens": 5000, "guest_prompt_tokens": guest["usage"]["prompt_tokens"], "resume_at": resume_at,
           "turn2": turn_row(second), "after_guest": turn_row(third), "control": turn_row(third_control),
           "cold": turn_row(cold), "answer": third["content"][:100], "failures": failures}
    return ("PASS" if not failures else "FAIL"), rec


def test_t9_cancel(url, sizer, target):
    """Requests whose client is gone must stop: a long generation and a long prefill."""
    import socket
    from urllib.parse import urlparse
    u = urlparse(url)
    host, port = u.hostname, u.port or 80

    def abandon(payload, after_s):
        body = json.dumps(payload).encode()
        head = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode()
        s = socket.create_connection((host, port), timeout=10)
        s.sendall(head + body)
        time.sleep(after_s)
        s.close()

    def idle_after(payload, after_s, limit_s):
        t0 = time.time()
        abandon(payload, after_s)
        while time.time() - t0 < limit_s:
            st, h = get(url, "/health")
            if st == 200 and not h.get("busy"):
                return round(time.time() - t0, 1), round(time.time() - t0 - after_s, 1)
            time.sleep(0.25)
        return None, None

    doc, _ = sizer.build(target, [], [])
    gen_payload = {"model": MODEL_ID, "messages": [{"role": "user", "content": "Write a very long story about tides."}],
                   "max_tokens": 3000, "temperature": 0.7, "enable_thinking": False, "stream": False}
    pre_payload = {"model": MODEL_ID, "messages": [{"role": "system", "content": SYSTEM_RECALL},
                                                   {"role": "user", "content": doc + "\n\nReply with the single word OK."}],
                   "max_tokens": 16, "temperature": 0.0, "enable_thinking": False, "stream": False}
    gen_idle_s, gen_after_s = idle_after(gen_payload, 3.0, 60.0)
    pre_idle_s, pre_after_s = idle_after(pre_payload, 1.5, 60.0)
    probe = chat(url, [{"role": "user", "content": "Reply with the single word OK."}], max_tokens=8)
    failures = []
    if gen_idle_s is None:
        failures.append("server still busy 60 s after the client of a 3,000-token generation went away")
    elif gen_after_s > 8.0:
        failures.append(f"generation went on {gen_after_s:.1f} s after the client went away")
    if pre_idle_s is None:
        failures.append("server still busy 60 s after the client of a 134K-token prefill went away")
    elif pre_after_s > 8.0:
        failures.append(f"prefill went on {pre_after_s:.1f} s after the client went away")
    if not probe["content"].strip():
        failures.append("the server did not answer normally afterwards")
    st, h = get(url, "/health")
    rec = {"target_tokens": target, "generation_idle_after_s": gen_after_s, "prefill_idle_after_s": pre_after_s,
           "health_errors": h.get("errors"), "failures": failures}
    return ("PASS" if not failures else "FAIL"), rec


# --------------------------------------------------------------------------- main

def pretty(tid, r):
    """The numbers a human needs per test; the JSON dump has everything else."""
    def row(label, t):
        print(f"    {label:<10} in={t['prompt_tokens']:>7} cached={t['cached']:>7} ({t['hit_ratio']:6.1%}) "
              f"prefill={t['prompt_ms']:>8.0f} ms  decode={t['decode_tps']:>6.1f} tok/s  acc={t['avg_accepted']:.2f}  "
              f"out={t['completion_tokens']:>4} {t.get('valid', '')}")

    if tid == "T3":
        print(f"    front anchor {r['front_anchor_tokens']} tokens; shared front ~{r['front_tokens']} tokens, "
              f"of which {r['expected_front_reuse']} can be reused")
        row("same", r["same_prompt_again"])
        row("2nd conv", r["first_turn_of_second_conversation"])
    elif tid == "T2":
        for t in r["turns"]:
            row(f"turn {t['turn']}", {**t, "valid": "ok" if t["valid"] else "INVALID " + "; ".join(t["problems"])})
        f = r["final"]
        print(f"    turn {f['turn']} (answer): needles {f['needles_found']}/3, fahrenheit={f['has_fahrenheit']}, "
              f"tool rounds {f.get('tool_rounds', 0)}, {f['content'][:90]!r}")
        print(f"    mean warm / cold prefill speedup: {r['speedup_prefill']}x")
    elif tid == "T4":
        print(f"    needles found: cold {r['cold_recall']}/{r['needles']} ({r['cold_recall_rate']:.0%}), "
              f"warm {r['warm_recall']}/{r['needles']} ({r['warm_recall_rate']:.0%}); deterministic={r['deterministic']}")
        print(f"    {r['determinism_note']}")
        for d in r["by_depth"]:
            print(f"      depth {d['depth']:.0%}: cold {d['cold']}/{d['of']}  warm {d['warm']}/{d['of']}")
        print(f"    mean prefill ms: cold {r['mean_prompt_ms']['cold']}, warm {r['mean_prompt_ms']['warm']}")
    elif tid == "T5":
        for t in r["per_length"]:
            print(f"    ~{t['target']} tokens: recall {t['recall']}/{t['of']} ({t['rate']:.0%}); "
                  f"tool-call replies {t['tool_calls']}/{t['of'] // 4}; "
                  f"actual lengths {min(t['prompt_tokens'])}..{max(t['prompt_tokens'])}")
    elif tid == "T6":
        row("cold", r["cold"])
        row("warm", r["warm"])
        print(f"    decode speed warm / cold = {r['decode_tps_ratio_warm_over_cold']}x")
    elif tid == "T7":
        print(f"    needles found: cold {r['cold_recall']}/{r['needles']}, follow-up straight after "
              f"{r['direct_recall']}/{r['needles']}, after another conversation {r['again_recall']}/{r['needles']}")
        for x in r["rows"]:
            print(f"      sample {x['sample']}: restored straight after {x['direct']['cached']} "
                  f"({x['direct']['prompt_ms']:.0f} ms), after another conversation {x['again']['cached']} "
                  f"({x['again']['prompt_ms']:.0f} ms); cold {x['cold']['prompt_ms']:.0f} ms")
    elif tid == "T8":
        row("turn 2", r["turn2"])
        row("after", r["after_guest"])
        row("control", r["control"])
        print(f"    guest prompt {r['guest_prompt_tokens']} tokens; turn 3 resumes at {r['resume_at']}; answer {r['answer']!r}")
    elif tid == "T9":
        print(f"    idle {r['generation_idle_after_s']} s after the generation's client went away, "
              f"{r['prefill_idle_after_s']} s after the prefill's client went away")
    elif "error" in r:
        print("    " + r["error"].strip().splitlines()[-1][:200])
    for problem in r.get("failures", []):
        print(f"    ! {problem}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--label", default="server")
    ap.add_argument("--out", default="", help="write the full result as JSON to this path")
    ap.add_argument("--expect-capture", choices=["auto", "yes", "no"], default="auto")
    ap.add_argument("--samples", type=int, default=8, help="T4 conversations (3 needles each)")
    ap.add_argument("--mid-samples", type=int, default=5, help="T5 conversations per length")
    ap.add_argument("--long-target", type=int, default=130000, help="T2 prompt length in tokens")
    ap.add_argument("--needle-target", type=int, default=33000, help="T4 prompt length in tokens")
    ap.add_argument("--front-tokens", type=int, default=512,
                    help="what the server was started with for --photon-front-exact (default 512)")
    ap.add_argument("--skip", default="", help="tests to skip, e.g. 2,6")
    args = ap.parse_args()
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}

    results = {"label": args.label, "url": args.url, "tests": {}, "order": []}

    def record(tid, status, rec):
        results["tests"][tid] = {"status": status, **rec}
        results["order"].append(tid)
        print(f"\n[{status}] {tid}")
        pretty(tid, rec)
        return rec

    try:
        t1_status, t1 = test_t1_health(args.url)
    except Exception as e:
        print(f"server unreachable: {e}")
        return 2
    record("T1", t1_status, t1)
    if t1.get("version"):
        print(f"    server version {t1['version']}; features {t1['features']}")
    if t1_status != "PASS":
        print(json.dumps(results, indent=1))
        return 1

    expect = None
    if args.expect_capture == "yes":
        expect = True
    elif args.expect_capture == "no":
        expect = False

    sizer = Sizer(args.url, SYSTEM_RECALL, seed=20261209)

    if "3" not in skip:
        try:
            r = record("T3", *test_t3_front_reuse(args.url, sizer, args.front_tokens))
            leaf_hit = r["same_prompt_again"]["cached"]
            hit = r["first_turn_of_second_conversation"]["cached"]
            if expect is None:
                expect = leaf_hit > 0
                results["tests"]["T3"]["status"] = "PASS"
                print(f"[PASS] T3 (capture support {'detected' if expect else 'not found'}: "
                      f"the same PHOTON prompt again restored {leaf_hit} tokens)")
            else:
                r["failures"] = []
                shared = r["expected_front_reuse"]
                if expect and leaf_hit <= 0:
                    r["failures"].append("server was expected to capture PHOTON prefills, yet the same prompt "
                                         "again restored nothing")
                if expect and shared >= 2048 and hit != shared:
                    r["failures"].append(f"second conversation restored {hit} front tokens, expected {shared} "
                                         f"(the 2,048 boundaries inside the shared {r['front_tokens']}-token front)")
                if (not expect) and (hit != 0 or leaf_hit != 0):
                    r["failures"].append(f"server was expected not to capture PHOTON prefills, yet restored {hit} tokens")
                results["tests"]["T3"]["status"] = "PASS" if not r["failures"] else "FAIL"
                print(f"[{results['tests']['T3']['status']}] T3 (asserted)")
        except Exception:
            traceback.print_exc()
            record("T3", "FAIL", {"error": traceback.format_exc()[-600:]})
    results["expect_capture"] = expect
    print(f"\ncapture expected for this server: {expect}")

    if "2" not in skip and expect is not None:
        try:
            record("T2", *test_t2_long_agent(args.url, sizer, expect, args.long_target))
        except Exception:
            traceback.print_exc()
            record("T2", "FAIL", {"error": traceback.format_exc()[-600:]})
    if "4" not in skip and expect is not None:
        try:
            record("T4", *test_t4_paired_recall(args.url, sizer, expect, args.samples, args.needle_target))
        except Exception:
            traceback.print_exc()
            record("T4", "FAIL", {"error": traceback.format_exc()[-600:]})
    if "5" not in skip:
        try:
            record("T5", *test_t5_mid_length(args.url, expect, args.mid_samples, [8500, 9500, 10500, 13000]))
        except Exception:
            traceback.print_exc()
            record("T5", "FAIL", {"error": traceback.format_exc()[-600:]})
    features = t1.get("features", [])
    if "7" not in skip and expect:
        try:
            record("T7", *test_t7_routes(args.url, sizer, max(2, args.samples // 3), args.needle_target))
        except Exception:
            traceback.print_exc()
            record("T7", "FAIL", {"error": traceback.format_exc()[-600:]})
    if "8" not in skip and expect and "guest" in features:
        try:
            record("T8", *test_t8_guest(args.url, sizer, args.needle_target))
        except Exception:
            traceback.print_exc()
            record("T8", "FAIL", {"error": traceback.format_exc()[-600:]})
    if "9" not in skip and expect and "cancel" in features:
        try:
            record("T9", *test_t9_cancel(args.url, sizer, args.long_target))
        except Exception:
            traceback.print_exc()
            record("T9", "FAIL", {"error": traceback.format_exc()[-600:]})
    if "6" not in skip and expect is not None:
        try:
            record("T6", *test_t6_decode(args.url, sizer, expect))
        except Exception:
            traceback.print_exc()
            record("T6", "FAIL", {"error": traceback.format_exc()[-600:]})

    n_fail = sum(1 for t in results["tests"].values() if t["status"] == "FAIL")
    results["summary"] = {"pass": sum(1 for t in results["tests"].values() if t["status"] == "PASS"),
                          "fail": n_fail,
                          "measure": sum(1 for t in results["tests"].values() if t["status"] == "MEASURE")}
    print("\n==== summary ====")
    for tid in results["order"]:
        t = results["tests"][tid]
        print(f"  {tid}: {t['status']}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)
        print(f"full results: {args.out}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
