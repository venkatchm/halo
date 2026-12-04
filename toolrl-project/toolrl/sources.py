"""Download and normalise public tool-calling datasets into one canonical record shape.

Canonical record (one per source row):
    id, source, license,
    tools:    [{"type": "function", "function": {"name", "description", "parameters": <JSON schema object>}}]
    messages: OpenAI-shape conversation (user / assistant with tool_calls / tool), system turn dropped
              because the Qwen3 chat template renders the tool block itself from `tools`
    query:    first user message (used for decontamination and splitting)
    gold:     calls the FIRST assistant turn should make ([] = answer without a tool) or None if unverifiable

Downloads use plain HTTPS from huggingface.co; a gated repo (xLAM-60k) needs HF_TOKEN in the environment and
the dataset's terms accepted on the Hub. Nothing is uploaded.
"""

from __future__ import annotations

import ast
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from toolrl.reward import parse_tool_calls


@dataclass(frozen=True)
class Source:
    name: str
    repo: str
    filename: str
    license: str
    gated: bool
    use_sft: bool
    use_grpo: bool
    note: str = ""


SOURCES: dict[str, Source] = {
    "toolace": Source("toolace", "Team-ACE/ToolACE", "data.json", "apache-2.0", False, True, True,
                      "11.3k synthetic multi-turn; pythonic calls; BFCL-like format -> decontaminate hard"),
    "hermes": Source("hermes", "NousResearch/hermes-function-calling-v1", "func-calling-singleturn.json",
                     "apache-2.0", False, True, True, "1.9k single-turn, often parallel calls"),
    "xlam_irrelevance": Source("xlam_irrelevance", "MadeAgents/xlam-irrelevance-7.5k",
                               "xlam-7.5k-irrelevancek.json", "cc-by-4.0", False, True, True,
                               "7.5k queries where no tool fits -> abstention"),
    "glaive": Source("glaive", "glaiveai/glaive-function-calling-v2", "glaive-function-calling-v2.json",
                     "apache-2.0", False, True, False, "113k multi-turn chats; SFT only (capped)"),
    "xlam60k": Source("xlam60k", "Salesforce/xlam-function-calling-60k", "xlam_function_calling_60k.json",
                      "cc-by-4.0", True, True, True, "GATED: needs HF_TOKEN + accepted terms"),
}


def download(src: Source, raw_dir: Path) -> Path | None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / f"{src.name}.json"
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    url = f"https://huggingface.co/datasets/{src.repo}/resolve/main/{src.filename}"
    req = urllib.request.Request(url)
    token = os.environ.get("HF_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    except urllib.error.HTTPError as e:
        dest.unlink(missing_ok=True)
        print(f"[download] {src.repo}: HTTP {e.code} ({'gated: set HF_TOKEN and accept terms' if e.code in (401, 403) else e.reason})")
        return None
    return dest


# ---------------------------------------------------------------- schema helpers

_TYPE_MAP = {"str": "string", "string": "string", "int": "integer", "integer": "integer", "float": "number",
             "number": "number", "bool": "boolean", "boolean": "boolean", "dict": "object", "object": "object",
             "list": "array", "array": "array", "tuple": "array", "any": "string"}


def _json_type(t: Any) -> str:
    if not isinstance(t, str):
        return "string"
    base = t.split(",")[0].strip().lower()
    base = re.sub(r"\[.*\]", "", base)  # List[str] -> list
    return _TYPE_MAP.get(base, "string")


def normalize_schema(params: Any) -> dict:
    """BFCL/ToolACE ('type': 'dict') and xLAM ({arg: {type: 'str, optional'}}) -> JSON-schema object."""
    if not isinstance(params, dict):
        return {"type": "object", "properties": {}, "required": []}
    if "properties" in params or params.get("type") in ("dict", "object"):
        props = params.get("properties") or {}
        out_props = {}
        for k, v in props.items():
            v = dict(v) if isinstance(v, dict) else {"type": "string"}
            v["type"] = _json_type(v.get("type", "string")) if not isinstance(v.get("type"), list) else v["type"]
            out_props[k] = v
        req = params.get("required") or []
        if not isinstance(req, list):
            req = []
        return {"type": "object", "properties": out_props, "required": [r for r in req if r in out_props]}
    # xLAM style: every key is a parameter
    props, req = {}, []
    for k, v in params.items():
        v = dict(v) if isinstance(v, dict) else {}
        raw_t = str(v.get("type", "str"))
        p = {"type": _json_type(raw_t), "description": v.get("description", "")}
        if "default" in v and v["default"] not in (None, ""):
            p["default"] = v["default"]
        if "optional" not in raw_t.lower() and "default" not in v:
            req.append(k)
        props[k] = p
    return {"type": "object", "properties": props, "required": req}


def to_tool(fn: dict) -> dict:
    if not isinstance(fn, dict):
        fn = {}
    if "function" in fn and isinstance(fn["function"], dict):
        fn = fn["function"]
    return {"type": "function", "function": {
        "name": str(fn.get("name", "")).strip(),
        "description": str(fn.get("description", "")),
        "parameters": normalize_schema(fn.get("parameters", {})),
    }}


def schema_defaults(tools: list[dict]) -> dict[str, dict]:
    out = {}
    for t in tools:
        f = t["function"]
        d = {k: v["default"] for k, v in f["parameters"].get("properties", {}).items()
             if isinstance(v, dict) and "default" in v}
        if d:
            out[f["name"]] = d
    return out


def assistant_calls_msg(calls: list[dict]) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
        for c in calls]}


# ---------------------------------------------------------------- pythonic call parsing (ToolACE)

def _split_top_level_calls(s: str) -> list[tuple[str, str]] | None:
    s = s.strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    s = s[1:-1]
    calls, i, n = [], 0, len(s)
    while i < n:
        while i < n and s[i] in " ,\n\t":
            i += 1
        if i >= n:
            break
        j = s.find("(", i)
        if j < 0:
            return None
        name = s[i:j].strip()
        depth, k, quote = 0, j, None
        while k < n:
            ch = s[k]
            if quote:
                if ch == "\\":
                    k += 2
                    continue
                if ch == quote:
                    quote = None
            elif ch in "\"'":
                quote = ch
            elif ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        if k >= n or not name:
            return None
        calls.append((name, s[j + 1:k]))
        i = k + 1
    return calls


def parse_pythonic_calls(s: str) -> list[dict] | None:
    parts = _split_top_level_calls(s)
    if not parts:
        return None
    out = []
    for name, args_src in parts:
        try:
            node = ast.parse(f"f({args_src})", mode="eval").body
            if node.args:
                return None
            args = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
        except (SyntaxError, ValueError, TypeError):
            # true/false/null JSON literals sometimes appear
            try:
                fixed = re.sub(r"\btrue\b", "True", re.sub(r"\bfalse\b", "False", re.sub(r"\bnull\b", "None", args_src)))
                node = ast.parse(f"f({fixed})", mode="eval").body
                args = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
            except Exception:
                return None
        out.append({"name": name, "arguments": args})
    return out


# ---------------------------------------------------------------- per-source normalisers

def norm_toolace(row: dict, idx: int) -> dict | None:
    sysmsg = row.get("system", "")
    m = sysmsg.find("invoke:")
    if m < 0:
        return None
    try:
        fns, _ = json.JSONDecoder().raw_decode(sysmsg[sysmsg.find("[", m):])
    except (json.JSONDecodeError, ValueError):
        return None
    tools = [to_tool(f) for f in fns]
    msgs, gold, first_seen = [], None, False
    pending_calls: list[dict] = []
    for turn in row.get("conversations", []):
        role, val = turn.get("from"), turn.get("value", "")
        if role == "user":
            msgs.append({"role": "user", "content": val})
        elif role == "assistant":
            calls = parse_pythonic_calls(val) if val.strip().startswith("[") else None
            if calls:
                msgs.append(assistant_calls_msg(calls))
                pending_calls = calls
            else:
                msgs.append({"role": "assistant", "content": val})
                pending_calls = []
            if not first_seen:
                first_seen = True
                gold = calls if calls else ([] if not val.strip().startswith("[") else None)
        elif role == "tool":
            name = pending_calls[0]["name"] if len(pending_calls) == 1 else None
            msgs.append({"role": "tool", "content": val, **({"name": name} if name else {})})
    if not msgs or msgs[0]["role"] != "user":
        return None
    return {"tools": tools, "messages": msgs, "query": msgs[0]["content"], "gold": gold}


def norm_hermes(row: dict, idx: int) -> dict | None:
    tools_raw = row.get("tools")
    if isinstance(tools_raw, str):
        try:
            tools_raw = json.loads(tools_raw)
        except json.JSONDecodeError:
            return None
    if not tools_raw:
        return None
    tools = [to_tool(t) for t in tools_raw]
    msgs, gold = [], None
    for turn in row.get("conversations", []):
        role, val = turn.get("from"), turn.get("value", "")
        if role == "human":
            msgs.append({"role": "user", "content": val})
        elif role == "gpt":
            p = parse_tool_calls(val)
            if p.format_ok and p.calls:
                msgs.append(assistant_calls_msg(p.calls))
                if gold is None:
                    gold = p.calls
            else:
                msgs.append({"role": "assistant", "content": val})
                if gold is None:
                    gold = []
    if not msgs or msgs[0]["role"] != "user" or not gold:
        # Hermes text-only replies are often refusals of answerable requests: too noisy to teach abstention.
        return None
    return {"tools": tools, "messages": msgs, "query": msgs[0]["content"], "gold": gold}


def _xlam_tools(raw: Any) -> list[dict]:
    if isinstance(raw, str):
        raw = json.loads(raw)
    return [to_tool(t) for t in raw]


def norm_xlam(row: dict, idx: int) -> dict | None:
    try:
        tools = _xlam_tools(row["tools"])
        answers = json.loads(row["answers"]) if isinstance(row["answers"], str) else row["answers"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    calls = [{"name": a["name"], "arguments": a.get("arguments", {}) or {}} for a in answers]
    msgs = [{"role": "user", "content": row["query"]}]
    msgs.append(assistant_calls_msg(calls) if calls else {
        "role": "assistant",
        "content": "None of the available tools can answer this request, so I can't call one. "
                   "I can help if you share more details or if a suitable tool becomes available."})
    return {"tools": tools, "messages": msgs, "query": row["query"], "gold": calls}


_GLAIVE_TURN = re.compile(r"(USER|ASSISTANT|FUNCTION RESPONSE):\s*")
_GLAIVE_CALL = re.compile(r"<functioncall>\s*(\{.*\})", re.DOTALL)


def _glaive_call(text: str) -> dict | None:
    m = _GLAIVE_CALL.search(text)
    if not m:
        return None
    body = m.group(1).replace("<|endoftext|>", "").strip()
    nm = re.search(r'"name"\s*:\s*"([^"]+)"', body)
    am = re.search(r'"arguments"\s*:\s*\'(.*)\'\s*\}\s*$', body, re.DOTALL)
    if not nm:
        return None
    try:
        args = json.loads(am.group(1)) if am else json.loads(body).get("arguments", {})
        if isinstance(args, str):
            args = json.loads(args)
    except (json.JSONDecodeError, AttributeError):
        return None
    return {"name": nm.group(1), "arguments": args if isinstance(args, dict) else {}}


def norm_glaive(row: dict, idx: int) -> dict | None:
    sysmsg = row.get("system", "")
    start = sysmsg.find("{")
    if start < 0:
        return None
    fns, dec, s = [], json.JSONDecoder(), sysmsg[start:]
    while s.strip():
        s = s.lstrip()
        try:
            obj, end = dec.raw_decode(s)
        except json.JSONDecodeError:
            break
        fns.append(obj)
        s = s[end:]
    if not fns:
        return None
    tools = [to_tool(f) for f in fns]
    parts = _GLAIVE_TURN.split(row.get("chat", ""))
    msgs, last_call = [], None
    for role, text in zip(parts[1::2], parts[2::2]):
        text = text.replace("<|endoftext|>", "").strip()
        if role == "USER":
            msgs.append({"role": "user", "content": text})
        elif role == "ASSISTANT":
            call = _glaive_call(text) if "<functioncall>" in text else None
            if "<functioncall>" in text and not call:
                return None
            msgs.append(assistant_calls_msg([call]) if call else {"role": "assistant", "content": text})
            last_call = call
        else:
            msgs.append({"role": "tool", "content": text, **({"name": last_call["name"]} if last_call else {})})
    if not msgs or msgs[0]["role"] != "user" or msgs[-1]["role"] == "user":
        return None
    return {"tools": tools, "messages": msgs, "query": msgs[0]["content"], "gold": None}


NORMALIZERS: dict[str, Callable[[dict, int], dict | None]] = {
    "toolace": norm_toolace, "hermes": norm_hermes, "xlam_irrelevance": norm_xlam,
    "xlam60k": norm_xlam, "glaive": norm_glaive,
}


def iter_records(name: str, path: Path, limit: int | None = None) -> Iterator[dict]:
    src = SOURCES[name]
    data = json.loads(path.read_text())
    n_ok = 0
    for i, row in enumerate(data):
        rec = NORMALIZERS[name](row, i)
        if rec is None or not rec["tools"] or any(not t["function"]["name"] for t in rec["tools"]):
            continue
        rec.update({"id": f"{name}-{i}", "source": name, "license": src.license})
        rec["defaults"] = schema_defaults(rec["tools"])
        yield rec
        n_ok += 1
        if limit and n_ok >= limit:
            break
