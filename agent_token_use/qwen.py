"""Qwen Code session reader. Reads ~/.qwen/projects/<project_id>/chats/<sessionId>.jsonl (0.29+; older builds
~/.qwen/tmp/<project_id>/chats/) read-only. ~/.qwen/usage_record.jsonl only repeats the chats' per-session totals: not read.

Usage lives on records with type 'assistant': usageMetadata (Gemini API names: promptTokenCount includes
cachedContentTokenCount; output with thinking is totalTokenCount - promptTokenCount, thoughtsTokenCount is never added), plus model, uuid, sessionId, timestamp and cwd.
Only those are read. message (the reply), tool results and every other text field are never stored.
Provider = who bills the request: the last 'system'/'session_model' record's systemPayload.baseUrl (endpoint host),
else the last authType (session_model, or a user record's executionContext), else the model name.
Limits: only ACP/daemon sessions write session_model (with baseUrl); the TUI logs authType alone, so an 'openai'
authType without a baseUrl (OPENAI_BASE_URL, settings.json modelProviders) falls back to the model name. settings.json
is never read: it holds API keys beside the endpoints.
"""
import json
import os
from pathlib import Path

from . import hermes, reader, store

SOURCE = "qwen-code"
LABEL = "Qwen Code"


def source_dirs(cfg):
    dirs = cfg["sources"].get(SOURCE) or [str(Path.home() / ".qwen" / d) for d in ("projects", "tmp")]
    return [Path(os.path.expanduser(d)) for d in dirs]


def files(cfg):
    for root in source_dirs(cfg):
        if root.is_dir():
            yield from sorted(p for p in root.glob("*/chats/**/*.jsonl") if p.is_file())


def found(cfg):
    return any(r.is_dir() for r in source_dirs(cfg))


def provider(model):
    """Qwen Code runs Qwen models by default (Qwen OAuth 'coder-model'); any other OpenAI-compatible model by its name."""
    m = (model or "").lower()
    by = store.provider_for_model(m)
    return by if by != "unknown" else "qwen" if "qwen" in m or m == "coder-model" else "unknown"


AUTH = {"qwen-oauth": "qwen", "qwen-subscription": "qwen", "gemini": "google", "vertex-ai": "google",
        "anthropic": "anthropic"}  # authTypes whose endpoint is the maker's own (absent a baseUrl)


def parse_file(path, history_start, stats):
    rows, url, auth = {}, "", ""
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            stats["lines"] += 1
            try:
                d = json.loads(line)
            except ValueError:
                stats["malformed"] += 1
                continue
            if not isinstance(d, dict):
                continue
            sp, ec = d.get("systemPayload"), d.get("executionContext")
            if d.get("subtype") == "session_model" and isinstance(sp, dict):
                url = sp.get("baseUrl") if isinstance(sp.get("baseUrl"), str) else ""
                auth = sp.get("authType") if isinstance(sp.get("authType"), str) else auth
            elif isinstance(ec, dict) and isinstance(ec.get("authType"), str):
                url = url if ec["authType"] == auth else ""  # auth switched since the recorded endpoint
                auth = ec["authType"]
            if d.get("type") != "assistant" or not isinstance(d.get("usageMetadata"), dict):
                continue
            u, ts = d["usageMetadata"], reader.iso(d.get("timestamp"))
            if not ts or ts < history_start:
                continue
            session = d.get("sessionId") or Path(path).stem
            prompt, tool = reader.n(u.get("promptTokenCount")), reader.n(u.get("toolUsePromptTokenCount"))
            cached = min(reader.n(u.get("cachedContentTokenCount")), prompt)
            # Qwen Code's own rule: output with thinking = total - prompt. The OpenAI-compatible converter counts thinking
            # inside candidatesTokenCount, Gemini outside it; adding thoughtsTokenCount would double count the first.
            output = max(reader.n(u.get("candidatesTokenCount")), reader.n(u.get("totalTokenCount")) - prompt - tool)
            key = f"qw:{session}:{d.get('uuid') or stats['lines']}"
            prov = hermes.endpoint_provider(url, d.get("model")) or AUTH.get(auth) or provider(d.get("model"))
            rows[key] = reader.row(SOURCE, key, path, ts, d.get("model"), prov, reader.project_of(d.get("cwd")), session,
                                   input=prompt - cached + tool, output=output,
                                   cache_read=cached)
    return list(rows.values())


def ingest(conn, cfg, verbose=False):
    return reader.ingest_files(conn, cfg, SOURCE, files(cfg), parse_file, verbose)
