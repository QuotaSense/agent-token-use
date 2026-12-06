"""GitHub Copilot Chat in VS Code reader. Reads, read-only, the chat session files VS Code writes per workspace:
<editor User>/workspaceStorage/<hash>/chatSessions/<session>.json[l] and globalStorage/emptyWindowChatSessions/ (Code,
Code - Insiders, VSCodium, VS Code Server; profiles too). The workspace's folder name (workspace.json "folder") is the
project.
VS Code 1.148 (seen on Windows 2026-11-29) writes none of these: Copilot Chat runs on the Copilot CLI engine and its
sessions are read by copilot.py from ~/.copilot/session-state (folderless chats tagged copilot-vscode there).

ASSUMED SCHEMA (third-party description, https://usekibble.com/blog/where-github-copilot-keeps-its-usage-logs,
2026-09-10; docs/research/integrations-priority-2026-11.md rank 5; not verified in VS Code source, no real install seen):
- <session>.json (older builds): the whole session {sessionId, requests: [...]}.
- <session>.jsonl (current builds): a change log. Line 1 is the initial state (bare, or {"kind": 0, "v": state}); each
  later line is one op {kind, k: path (list of keys/indices), v: value, i: index}: kind 1 = set k to v, 2 = splice/push
  v into the list at k from index i (truncating from i; append when i is absent), 3 = delete k. Names ("set", "push",
  "splice", "delete") and long keys (op/path/value/index) are accepted too. Replayed in memory; when both files exist
  for a session only the .jsonl counts.
- requests[] {requestId, timestamp (epoch ms), modelId, result {metadata {resolvedModel, modelTotals}}}: modelTotals
  (also accepted on the request or on result) is a list of {modelId, inputTokens (includes cached), outputTokens,
  cachedTokens}; Auto mode puts the model that ran in resolvedModel. Older records keep only the last call's usage
  ({promptTokens|inputTokens, completionTokens|outputTokens} under result.metadata.usage or result.usage).
  No cache writes are recorded.
The files hold the whole chat (prompts, replies, file contents): it is decoded in memory and only the fields above are
kept; no text is logged or stored. Copilot bills premium requests, not tokens: rows carry provider "github-copilot",
tokens and the model, and are priced from prices.json as a reference value where the model is known (else unpriced).
"""
import json
import os
import re
from pathlib import Path
from urllib.parse import unquote, urlparse

from . import reader

SOURCE = "copilot-vscode"
LABEL = "GitHub Copilot (VS Code)"
PROVIDER = "github-copilot"
EDITORS = reader.EDITORS[:3]  # Cursor has its own chat, not Copilot's session files
SET, PUSH, DELETE = {1, "set"}, {2, "push", "splice", "append"}, {3, "delete"}
CLAUDE_DOT = re.compile(r"^(claude-[a-z]+-\d+)\.(\d+)")  # Copilot's 'claude-sonnet-4.5' is prices.json's 'claude-sonnet-4-5'


def user_dirs(cfg):
    dirs = cfg["sources"].get(SOURCE)
    return [Path(os.path.expanduser(d)) for d in dirs] if dirs else reader.editor_user_dirs(EDITORS)


def session_files(cfg):
    out = []
    for u in user_dirs(cfg):
        for d in sorted(u.glob("workspaceStorage/*/chatSessions")) + sorted(u.glob("profiles/*/workspaceStorage/*/chatSessions")) + \
                [g for g in reader.global_storage([u], "emptyWindowChatSessions") if g.is_dir()]:
            files = sorted(d.glob("*.json")) + sorted(d.glob("*.jsonl"))
            live = {p.stem for p in files if p.suffix == ".jsonl"}
            out += [p for p in files if p.suffix == ".jsonl" or p.stem not in live]
    return out


def found(cfg):
    return bool(session_files(cfg))


def _get(e, *keys):
    return next((e[k] for k in keys if k in e), None)


def _walk(obj, path, make=False):
    """(parent container, last key) for a path, or (None, None) when it does not resolve."""
    if isinstance(path, str):
        path = [int(p) if p.isdigit() else p for p in re.split(r"[./]", path) if p]
    if not isinstance(path, list) or not path:
        return None, None
    for k in path[:-1]:
        if isinstance(obj, dict) and k not in obj and make:
            obj[k] = {}
        if isinstance(obj, dict) and k in obj:
            obj = obj[k]
        elif isinstance(obj, list) and isinstance(k, int) and -len(obj) <= k < len(obj):
            obj = obj[k]
        else:
            return None, None
    return obj, path[-1]


def replay(lines, stats):
    """The session state after applying the change log. Unknown or unresolvable ops are skipped (malformed)."""
    state = None
    for line in lines:
        if not line.strip():
            continue
        stats["lines"] += 1
        try:
            e = json.loads(line)
        except ValueError:
            stats["malformed"] += 1
            continue
        if not isinstance(e, dict):
            stats["malformed"] += 1
            continue
        kind = _get(e, "kind", "op", "type")
        if state is None:
            state = _get(e, "v", "value") if kind in (0, "initial") else e
            continue
        parent, key = _walk(state, _get(e, "k", "path"), make=kind in SET)
        v = _get(e, "v", "value")
        if parent is None:
            stats["malformed"] += 1
        elif kind in SET and isinstance(parent, dict):
            parent[key] = v
        elif kind in SET and isinstance(parent, list) and isinstance(key, int) and -len(parent) <= key < len(parent):
            parent[key] = v
        elif kind in PUSH:
            arr = parent.get(key) if isinstance(parent, dict) else parent[key] if isinstance(key, int) and -len(parent) <= key < len(parent) else None
            if isinstance(parent, dict) and arr is None:
                arr = parent[key] = []
            i = _get(e, "i", "index", "start")
            if not isinstance(arr, list):
                stats["malformed"] += 1
            elif isinstance(i, int):
                n = _get(e, "deleteCount", "count")
                arr[i:i + n if isinstance(n, int) else len(arr)] = v if isinstance(v, list) else [v]
            else:
                arr.extend(v if isinstance(v, list) else [v])
        elif kind in DELETE and isinstance(parent, dict):
            parent.pop(key, None)
        elif kind in DELETE and isinstance(parent, list) and isinstance(key, int) and -len(parent) <= key < len(parent):
            del parent[key]
        else:
            stats["malformed"] += 1
    return state


def model_name(m):
    """'copilot/gpt-5.1' -> 'gpt-5.1'; 'claude-sonnet-4.5' -> 'claude-sonnet-4-5' (prices.json ids)."""
    if not isinstance(m, str) or not m.strip():
        return None
    return CLAUDE_DOT.sub(r"\1-\2", m.strip().rsplit("/", 1)[-1])


def project(path):
    """Folder name from the workspace's workspace.json ({"folder": "file:///..."}); None for an empty window."""
    try:
        with open(Path(path).parent.parent / "workspace.json", encoding="utf-8") as f:
            folder = json.load(f).get("folder")
    except (OSError, ValueError, AttributeError):
        return None
    return reader.project_of(unquote(urlparse(folder).path)) if isinstance(folder, str) else None


def usage(req):
    """[(model or None, input incl. cache, output, cached)] for one request."""
    res = req.get("result") if isinstance(req.get("result"), dict) else {}
    meta = res.get("metadata") if isinstance(res.get("metadata"), dict) else {}
    totals = next((x for x in (req.get("modelTotals"), meta.get("modelTotals"), res.get("modelTotals")) if isinstance(x, list)), None)
    if totals is None:
        u = next((x for x in (meta.get("usage"), res.get("usage"), req.get("usage")) if isinstance(x, dict)), None)
        totals = [u] if u else []
    return [(_get(t, "modelId", "model"), _get(t, "inputTokens", "promptTokens"), _get(t, "outputTokens", "completionTokens"),
             _get(t, "cachedTokens", "cacheReadTokens")) for t in totals if isinstance(t, dict)]


def parse_file(path, history_start, stats):
    with open(path, encoding="utf-8", errors="replace") as f:
        if Path(path).suffix == ".jsonl":
            state = replay(f, stats)
        else:
            stats["lines"] += 1
            state = json.load(f)  # not JSON: ValueError, counted as malformed by ingest_files
    if not isinstance(state, dict) or not isinstance(state.get("requests"), list):
        return []
    session, proj, rows = state.get("sessionId") or Path(path).stem, project(path), {}
    for i, req in enumerate(state["requests"]):
        if not isinstance(req, dict):
            continue
        ts = reader.iso(req.get("timestamp"))
        if not ts or ts < history_start:
            continue
        meta = (req.get("result") or {}).get("metadata") if isinstance(req.get("result"), dict) else None
        resolved = meta.get("resolvedModel") if isinstance(meta, dict) else None
        for m, inp, out, cached in usage(req):
            cached = reader.n(cached)
            inp = max(0, reader.n(inp) - cached)  # inputTokens include the cached ones
            if not (inp or reader.n(out) or cached):
                continue  # a turn cancelled before usage came back
            model = model_name(m) or model_name(resolved) or model_name(req.get("modelId"))
            key = f"cpv:{session}:{req.get('requestId') or i}:{model}"
            rows[key] = reader.row(SOURCE, key, path, ts, model, PROVIDER, proj, session, input=inp, output=out,
                                   cache_read=cached)
    return list(rows.values())


def ingest(conn, cfg, verbose=False):
    return reader.ingest_files(conn, cfg, SOURCE, session_files(cfg), parse_file, verbose)
