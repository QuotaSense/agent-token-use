"""Cline reader (VS Code extension saoudrizwan.claude-dev, and the Cline CLI). Reads
<editor User>/globalStorage/saoudrizwan.claude-dev/tasks/<task id>/ui_messages.json (Code, Code - Insiders, VSCodium,
Cursor, VS Code Server; profiles too) and ~/.cline/data/tasks/<task id>/ui_messages.json ($CLINE_DIR/data/tasks), read-only.

Schema (apps/vscode/src/core/storage/disk.ts, read 2026-11-20; docs/research/integrations-priority-2026-11.md rank 7):
ui_messages.json is a JSON array of {ts (epoch ms), type, say, text}. say == "api_req_started" (and "deleted_api_reqs",
the summed usage of requests a checkpoint restore removed from the list) carries text = a JSON string
{tokensIn, tokensOut, cacheWrites, cacheReads, cost, request, ...}. Only the four token counts are kept; `request` and
every other say/ask message hold chat text and are never kept, logged or stored. tokensIn is net of cache (assumed from
Cline's Anthropic-style usage chunks). cost is ignored: rows are priced from prices.json.
The model comes from task_metadata.json model_usage[] {ts, model_id, model_provider_id}: the latest entry at or before
the request. api_conversation_history.json (the full chat) is never opened. No project: Cline keeps the task's folder
in editor state, not in these files. CLI ~/.cline/data/tasks is assumed to use the same layout (not verified).

Cline CLI 3.x (seen 3.0.76, 2026-11-29) writes ~/.cline/data/sessions/<id>/<id>.messages.json instead:
{sessionId, messages: [{role, ts (epoch ms), modelInfo {id, provider}, metrics {inputTokens, outputTokens,
cacheReadTokens, cacheWriteTokens}, content}]}. One row per assistant message with metrics; content is never kept.
inputTokens there includes the cache reads (they sum to the session's usage total and each call's cacheReadTokens equals
the previous call's inputTokens), so input is stored net. Project: the cwd field of the sibling <id>.json.
"""
import json
import os
from pathlib import Path

from . import omp, reader

SOURCE = "cline"
LABEL = "Cline"
EXT = "saoudrizwan.claude-dev"
USAGE_SAYS = ("api_req_started", "deleted_api_reqs")


def roots(cfg):
    dirs = cfg["sources"].get(SOURCE)
    if dirs:
        return [Path(os.path.expanduser(d)) for d in dirs]
    cli = Path(os.environ.get("CLINE_DIR") or Path.home() / ".cline") / "data"
    return [g / "tasks" for g in reader.global_storage(reader.editor_user_dirs(), EXT)] + [cli / "tasks", cli / "sessions"]


def task_files(dirs, globs=("*/ui_messages.json",)):
    return [p for d in dirs if d.is_dir() for g in globs for p in sorted(d.glob(g))]


def found(cfg):
    return any(d.is_dir() for d in roots(cfg))


def models(task_dir):
    """[(ts ms, model, provider)] oldest first, from task_metadata.json; [] when missing or malformed."""
    try:
        with open(task_dir / "task_metadata.json", encoding="utf-8", errors="replace") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return []
    use = d.get("model_usage") if isinstance(d, dict) else None
    out = [(u.get("ts") or 0, u.get("model_id"), u.get("model_provider_id")) for u in use or []
           if isinstance(u, dict) and isinstance(u.get("model_id"), str)]
    return sorted(out, key=lambda x: x[0] if isinstance(x[0], (int, float)) else 0)


def parse_task(path, history_start, stats, source=SOURCE, prefix="cl"):
    """One task's ui_messages.json -> rows. Also used for Kilo Code's legacy Cline-style tasks (kilo.py)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        msgs = json.load(f)  # not JSON: ValueError, counted as malformed by ingest_files
    if not isinstance(msgs, list):
        raise ValueError("not a message list")
    task, use, rows = Path(path).parent.name, models(Path(path).parent), []
    for i, m in enumerate(msgs):
        if not isinstance(m, dict) or m.get("say") not in USAGE_SAYS:
            continue
        stats["lines"] += 1
        try:
            info = json.loads(m.get("text") or "")
        except (TypeError, ValueError):
            stats["malformed"] += 1
            continue
        if not isinstance(info, dict):
            stats["malformed"] += 1
            continue
        tok = [reader.n(info.get(k)) for k in ("tokensIn", "tokensOut", "cacheReads", "cacheWrites")]
        ts = reader.iso(m.get("ts"))
        if not any(tok) or not ts or ts < history_start:
            continue  # a request still streaming or cancelled before usage came back
        at = m.get("ts") if isinstance(m.get("ts"), (int, float)) else 0
        model, prov = next(((x[1], x[2]) for x in reversed(use) if (x[0] or 0) <= at), (use[0][1], use[0][2]) if use else (None, None))
        rows.append(reader.row(source, f"{prefix}:{task}:{m.get('ts')}:{i}", path, ts, model,
                               omp.provider(prov or "", model), None, task, input=tok[0], output=tok[1], cache_read=tok[2],
                               cache_write=tok[3]))
    return rows


def parse_session(path, history_start, stats):
    """One Cline CLI <id>.messages.json -> rows."""
    with open(path, encoding="utf-8", errors="replace") as f:
        d = json.load(f)
    if not isinstance(d, dict) or not isinstance(d.get("messages"), list):
        raise ValueError("not a session file")
    session = d.get("sessionId") if isinstance(d.get("sessionId"), str) else Path(path).parent.name
    try:
        with open(Path(path).with_name(Path(path).name.replace(".messages.json", ".json")), encoding="utf-8") as f:
            meta = json.load(f)
        cwd = meta.get("cwd") if isinstance(meta, dict) else None
    except (OSError, ValueError):
        cwd = None
    rows = []
    for i, m in enumerate(d["messages"]):
        if not isinstance(m, dict) or m.get("role") != "assistant" or not isinstance(m.get("metrics"), dict):
            continue
        stats["lines"] += 1
        u, mi = m["metrics"], m.get("modelInfo") if isinstance(m.get("modelInfo"), dict) else {}
        inp, out, cr, cw = (reader.n(u.get(k)) for k in ("inputTokens", "outputTokens", "cacheReadTokens", "cacheWriteTokens"))
        ts = reader.iso(m.get("ts"))
        if not (inp or out) or not ts or ts < history_start:
            continue
        model = mi.get("id") if isinstance(mi.get("id"), str) else None
        rows.append(reader.row(SOURCE, f"clc:{session}:{m.get('ts')}:{i}", path, ts, model,
                               omp.provider(mi.get("provider") if isinstance(mi.get("provider"), str) else "", model),
                               reader.project_of(cwd), session, input=max(0, inp - cr), output=out, cache_read=cr,
                               cache_write=cw))
    return rows


def parse_file(path, history_start, stats):
    return (parse_session if path.name.endswith(".messages.json") else parse_task)(path, history_start, stats)


def ingest(conn, cfg, verbose=False):
    return reader.ingest_files(conn, cfg, SOURCE, task_files(roots(cfg), ("*/ui_messages.json", "*/*.messages.json")),
                               parse_file, verbose)
