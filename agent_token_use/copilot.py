"""GitHub Copilot CLI reader, read-only. Copilot home = $COPILOT_HOME or ~/.copilot (%USERPROFILE%\\.copilot on Windows).

Copilot bills premium requests (its own AI units, total_nano_aiu / copilotUsage.totalNanoAiu), not dollars: that figure
is ignored. Rows keep tokens and model; cost comes from prices.json by model like every agent, so a Claude or GPT model
gets a list-price reference value and any other model shows as not priced. provider = "github-copilot" (who bills it).
Never read: ~/.config/github-copilot/*, auth.db, data.db, workspace.yaml, or any message or tool text.

ASSUMED SCHEMA (the CLI is closed source; from tokscale's parsers and tests, PRs junhoyeo/tokscale#1346 and #1601,
read 2026-11-20; not checked against a real install). Unknown lines, types and columns are skipped.
  session-state/<session id>/events.jsonl, one JSON event per line: {type, id, timestamp (ISO), data}
    session.start         data.sessionId, data.context.cwd (or .gitRoot)
    session.model_change  data.newModel ("auto" ignored)
    session.usage_record  per request: data.usage {model, inputTokens (includes cache), outputTokens, cacheReadTokens,
                          cacheWriteTokens, reasoningTokens}
    assistant.usage       assumed the same shape (data.usage or data); read only when a file has no usage_record lines
    session.shutdown      data.modelMetrics {model: {usage: {...same token names}}}, cumulative: read only when a file
                          has no per-request lines (the last shutdown = the session total, one row per model)
  session-store.db (newer builds stopped writing it), sqlite read with mode=ro:
    assistant_usage_events(id, session_id, model, copilot_usage_model, input_tokens (includes cache), output_tokens,
                           cache_read_tokens, cache_write_tokens?, reasoning_tokens, created_at? (ISO or "YYYY-MM-DD HH:MM:SS"))
    sessions(id, cwd, created_at)  older dbs lack cache_write_tokens and the events' created_at (then the session's is used)
Both sources can hold one session: a session with events.jsonl rows is not read again from the db (events first).
Copilot Chat in VS Code 1.148 runs on this engine (agent host, provider copilotcli; seen on Windows 2026-11-29): its
sessions land in the same session-state/ with the same events (producer "copilot-agent", like the CLI). A chat opened
without a folder gets cwd <copilot home>/chats/<chat id>: those rows are VS Code's (source copilot-vscode, no project).
"""
import json
import os
import re
from pathlib import Path

from . import reader

SOURCE = "copilot"
LABEL = "GitHub Copilot CLI"
PROVIDER = "github-copilot"
PER_REQUEST = ("session.usage_record", "assistant.usage")
VSCODE = "copilot-vscode"
# shortcut: only folderless VS Code chats are told apart; one opened on a folder has that cwd and counts as the CLI
CHAT_DIR = re.compile(r"[\\/]\.copilot[\\/]chats[\\/][^\\/]+[\\/]?$", re.I)


def homes(cfg):
    dirs = cfg["sources"].get(SOURCE)
    if dirs:
        return [Path(os.path.expanduser(d)) for d in dirs]
    h = os.environ.get("COPILOT_HOME")
    return [Path(os.path.expanduser(h)) if h else Path.home() / ".copilot"]


def found(cfg):
    return any((h / "session-state").is_dir() or (h / "session-store.db").is_file() for h in homes(cfg))


def model_name(m):
    """Copilot writes Claude ids with dots ('claude-sonnet-4.5'); prices.json and Claude Code use 'claude-sonnet-4-5'."""
    if not isinstance(m, str) or not m.strip():
        return None
    m = m.strip()
    return re.sub(r"(?<=\d)\.(?=\d)", "-", m) if m.lower().startswith("claude-") else m


def _tokens(u):
    cr, cw = reader.n(u.get("cacheReadTokens")), reader.n(u.get("cacheWriteTokens"))
    return dict(input=max(0, reader.n(u.get("inputTokens")) - cr - cw), output=reader.n(u.get("outputTokens")),
                cache_read=cr, cache_write=cw)


def parse_events(path, history_start, stats):
    session, project, model, source = Path(path).parent.name, None, None, SOURCE
    per = {t: [] for t in PER_REQUEST}  # (key, ts, model, tokens) per event type
    shutdown = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            stats["lines"] += 1
            try:
                d = json.loads(line)
            except ValueError:
                stats["malformed"] += 1
                continue
            data = d.get("data") if isinstance(d, dict) else None
            if not isinstance(data, dict):
                continue
            t = d.get("type")
            if t == "session.start":
                session = data.get("sessionId") if isinstance(data.get("sessionId"), str) and data["sessionId"] else session
                ctx = data.get("context") if isinstance(data.get("context"), dict) else {}
                if isinstance(ctx.get("cwd"), str) and CHAT_DIR.search(ctx["cwd"]):
                    source = VSCODE
                else:
                    project = reader.project_of(ctx.get("cwd")) or reader.project_of(ctx.get("gitRoot")) or project
            elif t == "session.model_change":
                nm = data.get("newModel")
                model = nm if isinstance(nm, str) and nm and nm != "auto" else model
            elif t in per:
                u = data.get("usage") if isinstance(data.get("usage"), dict) else data
                ts = reader.iso(d.get("timestamp"))
                if ts and ts >= history_start:
                    per[t].append((d.get("id") or f"line-{i}", ts, u.get("model") or data.get("model") or model, _tokens(u)))
            elif t == "session.shutdown" and isinstance(data.get("modelMetrics"), dict):
                shutdown = (d.get("id") or f"line-{i}", reader.iso(d.get("timestamp")), data["modelMetrics"])
    got = per["session.usage_record"] or per["assistant.usage"]
    if not got and shutdown and shutdown[1] and shutdown[1] >= history_start:
        sid, ts, metrics = shutdown
        got = [(f"{sid}:{m}", ts, m, _tokens(v["usage"])) for m, v in metrics.items()
               if isinstance(v, dict) and isinstance(v.get("usage"), dict)]
    rows = [reader.row(source, f"cp:{session}:e:{k}", path, ts, model_name(m), PROVIDER, project, session, **tk)
            for k, ts, m, tk in got]
    return [r for r in rows if r["input"] or r["output"] or r["cache_read"] or r["cache_write_5m"]]


def read_db(path, history_start, skip=()):
    db = reader.open_ro(path)
    try:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "assistant_usage_events" not in tables:
            return []
        cols = reader.columns(db, "assistant_usage_events")
        scols = reader.columns(db, "sessions") if "sessions" in tables else set()

        def c(name, alias="e", cs=cols):
            return f"{alias}.{name}" if name in cs else "NULL"
        join = "LEFT JOIN sessions s ON s.id = e.session_id" if "id" in scols else ""
        raw = db.execute(f"""SELECT {c('id')}, {c('session_id')}, {c('created_at')}, {c('created_at', 's', scols) if join else 'NULL'},
            {c('copilot_usage_model')}, {c('model')}, {c('cwd', 's', scols) if join else 'NULL'}, {c('input_tokens')},
            {c('output_tokens')}, {c('cache_read_tokens')}, {c('cache_write_tokens')} FROM assistant_usage_events e {join}""").fetchall()
    finally:
        db.close()
    rows = []
    for i, (rid, sid, ts, sts, um, m, cwd, inp, out, cr, cw) in enumerate(raw):
        ts = reader.iso(ts) or reader.iso(sts)
        if not ts or ts < history_start or sid in skip:
            continue
        cr, cw = reader.n(cr), reader.n(cw)
        r = reader.row(SOURCE, f"cp:{sid}:db:{rid if rid is not None else i}", path, ts,
                       model_name(um if isinstance(um, str) and um.strip() else m), PROVIDER, reader.project_of(cwd), sid,
                       input=max(0, reader.n(inp) - cr - cw), output=out, cache_read=cr, cache_write=cw)
        if r["input"] or r["output"] or r["cache_read"] or r["cache_write_5m"]:
            rows.append(r)
    return rows


def ingest(conn, cfg, verbose=False):
    stats = reader.new_stats()
    for h in homes(cfg):
        state = h / "session-state"
        if state.is_dir():
            reader.ingest_files(conn, cfg, SOURCE, sorted(state.glob("*/events.jsonl")), parse_events, verbose, stats)
        db = h / "session-store.db"
        if db.is_file():  # Copilot CLI not installed here: quiet
            done = {s for (s,) in conn.execute("SELECT DISTINCT session FROM usage WHERE source IN (?,?) AND path LIKE ?",
                                               (SOURCE, VSCODE, str(state) + "%"))}
            reader.ingest_db(conn, cfg, SOURCE, db, lambda p, hs: read_db(p, hs, done), verbose, stats)
    return stats
