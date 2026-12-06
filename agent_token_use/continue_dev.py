"""Continue (continue.dev) reader. Reads ~/.continue/dev_data/devdata.sqlite ($CONTINUE_GLOBAL_DIR/dev_data on a
custom dir; %USERPROFILE%\\.continue on Windows) read-only (sqlite mode=ro).

Table tokens_generated (model, provider, tokens_prompt, tokens_generated, timestamp), one row per request
(core/data/devdataSqlite.ts, read 2026-11-20). Thin data: no cache split, no session, no project; those stay empty.
Nothing else in the db is read. Module name has a suffix because `continue` is a Python keyword.

The Continue CLI (cn 1.5.x, seen 2026-11-29) writes no devdata.sqlite. It keeps ~/.continue/sessions/<id>.json:
{sessionId, workspaceDirectory, history: [{message: {role, content, usage}}], usage}, the assistant messages' usage being
the raw OpenAI shape {prompt_tokens (includes cached), prompt_tokens_details.cached_tokens, completion_tokens, model}.
One row per such message; content is never kept. Only snake_case usage is read: the IDE extension's camelCase session
usage (if any) is already counted from tokens_generated. Messages carry no time: every row gets the session's
dateCreated from sessions/sessions.json, else the file's mtime. ~/.continue/logs/cn.log holds no token counts.
"""
import json
import os
from pathlib import Path

from . import omp, reader

SOURCE = "continue"
LABEL = "Continue"
QUERY = "SELECT rowid, model, provider, tokens_prompt, tokens_generated, timestamp FROM tokens_generated"


def db_path(cfg):
    dirs = cfg["sources"].get(SOURCE)
    if dirs:
        return Path(os.path.expanduser(dirs[0]))
    return Path(os.environ.get("CONTINUE_GLOBAL_DIR") or Path.home() / ".continue") / "dev_data" / "devdata.sqlite"


def found(cfg):
    return db_path(cfg).is_file() or bool(session_files(cfg))


def read_rows(path, history_start):
    db = reader.open_ro(path)
    try:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        raw = db.execute(QUERY).fetchall() if "tokens_generated" in tables else []
    finally:
        db.close()
    rows = []
    for rid, model, prov, inp, out, ts in raw:
        ts = reader.iso(ts)
        if not ts or ts < history_start or not (reader.n(inp) or reader.n(out)):
            continue
        rows.append(reader.row(SOURCE, f"ct:{rid}:{ts}", path, ts, model, omp.provider(prov or "", model),
                               input=inp, output=out))
    return rows


def session_files(cfg):
    d = db_path(cfg).parent.parent / "sessions"
    return sorted(p for p in d.glob("*.json") if p.name != "sessions.json") if d.is_dir() else []


def created(path):
    """The session's dateCreated (epoch ms string) from sessions.json; the file's mtime when missing."""
    try:
        with open(path.with_name("sessions.json"), encoding="utf-8") as f:
            idx = json.load(f)
        got = next((s.get("dateCreated") for s in idx if isinstance(s, dict) and s.get("sessionId") == path.stem), None)
    except (OSError, ValueError, TypeError):
        got = None
    return reader.iso(got) or reader.iso(path.stat().st_mtime)


def parse_session(path, history_start, stats):
    with open(path, encoding="utf-8", errors="replace") as f:
        d = json.load(f)
    if not isinstance(d, dict) or not isinstance(d.get("history"), list):
        raise ValueError("not a session file")
    ts, session, rows = created(path), d.get("sessionId") or path.stem, []
    if not ts or ts < history_start:
        return rows
    for i, h in enumerate(d["history"]):
        m = h.get("message") if isinstance(h, dict) else None
        u = m.get("usage") if isinstance(m, dict) and m.get("role") == "assistant" else None
        if not isinstance(u, dict) or "prompt_tokens" not in u:
            continue
        stats["lines"] += 1
        det = u.get("prompt_tokens_details") if isinstance(u.get("prompt_tokens_details"), dict) else {}
        cached, model = reader.n(det.get("cached_tokens")), u.get("model")
        if not (reader.n(u.get("prompt_tokens")) or reader.n(u.get("completion_tokens"))):
            continue
        rows.append(reader.row(SOURCE, f"cn:{session}:{i}", path, ts, model, omp.provider("", model),
                               reader.project_of(d.get("workspaceDirectory")), session,
                               input=max(0, reader.n(u.get("prompt_tokens")) - cached), output=u.get("completion_tokens"),
                               cache_read=cached))
    return rows


def ingest(conn, cfg, verbose=False):
    stats = reader.new_stats()
    p = db_path(cfg)
    if p.is_file():  # Continue not installed here: quiet
        reader.ingest_db(conn, cfg, SOURCE, p, read_rows, verbose, stats)
    return reader.ingest_files(conn, cfg, SOURCE, session_files(cfg), parse_session, verbose, stats)
