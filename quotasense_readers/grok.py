"""Grok reader: both CLIs that keep their data in $GROK_HOME or ~/.grok, read-only.

- Grok Build (xAI's own CLI): sessions/<cwd-key>/<session>/updates.jsonl. Lines whose params.update.sessionUpdate is
  'turn_completed' carry usage.modelUsage {<model>: {inputTokens, outputTokens, cachedReadTokens, cacheCreationTokens}}
  (or the same counts directly on usage). inputTokens include both cache counts, so they are subtracted. The sibling
  summary.json gives info.cwd (project) and current_model_id (model when modelUsage is missing). One row per model per
  turn: a turn can cover several API calls, so the >200k price tier is applied per turn (an approximation).
  usage.costUsdTicks is ignored: rows are priced from prices.json.
- grok-cli (superagent-ai, community): grok.db (sqlite, mode=ro), table usage_events (one row per call: model,
  input_tokens, output_tokens; no cache split) joined to sessions.cwd_at_start. Never transcripts, titles or recaps.
Provider: xai, unless the model name says otherwise. grok-cli can point at another OpenAI-compatible endpoint, but
only through $GROK_BASE_URL (default https://api.x.ai/v1): neither grok.db nor ~/.grok/user-settings.json records it,
so a grok model served by another endpoint still shows as xai (the limit of a model-name fallback).
"""
import json
import os
from pathlib import Path

from . import reader, store

SOURCE = "grok"
LABEL = "Grok"
CLI_QUERY = """
SELECT u.id, u.session_id, u.created_at, u.model, u.input_tokens, u.output_tokens, {cwd}
FROM usage_events u {join}
"""


def home(cfg):
    dirs = cfg["sources"].get(SOURCE) or [os.environ.get("GROK_HOME") or str(Path.home() / ".grok")]
    return Path(os.path.expanduser(dirs[0]))


def found(cfg):
    h = home(cfg)
    return (h / "sessions").is_dir() or (h / "grok.db").is_file()


def provider(model):
    by = store.provider_for_model(model)
    return "xai" if by == "unknown" else by


def _summary(path):
    try:
        with open(Path(path).with_name("summary.json"), encoding="utf-8") as f:
            s = json.load(f)
    except (OSError, ValueError):
        return None, None
    info = s.get("info") if isinstance(s, dict) and isinstance(s.get("info"), dict) else {}
    return info.get("cwd"), s.get("current_model_id") if isinstance(s, dict) else None


def parse_updates(path, history_start, stats):
    cwd, default_model = _summary(path)
    proj, rows = reader.project_of(cwd), {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            stats["lines"] += 1
            if '"turn_completed"' not in line:
                continue  # streamed chunks hold reply text: not even parsed
            try:
                d = json.loads(line)
            except ValueError:
                stats["malformed"] += 1
                continue
            p = d.get("params") if isinstance(d, dict) and isinstance(d.get("params"), dict) else {}
            up = p.get("update") if isinstance(p.get("update"), dict) else {}
            u = up.get("usage")
            if up.get("sessionUpdate") != "turn_completed" or not isinstance(u, dict):
                continue
            meta = p.get("_meta") if isinstance(p.get("_meta"), dict) else {}
            ts = reader.iso(meta.get("agentTimestampMs") or d.get("timestamp"))
            if not ts or ts < history_start:
                continue
            session = p.get("sessionId") or Path(path).parent.name
            per = u.get("modelUsage") if isinstance(u.get("modelUsage"), dict) and u["modelUsage"] else {default_model: u}
            for model, mu in per.items():
                if not isinstance(mu, dict):
                    continue
                cr, cw = reader.n(mu.get("cachedReadTokens")), reader.n(mu.get("cacheCreationTokens"))
                key = f"gk:{session}:{meta.get('eventId') or ts}:{model}"
                rows[key] = reader.row(SOURCE, key, path, ts, model, provider(model), proj, session,
                                       input=max(0, reader.n(mu.get("inputTokens")) - cr - cw),
                                       output=mu.get("outputTokens"), cache_read=cr, cache_write=cw)
    return [r for r in rows.values() if r["input"] or r["output"] or r["cache_read"]]


def read_cli_db(path, history_start):
    db = reader.open_ro(path)
    try:
        cwd = "cwd_at_start" in reader.columns(db, "sessions")
        raw = db.execute(CLI_QUERY.format(cwd="s.cwd_at_start" if cwd else "NULL",
                                          join="LEFT JOIN sessions s ON s.id = u.session_id" if cwd else "")).fetchall()
    finally:
        db.close()
    rows = []
    for rid, sid, ts, model, inp, out, cwd in raw:
        ts = reader.iso(ts)
        if ts and ts >= history_start:
            rows.append(reader.row(SOURCE, f"gc:{rid}", path, ts, model, provider(model), reader.project_of(cwd), sid,
                                   input=inp, output=out))
    return rows


def ingest(conn, cfg, verbose=False):
    h, stats = home(cfg), reader.new_stats()
    if (h / "sessions").is_dir():
        reader.ingest_files(conn, cfg, SOURCE, sorted(h.glob("sessions/*/*/updates.jsonl")), parse_updates, verbose, stats)
    if (h / "grok.db").is_file():
        reader.ingest_db(conn, cfg, SOURCE, h / "grok.db", read_cli_db, verbose, stats)
    return stats
