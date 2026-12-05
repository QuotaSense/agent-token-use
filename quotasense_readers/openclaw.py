"""OpenClaw reader. Root: $OPENCLAW_STATE_DIR, else $OPENCLAW_HOME, else ~/.openclaw plus every named profile's
~/.openclaw-<profile> (openclaw --profile <name>; seen as ~/.openclaw-qs-test, 2026-11-29) (all OSes). Read-only.

1. JSONL transcripts, agents/<agentId>/sessions/<session>.jsonl (verified on a 2026.7 install, 2026-11-20): the pi /
   oh-my-pi format, read with omp.parse_file. "message" lines with message.role "assistant" carry message.provider,
   message.model and message.usage {input, output, cacheRead, cacheWrite}; the "session" line has id and cwd.
   Rotated copies (<session>.jsonl.deleted.<ts>, .jsonl.bak-<n>-<ts>) and pre-compaction checkpoints
   (<session>.checkpoint.<id>.jsonl) are read too: each holds usage the live file no longer has, and a message seen
   in two files is one row (same id). <session>.trajectory.jsonl (traces) and sessions.json are never read.
2. Per-agent SQLite, agents/<agentId>/agent/openclaw-agent.sqlite (2026.11 build, seen 2026-11-29; no sessions/ dir):
   table transcript_events (session_id, seq, event_json, event_zstd, ...), one event per row shaped like the JSONL lines
   above: most rows carry plain event_json, a large one only a zstd-compressed event_zstd. zstd needs Python 3.14
   (compression.zstd); on older Pythons zstd-only rows are skipped and one note says so. Only transcript_events is read: never auth_profile_store / auth_profile_state, memory or cache tables.
usage.cost is ignored: rows are priced from prices.json. Message text is decoded in memory only and never kept.
"""
import json
import os
import re
from pathlib import Path

from . import omp, reader

try:
    from compression import zstd
except ImportError:  # Python < 3.14
    zstd = None

SOURCE = "openclaw"
LABEL = "OpenClaw"
LOG = re.compile(r"^[^.]+(\.checkpoint\.[^.]+)?\.jsonl(\.deleted\..+|\.bak-.+)?$")
MAX_BYTES = 64 * 1024 * 1024  # decoded size cap per event


def homes(cfg):
    dirs = cfg["sources"].get(SOURCE)
    if dirs:
        return [Path(os.path.expanduser(dirs[0]))]
    env = os.environ.get("OPENCLAW_STATE_DIR") or os.environ.get("OPENCLAW_HOME")
    if env:
        return [Path(env)]
    return [Path.home() / ".openclaw"] + sorted(Path.home().glob(".openclaw-*"))


def found(cfg):
    return any((h / "agents").is_dir() for h in homes(cfg))


def logs(cfg):
    return [p for h in homes(cfg) for p in sorted((h / "agents").glob("*/sessions/*")) if LOG.match(p.name) and p.is_file()]


def retag(rows):
    """omp.parse_file's rows as OpenClaw's: source openclaw, ids ocl:<session>:<message id>; rows without tokens dropped."""
    out = []
    for r in rows:
        if r["input"] or r["output"] or r["cache_read"] or r["cache_write_5m"]:
            r["source"], r["id"] = SOURCE, "ocl:" + r["id"].split(":", 1)[1]
            out.append(r)
    return out


def parse_log(path, history_start, stats):
    return retag(omp.parse_file(path, history_start, stats))


def read_db(path, history_start, stats):
    """transcript_events rows -> usage rows (tolerant: column names read from the table)."""
    db = reader.open_ro(path)
    try:
        if "transcript_events" not in {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}:
            return []
        cols = reader.columns(db, "transcript_events")
        if not {"event_json", "event_zstd"} & cols:
            return []
        pick = lambda c: c if c in cols else "NULL"  # noqa: E731
        raw = db.execute(f"SELECT rowid, {pick('session_id')}, {pick('event_json')}, {pick('event_zstd')} FROM transcript_events").fetchall()
    finally:
        db.close()
    rows, cwd, skipped = {}, {}, False
    for rid, sid, text, blob in raw:
        stats["lines"] += 1
        if text is None and zstd is None:  # Python < 3.14: zstd-only event detected, not parsed (one note, from ingest)
            skipped = skipped or blob is not None
            continue
        try:
            d = json.loads(text if text is not None else zstd.ZstdDecompressor().decompress(blob, max_length=MAX_BYTES))
        except (TypeError, ValueError) + ((zstd.ZstdError,) if zstd else ()):
            stats["malformed"] += 1
            continue
        if not isinstance(d, dict):
            continue
        sid = sid or d.get("sessionId") or d.get("session_id") or "?"
        if d.get("type") == "session" and isinstance(d.get("cwd"), str):
            cwd[sid] = d["cwd"]
            continue
        m = d.get("message")
        if d.get("type") != "message" or not isinstance(m, dict) or m.get("role") != "assistant" or not isinstance(m.get("usage"), dict):
            continue
        u, ts = m["usage"], reader.iso(d.get("timestamp") or m.get("timestamp"))
        if not ts or ts < history_start:
            continue
        model = m.get("model") if isinstance(m.get("model"), str) else None
        key = f"ocl:{sid}:{d.get('id') or rid}"
        rows[key] = (sid, reader.row(SOURCE, key, path, ts, model, omp.provider(m.get("provider") if isinstance(m.get("provider"), str) else "", model),
                                     None, sid, input=u.get("input"), output=u.get("output"), cache_read=u.get("cacheRead"),
                                     cache_write=u.get("cacheWrite")))
    stats["zstd_skipped"] = stats.get("zstd_skipped", 0) + skipped
    out = []
    for sid, r in rows.values():
        r["project"] = reader.project_of(cwd.get(sid)) or "?"
        if r["input"] or r["output"] or r["cache_read"] or r["cache_write_5m"]:
            out.append(r)
    return out


def ingest(conn, cfg, verbose=False):
    stats = reader.new_stats()
    reader.ingest_files(conn, cfg, SOURCE, logs(cfg), parse_log, verbose, stats)
    for db in [d for h in homes(cfg) for d in sorted((h / "agents").glob("*/agent/openclaw-agent.sqlite"))]:
        reader.ingest_db(conn, cfg, SOURCE, db, lambda p, h: read_db(p, h, stats), verbose, stats)
    if stats.get("zstd_skipped"):
        stats["notes"].append(f"openclaw: skipped {stats['zstd_skipped']} agent databases: their zstd transcripts need Python 3.14+")
    return stats
