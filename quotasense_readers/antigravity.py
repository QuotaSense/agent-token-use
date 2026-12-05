"""Google Antigravity CLI (`agy`) usage and quota: per-call usage from its conversation databases, quota (and, before
those databases, usage) from its status line payload (stdin).

Conversation databases (v1.5.20, checked on a real install 2026-11-29): ~/.gemini/antigravity-cli/conversations/<id>.db,
plain SQLite whose blobs are protobuf, read mode=ro with the small varint walker below (no protobuf dependency).
Only steps.metadata (1.1 epoch seconds, 9 usage, 35 response id) and gen_metadata.data 1.4.7 / 1.19 (response id,
model name) are decoded. Usage: 2 input (net of cache), 3 output (= 9 thinking + 10 response), 4 cache write, 5 cache
read. Project: trajectory_metadata_blob 7 (workspace file:// URI), folder name only. Prompt and reply bytes are skipped over, never
turned into text or kept. Status-line usage rows of a conversation that has a database are dropped: the database is per call.

Status line:
sets ~/.gemini/antigravity-cli/settings.json statusLine (a status line command, not part of this package).
Payload fields used (https://www.antigravity.google/docs/cli/statusline): session_id / conversation_id, model.id,
workspace.project_dir, plan_tier, context_window.{total_input_tokens,total_output_tokens,current_usage}, quota.
Kept: token counts, model, project folder name, plan tier, quota %. Dropped: email, transcript_path, cost, everything else.
`record` appends changes to antigravity.ndjson (throttled); `ingest` turns cumulative totals into per-step usage rows.
No OAuth tokens, no scraping, no network calls.
"""
import json
import os
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

from . import config, reader, store

SOURCE = "antigravity"
FILE = "antigravity.ndjson"
THROTTLE_S = 60
# Bucket ids are undocumented (the doc's example is "gemini-weekly"); unknown ids are listed in collect notes.
BUCKETS = ((re.compile(r"week|7d", re.I), 10080), (re.compile(r"5h|five.?hour", re.I), 300))


def _int(v):
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else 0


def _reset(b, now):
    v = b.get("reset_time")
    if isinstance(v, (int, float)):
        return int(v / 1000) if v > 1e12 else int(v)
    if v:
        try:
            return int(datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp())
        except ValueError:
            pass
    s = b.get("reset_in_seconds")
    return int(now + s) if isinstance(s, (int, float)) else None


def parse_quota(payload, now):
    """([(window_minutes, used_percent, resets_at)], [unknown bucket ids]). remaining_amount alone has no
    total to divide by, so only buckets with remaining_fraction give a %."""
    q = (payload or {}).get("quota")
    out, unknown = [], []
    if not isinstance(q, dict):
        return out, unknown
    for bid, b in q.items():
        if not isinstance(b, dict) or not isinstance(b.get("remaining_fraction"), (int, float)):
            continue
        w = next((m for rx, m in BUCKETS if rx.search(str(bid))), None)
        if w is None:
            unknown.append(str(bid))
            continue
        used = round(min(100.0, max(0.0, (1 - float(b["remaining_fraction"])) * 100)), 1)
        out.append((w, used, _reset(b, now)))
    return out, unknown


def parse(payload, now):
    """The one record kept from a payload, or None when it has neither token totals nor quota."""
    p = payload if isinstance(payload, dict) else {}
    cw = p.get("context_window") if isinstance(p.get("context_window"), dict) else {}
    cu = cw.get("current_usage") if isinstance(cw.get("current_usage"), dict) else {}
    quota, unknown = parse_quota(p, now)
    tin, tout = _int(cw.get("total_input_tokens")), _int(cw.get("total_output_tokens"))
    if not (tin or tout or quota or unknown):
        return None
    ws = p.get("workspace") if isinstance(p.get("workspace"), dict) else {}
    folder = ws.get("project_dir") or ws.get("current_dir") or p.get("cwd")
    return {"session": str(p.get("conversation_id") or p.get("session_id") or "?"),
            "model": (p.get("model") or {}).get("id") if isinstance(p.get("model"), dict) else None,
            "project": Path(str(folder)).name if folder else None,
            "plan": p.get("plan_tier") if isinstance(p.get("plan_tier"), str) else None,
            "total_input": tin, "total_output": tout,
            "cache_read": _int(cu.get("cache_read_input_tokens")), "cache_write": _int(cu.get("cache_creation_input_tokens")),
            "quota": [list(x) for x in quota], "unknown_buckets": unknown}


def record(payload, data_dir, now=None):
    """Append when totals or quota changed, or THROTTLE_S passed since the last write. Returns True if written."""
    now = now or time.time()
    rec = parse(payload, now)
    if rec is None:
        return False
    path = Path(data_dir) / FILE
    state = Path(data_dir) / (FILE + ".last")
    key = json.dumps([rec["session"], rec["total_input"], rec["total_output"], [[w, u] for w, u, _ in rec["quota"]]])
    try:
        last_t, last_key = state.read_text().split("\n", 1)
        if last_key == key and now - float(last_t) < THROTTLE_S:
            return False
    except (OSError, ValueError):
        pass
    rec["ts"] = datetime.fromtimestamp(now, timezone.utc).isoformat().replace("+00:00", "Z")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    state.write_text(f"{now}\n{key}")
    return True


def _split(din, cache_read, cache_write):
    """(input, cache_read, cache_write) for one step of cumulative input.
    shortcut: cache split comes from current_usage (the latest call only), so a step that spans several calls
    under-counts cache. Whether total_input_tokens includes cached tokens is undocumented: when the cache counts
    fit inside the step we treat them as included (Gemini promptTokenCount style), otherwise as extra (Claude style).
    Revisit once a real agy payload is seen."""
    if cache_read + cache_write <= din:
        return din - cache_read - cache_write, cache_read, cache_write
    return din, cache_read, cache_write


def rows_from(records, path, stats):
    """Usage rows (deltas of cumulative totals per session) and quota rows from recorded payloads."""
    usage, quota, prev = [], [], {}
    for d in sorted(records, key=lambda r: r["ts"]):
        s = d["session"]
        tin, tout = d.get("total_input") or 0, d.get("total_output") or 0
        pin, pout = prev.get(s, (0, 0))
        if tin < pin or tout < pout:  # totals went back: a fresh process reused the id, count from zero
            pin, pout = 0, 0
        din, dout = tin - pin, tout - pout
        if din > 0 or dout > 0:
            inp, cr, cw = _split(din, d.get("cache_read") or 0, d.get("cache_write") or 0) if din > 0 else (0, 0, 0)
            key = f"ag:{s}:{tin}:{tout}"
            usage.append(dict(id=key, path=str(path), source=SOURCE, ts=d["ts"], project=d.get("project"), session=s,
                              model=d.get("model"), sub=0, input=inp, output=dout, cache_read=cr,
                              cache_write_5m=cw, cache_write_1h=0))
        prev[s] = (tin, tout)
        for w, u, r in d.get("quota") or []:
            quota.append(dict(source=SOURCE, window_minutes=int(w), ts=d["ts"], used_percent=float(u), resets_at=r,
                              plan_type=d.get("plan"), path=str(path)))
        stats.setdefault("buckets", set()).update(d.get("unknown_buckets") or [])
    return usage, quota


def _varint(b, i):
    v = shift = 0
    while True:
        c = b[i]
        i += 1
        v |= (c & 0x7F) << shift
        shift += 7
        if c < 0x80:
            return v, i


def pb(b):
    """One protobuf message as {field: [values]}: varints as int, length-delimited as bytes, fixed-width as None.
    ValueError when the bytes are not a message."""
    out, i = {}, 0
    try:
        while i < len(b):
            key, i = _varint(b, i)
            f, wt = key >> 3, key & 7
            if wt == 0:
                v, i = _varint(b, i)
            elif wt == 2:
                n, i = _varint(b, i)
                v, i = b[i:i + n], i + n
            elif wt in (1, 5):
                v, i = None, i + (8 if wt == 1 else 4)
            else:
                raise ValueError(f"wire type {wt}")
            if f == 0 or i > len(b):
                raise ValueError("bad field")
            out.setdefault(f, []).append(v)
    except IndexError:
        raise ValueError("truncated") from None
    return out


def _one(msg, f, kind):
    v = (msg.get(f) or [None])[0]
    return v if isinstance(v, kind) else None


def _msg(msg, f):
    v = _one(msg, f, bytes)
    return pb(v) if v else {}


def conv_dirs(cfg):
    dirs = cfg["sources"].get(SOURCE)
    return [Path(os.path.expanduser(d)) for d in dirs] if dirs else [Path.home() / ".gemini" / "antigravity-cli" / "conversations"]


def read_db(path, history_start):
    """Usage rows of one conversation database: one per model call (a step that carries usage)."""
    try:
        return _read_db(path, history_start)
    except ValueError as e:  # a blob that is not protobuf: a format change, reported and skipped like a bad database
        raise sqlite3.DatabaseError(f"unexpected blob ({e})") from None


def _read_db(path, history_start):
    db = reader.open_ro(path)
    try:
        steps = [r[0] for r in db.execute("SELECT metadata FROM steps ORDER BY idx") if r[0]]
        models = {}
        for (data,) in db.execute("SELECT data FROM gen_metadata ORDER BY idx"):
            g = _msg(pb(data), 1) if data else {}
            rid, model = _one(_msg(g, 4), 7, bytes), _one(g, 19, bytes)
            if rid and model:
                models[rid] = model.decode("utf-8", "replace")
        blob = db.execute("SELECT data FROM trajectory_metadata_blob").fetchone()
    finally:
        db.close()
    uri = _one(pb(blob[0]), 7, bytes) if blob and blob[0] else None
    uri = uri.decode("utf-8", "replace") if uri else ""
    project = reader.project_of(uri[7:] if uri.startswith("file://") else None)
    session, rows = Path(path).stem, []
    for m in steps:
        m = pb(m)
        u, rid, t = _msg(m, 9), _one(m, 35, bytes), _msg(m, 1)
        if not u or not rid:
            continue
        ts = reader.iso(_one(t, 1, int) or 0)
        if not ts or ts < history_start:
            continue
        model = models.get(rid)
        rows.append(reader.row(SOURCE, f"ag:{session}:{rid.decode('ascii', 'replace')}", path, ts, model, "google",
                               project, session, input=_one(u, 2, int), output=_one(u, 3, int),
                               cache_read=_one(u, 5, int), cache_write=_one(u, 4, int)))
    return rows


def ingest(conn, cfg, verbose=False):
    stats = ingest_statusline(conn, cfg, verbose)
    path = Path(cfg["_path"]).parent / FILE
    dbs = [p for d in conv_dirs(cfg) if d.is_dir() for p in sorted(d.glob("*.db"))]
    for db in dbs:
        reader.ingest_db(conn, cfg, SOURCE, db, read_db, verbose, stats)
    if dbs:
        with conn:  # the database has every call of these conversations: their status-line deltas would count twice
            conn.executemany("DELETE FROM usage WHERE path=? AND session=?", [(str(path), p.stem) for p in dbs])
        stats["notes"] = [n for n in stats["notes"] if not n.startswith("no Antigravity data")]
    return stats


def ingest_statusline(conn, cfg, verbose=False):
    stats = dict(files=0, parsed=0, skipped=0, lines=0, malformed=0, rows=0, quota=0, notes=[])
    path = Path(cfg["_path"]).parent / FILE
    if not path.exists():
        stats["notes"].append("no Antigravity data yet")
        return stats
    stats["files"] = 1
    st = path.stat()
    known = conn.execute("SELECT size, mtime FROM files WHERE path=?", (str(path),)).fetchone()
    if known == (st.st_size, st.st_mtime):
        stats["skipped"] = 1
        return stats
    records = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            stats["lines"] += 1
            try:
                d = json.loads(line)
                if not isinstance(d, dict) or not isinstance(d.get("ts"), str) or "session" not in d:
                    raise ValueError
                records.append(d)
            except ValueError:
                stats["malformed"] += 1
    usage, quota = rows_from(records, path, stats)
    host = config.host(cfg)
    for r in usage + quota:
        r["host"] = host
    with conn:
        conn.execute("DELETE FROM usage WHERE path=?", (str(path),))
        conn.execute("DELETE FROM quota WHERE path=?", (str(path),))
        store.upsert_usage(conn, usage)
        store.insert_quota(conn, quota)
        conn.execute("INSERT OR REPLACE INTO files VALUES(?,?,?,?)", (str(path), SOURCE, st.st_size, st.st_mtime))
    if stats.get("buckets"):
        stats["notes"].append("antigravity: quota buckets with unknown window, not shown: " + ", ".join(sorted(stats["buckets"])))
    stats.pop("buckets", None)
    stats["parsed"], stats["rows"], stats["quota"] = 1, len(usage), len(quota)
    if verbose:
        print(f"  antigravity  {len(usage):5} rows  {path}")
    return stats
