"""Codex log parser. Reads ~/.codex/sessions/**/*.jsonl and ~/.codex/archived_sessions/ read-only.

Usage comes from event_msg/token_count (last_token_usage per API call);
token_usage_record lines duplicate it and are ignored.
A file moved from sessions/ to archived_sessions/ keeps its row ids (cx:{session}:{total}),
so re-reading it under the new path neither duplicates nor deletes rows.
"""
import json
import os
from pathlib import Path

from . import config, store

SOURCE = "codex"


def source_dirs(cfg):
    dirs = cfg["sources"].get("codex") or []
    if not dirs:
        base = os.environ.get("CODEX_HOME") or str(Path.home() / ".codex")
        dirs = [str(Path(base) / "sessions"), str(Path(base) / "archived_sessions")]
    return [Path(os.path.expanduser(d)) for d in dirs]


# A forked session file starts with a copy of the parent's lines. Timestamps cannot tell those from the fork's
# own first requests (ccusage measured ~6.9% of real tokens lost to a burst timer), so copies are found by
# provenance: a marker line (token_usage_record / thread_settings_applied) naming another thread_id, or an exact
# match of the fork's leading usage against the parent's usage stream.
FAST_TIERS = {"priority": "fast", "fast": "fast"}  # Codex writes "priority" for what OpenAI prices as Fast


def _tier(p):
    """Speed tier from a thread_settings_applied payload; None = standard."""
    t = str((p.get("thread_settings") or {}).get("service_tier") or "").strip().lower()
    return None if t in ("", "default", "standard", "auto", "flex") else FAST_TIERS.get(t, t)


def _sig(info):
    return (json.dumps(info.get("last_token_usage"), sort_keys=True),
            (info.get("total_token_usage") or {}).get("total_tokens"))


def _stream(path):
    """Usage signatures of a rollout's token_count events, in order."""
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                p = (json.loads(line) or {}).get("payload") or {}
            except (ValueError, AttributeError):
                continue
            if p.get("type") == "token_count" and p.get("info"):
                out.append(_sig(p["info"]))
    return out


def _lead(child, parent):
    """Length of the longest leading run of child that appears contiguously in parent (prefix or post-compaction suffix)."""
    best = 0
    for s in range(len(parent)):
        n = 0
        while n < len(child) and s + n < len(parent) and child[n] == parent[s + n]:
            n += 1
        best = max(best, n)
    return best


def parse_file(path, history_start, stats, parent_path=None):
    """(usage rows, quota rows) for one Codex session file. parent_path: callable(session id) -> parent rollout or None."""
    session = Path(path).stem  # fallback if session_meta is missing
    project, model, tier = None, None, None
    meta_seen, parent, hold = False, None, None  # hold: a fork's token_count events until its own boundary is known
    usage, quota = {}, []

    def add(ts, p, model, tier):
        if ts < history_start:
            return
        info = p.get("info")
        if info:
            if model and info.get("model_context_window"):
                stats.setdefault("ctx", {})[model] = info["model_context_window"]
            last = info.get("last_token_usage") or {}
            total = (info.get("total_token_usage") or {}).get("total_tokens")
            cached = last.get("cached_input_tokens") or 0
            key = f"cx:{session}:{total}"
            usage[key] = dict(id=key, path=str(path), source=SOURCE, ts=ts, project=project,
                              session=session, model=model, sub=0,
                              input=max(0, (last.get("input_tokens") or 0) - cached),
                              output=last.get("output_tokens") or 0, cache_read=cached,
                              cache_write_5m=last.get("cache_write_input_tokens") or 0, cache_write_1h=0, tier=tier)
        rl = p.get("rate_limits") or {}
        for w in ("primary", "secondary"):
            q = rl.get(w)
            if q and q.get("window_minutes"):
                quota.append(dict(source=SOURCE, window_minutes=q["window_minutes"], ts=ts,
                                  used_percent=q.get("used_percent"), resets_at=q.get("resets_at"),
                                  plan_type=rl.get("plan_type"), path=str(path)))

    def settle():
        """The fork's own boundary is known (or the file ended): drop what is provably the parent's, keep the rest."""
        nonlocal hold
        held, hold = hold, None
        pp = parent_path(parent) if parent_path else None
        skip = _lead([_sig(h[1]["info"]) for h in held], _stream(pp)) if pp else 0
        if not pp and held and not held[0][3]:
            stats["notes"].append(f"codex: parent of fork {session} not found; its leading usage is counted, replayed usage may be doubled")
        for n, (ts, p, m, foreign, tr) in enumerate(held):
            if foreign or n < skip:
                stats["fork_skipped"] = stats.get("fork_skipped", 0) + 1
            else:
                add(ts, p, m, tr)

    foreign = False  # a marker naming another thread has been seen: everything held after it is the parent's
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
            t, p = d.get("type"), d.get("payload") or {}
            if t == "session_meta":
                if meta_seen:
                    continue  # a fork replays its parent's session_meta; only the first one is this file's
                meta_seen = True
                session = p.get("id") or session
                if p.get("cwd"):
                    project = Path(p["cwd"]).name
                if p.get("forked_from_id"):
                    parent, hold = p["forked_from_id"], []
                    stats["forks"] = stats.get("forks", 0) + 1
            elif t == "token_usage_record" or (t == "event_msg" and p.get("type") == "thread_settings_applied"):
                if t != "token_usage_record":
                    tier = _tier(p)
                tid = p.get("thread_id")
                if hold is not None and tid:
                    if tid == session:
                        settle()  # first line naming this file's own thread: all later usage is the fork's own
                    else:
                        foreign = True
            elif t == "turn_context":
                model = p.get("model") or model
                if not project and p.get("cwd"):
                    project = Path(p["cwd"]).name
            elif t == "event_msg" and p.get("type") == "token_count":
                ts = d.get("timestamp") or ""
                if hold is not None and p.get("info"):
                    hold.append((ts, p, model, foreign, tier))
                else:
                    add(ts, p, model, tier)
    if hold is not None:
        settle()
    return list(usage.values()), quota


def ingest(conn, cfg, verbose=False):
    stats = dict(files=0, parsed=0, skipped=0, lines=0, malformed=0, rows=0, quota=0, notes=[])
    known = {p: (s, m) for p, s, m in conn.execute("SELECT path,size,mtime FROM files WHERE source=?", (SOURCE,))}
    host = config.host(cfg)
    roots, ids = source_dirs(cfg), {}

    def find_parent(sid):
        """Rollout whose session_meta id is sid; the id index is built on the first fork seen."""
        if not ids:
            for r in roots:
                for q in r.rglob("*.jsonl") if r.is_dir() else ():
                    try:
                        with open(q, encoding="utf-8", errors="replace") as f:
                            m = json.loads(f.readline())
                    except (OSError, ValueError):
                        continue
                    if isinstance(m, dict) and m.get("type") == "session_meta":
                        ids.setdefault((m.get("payload") or {}).get("id"), q)
        return ids.get(sid)

    for root in roots:
        if not root.is_dir():
            stats["notes"].append(f"no data from codex: looked in {root}")
            continue
        for path in sorted(root.rglob("*.jsonl")):
            stats["files"] += 1
            st = path.stat()
            if known.get(str(path)) == (st.st_size, st.st_mtime):
                stats["skipped"] += 1
                continue
            rows, quota = parse_file(path, cfg["history_start"], stats, find_parent)
            for r in rows + quota:
                r["host"] = host
            with conn:
                conn.execute("DELETE FROM usage WHERE path=?", (str(path),))
                conn.execute("DELETE FROM quota WHERE path=?", (str(path),))
                store.upsert_usage(conn, rows)
                store.insert_quota(conn, quota)
                conn.execute("INSERT OR REPLACE INTO files VALUES(?,?,?,?)",
                             (str(path), SOURCE, st.st_size, st.st_mtime))
            stats["parsed"] += 1
            stats["rows"] += len(rows)
            stats["quota"] += len(quota)
            if verbose:
                print(f"  codex  {len(rows):5} rows  {path}")
    return stats
