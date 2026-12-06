"""oh-my-pi (omp) session parser. Reads ~/.omp/agent/sessions/<cwd-slug>/<ISO-timestamp>_<uuid>.jsonl read-only.

Usage lives on "message" lines whose message.role is "assistant": message.usage {input, output, cacheRead, cacheWrite},
plus message.model and message.provider, and on "usage" lines (pi format v3: usage not tied to a reply, e.g. kind
"cache_warm") and omp's "model_usage" lines (off-transcript calls: titles, recaps, skill descriptions) with provider, model and usage at the top level. pi.py reads pi's sessions with the same parser. Only those fields, the line id and timestamp, and the "session" line's
id and cwd are read. Content, titles and every other text field are never stored. usage.cost is ignored:
rows are priced from prices.json like every other agent.
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from . import config, hermes, store

SOURCE = "omp"
LABEL = "oh-my-pi"
ALIASES = {"zai": "z-ai", "z.ai": "z-ai", "zhipuai": "z-ai", "moonshot": "moonshotai", "kimi": "moonshotai", "gemini": "google",
           "google-vertex": "google", "vertex_ai": "google", "gcp_vertex_ai": "google", "x-ai": "xai", "grok": "xai",
           "ollama_chat": "ollama", "openai-native": "openai"}  # also used by the OpenCode, Goose, Aider, Kilo, Continue, Cline and OpenClaw readers


def source_dirs(cfg):
    dirs = cfg["sources"].get("omp") or [str(Path.home() / ".omp" / "agent" / "sessions")]
    return [Path(os.path.expanduser(d)) for d in dirs]


def provider(name, model):
    """omp's provider string -> our provider: 'ollama' is local unless the model is a ':cloud' one."""
    p = ALIASES.get((name or "").strip().lower(), (name or "").strip().lower())
    m = (model or "").lower()
    if p == "ollama":
        return "ollama-cloud" if m.endswith((":cloud", "-cloud")) else "ollama"
    got = hermes.provider(p, "", model)
    return p if got in ("unknown", "custom") and p else got


def _ts(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        v = datetime.fromtimestamp(v / 1000 if v > 1e12 else v, timezone.utc).isoformat(timespec="milliseconds")
        return v.replace("+00:00", "Z")
    return v if isinstance(v, str) else ""


def parse_file(path, history_start, stats, source=SOURCE):
    session = Path(path).stem.split("_")[-1]  # file uuid, until the session line says otherwise
    project = None
    rows = {}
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
            if d.get("type") == "session":
                session = d.get("id") or session
                if isinstance(d.get("cwd"), str) and d["cwd"]:
                    project = Path(d["cwd"]).name
                continue
            usage_line = d.get("type") in ("usage", "model_usage")  # omp's model_usage: off-transcript calls (titles, recaps, skill text)
            m = d if usage_line else d.get("message")  # a usage line counts like a reply (any kind)
            if d.get("type") not in ("message", "usage", "model_usage") or not isinstance(m, dict) or (d["type"] == "message" and m.get("role") != "assistant"):
                continue
            u = m.get("usage")
            ts = _ts(d.get("timestamp"))
            if not isinstance(u, dict) or not ts or ts < history_start:
                continue
            key = f"{source}:{session}:{d.get('id') or m.get('id') or stats['lines']}"
            model = m.get("model") if isinstance(m.get("model"), str) else None
            rows[key] = dict(id=key, path=str(path), source=source, ts=ts, project=project, session=session, model=model,
                             sub=0, input=u.get("input") or 0, output=u.get("output") or 0, cache_read=u.get("cacheRead") or 0,
                             cache_write_5m=u.get("cacheWrite") or 0, cache_write_1h=0, tier=None,
                             provider=provider(m.get("provider") if isinstance(m.get("provider"), str) else "", model),
                             requests=1)
    for r in rows.values():
        r["project"] = r["project"] or project or "?"  # the session line may come after nothing, or not at all
    return list(rows.values())


def ingest(conn, cfg, verbose=False):
    stats = dict(files=0, parsed=0, skipped=0, lines=0, malformed=0, rows=0, notes=[])
    known = {p: (s, m) for p, s, m in conn.execute("SELECT path,size,mtime FROM files WHERE source=?", (SOURCE,))}
    host = config.host(cfg)
    for root in source_dirs(cfg):
        if not root.is_dir():
            continue  # oh-my-pi not installed here: quiet
        for path in sorted(root.rglob("*.jsonl")):
            stats["files"] += 1
            st = path.stat()
            if known.get(str(path)) == (st.st_size, st.st_mtime):
                stats["skipped"] += 1
                continue
            rows = parse_file(path, cfg["history_start"], stats)
            for r in rows:
                r["host"] = host
            with conn:  # one transaction per file
                conn.execute("DELETE FROM usage WHERE path=?", (str(path),))
                store.upsert_usage(conn, rows)
                conn.execute("INSERT OR REPLACE INTO files VALUES(?,?,?,?)", (str(path), SOURCE, st.st_size, st.st_mtime))
            stats["parsed"] += 1
            stats["rows"] += len(rows)
            if verbose:
                print(f"  omp    {len(rows):5} rows  {path}")
    return stats
