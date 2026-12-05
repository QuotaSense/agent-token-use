"""Junie (JetBrains' coding agent, CLI and IDE) reader, read-only. Reads $JUNIE_HOME or ~/.junie, sessions/<session id>/events.jsonl,
with sessions/index.jsonl for each session's project folder and start time.

Junie records its own cost per model call (modelUsage[].cost, builds 1668+): ignored here. Rows keep tokens and model, and cost
comes from prices.json by model like every agent. provider = "jetbrains" (who bills it: JetBrains AI credits).
Never read or stored: the prompt, the reply, tool calls, task names, stats-aggregate.json, state.json.

UNTESTED: Junie is not installed here; the fixtures are synthetic.
Schema source: ccusage's Junie reader (https://github.com/ccusage/ccusage, MIT; pull request 2109, issue 2075, adapter
rust/adapters/junie; read 2026-12-05), itself from third-party research: JetBrains does not publish the format.
Its knowledge of the format, none of its code.
ASSUMED SCHEMA (not checked against a real install). Unknown lines and fields are skipped.
  sessions/index.jsonl  {sessionId, createdAt (epoch ms), projectDir}, appended on update: the last line of a session wins
  sessions/<id>/events.jsonl, one event per line: {kind, timestampMs (epoch ms), event {agentEvent {kind, modelUsage [...]}}}
    usage = events whose event.agentEvent.kind is "LlmResponseMetadataEvent"; each modelUsage[] entry is one request:
    {model, inputTokens (net of cache), outputTokens, cacheInputTokens (cache read), cacheCreateTokens (cache write), cost}
  Builds before timestampMs existed are dated by the session's index createdAt; with neither, the entry is skipped
  (a guess from the folder name or the file's time would put it on the wrong day). Row key = session, line, entry.
"""
import json
import os
from pathlib import Path

from . import reader

SOURCE = "junie"
LABEL = "Junie"
PROVIDER = "jetbrains"
KIND = "LlmResponseMetadataEvent"
_INDEX = {}  # index path -> ((mtime, size), {session: (createdAt, project)}); one read per ingest cycle and index


def homes(cfg):
    dirs = cfg["sources"].get(SOURCE) or [os.environ.get("JUNIE_HOME") or str(Path.home() / ".junie")]
    return [Path(os.path.expanduser(d)) for d in dirs]


def files(cfg):
    for h in homes(cfg):
        if (h / "sessions").is_dir():
            yield from sorted(p for p in (h / "sessions").glob("*/events.jsonl") if p.is_file() and not p.is_symlink())


def found(cfg):
    return any((h / "sessions").is_dir() for h in homes(cfg))


def index(path):
    """{session id: (createdAt epoch ms or None, project folder name or None)} from sessions/index.jsonl; {} if unreadable."""
    try:
        st = path.stat()
    except OSError:
        return {}
    sig = (st.st_mtime, st.st_size)
    if _INDEX.get(path, (None,))[0] == sig:
        return _INDEX[path][1]
    out = {}
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if isinstance(d, dict) and isinstance(d.get("sessionId"), str):
                    out[d["sessionId"]] = (d.get("createdAt"), reader.project_of(d.get("projectDir")))
    except OSError:
        return {}
    _INDEX[path] = (sig, out)
    return out


def parse_file(path, history_start, stats):
    session = Path(path).parent.name
    created, project = index(Path(path).parent.parent / "index.jsonl").get(session, (None, None))
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            stats["lines"] += 1
            if KIND not in line and "\\u" not in line:
                continue
            try:
                d = json.loads(line)
            except ValueError:
                stats["malformed"] += 1
                continue
            ev = d.get("event") if isinstance(d, dict) else None
            ae = ev.get("agentEvent") if isinstance(ev, dict) else None
            if not isinstance(ae, dict) or ae.get("kind") != KIND or not isinstance(ae.get("modelUsage"), list):
                continue
            ts = reader.iso(d.get("timestampMs")) or reader.iso(created)
            if not ts or ts < history_start:
                continue
            for j, u in enumerate(ae["modelUsage"]):
                if not isinstance(u, dict) or not isinstance(u.get("model"), str) or not u["model"]:
                    continue
                key = f"jn:{session}:{i}:{j}"
                r = reader.row(SOURCE, key, path, ts, u["model"], PROVIDER, project, session, input=u.get("inputTokens"),
                               output=u.get("outputTokens"), cache_read=u.get("cacheInputTokens"), cache_write=u.get("cacheCreateTokens"))
                if r["input"] or r["output"] or r["cache_read"] or r["cache_write_5m"]:
                    rows.append(r)
    return rows


def ingest(conn, cfg, verbose=False):
    return reader.ingest_files(conn, cfg, SOURCE, files(cfg), parse_file, verbose)
