"""pi (earendil-works/pi, npm @mariozechner/pi-coding-agent) session reader, read-only.

Sessions: <agent dir>/sessions/--<cwd with / \\ : as ->--/<timestamp>_<session-id>.jsonl, agent dir = $PI_CODING_AGENT_DIR
or ~/.pi/agent (os.homedir() on every OS, so %USERPROFILE%\\.pi\\agent on Windows). Same JSONL family as oh-my-pi
(packages/coding-agent/docs/session-format.md, format v3, read 2026-11-20): a "session" header (id, cwd), "message"
lines whose assistant message carries provider, model, usage {input, output, cacheRead, cacheWrite}, and "usage" lines
(kind "cache_warm" and others) that count toward session totals. Parsed by omp.parse_file: no text kept, usage.cost ignored.
"""
import os
from pathlib import Path

from . import omp, reader

SOURCE = "pi"
LABEL = "pi"


def source_dirs(cfg):
    dirs = cfg["sources"].get(SOURCE)
    if dirs:
        return [Path(os.path.expanduser(d)) for d in dirs]
    agent = os.environ.get("PI_CODING_AGENT_DIR")
    return [(Path(os.path.expanduser(agent)) if agent else Path.home() / ".pi" / "agent") / "sessions"]


def found(cfg):
    return any(d.is_dir() for d in source_dirs(cfg))


def ingest(conn, cfg, verbose=False):
    stats = reader.new_stats()
    for root in source_dirs(cfg):
        if root.is_dir():  # pi not installed here: quiet
            reader.ingest_files(conn, cfg, SOURCE, sorted(root.rglob("*.jsonl")),
                                lambda p, hs, st: omp.parse_file(p, hs, st, source=SOURCE), verbose, stats)
    return stats
