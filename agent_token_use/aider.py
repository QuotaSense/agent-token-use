"""Aider reader (partial). Aider keeps no token log of its own; it writes one only when started with
--analytics-log FILE (or `analytics-log: FILE` in .aider.conf.yml). That works with analytics turned off: nothing is
sent anywhere, the events only go to the file. Default FILE here: ~/.aider/analytics.jsonl.

Only 'message_send' events: properties.main_model, prompt_tokens, completion_tokens and the event time.
user_id and every other property are never stored. Aider never writes prompt text to this file.
Limits: one row per user message (it may span several API calls), no cache split (cache reads count as input),
no project or session; an unknown model is logged as '<provider>/REDACTED' and stays unpriced.

Without that log, a .aider.chat.history.md listed in sources (the file, or the project folder holding it) is read
for its own status lines only: '# aider chat started at <local time>', '> Model: <id> with ...' and
'> Tokens: 603 sent, 1.2k cache write, 3.4k cache hit, 202 received.'. Every other line (the chat) is skipped and
never stored; .aider.input.history and --llm-history-file are never opened.
It sits in each project folder, so it is not auto-detected. Limits: Aider rounds counts of 1000+ ('1.2k', '12k'),
every row gets its chat's start time, and 'sent' includes the cache hit and write (subtracted here).
"""
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from . import omp, reader

SOURCE = "aider"
LABEL = "Aider"
DEFAULT = "~/.aider/analytics.jsonl"


HISTORY = ".aider.chat.history.md"


def log_paths(cfg):
    paths = [Path(os.path.expanduser(d)) for d in (cfg["sources"].get(SOURCE) or [DEFAULT])]
    return [p / HISTORY if p.is_dir() else p for p in paths]


def found(cfg):
    return any(p.is_file() for p in log_paths(cfg))


def provider(model):
    """'deepseek/deepseek-chat' -> deepseek, 'openrouter/x/y' -> openrouter, 'gemini/...' -> google, bare id by name."""
    m = model or ""
    return omp.provider(m.split("/", 1)[0] if "/" in m else "", m)


def parse_file(path, history_start, stats):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            stats["lines"] += 1
            try:
                d = json.loads(line)
            except ValueError:
                stats["malformed"] += 1
                continue
            if not isinstance(d, dict) or d.get("event") != "message_send" or not isinstance(d.get("properties"), dict):
                continue
            p, ts = d["properties"], reader.iso(d.get("time"))
            if not ts or ts < history_start:
                continue
            model = p.get("main_model") if isinstance(p.get("main_model"), str) and p.get("main_model") != "None" else None
            # the log is append-only, so the line number is a stable key
            rows.append(reader.row(SOURCE, f"ad:{i}:{d.get('time')}", path, ts, model, provider(model),
                                   input=p.get("prompt_tokens"), output=p.get("completion_tokens")))
    return rows


TOKENS = re.compile(r"^> Tokens: (\S+) sent, (?:(\S+) cache write, )?(?:(\S+) cache hit, )?(\S+) received\.")


def count(v):
    """Aider's format_tokens: '603', '1.2k', '12k', '1.5M' -> int; None -> 0."""
    if not v:
        return 0
    mult = {"k": 1000, "m": 1000000}.get(v[-1].lower(), 1)
    try:
        return round(float(v[:-1] if mult > 1 else v) * mult)
    except ValueError:
        return 0


def parse_history(path, history_start, stats):
    rows, ts, model, project = [], "", None, reader.project_of(str(Path(path).resolve().parent))
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if line.startswith("# aider chat started at "):
                try:  # local time, no zone
                    ts = reader.iso(datetime.fromisoformat(line[24:].strip()).astimezone(timezone.utc).isoformat())
                except ValueError:
                    ts = ""
                model = None
            elif line.startswith("> Model: "):
                model = line[9:].split(" with ")[0].strip() or None
            elif line.startswith("> Tokens: "):
                stats["lines"] += 1
                m = TOKENS.match(line)
                if not m:
                    stats["malformed"] += 1
                    continue
                sent, cw, cr, out = (count(x) for x in m.groups())
                if ts and ts >= history_start and (sent or out):
                    rows.append(reader.row(SOURCE, f"ah:{i}", path, ts, model, provider(model), project,
                                           input=max(0, sent - cw - cr), output=out, cache_read=cr, cache_write=cw))
    return rows


def ingest(conn, cfg, verbose=False):
    return reader.ingest_files(conn, cfg, SOURCE, [p for p in log_paths(cfg) if p.is_file()],
                               lambda p, h, s: (parse_history if p.name.endswith(".md") else parse_file)(p, h, s), verbose)
