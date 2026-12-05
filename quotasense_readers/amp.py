"""Amp (Sourcegraph / ampcode.com) reader. Reads the CLI's local thread copies, $AMP_DATA_DIR or
~/.local/share/amp/threads/**/T-*.json, read-only.

A thread file is one JSON object: id, messages[] and an optional usageLedger.events[]. Ledger events carry
{timestamp, model, tokens {input, output}, toMessageId}; the cache counts are on the linked assistant message's
usage {cacheCreationInputTokens, cacheReadInputTokens}. Without a ledger each assistant message's usage
{model, timestamp, inputTokens, outputTokens, cache...} is a row. Only those fields are kept; message content,
titles and credits are never stored. Provider is 'amp': Amp bills for the model calls.
Format from ccusage's Amp reader (docs/guide/amp, MIT) and not checked against Amp's own docs: Amp has none.
"""
import json
import os
from pathlib import Path

from . import reader

SOURCE = "amp"
LABEL = "Amp"


def source_dirs(cfg):
    dirs = cfg["sources"].get(SOURCE) or [d.strip() for d in (os.environ.get("AMP_DATA_DIR") or "").split(",") if d.strip()] \
        or [str(Path.home() / ".local" / "share" / "amp")]
    return [Path(os.path.expanduser(d)) for d in dirs]


def files(cfg):
    for root in source_dirs(cfg):
        if (root / "threads").is_dir():
            yield from sorted(p for p in (root / "threads").rglob("*.json") if p.is_file())


def found(cfg):
    return any((r / "threads").is_dir() for r in source_dirs(cfg))


def parse_file(path, history_start, stats):
    stats["lines"] += 1
    with open(path, encoding="utf-8", errors="replace") as f:
        try:
            t = json.load(f)
        except ValueError:
            stats["malformed"] += 1
            return []
    if not isinstance(t, dict) or not isinstance(t.get("id"), str):
        return []
    tid, rows = t["id"], []
    msgs = [m for m in t.get("messages") or [] if isinstance(m, dict) and m.get("role") == "assistant"]
    ledger = t.get("usageLedger") if isinstance(t.get("usageLedger"), dict) else {}
    events = [e for e in ledger.get("events") or [] if isinstance(e, dict)]
    if events:
        by_id = {m.get("messageId"): m.get("usage") for m in msgs if isinstance(m.get("usage"), dict)}
        for i, e in enumerate(events):
            ts, tok = reader.iso(e.get("timestamp")), e.get("tokens")
            if not ts or ts < history_start or not isinstance(tok, dict):
                continue
            u = by_id.get(e.get("toMessageId")) or {}
            inp, out = reader.n(tok.get("input")), reader.n(tok.get("output"))
            if not (inp or out):
                out = reader.n(tok.get("total"))  # older events: total only, priced as output (an upper bound)
            rows.append(reader.row(SOURCE, f"amp:{tid}:{e.get('id') or i}", path, ts, e.get("model"), SOURCE, session=tid,
                                   input=inp, output=out, cache_read=u.get("cacheReadInputTokens"),
                                   cache_write=u.get("cacheCreationInputTokens")))
        return rows
    for i, m in enumerate(msgs):
        u = m.get("usage")
        ts = reader.iso(u.get("timestamp") if isinstance(u, dict) else None)
        if not ts or ts < history_start:
            continue
        rows.append(reader.row(SOURCE, f"amp:{tid}:m{m.get('messageId', i)}", path, ts, u.get("model"), SOURCE, session=tid,
                               input=u.get("inputTokens"), output=u.get("outputTokens"),
                               cache_read=u.get("cacheReadInputTokens"), cache_write=u.get("cacheCreationInputTokens")))
    return rows


def ingest(conn, cfg, verbose=False):
    return reader.ingest_files(conn, cfg, SOURCE, files(cfg), parse_file, verbose)
