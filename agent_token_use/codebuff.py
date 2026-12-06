"""Codebuff (formerly Manicode) chat reader, read-only. Reads <root>/projects/<project>/chats/<chat id>/chat-messages.json
under $CODEBUFF_DATA_DIR (comma-separated roots) or ~/.config/manicode, ~/.config/manicode-dev and ~/.config/manicode-staging.

Codebuff bills its own credits, not dollars: credits are ignored. Rows keep tokens and model; cost comes from prices.json
by model like every agent, so a model it does not list shows as not priced. provider = "codebuff" (who bills it).
Never read or stored: message content, tool calls, run state text, credentials.

UNTESTED: Codebuff is not installed here; the fixtures are synthetic.
Schema source: ccusage's Codebuff reader (https://github.com/ccusage/ccusage, MIT; docs/guide/codebuff and
rust/adapters/codebuff; read 2026-12-05). Its knowledge of the format, none of its code.
ASSUMED SCHEMA (not checked against a real install). Unknown messages and fields are skipped.
  chat-messages.json = one JSON array of messages. An assistant message has variant (or role) "ai", "agent" or "assistant",
    optional id, timestamp / createdAt (ISO, or epoch s or ms), credits, and metadata:
    metadata.model, metadata.usage, metadata.codebuff.usage, or, when those have no tokens, the usage in
    metadata.runState.sessionState.mainAgentState.messageHistory[] (assistant entries, newest first) at
    providerOptions.usage and providerOptions.codebuff.usage (+ .model). First positive value of each count wins, in that order.
    usage: inputTokens | input_tokens | promptTokens | prompt_tokens, outputTokens | output_tokens | completionTokens |
    completion_tokens, cacheReadInputTokens | cache_read_input_tokens | promptTokensDetails.cachedTokens |
    prompt_tokens_details.cached_tokens, cacheCreationInputTokens | cache_creation_input_tokens | cacheCreationTokens |
    cache_creation_tokens, model. Input is taken as net of cache (as ccusage does).
  A message with no timestamp is dated by its chat folder name (2026-11-20T10-15-30.000Z); with neither it is skipped.
  Session = <channel>/<project>/<chat id>, project = the project folder's name. Row key = the message id, else its position.
"""
import json
import os
from pathlib import Path

from . import reader

SOURCE = "codebuff"
LABEL = "Codebuff"
CHANNELS = ("manicode", "manicode-dev", "manicode-staging")
IN = ("inputTokens", "input_tokens", "promptTokens", "prompt_tokens")
OUT = ("outputTokens", "output_tokens", "completionTokens", "completion_tokens")
CR = ("cacheReadInputTokens", "cache_read_input_tokens")
CW = ("cacheCreationInputTokens", "cache_creation_input_tokens", "cacheCreationTokens", "cache_creation_tokens")


def roots(cfg):
    dirs = cfg["sources"].get(SOURCE) or [d.strip() for d in (os.environ.get("CODEBUFF_DATA_DIR") or "").split(",") if d.strip()] \
        or [str(Path.home() / ".config" / c) for c in CHANNELS]
    out = [Path(os.path.expanduser(d)) for d in dirs]
    return [r if r.name == "projects" else r / "projects" for r in out]


def files(cfg):
    for r in roots(cfg):
        if r.is_dir():
            yield from sorted(p for p in r.glob("*/chats/*/chat-messages.json") if p.is_file())


def found(cfg):
    return any(r.is_dir() for r in roots(cfg))


def _pick(u, keys):
    return max((reader.n(u.get(k)) for k in keys), default=0)


def _usage(u):
    """{input, output, cache_read, cache_write, model} of one usage object (counts 0 when absent)."""
    if not isinstance(u, dict):
        return {}
    d1, d2 = u.get("promptTokensDetails"), u.get("prompt_tokens_details")
    cr = max(_pick(u, CR), reader.n(d1.get("cachedTokens")) if isinstance(d1, dict) else 0,
             reader.n(d2.get("cached_tokens")) if isinstance(d2, dict) else 0)
    return dict(input=_pick(u, IN), output=_pick(u, OUT), cache_read=cr, cache_write=_pick(u, CW),
                model=u.get("model") if isinstance(u.get("model"), str) else None)


def _merge(into, other):
    for k, v in other.items():
        if v and not into.get(k):
            into[k] = v


def message_usage(m):
    md = m.get("metadata")
    if not isinstance(md, dict):
        return {}
    cb = md.get("codebuff") if isinstance(md.get("codebuff"), dict) else {}
    got = {"model": md.get("model") if isinstance(md.get("model"), str) else None}
    _merge(got, _usage(md.get("usage")))
    _merge(got, _usage(cb.get("usage")))
    if not any(got.get(k) for k in ("input", "output", "cache_read", "cache_write")):
        try:
            hist = md["runState"]["sessionState"]["mainAgentState"]["messageHistory"]
        except (KeyError, TypeError):
            hist = []
        for e in reversed(hist if isinstance(hist, list) else []):
            po = e.get("providerOptions") if isinstance(e, dict) and e.get("role") == "assistant" else None
            if isinstance(po, dict):
                _merge(got, _usage(po.get("usage")))
                pc = po.get("codebuff") if isinstance(po.get("codebuff"), dict) else {}
                _merge(got, _usage(pc.get("usage")))
                _merge(got, {"model": pc.get("model") if isinstance(pc.get("model"), str) else None})
    return got


def chat_ts(chat_id):
    """'2026-11-20T10-15-30.000Z' -> ISO; '' if the folder is not named that way."""
    date, _, time = chat_id.partition("T")
    return reader.iso(f"{date}T{time.replace('-', ':', 2)}") if time else ""


def parse_file(path, history_start, stats):
    stats["lines"] += 1
    with open(path, encoding="utf-8", errors="replace") as f:
        try:
            msgs = json.load(f)
        except ValueError:
            stats["malformed"] += 1
            return []
    if not isinstance(msgs, list):
        return []
    chat = Path(path).parent
    project_dir = chat.parent.parent
    session = f"{project_dir.parent.parent.name}/{project_dir.name}/{chat.name}"
    rows = {}
    for i, m in enumerate(msgs):
        if not isinstance(m, dict) or (m.get("variant") or m.get("role")) not in ("ai", "agent", "assistant"):
            continue
        u = message_usage(m)
        md = m.get("metadata") if isinstance(m.get("metadata"), dict) else {}
        ts = reader.iso(m.get("timestamp")) or reader.iso(m.get("createdAt")) or reader.iso(md.get("timestamp")) or chat_ts(chat.name)
        if not ts or ts < history_start or not any(u.get(k) for k in ("input", "output", "cache_read", "cache_write")):
            continue
        key = f"cb:{session}:{m['id'] if isinstance(m.get('id'), str) and m['id'] else f'm{i}'}"
        rows[key] = reader.row(SOURCE, key, path, ts, u.get("model"), SOURCE, reader.project_of(project_dir.name), session,
                               input=u.get("input"), output=u.get("output"), cache_read=u.get("cache_read"),
                               cache_write=u.get("cache_write"))
    return list(rows.values())


def ingest(conn, cfg, verbose=False):
    return reader.ingest_files(conn, cfg, SOURCE, files(cfg), parse_file, verbose)
