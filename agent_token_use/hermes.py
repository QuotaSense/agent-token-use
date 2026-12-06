"""Hermes Agent usage. Reads ~/.hermes/state.db and every ~/.hermes/profiles/*/state.db read-only (sqlite mode=ro).

Only table session_model_usage (token counts per session and model); from sessions: git_repo_root, cwd and title (the
session's name), the provider-reported prompt size of the newest request (model_config._usage_anchor.prompt_tokens and
completion_tokens, read by json_extract) and the prompt-cache clock's confidence, tier and guaranteed_until; from messages,
token_count of the rows still in context (active, not compacted) when there is no anchor. Never message content,
api_content, system prompts or any other text column. billing_base_url is used only to derive a provider name (host and
port, then discarded); it is never stored or printed.
One usage row per (session, model, provider), ts = last_seen, requests = api_call_count. The row id is stable
(hm:{session}:{model}:{provider}), so a growing session updates its row in place. A session's newest row is split so its
last request is its own row (id + ":last", the same ts) carrying that prompt size; the pair sums to the original row.
"""
import ipaddress
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from . import config, store

SOURCE = "hermes"
KNOWN = {"anthropic", "openai", "nous", "openrouter", "ollama-cloud", "z-ai", "deepseek", "moonshotai", "minimax",
         "google", "qwen", "xai"}
HOSTS = (("openrouter.ai", "openrouter"), ("ollama.com", "ollama-cloud"), ("nousresearch.com", "nous"),
         ("z.ai", "z-ai"), ("anthropic.com", "anthropic"), ("openai.com", "openai"), ("deepseek.com", "deepseek"),
         ("moonshot.ai", "moonshotai"), ("minimax.io", "minimax"), ("x.ai", "xai"), ("qwen.ai", "qwen"),
         ("aliyuncs.com", "qwen"), ("googleapis.com", "google"))
ROUTES = {"openrouter": "openrouter", "ollama-cloud": "ollama-cloud"}  # model id prefixes a local router writes


def db_paths(cfg):
    """Config sources (state.db paths) override; else HERMES_HOME (or ~/.hermes) state.db plus each profile's."""
    dirs = cfg["sources"].get("hermes") or []
    if dirs:
        return [Path(os.path.expanduser(d)) for d in dirs]
    home = Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes")
    return [home / "state.db", *sorted(home.glob("profiles/*/state.db"))]


def _local(host):
    if host == "localhost":
        return True
    try:
        a = ipaddress.ip_address(host)
    except ValueError:
        return False
    return a.is_loopback or a.is_private


SLD = {"co", "com", "net", "org", "gov", "edu", "ac", "ne", "or", "go", "gv", "nic", "ltd", "plc"}  # under a country code
OMNIROUTE_PORT = 20128  # OmniRoute's default port


def provider(billing_provider, base_url, model):
    """Who serves and bills this row: a known billing_provider, else the endpoint host, else the model's tag."""
    bp = (billing_provider or "").strip().lower()
    m = (model or "").lower()
    if bp in KNOWN:
        return bp
    try:
        u = urlsplit(base_url or "")
        host, port = (u.hostname or "").lower(), u.port
    except ValueError:
        host, port = "", None
    for suffix, name in HOSTS:
        if host == suffix or host.endswith("." + suffix):
            return name
    if "/" in m and m.split("/", 1)[0] in ROUTES:
        return ROUTES[m.split("/", 1)[0]]
    if port == OMNIROUTE_PORT and not m.endswith(":latest"):  # a :latest tag is a local Ollama model behind it
        return "omniroute"  # local router relaying to paid APIs: priced by model at list price
    if m.endswith((":cloud", "-cloud")):
        return "ollama-cloud"  # a local Ollama server relays ':cloud' models to ollama.com
    if port == 11434 or "ollama" in host or m.endswith(":latest") or (bp in ("custom", "auto") and host and _local(host)):
        # local (or LAN) Ollama: no per-token cost. shortcut: any other custom endpoint on this machine or LAN counts
        # as local Ollama, so an unknown local router relaying to a paid API shows as $0
        return "ollama"
    by_model = store.provider_for_model(m)
    if by_model != "unknown":
        return by_model
    return "custom" if bp == "custom" else "unknown"


def endpoint_provider(base_url, model=""):
    """Who bills a request sent to base_url: a known host, a local server by the custom-endpoint rules above, else
    the host's registrable domain ('unknown' for a bare public IP); '' when base_url has no host."""
    try:
        host = (urlsplit(base_url or "").hostname or "").lower()
    except ValueError:
        return ""
    if not host:
        return ""
    if _local(host):
        return provider("custom", base_url, model)
    for suffix, name in HOSTS:
        if host == suffix or host.endswith("." + suffix):
            return name
    try:
        ipaddress.ip_address(host)
        return "unknown"
    except ValueError:
        pass
    labels = host.split(".")
    # a country code under a generic second level (co.uk, com.au, ac.jp) is a suffix: keep one label more.
    # shortcut: covers the common ccTLD second levels, not the whole public-suffix list; add one if a host shows up wrong
    n = 3 if len(labels) > 2 and len(labels[-1]) == 2 and labels[-2] in SLD else 2
    return ".".join(labels[-n:])


def _iso(secs):
    return datetime.fromtimestamp(secs, timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


QUERY = """
SELECT session_id, model, billing_provider, billing_base_url, api_call_count, input_tokens, output_tokens,
       cache_read_tokens, cache_write_tokens, last_seen
FROM session_model_usage
"""
CLOCK_OK = ("proven", "declared")  # Hermes' prompt_cache_clock confidence that the cached prefix is warm until guaranteed_until


def _json(col, key, cols):
    return f"CASE WHEN json_valid({col}) THEN json_extract({col}, '{key}') END" if col in cols else "NULL"


def _sessions(conn):
    """{session: (name, prompt tokens of the newest request, its completion tokens, (guaranteed_until, tier) or None)}."""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(sessions)")}
    if "id" not in cols:
        return {}
    pick = lambda c: c if c in cols else "NULL"
    q = (f"SELECT id, {pick('git_repo_root')}, {pick('cwd')}, {pick('title')}, "
         f"{_json('model_config', '$._usage_anchor.prompt_tokens', cols)}, {_json('model_config', '$._usage_anchor.completion_tokens', cols)}, "
         f"{_json('prompt_cache_clock', '$.confidence', cols)}, {_json('prompt_cache_clock', '$.guaranteed_until', cols)}, "
         f"{_json('prompt_cache_clock', '$.tier', cols)} FROM sessions")
    mcols = {r[1] for r in conn.execute("PRAGMA table_info(messages)")}
    in_ctx = {}
    if {"session_id", "token_count", "active", "compacted"} <= mcols:  # rows still sent with each request
        in_ctx = dict(conn.execute("SELECT session_id, SUM(token_count) FROM messages WHERE active=1 AND compacted=0 "
                                   "AND token_count IS NOT NULL GROUP BY session_id"))
    out = {}
    for sid, root, cwd, title, pt, ct, conf, until, tier in conn.execute(q):
        name = next((Path(p).name for p in (root, cwd) if isinstance(p, str) and Path(p).name), None) or (title if isinstance(title, str) and title else None)
        prompt = pt if isinstance(pt, int) and pt > 0 else in_ctx.get(sid) or 0
        clock = (float(until), tier if isinstance(tier, str) else None) if conf in CLOCK_OK and isinstance(until, (int, float)) else None
        out[sid] = (name, prompt, ct if isinstance(ct, int) and ct > 0 else 0, clock)
    return out


def _split_last(r, prompt, completion):
    """The newest request as its own row: prompt tokens taken from cache reads, then input, then cache writes, so the pair
    sums to r and prices the same. None when r is one request already or holds fewer prompt tokens than that."""
    if r["requests"] < 2 or not prompt or prompt > r["input"] + r["cache_read"] + r["cache_write_5m"]:
        return None
    last = dict(r, id=r["id"] + ":last", requests=1, output=min(completion, r["output"]))
    left = prompt
    for k in ("cache_read", "input", "cache_write_5m"):
        last[k] = min(left, r[k])
        r[k] -= last[k]
        left -= last[k]
    r["output"] -= last["output"]
    r["requests"] -= 1
    return last


def read(path, history_start):
    """(usage rows, cache clocks) from one state.db. Rows aggregated per (session, model, provider); clocks
    [(session, project, expires_at, tier)] only where Hermes vouches the cache is warm until then."""
    conn = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    try:
        ses = _sessions(conn)
        raw = conn.execute(QUERY).fetchall()
    finally:
        conn.close()
    rows = {}
    for sid, model, bp, url, calls, inp, out, cr, cw, last in raw:
        if not last:
            continue
        ts = _iso(last)
        if ts < history_start:
            continue
        prov = provider(bp, url, model)
        key = f"hm:{sid}:{model}:{prov}"
        r = rows.get(key)
        if r is None:
            r = rows[key] = dict(id=key, path=str(path), source=SOURCE, ts=ts, session=sid, model=model, sub=0,
                                 project=(ses.get(sid) or ("?",))[0] or "?", input=0, output=0, cache_read=0,
                                 cache_write_5m=0, cache_write_1h=0, tier=None, provider=prov, requests=0)
        r["ts"] = max(r["ts"], ts)
        r["input"] += inp or 0
        r["output"] += out or 0
        r["cache_read"] += cr or 0
        r["cache_write_5m"] += cw or 0
        r["requests"] += calls or 0
    newest = {}
    for r in rows.values():
        if r["session"] not in newest or (r["ts"], r["id"]) > (newest[r["session"]]["ts"], newest[r["session"]]["id"]):
            newest[r["session"]] = r
    out = list(rows.values())
    for sid, r in newest.items():
        _, prompt, completion, _ = ses.get(sid) or (None, 0, 0, None)
        last = _split_last(r, prompt, completion)
        if last:
            out.append(last)
    clocks = [(sid, s[0] or "?", _iso(s[3][0]), s[3][1]) for sid, s in ses.items() if s[3]]
    return out, clocks


def ingest(conn, cfg, verbose=False):
    stats = dict(files=0, parsed=0, skipped=0, lines=0, malformed=0, rows=0, quota=0, notes=[])
    host = config.host(cfg)
    for path in db_paths(cfg):
        if not path.is_file():
            continue  # Hermes (or this profile) not here: quiet
        stats["files"] += 1
        try:
            rows, clocks = read(path, cfg["history_start"])
        except sqlite3.Error as e:
            stats["malformed"] += 1
            stats["notes"].append(f"hermes: skipped {path}: {e}")
            continue
        for r in rows:
            r["host"] = host
        stats["lines"] += len(rows)
        # signature of what was read: unchanged -> skip the rewrite (state.db changes often while the gateway runs)
        sig = (sum(r["requests"] for r in rows) + len(rows), max((r["ts"] for r in rows), default=""))
        known = conn.execute("SELECT size, mtime FROM files WHERE path=?", (str(path),)).fetchone()
        if known and (known[0], str(known[1])) == (sig[0], sig[1]):
            stats["skipped"] += 1
            continue
        with conn:
            conn.execute("DELETE FROM usage WHERE path=?", (str(path),))
            store.upsert_usage(conn, rows)
            conn.execute("DELETE FROM cache_clock WHERE path=?", (str(path),))
            conn.executemany("INSERT OR REPLACE INTO cache_clock VALUES(?,?,?,?,?,?,?)",
                             [(str(path), sid, SOURCE, host, proj, until, tier) for sid, proj, until, tier in clocks])
            conn.execute("INSERT OR REPLACE INTO files VALUES(?,?,?,?)", (str(path), SOURCE, sig[0], sig[1]))
        stats["parsed"] += 1
        stats["rows"] += len(rows)
        if verbose:
            print(f"  hermes {len(rows):5} rows  {path}")
    return stats
