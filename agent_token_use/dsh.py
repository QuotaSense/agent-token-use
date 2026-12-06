"""DeepSeek Harness (dsh, github.com/deepseek-ai/deepseek-harness) reader. Reads $DSH_HOME or
~/.dsh/sessions/<project>/<session>/session[.vN].jsonl[.zstd] read-only.

Line 1 is a 'session' header (id, cwd). Usage rides on 'assistant/message' (and failed 'assistant/attempt') events:
data.usage {inputTokens, outputTokens, cacheReadTokens, cacheWriteTokens, reasoningTokens}, all disjoint, so reasoning
is added to output. Model: data.message.source.model, else the last 'request/header' data.header.config.model.
Only those fields, the event seq and time (ms) and the message id are kept; message bodies, chunks, tool calls and
titles are never stored.
The default encoding is zstd (concatenated frames). Python 3.14+ decodes it with the stdlib (compression.zstd);
older Pythons read plain .jsonl logs only and note how many .zstd logs they skipped.
A seeded fork replays its parent's messages with the same message ids: the row key is the message id alone, so a
replayed message is counted once.
Provider = who bills the request. Each message logs its route key (data.message.source.provider, else the last
request/header config.provider): 'deepseek-official' / 'deepseek-account', a pi-ai catalog id ('openrouter', 'openai',
'zai', ...) or a user-declared gateway name. A route's endpoint lives only in $DSH_HOME/profiles/<profile>/
cordis.patch.yml (providers.<route>.baseURL, or llm-deepseek's own baseURL): those files are scanned line by line and
only baseURL values are kept; every other field (headers, apiKeyEnv, ...) is dropped unparsed, and .credentials.yaml is
never opened. A route with a baseURL is named by its host, else by its key, else by the model name.
Limits: the patch files are read at ingest time, so a re-parsed log is labelled with today's endpoints (an endpoint
changed since cannot be told apart); $DEEPSEEK_BASE_URL in dsh's own environment is not seen.
"""
import json
import os
import re
from pathlib import Path

from . import hermes, omp, reader

try:
    from compression import zstd
except ImportError:  # Python < 3.14
    zstd = None

SOURCE = "dsh"
LABEL = "DeepSeek Harness"
LOG = re.compile(r"^session(?:\.v(\d+))?\.jsonl(\.zstd)?$")
MAX_BYTES = 256 * 1024 * 1024  # decoded size cap per log
KEY = re.compile(r"^(-\s+)?([\w.-]+|\"[^\"]*\"|'[^']*'):(?:\s+(\S.*?))?\s*$")


def home(cfg):
    dirs = cfg["sources"].get(SOURCE) or [os.environ.get("DSH_HOME") or str(Path.home() / ".dsh")]
    return Path(os.path.expanduser(dirs[0]))


def found(cfg):
    return (home(cfg) / "sessions").is_dir()


def base_urls(text):
    """{route: baseURL} from one cordis.patch.yml (block-style YAML). Only baseURL values are kept."""
    out, stack, entry = {}, [], None  # stack: (indent, key) of the enclosing mapping keys
    for raw in text.splitlines():
        s = raw.lstrip(" ")
        m = KEY.match(s) if s and not s.startswith("#") else None
        if not m:
            continue
        indent = len(raw) - len(s) + (len(m.group(1)) if m.group(1) else 0)
        key = m.group(2).strip("\"'")
        while stack and stack[-1][0] >= indent:
            stack.pop()
        if m.group(1) and not stack and key == "id":
            entry = (m.group(3) or "").strip("\"'")
        elif key == "baseURL" and m.group(3):
            keys = [k for _, k in stack]  # a direct child of providers.<route>, or of llm-deepseek's config
            route = keys[-1] if keys[-3:-1] == ["config", "providers"] else \
                "deepseek-official" if keys == ["config"] and entry == "llm-deepseek" else None
            if route:
                out.setdefault(route, m.group(3).split(" #")[0].strip().strip("\"'"))
        stack.append((indent, key))
    return out


def endpoints(cfg):
    """{route: baseURL} over every profile; the first profile (by name) to declare a route wins."""
    out = {}
    for p in sorted((home(cfg) / "profiles").glob("*/cordis.patch.yml")):
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for route, url in base_urls(text).items():
            out.setdefault(route, url)
    return out


def provider(route, model, urls):
    """Billing provider: the route's endpoint host, else the route key, else the model name."""
    r = (route or "").strip().lower()
    by_url = hermes.endpoint_provider(urls.get(route) or "", model) if r else ""
    if by_url:
        return by_url
    if r.startswith("deepseek-") or r == "deepseek":
        return "deepseek"
    if r:
        return omp.ALIASES.get(r, r)
    return hermes.provider("", "", model) if model else "deepseek"


def pick(session_dir):
    """The session's live log: newest, then the higher format version, then zstd (the harness's own choice)."""
    logs = [(p, LOG.match(p.name)) for p in session_dir.iterdir() if p.is_file() and LOG.match(p.name)]
    if not logs:
        return None
    return max(logs, key=lambda x: (x[0].stat().st_mtime, int(x[1].group(1) or 0), bool(x[1].group(2))))[0]


def files(cfg, stats):
    root = home(cfg) / "sessions"
    for d in sorted(root.glob("*/*")) if root.is_dir() else []:
        p = d.is_dir() and pick(d)
        if not p:
            continue
        if p.suffix == ".zstd" and zstd is None:
            stats["zstd_skipped"] = stats.get("zstd_skipped", 0) + 1
            continue
        yield p


def lines(path):
    if path.suffix != ".zstd":
        with open(path, encoding="utf-8", errors="replace") as f:
            yield from f
        return
    raw = path.read_bytes()
    try:
        text = zstd.decompress(raw)  # decodes every concatenated frame
    except zstd.ZstdError:
        # a half-written last frame while the harness is mid-append: keep the complete frames
        d, text = zstd.ZstdDecompressor(), b""
        try:
            while raw and len(text) < MAX_BYTES:
                text += d.decompress(raw)
                raw, d = d.unused_data, zstd.ZstdDecompressor()
        except zstd.ZstdError:
            pass
    yield from text[:MAX_BYTES].decode("utf-8", errors="replace").splitlines()


def parse_file(path, history_start, stats, urls=None):
    session, proj, model, route, rows, urls = Path(path).parent.name, None, None, None, {}, urls or {}
    for line in lines(path):
        stats["lines"] += 1
        try:
            e = json.loads(line)
        except ValueError:
            stats["malformed"] += 1
            continue
        if not isinstance(e, dict):
            continue
        t, data = e.get("type"), e.get("data") if isinstance(e.get("data"), dict) else {}
        if t == "session":
            session = str(e.get("id") or session).removeprefix("session-")
            proj = reader.project_of(e.get("cwd")) or proj
        elif t == "request/header":
            h = data.get("header") if isinstance(data.get("header"), dict) else {}
            c = h.get("config") if isinstance(h.get("config"), dict) else {}
            model = c.get("model") if isinstance(c.get("model"), str) else model
            route = c.get("provider") if isinstance(c.get("provider"), str) else route
        elif t in ("assistant/message", "assistant/attempt") and isinstance(data.get("usage"), dict):
            u, ts = data["usage"], reader.iso(e.get("time"))
            if not ts or ts < history_start:
                continue
            msg = data.get("message") if isinstance(data.get("message"), dict) else {}
            src = msg.get("source") if isinstance(msg.get("source"), dict) else {}
            m = src.get("model") if isinstance(src.get("model"), str) and src.get("model") else model
            via = src.get("provider") if isinstance(src.get("provider"), str) and src.get("provider") else route
            m = m.rsplit("/", 1)[-1] if m else m
            key = f"dsh:{msg['id']}" if t == "assistant/message" and msg.get("id") else f"dsh:{session}:{e.get('seq')}"
            r = reader.row(SOURCE, key, path, ts, m, provider(via, m, urls), proj
                           or Path(path).parent.parent.name, session, input=u.get("inputTokens"),
                           output=reader.n(u.get("outputTokens")) + reader.n(u.get("reasoningTokens")),
                           cache_read=u.get("cacheReadTokens"), cache_write=u.get("cacheWriteTokens"))
            if r["input"] or r["output"] or r["cache_read"] or r["cache_write"]:
                rows[key] = r
    return list(rows.values())


def ingest(conn, cfg, verbose=False):
    stats = reader.new_stats()
    urls = endpoints(cfg)
    reader.ingest_files(conn, cfg, SOURCE, list(files(cfg, stats)), lambda p, h, s: parse_file(p, h, s, urls), verbose,
                        stats)
    if stats.get("zstd_skipped"):
        stats["notes"].append(f"dsh: skipped {stats['zstd_skipped']} zstd session logs: reading them needs Python 3.14+")
    return stats
