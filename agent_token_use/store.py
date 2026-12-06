"""SQLite store shim. Token metadata only: no prompt text, replies or file contents."""
import sqlite3
from pathlib import Path

USAGE_COLUMNS = ("id", "path", "source", "ts", "project", "session", "model", "sub",
                 "input", "output", "cache_read", "cache_write_5m", "cache_write_1h", "host", "tier",
                 "provider", "requests", "entrypoint", "tool", "shell")
# source = the agent (claude, codex, ...); provider = who serves the model (anthropic, openai, ...);
# requests = API calls the row covers; entrypoint = how Claude Code was started; tool/shell = first tool group
# and command name of a Claude reply ("-" = none, NULL = not collected). Never their input or output.

SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY, source TEXT NOT NULL, size INTEGER NOT NULL, mtime REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS usage (
    id TEXT PRIMARY KEY, path TEXT NOT NULL, source TEXT NOT NULL, ts TEXT NOT NULL,
    project TEXT, session TEXT, model TEXT, sub INTEGER NOT NULL DEFAULT 0,
    input INTEGER NOT NULL DEFAULT 0, output INTEGER NOT NULL DEFAULT 0,
    cache_read INTEGER NOT NULL DEFAULT 0, cache_write_5m INTEGER NOT NULL DEFAULT 0,
    cache_write_1h INTEGER NOT NULL DEFAULT 0, host TEXT, tier TEXT,
    provider TEXT, requests INTEGER NOT NULL DEFAULT 1, entrypoint TEXT, tool TEXT, shell TEXT
);
CREATE INDEX IF NOT EXISTS usage_ts ON usage(ts);
CREATE INDEX IF NOT EXISTS usage_path ON usage(path);
CREATE TABLE IF NOT EXISTS quota (
    source TEXT NOT NULL, window_minutes INTEGER NOT NULL, ts TEXT NOT NULL,
    used_percent REAL, resets_at INTEGER, plan_type TEXT, path TEXT NOT NULL, host TEXT,
    PRIMARY KEY (source, window_minutes, ts, host)
);
CREATE INDEX IF NOT EXISTS quota_path ON quota(path);
CREATE TABLE IF NOT EXISTS cache_clock (
    path TEXT NOT NULL, session TEXT NOT NULL, source TEXT NOT NULL, host TEXT, project TEXT, expires_at TEXT NOT NULL, tier TEXT,
    PRIMARY KEY (path, session)
);
"""

QUOTA_COLUMNS = ("source", "window_minutes", "ts", "used_percent", "resets_at", "plan_type", "path", "host")


def provider_for_model(model):
    """Provider from the model name alone, for rows whose log does not say (Claude Code, Codex, old spokes).
    By model, never by agent: Claude Code pointed at a GLM endpoint is not Anthropic."""
    m = (model or "").lower()
    if m.startswith("claude-") or m == "<synthetic>":
        return "anthropic"
    if m.startswith(("gpt-", "codex-")):
        return "openai"
    if m.startswith("gemini-"):
        return "google"
    name = m.rsplit("/", 1)[-1]  # 'z-ai/glm-5.2' -> 'glm-5.2'; a router prefix is the caller's to read first
    for prefix, maker in MAKERS:
        if name.startswith(prefix):
            return maker
    return "unknown"


# open-model makers by model-name prefix (the provider keys hermes.KNOWN and the PWA SERIES use)
MAKERS = (("glm-", "z-ai"), ("kimi-", "moonshotai"), ("minimax-", "minimax"), ("qwen", "qwen"), ("deepseek-", "deepseek"),
          ("grok-", "xai"))


def connect(db_path):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=15)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    return conn


def upsert_usage(conn, rows):
    """Insert rows; on id clash keep whichever version has the higher output (final streaming line)."""
    cols = ",".join(USAGE_COLUMNS)
    marks = ",".join("?" * len(USAGE_COLUMNS))
    # tool: the first tool_use line of a message wins, also when a later tail read brings its higher-output line; a group beats "-"
    # shell goes with the tool it names: kept while the old tool is kept (SET reads the old row), else the new line's
    keep = {"tool": "COALESCE(NULLIF(usage.tool, '-'), excluded.tool, usage.tool)",
            "shell": "CASE WHEN NULLIF(usage.tool, '-') IS NULL THEN COALESCE(excluded.shell, usage.shell) ELSE usage.shell END"}
    sets = ",".join(f"{c}={keep.get(c, 'excluded.' + c)}" for c in USAGE_COLUMNS[1:])
    conn.executemany(
        f"INSERT INTO usage({cols}) VALUES({marks}) "
        f"ON CONFLICT(id) DO UPDATE SET {sets} WHERE excluded.output > usage.output",
        [tuple(_usage_value(r, c) for c in USAGE_COLUMNS) for r in rows])


def _usage_value(r, c):
    """tier, provider, requests, entrypoint, tool and shell are optional (parsers and old spoke exports may omit them)."""
    if c == "provider":
        return r.get("provider") or provider_for_model(r.get("model"))
    if c == "requests":
        return r.get("requests") if r.get("requests") is not None else 1
    return r.get(c) if c in ("tier", "entrypoint", "tool", "shell") else r[c]


def insert_quota(conn, rows):
    cols = ",".join(QUOTA_COLUMNS)
    conn.executemany(f"INSERT OR REPLACE INTO quota({cols}) VALUES({','.join('?' * len(QUOTA_COLUMNS))})",
                     [tuple(r[c] for c in QUOTA_COLUMNS) for r in rows])
