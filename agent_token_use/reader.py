"""Shared ingest loops for the agent readers added 2026-11 (qwen, opencode, goose, aider, amp, grok, dsh, kilo,
continue, copilot-vscode, openclaw, cline).

Same contract as omp.py / hermes.py: read-only, token metadata only, one transaction per file, unchanged input skipped.
Format notes per agent are in each module docstring.
"""
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from . import config, store


def new_stats():
    return dict(files=0, parsed=0, skipped=0, lines=0, malformed=0, rows=0, notes=[])


def iso(v):
    """Epoch seconds or ms (number or digit string) or an ISO string -> ISO UTC with Z; '' if unusable."""
    if isinstance(v, str) and v.strip().isdigit():
        v = int(v)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if v <= 0:
            return ""
        d = datetime.fromtimestamp(v / 1000 if v > 1e11 else v, timezone.utc)
        return d.isoformat(timespec="milliseconds").replace("+00:00", "Z")
    if isinstance(v, str) and v:
        try:  # normalise offsets and SQLite's "YYYY-MM-DD HH:MM:SS" to UTC Z, so rows sort by ts
            d = datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError:
            return ""
        d = d if d.tzinfo else d.replace(tzinfo=timezone.utc)
        return d.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    return ""


def n(v):
    """A token count: non-negative int, anything else 0."""
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else 0


def row(source, key, path, ts, model, provider, project=None, session=None, input=0, output=0, cache_read=0,
        cache_write=0, requests=1):
    return dict(id=key, path=str(path), source=source, ts=ts, project=project or "?", session=session,
                model=model if isinstance(model, str) and model else None, sub=0, input=n(input), output=n(output),
                cache_read=n(cache_read), cache_write_5m=n(cache_write), cache_write_1h=0, tier=None,
                provider=provider, requests=requests)


def project_of(cwd):
    return Path(cwd).name or "?" if isinstance(cwd, str) and cwd.strip() else None


EDITORS = ("Code", "Code - Insiders", "VSCodium", "Cursor")  # VS Code and its forks that host the same extensions


def editor_user_dirs(names=EDITORS):
    """Each editor's User dir: Linux ~/.config/<name>/User, macOS ~/Library/Application Support/<name>/User, Windows
    %APPDATA%\\<name>\\User, plus VS Code Server's (Remote SSH / WSL). Portable installs: set the path in sources."""
    home = Path.home()
    bases = [Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config"), home / "Library" / "Application Support"]
    if os.environ.get("APPDATA"):
        bases.append(Path(os.environ["APPDATA"]))
    return [b / n / "User" for b in bases for n in names] + [home / ".vscode-server" / "data" / "User"]


def global_storage(user_dirs, ext):
    """<User>/globalStorage/<ext> plus each profile's copy (<User>/profiles/<id>/globalStorage/<ext>)."""
    out = []
    for u in user_dirs:
        out.append(u / "globalStorage" / ext)
        out += sorted(u.glob(f"profiles/*/globalStorage/{ext}"))
    return out


def ingest_files(conn, cfg, source, paths, parse, verbose=False, stats=None):
    """Re-parse each changed file (size, mtime) and replace its rows. parse(path, history_start, stats) -> rows."""
    stats = stats or new_stats()
    known = {p: (s, m) for p, s, m in conn.execute("SELECT path,size,mtime FROM files WHERE source=?", (source,))}
    host = config.host(cfg)
    for path in paths:
        stats["files"] += 1
        st = path.stat()
        if known.get(str(path)) == (st.st_size, st.st_mtime):
            stats["skipped"] += 1
            continue
        try:
            rows = parse(path, cfg["history_start"], stats)
        except (OSError, ValueError) as e:  # unreadable, or not this agent's format
            stats["malformed"] += 1
            stats["notes"].append(f"{source}: skipped {path}: {e}")
            continue
        for r in rows:
            r["host"] = host
        with conn:
            conn.execute("DELETE FROM usage WHERE path=?", (str(path),))
            store.upsert_usage(conn, rows)
            conn.execute("INSERT OR REPLACE INTO files VALUES(?,?,?,?)", (str(path), source, st.st_size, st.st_mtime))
        stats["parsed"] += 1
        stats["rows"] += len(rows)
        if verbose:
            print(f"  {source:8} {len(rows):5} rows  {path}")
    return stats


def open_ro(path):
    return sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)


def columns(db, table):
    return {r[1] for r in db.execute(f"PRAGMA table_info({table})")}


def ingest_db(conn, cfg, source, path, read_rows, verbose=False, stats=None):
    """One SQLite file read read-only; skipped when what it yields is unchanged (the db file changes while the agent runs).
    read_rows(path, history_start) -> rows."""
    stats = stats or new_stats()
    stats["files"] += 1
    try:
        rows = read_rows(path, cfg["history_start"])
    except sqlite3.Error as e:
        stats["malformed"] += 1
        stats["notes"].append(f"{source}: skipped {path}: {e}")
        return stats
    host = config.host(cfg)
    for r in rows:
        r["host"] = host
    stats["lines"] += len(rows)
    sig = (sum(r["input"] + r["output"] + r["cache_read"] for r in rows) + len(rows), max((r["ts"] for r in rows), default=""))
    known = conn.execute("SELECT size, mtime FROM files WHERE path=?", (str(path),)).fetchone()
    if known and (known[0], str(known[1])) == (sig[0], sig[1]):
        stats["skipped"] += 1
        return stats
    with conn:
        conn.execute("DELETE FROM usage WHERE path=?", (str(path),))
        store.upsert_usage(conn, rows)
        conn.execute("INSERT OR REPLACE INTO files VALUES(?,?,?,?)", (str(path), source, sig[0], sig[1]))
    stats["parsed"] += 1
    stats["rows"] += len(rows)
    if verbose:
        print(f"  {source:8} {len(rows):5} rows  {path}")
    return stats
