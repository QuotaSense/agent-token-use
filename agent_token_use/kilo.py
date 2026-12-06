"""Kilo Code reader (CLI, and the VS Code and JetBrains extensions, which run the same engine). Kilo vendors OpenCode
(packages/opencode/src/storage/db.ts, read 2026-11-20), so <data dir>/kilo.db and kilo-<channel>.db have OpenCode's
schema and are read with opencode.read_db: assistant messages' model, provider, time, cwd and token counts only.
Data dir: $KILO_HOME, else $XDG_DATA_HOME/kilo (~/.local/share/kilo, also on macOS), else %APPDATA%\\kilo on Windows.
Older extension builds wrote Cline-style tasks under <editor User>/globalStorage/kilocode.kilo-code/tasks/: read with
cline.parse_task (token counts only; never the chat text in those files).
"""
import os
from pathlib import Path

from . import cline, opencode, reader

SOURCE = "kilo"
LABEL = "Kilo Code"
EXT = "kilocode.kilo-code"


def data_dirs(cfg):
    dirs = cfg["sources"].get(SOURCE)
    if dirs:
        return [Path(os.path.expanduser(d)) for d in dirs]
    if os.environ.get("KILO_HOME"):
        return [Path(os.environ["KILO_HOME"])]
    out = [Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "kilo"]
    return out + ([Path(os.environ["APPDATA"]) / "kilo"] if os.environ.get("APPDATA") else [])


def task_dirs(cfg):
    return [] if cfg["sources"].get(SOURCE) else [g / "tasks" for g in reader.global_storage(reader.editor_user_dirs(), EXT)]


def found(cfg):
    return any(d.is_dir() for d in data_dirs(cfg) + task_dirs(cfg))


def read_db(path, history_start):
    """opencode.read_db's rows, as Kilo's: source kilo, ids kc:<message id>."""
    rows = opencode.read_db(path, history_start)
    for r in rows:
        r["source"], r["id"] = SOURCE, "kc:" + r["id"].split(":", 1)[1]
    return rows


def ingest(conn, cfg, verbose=False):
    stats = reader.new_stats()
    for d in data_dirs(cfg):
        for db in sorted(d.glob("kilo*.db")) if d.is_dir() else []:  # kilo.db, or kilo-<channel>.db
            reader.ingest_db(conn, cfg, SOURCE, db, read_db, verbose, stats)
    reader.ingest_files(conn, cfg, SOURCE, cline.task_files(task_dirs(cfg)),
                        lambda p, h, s: cline.parse_task(p, h, s, SOURCE, "kt"), verbose, stats)
    return stats
