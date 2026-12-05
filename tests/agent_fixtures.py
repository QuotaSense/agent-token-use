"""Shared setup for the 2026-11 agent reader tests (not a test module). Every fixture is synthetic, written from the
documented format (.paul/research/providers-2026-11.md); text fields hold SECRET so a test can prove none is stored."""
import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from quotasense_readers import store

import helpers

SECRET = "SECRET prompt and reply text"


def jsonl(path, records, bad=True):
    """Write records as JSONL (a str record is written as is), plus one malformed line when bad."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [r if isinstance(r, str) else json.dumps(r) for r in records] + (["{not json"] if bad else [])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def sqlite_db(path, script, rows):
    """Create a db from a schema script, then insert {table: [tuple, ...]}."""
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript(script)
    for table, vals in rows.items():
        for v in vals:
            db.execute(f"INSERT INTO {table} VALUES({','.join('?' * len(v))})", v)
    db.commit()
    db.close()
    return path


class ReaderCase(unittest.TestCase):
    """Temp HOME (no real agent data is ever read), a temp DB and a config whose sources point into the temp dir."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        env = mock.patch.dict("os.environ", {"HOME": str(self.tmp / "home"), "USERPROFILE": str(self.tmp / "home"),  # Path.home() on Windows
                                             "XDG_DATA_HOME": str(self.tmp / "xdg"),
                                             "APPDATA": "", "GOOSE_PATH_ROOT": "", "AMP_DATA_DIR": "", "GROK_HOME": "",
                                             "DSH_HOME": "", "PI_CODING_AGENT_DIR": "", "COPILOT_HOME": "", "XDG_CONFIG_HOME": "",
                                             "KILO_HOME": "", "CONTINUE_GLOBAL_DIR": "", "OPENCLAW_STATE_DIR": "", "OPENCLAW_HOME": "",
                                             "CLINE_DIR": ""})
        env.start()
        self.addCleanup(env.stop)
        self.conn = store.connect(str(self.tmp / "t.db"))
        self.addCleanup(self.conn.close)

    def cfg(self, **sources):
        none = str(self.tmp / "none")
        return helpers.load_config(self.tmp, host="host-a", history_start="2026-09-01",
                                   sources={"claude": [none], "codex": [none], **sources})

    def rows(self):
        cols = store.USAGE_COLUMNS
        return {r[0]: dict(zip(cols, r)) for r in self.conn.execute(f"SELECT {','.join(cols)} FROM usage")}

    def assert_no_text(self):
        self.assertNotIn("SECRET", "\n".join(self.conn.iterdump()))
