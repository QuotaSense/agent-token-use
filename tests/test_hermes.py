"""Agent/provider split: usage migration + backfill, the Hermes reader, provider and price-name normalisation."""
import importlib.util
import json
import os
import shutil
import sqlite3
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from quotasense_readers import config, hermes, store

import helpers

IMPORTER = Path(__file__).resolve().parent.parent / "scripts" / "import_openrouter_prices.py"


def _importer():
    spec = importlib.util.spec_from_file_location("import_openrouter_prices", IMPORTER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Provider(unittest.TestCase):
    def test_normalisation(self):
        p = hermes.provider
        self.assertEqual(p("nous", "https://inference-api.nousresearch.com/v1", "deepseek/deepseek-v4-pro"), "nous")
        self.assertEqual(p("openrouter", "https://openrouter.ai/api/v1", "z-ai/glm-5.3-flash"), "openrouter")
        self.assertEqual(p("ollama-cloud", "https://ollama.com/v1", "glm-5.2"), "ollama-cloud")
        self.assertEqual(p("custom", "http://192.0.2.10:11434/v1", "gemma4:latest"), "ollama")
        self.assertEqual(p("custom", "http://127.0.0.1:11434/v1", "deepseek-v4-pro:cloud"), "ollama-cloud")
        self.assertEqual(p("custom", "http://localhost:20128/v1", "deepseek/deepseek-v4-pro"), "omniroute")
        self.assertEqual(p("custom", "http://localhost:20128/v1", "openrouter/deepseek/deepseek-v4-pro"), "openrouter")
        self.assertEqual(p("custom", "http://localhost:20128/v1", "qwen3.6:latest"), "ollama")
        self.assertEqual(p("auto", "https://openrouter.ai/api/v1", "z-ai/glm-5.2"), "openrouter")
        self.assertEqual(p("custom", "https://api.z.ai/api/anthropic", "glm-5.2"), "z-ai")
        self.assertEqual(p("custom", "http://localhost:20128/v1", "local-deepseek-v4-flash-0731"), "omniroute")
        self.assertEqual(p("custom", "https://llm.example.com/v1", "some-model"), "custom")
        self.assertEqual(p("", "", "claude-sonnet-5"), "anthropic")
        self.assertEqual(p("", "", "big-pickle"), "unknown")




class HermesReader(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.db = self.tmp / "state.db"
        c = sqlite3.connect(self.db)
        c.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, system_prompt TEXT, cwd TEXT)")
        c.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, content TEXT)")
        c.execute("CREATE TABLE session_model_usage (session_id TEXT NOT NULL, model TEXT NOT NULL, billing_provider TEXT NOT NULL "
                  "DEFAULT '', billing_base_url TEXT NOT NULL DEFAULT '', billing_mode TEXT NOT NULL DEFAULT '', task TEXT NOT NULL "
                  "DEFAULT '', api_call_count INTEGER NOT NULL DEFAULT 0, input_tokens INTEGER NOT NULL DEFAULT 0, output_tokens "
                  "INTEGER NOT NULL DEFAULT 0, cache_read_tokens INTEGER NOT NULL DEFAULT 0, cache_write_tokens INTEGER NOT NULL "
                  "DEFAULT 0, reasoning_tokens INTEGER NOT NULL DEFAULT 0, estimated_cost_usd REAL NOT NULL DEFAULT 0, "
                  "actual_cost_usd REAL NOT NULL DEFAULT 0, cost_status TEXT, cost_source TEXT, first_seen REAL, last_seen REAL, "
                  "PRIMARY KEY (session_id, model, billing_provider, billing_base_url, billing_mode, task))")
        c.execute("INSERT INTO sessions VALUES('s1', 'SECRET PROMPT', '/home/u/proj/NotesApp')")
        c.execute("INSERT INTO messages VALUES(1, 's1', 'SECRET MESSAGE')")
        t = 1793000000  # 2026-10-26
        rows = [("s1", "z-ai/glm-5.3-flash", "openrouter", "https://openrouter.ai/api/v1", "", 3, 1000, 100, 50, 5, t),
                ("s1", "z-ai/glm-5.3-flash", "openrouter", "https://openrouter.ai/api/v1", "chat_completions", 2, 10, 1, 0, 0, t + 60),
                ("s2", "gemma4:latest", "custom", "http://192.0.2.10:11434/v1", "", 7, 500, 50, 0, 0, t),
                ("s3", "old", "nous", "", "", 1, 1, 1, 0, 0, 1700000000)]  # before history_start: dropped
        c.executemany("INSERT INTO session_model_usage(session_id, model, billing_provider, billing_base_url, task, api_call_count, "
                      "input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, last_seen) VALUES(?,?,?,?,?,?,?,?,?,?,?)", rows)
        c.commit()
        c.close()
        self.cfg = self.config(self.db)
        self.conn = store.connect(str(self.tmp / "t.db"))
        self.addCleanup(self.conn.close)

    def config(self, db):
        none = str(self.tmp / "none")
        return helpers.load_config(self.tmp, host="host-a", history_start="2026-09-01",
                                   sources={"claude": [none], "codex": [none], "hermes": [str(db)]})

    def rows(self):
        cols = store.USAGE_COLUMNS
        return {r[0]: dict(zip(cols, r)) for r in self.conn.execute(f"SELECT {','.join(cols)} FROM usage")}

    def test_one_row_per_session_model_provider_and_no_text(self):
        st = hermes.ingest(self.conn, self.cfg)
        self.assertEqual(st["rows"], 2, st)
        rs = self.rows()
        a = rs["hm:s1:z-ai/glm-5.3-flash:openrouter"]
        self.assertEqual((a["source"], a["provider"], a["requests"], a["input"], a["output"], a["cache_read"], a["cache_write_5m"]),
                         ("hermes", "openrouter", 5, 1010, 101, 50, 5))
        self.assertEqual((a["project"], a["ts"], a["host"]), ("NotesApp", "2026-10-26T07:34:20Z", config.host(self.cfg)))
        b = rs["hm:s2:gemma4:latest:ollama"]
        self.assertEqual((b["provider"], b["project"], b["requests"]), ("ollama", "?", 7))
        dump = "\n".join(self.conn.iterdump())
        self.assertNotIn("SECRET", dump)
        self.assertNotIn("openrouter.ai", dump)  # base URLs are never stored

    def test_growing_session_updates_in_place_and_unchanged_db_skips(self):
        hermes.ingest(self.conn, self.cfg)
        self.assertEqual(hermes.ingest(self.conn, self.cfg)["skipped"], 1)
        c = sqlite3.connect(self.db)
        c.execute("UPDATE session_model_usage SET api_call_count=9, output_tokens=900, last_seen=last_seen+600 WHERE session_id='s2'")
        c.commit()
        c.close()
        hermes.ingest(self.conn, self.cfg)
        rs = self.rows()
        self.assertEqual(len(rs), 2)
        self.assertEqual((rs["hm:s2:gemma4:latest:ollama"]["requests"], rs["hm:s2:gemma4:latest:ollama"]["output"]), (9, 900))

    def test_missing_db_is_quiet(self):
        self.assertEqual(hermes.ingest(self.conn, self.config(self.tmp / "nope.db"))["files"], 0)


class HermesCurrent(unittest.TestCase):
    """Today's schema: profiles, the session name, the newest request's prompt size and the prompt-cache clock."""

    def make(self, path, sid, root=None, cwd=None, title=None, anchor=None, clock=None, msgs=()):
        path.parent.mkdir(parents=True, exist_ok=True)
        c = sqlite3.connect(path)
        c.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, system_prompt TEXT, cwd TEXT, git_repo_root TEXT, title TEXT, "
                  "model_config TEXT, prompt_cache_clock TEXT)")
        c.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, content TEXT, api_content TEXT, token_count INTEGER, "
                  "active INTEGER NOT NULL DEFAULT 1, compacted INTEGER NOT NULL DEFAULT 0)")
        c.execute("CREATE TABLE session_model_usage (session_id TEXT, model TEXT, billing_provider TEXT DEFAULT '', billing_base_url "
                  "TEXT DEFAULT '', api_call_count INTEGER, input_tokens INTEGER, output_tokens INTEGER, cache_read_tokens INTEGER, "
                  "cache_write_tokens INTEGER, last_seen REAL)")
        mc = json.dumps({"model": "m", "_usage_anchor": anchor, "_note": "SECRET CONFIG"}) if anchor else None
        c.execute("INSERT INTO sessions VALUES(?,?,?,?,?,?,?)", (sid, "SECRET PROMPT", cwd, root, title, mc, json.dumps(clock) if clock else None))
        c.executemany("INSERT INTO messages(session_id, content, api_content, token_count, active, compacted) VALUES(?,?,?,?,?,?)",
                      [(sid, "SECRET MESSAGE", "SECRET API", n, a, k) for n, a, k in msgs])
        c.execute("INSERT INTO session_model_usage VALUES(?,?,?,?,?,?,?,?,?,?)",
                  (sid, "z-ai/glm-5.3-flash", "openrouter", "https://openrouter.ai/api/v1", 4, 2000, 400, 80000, 1000, 1793000000))
        c.commit()
        c.close()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.conn = store.connect(str(self.tmp / "t.db"))
        self.addCleanup(self.conn.close)
        self.home = self.tmp / "hermes"
        self.make(self.home / "state.db", "a", root="/r/QuotaSense", cwd="/r/QuotaSense/apps/x", title="T",
                  anchor={"prompt_tokens": 30000, "completion_tokens": 150, "base_last_fp": "f"},
                  clock={"confidence": "declared", "tier": "30m", "guaranteed_until": 1793001800.0, "estimated_until": 1793001800.0})
        self.make(self.home / "profiles" / "trader" / "state.db", "b", cwd="/w/Trader", msgs=[(20000, 1, 0), (500, 1, 0), (9000, 0, 1), (7, 0, 0)],
                  clock={"confidence": "assumed", "tier": "30m", "guaranteed_until": 1793001800.0})
        self.make(self.home / "profiles" / "chat" / "state.db", "c", title="Daily brief")
        self.make(self.home / "profiles" / "empty" / "state.db", "d")

    def ingest(self, **env):
        none = str(self.tmp / "none")
        cfg = helpers.load_config(self.tmp, host="host-a", history_start="2026-09-01", sources={"claude": [none], "codex": [none]})
        with unittest.mock.patch.dict(os.environ, {"HERMES_HOME": str(self.home)}):
            st = hermes.ingest(self.conn, cfg)
        self.host = config.host(cfg)
        cols = store.USAGE_COLUMNS
        return st, {r[0]: dict(zip(cols, r)) for r in self.conn.execute(f"SELECT {','.join(cols)} FROM usage")}


    def test_cache_clock_only_where_hermes_vouches_for_it(self):
        self.ingest()
        got = self.conn.execute("SELECT session, source, host, project, expires_at, tier FROM cache_clock").fetchall()
        self.assertEqual(got, [("a", "hermes", self.host, "QuotaSense", "2026-10-26T08:03:20Z", "30m")])

    def test_config_source_overrides_home(self):
        cfg = helpers.load_config(self.tmp, host="host-a", sources={"hermes": [str(self.home / "profiles" / "chat" / "state.db")]})
        self.assertEqual(hermes.db_paths(cfg), [self.home / "profiles" / "chat" / "state.db"])


if __name__ == "__main__":
    unittest.main()
