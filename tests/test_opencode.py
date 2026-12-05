"""OpenCode and Goose readers (SQLite, read-only): per-call rows, provider from the agent's own field, no text read or stored."""
import json
import os
import unittest

from quotasense_readers import goose, opencode

from agent_fixtures import SECRET, ReaderCase, sqlite_db

OC_SCHEMA = """
CREATE TABLE session (id TEXT PRIMARY KEY, directory TEXT, title TEXT);
CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INTEGER, time_updated INTEGER, data TEXT);
CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT, data TEXT);
CREATE TABLE credential (id TEXT, secret TEXT);
"""


def oc_assistant(model, prov, created, tokens, cwd="/home/u/projects/DemoApp"):
    return json.dumps({"role": "assistant", "modelID": model, "providerID": prov, "time": {"created": created, "completed": created + 900},
                       "path": {"cwd": cwd, "root": cwd}, "cost": 9.99, "mode": "build", "agent": "build", "parentID": "u",
                       "summary": False, "error": {"name": "UnknownError", "data": {"message": SECRET}},
                       "tokens": {"input": tokens[0], "output": tokens[1], "reasoning": tokens[2],
                                  "cache": {"read": tokens[3], "write": tokens[4]}}})


class OpenCode(ReaderCase):
    def setUp(self):
        super().setUp()
        self.dir = self.tmp / "xdg" / "opencode"
        t = 1762765200000  # 2025-11-10: before history_start
        now = 1794560400000  # 2026-11-13T09:00:00Z
        sqlite_db(self.dir / "opencode.db", OC_SCHEMA, {
            "session": [("ses1", "/home/u/projects/DemoApp", SECRET)],
            "message": [("msg1", "ses1", now, now, oc_assistant("claude-sonnet-5-5", "anthropic", now, (120, 300, 40, 5000, 800))),
                        ("msg2", "ses1", now, now, oc_assistant("deepseek-v4-pro", "deepseek", now + 1000, (10, 20, 0, 0, 0))),
                        ("msg3", "ses1", now, now, oc_assistant("glm-5.1", "zhipuai", now + 2000, (0, 0, 0, 0, 0))),  # aborted
                        ("msg4", "ses1", t, t, oc_assistant("gpt-5.5", "openai", t, (1, 1, 0, 0, 0))),
                        ("msg5", "ses1", now, now, json.dumps({"role": "user", "time": {"created": now}, "summary": {"title": SECRET}}))],
            "part": [("p1", "msg1", "ses1", json.dumps({"type": "text", "text": SECRET}))],
            "credential": [("c", SECRET)],
        })
        self.c = self.cfg()

    def test_rows(self):
        st = opencode.ingest(self.conn, self.c)
        self.assertEqual((st["files"], st["rows"]), (1, 2), st)
        rs = self.rows()
        a = rs["oc:msg1"]
        self.assertEqual((a["source"], a["provider"], a["model"], a["project"], a["session"], a["ts"]),
                         ("opencode", "anthropic", "claude-sonnet-5-5", "DemoApp", "ses1", "2026-11-13T09:00:00.900Z"))
        self.assertEqual((a["input"], a["output"], a["cache_read"], a["cache_write_5m"]), (120, 340, 5000, 800))
        self.assertEqual(rs["oc:msg2"]["provider"], "deepseek")
        self.assert_no_text()
        self.assertEqual(opencode.ingest(self.conn, self.c)["skipped"], 1)

    def test_v2_session_message(self):
        # OpenCode 2.4 (seen 2026-11-29): new replies go to session_message; its migration copies message rows (same ids)
        now = 1794560400000
        v2 = json.dumps({"time": {"created": now + 5000, "completed": now + 6000}, "agent": "build",
                         "model": {"id": "qwen3:1.7b", "providerID": "local-ollama", "variant": "default"},
                         "content": [{"type": "text", "text": SECRET}], "finish": "stop", "cost": 0,
                         "tokens": {"input": 2046, "output": 183, "reasoning": 0, "cache": {"read": 4, "write": 0}}})
        copied = json.dumps({"agent": "build", "model": {"id": "claude-sonnet-5-5", "providerID": "anthropic"},
                             "tokens": {"input": 120, "output": 300, "reasoning": 40, "cache": {"read": 5000, "write": 800}},
                             "time": {"created": now, "completed": now + 900}})
        sqlite_db(self.dir / "opencode.db", """
            CREATE TABLE session_v2 (id TEXT PRIMARY KEY, directory TEXT, title TEXT);
            CREATE TABLE session_message (id TEXT PRIMARY KEY, session_id TEXT, type TEXT, seq INTEGER,
              time_created INTEGER, time_updated INTEGER, data TEXT);""", {
            "session_v2": [("ses1", "/home/u/projects/DemoApp", SECRET), ("ses2", "/tmp/qs-agent-test/opencode", SECRET)],
            "session_message": [("msg1", "ses1", "assistant", 1, now, now, copied),
                                ("msg7", "ses2", "user", 1, now, now, json.dumps({"text": SECRET, "time": {"created": now}})),
                                ("msg8", "ses2", "assistant", 2, now, now, v2)]})
        st = opencode.ingest(self.conn, self.c)
        self.assertEqual(st["rows"], 3, st)  # msg1 (in both tables, once), msg2, msg8
        self.assertEqual(self.rows()["oc:msg1"]["output"], 340)
        a = self.rows()["oc:msg8"]
        self.assertEqual((a["model"], a["provider"], a["project"], a["session"], a["ts"], a["input"], a["output"], a["cache_read"]),
                         ("qwen3:1.7b", "qwen", "opencode", "ses2", "2026-11-13T09:00:06.000Z", 2046, 183, 4))
        self.assert_no_text()

    def test_legacy_json_only_without_db(self):
        os.remove(self.dir / "opencode.db")
        m = self.dir / "storage" / "message" / "ses9"
        m.mkdir(parents=True)
        (m / "msg9.json").write_text(json.dumps({"id": "msg9", "sessionID": "ses9", **json.loads(
            oc_assistant("gemini-3-flash-preview", "google", 1794560400000, (5, 6, 1, 2, 0)))}))
        (m / "bad.json").write_text("{nope")
        st = opencode.ingest(self.conn, self.c)
        self.assertEqual((st["rows"], st["malformed"]), (1, 1), st)
        self.assertEqual(self.rows()["oc:msg9"]["provider"], "google")
        self.assert_no_text()

    def test_missing_is_quiet(self):
        st = opencode.ingest(self.conn, self.cfg(opencode=[str(self.tmp / "nope")]))
        self.assertEqual((st["files"], st["notes"]), (0, []))


GOOSE_SCHEMA = """
CREATE TABLE sessions (id TEXT PRIMARY KEY, name TEXT, description TEXT, working_dir TEXT NOT NULL, created_at TIMESTAMP,
  updated_at TIMESTAMP, provider_name TEXT, model_config_json TEXT, recipe_json TEXT, accumulated_input_tokens INTEGER,
  accumulated_output_tokens INTEGER, accumulated_cache_read_tokens INTEGER, accumulated_cache_write_tokens INTEGER);
CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content_json TEXT, created_timestamp INTEGER);
"""
LEDGER = """CREATE TABLE usage_ledger (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, created_timestamp INTEGER NOT NULL,
  model TEXT, input_tokens INTEGER, output_tokens INTEGER, total_tokens INTEGER, cache_read_tokens INTEGER,
  cache_write_tokens INTEGER, cost REAL, cost_source TEXT, is_compaction INTEGER DEFAULT 0);"""


class Goose(ReaderCase):
    def make(self, ledger=True):
        sess = ("20261110_1", SECRET, SECRET, "/home/u/projects/SampleApp", "2026-11-10 01:00:00", "2026-11-10 02:00:00",
                "openrouter", json.dumps({"model_name": "deepseek/deepseek-v4-pro"}), SECRET, 3000, 400, 1000, 500)
        rows = {"sessions": [sess], "messages": [(1, "20261110_1", "user", json.dumps([{"text": SECRET}]), 1794560400)]}
        if ledger:
            rows["usage_ledger"] = [(1, "20261110_1", 1794560400, None, 2000, 300, 2300, 1000, 500, 0.5, "provider", 0),
                                    (2, "20261110_1", 1794560460, "deepseek/deepseek-v4-pro", 800, 100, 900, 0, 0, None, None, 0)]
        return sqlite_db(self.tmp / "gr" / "data" / "sessions" / "sessions.db", GOOSE_SCHEMA + (LEDGER if ledger else ""), rows)

    def test_ledger_rows(self):
        self.make()
        os.environ["GOOSE_PATH_ROOT"] = str(self.tmp / "gr")
        c = self.cfg()
        self.assertTrue(goose.found(c))
        st = goose.ingest(self.conn, c)
        self.assertEqual(st["rows"], 2, st)
        a = self.rows()["gs:20261110_1:1"]
        self.assertEqual((a["source"], a["provider"], a["model"], a["project"], a["ts"]),
                         ("goose", "openrouter", "deepseek/deepseek-v4-pro", "SampleApp", "2026-11-13T09:00:00.000Z"))
        self.assertEqual((a["input"], a["output"], a["cache_read"], a["cache_write_5m"]), (500, 300, 1000, 500))
        self.assert_no_text()
        self.assertEqual(goose.ingest(self.conn, c)["skipped"], 1)

    def test_old_db_gives_session_totals(self):
        p = self.make(ledger=False)
        st = goose.ingest(self.conn, self.cfg(goose=[str(p)]))
        self.assertEqual(st["rows"], 1, st)
        a = self.rows()["gs:20261110_1:total"]
        self.assertEqual((a["input"], a["output"], a["ts"]), (1500, 400, "2026-11-10T02:00:00.000Z"))


if __name__ == "__main__":
    unittest.main()
