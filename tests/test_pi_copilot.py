"""pi and GitHub Copilot CLI readers: per-request rows, cache net of input, no text stored, tolerant of odd lines.
Synthetic fixtures from the documented / assumed formats (quotasense/pi.py, quotasense/copilot.py docstrings)."""
from quotasense_readers import copilot, pi

from agent_fixtures import SECRET, ReaderCase, jsonl, sqlite_db

NOW = "2026-11-13T09:00:00.000Z"


class Pi(ReaderCase):
    def write(self):
        jsonl(self.tmp / "home" / ".pi" / "agent" / "sessions" / "--home-u-projects-DemoApp--" / "2026-11-13_s1.jsonl", [
            {"type": "session", "version": 3, "id": "pi-s1", "timestamp": NOW, "cwd": "/home/u/projects/DemoApp"},
            {"type": "message", "id": "u1", "timestamp": NOW, "message": {"role": "user", "content": [{"type": "text", "text": SECRET}]}},
            {"type": "message", "id": "a1", "timestamp": "2026-11-13T09:00:05.000Z", "message": {
                "role": "assistant", "content": [{"type": "text", "text": SECRET}], "provider": "anthropic", "model": "claude-sonnet-5-5",
                "usage": {"input": 100, "output": 50, "cacheRead": 4000, "cacheWrite": 300, "totalTokens": 4450,
                          "cost": {"total": 9.99}}}},
            {"type": "message", "id": "a2", "timestamp": "2026-11-13T09:00:06.000Z",
             "message": {"role": "assistant", "content": [], "provider": "openai", "model": "gpt-5.5"}},  # no usage: no row
            {"type": "usage", "id": "w1", "timestamp": "2026-11-13T09:05:00.000Z", "kind": "cache_warm", "provider": "anthropic",
             "model": "claude-sonnet-5-5", "usage": {"input": 0, "output": 0, "cacheRead": 50000, "cacheWrite": 0}},
            {"type": "custom_future_entry", "id": "x", "timestamp": NOW, "data": SECRET},
            "[1, 2]",
        ])

    def test_rows_usage_lines_and_no_text(self):
        self.write()
        cfg = self.cfg()
        st = pi.ingest(self.conn, cfg)
        self.assertEqual((st["rows"], st["malformed"]), (2, 1), st)
        rs = self.rows()
        a = rs["pi:pi-s1:a1"]
        self.assertEqual((a["source"], a["provider"], a["model"], a["project"], a["session"]),
                         ("pi", "anthropic", "claude-sonnet-5-5", "DemoApp", "pi-s1"))
        self.assertEqual((a["input"], a["output"], a["cache_read"], a["cache_write_5m"]), (100, 50, 4000, 300))
        self.assertEqual(rs["pi:pi-s1:w1"]["cache_read"], 50000)  # cache_warm usage line counts
        self.assert_no_text()
        self.assertEqual(pi.ingest(self.conn, cfg)["skipped"], 1)
        self.assertTrue(pi.found(cfg))

    def test_env_dir_and_missing_is_quiet(self):
        self.assertFalse(pi.found(self.cfg()))
        self.assertEqual(pi.ingest(self.conn, self.cfg())["files"], 0)
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {"PI_CODING_AGENT_DIR": str(self.tmp / "pa")}):
            self.assertEqual(pi.source_dirs(self.cfg()), [self.tmp / "pa" / "sessions"])


def usage_record(eid, ts, model, inp, out, cr, cw):
    return {"type": "session.usage_record", "id": eid, "timestamp": ts, "data": {"usage": {
        "model": model, "inputTokens": inp, "outputTokens": out, "cacheReadTokens": cr, "cacheWriteTokens": cw,
        "reasoningTokens": 3, "cost": 1.0, "copilotUsage": {"totalNanoAiu": 181977250}}}}


DB_SCHEMA = """
CREATE TABLE sessions (id TEXT PRIMARY KEY, cwd TEXT, created_at TEXT, summary TEXT);
CREATE TABLE assistant_usage_events (id INTEGER PRIMARY KEY, session_id TEXT, model TEXT, copilot_usage_model TEXT,
  input_tokens INTEGER, output_tokens INTEGER, cache_read_tokens INTEGER, reasoning_tokens INTEGER, total_nano_aiu INTEGER);
"""  # an older db: no cache_write_tokens, no created_at on events


class Copilot(ReaderCase):
    def setUp(self):
        super().setUp()
        self.home = self.tmp / "home" / ".copilot"
        jsonl(self.home / "session-state" / "s-ev" / "events.jsonl", [
            {"type": "session.start", "id": "e0", "timestamp": NOW, "data": {"sessionId": "s-ev", "context": {"cwd": "/home/u/projects/SampleApp"}}},
            {"type": "user.message", "id": "e1", "timestamp": NOW, "data": {"content": SECRET}},
            usage_record("e2", "2026-11-13T09:01:00.000Z", "claude-sonnet-4.5", 21363, 179, 20623, 737),
            usage_record("e3", "2026-11-13T09:02:00.000Z", "gpt-6.1-sol", 0, 0, 0, 0),  # no tokens: no row
            {"type": "session.shutdown", "id": "e4", "timestamp": NOW, "data": {"modelMetrics": {"x": {"usage": {"inputTokens": 9}}}}},
        ])
        # a session with only a shutdown (older build): its cumulative total, one row per model
        jsonl(self.home / "session-state" / "s-old" / "events.jsonl", [
            {"type": "session.shutdown", "id": "sd", "timestamp": NOW, "data": {"modelMetrics": {
                "gpt-6.1-sol": {"usage": {"inputTokens": 1000, "outputTokens": 100, "cacheReadTokens": 500}}}}},
        ], bad=False)
        sqlite_db(self.home / "session-store.db", DB_SCHEMA, {
            "sessions": [("s-ev", "/home/u/projects/SampleApp", NOW, SECRET), ("s-db", "/home/u/projects/OtherApp", "2026-11-12 10:00:00", SECRET)],
            "assistant_usage_events": [(1, "s-ev", "claude-sonnet-4.5", None, 21363, 179, 20623, 0, 5),  # in events: skipped
                                       (2, "s-db", "gpt-5.4-mini", "", 21343, 100, 20974, 0, 556570000),
                                       (3, "s-db", "auto", "some-copilot-model", 50, 5, 0, 0, 1),
                                       (4, "s-db", "gpt-5.4-mini", None, 0, 0, 0, 0, 0)],  # no tokens
        })

    def test_events_db_dedupe_and_no_text(self):
        cfg = self.cfg()
        self.assertTrue(copilot.found(cfg))
        st = copilot.ingest(self.conn, cfg)
        self.assertEqual(st["malformed"], 1, st)
        rs = self.rows()
        self.assertEqual(sorted(rs), ["cp:s-db:db:2", "cp:s-db:db:3", "cp:s-ev:e:e2", "cp:s-old:e:sd:gpt-6.1-sol"])
        e = rs["cp:s-ev:e:e2"]
        self.assertEqual((e["source"], e["provider"], e["model"], e["project"], e["session"], e["ts"]),
                         ("copilot", "github-copilot", "claude-sonnet-4-5", "SampleApp", "s-ev", "2026-11-13T09:01:00.000Z"))
        self.assertEqual((e["input"], e["output"], e["cache_read"], e["cache_write_5m"]), (3, 179, 20623, 737))
        d = rs["cp:s-db:db:2"]
        self.assertEqual((d["model"], d["project"], d["ts"], d["input"], d["cache_read"]),
                         ("gpt-5.4-mini", "OtherApp", "2026-11-12T10:00:00.000Z", 369, 20974))
        self.assertEqual(rs["cp:s-db:db:3"]["model"], "some-copilot-model")  # copilot_usage_model first
        o = rs["cp:s-old:e:sd:gpt-6.1-sol"]
        self.assertEqual((o["input"], o["output"], o["cache_read"]), (500, 100, 500))
        self.assert_no_text()
        st = copilot.ingest(self.conn, cfg)
        self.assertEqual((st["skipped"], st["parsed"]), (3, 0), st)

    def test_vscode_folderless_chat(self):
        # shaped like a real VS Code 1.148 Copilot Chat session (agent host, Windows, 2026-11-29), values replaced
        jsonl(self.home / "session-state" / "s-vs" / "events.jsonl", [
            {"type": "session.start", "id": "v0", "timestamp": NOW, "data": {
                "sessionId": "s-vs", "producer": "copilot-agent", "copilotVersion": "1.0.114", "selectedModel": "auto",
                "context": {"cwd": "c:\\Users\\u\\.copilot\\chats\\67f8d5b0-6027-405c-a0ea-035e6ae3e60d"}}},
            {"type": "session.usage_record", "id": "v1", "timestamp": "2026-11-13T09:03:00.000Z", "data": {"usage": {
                "model": "mai-code-2-flash", "inputTokens": 16000, "outputTokens": 120, "cacheReadTokens": 15000,
                "cacheWriteTokens": 0, "reasoningTokens": 0, "isAuto": True, "cost": 1, "copilotUsage": {"totalNanoAiu": 9},
                "apiCallId": "x", "initiator": "user"}}},
        ], bad=False)
        copilot.ingest(self.conn, self.cfg())
        v = self.rows()["cp:s-vs:e:v1"]
        self.assertEqual((v["source"], v["project"], v["model"], v["input"], v["cache_read"]),
                         ("copilot-vscode", "?", "mai-code-2-flash", 1000, 15000))
        self.assertEqual(self.rows()["cp:s-ev:e:e2"]["source"], "copilot")  # a CLI run in a folder stays the CLI's

    def test_model_names(self):
        self.assertEqual(copilot.model_name("claude-opus-4.5"), "claude-opus-4-5")
        self.assertEqual(copilot.model_name("gpt-5.4"), "gpt-5.4")
        self.assertIsNone(copilot.model_name(""))

    def test_not_installed_is_quiet(self):
        st = copilot.ingest(self.conn, self.cfg(copilot=[str(self.tmp / "nope")]))
        self.assertEqual((st["files"], st["notes"]), (0, []))


if __name__ == "__main__":
    import unittest
    unittest.main()
