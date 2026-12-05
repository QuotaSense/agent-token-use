"""Kilo Code, Continue, Copilot in VS Code, OpenClaw and Cline readers: usage only, read-only, no text stored.
Every fixture is synthetic, written from the documented (or assumed) format; each has a malformed record and a record
without tokens."""
import json
import unittest
from unittest import mock

from quotasense_readers import cline, continue_dev, copilot_vscode, kilo, openclaw

from agent_fixtures import SECRET, ReaderCase, jsonl, sqlite_db
from test_opencode import OC_SCHEMA, oc_assistant

NOW = 1794560400000  # 2026-11-13T09:00:00Z


def api_req(ts, **tok):
    return {"ts": ts, "type": "say", "say": "api_req_started", "text": json.dumps({"request": SECRET, **tok})}


def cline_task(d, msgs, model_usage=None):
    d.mkdir(parents=True, exist_ok=True)
    (d / "ui_messages.json").write_text(msgs if isinstance(msgs, str) else json.dumps(msgs))
    if model_usage is not None:
        (d / "task_metadata.json").write_text(json.dumps({"files_in_context": [{"path": SECRET}], "model_usage": model_usage}))
    (d / "api_conversation_history.json").write_text(json.dumps([{"role": "user", "content": SECRET}]))


class Kilo(ReaderCase):
    def test_db_and_legacy_tasks(self):
        d = self.tmp / "xdg" / "kilo"
        sqlite_db(d / "kilo.db", OC_SCHEMA, {
            "session": [("ses1", "/home/u/projects/DemoApp", SECRET)],
            "message": [("m1", "ses1", NOW, NOW, oc_assistant("claude-sonnet-5-5", "kilo", NOW, (100, 200, 10, 3000, 50))),
                        ("m2", "ses1", NOW, NOW, oc_assistant("gpt-5.5", "openai", NOW, (0, 0, 0, 0, 0)))],  # no tokens
            "part": [("p1", "m1", "ses1", json.dumps({"type": "text", "text": SECRET}))], "credential": []})
        # legacy Cline-style task, with a malformed usage record
        t = self.tmp / "home" / ".config" / "Code" / "User" / "globalStorage" / "kilocode.kilo-code" / "tasks" / "t1"
        cline_task(t, [api_req(NOW, tokensIn=5, tokensOut=6, cacheReads=7, cacheWrites=8), {"ts": NOW, "say": "api_req_started", "text": "{bad"}],
                   [{"ts": NOW - 1, "model_id": "claude-opus-5-5", "model_provider_id": "anthropic"}])
        c = self.cfg()
        self.assertTrue(kilo.found(c))
        st = kilo.ingest(self.conn, c)
        rs = self.rows()
        self.assertEqual(sorted(rs), ["kc:m1", f"kt:t1:{NOW}:0"])
        a = rs["kc:m1"]
        self.assertEqual((a["source"], a["provider"], a["model"], a["project"], a["input"], a["output"], a["cache_read"]),
                         ("kilo", "anthropic", "claude-sonnet-5-5", "DemoApp", 100, 210, 3000))  # provider by model, as OpenCode
        b = rs[f"kt:t1:{NOW}:0"]
        self.assertEqual((b["source"], b["model"], b["provider"], b["cache_write_5m"]), ("kilo", "claude-opus-5-5", "anthropic", 8))
        self.assertEqual(st["malformed"], 1)
        self.assert_no_text()
        self.assertEqual(kilo.ingest(self.conn, c)["skipped"], 2)


class Continue(ReaderCase):
    def test_tokens_generated(self):
        p = self.tmp / "home" / ".continue" / "dev_data" / "devdata.sqlite"
        sqlite_db(p, """CREATE TABLE tokens_generated (id INTEGER PRIMARY KEY AUTOINCREMENT, model TEXT NOT NULL, provider TEXT NOT NULL,
                        tokens_prompt INTEGER NOT NULL, tokens_generated INTEGER NOT NULL, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP);
                        CREATE TABLE chat (prompt TEXT);""", {
            "tokens_generated": [(1, "claude-sonnet-5-5", "anthropic", 1200, 300, "2026-11-13 09:00:00"),
                                 (2, "qwen3-coder", "ollama", 0, 0, "2026-11-13 09:01:00"),  # no tokens
                                 (3, "gpt-5.5", "openai", 10, 5, "not a date"),  # malformed time
                                 (4, "gpt-5.5", "openai", 10, 5, "2025-01-01 00:00:00")],  # before history_start
            "chat": [(SECRET,)]})
        c = self.cfg()
        self.assertTrue(continue_dev.found(c))
        st = continue_dev.ingest(self.conn, c)
        rs = list(self.rows().values())
        self.assertEqual(st["rows"], 1)
        self.assertEqual([(r["source"], r["provider"], r["model"], r["ts"], r["input"], r["output"], r["project"], r["session"])
                          for r in rs], [("continue", "anthropic", "claude-sonnet-5-5", "2026-11-13T09:00:00.000Z", 1200, 300, "?", None)])
        self.assert_no_text()
        self.assertEqual(continue_dev.ingest(self.conn, c)["skipped"], 1)

    def test_cli_sessions(self):
        # shaped like a real cn 1.5.47 session (2026-11-29), text replaced
        d = self.tmp / "home" / ".continue" / "sessions"
        d.mkdir(parents=True)
        (d / "sessions.json").write_text(json.dumps([{"sessionId": "s1", "title": SECRET, "dateCreated": str(NOW),
                                                      "workspaceDirectory": "/tmp/qs-agent-test/continue", "messageCount": 2}]))
        usage = lambda p, c, cached: {"prompt_tokens": p, "prompt_tokens_details": {"cached_tokens": cached},
                                      "completion_tokens": c, "total_tokens": p + c, "model": "qwen3:1.7b", "cost_cents": 0}
        (d / "s1.json").write_text(json.dumps({"sessionId": "s1", "title": SECRET, "workspaceDirectory": "/tmp/qs-agent-test/continue",
            "history": [{"message": {"role": "user", "content": SECRET}, "contextItems": [], "editorState": SECRET},
                        {"message": {"role": "assistant", "content": SECRET, "usage": usage(1313, 341, 4),
                                     "toolCalls": [{"id": "c", "type": "function", "function": {"name": "Bash", "arguments": SECRET}}]},
                         "contextItems": [], "toolCallStates": []},
                        {"message": {"role": "assistant", "content": SECRET, "usage": usage(1362, 235, 1313)}, "contextItems": []},
                        {"message": {"role": "assistant", "content": SECRET, "usage": {"promptTokens": 9, "completionTokens": 9}}}],
            "usage": {"totalCost": 0.004, "promptTokens": 2675, "completionTokens": 576}}))
        (d / "bad.json").write_text("{nope")
        c = self.cfg()
        self.assertTrue(continue_dev.found(c))
        st = continue_dev.ingest(self.conn, c)
        self.assertEqual((st["rows"], st["malformed"]), (2, 1), st)
        rs = sorted(self.rows().values(), key=lambda r: r["id"])
        self.assertEqual([(r["model"], r["project"], r["session"], r["ts"], r["input"], r["output"], r["cache_read"]) for r in rs],
                         [("qwen3:1.7b", "continue", "s1", "2026-11-13T09:00:00.000Z", 1309, 341, 4),
                          ("qwen3:1.7b", "continue", "s1", "2026-11-13T09:00:00.000Z", 49, 235, 1313)])
        self.assert_no_text()
        self.assertEqual(continue_dev.ingest(self.conn, c)["skipped"], 1)

    def test_missing_is_quiet(self):
        st = continue_dev.ingest(self.conn, self.cfg())
        self.assertEqual((st["files"], st["notes"]), (0, []))


class CopilotVSCode(ReaderCase):
    def ws(self, editor="Code"):
        w = self.tmp / "home" / ".config" / editor / "User" / "workspaceStorage" / "abc123"
        (w / "chatSessions").mkdir(parents=True)
        (w / "workspace.json").write_text(json.dumps({"folder": "file:///home/u/projects/Alpha%20Mon"}))
        return w / "chatSessions"

    @staticmethod
    def req(rid, ts, model="copilot/claude-sonnet-4.5", totals=None, meta=None):
        meta = dict(meta or {}, **({"modelTotals": totals} if totals is not None else {}))
        return {"requestId": rid, "timestamp": ts, "modelId": model, "message": {"text": SECRET},
                "response": [{"value": SECRET}], "result": {"metadata": {"codeBlocks": [SECRET], **meta}}}

    def test_jsonl_change_log_replayed(self):
        d = self.ws()
        r1 = self.req("r1", NOW, totals=[{"modelId": "claude-sonnet-4.5", "inputTokens": 1000, "outputTokens": 200, "cachedTokens": 600}])
        r2 = self.req("r2", NOW + 1000, model="copilot/auto", meta={"resolvedModel": "gpt-5.1"})
        r3 = self.req("r3", NOW + 2000, totals=[{"inputTokens": 0, "outputTokens": 0}])  # no tokens
        jsonl(d / "s1.jsonl", [
            {"kind": 0, "v": {"version": 3, "sessionId": "s1", "customTitle": SECRET, "requests": []}},
            {"kind": 2, "k": ["requests"], "v": [r1, r2]},
            {"kind": 1, "k": ["requests", 1, "result", "metadata", "modelTotals"],
             "v": [{"inputTokens": 50, "outputTokens": 5, "cachedTokens": 0}]},
            {"kind": 2, "k": ["requests"], "v": [r3], "i": 2},
            {"kind": 1, "k": ["requests", 9, "result"], "v": {}},  # unresolvable path
            {"kind": 3, "k": ["customTitle"]},
        ])  # plus a malformed line
        (d / "s1.json").write_text(json.dumps({"sessionId": "s1", "requests": [r1]}))  # older copy: the .jsonl wins
        c = self.cfg()
        self.assertTrue(copilot_vscode.found(c))
        st = copilot_vscode.ingest(self.conn, c)
        self.assertEqual((st["files"], st["malformed"]), (1, 2), st)
        rs = self.rows()
        self.assertEqual(sorted(rs), ["cpv:s1:r1:claude-sonnet-4-5", "cpv:s1:r2:gpt-5.1"])
        a = rs["cpv:s1:r1:claude-sonnet-4-5"]
        self.assertEqual((a["source"], a["provider"], a["project"], a["session"], a["input"], a["output"], a["cache_read"], a["ts"]),
                         ("copilot-vscode", "github-copilot", "Alpha Mon", "s1", 400, 200, 600, "2026-11-13T09:00:00.000Z"))
        self.assertEqual(rs["cpv:s1:r2:gpt-5.1"]["input"], 50)
        self.assert_no_text()

    def test_old_json_and_empty_window(self):
        d = self.ws("Code - Insiders")
        (d / "s2.json").write_text(json.dumps({"sessionId": "s2", "requests": [
            self.req("q1", NOW, model="copilot/gpt-4.1", meta={"usage": {"promptTokens": 70, "completionTokens": 7}}),
            "not a request"]}))
        (d / "bad.json").write_text("{nope")
        e = self.tmp / "home" / ".config" / "Code" / "User" / "globalStorage" / "emptyWindowChatSessions"
        e.mkdir(parents=True)
        (e / "s3.json").write_text(json.dumps({"sessionId": "s3", "requests": [
            self.req("q2", NOW, totals=[{"modelId": "gpt-5.1", "inputTokens": 9, "outputTokens": 1}])]}))
        st = copilot_vscode.ingest(self.conn, self.cfg())
        self.assertEqual(st["malformed"], 1)
        rs = self.rows()
        self.assertEqual({k: (r["model"], r["project"], r["input"]) for k, r in rs.items()},
                         {"cpv:s2:q1:gpt-4.1": ("gpt-4.1", "Alpha Mon", 70), "cpv:s3:q2:gpt-5.1": ("gpt-5.1", "?", 9)})
        self.assert_no_text()


class OpenClaw(ReaderCase):
    def msg(self, mid, model, usage, ts="2026-11-13T09:00:00.000Z"):
        return {"type": "message", "id": mid, "parentId": None, "timestamp": ts,
                "message": {"role": "assistant", "api": "x", "provider": "openrouter", "model": model,
                            "content": [{"type": "text", "text": SECRET}], "usage": usage, "stopReason": "stop"}}

    def test_jsonl_logs_and_rotated_copies(self):
        s = self.tmp / "home" / ".openclaw" / "agents" / "main" / "sessions"
        u = {"input": 100, "output": 20, "cacheRead": 500, "cacheWrite": 30, "totalTokens": 650, "cost": {"total": 9.9}}
        sess = {"type": "session", "version": 3, "id": "S1", "timestamp": "2026-11-13T08:00:00Z", "cwd": "/home/u/projects/DemoApp"}
        jsonl(s / "S1.jsonl", [sess, {"type": "message", "id": "u1", "message": {"role": "user", "content": SECRET}},
                               self.msg("a1", "z-ai/glm-5.1", u),
                               self.msg("a2", "z-ai/glm-5.1", {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0})])
        jsonl(s / "S1.checkpoint.c1.jsonl", [sess, self.msg("a0", "z-ai/glm-5.1", u), self.msg("a1", "z-ai/glm-5.1", u)], bad=False)
        jsonl(s / "S1.jsonl.deleted.1777395636761", [sess, self.msg("d1", "z-ai/glm-5.1", u)], bad=False)
        jsonl(s / "S1.trajectory.jsonl", [{"type": "model.completed", "usage": u}], bad=False)
        (s / "sessions.json").write_text(json.dumps({"x": SECRET}))
        c = self.cfg()
        self.assertTrue(openclaw.found(c))
        st = openclaw.ingest(self.conn, c)
        self.assertEqual((st["files"], st["malformed"]), (3, 1), st)
        rs = self.rows()
        self.assertEqual(sorted(rs), ["ocl:S1:a0", "ocl:S1:a1", "ocl:S1:d1"])  # a1 in two files: one row
        a = rs["ocl:S1:a1"]
        self.assertEqual((a["source"], a["provider"], a["model"], a["project"], a["input"], a["output"], a["cache_read"], a["cache_write_5m"]),
                         ("openclaw", "openrouter", "z-ai/glm-5.1", "DemoApp", 100, 20, 500, 30))
        self.assert_no_text()

    def agent_db(self):
        return self.tmp / "home" / ".openclaw" / "agents" / "main" / "agent" / "openclaw-agent.sqlite"

    @unittest.skipIf(openclaw.zstd is None, "compression.zstd needs Python 3.14+")
    def test_sqlite_zstd_events(self):
        z = openclaw.zstd.compress
        ev = lambda d: z(json.dumps(d).encode())  # noqa: E731
        sess = {"type": "session", "id": "S2", "cwd": "/home/u/projects/SampleApp"}
        sqlite_db(self.agent_db(), """CREATE TABLE transcript_events (id INTEGER PRIMARY KEY, session_id TEXT, seq INTEGER, event_zstd BLOB);
                                      CREATE TABLE auth_profile_store (store_key TEXT, store_json TEXT, updated_at INTEGER);""", {
            "transcript_events": [(1, "S2", 0, ev(sess)), (2, "S2", 1, ev(self.msg("b1", "claude-sonnet-5-5", {"input": 7, "output": 8}))),
                                  (3, "S2", 2, b"not zstd"), (4, "S2", 3, ev(self.msg("b2", "x", {"input": 0, "output": 0})))],
            "auth_profile_store": [("k", SECRET, 0)]})
        st = openclaw.ingest(self.conn, self.cfg())
        self.assertEqual(st["malformed"], 1, st)
        rs = self.rows()
        self.assertEqual(list(rs), ["ocl:S2:b1"])
        self.assertEqual((rs["ocl:S2:b1"]["project"], rs["ocl:S2:b1"]["input"]), ("SampleApp", 7))
        self.assert_no_text()

    def test_sqlite_event_json_in_a_named_profile(self):
        # shaped like a real OpenClaw 2026.11 agent db (2026-11-29, ~/.openclaw-qs-test): plain event_json rows, a big
        # event only in event_zstd, no sessions/ dir
        db = self.tmp / "home" / ".openclaw-qs-test" / "agents" / "main" / "agent" / "openclaw-agent.sqlite"
        sess = {"type": "session", "version": 3, "id": "S3", "timestamp": "2026-11-13T08:00:00Z", "cwd": "/tmp/qs-agent-test/openclaw"}
        u = {"input": 2046, "output": 425, "cacheRead": 4, "cacheWrite": 0, "totalTokens": 2475, "cost": {"total": 0}}
        big = openclaw.zstd.compress(json.dumps({"type": "custom", "customType": "x", "data": SECRET}).encode()) if openclaw.zstd else b"z"
        ev = lambda seq, d, z=None: ("S3", seq, None if d is None else json.dumps(d), NOW, z)  # noqa: E731
        sqlite_db(db, """CREATE TABLE transcript_events (session_id TEXT NOT NULL, seq INTEGER NOT NULL, event_json TEXT,
                         created_at INTEGER NOT NULL, event_zstd BLOB);""", {
            "transcript_events": [ev(0, sess), ev(1, {"type": "message", "id": "u1", "message": {"role": "user", "content": SECRET}}),
                                  ev(2, None, big), ev(3, self.msg("a1", "qwen3:1.7b", u)), ("S3", 4, "{bad", NOW, None)]})
        c = self.cfg()
        self.assertTrue(openclaw.found(c))
        st = openclaw.ingest(self.conn, c)
        self.assertEqual(st["malformed"], 1, st)
        r = self.rows()["ocl:S3:a1"]
        self.assertEqual((r["model"], r["project"], r["input"], r["output"], r["cache_read"]), ("qwen3:1.7b", "openclaw", 2046, 425, 4))
        self.assert_no_text()
        with mock.patch.object(openclaw, "zstd", None):  # Python < 3.14: json rows still read, the zstd one noted
            st = openclaw.reader.new_stats()
            self.assertEqual(len(openclaw.read_db(db, "2026-09-01", st)), 1)
        self.assertEqual(st["zstd_skipped"], 1)

    def test_sqlite_without_zstd_is_noted_once(self):
        sqlite_db(self.agent_db(), "CREATE TABLE transcript_events (id INTEGER PRIMARY KEY, session_id TEXT, event_zstd BLOB);",
                  {"transcript_events": [(1, "S", b"x")]})
        sqlite_db(self.agent_db().parent.parent.parent / "other" / "agent" / "openclaw-agent.sqlite",
                  "CREATE TABLE memory_index_meta (key TEXT, value TEXT);", {})  # an older build: no transcripts, no note
        with mock.patch.object(openclaw, "zstd", None):
            st = openclaw.ingest(self.conn, self.cfg())
        self.assertEqual((st["rows"], st["notes"]), (0, ["openclaw: skipped 1 agent databases: their zstd transcripts need Python 3.14+"]))


class Cline(ReaderCase):
    def test_ui_messages(self):
        t = self.tmp / "home" / ".config" / "Cursor" / "User" / "globalStorage" / "saoudrizwan.claude-dev" / "tasks" / "T1"
        cline_task(t, [{"ts": NOW - 5, "type": "say", "say": "text", "text": SECRET},
                       api_req(NOW, tokensIn=10, tokensOut=500, cacheReads=9000, cacheWrites=700, cost=0.12),
                       api_req(NOW + 10, tokensIn=20, tokensOut=30),
                       api_req(NOW + 20),  # no tokens yet: still streaming
                       {"ts": NOW + 30, "type": "say", "say": "api_req_started", "text": "{oops"},  # malformed
                       {"ts": NOW + 40, "type": "say", "say": "deleted_api_reqs", "text": json.dumps({"tokensIn": 1, "tokensOut": 2})}],
                   [{"ts": NOW - 100, "model_id": "claude-sonnet-5-5", "model_provider_id": "anthropic", "mode": "act"},
                    {"ts": NOW + 5, "model_id": "gpt-5.5", "model_provider_id": "openai-native", "mode": "plan"}])
        cline_task(self.tmp / "home" / ".cline" / "data" / "tasks" / "T2", "[not json")
        c = self.cfg()
        self.assertTrue(cline.found(c))
        st = cline.ingest(self.conn, c)
        self.assertEqual((st["files"], st["rows"], st["malformed"]), (2, 3, 2), st)
        rs = self.rows()
        a = rs[f"cl:T1:{NOW}:1"]
        self.assertEqual((a["source"], a["model"], a["provider"], a["session"], a["project"], a["input"], a["output"], a["cache_read"],
                          a["cache_write_5m"]), ("cline", "claude-sonnet-5-5", "anthropic", "T1", "?", 10, 500, 9000, 700))
        self.assertEqual((rs[f"cl:T1:{NOW + 10}:2"]["model"], rs[f"cl:T1:{NOW + 10}:2"]["provider"]), ("gpt-5.5", "openai"))
        self.assertIn(f"cl:T1:{NOW + 40}:5", rs)
        self.assert_no_text()
        self.assertEqual(cline.ingest(self.conn, c)["skipped"], 1)  # the bad file is retried, the good one skipped

    def test_cli_sessions(self):
        # shaped like a real Cline CLI 3.0.76 session (2026-11-29), text replaced
        d = self.tmp / "home" / ".cline" / "data" / "sessions" / "S1"
        d.mkdir(parents=True)
        (d / "S1.json").write_text(json.dumps({"version": 1, "session_id": "S1", "source": "cli", "status": "completed",
                                               "provider": "openai-compatible", "model": "qwen3:1.7b", "cwd": "/tmp/qs-agent-test/cline",
                                               "prompt": SECRET, "metadata": {"title": SECRET}}))
        ai = lambda ts, i, o, cr: {"id": "x", "role": "assistant", "ts": ts, "content": [{"type": "text", "text": SECRET}],
                                   "modelInfo": {"id": "qwen3:1.7b", "provider": "openai-compatible"},
                                   "metrics": {"inputTokens": i, "outputTokens": o, "cacheReadTokens": cr, "cacheWriteTokens": 0}}
        (d / "S1.messages.json").write_text(json.dumps({"version": 1, "sessionId": "S1", "agent": "lead", "system_prompt": SECRET,
            "messages": [{"id": "u", "role": "user", "ts": NOW, "content": [{"type": "text", "text": SECRET}]},
                         ai(NOW + 1, 2991, 210, 4), ai(NOW + 2, 3143, 208, 2991), ai(NOW + 3, 0, 0, 0)]}))
        c = self.cfg()
        self.assertTrue(cline.found(c))
        st = cline.ingest(self.conn, c)
        self.assertEqual((st["files"], st["rows"]), (1, 2), st)
        rs = sorted(self.rows().values(), key=lambda r: r["ts"])
        self.assertEqual([(r["model"], r["project"], r["session"], r["input"], r["output"], r["cache_read"]) for r in rs],
                         [("qwen3:1.7b", "cline", "S1", 2987, 210, 4), ("qwen3:1.7b", "cline", "S1", 152, 208, 2991)])
        self.assert_no_text()

    def test_missing_is_quiet(self):
        st = cline.ingest(self.conn, self.cfg())
        self.assertEqual((st["files"], st["notes"]), (0, []))


if __name__ == "__main__":
    unittest.main()
