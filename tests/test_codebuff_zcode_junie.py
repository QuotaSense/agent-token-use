"""Codebuff, ZCode and Junie readers (all UNTESTED against real installs: none is installed here; every fixture is
synthetic, written from ccusage's documented format). Usage only, no text stored, malformed input skipped, dedup."""
import json
import unittest

from quotasense_readers import codebuff, junie, zcode

from agent_fixtures import SECRET, ReaderCase, jsonl, sqlite_db

MS = 1794560400000  # 2026-11-13T09:00:00Z


class Codebuff(ReaderCase):
    def chat(self, project, chat_id, msgs, channel="manicode"):
        d = self.tmp / "cb" / channel / "projects" / project / "chats" / chat_id
        d.mkdir(parents=True)
        f = d / "chat-messages.json"
        f.write_text(msgs if isinstance(msgs, str) else json.dumps(msgs))
        return f

    def test_rows(self):
        ai = lambda i, **kw: {"id": i, "variant": "ai", "content": SECRET, "timestamp": "2026-11-13T09:00:00Z", **kw}  # noqa: E731
        self.chat("DemoApp", "2026-11-13T08-59-00.000Z", [
            {"id": "u1", "variant": "user", "content": SECRET},
            ai("a1", credits=5, metadata={"model": "claude-sonnet-5-5", "usage": {"inputTokens": 100, "outputTokens": 50,
                                                                                 "cacheReadInputTokens": 3000, "cacheCreationInputTokens": 40}}),
            ai("a1", credits=5, metadata={"model": "claude-sonnet-5-5", "usage": {"inputTokens": 100, "outputTokens": 50,
                                                                                 "cacheReadInputTokens": 3000, "cacheCreationInputTokens": 40}}),  # same id: one row
            ai("a2", metadata={"codebuff": {"usage": {"prompt_tokens": 70, "completion_tokens": 7,
                                                      "prompt_tokens_details": {"cached_tokens": 20}}}, "model": "gpt-5.5"}),
            ai("a3", timestamp=None, metadata={"runState": {"sessionState": {"mainAgentState": {"messageHistory": [
                {"role": "assistant", "providerOptions": {"codebuff": {"model": "gemini-3.1-pro", "usage": {"inputTokens": 9, "outputTokens": 3}}}},
                {"role": "user", "content": SECRET}]}}}}),  # dated by the chat folder
            ai("a4", metadata={"model": "claude-sonnet-5-5"}, credits=3),  # credits only: no row
            {"id": "a5", "role": "assistant", "createdAt": MS, "metadata": {"usage": {"inputTokens": 1, "outputTokens": 2}}},
            "not a message",
        ])
        self.chat("Broken", "c2", "{not json")
        c = self.cfg(codebuff=[str(self.tmp / "cb" / "manicode")])
        self.assertTrue(codebuff.found(c))
        st = codebuff.ingest(self.conn, c)
        self.assertEqual((st["files"], st["malformed"]), (2, 1), st)
        rs = self.rows()
        s = "manicode/DemoApp/2026-11-13T08-59-00.000Z"
        self.assertEqual(sorted(rs), sorted(f"cb:{s}:{k}" for k in ("a1", "a2", "a3", "a5")))
        a = rs[f"cb:{s}:a1"]
        self.assertEqual((a["source"], a["provider"], a["model"], a["project"], a["session"], a["input"], a["output"],
                          a["cache_read"], a["cache_write_5m"]), ("codebuff", "codebuff", "claude-sonnet-5-5", "DemoApp", s, 100, 50, 3000, 40))
        self.assertEqual((rs[f"cb:{s}:a2"]["input"], rs[f"cb:{s}:a2"]["cache_read"]), (70, 20))
        self.assertEqual((rs[f"cb:{s}:a3"]["model"], rs[f"cb:{s}:a3"]["ts"]), ("gemini-3.1-pro", "2026-11-13T08:59:00.000Z"))
        self.assertEqual(rs[f"cb:{s}:a5"]["ts"], "2026-11-13T09:00:00.000Z")
        self.assert_no_text()
        self.assertEqual(codebuff.ingest(self.conn, c)["skipped"], 2)

    def test_default_channels_and_env_root(self):
        home = self.tmp / "home" / ".config"
        (home / "manicode-dev" / "projects").mkdir(parents=True)
        self.assertTrue(codebuff.found(self.cfg()))
        self.assertFalse(codebuff.found(self.cfg(codebuff=[str(self.tmp / "nope")])))
        self.assertEqual([str(r) for r in codebuff.roots(self.cfg())], [str(home / c / "projects") for c in codebuff.CHANNELS])


def zc_db(path, models, sessions, extra=True):
    cols = "id TEXT, session_id TEXT, started_at INTEGER, model_id TEXT, status TEXT, input_tokens INTEGER, output_tokens INTEGER"
    if extra:
        cols += ", provider_id TEXT, cache_creation_input_tokens INTEGER, cache_read_input_tokens INTEGER, computed_total_tokens INTEGER, content TEXT"
    return sqlite_db(path, f"CREATE TABLE model_usage ({cols}); CREATE TABLE session (id TEXT, directory TEXT, title TEXT);",
                     {"model_usage": models, "session": sessions})


class ZCode(ReaderCase):
    def test_rows(self):
        p = self.tmp / "zc" / "cli" / "db" / "db.sqlite"
        zc_db(p, [("u1", "s1", MS, "GLM-5.3", "completed", 100, 10, "builtin:zai-coding-plan", 15, 25, 110, SECRET),
                  ("u2", "s1", MS + 1, "GLM-5.3", "running", 100, 10, "builtin:zai-coding-plan", 0, 0, 110, SECRET),  # not completed
                  ("u3", "s2", MS + 2, "deepseek-v4-flash", "completed", 50, 5, "847d13c9-0568-4f2f-818e-8bd498e5d920", 0, 0, 55, SECRET),
                  ("u4", "s2", MS + 3, "glm-5", "completed", 7, 1, None, 99, 99, 8, SECRET),  # cache > input: bounded
                  ("u5", "s2", MS + 4, "glm-5", "completed", 0, 0, None, 0, 0, 0, SECRET),  # no tokens
                  ("u6", "s2", 0, "glm-5", "completed", 9, 9, None, 0, 0, 0, SECRET),  # no start time
                  ("u7", "s3", MS + 5, "gpt-5.5", "completed", 4, 2, "openai", 0, 0, 0, SECRET)],  # no session row: no project
               [("s1", "/home/u/projects/SampleApp", SECRET), ("s2", "/home/u/projects/DemoApp", SECRET)])
        c = self.cfg(zcode=[str(self.tmp / "zc")])
        self.assertTrue(zcode.found(c))
        st = zcode.ingest(self.conn, c)
        self.assertEqual((st["files"], st["parsed"], st["rows"]), (1, 1, 4), st)
        rs = self.rows()
        self.assertEqual(sorted(rs), ["zc:u1", "zc:u3", "zc:u4", "zc:u7"])
        a = rs["zc:u1"]
        self.assertEqual((a["source"], a["provider"], a["model"], a["project"], a["session"], a["input"], a["output"], a["cache_read"],
                          a["cache_write_5m"], a["ts"]), ("zcode", "z-ai", "GLM-5.3", "SampleApp", "s1", 60, 10, 25, 15, "2026-11-13T09:00:00.000Z"))
        self.assertEqual(rs["zc:u3"]["provider"], "deepseek")  # custom provider: the model's maker
        self.assertEqual((rs["zc:u4"]["provider"], rs["zc:u4"]["input"], rs["zc:u4"]["cache_read"], rs["zc:u4"]["cache_write_5m"]), ("z-ai", 0, 7, 0))
        self.assertEqual((rs["zc:u7"]["provider"], rs["zc:u7"]["project"]), ("openai", "?"))
        self.assert_no_text()
        self.assertEqual(zcode.ingest(self.conn, c)["skipped"], 1)

    def test_older_schema_and_foreign_db(self):
        zc_db(self.tmp / "zc" / "cli" / "db" / "db.sqlite", [("u1", "s1", MS, "glm-4.7", "completed", 10, 2)], [("s1", "/w/Proj", "t")], extra=False)
        sqlite_db(self.tmp / "other" / "cli" / "db" / "db.sqlite", "CREATE TABLE model_usage (id TEXT); CREATE TABLE session (id TEXT);", {})
        st = zcode.ingest(self.conn, self.cfg(zcode=[str(self.tmp / "zc"), str(self.tmp / "other"), str(self.tmp / "none")]))
        self.assertEqual(st["rows"], 1, st)
        self.assertEqual(self.rows()["zc:u1"]["provider"], "z-ai")

    def test_provider(self):
        self.assertEqual([zcode.provider(p, m) for p, m in (("account:zai-start-plan", "x"), ("Z.AI", "x"), (None, "glm-5.3"),
                                                            ("uuid-1", "kimi-k2.6"), ("uuid-1", "mystery"))],
                         ["z-ai", "z-ai", "z-ai", "moonshotai", "unknown"])


class Junie(ReaderCase):
    def ev(self, ts, usage, kind="LlmResponseMetadataEvent"):
        d = {"kind": "SessionA2uxEvent", "event": {"state": "IN_PROGRESS", "agentEvent": {"kind": kind, "modelUsage": usage}}, "taskId": SECRET}
        if ts is not None:
            d["timestampMs"] = ts
        return d

    def test_rows(self):
        h = self.tmp / "junie"
        jsonl(h / "sessions" / "index.jsonl", [
            {"sessionId": "session-a", "createdAt": MS - 5000, "projectDir": "/work/web-app", "taskName": SECRET},
            {"sessionId": "session-a", "createdAt": MS - 4000, "projectDir": "/work/web-app2", "taskName": SECRET},  # later line wins
            {"sessionId": "session-old", "createdAt": MS - 1000, "projectDir": "/work/cli-tool"}])
        two = [{"model": "gpt-4.1-2025-04-14", "cost": 0.00225, "inputTokens": 1121, "cacheInputTokens": 0, "cacheCreateTokens": 0, "outputTokens": 1},
               {"model": "claude-sonnet-4-20250514", "cost": 0.0032, "inputTokens": 800, "cacheInputTokens": 100, "cacheCreateTokens": 50, "outputTokens": 42}]
        jsonl(h / "sessions" / "session-a" / "events.jsonl", [
            {"kind": "UserPromptEvent", "prompt": SECRET, "timestampMs": MS},
            self.ev(MS, two),
            self.ev(MS + 1, two[:1], kind="AgentStateUpdatedEvent"),  # not a usage event
            self.ev(MS + 2, [{"model": "gpt-4.1", "inputTokens": 0, "outputTokens": 0}, {"inputTokens": 5}, "x"]),  # no tokens, no model, junk
            self.ev(MS + 3, [{"model": "gpt-5.5", "inputTokens": "12", "outputTokens": 3}]),  # a string count is not a count
            self.ev(MS - 10 ** 12, two[:1]),  # before history_start
            '{"kind":"SessionA2uxEvent","event":{"agentEvent":{"kind":"LlmResponseMetadataEvent","modelUsage":[',  # torn line
        ])
        jsonl(h / "sessions" / "session-old" / "events.jsonl", [self.ev(None, two[:1]), self.ev(MS + 9, two[1:])])  # first has no timestampMs
        jsonl(h / "sessions" / "session-lost" / "events.jsonl", [self.ev(None, two[:1])])  # no timestampMs, no index entry: skipped
        c = self.cfg(junie=[str(h)])
        self.assertTrue(junie.found(c))
        st = junie.ingest(self.conn, c)
        self.assertEqual((st["files"], st["malformed"]), (3, 1), st)
        rs = self.rows()
        self.assertEqual(sorted(rs), ["jn:session-a:1:0", "jn:session-a:1:1", "jn:session-a:4:0",
                                      "jn:session-old:0:0", "jn:session-old:1:0"])
        a, b = rs["jn:session-a:1:0"], rs["jn:session-a:1:1"]
        self.assertEqual((a["source"], a["provider"], a["model"], a["project"], a["session"], a["input"], a["output"], a["ts"]),
                         ("junie", "jetbrains", "gpt-4.1-2025-04-14", "web-app2", "session-a", 1121, 1, "2026-11-13T09:00:00.000Z"))
        self.assertEqual((b["input"], b["output"], b["cache_read"], b["cache_write_5m"]), (800, 42, 100, 50))
        self.assertEqual((rs["jn:session-a:4:0"]["input"], rs["jn:session-a:4:0"]["output"]), (0, 3))
        self.assertEqual((rs["jn:session-old:0:0"]["ts"], rs["jn:session-old:0:0"]["project"]), ("2026-11-13T08:59:59.000Z", "cli-tool"))
        self.assert_no_text()
        self.assertEqual(junie.ingest(self.conn, c)["skipped"], 3)

    def test_default_home_and_no_index(self):
        d = self.tmp / "home" / ".junie" / "sessions" / "session-x"
        jsonl(d / "events.jsonl", [self.ev(MS, [{"model": "gpt-5.5", "inputTokens": 9, "outputTokens": 1}])], bad=False)
        c = self.cfg()
        self.assertTrue(junie.found(c))
        junie.ingest(self.conn, c)
        self.assertEqual({k: r["project"] for k, r in self.rows().items()}, {"jn:session-x:0:0": "?"})
        self.assertFalse(junie.found(self.cfg(junie=[str(self.tmp / "none")])))


if __name__ == "__main__":
    unittest.main()
