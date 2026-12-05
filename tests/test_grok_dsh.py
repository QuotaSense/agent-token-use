"""Grok (Grok Build updates.jsonl, grok-cli grok.db) and DeepSeek Harness readers: usage only, no text, dedup."""
import io
import json
import unittest
from pathlib import Path
from unittest import mock

from quotasense_readers import dsh, grok

from agent_fixtures import SECRET, ReaderCase, jsonl, sqlite_db


def turn(sid, ev, ts, usage):
    return {"jsonrpc": "2.0", "method": "session/update", "timestamp": ts,
            "params": {"sessionId": sid, "update": {"sessionUpdate": "turn_completed", "usage": usage}, "_meta": {"eventId": ev}}}


class Grok(ReaderCase):
    def test_build_sessions_and_cli_db(self):
        h = self.tmp / "grok"
        s = h / "sessions" / "-home-u-projects-DemoApp" / "sess-1"
        s.mkdir(parents=True)
        (s / "summary.json").write_text(json.dumps({"info": {"id": "sess-1", "cwd": "/home/u/projects/DemoApp"},
                                                    "current_model_id": "grok-build-0.1", "title": SECRET}))
        mu = {"inputTokens": 1000, "outputTokens": 50, "cachedReadTokens": 600, "cacheCreationTokens": 0, "reasoningTokens": 20,
              "totalTokens": 1050, "costUsdTicks": 123}
        jsonl(s / "updates.jsonl", [
            {"params": {"sessionId": "sess-1", "update": {"sessionUpdate": "agent_message_chunk", "content": {"text": SECRET}}}},
            turn("sess-1", "ev1", 1794560400, {**mu, "modelUsage": {"grok-4.5-build": mu}}),
            turn("sess-1", "ev1", 1794560400, {**mu, "modelUsage": {"grok-4.5-build": mu}}),  # replayed: one row
            turn("sess-1", "ev2", 1794560500, {"inputTokens": 10, "outputTokens": 5}),  # no modelUsage: summary's model
        ] + ['{"turn_completed" broken'], bad=False)
        sqlite_db(h / "grok.db", """
            CREATE TABLE sessions (id TEXT PRIMARY KEY, workspace_id TEXT, title TEXT, recap_text TEXT, model TEXT, cwd_at_start TEXT);
            CREATE TABLE usage_events (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, message_seq INTEGER, source TEXT,
              model TEXT, input_tokens INTEGER, output_tokens INTEGER, total_tokens INTEGER, cost_micros INTEGER, created_at TEXT);
            CREATE TABLE messages (id INTEGER, content TEXT);""", {
            "sessions": [("c1", "w", SECRET, SECRET, "grok-4.3", "/home/u/projects/SampleApp")],
            "usage_events": [(1, "c1", 1, "agent", "grok-4.3", 700, 70, 770, 5, "2026-11-10T03:00:00.000Z")],
            "messages": [(1, SECRET)]})
        c = self.cfg(grok=[str(h)])
        self.assertTrue(grok.found(c))
        st = grok.ingest(self.conn, c)
        self.assertEqual((st["rows"], st["malformed"]), (3, 1), st)
        rs = self.rows()
        a = rs["gk:sess-1:ev1:grok-4.5-build"]
        self.assertEqual((a["source"], a["provider"], a["project"], a["input"], a["output"], a["cache_read"], a["ts"]),
                         ("grok", "xai", "DemoApp", 400, 50, 600, "2026-11-13T09:00:00.000Z"))
        self.assertEqual(rs["gk:sess-1:ev2:grok-build-0.1"]["model"], "grok-build-0.1")
        b = rs["gc:1"]
        self.assertEqual((b["model"], b["project"], b["input"], b["output"], b["provider"]), ("grok-4.3", "SampleApp", 700, 70, "xai"))
        self.assert_no_text()
        st = grok.ingest(self.conn, c)
        self.assertEqual(st["skipped"], 2)


def ev(t, seq, data, ts=1794560400000):
    return {"type": t, "seq": seq, "time": ts + seq, "data": data}


class Dsh(ReaderCase):
    def log(self, home, sid, events, name="session.jsonl"):
        return jsonl(home / "sessions" / "DemoApp-key" / sid / name, events)

    def test_rows_fork_dedup_and_no_text(self):
        h = self.tmp / "dsh"
        usage = {"inputTokens": 300, "outputTokens": 40, "cacheReadTokens": 5000, "cacheWriteTokens": 0, "reasoningTokens": 60}
        msg = lambda mid, model="deepseek-v4-pro": {"message": {"id": mid, "role": "assistant", "source": {"model": model},
                                                               "content": [{"type": "text", "text": SECRET}]}, "usage": usage}
        parent = [{"type": "session", "id": "session-p1", "cwd": "/home/u/projects/DemoApp", "version": 4},
                  ev("request/header", 1, {"header": {"config": {"model": "deepseek-flash"}, "system": SECRET}}),
                  ev("user/message", 2, {"id": "u1", "source": {"kind": "prompt"}, "content": SECRET}),
                  ev("assistant/chunk", 3, {"chunk": {"type": "text-delta", "text": SECRET}}),
                  ev("assistant/message", 4, msg("m1")),
                  ev("assistant/attempt", 5, {"usage": dict(usage, outputTokens=0, reasoningTokens=0)}),
                  ev("assistant/message", 6, {"message": {"id": "m2", "source": {}}, "usage": usage})]
        self.log(h, "p1", parent)
        fork = [{"type": "session", "id": "f1", "cwd": "/home/u/projects/DemoApp", "parentSession": "session-p1"},
                ev("assistant/message", 4, msg("m1")),  # replayed from the parent: counted once
                ev("assistant/message", 9, msg("m3", "deepseek/deepseek-v4-pro"))]
        self.log(h, "f1", fork)
        self.log(h, "f1", fork[:1], name="session.v0-old.jsonl.bak")  # not a session log name: ignored
        c = self.cfg(dsh=[str(h)])
        self.assertTrue(dsh.found(c))
        st = dsh.ingest(self.conn, c)
        self.assertEqual((st["files"], st["malformed"]), (2, 2), st)
        rs = self.rows()
        self.assertEqual(sorted(rs), ["dsh:m1", "dsh:m2", "dsh:m3", "dsh:p1:5"])
        a = rs["dsh:m1"]
        self.assertEqual((a["source"], a["provider"], a["model"], a["project"], a["input"], a["output"], a["cache_read"]),
                         ("dsh", "deepseek", "deepseek-v4-pro", "DemoApp", 300, 100, 5000))
        self.assertEqual(rs["dsh:m2"]["model"], "deepseek-flash")  # from request/header
        self.assertEqual(rs["dsh:m3"]["model"], "deepseek-v4-pro")  # provider prefix dropped
        self.assert_no_text()
        self.assertEqual(dsh.ingest(self.conn, c)["skipped"], 2)

    def test_zstd_without_stdlib_support_is_noted(self):
        h = self.tmp / "dsh"
        (h / "sessions" / "k" / "s1").mkdir(parents=True)
        (h / "sessions" / "k" / "s1" / "session.v4.jsonl.zstd").write_bytes(b"\x28\xb5\x2f\xfd")
        with mock.patch.object(dsh, "zstd", None):
            st = dsh.ingest(self.conn, self.cfg(dsh=[str(h)]))
        self.assertEqual(st["files"], 0)
        self.assertIn("Python 3.14", st["notes"][0])

    @unittest.skipIf(dsh.zstd is None, "compression.zstd needs Python 3.14+")
    def test_zstd_frames(self):
        h = self.tmp / "dsh"
        lines = [json.dumps(x) + "\n" for x in (
            {"type": "session", "id": "z1", "cwd": "/home/u/projects/SampleApp"},
            ev("assistant/message", 1, {"message": {"id": "zm1", "source": {"model": "deepseek-flash"}},
                                        "usage": {"inputTokens": 7, "outputTokens": 3}}),
            ev("assistant/message", 2, {"message": {"id": "zm2", "source": {"model": "deepseek-flash"}},
                                        "usage": {"inputTokens": 1, "outputTokens": 1}}))]
        blob = b"".join(dsh.zstd.compress(x.encode()) for x in lines) + dsh.zstd.compress(b'{"type":')[:-6]  # torn tail
        p = h / "sessions" / "SampleApp-key" / "z1" / "session.v4.jsonl.zstd"
        p.parent.mkdir(parents=True)
        p.write_bytes(blob)
        st = dsh.ingest(self.conn, self.cfg(dsh=[str(h)]))
        self.assertEqual(st["rows"], 2, st)
        self.assertEqual(self.rows()["dsh:zm1"]["project"], "SampleApp")


class Endpoint(ReaderCase):
    """Provider = who bills the request: endpoint host first, then the route key, then the model name."""

    def test_endpoint_provider(self):
        from quotasense_readers import hermes
        cases = {"https://openrouter.ai/api/v1": "openrouter", "https://api.deepseek.com": "deepseek",
                 "https://api.x.ai/v1": "xai", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1": "qwen",
                 "https://llm.corp-gw.io/v1": "corp-gw.io", "https://api.foo.co.uk/v1": "foo.co.uk",
                 "https://gw.bar.com.au": "bar.com.au", "https://bar.io.uk": "io.uk", "http://127.0.0.1:8000/v1": "ollama",
                 "http://localhost:20128/v1": "omniroute", "https://8.8.8.8/v1": "unknown", "": "", "not a url": ""}
        self.assertEqual({u: hermes.endpoint_provider(u) for u in cases}, cases)

    def test_dsh_route_and_config_base_url(self):
        h = self.tmp / "dsh"
        (h / "profiles" / "web").mkdir(parents=True)
        (h / ".credentials.yaml").write_text(f"my-gateway: sk-{SECRET}\n")
        (h / "profiles" / "web" / "cordis.patch.yml").write_text(f"""# profile patch
- id: llm-deepseek
  name: '@deepseek-ai/dsh-llm-deepseek-api-key'
  config:
    apiKeyEnv: DEEPSEEK_API_KEY
- id: llm-pi-ai
  config:
    providers:
      my-gateway:
        apiKeyEnv: GATEWAY_API_KEY
        api: openai-completions
        headers:
          Authorization: Bearer {SECRET}
          baseURL: https://header-not-endpoint.example
        baseURL: "https://openrouter.ai/api/v1"  # relay
        models:
          - id: deepseek-v4-pro
      corp:
        baseURL: https://llm.corp-gw.io/v1
""")
        (h / "profiles" / "work" / "cordis.patch.yml").parent.mkdir()
        (h / "profiles" / "work" / "cordis.patch.yml").write_text("- id: llm-pi-ai\n  config:\n    providers:\n"
                                                                 "      corp:\n        baseURL: https://other.example\n")
        msg = lambda mid, route, model="deepseek-v4-pro": {
            "message": {"id": mid, "source": {"kind": "model", "provider": route, "model": model}},
            "usage": {"inputTokens": 10, "outputTokens": 1}}
        jsonl(h / "sessions" / "k" / "s1" / "session.v4.jsonl", [
            {"type": "session", "id": "s1", "cwd": "/home/u/projects/DemoApp"},
            ev("request/header", 1, {"header": {"config": {"provider": "corp", "model": "glm-5"}}}),
            ev("assistant/message", 2, msg("g", "my-gateway")),  # DeepSeek model via OpenRouter: openrouter
            ev("assistant/message", 3, msg("o", "deepseek-official", "deepseek-flash")),
            ev("assistant/message", 4, msg("r", "openrouter")),  # pi-ai catalog route, no baseURL override
            ev("assistant/message", 5, msg("z", "zai", "glm-5")),
            ev("assistant/message", 6, {"message": {"id": "c", "source": {}}, "usage": {"inputTokens": 1}}),  # header route
            ev("assistant/message", 7, msg("n", "", "grok-4.5")),  # empty route: the header route, not the model
        ], bad=False)
        opened, real_open, real_io = [], open, io.open

        def spy(real):
            return lambda f, *a, **k: (opened.append(str(f)), real(f, *a, **k))[1]
        c = self.cfg(dsh=[str(h)])
        with mock.patch("builtins.open", spy(real_open)), mock.patch("io.open", spy(real_io)):
            urls = dsh.endpoints(c)
            dsh.ingest(self.conn, c)
        self.assertEqual(urls, {"my-gateway": "https://openrouter.ai/api/v1", "corp": "https://llm.corp-gw.io/v1"})
        self.assertFalse([f for f in opened if "credentials" in f], opened)
        self.assertTrue({Path(f).name for f in opened} <= {"cordis.patch.yml", "session.v4.jsonl"}, opened)
        self.assertEqual({k: r["provider"] for k, r in self.rows().items()},
                         {"dsh:g": "openrouter", "dsh:o": "deepseek", "dsh:r": "openrouter", "dsh:z": "z-ai",
                          "dsh:c": "corp-gw.io", "dsh:n": "corp-gw.io"})
        self.assert_no_text()

    def test_qwen_session_model_and_auth_type(self):
        from quotasense_readers import qwen
        rec = lambda uid, model: {"uuid": uid, "sessionId": "s", "timestamp": "2026-11-10T08:00:0%sZ" % uid[-1],
                                  "type": "assistant", "model": model, "usageMetadata": {"promptTokenCount": 5}}
        jsonl(self.tmp / "q" / "p" / "chats" / "s.jsonl", [
            {"type": "system", "subtype": "session_model",
             "systemPayload": {"modelId": "deepseek/deepseek-v4-pro", "authType": "openai", "baseUrl": "https://openrouter.ai/api/v1"}},
            rec("a1", "deepseek/deepseek-v4-pro"),
            {"type": "user", "executionContext": {"modelId": "coder-model", "authType": "qwen-oauth"}},
            rec("a2", "coder-model"),
            {"type": "user", "executionContext": {"modelId": "gpt-5.5", "authType": "openai"}},
            rec("a3", "gpt-5.5"),  # openai authType, no recorded endpoint: model name
        ], bad=False)
        qwen.ingest(self.conn, self.cfg(**{"qwen-code": [str(self.tmp / "q")]}))
        self.assertEqual({k: r["provider"] for k, r in self.rows().items()},
                         {"qw:s:a1": "openrouter", "qw:s:a2": "qwen", "qw:s:a3": "openai"})


if __name__ == "__main__":
    unittest.main()
