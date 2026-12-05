"""Aider (analytics log) and Amp (thread files) readers: usage only, no text, unchanged files skipped."""
import json
import time
import unittest
from unittest import mock

from quotasense_readers import aider, amp

from agent_fixtures import SECRET, ReaderCase, jsonl


class Aider(ReaderCase):
    def ev(self, t, model, p, c, name="message_send"):
        return {"event": name, "properties": {"main_model": model, "weak_model": model, "edit_format": "diff",
                                              "prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c, "cost": 0.1},
                "user_id": SECRET, "time": t}

    def test_rows(self):
        log = jsonl(self.tmp / "aider.jsonl", [
            {"event": "launched", "properties": {}, "user_id": SECRET, "time": 1794560000},
            self.ev(1794560400, "deepseek/deepseek-chat", 9000, 300),
            self.ev(1794560460, "openrouter/REDACTED", 100, 10),
            self.ev(1794560520, "claude-sonnet-5-5", 50, 5),
            self.ev(1794560520, "None", 10, 1),
            self.ev(1760000000, "gpt-5.5", 10, 1),  # before history_start
        ])
        c = self.cfg(aider=[str(log)])
        self.assertTrue(aider.found(c))
        st = aider.ingest(self.conn, c)
        self.assertEqual((st["rows"], st["malformed"]), (4, 1), st)
        rs = sorted(self.rows().values(), key=lambda r: r["id"])
        self.assertEqual([(r["model"], r["provider"], r["input"], r["output"], r["project"]) for r in rs],
                         [("deepseek/deepseek-chat", "deepseek", 9000, 300, "?"), ("openrouter/REDACTED", "openrouter", 100, 10, "?"),
                          ("claude-sonnet-5-5", "anthropic", 50, 5, "?"), (None, "unknown", 10, 1, "?")])
        self.assert_no_text()
        self.assertEqual(aider.ingest(self.conn, c)["skipped"], 1)

    @unittest.skipUnless(hasattr(time, "tzset"), "needs time.tzset (Unix) to pin the local time zone")
    def test_chat_history(self):
        # shaped like a real Aider 0.86.2 project history (2026-11-29), text replaced
        proj = self.tmp / "DemoApp"
        proj.mkdir()
        (proj / ".aider.chat.history.md").write_text("\n".join([
            "", "# aider chat started at 2026-11-13 19:00:00", "", f"> {SECRET}", "> Aider v0.86.2  ",
            "> Model: ollama_chat/qwen3:1.7b with whole edit format  ", "> Git repo: .git with 0 files  ", "",
            f"#### {SECRET}  ", "", SECRET, "", "> Tokens: 603 sent, 202 received.  ", "",
            "# aider chat started at 2026-11-13 19:05:00", "", "> Model: claude-sonnet-5-5 with diff edit format  ",
            f"#### {SECRET}  ", "> Tokens: 12k sent, 1.5k cache write, 3.4k cache hit, 1.2k received. Cost: $0.05 message.  ",
            "> Tokens: garbled", "", "# aider chat started at 2025-01-01 00:00:00", "> Tokens: 9 sent, 9 received.  ", ""]))
        (proj / ".aider.input.history").write_text(SECRET)
        c = self.cfg(aider=[str(proj)])
        self.assertTrue(aider.found(c))
        with mock.patch.dict("os.environ", {"TZ": "UTC"}):
            time.tzset()
            self.addCleanup(time.tzset)
            st = aider.ingest(self.conn, c)
        self.assertEqual((st["rows"], st["malformed"]), (2, 1), st)
        rs = sorted(self.rows().values(), key=lambda r: r["ts"])
        self.assertEqual([(r["model"], r["provider"], r["project"], r["ts"], r["input"], r["output"], r["cache_read"],
                           r["cache_write_5m"]) for r in rs],
                         [("ollama_chat/qwen3:1.7b", "ollama", "DemoApp", "2026-11-13T19:00:00.000Z", 603, 202, 0, 0),
                          ("claude-sonnet-5-5", "anthropic", "DemoApp", "2026-11-13T19:05:00.000Z", 7100, 1200, 3400, 1500)])
        self.assert_no_text()

    def test_no_log_is_quiet(self):
        st = aider.ingest(self.conn, self.cfg())  # default ~/.aider/analytics.jsonl under the temp HOME
        self.assertEqual((st["files"], st["notes"]), (0, []))


class Amp(ReaderCase):
    def thread(self, d, tid, body):
        p = d / "threads" / f"{tid}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"id": tid, "title": SECRET, "created": 1794560000000, **body}))
        return p

    def test_ledger_and_message_threads(self):
        d = self.tmp / "amp"
        self.thread(d, "T-led", {"messages": [
            {"role": "user", "messageId": 0, "content": [{"type": "text", "text": SECRET}]},
            {"role": "assistant", "messageId": 1, "content": [{"type": "text", "text": SECRET}],
             "usage": {"model": "claude-opus-5-5", "inputTokens": 10, "outputTokens": 99, "cacheCreationInputTokens": 700,
                       "cacheReadInputTokens": 9000, "timestamp": "2026-11-10T01:00:00Z"}}],
            "usageLedger": {"events": [{"id": "e1", "timestamp": "2026-11-10T01:00:00.000Z", "model": "claude-opus-5-5",
                                        "tokens": {"input": 10, "output": 100}, "toMessageId": 1, "credits": 3}]}})
        self.thread(d, "T-msg", {"messages": [
            {"role": "assistant", "messageId": 4, "usage": {"model": "gpt-5.5", "inputTokens": 5, "outputTokens": 42,
                                                            "cacheReadInputTokens": 100, "timestamp": "2026-11-10T02:00:00Z"}}]})
        (d / "threads" / "T-bad.json").write_text("{")
        c = self.cfg(amp=[str(d)])
        st = amp.ingest(self.conn, c)
        self.assertEqual((st["files"], st["rows"], st["malformed"]), (3, 2, 1), st)
        rs = self.rows()
        a = rs["amp:T-led:e1"]
        self.assertEqual((a["source"], a["provider"], a["model"], a["session"], a["input"], a["output"], a["cache_read"],
                          a["cache_write_5m"]), ("amp", "amp", "claude-opus-5-5", "T-led", 10, 100, 9000, 700))
        self.assertEqual((rs["amp:T-msg:m4"]["output"], rs["amp:T-msg:m4"]["cache_read"]), (42, 100))
        self.assert_no_text()
        self.assertEqual(amp.ingest(self.conn, c)["skipped"], 3)


if __name__ == "__main__":
    unittest.main()
