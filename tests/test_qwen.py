"""Qwen Code reader: one row per model reply, cache net of input, no text stored, unchanged files skipped."""
import unittest

from quotasense_readers import qwen

from agent_fixtures import SECRET, ReaderCase, jsonl


class Qwen(ReaderCase):
    def rec(self, uuid, ts, usage, model="qwen3-coder-plus"):
        return {"uuid": uuid, "parentUuid": None, "sessionId": "s-qw", "timestamp": ts, "type": "assistant",
                "cwd": "/home/u/projects/SampleApp", "model": model, "usageMetadata": usage,
                "message": {"role": "model", "parts": [{"text": SECRET}]}}

    def test_rows_dedup_and_no_text(self):
        root = self.tmp / "qtmp"
        u = {"promptTokenCount": 900, "candidatesTokenCount": 100, "cachedContentTokenCount": 400, "thoughtsTokenCount": 20}
        jsonl(root / "p1" / "chats" / "s-qw.jsonl", [
            {"uuid": "u0", "sessionId": "s-qw", "timestamp": "2026-11-10T08:00:00Z", "type": "user",
             "message": {"role": "user", "parts": [{"text": SECRET}]}},
            self.rec("a1", "2026-11-10T08:00:03Z", u),
            self.rec("a1", "2026-11-10T08:00:03Z", u),  # duplicate line: one row
            self.rec("a2", "2026-11-10T08:01:00Z", u, model="gpt-5.5"),
        ])
        c = self.cfg(**{"qwen-code": [str(root)]})
        st = qwen.ingest(self.conn, c)
        self.assertEqual((st["rows"], st["malformed"]), (2, 1), st)
        rs = self.rows()
        a = rs["qw:s-qw:a1"]
        self.assertEqual((a["source"], a["provider"], a["project"], a["input"], a["output"], a["cache_read"]),
                         ("qwen-code", "qwen", "SampleApp", 500, 100, 400))  # no total: thinking is inside candidates
        self.assertEqual(rs["qw:s-qw:a2"]["provider"], "openai")
        self.assert_no_text()
        self.assertEqual(qwen.ingest(self.conn, c)["skipped"], 1)

    def test_projects_dir_default(self):
        # Qwen Code 0.29 writes ~/.qwen/projects/<project>/chats/<session>.jsonl (seen 2026-11-29)
        f = self.tmp / "home" / ".qwen" / "projects" / "-tmp-qs-agent-test-qwen" / "chats" / "s-qw.jsonl"
        r = self.rec("a1", "2026-11-29T04:32:47.560Z", {"promptTokenCount": 2050, "candidatesTokenCount": 36,
                                                        "thoughtsTokenCount": 0, "totalTokenCount": 2086,
                                                        "cachedContentTokenCount": 4}, model="qwen3:1.7b")
        jsonl(f, [{**r, "provenance": "assistant_stream", "version": "0.29.0", "contextWindowSize": 262144}], bad=False)
        c = self.cfg()
        self.assertTrue(qwen.found(c))
        st = qwen.ingest(self.conn, c)
        self.assertEqual(st["rows"], 1, st)
        a = self.rows()["qw:s-qw:a1"]
        self.assertEqual((a["model"], a["input"], a["output"], a["cache_read"]), ("qwen3:1.7b", 2046, 36, 4))
        self.assert_no_text()

    def test_thinking_counted_once_under_both_conventions(self):
        f = self.tmp / "q" / "p" / "chats" / "s-qw.jsonl"
        jsonl(f, [  # OpenAI-compatible: thoughts inside candidates; Gemini: thoughts outside; cached never above prompt
            self.rec("o1", "2026-11-30T08:00:00Z", {"promptTokenCount": 1000, "candidatesTokenCount": 200, "thoughtsTokenCount": 50,
                                                    "cachedContentTokenCount": 400, "totalTokenCount": 1200}),
            self.rec("g1", "2026-11-30T08:01:00Z", {"promptTokenCount": 1000, "candidatesTokenCount": 150, "thoughtsTokenCount": 50,
                                                    "totalTokenCount": 1200}),
            self.rec("c1", "2026-11-30T08:02:00Z", {"promptTokenCount": 100, "candidatesTokenCount": 5, "cachedContentTokenCount": 900})],
            bad=False)
        qwen.ingest(self.conn, self.cfg(**{"qwen-code": [str(self.tmp / "q")]}))
        rs = self.rows()
        got = lambda k: (rs[k]["input"], rs[k]["output"], rs[k]["cache_read"])
        self.assertEqual(got("qw:s-qw:o1"), (600, 200, 400))  # 1200 total tokens, as the record says
        self.assertEqual(got("qw:s-qw:g1"), (1000, 200, 0))
        self.assertEqual(got("qw:s-qw:c1"), (0, 5, 100))

    def test_provider(self):
        self.assertEqual([qwen.provider(m) for m in ("coder-model", "qwen3.6-plus", "claude-sonnet-5", "llama-x")],
                         ["qwen", "qwen", "anthropic", "unknown"])


if __name__ == "__main__":
    unittest.main()
