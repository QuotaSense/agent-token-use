"""oh-my-pi reader: one row per assistant message, provider normalised, no text stored, unchanged files skipped."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from quotasense_readers import config, omp, store

import helpers

FIX = Path(__file__).parent / "fixtures" / "omp"


class OmpIngest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.logs = self.tmp / "sessions"
        shutil.copytree(FIX, self.logs)
        none = str(self.tmp / "none")
        self.cfg = helpers.load_config(self.tmp, host="host-b", history_start="2026-09-01",
                                       sources={"claude": [none], "codex": [none], "hermes": [none], "omp": [str(self.logs)]})
        self.conn = store.connect(str(self.tmp / "t.db"))
        self.addCleanup(self.conn.close)

    def test_rows_fields_and_no_text(self):
        st = omp.ingest(self.conn, self.cfg)
        self.assertEqual((st["rows"], st["malformed"]), (3, 1), st)
        cols = store.USAGE_COLUMNS
        rs = {r[0]: dict(zip(cols, r)) for r in self.conn.execute(f"SELECT {','.join(cols)} FROM usage")}
        a = rs["omp:sess-omp-1:m2"]
        self.assertEqual((a["source"], a["provider"], a["model"], a["project"], a["session"], a["host"], a["ts"]),
                         ("omp", "ollama-cloud", "glm-5.1:cloud", "DemoApp", "sess-omp-1", config.host(self.cfg), "2026-11-07T10:00:09.000Z"))
        self.assertEqual((a["input"], a["output"], a["cache_read"], a["cache_write_5m"], a["requests"]), (1200, 300, 800, 50, 1))
        self.assertEqual(rs["omp:sess-omp-1:m4"]["provider"], "ollama")
        self.assertEqual(rs["omp:sess-omp-1:m5"]["provider"], "openrouter")
        self.assertNotIn("SECRET", "\n".join(self.conn.iterdump()))
        self.assertEqual(omp.ingest(self.conn, self.cfg)["skipped"], 1)

    def test_model_usage_entries_and_leading_title_line_count(self):
        f = self.logs / "--home-u-proj-DemoApp--" / "2026-11-20T10-00-00-000Z_0b5e7c1e-9999-4222-8333-944445555666.jsonl"
        lines = [{"type": "title", "title": "SECRET", "pad": "  "},  # omp writes a fixed-width title slot before the header
                 {"type": "session", "id": "sess-omp-2", "cwd": "/home/u/proj/DemoApp"},
                 {"type": "model_usage", "id": "mu1", "timestamp": "2026-11-20T10:00:05.000Z", "purpose": "recap",
                  "provider": "ollama", "model": "glm-5.3-flash:cloud",
                  "usage": {"input": 100, "output": 20, "cacheRead": 300, "cacheWrite": 0, "totalTokens": 420, "cost": {}}}]
        f.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
        omp.ingest(self.conn, self.cfg)
        r = self.conn.execute("SELECT session, project, input, output, cache_read, provider FROM usage WHERE id='omp:sess-omp-2:mu1'").fetchone()
        self.assertEqual(r, ("sess-omp-2", "DemoApp", 100, 20, 300, "ollama-cloud"))

    def test_provider_names(self):
        self.assertEqual(omp.provider("Anthropic", "claude-sonnet-5"), "anthropic")
        self.assertEqual(omp.provider("zai", "glm-5.2"), "z-ai")
        self.assertEqual(omp.provider("", "gpt-6-sol"), "openai")
        self.assertEqual(omp.provider("groq", "llama-x"), "groq")

    def test_missing_dir_is_quiet(self):
        cfg = helpers.load_config(self.tmp, history_start="2026-09-01", sources={"omp": [str(self.tmp / "nope")]})
        st = omp.ingest(self.conn, cfg)
        self.assertEqual((st["files"], st["notes"]), (0, []))


if __name__ == "__main__":
    unittest.main()
