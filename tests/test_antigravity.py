import io
import json
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from quotasense_readers import antigravity, config, store

from helpers import no_logs_config

FIX = Path(__file__).parent / "fixtures" / "antigravity" / "statusline-payloads.jsonl"
PAYLOADS = [json.loads(x) for x in FIX.read_text().splitlines()]
CONV = json.loads((FIX.parent / "conversation.json").read_text())
SCHEMA = (  # agy 1.5.20's tables, as created on a real install
    "CREATE TABLE `trajectory_meta` (`trajectory_id` text,`cascade_id` text,`trajectory_type` integer,`source` integer,PRIMARY KEY (`trajectory_id`))",
    "CREATE TABLE `steps` (`idx` integer,`step_type` integer NOT NULL DEFAULT 0,`status` integer NOT NULL DEFAULT 0,`has_subtrajectory` numeric NOT NULL DEFAULT false,`metadata` blob,`error_details` blob,`permissions` blob,`task_details` blob,`render_info` blob,`step_payload` blob,`step_format` integer NOT NULL DEFAULT 0,PRIMARY KEY (`idx`))",
    "CREATE TABLE `gen_metadata` (`idx` integer,`data` blob,`size` integer NOT NULL DEFAULT 0,PRIMARY KEY (`idx`))",
    "CREATE TABLE `trajectory_metadata_blob` (`id` text DEFAULT \"main\",`data` blob,PRIMARY KEY (`id`))")


def conversation_db(folder, name=CONV["conversation_id"]):
    """The redacted fixture as a real-layout conversation database."""
    folder.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(folder / f"{name}.db")
    for sql in SCHEMA:
        db.execute(sql)
    db.execute("INSERT INTO trajectory_meta VALUES (?,?,?,?)", CONV["trajectory_meta"])
    db.executemany("INSERT INTO steps(idx, step_type, status, metadata) VALUES (?,?,?,?)",
                   [(i, t, st, bytes.fromhex(m)) for i, t, st, m in CONV["steps"]])
    db.executemany("INSERT INTO gen_metadata(idx, data) VALUES (?,?)", [(i, bytes.fromhex(d)) for i, d in CONV["gen_metadata"]])
    db.execute("INSERT INTO trajectory_metadata_blob(data) VALUES (?)", (bytes.fromhex(CONV["trajectory_metadata_blob"]),))
    db.commit()
    db.close()
    return folder / f"{name}.db"
T0 = 1793750400  # 2026-11-04T00:00:00Z


class Antigravity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.cfg = no_logs_config(self.d)
        self.cfg["sources"][antigravity.SOURCE] = [str(self.d / "conversations")]  # never this machine's own agy

    def tearDown(self):
        self.tmp.cleanup()

    def _record_all(self):
        return [antigravity.record(p, self.d, now=T0 + 10 * i) for i, p in enumerate(PAYLOADS)]

    def test_record_keeps_only_metadata_and_skips_identical_redraw(self):
        self.assertEqual(self._record_all(), [True, False, True, True])  # 2nd is an identical redraw within 60 s
        text = (self.d / antigravity.FILE).read_text()
        for secret in ("someone@example.com", "transcript", "brain", "total_usd", "/home/u"):
            self.assertNotIn(secret, text)
        rec = json.loads(text.splitlines()[0])
        self.assertEqual(set(rec), {"ts", "session", "model", "project", "plan", "total_input", "total_output",
                                    "cache_read", "cache_write", "quota", "unknown_buckets"})
        self.assertEqual((rec["session"], rec["project"], rec["model"]), ("conv-1", "SampleApp", "gemini-3.1-pro-preview"))
        self.assertEqual(rec["quota"], [[10080, 5.0, 1794009600]])
        self.assertEqual(rec["unknown_buckets"], ["gemini-burst"])

    def test_parse_rejects_bad_payloads_and_quota_needs_fraction(self):
        self.assertIsNone(antigravity.parse({"model": {"id": "x"}}, T0))
        self.assertIsNone(antigravity.parse("not a dict", T0))
        q, _ = antigravity.parse_quota({"quota": {"pro-5h": {"remaining_fraction": 0.25, "reset_in_seconds": 600},
                                                  "x-weekly": {"remaining_amount": 3}}}, T0)
        self.assertEqual(q, [(300, 75.0, T0 + 600)])  # remaining_amount alone has no %

    def test_rows_are_deltas_of_cumulative_totals_with_restart(self):
        recs = [dict(ts=f"2026-11-04T00:0{i}:00Z", session="s", total_input=a, total_output=b, cache_read=c, cache_write=0)
                for i, (a, b, c) in enumerate([(100, 10, 50), (100, 10, 50), (400, 30, 5000), (40, 5, 0)])]
        rows, _ = antigravity.rows_from(recs, "p", {})
        self.assertEqual([(r["input"], r["cache_read"], r["output"]) for r in rows],
                         [(50, 50, 10), (300, 5000, 20), (40, 0, 5)])  # cache inside step / extra / restart


    def test_conversation_db_one_row_per_model_call_no_text(self):
        rows = antigravity.read_db(conversation_db(self.d / "conversations"), "2026-09-01")
        self.assertEqual([(r["ts"], r["input"], r["output"], r["cache_read"], r["cache_write_5m"]) for r in rows],
                         [("2026-11-29T05:47:00.000Z", 13696, 37, 0, 0), ("2026-11-29T05:47:08.000Z", 2160, 507, 11647, 0)])
        conv = CONV["conversation_id"]
        self.assertEqual({(r["model"], r["project"], r["session"], r["provider"]) for r in rows},
                         {("gemini-4-hydrogen", "SampleAp", conv, "google")})
        self.assertEqual([r["id"] for r in rows], [f"ag:{conv}:RESPONSEID-00000000000{i}" for i in (1, 2)])
        self.assertNotIn("REDACTED", json.dumps(rows))
        self.assertEqual(antigravity.read_db(self.d / "conversations" / f"{conv}.db", "2026-12-01"), [])  # before history_start

    def test_conversation_db_replaces_that_conversations_status_line_usage(self):
        conn = store.connect(str(self.d / "t.db"))
        conv = CONV["conversation_id"]
        antigravity.record(dict(PAYLOADS[0], conversation_id=conv), self.d, now=T0)
        antigravity.record(dict(PAYLOADS[2], conversation_id="other"), self.d, now=T0 + 10)
        conversation_db(self.d / "conversations")
        st = antigravity.ingest(conn, self.cfg)
        self.assertEqual(st["notes"], [n for n in st["notes"] if "no Antigravity data" not in n])
        for _ in range(2):  # the second cycle skips both files and still counts each call once
            got = conn.execute("SELECT session, count(*), sum(input + cache_read) FROM usage WHERE source='antigravity' "
                               "GROUP BY session ORDER BY session").fetchall()
            self.assertEqual(got[0], (conv, 2, 13696 + 2160 + 11647))  # only the database's calls
            self.assertEqual(got[1][:2], ("other", 1))  # status-line usage of a conversation without a database stays
            st = antigravity.ingest(conn, self.cfg)
        self.assertEqual(st["skipped"], 2)
        self.assertGreater(conn.execute("SELECT count(*) FROM quota WHERE source='antigravity'").fetchone()[0], 0)
        conn.close()

    def test_bad_blob_is_skipped_with_a_note(self):
        db = conversation_db(self.d / "conversations")
        c = sqlite3.connect(db)
        c.execute("UPDATE steps SET metadata = x'0f0f0f' WHERE idx = 1")
        c.commit()
        c.close()
        conn = store.connect(str(self.d / "t.db"))
        st = antigravity.ingest(conn, self.cfg)
        self.assertEqual((st["malformed"], st["rows"]), (1, 0))
        self.assertTrue(any("unexpected blob" in n for n in st["notes"]))
        self.assertRaises(ValueError, antigravity.pb, b"\x0a\x05ab")  # length past the end
        self.assertEqual(antigravity.pb(bytes.fromhex("08ac02120161")), {1: [300], 2: [b"a"]})
        conn.close()




if __name__ == "__main__":
    unittest.main()
