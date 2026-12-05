import json
import shutil
import tempfile
import unittest
from pathlib import Path

from quotasense_readers import codex, config, store

FIX = Path(__file__).parent / "fixtures" / "codex"
FORK = Path(__file__).parent / "fixtures" / "codex-fork"


class CodexIngest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.logs = self.tmp / "sessions"
        shutil.copytree(FIX, self.logs)
        p = self.tmp / "config.json"
        p.write_text(json.dumps({"sources": {"claude": [str(self.tmp / "none")], "codex": [str(self.logs)]}}))
        self.cfg = config.load(p)
        self.conn = store.connect(str(self.tmp / "t.db"))
        self.stats = codex.ingest(self.conn, self.cfg)

    def tearDown(self):
        self.conn.close()
        shutil.rmtree(self.tmp)

    def rows(self):
        cur = self.conn.execute(f"SELECT {','.join(store.USAGE_COLUMNS)} FROM usage ORDER BY ts")
        return [dict(zip(store.USAGE_COLUMNS, r)) for r in cur]

    def test_rows_keyed_by_session_and_offset_with_tokens_project_model(self):
        r = self.rows()
        self.assertEqual([x["id"] for x in r], ["cx:sess-cx-1:160", "cx:sess-cx-1:400", "cx:sess-cx-1:500"])
        self.assertEqual((r[0]["input"], r[0]["cache_read"], r[0]["output"]), (40, 60, 10))
        self.assertEqual((r[0]["cache_write_5m"], r[0]["cache_write_1h"], r[0]["source"]), (0, 0, "codex"))
        self.assertEqual({(x["session"], x["project"], x["sub"]) for x in r}, {("sess-cx-1", "proj-c", 0)})
        self.assertEqual([x["model"] for x in r], ["gpt-a", "gpt-b", "gpt-b"])

    def test_quota_rows_and_forced_reparse_adds_no_duplicates(self):
        q = self.conn.execute("SELECT window_minutes, used_percent, resets_at, plan_type FROM quota ORDER BY ts, window_minutes").fetchall()
        self.assertEqual(len(q), 4)
        self.assertEqual(q[0], (300, 10.0, 1793270917, "plus"))
        self.assertEqual(q[1][0], 10080)
        # forced re-parse of the same file adds no duplicates
        self.conn.execute("DELETE FROM files")
        codex.ingest(self.conn, self.cfg)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM quota").fetchone()[0], 4)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM usage").fetchone()[0], 3)

    def test_malformed_count_incremental_missing_dir_note_and_logs_untouched(self):
        self.assertEqual(self.stats["malformed"], 1)
        again = codex.ingest(self.conn, self.cfg)
        self.assertEqual(again["parsed"], 0)
        cfg = dict(self.cfg, sources={"codex": [str(self.tmp / "missing")]})
        st = codex.ingest(self.conn, cfg)
        self.assertTrue(any("no data from codex" in n for n in st["notes"]))
        before = {p: p.stat().st_mtime for p in self.logs.rglob("*.jsonl")}
        self.conn.execute("DELETE FROM files")
        codex.ingest(self.conn, self.cfg)
        self.assertEqual(before, {p: p.stat().st_mtime for p in self.logs.rglob("*.jsonl")})


class CodexForkTierArchive(unittest.TestCase):
    """Fork replay skip, Fast tier, archived_sessions scan and sessions -> archived_sessions moves."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.home = self.tmp / "codex"
        shutil.copytree(FIX, self.home / "sessions")
        shutil.copytree(FORK, self.home / "sessions", dirs_exist_ok=True)
        p = self.tmp / "config.json"
        p.write_text(json.dumps({"sources": {"claude": [str(self.tmp / "none")]}}))
        self.cfg = config.load(p)
        self.env = codex.os.environ.get("CODEX_HOME")
        codex.os.environ["CODEX_HOME"] = str(self.home)
        self.conn = store.connect(str(self.tmp / "t.db"))
        self.stats = codex.ingest(self.conn, self.cfg)

    def tearDown(self):
        if self.env is None:
            codex.os.environ.pop("CODEX_HOME", None)
        else:
            codex.os.environ["CODEX_HOME"] = self.env
        self.conn.close()
        shutil.rmtree(self.tmp)

    def ids(self):
        return [r[0] for r in self.conn.execute("SELECT id FROM usage ORDER BY id")]

    def test_default_dirs_include_archived(self):
        self.assertEqual([d.name for d in codex.source_dirs(self.cfg)], ["sessions", "archived_sessions"])
        self.assertTrue(any("archived_sessions" in n for n in self.stats["notes"]))  # missing dir is only a note

    def test_fork_skips_replayed_parent_events(self):
        fork = dict(self.conn.execute("SELECT id, session FROM usage WHERE path LIKE '%fork-1%'").fetchall())
        self.assertEqual(sorted(fork), ["cx:fork-1:1000", "cx:fork-1:1200", "cx:fork-1:1300"])
        self.assertEqual(set(fork.values()), {"fork-1"})  # replayed parent session_meta does not rename the fork
        self.assertEqual((self.stats["forks"], self.stats["fork_skipped"]), (1, 4))
        self.assertEqual(self.conn.execute("SELECT project FROM usage WHERE id='cx:fork-1:1000'").fetchone()[0], "proj-c")
        # replayed rate_limits are not stored as new quota samples
        q = self.conn.execute("SELECT COUNT(*) FROM quota WHERE path LIKE '%fork-1%'").fetchone()[0]
        self.assertEqual(q, 1)


    def test_archived_scan_and_move_dedupe(self):
        before_usage = self.conn.execute("SELECT id, input, output, cache_read FROM usage ORDER BY id").fetchall()
        before_quota = self.conn.execute("SELECT COUNT(*) FROM quota").fetchone()[0]
        src = next((self.home / "sessions").rglob("rollout-2026-10-29*.jsonl"))
        arch = self.home / "archived_sessions"
        arch.mkdir()
        shutil.move(str(src), arch / src.name)  # Codex archives a session: the old path disappears
        st = codex.ingest(self.conn, self.cfg)
        self.assertEqual(st["parsed"], 1)
        self.assertEqual(self.conn.execute("SELECT id, input, output, cache_read FROM usage ORDER BY id").fetchall(), before_usage)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM quota").fetchone()[0], before_quota)
        # both copies present at once (copy, not move) still count once
        shutil.copy(arch / src.name, src)
        self.conn.execute("DELETE FROM files")
        codex.ingest(self.conn, self.cfg)
        self.assertEqual(self.conn.execute("SELECT id, input, output, cache_read FROM usage ORDER BY id").fetchall(), before_usage)


def _line(ts, typ, payload):
    return json.dumps(dict(timestamp=ts, type=typ, payload=payload))


def _tc(ts, total, inp=10):
    u = dict(input_tokens=inp, cached_input_tokens=0, output_tokens=1)
    return _line(ts, "event_msg", dict(type="token_count", info=dict(total_token_usage=dict(total_tokens=total), last_token_usage=u)))


class CodexForkProvenance(unittest.TestCase):
    """Replay is found by thread ids and by matching the parent, never by timestamps."""

    def ingest(self, files):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        for name, lines in files.items():
            (tmp / name).write_text("\n".join(lines) + "\n")
        p = tmp / "c.json"
        p.write_text(json.dumps({"sources": {"claude": [str(tmp / "none")], "codex": [str(tmp)]}}))
        conn = store.connect(str(tmp / "t.db"))
        self.addCleanup(conn.close)
        self.stats = codex.ingest(conn, config.load(p))
        return sorted(r[0] for r in conn.execute("SELECT id FROM usage WHERE session='kid'"))

    PARENT = [_line("2026-11-01T10:00:00Z", "session_meta", dict(id="dad")), _tc("2026-11-01T10:00:01Z", 100), _tc("2026-11-01T10:00:02Z", 200)]
    META = _line("2026-11-02T09:00:00.000Z", "session_meta", dict(id="kid", forked_from_id="dad"))

    def test_own_request_in_the_fork_second_counts_with_parent_present(self):
        kid = [self.META, _tc("2026-11-02T09:00:00.001Z", 100), _tc("2026-11-02T09:00:00.002Z", 200),
               _tc("2026-11-02T09:00:00.500Z", 350)]  # own request half a second after the fork
        self.assertEqual(self.ingest({"dad.jsonl": self.PARENT, "kid.jsonl": kid}), ["cx:kid:350"])
        self.assertEqual(self.stats["fork_skipped"], 2)

    def test_parent_missing_counts_everything_and_says_so(self):
        kid = [self.META, _tc("2026-11-02T09:00:00.001Z", 100), _tc("2026-11-02T09:00:00.002Z", 200)]
        self.assertEqual(self.ingest({"kid.jsonl": kid}), ["cx:kid:100", "cx:kid:200"])
        self.assertTrue(any("parent of fork kid not found" in n for n in self.stats["notes"]))

    def test_thread_ids_split_copy_from_own_usage_without_a_parent(self):
        rec = lambda ts, tid: _line(ts, "token_usage_record", dict(thread_id=tid))
        kid = [self.META, rec("2026-11-02T09:00:00.001Z", "dad"), _tc("2026-11-02T09:00:00.002Z", 100),
               _line("2026-11-02T09:00:00.003Z", "event_msg", dict(type="thread_settings_applied", thread_id="kid", thread_settings={})),
               _tc("2026-11-02T09:00:00.400Z", 150)]
        self.assertEqual(self.ingest({"kid.jsonl": kid}), ["cx:kid:150"])
        self.assertFalse(self.stats["notes"])


if __name__ == "__main__":
    unittest.main()
