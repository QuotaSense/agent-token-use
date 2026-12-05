import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from quotasense_readers import claude, config, store

FIX = Path(__file__).parent / "fixtures" / "claude"


class ClaudeIngest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.logs = self.tmp / "projects"
        shutil.copytree(FIX, self.logs)
        cfg_path = self.tmp / "config.json"
        cfg_path.write_text(json.dumps({"sources": {"claude": [str(self.logs)]}}))
        self.cfg = config.load(cfg_path)
        self.conn = store.connect(str(self.tmp / "t.db"))
        self.stats = claude.ingest(self.conn, self.cfg)

    def tearDown(self):
        self.conn.close()
        shutil.rmtree(self.tmp)

    def row(self, id_):
        cur = self.conn.execute(f"SELECT {','.join(store.USAGE_COLUMNS)} FROM usage WHERE id=?", (id_,))
        r = cur.fetchone()
        return dict(zip(store.USAGE_COLUMNS, r)) if r else None

    def test_one_row_per_message_and_request_id_parent_usage_wins(self):
        n = self.conn.execute("SELECT COUNT(*) FROM usage WHERE id='cc:msg_1:req_1'").fetchone()[0]
        self.assertEqual(n, 1)
        self.assertEqual(self.row("cc:msg_1:req_1")["output"], 120)  # parent 120 beats subagent copy 60
        self.assertIsNotNone(self.row("cc:u:uuid-no-id"))

    def test_rows_split_cache_writes_and_carry_project_session_subagent(self):
        r = self.row("cc:msg_2:req_2")
        self.assertEqual((r["cache_write_5m"], r["cache_write_1h"]), (700, 300))
        r = self.row("cc:msg_3:req_3")
        self.assertEqual((r["cache_write_5m"], r["cache_write_1h"]), (400, 500))
        r = self.row("cc:msg_2:req_2")
        self.assertEqual((r["project"], r["session"], r["sub"]), ("proj-a", "sess-1", 0))
        r = self.row("cc:msg_sub:req_sub")
        self.assertEqual((r["project"], r["session"], r["sub"]), ("proj-a", "sess-1", 1))
        self.assertEqual(self.row("cc:msg_side:req_side")["sub"], 1)

    def test_skips_malformed_pre_history_and_usage_less_lines(self):
        self.assertEqual(self.stats["malformed"], 1)
        self.assertIsNone(self.row("cc:msg_old:req_old"))
        self.assertIsNone(self.row("cc:msg_nousage:None"))
        ids = {r[0] for r in self.conn.execute("SELECT id FROM usage")}
        self.assertEqual(ids, {"cc:msg_1:req_1", "cc:msg_2:req_2", "cc:msg_3:req_3", "cc:u:uuid-no-id",
                               "cc:msg_side:req_side", "cc:msg_sub:req_sub"})

    def test_incremental_ingest_parses_only_changed_files(self):
        again = claude.ingest(self.conn, self.cfg)
        self.assertEqual((again["parsed"], again["skipped"]), (0, 2))
        f = self.logs / "proj-a" / "sess-1.jsonl"
        with open(f, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"type": "assistant", "timestamp": "2026-09-02T00:00:00Z", "requestId": "req_9",
                                 "message": {"id": "msg_9", "usage": {"output_tokens": 2}}}) + "\n")
        os.utime(f, (time.time() + 5, time.time() + 5))
        third = claude.ingest(self.conn, self.cfg)
        self.assertEqual(third["parsed"], 1)
        self.assertIsNotNone(self.row("cc:msg_9:req_9"))
        self.assertEqual(self.row("cc:msg_1:req_1")["output"], 120)

    def _line(self, mid, out, ts="2026-09-02T00:00:00Z"):
        return json.dumps({"type": "assistant", "timestamp": ts, "requestId": "r" + mid,
                           "message": {"id": mid, "usage": {"output_tokens": out}}}) + "\n"

    def _touch(self, f):
        t = time.time() + 10
        os.utime(f, (t, t))

    def test_grown_file_reads_only_the_new_tail(self):
        f = self.logs / "proj-a" / "sess-1.jsonl"
        before = self.stats["lines"]
        with open(f, "a", encoding="utf-8") as fh:
            fh.write(self._line("m_t", 5))
        self._touch(f)
        st = claude.ingest(self.conn, self.cfg)
        self.assertEqual(st["lines"], 1)  # only the appended line, not the whole file again
        self.assertLess(st["lines"], before)
        self.assertIsNotNone(self.row("cc:m_t:rm_t"))
        self.assertEqual(self.row("cc:msg_1:req_1")["output"], 120)  # earlier rows kept, not deleted

    def test_tail_line_for_known_message_keeps_higher_output(self):
        f = self.logs / "proj-a" / "sess-1.jsonl"
        with open(f, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"type": "assistant", "timestamp": "2026-09-02T00:00:00Z", "requestId": "req_1",
                                 "message": {"id": "msg_1", "usage": {"output_tokens": 999}}}) + "\n")
        self._touch(f)
        claude.ingest(self.conn, self.cfg)
        self.assertEqual(self.row("cc:msg_1:req_1")["output"], 999)

    def test_half_written_last_line_waits_for_the_next_run(self):
        f = self.logs / "proj-a" / "sess-1.jsonl"
        whole = self._line("m_h", 7)
        with open(f, "a", encoding="utf-8") as fh:
            fh.write(whole[:20])
        self._touch(f)
        st = claude.ingest(self.conn, self.cfg)
        self.assertEqual(st["malformed"], 0)
        self.assertIsNone(self.row("cc:m_h:rm_h"))
        with open(f, "a", encoding="utf-8") as fh:
            fh.write(whole[20:])
        self._touch(f)
        claude.ingest(self.conn, self.cfg)
        self.assertEqual(self.row("cc:m_h:rm_h")["output"], 7)

    def test_shrunk_file_is_reread_from_the_start(self):
        f = self.logs / "proj-a" / "sess-1.jsonl"
        f.write_text(self._line("m_s", 3), encoding="utf-8")
        self._touch(f)
        claude.ingest(self.conn, self.cfg)
        ids = {r[0] for r in self.conn.execute("SELECT id FROM usage WHERE path=?", (str(f),))}
        self.assertEqual(ids, {"cc:m_s:rm_s"})

    def test_usage_columns_and_logs_never_modified(self):
        cols = tuple(r[1] for r in self.conn.execute("PRAGMA table_info(usage)"))
        self.assertEqual(cols, store.USAGE_COLUMNS)
        before = {p: (p.stat().st_size, p.stat().st_mtime) for p in self.logs.rglob("*.jsonl")}
        claude.ingest(self.conn, self.cfg)
        after = {p: (p.stat().st_size, p.stat().st_mtime) for p in self.logs.rglob("*.jsonl")}
        self.assertEqual(before, after)

    def test_config_defaults_and_claude_config_dir_honoured(self):
        p = self.tmp / "new" / "config.json"
        cfg = config.load(p)
        self.assertEqual(cfg["history_start"], "2026-08-01")
        with mock.patch.dict(os.environ, {"CLAUDE_CONFIG_DIR": str(self.tmp / "cc")}):
            self.assertEqual(claude.source_dirs(cfg), [self.tmp / "cc" / "projects"])

    def test_advisor_turn_sums_the_message_cache_splits_and_ignores_advisor_iterations(self):
        f = self.logs / "proj-a" / "sess-1.jsonl"
        cc = lambda a, b: {"ephemeral_5m_input_tokens": a, "ephemeral_1h_input_tokens": b}
        usage = {"input_tokens": 4, "output_tokens": 20, "cache_read_input_tokens": 30, "cache_creation_input_tokens": 12323,
                 "cache_creation": cc(0, 11142),  # top level covers the first message only
                 "iterations": [{"type": "message", "cache_creation": cc(0, 11142)},
                                {"type": "advisor_message", "input_tokens": 77025, "cache_creation": cc(999, 999)},
                                {"type": "message", "cache_creation": cc(1181, 0)}]}
        with open(f, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"type": "assistant", "timestamp": "2026-09-03T00:00:00Z", "requestId": "req_adv",
                                 "message": {"id": "msg_adv", "model": "claude-opus-5-5", "usage": usage}}) + "\n")
        os.utime(f, (time.time() + 5, time.time() + 5))
        claude.ingest(self.conn, self.cfg)
        r = self.row("cc:msg_adv:req_adv")
        self.assertEqual((r["cache_write_5m"], r["cache_write_1h"], r["input"]), (1181, 11142, 4))
        self.assertEqual(r["cache_write_5m"] + r["cache_write_1h"], 12323)  # equals the top-level total: counted once

    def test_placeholder_line_with_zero_total_ignores_its_stale_split(self):
        f = self.logs / "proj-a" / "sess-1.jsonl"
        cc = {"ephemeral_5m_input_tokens": 300, "ephemeral_1h_input_tokens": 0}
        with open(f, "a", encoding="utf-8") as fh:
            for out, tot in ((0, 0), (9, 300)):  # streaming placeholder, then the final line of the same message
                fh.write(json.dumps({"type": "assistant", "timestamp": "2026-09-03T00:00:00Z", "requestId": "req_ph",
                                     "message": {"id": "msg_ph", "model": "claude-opus-5-5",
                                                 "usage": {"output_tokens": out, "cache_creation_input_tokens": tot, "cache_creation": cc}}}) + "\n")
            fh.write(json.dumps({"type": "assistant", "timestamp": "2026-09-03T00:00:00Z", "requestId": "req_z",
                                 "message": {"id": "msg_z", "model": "claude-opus-5-5",
                                             "usage": {"output_tokens": 0, "cache_creation_input_tokens": 0, "cache_creation": cc}}}) + "\n")
        os.utime(f, (time.time() + 5, time.time() + 5))
        claude.ingest(self.conn, self.cfg)
        self.assertEqual(self.row("cc:msg_ph:req_ph")["cache_write_5m"], 300)  # counted once, from the final line
        self.assertEqual(self.row("cc:msg_z:req_z")["cache_write_5m"], 0)  # a lone zero-total line has no writes

    def test_speed_fast_sets_fast_tier_otherwise_none(self):
        f = self.logs / "proj-a" / "sess-1.jsonl"
        with open(f, "a", encoding="utf-8") as fh:
            for i, speed in enumerate(("fast", "standard")):
                fh.write(json.dumps({"type": "assistant", "timestamp": "2026-09-03T00:00:00Z", "requestId": f"req_s{i}",
                                     "message": {"id": f"msg_s{i}", "model": "claude-opus-5-5",
                                                 "usage": {"output_tokens": 5, "speed": speed}}}) + "\n")
        os.utime(f, (time.time() + 5, time.time() + 5))
        claude.ingest(self.conn, self.cfg)
        self.assertEqual(self.row("cc:msg_s0:req_s0")["tier"], "fast")
        self.assertIsNone(self.row("cc:msg_s1:req_s1")["tier"])
        self.assertIsNone(self.row("cc:msg_1:req_1")["tier"])  # no speed field: standard

    def test_entrypoint_kept_and_nothing_else_of_the_line(self):
        f = self.logs / "proj-a" / "sess-1.jsonl"
        with open(f, "a", encoding="utf-8") as fh:
            for i, ep in enumerate(("sdk-cli", "cli", {"x": 1}, "y" * 40)):
                fh.write(json.dumps({"type": "assistant", "timestamp": "2026-09-03T00:00:00Z", "requestId": f"req_e{i}", "entrypoint": ep,
                                     "cwd": "/secret/dir", "message": {"id": f"msg_e{i}", "model": "claude-opus-5-5",
                                                                       "content": [{"type": "text", "text": "PROMPT-TEXT"}],
                                                                       "usage": {"output_tokens": 5}}}) + "\n")
        os.utime(f, (time.time() + 5, time.time() + 5))
        claude.ingest(self.conn, self.cfg)
        self.assertEqual([self.row(f"cc:msg_e{i}:req_e{i}")["entrypoint"] for i in range(4)], ["sdk-cli", "cli", None, None])
        self.assertIsNone(self.row("cc:msg_1:req_1")["entrypoint"])  # no entrypoint field: unknown
        dump = "\n".join(self.conn.iterdump())
        self.assertNotIn("PROMPT-TEXT", dump)
        self.assertNotIn("/secret/dir", dump)


    def test_tool_group_by_first_tool_use_name(self):
        tu = lambda *ns: [{"type": "text", "text": "x"}] + [{"type": "tool_use", "name": n, "input": {"cmd": "ls"}} for n in ns]
        self.assertEqual([claude.tool_group(tu(n)) for n in ("Bash", "KillShell", "NotebookRead", "MultiEdit", "Glob", "WebSearch", "Task", "Agent")],
                         ["Shell", "Shell", "Read", "Edit", "Search", "Web", "Subagent", "Subagent"])
        self.assertEqual(claude.tool_group(tu("mcp__github__create_issue")), "MCP")
        self.assertEqual(claude.tool_group(tu("Skill")), "Other")
        self.assertEqual(claude.tool_group(tu("Grep", "Bash")), "Search")  # the first one
        self.assertIsNone(claude.tool_group(tu()))
        self.assertIsNone(claude.tool_group(None))

    def test_tool_group_stored_first_tool_use_wins_and_no_input_kept(self):
        f = self.logs / "proj-a" / "sess-1.jsonl"
        line = lambda mid, content, out: json.dumps({"type": "assistant", "timestamp": "2026-09-04T00:00:00Z", "requestId": f"req_{mid}",
                                                     "message": {"id": mid, "model": "claude-opus-5-5", "content": content,
                                                                 "usage": {"output_tokens": out}}}) + "\n"
        tool = lambda n: [{"type": "tool_use", "name": n, "input": {"command": "SECRET-INPUT"}}]
        with open(f, "a", encoding="utf-8") as fh:  # msg_t0 streams as three lines: text, then two tool calls
            fh.write(line("msg_t0", [{"type": "text", "text": "hi"}], 1) + line("msg_t0", tool("Edit"), 3) + line("msg_t0", tool("Bash"), 2))
            fh.write(line("msg_t1", tool("mcp__srvname__do"), 4) + line("msg_t2", [{"type": "text", "text": "done"}], 4))
        os.utime(f, (time.time() + 5, time.time() + 5))
        claude.ingest(self.conn, self.cfg)
        self.assertEqual([self.row(f"cc:msg_t{i}:req_msg_t{i}")["tool"] for i in range(3)], ["Edit", "MCP", "-"])  # "-" = no tool call
        self.assertEqual(self.row("cc:msg_t0:req_msg_t0")["output"], 3)
        with open(f, "a", encoding="utf-8") as fh:  # a later tail read brings a higher-output line with no tool call
            fh.write(line("msg_t1", [{"type": "text", "text": "more"}], 9))
        os.utime(f, (time.time() + 10, time.time() + 10))
        claude.ingest(self.conn, self.cfg)
        self.assertEqual((self.row("cc:msg_t1:req_msg_t1")["output"], self.row("cc:msg_t1:req_msg_t1")["tool"]), (9, "MCP"))
        dump = "\n".join(self.conn.iterdump())
        self.assertNotIn("SECRET-INPUT", dump)
        self.assertNotIn("srvname", dump)

    def test_upsert_tool_group_beats_no_tool_in_both_orders(self):
        base = dict(path="p", source="claude", ts="2026-09-05T00:00:00Z", project="x", session="s", model="m", sub=0, input=0,
                    cache_read=0, cache_write_5m=0, cache_write_1h=0, host="h")
        for i, (a, b) in enumerate((("-", "Edit"), ("Edit", "-"), (None, "-"), ("-", None))):
            store.upsert_usage(self.conn, [dict(base, id=f"u{i}", output=1, tool=a)])
            store.upsert_usage(self.conn, [dict(base, id=f"u{i}", output=2, tool=b)])
        self.assertEqual([self.row(f"u{i}")["tool"] for i in range(4)], ["Edit", "Edit", "-", "-"])

    def test_shell_names_keep_only_command_names(self):
        n = claude.shell_names
        self.assertEqual(n("git status --short"), ["git"])
        self.assertEqual(n("cd /home/u/secret-proj && pytest -q tests/x.py"), ["pytest"])  # cd dropped, args never kept
        self.assertEqual(n('echo "a && b; c | d" | grep -v x'), ["echo", "grep"])  # separators inside quotes don't split
        self.assertEqual(n("echo 'x;y' ; ls -la ~/private"), ["echo", "ls"])
        self.assertEqual(n("FOO=1 BAR=two sudo npx vitest run"), ["vitest"])  # assignments and prefixes skipped
        self.assertEqual(n("nohup time nice make build"), ["make"])
        self.assertEqual(n("npx -y @scope/cli boards"), ["npx"])  # a flag after the prefix: the prefix is the command (codeburn)
        self.assertEqual(n("/usr/local/bin/Python3 /home/u/x.py"), ["python3"])  # path -> lowercased basename
        self.assertEqual(n("C:\\Tools\\Git.EXE log"), ["git.exe"])  # PowerShell paths too
        self.assertEqual(n("cd x\npytest"), ["pytest"])  # one command per line
        self.assertEqual(n(". .venv/bin/activate && python -m x"), ["source", "python"])
        self.assertEqual(n("\x1b[31mls\x1b[0m -l"), ["ls"])  # ANSI colour codes stripped
        self.assertEqual(n("$(cat ~/.ssh/id) x"), ["other"])  # anything but [A-Za-z0-9._+-]{1,32} is "other"
        self.assertEqual(n("caf\u00e9 x"), ["other"])
        self.assertEqual(n("a" * 33), ["other"])
        self.assertEqual(n('"my tool" --flag'), ["other"])
        self.assertEqual(n("true; false; cd /tmp"), [])
        self.assertEqual([n(x) for x in ("", "   ", None, 42)], [[], [], [], []])

    def test_tool_info_shell_name_from_bash_and_powershell_only(self):
        tu = lambda n, inp: [{"type": "tool_use", "name": n, "input": inp}]
        self.assertEqual(claude.tool_info(tu("Bash", {"command": "cd a && git push origin main"})), ("Shell", "git"))
        self.assertEqual(claude.tool_info(tu("PowerShell", {"command": "Get-ChildItem -Path C:\\x"})), ("Shell", "get-childitem"))
        self.assertEqual(claude.tool_info(tu("Bash", {"command": "cd /tmp"})), ("Shell", "-"))  # names no command
        self.assertEqual(claude.tool_info(tu("Bash", "not a dict")), ("Shell", "-"))
        self.assertEqual(claude.tool_info(tu("BashOutput", {"bash_id": "1"})), ("Shell", None))
        self.assertEqual(claude.tool_info(tu("Read", {"command": "git log"})), ("Read", None))
        self.assertEqual(claude.tool_info(tu("ExitPlanMode", {})), ("Plan", None))
        self.assertEqual(claude.tool_info(tu("TodoWrite", {})), ("Todo", None))
        self.assertEqual(claude.tool_info([{"type": "text", "text": "x"}]), (None, None))

    def test_shell_stored_with_first_tool_use_and_no_arguments_kept(self):
        f = self.logs / "proj-a" / "sess-1.jsonl"
        line = lambda mid, content, out: json.dumps({"type": "assistant", "timestamp": "2026-09-04T00:00:00Z", "requestId": f"req_{mid}",
                                                     "message": {"id": mid, "model": "claude-opus-5-5", "content": content,
                                                                 "usage": {"output_tokens": out}}}) + "\n"
        bash = lambda c: [{"type": "tool_use", "name": "Bash", "input": {"command": c}}]
        with open(f, "a", encoding="utf-8") as fh:  # msg_s0: text, then Bash, then Edit; msg_s1: Read first, then Bash
            fh.write(line("msg_s0", [{"type": "text", "text": "hi"}], 1) + line("msg_s0", bash("SECRETVAR=x pytest /home/SECRETPATH"), 3)
                     + line("msg_s0", [{"type": "tool_use", "name": "Edit", "input": {}}], 2))
            fh.write(line("msg_s1", [{"type": "tool_use", "name": "Read", "input": {}}], 4) + line("msg_s1", bash("git --SECRETFLAG"), 5))
        os.utime(f, (time.time() + 5, time.time() + 5))
        claude.ingest(self.conn, self.cfg)
        self.assertEqual([(self.row(f"cc:msg_s{i}:req_msg_s{i}")["tool"], self.row(f"cc:msg_s{i}:req_msg_s{i}")["shell"]) for i in range(2)],
                         [("Shell", "pytest"), ("Read", None)])
        with open(f, "a", encoding="utf-8") as fh:  # a later tail read: higher output with another Bash call; the first one stays
            fh.write(line("msg_s0", bash("make"), 9))
        os.utime(f, (time.time() + 10, time.time() + 10))
        claude.ingest(self.conn, self.cfg)
        self.assertEqual((self.row("cc:msg_s0:req_msg_s0")["output"], self.row("cc:msg_s0:req_msg_s0")["shell"]), (9, "pytest"))
        dump = "\n".join(self.conn.iterdump())
        for secret in ("SECRETVAR", "SECRETPATH", "SECRETFLAG", "/home"):
            self.assertNotIn(secret, dump.replace(str(self.tmp), ""))

    def test_upsert_shell_follows_the_tool_it_names(self):
        base = dict(path="p", source="claude", ts="2026-09-05T00:00:00Z", project="x", session="s", model="m", sub=0, input=0,
                    cache_read=0, cache_write_5m=0, cache_write_1h=0, host="h")
        cases = ((("-", None), ("Shell", "git")), (("Shell", "git"), ("-", None)), (("Read", None), ("Shell", "git")),
                 (("Shell", "git"), ("Shell", "make")), ((None, None), ("Shell", "ls")))
        for i, (a, b) in enumerate(cases):
            store.upsert_usage(self.conn, [dict(base, id=f"s{i}", output=1, tool=a[0], shell=a[1])])
            store.upsert_usage(self.conn, [dict(base, id=f"s{i}", output=2, tool=b[0], shell=b[1])])
        self.assertEqual([(self.row(f"s{i}")["tool"], self.row(f"s{i}")["shell"]) for i in range(len(cases))],
                         [("Shell", "git"), ("Shell", "git"), ("Read", None), ("Shell", "git"), ("Shell", "ls")])





if __name__ == "__main__":
    unittest.main()
