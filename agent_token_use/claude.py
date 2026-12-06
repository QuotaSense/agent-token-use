"""Claude Code log parser. Reads ~/.claude/projects/**/*.jsonl read-only."""
import json
import os
import re
from pathlib import Path

from . import config, store

SOURCE = "claude"
# tool name -> group the Token flow shows; mcp__* is "MCP" (the server name is never kept), any other name "Other"
TOOL_GROUPS = {**dict.fromkeys(("Bash", "BashOutput", "KillShell", "KillBash", "PowerShell"), "Shell"),
               **dict.fromkeys(("Read", "NotebookRead"), "Read"), **dict.fromkeys(("Edit", "MultiEdit", "Write", "NotebookEdit"), "Edit"),
               **dict.fromkeys(("Grep", "Glob", "LS"), "Search"), **dict.fromkeys(("WebFetch", "WebSearch"), "Web"),
               **dict.fromkeys(("Task", "Agent"), "Subagent"), **dict.fromkeys(("EnterPlanMode", "ExitPlanMode"), "Plan"),
               **dict.fromkeys(("TodoWrite", "TaskCreate", "TaskUpdate", "TaskGet", "TaskList"), "Todo")}
SHELL_TOOLS = ("Bash", "PowerShell")  # Shell tools whose input carries a command line; BashOutput, KillShell carry none
# Shell command name rules, ported from codeburn src/bash-utils.ts extractBashCommands
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07")
_QUOTED = re.compile(r"\"[^\"]*\"|'[^']*'")
_SEP = re.compile(r"&&|;|\||\n")  # codeburn splits on && ; |; a newline also starts a new command here
_PREFIXES = {"sudo", "doas", "npx", "bunx", "time", "nice", "nohup", "stdbuf", "rtk"}
_SAFE_NAME = re.compile(r"[A-Za-z0-9._+-]{1,32}")


def _base(t):
    return re.split(r"[\\/]", t)[-1]


def shell_names(command):
    """Command names in a shell line, in order: the basename of each segment's first word, skipping VAR=x assignments and
    sudo/npx/... prefixes; cd, true and false dropped. Each name is lowercased, or "other" unless it is 1-32 of A-Z a-z 0-9 . _ + -.
    Only names come back: arguments, flags and paths are never returned."""
    if not isinstance(command, str) or not command.strip():
        return []
    cmd = _ANSI.sub("", command)
    blank = _QUOTED.sub(lambda m: " " * len(m.group()), cmd)  # separators inside quotes don't split
    cuts = [0] + [x for m in _SEP.finditer(blank) for x in m.span()] + [len(cmd)]
    out = []
    for a, b in zip(cuts[::2], cuts[1::2]):
        toks = cmd[a:b].split()
        i = 0
        while i < len(toks):
            if re.match(r"\w+=", toks[i]):
                i += 1
            elif i + 1 < len(toks) and _base(toks[i]) in _PREFIXES and not toks[i + 1].startswith("-") and not re.search("[\"']", toks[i + 1]):
                i += 1
            else:
                break
        name = _base(toks[i]) if i < len(toks) else ""
        name = "source" if name == "." else name  # ". venv/bin/activate" is the source builtin
        if name and name not in ("cd", "true", "false"):
            out.append(name.lower() if _SAFE_NAME.fullmatch(name) else "other")
    return out


def tool_info(content):
    """(group, shell) of the first tool_use in a message's content; (None, None) when it calls no tool. shell is the first
    command name of a Bash or PowerShell call ("-" when it names none), else None. Only the tool name and the command are
    read, and only the command's name is kept."""
    for c in content if isinstance(content, list) else ():
        if isinstance(c, dict) and c.get("type") == "tool_use":
            n = c.get("name") if isinstance(c.get("name"), str) else ""
            if n in SHELL_TOOLS:
                inp = c.get("input") if isinstance(c.get("input"), dict) else {}
                names = shell_names(inp.get("command"))
                return "Shell", names[0] if names else "-"  # several commands (a && b | c): the first one names the call
            return ("MCP" if n.startswith("mcp__") else TOOL_GROUPS.get(n, "Other")), None
    return None, None


def tool_group(content):
    """Group of the first tool_use in a message's content; None when it calls no tool. Only the name is read."""
    return tool_info(content)[0]


def source_dirs(cfg):
    dirs = cfg["sources"].get("claude") or []
    if not dirs:
        base = os.environ.get("CLAUDE_CONFIG_DIR") or str(Path.home() / ".claude")
        dirs = [str(Path(base) / "projects")]
    return [Path(os.path.expanduser(d)) for d in dirs]


def _where(path, root):
    """project, session, subagent flag from the path, same rule as prototype/parse.py."""
    rel = Path(path).relative_to(root).parts
    project = rel[0]
    sub = "subagents" in rel
    session = rel[1] if len(rel) > 2 else rel[1][:-len(".jsonl")]
    return project, session, sub


def parse_file(path, root, history_start, stats, start=0):
    """One row per API message in this file from byte `start`, keeping the line with the highest output.
    Returns (rows, end): end is the byte offset after the last complete line read, where the next read resumes."""
    project, session, sub_path = _where(path, root)
    best = {}
    end = start
    with open(path, "rb") as f:
        f.seek(start)
        for raw in f:
            if not raw.endswith(b"\n"):
                try:  # unterminated last line: still being written, unless it is already whole JSON
                    json.loads(raw)
                except ValueError:
                    break
            end += len(raw)
            stats["lines"] += 1
            try:
                d = json.loads(raw.decode("utf-8", errors="replace"))
            except ValueError:
                stats["malformed"] += 1
                continue
            if not isinstance(d, dict) or d.get("type") != "assistant":
                continue
            m = d.get("message") or {}
            u = m.get("usage")
            ts = d.get("timestamp") or ""
            if not u or ts < history_start:
                continue
            cc = u.get("cache_creation") or {}
            # advisor turns: usage.iterations is [message, advisor_message, message]; the top-level 5m/1h split covers only
            # the first message while cache_creation_input_tokens sums them all, so sum the message splits instead
            its = [i.get("cache_creation") for i in u.get("iterations") or [] if isinstance(i, dict) and i.get("type") == "message"]
            its = [x for x in its if isinstance(x, dict)]
            if its:
                cc = {k: sum(x.get(k) or 0 for x in its) for k in ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")}
            cw = u.get("cache_creation_input_tokens") or 0
            if "cache_creation_input_tokens" in u and not cw:
                cc = {}  # a streaming placeholder line: its split is a stale echo of the final line's, which holds the writes
            cw1h = cc.get("ephemeral_1h_input_tokens") or 0
            cw5m = cc["ephemeral_5m_input_tokens"] if "ephemeral_5m_input_tokens" in cc else max(0, cw - cw1h)
            ep = d.get("entrypoint")  # how Claude Code was started: "cli" interactive, "sdk-cli" for claude -p, "sdk-ts" ...
            key = f"cc:{m['id']}:{d.get('requestId')}" if m.get("id") else f"cc:u:{d.get('uuid')}"
            row = dict(id=key, path=str(path), source=SOURCE, ts=ts, project=project, session=session,
                       model=m.get("model"), sub=int(sub_path or bool(d.get("isSidechain"))),
                       input=u.get("input_tokens") or 0, output=u.get("output_tokens") or 0,
                       cache_read=u.get("cache_read_input_tokens") or 0,
                       cache_write_5m=cw5m, cache_write_1h=cw1h,
                       tier="fast" if u.get("speed") == "fast" else None,  # usage.speed: "fast" | "standard"
                       entrypoint=ep if isinstance(ep, str) and len(ep) <= 32 else None,  # only this value of the line is kept
                       tool=None, shell=None)
            tg, sh = tool_info(m.get("content"))
            row.update(tool=tg or "-", shell=sh)  # "-" = no tool call; NULL stays "not collected"
            # a message spans lines (one per content block): first tool_use wins, its command name with it
            first = (best[key]["tool"], best[key]["shell"]) if key in best else (None, None)
            if key not in best or row["output"] >= best[key]["output"]:
                best[key] = row
            best[key]["tool"], best[key]["shell"] = first if first[0] and first[0] != "-" else (row["tool"], row["shell"])
    return list(best.values()), end


def ingest(conn, cfg, verbose=False):
    stats = dict(files=0, parsed=0, skipped=0, lines=0, malformed=0, rows=0, notes=[])
    known = {p: (s, m) for p, s, m in conn.execute("SELECT path,size,mtime FROM files WHERE source=?", (SOURCE,))}
    host = config.host(cfg)
    for root in source_dirs(cfg):
        if not root.is_dir():
            stats["notes"].append(f"no data from claude: looked in {root}")
            continue
        for path in sorted(root.rglob("*.jsonl")):
            stats["files"] += 1
            st = path.stat()
            k = known.get(str(path))
            if k == (st.st_size, st.st_mtime):
                stats["skipped"] += 1
                continue
            # files.size = bytes already read. Logs are append-only, so a grown file is read from there on only
            # (a 1.8 GB session log was too slow to reread each run). shortcut: a file rewritten in place to a
            # larger size is not detected; reread it by deleting its files row.
            start = k[0] if k and st.st_size > k[0] else 0
            rows, end = parse_file(path, root, cfg["history_start"], stats, start)
            for r in rows:
                r["host"] = host
            with conn:  # one transaction per file
                if not start:
                    conn.execute("DELETE FROM usage WHERE path=?", (str(path),))
                store.upsert_usage(conn, rows)  # tail rows merge with earlier ones: higher output wins
                conn.execute("INSERT OR REPLACE INTO files VALUES(?,?,?,?)",
                             (str(path), SOURCE, end, st.st_mtime))
            stats["parsed"] += 1
            stats["rows"] += len(rows)
            if verbose:
                print(f"  claude {len(rows):5} rows  {path}")
    return stats
