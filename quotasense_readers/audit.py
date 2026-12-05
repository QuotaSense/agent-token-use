"""Audit CLI: print per-agent token totals from the local logs of the agents found on this machine.

Read-only. Logs are parsed into a throwaway in-memory database; nothing is written and nothing leaves the machine.
    quotasense-audit [--since YYYY-MM-DD] [--agent NAME ...] [--json]
"""
import argparse
import json
import sys

from . import (aider, amp, antigravity, claude, cline, codebuff, codex, config, continue_dev, copilot, copilot_vscode, dsh,
               goose, grok, hermes, junie, kilo, omp, openclaw, opencode, pi, qwen, store, zcode)

READERS = {m.__name__.rsplit(".", 1)[-1]: m for m in (
    claude, codex, aider, amp, antigravity, cline, codebuff, continue_dev, copilot, copilot_vscode, dsh, goose, grok,
    hermes, junie, kilo, omp, openclaw, opencode, pi, qwen, zcode)}
FIELDS = ("input", "output", "cache_read", "cache_write_5m", "cache_write_1h")


def audit(cfg, agents=None):
    """{agent: {rows, input, output, ...}} for every reader that found rows; a reader that fails is reported, not fatal."""
    conn = store.connect(":memory:")
    errors = {}
    for name, mod in READERS.items():
        if agents and name not in agents:
            continue
        try:
            mod.ingest(conn, cfg)
        except Exception as e:  # one unreadable agent must not hide the others
            errors[name] = f"{type(e).__name__}: {e}"
    totals = {}
    for src, n, *sums in conn.execute(
            f"SELECT source, COUNT(*), {','.join(f'SUM({f})' for f in FIELDS)} FROM usage GROUP BY source ORDER BY source"):
        totals[src] = dict(rows=n, **dict(zip(FIELDS, sums)))
    return totals, errors


def main(argv=None):
    ap = argparse.ArgumentParser(prog="quotasense-audit", description=__doc__.split("\n\n")[0])
    ap.add_argument("--since", default="1970-01-01", help="ignore log lines before this date (default %(default)s)")
    ap.add_argument("--agent", action="append", choices=sorted(READERS), help="only this agent (repeatable)")
    ap.add_argument("--json", action="store_true", help="print JSON")
    a = ap.parse_args(argv)
    cfg = config.load()
    cfg["history_start"] = a.since
    totals, errors = audit(cfg, a.agent)
    if a.json:
        print(json.dumps(dict(totals=totals, errors=errors), indent=2))
    elif not totals:
        print("No agent logs found.")
    else:
        print(f"{'agent':14}{'rows':>8}{'input':>14}{'output':>14}{'cache read':>16}{'cache write':>14}")
        for s, t in totals.items():
            print(f"{s:14}{t['rows']:>8}{t['input']:>14,}{t['output']:>14,}{t['cache_read']:>16,}"
                  f"{t['cache_write_5m'] + t['cache_write_1h']:>14,}")
    for name, e in errors.items():
        print(f"{name}: skipped ({e})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
