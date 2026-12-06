"""ZCode (Z.ai's coding agent) reader, read-only. Reads the SQLite usage ledger <root>/cli/db/db.sqlite under $ZCODE_HOME
(comma-separated roots) or ~/.zcode, opened with mode=ro.

ZCode records no cost per request: rows keep tokens and model, and cost comes from prices.json by model like every agent
(a GLM model is priced; a custom provider's model only when prices.json lists it). Only rows with status 'completed' count.
provider = z-ai for Z.ai's own plans (and a GLM model with no provider recorded), else the model's maker, else unknown.
Never read: the session title, message or any content column.

UNTESTED: ZCode is not installed here; the fixtures are synthetic.
Schema source: ccusage's ZCode reader (https://github.com/ccusage/ccusage, MIT; docs/guide/zcode and rust/adapters/zcode;
read 2026-12-05). Its knowledge of the format, none of its code.
ASSUMED SCHEMA (not checked against a real install). A db without these columns is skipped; the optional ones may be absent.
  model_usage(id, session_id, started_at (epoch ms), model_id, status, input_tokens (includes both cache counts),
              output_tokens, [cache_creation_input_tokens], [cache_read_input_tokens], [computed_total_tokens], [provider_id])
  session(id, directory)
Z.ai providers: zai, z.ai, zai-coding-plan, builtin:zai-coding-plan, builtin:bigmodel-coding-plan, account:zai-*, builtin:zai-*.
A custom provider is a UUID. The ledger can grow while ZCode runs: a row not yet completed is read next time.
"""
import os
from pathlib import Path

from . import reader, store

SOURCE = "zcode"
LABEL = "ZCode"
PROVIDER = "z-ai"
ZAI = ("zai", "z.ai", "zai-coding-plan", "builtin:zai-coding-plan", "builtin:bigmodel-coding-plan")
REQUIRED = {"id", "session_id", "started_at", "model_id", "status", "input_tokens", "output_tokens"}


def dbs(cfg):
    dirs = cfg["sources"].get(SOURCE) or [d.strip() for d in (os.environ.get("ZCODE_HOME") or "").split(",") if d.strip()] \
        or [str(Path.home() / ".zcode")]
    return [Path(os.path.expanduser(d)) / "cli" / "db" / "db.sqlite" for d in dirs]


def found(cfg):
    return any(p.is_file() for p in dbs(cfg))


def provider(provider_id, model):
    """Z.ai's own plans bill as z-ai; any other provider (a UUID) by the model's maker (a GLM model is z-ai's)."""
    p = (provider_id or "").strip().lower()
    if p in ZAI or p.startswith(("account:zai-", "builtin:zai-")):
        return PROVIDER
    return store.provider_for_model(model)


def read_rows(path, history_start):
    db = reader.open_ro(path)
    try:
        usage, sess = reader.columns(db, "model_usage"), reader.columns(db, "session")
        if not REQUIRED <= usage or not {"id", "directory"} <= sess:
            return []

        def c(name):
            return f"m.{name}" if name in usage else "NULL"
        raw = db.execute(f"""SELECT m.id, m.session_id, m.started_at, m.model_id, m.input_tokens, m.output_tokens,
            {c('cache_creation_input_tokens')}, {c('cache_read_input_tokens')}, {c('provider_id')}, s.directory
            FROM model_usage m LEFT JOIN session s ON s.id = m.session_id WHERE m.status = 'completed'""").fetchall()
    finally:
        db.close()
    rows = []
    for rid, sid, started, model, inp, out, cw, cr, prov, cwd in raw:
        ts = reader.iso(started)
        if not ts or ts < history_start or not rid or not sid or not isinstance(model, str) or not model.strip():
            continue
        cr = min(reader.n(cr), reader.n(inp))
        cw = min(reader.n(cw), reader.n(inp) - cr)
        r = reader.row(SOURCE, f"zc:{rid}", path, ts, model.strip(), provider(prov, model), reader.project_of(cwd), str(sid),
                       input=reader.n(inp) - cr - cw, output=out, cache_read=cr, cache_write=cw)
        if r["input"] or r["output"] or r["cache_read"] or r["cache_write_5m"]:
            rows.append(r)
    return rows


def ingest(conn, cfg, verbose=False):
    stats = reader.new_stats()
    for p in dbs(cfg):
        if p.is_file():
            reader.ingest_db(conn, cfg, SOURCE, p, read_rows, verbose, stats)
    return stats
