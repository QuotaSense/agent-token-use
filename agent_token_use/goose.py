"""Goose (Block) reader. Reads <goose data dir>/sessions/sessions.db read-only (sqlite mode=ro).

Table usage_ledger: one row per provider call (model, input/output/cache read/cache write tokens, created_timestamp).
Goose's input_tokens include cache reads and writes, so they are subtracted. sessions.working_dir names the project
and sessions.provider_name the provider. Never the messages table (content_json), recipes, prompts or names.
A db from before usage_ledger gives one cumulative row per session (accumulated_* columns), Hermes-style.
ledger.cost is ignored: rows are priced from prices.json.
"""
import os
from pathlib import Path

from . import omp, reader

SOURCE = "goose"
LABEL = "Goose"
LEDGER = """
SELECT u.id, u.session_id, u.created_timestamp, COALESCE(u.model, json_extract(s.model_config_json, '$.model_name')),
       s.provider_name, s.working_dir, u.input_tokens, u.output_tokens, u.cache_read_tokens, u.cache_write_tokens
FROM usage_ledger u LEFT JOIN sessions s ON s.id = u.session_id
"""
TOTALS = """
SELECT 'total', id, updated_at, json_extract(model_config_json, '$.model_name'), {prov}, working_dir,
       accumulated_input_tokens, accumulated_output_tokens, {cache}
FROM sessions
"""


def candidates():
    home = Path.home()
    out = [Path(os.environ.get("XDG_DATA_HOME") or home / ".local" / "share") / "goose",
           home / "Library" / "Application Support" / "goose", home / "Library" / "Application Support" / "Block.goose"]
    if os.environ.get("APPDATA"):
        out += [Path(os.environ["APPDATA"]) / "Block" / "goose" / "data", Path(os.environ["APPDATA"]) / "goose"]
    return out


def db_paths(cfg):
    dirs = cfg["sources"].get(SOURCE)
    if dirs:
        return [Path(os.path.expanduser(d)) for d in dirs]
    root = os.environ.get("GOOSE_PATH_ROOT")
    bases = [Path(root) / "data"] if root else candidates()
    return [b / "sessions" / "sessions.db" for b in bases]


def found(cfg):
    return any(p.is_file() for p in db_paths(cfg))


def read_rows(path, history_start):
    db = reader.open_ro(path)
    try:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "usage_ledger" in tables:
            raw = db.execute(LEDGER).fetchall()
        else:
            cols = reader.columns(db, "sessions")
            cache = "accumulated_cache_read_tokens, accumulated_cache_write_tokens" \
                if "accumulated_cache_read_tokens" in cols else "0, 0"
            raw = db.execute(TOTALS.format(prov="provider_name" if "provider_name" in cols else "NULL", cache=cache)).fetchall()
    finally:
        db.close()
    rows = []
    for rid, sid, ts, model, prov, cwd, inp, out, cr, cw in raw:
        ts = reader.iso(ts)
        if not ts or ts < history_start or not (reader.n(inp) or reader.n(out)):
            continue
        cr, cw = reader.n(cr), reader.n(cw)
        rows.append(reader.row(SOURCE, f"gs:{sid}:{rid}", path, ts, model, omp.provider(prov or "", model),
                               reader.project_of(cwd), sid, input=max(0, reader.n(inp) - cr - cw), output=out,
                               cache_read=cr, cache_write=cw))
    return rows


def ingest(conn, cfg, verbose=False):
    stats = reader.new_stats()
    for p in db_paths(cfg):
        if p.is_file():  # Goose not installed here: quiet
            reader.ingest_db(conn, cfg, SOURCE, p, read_rows, verbose, stats)
    return stats
