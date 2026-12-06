"""OpenCode reader. Reads $XDG_DATA_HOME/opencode/opencode*.db (sqlite, mode=ro) or, before the database, the JSON
files under storage/message/<sessionID>/.

Only assistant messages: modelID, providerID, time, path.cwd and tokens {input, output, reasoning, cache {read, write}},
pulled out with json_extract so no other field is loaded. input is already net of cache; reasoning is billed as output.
v2.4+ writes session_message (type 'assistant', data.model {id, providerID}, same tokens/time) and session_v2 (directory);
its migration copies the message table across with the same ids, so both are read and an id counts once.
Never the part table (message text), sessions' titles, or the account/credential tables. message.cost is ignored:
rows are priced from prices.json.
"""
import json
import os
from pathlib import Path

from . import omp, reader

SOURCE = "opencode"
LABEL = "OpenCode"
QUERY = """
SELECT m.id, m.session_id, m.time_created, json_extract(m.data, '$.modelID'), json_extract(m.data, '$.providerID'),
       json_extract(m.data, '$.time.completed'), json_extract(m.data, '$.time.created'), json_extract(m.data, '$.path.cwd'),
       json_extract(m.data, '$.tokens.input'), json_extract(m.data, '$.tokens.output'),
       json_extract(m.data, '$.tokens.reasoning'), json_extract(m.data, '$.tokens.cache.read'),
       json_extract(m.data, '$.tokens.cache.write'), {directory}
FROM message m {join}
WHERE json_extract(m.data, '$.role') = 'assistant'
"""
QUERY_V2 = """
SELECT m.id, m.session_id, m.time_created, json_extract(m.data, '$.model.id'), json_extract(m.data, '$.model.providerID'),
       json_extract(m.data, '$.time.completed'), json_extract(m.data, '$.time.created'), NULL,
       json_extract(m.data, '$.tokens.input'), json_extract(m.data, '$.tokens.output'),
       json_extract(m.data, '$.tokens.reasoning'), json_extract(m.data, '$.tokens.cache.read'),
       json_extract(m.data, '$.tokens.cache.write'), {directory}
FROM session_message m {join}
WHERE m.type = 'assistant'
"""


def data_dir(cfg):
    dirs = cfg["sources"].get(SOURCE) or []
    if dirs:
        return Path(os.path.expanduser(dirs[0]))
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "opencode"


def found(cfg):
    return data_dir(cfg).is_dir()


def make_row(key, path, session, model, prov, ts, cwd, tokens, history_start):
    ts = reader.iso(ts)
    if not ts or ts < history_start:
        return None
    inp, out, rea, cr, cw = tokens
    if not any(reader.n(x) for x in tokens):
        return None  # an aborted or still-streaming reply
    return reader.row(SOURCE, key, path, ts, model, omp.provider(prov or "", model), reader.project_of(cwd), session,
                      input=inp, output=reader.n(out) + reader.n(rea), cache_read=cr, cache_write=cw)


def read_db(path, history_start):
    db = reader.open_ro(path)
    try:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        raw = []
        for table, query, sess in (("message", QUERY, "session"), ("session_message", QUERY_V2, "session_v2")):
            if table not in tables:
                continue
            raw += db.execute(query.format(directory="s.directory", join=f"LEFT JOIN {sess} s ON s.id = m.session_id")
                              if sess in tables and "directory" in reader.columns(db, sess)
                              else query.format(directory="NULL", join="")).fetchall()
    finally:
        db.close()
    rows = {}
    for mid, sid, created, model, prov, done, made, cwd, *tok, directory in raw:  # an id in both tables: message's row
        r = make_row(f"oc:{mid}", path, sid, model, prov, done or made or created, cwd or directory, tok, history_start)
        if r:
            rows.setdefault(r["id"], r)
    return list(rows.values())


def parse_json(path, history_start, stats):
    """One legacy storage/message/<session>/<message>.json file."""
    stats["lines"] += 1
    with open(path, encoding="utf-8", errors="replace") as f:
        try:
            d = json.load(f)
        except ValueError:
            stats["malformed"] += 1
            return []
    if not isinstance(d, dict) or d.get("role") != "assistant" or not isinstance(d.get("tokens"), dict):
        return []
    t, tm = d["tokens"], d.get("time") if isinstance(d.get("time"), dict) else {}
    cache = t.get("cache") if isinstance(t.get("cache"), dict) else {}
    r = make_row(f"oc:{d.get('id') or Path(path).stem}", path, d.get("sessionID"), d.get("modelID"), d.get("providerID"),
                 tm.get("completed") or tm.get("created"), (d.get("path") or {}).get("cwd") if isinstance(d.get("path"), dict) else None,
                 (t.get("input"), t.get("output"), t.get("reasoning"), cache.get("read"), cache.get("write")), history_start)
    return [r] if r else []


def ingest(conn, cfg, verbose=False):
    root, stats = data_dir(cfg), reader.new_stats()
    dbs = sorted(root.glob("opencode*.db")) if root.is_dir() else []
    for db in dbs:  # opencode.db, or opencode-<channel>.db for non-release channels
        reader.ingest_db(conn, cfg, SOURCE, db, read_db, verbose, stats)
    legacy = root / "storage" / "message"
    if not dbs and legacy.is_dir():  # the database imports this folder on first run: read one or the other, never both
        reader.ingest_files(conn, cfg, SOURCE, sorted(legacy.glob("*/*.json")), parse_json, verbose, stats)
    return stats

