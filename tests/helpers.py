"""Shared test config helper (not a test module)."""
import json
from pathlib import Path

from quotasense_readers import config


def load_config(d, **values):
    """Write d/config.json with `values` and load it."""
    p = Path(d) / "config.json"
    p.write_text(json.dumps(values))
    return config.load(p)


def no_logs_config(d, **values):
    """Config for host host-a whose Claude and Codex log dirs do not exist, so only the source under test has data."""
    none = str(Path(d) / "none")
    return load_config(d, host="host-a", history_start="2026-09-01", sources={"claude": [none], "codex": [none]}, **values)
