"""Minimal config shim: just what the readers read (history_start, sources, host id). Never writes a file."""
import copy
import hashlib
import json
import socket
from pathlib import Path

DEFAULTS = {
    "history_start": "2026-08-01",  # ignore log lines older than this (ISO date)
    "host": "",  # label for this machine; empty = the system host name
    "sources": {"claude": [], "codex": []},  # agent -> log dirs or files; an empty list = auto-detect
}


def load(path=None):
    """Defaults overlaid with the JSON file at `path`, when it exists."""
    cfg = copy.deepcopy(DEFAULTS)
    if path and Path(path).exists():
        with open(path, encoding="utf-8-sig") as f:
            cfg.update(json.load(f))
    cfg["_path"] = str(path) if path else ""
    return cfg


def hostname(cfg):
    return cfg.get("host") or socket.gethostname()


def name_id(name):
    """Stable id of a host name: "n-" and 8 hex characters, so rows carry no raw host name."""
    return "n-" + hashlib.sha256(("host:" + str(name)).encode()).hexdigest()[:8]


def host(cfg):
    return cfg.get("machine_id") or name_id(hostname(cfg))
