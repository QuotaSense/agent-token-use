# agent-token-use

agent-token-use reads the logs your AI coding agents already write on your machine and gives you their token use. It reads token counts only, never prompt text, replies or file contents. Nothing is sent anywhere.

QuotaSense uses this code to show you your usage. You can use it on its own as well.

## What you get

- A Python package, `agent_token_use`, with one reader per agent.
- A small shim (`config` and `store`) so the readers run on their own. It keeps rows in a local SQLite database.
- `agent-token-use`, a command that prints approx. token totals per agent from your local logs.

## Agents

Claude Code, Codex, Hermes and oh-my-pi are used and tested every day.

Also reads (newer, less tested): Aider, Amp, Antigravity, Cline, Codebuff, Continue, Copilot (CLI and VS Code), DeepSeek Harness, Goose, Grok, Junie, Kilo, OpenClaw, OpenCode, Pi, Qwen Code, ZCode. Their log formats can change without notice, so please report anything that reads wrong.

## Install

```
pip install agent-token-use
```

Python 3.10 or newer, no other dependencies.

## See your token use

```
agent-token-use
agent-token-use --since 2026-11-01
agent-token-use --agent claude --json
```

The audit reads your logs into a temporary database in memory and writes no files. Totals are approx. because each agent logs usage in its own way.

## Tests

```
python -m unittest discover -s tests
```

The test fixtures are made up. They hold no real prompts or logs.

## Not included

The QuotaSense app, forecasts, sync and licensing are not in this repository.

## Licence

MIT. See `LICENSE`.
