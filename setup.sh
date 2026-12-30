#!/bin/sh
# Once per machine: a Python environment, and the user that the agent's code runs as.
set -eu
cd "$(dirname "$0")"
python3 -m venv .venv
.venv/bin/pip install torch numpy scipy matplotlib pyyaml "mcp>=2"
id aod-agent >/dev/null 2>&1 || sudo useradd --system --shell /usr/sbin/nologin aod-agent
command -v claude >/dev/null || echo "Install Claude Code and log in: https://claude.com/claude-code"
