"""The one client for the model. It calls Claude Code, always without Claude Code's own tools.

    work()   a long session in which the model uses the lab's tools
    ask()    one question, answered in a fixed format
"""
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent


class Agent:
    def __init__(self, model, cwd):
        self.model = model
        self.cwd = cwd  # Claude Code keeps conversations per folder, so every run needs its own

    def work(self, system, prompt, tool_server, transcript, seconds, resume=False):
        """Lets the model work until it stops by itself. Returns False if it failed or ran out of time.

        tool_server: the command that starts the MCP server. resume: continue the last conversation in this folder."""
        servers = json.dumps({"mcpServers": {"lab": {"command": tool_server[0], "args": tool_server[1:], "env": {"PYTHONPATH": str(ROOT)}}}})
        options = ["--mcp-config", servers, "--allowedTools", "mcp__lab", "--output-format", "stream-json", "--verbose"]
        if resume:
            options.append("--continue")
        with open(transcript, "a") as log:
            try:
                return self._claude(system, options, input=prompt, stdout=log, stderr=log, timeout=seconds).returncode == 0
            except subprocess.TimeoutExpired:
                return False

    def ask(self, system, prompt, schema, check, tries=6):
        """Returns an answer that fits the JSON schema and for which check(answer) raises no ValueError."""
        options = ["--output-format", "json", "--json-schema", json.dumps(schema), "--no-session-persistence"]
        for attempt in range(tries):
            reply = self._claude(system, options, input=prompt, capture_output=True)
            try:
                message = json.loads(reply.stdout)
                if isinstance(message, list):
                    message = message[-1]
                answer = message["structured_output"]
                check(answer)
                return answer
            except (ValueError, KeyError, TypeError) as error:
                print(f"no valid answer: {error!r} {reply.stdout[-200:]}", flush=True)
                time.sleep(30 * 2 ** attempt)
        raise SystemExit("The model gave no valid answer. Run the same command to try again.")

    def _claude(self, system, options, **kwargs):
        command = ["claude", "-p", "--model", self.model, "--system-prompt", system,
                   "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands", *options]
        env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC"))}
        env["MCP_TOOL_TIMEOUT"] = str(4 * 3600 * 1000)  # an experiment can take hours
        return subprocess.run(command, cwd=self.cwd, env=env, text=True, **kwargs)
