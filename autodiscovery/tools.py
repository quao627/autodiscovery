"""The agent's three tools: experiment, bash and finish. An MCP server that Claude Code starts by itself."""
import sys

import anyio
from mcp.server.mcpserver import MCPServer

from . import sandbox
from .lab import Lab
from .notebook import Notebook
from .spec import Spec
from .workspace import Workspace

MAX_WORDS = 10_000

EXPERIMENT = """Lock your predictions, train the conditions, and return the results next to the predictions.
conditions: 1 to 8, {{"A": {{field: value, ...}}, "B": {{...}}}}
hypotheses: at least 2, {{"short name": {{"claim": "...", "predictions": {{"A": {metric}, "B": {metric}}}}}, ...}}"""


def build_server(workspace, spec):
    notebook = Notebook(workspace, spec, Lab(workspace, spec))
    server = MCPServer("lab")

    @server.tool(description=EXPERIMENT.format(metric=spec.metric.name))
    async def experiment(question: str, hypotheses: dict[str, dict], conditions: dict[str, dict]) -> str:
        try:
            return await anyio.to_thread.run_sync(notebook.experiment, question, hypotheses, conditions)
        except (ValueError, KeyError, TypeError) as error:
            return f"Not run: {error}"

    @server.tool()
    async def bash(command: str, timeout_seconds: int = 300) -> str:
        """Run a shell command in your workspace. CPU only, no internet, at most 1200 seconds."""
        return await anyio.to_thread.run_sync(run_bash, workspace, command, timeout_seconds)

    @server.tool()
    async def finish() -> str:
        """End the session."""
        if problem := unfinished(workspace, spec, notebook):
            return problem
        workspace.finished.touch()
        return "Done. Stop here."

    return server


def run_bash(workspace, command, seconds):
    mounts = [
        sandbox.Mount(workspace.work, "work", writable=True),
        sandbox.Mount(workspace.code, "work/code"),
        sandbox.Mount(workspace.results, "work/results"),
    ]
    code, output = sandbox.run(command, mounts, seconds=min(max(seconds, 1), 1200))
    return output if code == 0 else f"{output}\n[exit code {code}]"


def unfinished(workspace, spec, notebook):
    """Why the agent may not stop yet, or None."""
    left = notebook.hours_left()
    if left > 0.05 * spec.gpu_hours:
        return f"{left:.2f} GPU hours are left. Use them on the weakest claim in your wiki, or on a question you have not asked."
    words = len(workspace.read_wiki().split())
    if not (workspace.wiki / "index.md").exists() or not 100 <= words <= MAX_WORDS:
        return f"The wiki has {words} words. It needs an index.md, and 100 to {MAX_WORDS} words."


if __name__ == "__main__":
    workspace = Workspace(sys.argv[1])
    build_server(workspace, Spec.from_json(workspace.spec)).run()
