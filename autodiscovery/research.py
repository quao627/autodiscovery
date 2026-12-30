"""Step 2, train: one agent follows prompts/research.md until its budget is spent. Its product is the wiki."""
import sys
import time
from pathlib import Path

PROMPT = Path(__file__).parent.parent / "prompts" / "research.md"
CONTINUE = "Continue. You are done only when `finish` says so."
RESTART = "An earlier session was cut off. Your wiki and results are in the workspace: read them first."


def run_research(workspace, spec, agent):
    """Returns when the agent has finished, or after max_hours with the wiki as it is then."""
    system = PROMPT.read_text()
    briefing = "\n\n".join([workspace.case.read_text(), spec.field_table(), f"Your budget is {spec.gpu_hours} GPU hours. Begin."])
    tool_server = [sys.executable, "-m", "autodiscovery.tools", str(workspace.root)]
    deadline = workspace.spec.stat().st_mtime + 3600 * spec.max_hours

    failures = 0  # in a row
    while not workspace.finished.exists() and time.time() < deadline:
        started_before = workspace.transcript.exists()
        resume = started_before and failures < 3  # if resuming keeps failing, start a new conversation
        if resume:
            prompt = CONTINUE
        elif started_before:
            prompt = f"{briefing}\n\n{RESTART}"
        else:
            prompt = briefing

        if agent.work(system, prompt, tool_server, workspace.transcript, deadline - time.time(), resume):
            failures = 0
        else:
            failures += 1
            wait = min(60 * 2 ** failures, 1800)  # a rate limit or an outage: try again later
            time.sleep(max(0, min(wait, deadline - time.time())))
