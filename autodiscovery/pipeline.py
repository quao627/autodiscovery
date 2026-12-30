"""The whole pipeline: setup, train, test. Each step skips what an earlier run has already done."""
import time

from .agent import Agent
from .exam import run_exam
from .lab import Lab
from .research import run_research
from .spec import Spec
from .workspace import Workspace


def run_pipeline(spec_file, out, changes):
    log(f"1/3 setup: {out}")
    workspace = Workspace(out)
    if not workspace.spec.exists():
        workspace.create(case=spec_file.parent, spec=Spec.from_yaml(spec_file, changes))
    spec = Spec.from_json(workspace.spec)
    agent = Agent(spec.model, cwd=workspace.chat)

    log("2/3 train: the agent researches and writes a wiki")
    run_research(workspace, spec, agent)

    log("3/3 test: a fresh model predicts from the wiki, then the experiments are run")
    run_exam(workspace, spec, agent, Lab(workspace, spec))
    log(f"done: {workspace.report}")


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)
