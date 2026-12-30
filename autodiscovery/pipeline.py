"""The whole pipeline: setup, train, test. Each step skips what an earlier run has already done."""
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from .agent import Agent
from .lab import Lab
from .spec import Spec, Workspace

PROMPTS = Path(__file__).parent.parent / "prompts"
CONTINUE = "Continue. You are done only when `finish` says so."
RESTART = "An earlier session was cut off. Your wiki and results are in the workspace: read them first."


def run_pipeline(spec_file, out, changes):
    log(f"1/3 setup: {out}")
    workspace = Workspace(out)
    if not workspace.spec.exists():
        workspace.create(case=spec_file.parent, spec=Spec.from_yaml(spec_file, changes))
    spec = Spec.from_json(workspace.spec)
    agent = Agent(spec.model, cwd=workspace.chat)

    log("2/3 train: the agent researches and writes a wiki")
    train(workspace, spec, agent)

    log("3/3 test: a fresh model predicts from the wiki, then the experiments are run")
    test(workspace, spec, agent, Lab(workspace, spec))
    log(f"done: {workspace.report}")


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


# ---- train

def train(workspace, spec, agent):
    """One agent follows prompts/research.md until its budget is spent, or for max_hours. Its product is the wiki."""
    system = (PROMPTS / "research.md").read_text()
    briefing = "\n\n".join([workspace.case.read_text(), spec.field_table(), f"Your budget is {spec.gpu_hours} GPU hours. Begin."])
    tool_server = [sys.executable, "-m", "autodiscovery.lab", str(workspace.root)]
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


# ---- test

@dataclass
class Question:
    group: str
    first: str    # names of the two conditions
    second: str


@dataclass
class Score:
    question: Question
    predicted: float    # difference between the two conditions
    actual: float


def test(workspace, spec, agent, lab):
    """A fresh model predicts experiments nobody has run, from the wiki alone. Then they are run.

    A question is a pair of conditions, and what counts is the difference between the two."""
    conditions, questions = draw_questions(spec)
    predictions = predict(workspace, spec, agent, conditions, questions)  # before anything is run
    truth = find_truth(workspace, lab, conditions)
    report = write_report(spec, conditions, questions, score(spec.metric, questions, predictions, truth))
    workspace.report.write_text(report)


def draw_questions(spec):
    """The same questions every time: they depend on the spec alone, never on a result."""
    test, rng = spec.test, random.Random(spec.test["seed"])
    conditions, questions = {}, []
    for group, options in test["groups"].items():
        for i in range(options["n"]):
            setting = test["settings"][i % len(test["settings"])]
            first = {name: rng.choice(values) for name, values in test["vary"].items()}
            second = dict(first)
            for name in rng.sample(list(first), options["change"]):
                second[name] = rng.choice([value for value in test["vary"][name] if value != first[name]])
            names = f"Q{len(conditions) + 1}", f"Q{len(conditions) + 2}"
            for name, recipe in zip(names, (first, second)):
                conditions[name] = spec.condition({**recipe, **setting, **test["always"]}, held_out=True)
            questions.append(Question(group, *names))
    return conditions, questions


def predict(workspace, spec, agent, conditions, questions):
    if workspace.answers.exists():
        return json.loads(workspace.answers.read_text())
    low, high = spec.metric.range
    hidden = {"code", "max_steps", *spec.test["always"]}  # the same for every condition
    lines = [f"{name}: " + json.dumps({k: v for k, v in condition.items() if k not in hidden}) for name, condition in conditions.items()]
    prompt = "\n\n".join([
        workspace.case.read_text(),
        "# The wiki", workspace.read_wiki(),
        f"# The experiments\nPredict {spec.metric.name} ({low} to {high}) for each condition.", "\n".join(lines),
        "Pairs: " + ", ".join(f"{q.first}/{q.second}" for q in questions),
    ])
    schema = {"type": "object", "additionalProperties": False, "required": list(conditions),
              "properties": {name: {"type": "number", "minimum": low, "maximum": high} for name in conditions}}

    def check(answer):
        for name in conditions:
            spec.metric.check(answer[name])

    answer = agent.ask((PROMPTS / "exam.md").read_text(), prompt, schema, check)
    workspace.answers.write_text(json.dumps(answer, indent=1))
    return answer


def find_truth(workspace, lab, conditions):
    """Runs every condition that has no result yet. Returns {name: result}."""
    truth = json.loads(workspace.truth.read_text()) if workspace.truth.exists() else {}
    missing = {name: c for name, c in conditions.items() if name not in truth or "error" in truth[name]}
    truth.update(lab.run_all(missing, workspace.exam_runs))
    workspace.truth.write_text(json.dumps(truth, indent=1))
    if failed := [name for name in conditions if "error" in truth[name]]:
        raise SystemExit(f"{failed} failed, see {workspace.truth}. Run the same command to try again.")
    return truth


def score(metric, questions, predictions, truth):
    """Leaves out questions where both runs sit at the highest value: there is no difference to predict."""
    scores = []
    for q in questions:
        a, b = truth[q.first][metric.name], truth[q.second][metric.name]
        if min(a, b) < metric.range[1]:
            scores.append(Score(q, metric.gap(predictions[q.first], predictions[q.second]), metric.gap(a, b)))
    return scores


def write_report(spec, conditions, questions, scores):
    name = spec.metric.name
    unit = f"log2({name}_1 / {name}_2)" if spec.metric.scale == "log" else f"{name}_1 - {name}_2"
    lines = ["# Test", "", f"Each question asks for {unit}. Error is the mean miss, next to the error of always answering \"no difference\".", "",
             "| questions | n | error | \"no difference\" | right direction |", "|---|---|---|---|---|"]
    for group in ["all", *spec.test["groups"]]:
        chosen = [s for s in scores if group in ("all", s.question.group)]
        if chosen:
            error = mean(abs(s.predicted - s.actual) for s in chosen)
            no_difference = mean(abs(s.actual) for s in chosen)
            direction = mean(s.predicted * s.actual > 0 for s in chosen)
            lines.append(f"| {group} | {len(chosen)} | {error:.2f} | {no_difference:.2f} | {direction:.0%} |")
    lines += ["", f"{len(questions) - len(scores)} questions left out: both runs sat at {name} = {spec.metric.range[1]}.", "",
              "| question | what differs | predicted | actual |", "|---|---|---|---|"]
    for s in scores:
        a, b = conditions[s.question.first], conditions[s.question.second]
        differs = ", ".join(f"{k}: {a[k]} / {b[k]}" for k in a if a[k] != b[k])
        lines.append(f"| {s.question.first}/{s.question.second} | {differs} | {s.predicted:+.2f} | {s.actual:+.2f} |")
    return "\n".join(lines) + "\n"
