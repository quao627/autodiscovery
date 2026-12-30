"""Everything the agent does with this machine: it trains (Lab), keeps records (Notebook), and offers the agent three tools."""
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from queue import Queue

import anyio
from mcp.server.mcpserver import MCPServer

from . import sandbox
from .spec import Spec, Workspace

MAX_WORDS = 10_000

EXPERIMENT = """Lock your predictions, train the conditions, and return the results next to the predictions.
conditions: 1 to 8, {{"A": {{field: value, ...}}, "B": {{...}}}}
hypotheses: at least 2, {{"short name": {{"claim": "...", "predictions": {{"A": {metric}, "B": {metric}}}}}, ...}}"""


class Lab:
    """Trains conditions on the GPUs, for the agent's experiments and for the test alike."""

    def __init__(self, workspace, spec):
        self.workspace, self.spec = workspace, spec
        self.free_gpus = Queue()  # a GPU is listed once for every run it can take at the same time
        for gpu in spec.gpus * spec.runs_per_gpu:
            self.free_gpus.put(gpu)

    def run_all(self, conditions, folder):
        """{name: condition} -> {name: result}, as many at once as the GPUs allow."""
        with ThreadPoolExecutor(max_workers=len(self.spec.gpus) * self.spec.runs_per_gpu) as pool:
            results = pool.map(lambda name: self.run(conditions[name], folder / name), conditions)
            return dict(zip(conditions, results))

    def run(self, condition, folder):
        """Runs the case's train.py. Returns what it wrote to result.json, or {"error": ...}; always with gpu_seconds."""
        folder.mkdir(parents=True, exist_ok=True)
        folder.chmod(0o777)
        condition_file = folder.with_suffix(".json")
        condition_file.write_text(json.dumps(condition))
        mounts = [
            sandbox.Mount(folder, "work", writable=True),
            sandbox.Mount(self.workspace.cache, "cache", writable=True),
            sandbox.Mount(self.workspace.code / "train.py", "train.py"),
            sandbox.Mount(condition_file, "condition.json"),
        ]
        gpu = self.free_gpus.get()
        start = time.time()
        try:
            code, output = sandbox.run("python3 /home/train.py /home/condition.json /home/work", mounts, seconds=60 * self.spec.max_minutes, gpu=gpu)
        finally:
            self.free_gpus.put(gpu)
        seconds = time.time() - start

        result = self._read_result(folder / "result.json", code)
        if result is None:
            result = {"error": f"exit code {code} after {seconds:.0f}s (limit {self.spec.max_minutes} min)\n{output[-1500:]}"}
        return {**result, "gpu_seconds": round(seconds / self.spec.runs_per_gpu, 1)}

    def _read_result(self, file, code):
        """None if there is no valid result. The agent's code ran in this folder, so do not trust the file or follow links."""
        if code != 0 or file.is_symlink():
            return None
        try:
            result = json.loads(file.read_text())
            self.spec.metric.check(result[self.spec.metric.name])
            return result
        except (OSError, ValueError, KeyError, TypeError):
            return None


class Notebook:
    """The agent's experiments. Predictions are written down before a run, and the agent can never change them.

    results/E001/plan.json      question, hypotheses with predictions, conditions: written before the run
    results/E001/results.json   what came out: written after it
    results/E001/<condition>/   files left by the training code
    """

    def __init__(self, workspace, spec, lab):
        self.folder, self.spec, self.metric, self.lab = workspace.results, spec, spec.metric, lab

    def experiment(self, question, hypotheses, conditions):
        """Checks, locks, runs. Returns a table for the agent, or raises ValueError if the experiment is refused."""
        if self.hours_left() <= 0:
            raise ValueError("the GPU budget is spent. Complete the wiki and call finish")
        conditions = self._check_conditions(conditions)
        self._check_hypotheses(hypotheses, conditions)

        number = len(list(self.folder.glob("E*"))) + 1
        folder = self.folder / f"E{number:03d}"
        folder.mkdir()
        plan = dict(question=question, hypotheses=hypotheses, conditions=conditions)
        (folder / "plan.json").write_text(json.dumps(plan, indent=1))
        results = self.lab.run_all(conditions, folder)
        (folder / "results.json").write_text(json.dumps(results, indent=1))
        return self._table(folder.name, hypotheses, results)

    def hours_left(self):
        seconds = sum(result["gpu_seconds"] for file in self.folder.glob("E*/results.json") for result in json.loads(file.read_text()).values())
        return self.spec.gpu_hours - seconds / 3600

    def _check_conditions(self, conditions):
        if not 1 <= len(conditions) <= 8 or not all(re.fullmatch(r"\w{1,24}", name) for name in conditions):
            raise ValueError("give 1 to 8 conditions, named with letters, digits and _")
        return {name: self.spec.condition(values) for name, values in conditions.items()}

    def _check_hypotheses(self, hypotheses, conditions):
        if len(hypotheses) < 2:
            raise ValueError("give at least two rival hypotheses")
        for name, hypothesis in hypotheses.items():
            if set(hypothesis["predictions"]) != set(conditions):
                raise ValueError(f"hypothesis {name!r} needs one prediction for every condition")
            for value in hypothesis["predictions"].values():
                self.metric.check(value)
        predictions = [h["predictions"] for h in hypotheses.values()]
        furthest = max(abs(self.metric.gap(a[name], b[name])) for name in conditions for a in predictions for b in predictions)
        if furthest < self.metric.differ:
            raise ValueError("your hypotheses predict the same outcome, so this run cannot tell them apart")

    def _table(self, experiment, hypotheses, results):
        metric = self.metric
        header = ["condition", metric.name, *metric.show, *hypotheses]
        rows, failed = [], []
        for name, result in results.items():
            if "error" in result:
                failed.append(f"{name} failed: {result['error']}")
                continue
            actual = result[metric.name]
            misses = [f"{h['predictions'][name]:g} ({metric.gap(h['predictions'][name], actual):+.2f})" for h in hypotheses.values()]
            rows.append([name, actual, *(result[key] for key in metric.show), *misses])
        table = ["| " + " | ".join(map(str, row)) + " |" for row in [header, ["---"] * len(header), *rows]]
        brackets = "log2(predicted / actual)" if metric.scale == "log" else "predicted - actual"
        note = f"In brackets: {brackets}. Files are in results/{experiment}/. {max(0, self.hours_left()):.2f} GPU hours left."
        return "\n".join([f"## {experiment}", *table, *failed, note])


# ---- the tools: an MCP server that Claude Code starts by itself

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
