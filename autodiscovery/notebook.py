"""The agent's experiments. Predictions are written down before a run, and the agent can never change them.

    results/E001/plan.json      question, hypotheses with predictions, conditions: written before the run
    results/E001/results.json   what came out: written after it
    results/E001/<condition>/   files left by the training code
"""
import json
import re


class Notebook:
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
