"""The agent's only contact with the machine. Started by Claude Code: python -m aod.mcp_server CAMPAIGN_DIR RUN_ID"""
import json, math, sys, time
from pathlib import Path
import anyio
from mcp.server.mcpserver import MCPServer
from . import sandbox, wiki
from .ledger import Ledger
from .task import Task, fmt


class Session:
    def __init__(self, camp, run_id):
        self.camp, self.run_id = Path(camp), run_id
        self.cfg = json.loads((self.camp / "config.json").read_text())
        self.task = Task(self.cfg)
        self.metric = self.task.metric
        self.led = Ledger(self.camp / "ledger.db")
        self.dir = self.camp / run_id
        self.work = self.dir / "work"
        self.arm = self.led.run(run_id)["arm"]

    # -- experiments
    def validate(self, question, hypotheses, expect, conditions):
        if not question.strip():
            raise ValueError("state the question")
        if not 1 <= len(conditions) <= self.cfg["max_conditions"]:
            raise ValueError(f"an experiment has 1 to {self.cfg['max_conditions']} conditions")
        conds = [self.task.normalise(c) for c in conditions]
        names = [c["name"] for c in conds]
        if len(set(names)) != len(names) or not all(n.replace("_", "").replace("-", "").isalnum() and len(n) <= 24 for n in names):
            raise ValueError("condition names must be unique, at most 24 letters, digits, - or _")
        if len(hypotheses) < 2:
            raise ValueError("give at least two rival hypotheses")
        hs, low = [], self.metric["min"]
        for h in hypotheses:
            pred = h.get("predicted", {})
            if not h.get("name") or not h.get("claim") or set(pred) != set(names):
                raise ValueError("each hypothesis needs name, claim, and predicted with one number for every condition name")
            top = {c["name"]: self.task.top(c) for c in conds}
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and low <= v <= top[k] for k, v in pred.items()):
                raise ValueError(f"predicted {self.metric['name']} must be between {low} and {self.metric['max']}")
            hs.append(dict(name=str(h["name"]), claim=str(h["claim"]), predicted={k: float(v) for k, v in pred.items()}))
        if len({h["name"] for h in hs}) != len(hs):
            raise ValueError("hypothesis names must be unique")
        if expect not in {h["name"] for h in hs}:
            raise ValueError("expect must name the hypothesis you believe most")
        spread = max(abs(self.task.gap(a["predicted"][n], b["predicted"][n])) for n in names for a in hs for b in hs)
        if spread < self.metric["separate"]:
            raise ValueError(f"your hypotheses predict the same thing (within {self.task.miss(self.metric['separate'])}) everywhere, so this run cannot separate them")
        return dict(question=question, hypotheses=hs, expect=expect, conditions=conds)

    def submit(self, **kw):
        spec = self.validate(**kw)
        need = sum(self.task.seconds(c) for c in spec["conditions"]) / self.cfg["slots_per_gpu"]
        n = self.led.submit(self.run_id, spec, need, self.cfg["max_in_flight"])
        return f"E{n:03d} queued; predictions locked. " + self.budget_line()

    def budget_line(self):
        r = self.led.run(self.run_id)
        live = sum(e["status"] in ("queued", "running") for e in self.led.experiments(self.run_id))
        return f"Budget: {(r['budget_s'] - r['used_s']) / 3600:.2f} of {r['budget_s'] / 3600:.2f} GPU hours free; {live} in flight."

    def errors(self):
        """Miss of the hypothesis the agent believed, oldest first."""
        return [abs(self.task.gap(next(h for h in e["spec"]["hypotheses"] if h["name"] == e["spec"]["expect"])["predicted"][k], r[self.metric["name"]]))
                for e in self.led.experiments(self.run_id) if e["status"] == "done" for k, r in e["result"].items()]

    def record_line(self):
        errs = self.errors()
        if not errs:
            return "No predictions checked yet."
        f = lambda x: self.task.miss(sorted(x)[len(x) // 2])
        return f"Your record: {len(errs)} predictions checked; median miss {f(errs)} overall, {f(errs[-12:])} over the last {len(errs[-12:])}."

    def show(self, e):
        if e["status"] == "failed":
            who = f"failed in your code (cost {e['charged'] / 3600:.3f} GPU hours)" if e["charged"] else "failed on our side and was not charged"
            return f"E{e['n']:03d} {who}: {e['result']['error'][-1200:]}"
        s, out = e["spec"], [f"## E{e['n']:03d}: {e['spec']['question']}", f"Cost {e['charged'] / 3600:.3f} GPU hours. Files in results/E{e['n']:03d}/."]
        hs, name, show = s["hypotheses"], self.metric["name"], self.metric["show"]
        out.append("| " + " | ".join(["condition", name, *show]) + " | " + " | ".join(h["name"] + (" (expected)" if h["name"] == s["expect"] else "") for h in hs) + " |")
        out.append("|---" * (2 + len(show) + len(hs)) + "|")
        for k, r in e["result"].items():
            out.append(f"| {k} | {fmt(r[name])} | " + "".join(f"{r[x]} | " for x in show) +
                       " | ".join(f"{fmt(h['predicted'][k])} ({self.task.gap(h['predicted'][k], r[name]):+.2f})" for h in hs) + " |")
        out.append("In brackets: " + ("log2(predicted / actual); 0 is perfect, +1 means twice too high." if self.task.log else "predicted - actual."))
        return "\n".join(out)

    def collect(self):
        out = []
        for e in self.led.experiments(self.run_id):
            if e["status"] in ("done", "failed") and not e["shown"]:
                out.append(self.show(e)); self.led.mark_shown(self.run_id, e["n"])
                if e["n"] % 8 == 0:
                    out.append("---\n**Checkpoint.** Reread your goal:\n\n" + (self.dir / "goal.md").read_text() +
                               "\nWhat do you now believe, and which result would change your mind? Is your next experiment the most useful one for this goal? Bring the wiki up to date.")
        return out

    # -- ending
    def try_finish(self):
        r, es = self.led.run(self.run_id), self.led.experiments(self.run_id)
        if self.arm != "memory":
            if any(e["status"] in ("queued", "running") for e in es):
                return False, "Experiments are still in flight. Wait for them."
            left = 1 - r["used_s"] / r["budget_s"]
            if left > 0.05 and time.time() - r["created"] < 3600 * self.cfg["wall_hours"]:
                return False, f"{100 * left:.0f}% of your GPU budget is left. Use it: test the weakest claim in your wiki, or a question you have not asked. You can finish below 5%."
        problems = wiki.lint(self.work / "wiki", [e["n"] for e in es if e["status"] == "done"], self.cfg["wiki_max_words"], self.arm != "memory")
        if problems:
            return False, "Fix the wiki first:\n- " + "\n- ".join(problems)
        wiki.freeze(self.work / "wiki", self.dir / "wiki_final")
        self.led.finish(self.run_id)
        return True, "Accepted. The session is over; stop here."


def serve(s):
    app = MCPServer("lab")

    @app.tool()
    async def bash(command: str, timeout_seconds: int = 300) -> str:
        """Run a shell command in your workspace (CPU only, no internet). At most 1200 seconds. Long output is cut in the middle."""
        code, out = await anyio.to_thread.run_sync(lambda: sandbox.run(s.work, command, timeout_seconds))
        return out + ("" if code == 0 else f"\n[exit code {code}]")

    @app.tool()
    async def finish() -> str:
        """Check the wiki and end the session."""
        return s.try_finish()[1]

    if s.arm == "memory":
        return app

    ids = [c["name"] for c in s.cfg["example"]]
    lo, hi = s.metric["min"], min(s.task.top(s.task.normalise(c)) for c in s.cfg["example"])
    example = {"name": "short name", "claim": "...", "predicted": {n: round(lo + (hi - lo) * (i + 1) / 10) for i, n in enumerate(ids)}}

    @app.tool(description=f"""Queue one experiment of 1 to {s.cfg["max_conditions"]} conditions. Predictions are locked now.
        hypotheses: at least two of {json.dumps(example)}, with one predicted {s.metric["name"]} per condition name.
        expect: name of the hypothesis you believe most.
        conditions: e.g. {json.dumps(s.cfg["example"])}""")
    async def submit_experiment(question: str, hypotheses: list[dict], expect: str, conditions: list[dict]) -> str:
        try:
            return s.submit(question=question, hypotheses=hypotheses, expect=expect, conditions=conditions)
        except ValueError as e:
            return f"Not submitted: {e}"

    @app.tool()
    async def wait_for_results(timeout_minutes: float = 20) -> str:
        """Block until at least one new experiment finishes (or the timeout, at most 25 minutes), then show predictions next to results."""
        end = time.time() + 60 * min(max(timeout_minutes, 0), 25)
        while True:
            out = s.collect()
            if out:
                return "\n\n".join(out + [s.budget_line(), s.record_line()])
            if not any(e["status"] in ("queued", "running") for e in s.led.experiments(s.run_id)):
                return "Nothing is in flight. " + s.budget_line()
            if time.time() > end:
                return "Nothing new yet. " + s.budget_line()
            await anyio.sleep(2)

    @app.tool()
    async def status() -> str:
        """Budget, prediction record, and a one-line list of all experiments."""
        rows = [f"E{e['n']:03d} [{e['status']}] {e['spec']['question']}" for e in s.led.experiments(s.run_id)]
        return "\n".join([s.budget_line(), s.record_line(), *rows])

    return app


if __name__ == "__main__":
    serve(Session(*sys.argv[1:3])).run()
