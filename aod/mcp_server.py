"""The agent's only contact with the machine. Started by Claude Code: python -m aod.mcp_server CAMPAIGN_DIR RUN_ID"""
import importlib, json, math, sys, time
from pathlib import Path
import anyio
from mcp.server.mcpserver import MCPServer
from . import sandbox, wiki
from .ledger import Ledger


class Session:
    def __init__(self, camp, run_id):
        self.camp, self.run_id = Path(camp), run_id
        self.cfg = json.loads((self.camp / "config.json").read_text())
        self.space = importlib.import_module(f"tasks.{self.cfg['name']}.space")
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
        conds = [self.space.normalise(c) for c in conditions]
        names = [c["name"] for c in conds]
        if len(set(names)) != len(names) or not all(n.replace("_", "").replace("-", "").isalnum() and len(n) <= 24 for n in names):
            raise ValueError("condition names must be unique, at most 24 letters, digits, - or _")
        if len(hypotheses) < 2:
            raise ValueError("give at least two rival hypotheses")
        hs = []
        for h in hypotheses:
            pred = h.get("predicted_G", {})
            if not h.get("name") or not h.get("claim") or set(pred) != set(names):
                raise ValueError("each hypothesis needs name, claim, and predicted_G with one number for every condition name")
            caps = {c["name"]: c["max_steps"] for c in conds}
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 100 <= v <= caps[k] for k, v in pred.items()):
                raise ValueError("predicted_G must be between 100 and max_steps (use max_steps for 'no seed groks')")
            hs.append(dict(name=str(h["name"]), claim=str(h["claim"]), predicted_G={k: float(v) for k, v in pred.items()}))
        if len({h["name"] for h in hs}) != len(hs):
            raise ValueError("hypothesis names must be unique")
        if expect not in {h["name"] for h in hs}:
            raise ValueError("expect must name the hypothesis you believe most")
        spread = max(abs(math.log2(a["predicted_G"][n] / b["predicted_G"][n])) for n in names for a in hs for b in hs)
        if spread < 0.2:
            raise ValueError("your hypotheses predict the same thing (within 15%) everywhere, so this run cannot separate them")
        return dict(question=question, hypotheses=hs, expect=expect, conditions=conds)

    def submit(self, **kw):
        spec = self.validate(**kw)
        need = sum(self.space.estimate_seconds(c) for c in spec["conditions"]) / self.cfg["slots_per_gpu"]
        n = self.led.submit(self.run_id, spec, need, self.cfg["max_in_flight"])
        return f"E{n:03d} queued; predictions locked. " + self.budget_line()

    def budget_line(self):
        r = self.led.run(self.run_id)
        live = sum(e["status"] in ("queued", "running") for e in self.led.experiments(self.run_id))
        return f"Budget: {(r['budget_s'] - r['used_s']) / 3600:.2f} of {r['budget_s'] / 3600:.2f} GPU hours free; {live} in flight."

    def errors(self):
        """|log2(predicted/actual)| of the hypothesis the agent believed, oldest first."""
        return [abs(math.log2(next(h for h in e["spec"]["hypotheses"] if h["name"] == e["spec"]["expect"])["predicted_G"][k] / r["G"]))
                for e in self.led.experiments(self.run_id) if e["status"] == "done" for k, r in e["result"].items()]

    def record_line(self):
        errs = self.errors()
        if not errs:
            return "No predictions checked yet."
        f = lambda x: f"{100 * (2 ** (sorted(x)[len(x) // 2]) - 1):.0f}%"
        return f"Your record: {len(errs)} predictions checked; median miss {f(errs)} overall, {f(errs[-12:])} over the last {len(errs[-12:])}."

    def show(self, e):
        if e["status"] == "failed":
            return f"E{e['n']:03d} failed on our side and was not charged: {e['result']['error'][-300:]}"
        s, out = e["spec"], [f"## E{e['n']:03d}: {e['spec']['question']}", f"Cost {e['charged'] / 3600:.3f} GPU hours. Files in results/E{e['n']:03d}/."]
        hs = s["hypotheses"]
        out.append("| condition | G | grokked | median step | " + " | ".join(h["name"] + (" (expected)" if h["name"] == s["expect"] else "") for h in hs) + " |")
        out.append("|---" * (4 + len(hs)) + "|")
        for k, r in e["result"].items():
            out.append(f"| {k} | {r['G']:.0f} | {r['grokked']}/{r['seeds']} | {r['median_grok_step'] or 'not reached'} | " +
                       " | ".join(f"{h['predicted_G'][k]:.0f} ({math.log2(h['predicted_G'][k] / r['G']):+.2f})" for h in hs) + " |")
        out.append("In brackets: log2(predicted / actual); 0 is perfect, +1 means twice too high.")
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

    @app.tool()
    async def submit_experiment(question: str, hypotheses: list[dict], expect: str, conditions: list[dict]) -> str:
        """Queue one experiment of 1 to 4 conditions. Predictions are locked now.
        hypotheses: at least two of {"name": "clock", "claim": "...", "predicted_G": {"A": 2000, "B": 4000}}, one number per condition name.
        expect: name of the hypothesis you believe most.
        conditions: e.g. [{"name": "A", "p": 97, "frac": 0.4, "wd": [[0, 1.0]]}, {"name": "B", "p": 97, "frac": 0.4, "wd": [[0, 0.0], [2000, 1.0]]}]"""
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
