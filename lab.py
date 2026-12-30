"""The lab: checks conditions, trains them, and is the agent's only contact with the machine (an MCP server: python lab.py OUTDIR)."""
import json, math, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
import sandbox


def check_value(name, v, f, held_out=False):
    """f is a field of the spec: choices, range, schedule [[start_step, value], ...] or code."""
    bad = ValueError(f"{name}={v!r} is not allowed: {allowed(f)}")
    try:
        if "choices" in f:
            if v not in f["choices"] + (f.get("held_out", []) if held_out else []):
                raise bad
        elif "range" in f:
            if isinstance(v, bool) or not f["range"][0] <= v <= f["range"][1] or (isinstance(f["default"], int) and f["range"][1] > 100 and v != int(v)):
                raise bad
        elif "schedule" in f:
            lo, hi = f["schedule"]
            if not 1 <= len(v) <= 8 or v[0][0] != 0 or any(b[0] <= a[0] for a, b in zip(v, v[1:])) or any(not lo <= x <= hi for _, x in v):
                raise bad
        elif not isinstance(v, str) or len(v) > 8000:
            raise bad
        else:
            compile(v, name, "exec")
    except (TypeError, IndexError, KeyError):
        raise bad from None
    except SyntaxError as e:
        raise ValueError(f"{name} does not compile: {e}") from None
    return v


def allowed(f):
    if "choices" in f:
        return ", ".join(map(str, f["choices"]))
    if "range" in f:
        return f"{f['range'][0]} to {f['range'][1]}"
    return f"[[start_step, value], ...], up to 8 pieces from step 0, values {f['schedule'][0]} to {f['schedule'][1]}" if "schedule" in f else "Python source, at most 8,000 characters"


def field_table(spec):
    rows = [f"| `{k}` | {f['about']} | {allowed(f)} | {json.dumps(f['default'])} |" for k, f in spec["fields"].items()]
    return "\n".join(["## What you can vary", "A condition is a dict of these fields. Anything left out takes its default.", "", "| field | meaning | allowed | default |", "|---|---|---|---|", *rows])


class Lab:
    def __init__(self, out):
        self.out = Path(out).resolve()
        self.spec = json.loads((self.out / "spec.json").read_text())
        self.metric, self.log = self.spec["metric"], self.spec["metric"]["scale"] == "log"
        self.slots = Queue()
        for g in self.spec["gpus"] * self.spec["runs_per_gpu"]:
            self.slots.put(g)

    # -- conditions and numbers
    def condition(self, c, held_out=False):
        fields = self.spec["fields"]
        if extra := set(c) - set(fields):
            raise ValueError(f"unknown fields: {sorted(extra)}")
        return {k: check_value(k, c.get(k, f["default"]), f, held_out) for k, f in fields.items()}

    def number(self, x):
        lo, hi = self.metric["range"]
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not lo <= x <= hi:
            raise ValueError(f"{self.metric['name']} must be a number from {lo} to {hi}, not {x!r}")
        return x

    def gap(self, a, b):
        return math.log2(a / b) if self.log else a - b

    # -- training
    def train(self, c, folder):
        """Trains one condition in the sandbox, whoever wrote the code. Returns its result, or {"error": ...}."""
        folder.mkdir(parents=True, exist_ok=True); folder.chmod(0o777)
        job = folder.with_suffix(".json"); job.write_text(json.dumps(c))
        gpu, t0 = self.slots.get(), time.time()
        try:
            mounts = {"work": (folder, True), "cache": (self.out / "cache", True), "train.py": (self.out / "work/code/train.py", False), "condition.json": (job, False)}
            code, text = sandbox.run("python3 /home/train.py /home/condition.json /home/work", mounts, 60 * self.spec["max_minutes"], gpu)
        finally:
            self.slots.put(gpu)
        f = folder / "result.json"
        try:
            if code or f.is_symlink():
                raise ValueError(f"exit code {code} after {time.time() - t0:.0f}s (limit {self.spec['max_minutes']} min)\n{text[-1500:]}")
            r = json.loads(f.read_text()); self.number(r[self.metric["name"]])
        except (OSError, ValueError, KeyError, TypeError) as e:
            r = {"error": str(e)}
        return dict(r, gpu_seconds=round((time.time() - t0) / self.spec["runs_per_gpu"], 1))

    def train_all(self, conditions, folder):
        with ThreadPoolExecutor(self.slots.maxsize or 64) as pool:
            return dict(zip(conditions, pool.map(lambda n: self.train(conditions[n], folder / n), conditions)))

    # -- the agent's experiments: results/E001/plan.json is written before the run, results.json after it
    def experiments(self):
        return sorted((self.out / "results").glob("E*"))

    def hours_left(self):
        used = sum(r["gpu_seconds"] for e in self.experiments() if (e / "results.json").exists() for r in json.loads((e / "results.json").read_text()).values())
        return self.spec["gpu_hours"] - used / 3600

    def experiment(self, question, hypotheses, conditions):
        if self.hours_left() <= 0:
            raise ValueError("the GPU budget is spent; complete the wiki and call finish")
        if not 1 <= len(conditions) <= 8 or not all(re.fullmatch(r"\w{1,24}", n) for n in conditions):
            raise ValueError("give 1 to 8 conditions, named with letters, digits and _")
        conds = {n: self.condition(c) for n, c in conditions.items()}
        if len(hypotheses) < 2 or any(set(h["predictions"]) != set(conds) for h in hypotheses.values()):
            raise ValueError("give at least two rival hypotheses, each with a prediction for every condition")
        ps = [{n: self.number(x) for n, x in h["predictions"].items()} for h in hypotheses.values()]
        if max(abs(self.gap(a[n], b[n])) for n in conds for a in ps for b in ps) < self.metric["differ"]:
            raise ValueError("your hypotheses predict the same outcome, so this run cannot tell them apart")
        e = self.out / "results" / f"E{len(self.experiments()) + 1:03d}"; e.mkdir()
        (e / "plan.json").write_text(json.dumps(dict(question=question, hypotheses=hypotheses, conditions=conds), indent=1))
        rs = self.train_all(conds, e)
        (e / "results.json").write_text(json.dumps(rs, indent=1))
        return self.table(e.name, hypotheses, rs)

    def table(self, name, hypotheses, rs):
        G, show = self.metric["name"], self.metric["show"]
        L = [f"## {name}", "| " + " | ".join(["condition", G, *show, *hypotheses]) + " |", "|---" * (2 + len(show) + len(hypotheses)) + "|"]
        for n, r in rs.items():
            if "error" in r:
                L.append(f"\n{n} failed: {r['error']}\n"); continue
            ps = [h["predictions"][n] for h in hypotheses.values()]
            L.append("| " + " | ".join(map(str, [n, r[G], *(r[s] for s in show), *(f"{p:g} ({self.gap(p, r[G]):+.2f})" for p in ps)])) + " |")
        L.append("In brackets: " + ("log2(predicted / actual)" if self.log else "predicted - actual") + f". Files are in results/{name}/. {max(0, self.hours_left()):.2f} GPU hours left.")
        return "\n".join(L)

    def bash(self, command, seconds):
        work = self.out / "work"
        code, text = sandbox.run(command, {"work": (work, True), "work/results": (self.out / "results", False), "work/code": (work / "code", False), "cache": (self.out / "cache", False)}, min(max(seconds, 1), 1200))
        return text + (f"\n[exit code {code}]" if code else "")

    def finish(self):
        if self.hours_left() > 0.05 * self.spec["gpu_hours"]:
            return f"{self.hours_left():.2f} GPU hours are left. Use them on the weakest claim in your wiki, or on a question you have not asked."
        words = len(read_wiki(self.out).split())
        if not 100 <= words <= 10_000:
            return f"The wiki has {words} words. It needs an index.md and at most 10,000 words."
        (self.out / "finished").touch()
        return "Done. Stop here."


def read_wiki(out):
    root = Path(out) / "work" / "wiki"
    files = [p for p in root.rglob("*.md") if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root.resolve())]
    return "\n\n".join(f"===== {p.relative_to(root)} =====\n{p.read_text(errors='replace')}" for p in sorted(files, key=lambda p: (p.name != "index.md", str(p))))


def serve(lab):
    import anyio
    from mcp.server.mcpserver import MCPServer
    app, G = MCPServer("lab"), lab.metric["name"]
    in_thread = anyio.to_thread.run_sync

    @app.tool(description=f"""Lock your predictions, train the conditions, and return the results next to the predictions.
        conditions: 1 to 8, {{"A": {{field: value, ...}}, "B": {{...}}}}
        hypotheses: at least 2, {{"short name": {{"claim": "...", "predictions": {{"A": {G}, "B": {G}}}}}, ...}}""")
    async def experiment(question: str, hypotheses: dict[str, dict], conditions: dict[str, dict]) -> str:
        try:
            return await in_thread(lambda: lab.experiment(question, hypotheses, conditions))
        except (ValueError, KeyError, TypeError) as e:
            return f"Not run: {e}"

    @app.tool()
    async def bash(command: str, timeout_seconds: int = 300) -> str:
        """Run a shell command in your workspace. CPU only, no internet, at most 1200 seconds."""
        return await in_thread(lambda: lab.bash(command, timeout_seconds))

    @app.tool()
    async def finish() -> str:
        """End the session."""
        return lab.finish()
    app.run()


if __name__ == "__main__":
    serve(Lab(sys.argv[1]))
