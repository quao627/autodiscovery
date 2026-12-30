"""A task is a folder in tasks/: task.yaml (the spec), run.py (training), brief.md and exam_brief.md.
Everything else in aod/ is the same for every task. Files in public/ are copied to the agents.
An optional hooks.py covers what the spec cannot say; any of these functions may be left out:
    seconds(c)              upper bound on seconds in one GPU slot (otherwise `seconds` in the spec)
    exam_pairs(counts, r)   yields (family, a, b), pairs of conditions (otherwise sampled from exam.families)
    check_recipe(c)         raises ValueError when a chosen recipe breaks a rule
    BASELINES               {name: function(c) -> predicted metric}, simple rules to compare against"""
import importlib, importlib.util, json, math, random
from pathlib import Path
from statistics import mean
import yaml

ROOT = Path(__file__).parent.parent
SEED_BLOCK = dict(default=0, explore=[0, 1, 2, 3], exam=[100, 101])  # agents and the exam never share seeds


def load_spec(name):
    return dict(yaml.safe_load((ROOT / "tasks" / name / "task.yaml").read_text()), name=name)


def check_value(name, v, rule):
    """A rule is a list of choices, {min, max[, step]} for a number, or {min, max, max_segments} for a schedule [[start_step, value], ...]."""
    if isinstance(rule, list):
        if v not in rule:
            raise ValueError(f"{name}={v!r} is not available; allowed: {rule}")
        return rule[rule.index(v)]
    lo, hi, step = rule["min"], rule["max"], rule.get("step")
    try:
        if "max_segments" in rule:
            v = [[int(a), float(b)] for a, b in v]
        else:
            v = round(float(v), 4)
    except (TypeError, ValueError):
        raise ValueError(f"{name}={v!r} is malformed") from None
    if "max_segments" in rule:
        if not 1 <= len(v) <= rule["max_segments"]:
            raise ValueError(f"{name} needs 1 to {rule['max_segments']} segments")
        if v[0][0] != 0 or any(b[0] <= a[0] for a, b in zip(v, v[1:])):
            raise ValueError(f"{name} segments are [start_step, value]; the first starts at 0 and starts must increase")
        if any(not lo <= x <= hi for _, x in v):
            raise ValueError(f"{name} values must be within {lo} to {hi}")
        return v
    if not lo <= v <= hi or (step and v % step):
        raise ValueError(f"{name} must be within {lo} to {hi}" + (f" in steps of {step}" if step else ""))
    return int(v) if step else v


def draw(r, rule):
    if isinstance(rule, list):
        return r.choice(rule)
    if rule.get("step"):
        return r.randrange(rule["min"], rule["max"] + 1, rule["step"])
    return round(r.uniform(rule["min"], rule["max"]), 3)


class Task:
    def __init__(self, spec):
        self.spec, self.name, self.metric, self.exam_spec = spec, spec["name"], spec["metric"], spec["exam"]
        self.dir = ROOT / "tasks" / self.name
        self.fields = {**spec["fields"], "seed_block": SEED_BLOCK}
        self.log = self.metric["scale"] == "log"
        mod = f"tasks.{self.name}.hooks"
        self.hooks = importlib.import_module(mod) if importlib.util.find_spec(mod) else None

    def hook(self, name, default=None):
        return getattr(self.hooks, name, default)

    # -- conditions
    def rule(self, field, scope):
        f = self.fields[field]
        return next(f[s] for s in {"explore": ("explore",), "exam": ("exam", "explore"), "recipe": ("recipe", "exam", "explore")}[scope] if s in f)

    def normalise(self, c, scope="explore"):
        """Validate one condition and fill in defaults. Raises ValueError with a message for the agent."""
        if extra := set(c) - {"name", *self.fields}:
            raise ValueError(f"unknown fields {sorted(extra)}")
        if missing := [k for k, f in self.fields.items() if k not in c and "default" not in f]:
            raise ValueError(f"missing fields {missing}")
        return dict(name=str(c.get("name", "")), **{k: check_value(k, c.get(k, f.get("default")), self.rule(k, scope)) for k, f in self.fields.items()})

    def seconds(self, c):
        return self.hook("seconds", lambda c: self.spec["seconds"])(c)

    # -- the metric
    def top(self, c):
        """Highest possible value: a number, or the name of the field that sets it."""
        m = self.metric["max"]
        return c[m] if isinstance(m, str) else m

    def gap(self, a, b):
        """Difference between two values: a log2 ratio, or a plain difference on a linear scale."""
        return math.log2(a / b) if self.log else a - b

    def average(self, xs):
        return 2 ** mean(map(math.log2, xs)) if self.log else mean(xs)

    def loss(self, x):
        """Lower is better, and averages of it make sense."""
        return (math.log2(x) if self.log else x) * (1 if self.metric["better"] == "lower" else -1)

    def miss(self, x):
        return f"{100 * (2 ** x - 1):.0f}%" if self.log else f"{x:.2g}"

    # -- the exam
    def exam(self):
        """(pairs, conditions), always the same for one spec."""
        ex, r = self.exam_spec, random.Random(self.exam_spec["seed"])
        counts = dict(zip(ex["families"], self.spec.get("exam_counts") or [f["n"] for f in ex["families"].values()]))
        pairs, conds = [], {}
        for family, *two in self.hook("exam_pairs", self.sample_pairs)(counts, r):
            names = []
            for c in two:
                names.append(f"Q{len(conds) + 1:02d}")
                conds[names[-1]] = self.normalise(dict(c, name=names[-1], seed_block=100), "exam")
            pairs.append(dict(family=family, a=names[0], b=names[1]))
        return pairs, conds

    def sample_pairs(self, counts, r):
        for family, n in counts.items():
            f = self.exam_spec["families"][family]
            for i in range(n):
                one = lambda: {k: draw(r, rule) for k, rule in f["vary"].items()}
                a = b = one()
                while b == a:
                    b = one()
                where = f["settings"][i % len(f["settings"])]
                yield family, {**where, **a}, {**where, **b}

    def pair_errors(self, pairs, pred, truth):
        return [abs(self.gap(pred[q["a"]], pred[q["b"]]) - self.gap(truth[q["a"]], truth[q["b"]])) for q in pairs]

    def recipe(self, setting, choice, name):
        """Validate a recipe chosen in the exam. Raises ValueError when it breaks the rules."""
        c = self.normalise({**setting, **choice, "name": name, "seed_block": 101}, "recipe")
        self.hook("check_recipe", lambda c: None)(c)
        return c

    def recipe_schema(self):
        def kind(rule):
            if isinstance(rule, list):
                return {"enum": rule}
            return {"type": "array", "items": {"type": "array", "items": {"type": "number"}}} if "max_segments" in rule else {"type": "number"}
        ks = self.exam_spec["recipe"]["choose"]
        return {"type": "object", "additionalProperties": False, "required": ks, "properties": {k: kind(self.rule(k, "recipe")) for k in ks}}

    def describe(self, c):
        return json.dumps({k: c[k] for k in self.exam_spec["show"]})


def fmt(x):
    return f"{x:.0f}" if abs(x) >= 100 else f"{x:.3g}"
