"""What a run is asked to do (Spec) and where it keeps everything (Workspace). The spec format is described in cases/README.md."""
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import yaml

MAX_SEGMENTS = 8
MAX_CODE = 8000


@dataclass
class Metric:
    name: str
    range: list      # [lowest, highest]
    scale: str       # "log": compare values by log2 ratio. "linear": by difference
    differ: float    # rival hypotheses must be at least this far apart
    show: list       # other result fields to show the agent

    def check(self, value):
        low, high = self.range
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
            raise ValueError(f"{self.name} must be a number from {low} to {high}, not {value!r}")
        return value

    def gap(self, a, b):
        """How far a is above b."""
        return math.log2(a / b) if self.scale == "log" else a - b


@dataclass
class Field:
    """One thing that can be varied. Exactly one of choices, range, schedule and code is set."""
    name: str
    about: str
    default: object
    choices: list = None
    held_out: list = ()       # more choices, for the test only
    range: list = None        # [lowest, highest]
    integer: bool = False     # for a range
    schedule: list = None     # [lowest, highest] of a value that changes over time: [[start_step, value], ...]
    code: bool = False        # Python source

    def allowed(self):
        """What the agent may use, in words. Never mentions held_out."""
        if self.choices:
            return ", ".join(map(str, self.choices))
        if self.range:
            return f"{self.range[0]} to {self.range[1]}" + (", whole number" if self.integer else "")
        if self.schedule:
            return f"[[start_step, value], ...], up to {MAX_SEGMENTS} pieces from step 0, values {self.schedule[0]} to {self.schedule[1]}"
        return f"Python source, at most {MAX_CODE} characters"

    def check(self, value, held_out=False):
        try:
            ok = self._is_allowed(value, held_out)
        except (TypeError, IndexError, ValueError):
            ok = False
        except SyntaxError as error:
            raise ValueError(f"{self.name} does not compile: {error}") from None
        if not ok:
            raise ValueError(f"{self.name}={value!r} is not allowed. Allowed: {self.allowed()}")
        return value

    def _is_allowed(self, value, held_out):
        if self.choices:
            return value in self.choices or (held_out and value in self.held_out)
        if self.range:
            is_number = isinstance(value, int if self.integer else (int, float)) and not isinstance(value, bool)
            return is_number and self.range[0] <= value <= self.range[1]
        if self.schedule:
            starts, values = zip(*value)
            low, high = self.schedule
            return len(value) <= MAX_SEGMENTS and starts[0] == 0 and list(starts) == sorted(set(starts)) and all(low <= v <= high for v in values)
        compile(value, self.name, "exec")
        return isinstance(value, str) and len(value) <= MAX_CODE


class Spec:
    def __init__(self, raw):
        self.raw = raw
        self.metric = Metric(**raw["metric"])
        self.fields = {name: Field(name, **field) for name, field in raw["fields"].items()}
        self.test = raw["test"]
        self.gpus = raw["gpus"]
        self.runs_per_gpu = raw["runs_per_gpu"]
        self.gpu_hours = raw["gpu_hours"]        # the agent's budget
        self.max_minutes = raw["max_minutes"]    # for one condition
        self.max_hours = raw["max_hours"]        # for the whole research
        self.model = raw["model"]

    @classmethod
    def from_yaml(cls, path, changes=()):
        raw = yaml.safe_load(path.read_text())
        if unknown := set(changes) - set(raw):
            raise SystemExit(f"not in the spec: {sorted(unknown)}")
        return cls({**raw, **dict(changes)})

    @classmethod
    def from_json(cls, path):
        return cls(json.loads(path.read_text()))

    def save(self, path):
        path.write_text(json.dumps(self.raw, indent=1))

    def condition(self, values, held_out=False):
        """Checks one condition and fills in defaults. Raises ValueError with a message for the agent."""
        if unknown := set(values) - set(self.fields):
            raise ValueError(f"unknown fields: {sorted(unknown)}")
        return {name: field.check(values.get(name, field.default), held_out) for name, field in self.fields.items()}

    def field_table(self):
        """The part of the prompt that says what can be varied."""
        rows = [f"| `{f.name}` | {f.about} | {f.allowed()} | {json.dumps(f.default)} |" for f in self.fields.values()]
        return "\n".join(["## What you can vary", "A condition is a dict of these fields. Anything left out takes its default.", "",
                          "| field | meaning | allowed | default |", "|---|---|---|---|", *rows])


# ---- the run folder

class Workspace:
    def __init__(self, root):
        self.root = Path(root)
        self.spec = self.root / "spec.json"              # holds the test, so the agent never sees it
        self.case = self.root / "case.md"

        # what the agent sees as its working folder
        self.work = self.root / "work"
        self.wiki = self.work / "wiki"                   # the agent writes here
        self.code = self.work / "code"                   # read-only: the training code
        self.results = self.root / "results"             # read-only, shown to the agent as work/results

        # research
        self.chat = self.root / "chat"                   # Claude Code's own folder
        self.transcript = self.root / "transcript.jsonl"
        self.finished = self.root / "finished"           # exists once the agent is done
        self.cache = self.root / "cache"                 # compiled networks

        # exam
        self.exam_runs = self.root / "test"
        self.answers = self.root / "answers.json"
        self.truth = self.root / "truth.json"
        self.report = self.root / "report.md"

    def create(self, case, spec):
        """`case` is a folder in cases/. The spec is written last, so its presence means that setup is complete."""
        for folder in (self.work, self.wiki, self.code, self.work / "results", self.results, self.cache, self.chat):
            folder.mkdir(parents=True, exist_ok=True)
        self.wiki.chmod(0o777)
        self.cache.chmod(0o777)
        self.work.chmod(0o1777)  # sticky: the agent can add files but not replace wiki/ or code/
        shutil.copy(case / "train.py", self.code)
        shutil.copy(case / "case.md", self.case)
        spec.save(self.spec)

    def read_wiki(self):
        """All pages as one text, index.md first. Links are skipped: they could point at files outside the wiki."""
        inside = self.wiki.resolve()
        pages = [p for p in self.wiki.rglob("*.md") if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(inside)]
        pages.sort(key=lambda p: (p != self.wiki / "index.md", str(p)))
        return "\n\n".join(f"===== {p.relative_to(self.wiki)} =====\n{p.read_text(errors='replace')}" for p in pages)
