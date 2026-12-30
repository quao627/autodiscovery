"""The spec of a case: its metric, the fields of a condition, the test and the budget. See docs/new_case.md for the format."""
import json
import math
from dataclasses import dataclass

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
