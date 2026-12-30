"""Setup, train, test: python autodiscovery.py --spec cases/grokking/spec.yaml"""
import argparse, json, os, random, shutil, subprocess, sys, time
from pathlib import Path
from statistics import mean
import yaml
from lab import Lab, field_table, read_wiki

ROOT = Path(__file__).parent.resolve()


def claude(spec, system, *args, **kw):
    """Claude Code without its own tools."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC"))} | dict(MCP_TOOL_TIMEOUT="14400000", MCP_TIMEOUT="60000")
    return subprocess.run(["claude", "-p", "--model", spec["model"], "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands", "--system-prompt", system, *args],
                          env=env, text=True, **kw)


def setup(spec_file, out, changes):
    """The run folder. The agent works in work/ and can read results/; it never sees the spec, which holds the test."""
    if (out / "spec.json").exists():
        return
    for d, mode in (("work", 0o1777), ("work/wiki", 0o777), ("work/code", 0o755), ("work/results", 0o755), ("results", 0o755), ("cache", 0o777), ("chat", 0o755)):
        (out / d).mkdir(parents=True, exist_ok=True); (out / d).chmod(mode)
    shutil.copy(spec_file.parent / "train.py", out / "work/code"); shutil.copy(spec_file.parent / "case.md", out)
    (out / "spec.json").write_text(json.dumps({**yaml.safe_load(spec_file.read_text()), **changes}, indent=1))


def train(lab):
    """One agent follows program.md until its budget is spent. What it learned is in work/wiki/."""
    out, spec = lab.out, lab.spec
    prompt = "\n\n".join([(out / "case.md").read_text(), field_table(spec), f"Your budget is {spec['gpu_hours']} GPU hours. Begin."])
    lab_config = json.dumps({"mcpServers": {"lab": {"command": sys.executable, "args": [str(ROOT / "lab.py"), str(out)]}}})
    log, end, failures = out / "transcript.jsonl", (out / "spec.json").stat().st_mtime + 3600 * spec["max_hours"], 0
    while not (out / "finished").exists() and time.time() < end:
        resume = log.exists() and failures < 3  # after three failures in a row, start a new conversation; files are kept
        note = "Continue. You are done only when `finish` says so." if resume else prompt + ("\n\nAn earlier session was cut off. Your wiki and results are in the workspace: read them first." if log.exists() else "")
        t0 = time.time()
        with open(log, "a") as f:
            try:
                ok = claude(spec, (ROOT / "program.md").read_text(), "--mcp-config", lab_config, "--allowedTools", "mcp__lab", "--verbose", "--output-format", "stream-json",
                            *(["--continue"] if resume else []), input=note, stdout=f, stderr=f, cwd=out / "chat", timeout=max(1, end - t0)).returncode == 0
            except subprocess.TimeoutExpired:
                ok = False
        failures = 0 if ok else failures + 1
        if not ok:
            time.sleep(max(0, min(60 * 2 ** min(failures, 5), end - time.time())))  # rate limit or outage


def questions(lab):
    """Pairs of conditions with held-out values. They come from the spec's seed alone, so no result can influence them."""
    t = lab.spec["test"]; r, conds, pairs = random.Random(t["seed"]), {}, []
    for group, g in t["groups"].items():
        for i in range(g["n"]):
            a = {k: r.choice(v) for k, v in t["vary"].items()}
            b = a | {k: r.choice([x for x in t["vary"][k] if x != a[k]]) for k in r.sample(list(a), g["change"])}
            names = [f"Q{len(conds) + j}" for j in (1, 2)]
            for n, c in zip(names, (a, b)):
                conds[n] = lab.condition({**c, **t["settings"][i % len(t["settings"])], **t["always"]}, held_out=True)
            pairs.append((group, *names))
    return conds, pairs


def answer(lab, conds, pairs):
    """A fresh model reads the wiki and predicts. It answers before the questions are run."""
    f, G = lab.out / "answers.json", lab.metric["name"]
    if f.exists():
        return json.loads(f.read_text())
    lo, hi = lab.metric["range"]
    number = {"type": "number", "minimum": lo, "maximum": hi}
    schema = {"type": "object", "additionalProperties": False, "required": list(conds), "properties": dict.fromkeys(conds, number)}
    hide = {"code", "max_steps", *lab.spec["test"]["always"]}
    prompt = "\n\n".join([(lab.out / "case.md").read_text(), "# The wiki", read_wiki(lab.out), f"# The experiments\nPredict {G} ({lo} to {hi}) for each condition.",
                          "\n".join(f"{n}: {json.dumps({k: v for k, v in c.items() if k not in hide})}" for n, c in conds.items()), "Pairs: " + ", ".join(f"{a}/{b}" for _, a, b in pairs)])
    for k in range(6):
        p = claude(lab.spec, (ROOT / "exam.md").read_text(), "--no-session-persistence", "--output-format", "json", "--json-schema", json.dumps(schema), input=prompt, capture_output=True, cwd=lab.out / "chat")
        try:
            d = json.loads(p.stdout); d = d[-1] if isinstance(d, list) else d
            a = {n: lab.number(d["structured_output"][n]) for n in conds}
        except (ValueError, KeyError, TypeError) as e:
            print(f"no valid answer yet: {e!r} {p.stdout[-200:]}", flush=True); time.sleep(30 * 2 ** k); continue
        f.write_text(json.dumps(a, indent=1))
        return a
    raise SystemExit("no valid answer; run the same command again")


def test(lab):
    """Predict first, then run the questions and compare."""
    G, (conds, pairs) = lab.metric["name"], questions(lab)
    guess = answer(lab, conds, pairs)
    f = lab.out / "truth.json"
    truth = json.loads(f.read_text()) if f.exists() else {}
    todo = {n: c for n, c in conds.items() if "error" in truth.get(n, {"error": 1})}
    truth |= lab.train_all(todo, lab.out / "test"); f.write_text(json.dumps(truth, indent=1))
    if bad := [n for n in conds if "error" in truth[n]]:
        raise SystemExit(f"{bad} failed, see {f}; run the same command again")
    rows, worst = [], lab.metric["range"][1]
    for group, a, b in pairs:
        if truth[a][G] >= worst and truth[b][G] >= worst:
            continue  # neither side ever got anywhere: nothing to predict
        rows.append((group, a, b, lab.gap(guess[a], guess[b]), lab.gap(truth[a][G], truth[b][G])))
    unit = f"log2({G}_1 / {G}_2)" if lab.log else f"{G}_1 - {G}_2"
    L = ["# Test", "", f"Each question asks for {unit}. Error is the mean miss. For scale: the error of someone who always answers \"no difference\".", "", "| questions | n | error | \"no difference\" | right direction |", "|---|---|---|---|---|"]
    for name in ["all", *lab.spec["test"]["groups"]]:
        rs = [r for r in rows if name in ("all", r[0])]
        if rs:
            L.append(f"| {name} | {len(rs)} | {mean(abs(p - t) for *_, p, t in rs):.2f} | {mean(abs(t) for *_, t in rs):.2f} | {mean(p * t > 0 for *_, p, t in rs):.0%} |")
    L += ["", f"{len(pairs) - len(rows)} questions dropped because both runs sat at {G} = {worst}.", "", "| question | what differs | predicted | actual |", "|---|---|---|---|"]
    for _, a, b, p, t in rows:
        diff = ", ".join(f"{k}: {conds[a][k]} / {conds[b][k]}" for k in conds[a] if conds[a][k] != conds[b][k])
        L.append(f"| {a}/{b} | {diff} | {p:+.2f} | {t:+.2f} |")
    (lab.out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:10]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run a case. The same command continues a run that stopped.")
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="default: runs/<case>")
    ap.add_argument("changes", nargs="*", metavar="key=value", help="change a top-level setting of the spec, e.g. gpu_hours=0.5")
    a = ap.parse_args()
    out = (a.out or ROOT / "runs" / a.spec.resolve().parent.name).resolve()
    say = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
    say(f"1/3 setup: {out}"); setup(a.spec.resolve(), out, {k: json.loads(v) for k, v in (x.split("=", 1) for x in a.changes)})
    lab = Lab(out)
    say("2/3 train: the agent researches"); train(lab)
    say("3/3 test: predict, then run"); test(lab)
    say(f"done: {out}/report.md")
