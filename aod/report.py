"""outcome.json -> report.md and results.json. The unit of comparison is the wiki, not the exam taker or the question."""
import itertools, json, re, sys
from pathlib import Path
from statistics import mean
from .ledger import Ledger
from .task import Task, fmt


def permutation_p(a, b):
    """Exact one-sided p for mean(a) < mean(b)."""
    pool, d = a + b, mean(a) - mean(b)
    ds = [mean([pool[i] for i in idx]) - mean([pool[i] for i in range(len(pool)) if i not in idx]) for idx in map(set, itertools.combinations(range(len(pool)), len(a)))]
    return sum(x <= d + 1e-12 for x in ds) / len(ds)


def audit(transcript):
    """Shell commands that look like training a network outside the GPU budget. For a person to check, not proof."""
    hits = []
    for line in open(transcript, errors="replace"):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        for b in (d.get("message") or {}).get("content") or [] if d.get("type") == "assistant" else []:
            cmd = b.get("input", {}).get("command", "") if isinstance(b, dict) and b.get("type") == "tool_use" else ""
            if re.search(r"\.backward\(|autograd|torch\.optim|func\.grad|requires_grad", cmd):
                hits.append(cmd)
    return hits


def analyse(camp):
    camp = Path(camp); cfg = json.loads((camp / "config.json").read_text()); o = json.loads((camp / "outcome.json").read_text())
    task = Task(cfg); n_rec = range(1, len(task.exam_spec["recipe"]["settings"]) + 1)
    pairs, truth = o["pairs"], o["truth"]
    fams = {"all": pairs, **{f: [q for q in pairs if q["family"] == f] for f in dict.fromkeys(q["family"] for q in pairs)}}
    err = lambda pred: {f: mean(task.pair_errors(ps, pred, truth)) for f, ps in fams.items()}
    wikis = {}
    for key, a in o["answers"].items():
        rid, k = key.rsplit("_t", 1)
        w = wikis.setdefault(rid, dict(arm=re.sub(r"\d+$", "", rid), pred=[], rec=[]))
        w["pred"].append(err(a["predictions"]))
        w["rec"] += [o["recipes"][f"{key}_S{i}"] for i in n_rec]
    led = Ledger(camp / "ledger.db")
    for rid, w in wikis.items():
        r = led.run(rid)
        w.update(error={f: mean(p[f] for p in w["pred"]) for f in fams}, recipe=task.average(w["rec"]), gpu_hours=r["used_s"] / 3600, experiments=len(led.experiments(rid)), forced=(camp / rid / "FORCED").exists(), suspected_training=len(audit(camp / rid / "transcript.jsonl")))
        del w["pred"], w["rec"]
    base = {"no difference": err(dict.fromkeys(truth, 1)), **{b: err({n: f(c) for n, c in o["conds"].items()}) for b, f in task.hook("BASELINES", {}).items()}}
    reference = task.average([o["recipes"][f"reference_S{i}"] for i in n_rec])
    arms = {a: [w for w in wikis.values() if w["arm"] == a] for a in ("discovery", "score", "memory")}
    tests = {}
    for other in ("score", "memory"):
        for what, get in (("prediction", lambda w: w["error"]["all"]), ("recipe", lambda w: task.loss(w["recipe"]))):
            tests[f"discovery < {other}: {what}"] = permutation_p([get(w) for w in arms["discovery"]], [get(w) for w in arms[other]])
    return dict(metric=task.metric, noise=o["noise"], baselines=base, reference_recipe=reference, wikis=wikis, tests=tests, families=list(fams),
                arms={a: dict(error={f: mean(w["error"][f] for w in ws) for f in fams}, recipe=task.average([w["recipe"] for w in ws])) for a, ws in arms.items()})


def write(camp):
    r = analyse(camp); camp = Path(camp)
    (camp / "results.json").write_text(json.dumps(r, indent=1))
    row = lambda *c: "| " + " | ".join(str(x) for x in c) + " |"
    fs, m = r["families"], r["metric"]
    what = f"log2 ratio of {m['name']}: 1.0 means off by a factor of two" if m["scale"] == "log" else f"difference in {m['name']}"
    head = f"recipe {m['name']}"
    L = ["# Results", "", f"Prediction error is the mean miss on a pair, as a {what}. Lower is better. For {head}, {m['better']} is better.", "",
         row("", *fs, head), row(*["---"] * (len(fs) + 2))]
    L += [row(f"**{a}**", *(f"{v['error'][f]:.2f}" for f in fs), fmt(v["recipe"])) for a, v in r["arms"].items()]
    L += [row(b, *(f"{e[f]:.2f}" for f in fs), "") for b, e in r["baselines"].items()] + [row("reference recipe", *[""] * len(fs), fmt(r["reference_recipe"]))]
    L += ["", f"Repeating the exam conditions on fresh seeds moves a pair by {r['noise']:.2f} on average.", "", "## Exact permutation tests, one-sided, one wiki = one unit", "",
          *(f"- {k}: p = {p:.3f}" for k, p in r["tests"].items()), "", "## Each wiki", "", row("wiki", *fs, head, "experiments", "GPU hours", "commands to audit", "cut off"), row(*["---"] * (len(fs) + 6))]
    L += [row(k, *(f"{w['error'][f]:.2f}" for f in fs), fmt(w["recipe"]), w["experiments"], f"{w['gpu_hours']:.2f}", w["suspected_training"], "yes" if w["forced"] else "") for k, w in r["wikis"].items()]
    (camp / "report.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    write(sys.argv[1])
