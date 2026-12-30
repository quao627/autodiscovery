"""Runs a whole study, unattended and resumable.
Every phase stores its output, so running the same command again continues where it stopped."""
import json, statistics, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from . import claude, controller, report, wiki
from .ledger import Ledger
from .scheduler import Scheduler
from .task import Task

ROOT = Path(__file__).parent.parent
DEFAULTS = dict(reps=8, takers=3)


def log(*a):
    print(time.strftime("%m-%d %H:%M:%S"), *a, flush=True)


def run_trusted(led, task, run_id, conds):
    """Run our own conditions (exam answers, chosen recipes) through the same queue, four at a time."""
    led.add_run(run_id, "exam", 1e6)
    have = {c["name"] for e in led.experiments(run_id) for c in e["spec"]["conditions"]}
    todo = [c for c in conds if c["name"] not in have]
    alone = [c for c in todo if task.has_code([c])]  # so that broken code costs only its own recipe
    plain = [c for c in todo if c not in alone]
    for part in [plain[i:i + 4] for i in range(0, len(plain), 4)] + [[c] for c in alone]:
        led.submit(run_id, {"conditions": part}, sum(task.seconds(c) for c in part) / task.spec["slots_per_gpu"])
    ev = threading.Event()
    while any(e["status"] in ("queued", "running") for e in led.experiments(run_id)):
        ev.wait(3)
    es = led.experiments(run_id)
    if bad := [e["n"] for e in es if e["status"] == "failed" and not task.has_code(e["spec"]["conditions"])]:
        raise RuntimeError(f"{run_id}: experiments {bad} failed")
    G = task.metric["name"]
    return {c["name"]: {G: task.worst(c)} if e["status"] == "failed" else e["result"][c["name"]] for e in es for c in e["spec"]["conditions"]}


def take_exam(camp, task, pairs, conds, run_id, k):
    """A fresh model sees one wiki and nothing else."""
    m, rec, names = task.metric, task.exam_spec["recipe"], list(conds)
    ids = {f"S{i + 1}": s for i, s in enumerate(rec["settings"])}
    G, low, top = m["name"], m["min"], {n: task.top(c) for n, c in conds.items()}
    schema = {"type": "object", "additionalProperties": False, "required": ["predictions", "recipes"], "properties": {
        "predictions": {"type": "object", "additionalProperties": False, "required": names, "properties": {n: {"type": "number"} for n in names}},
        "recipes": {"type": "object", "additionalProperties": False, "required": list(ids), "properties": {i: task.recipe_schema() for i in ids}}}}
    prompt = "\n\n".join([
        (task.dir / "exam_brief.md").read_text(), "# Wiki\nWritten by a researcher who studied this. It is all you get.", wiki.text(camp / run_id / "wiki_final"),
        f"# Part 1: predict\nPredict {G} for each condition ({low} to {max(top.values())}). You are scored on the pairs below, as the error in {f'log2({G}_first / {G}_second)' if task.log else f'{G}_first - {G}_second'}: " +
        ", ".join(f"{q['a']}/{q['b']}" for q in pairs) + ".\n\n" + "\n".join(f"{n}: {task.describe(c)}" for n, c in conds.items()),
        f"# Part 2: choose\nFor each setting choose {', '.join(f'`{x}`' for x in rec['choose'])} with the {'lowest' if m['better'] == 'lower' else 'highest'} {G}. {rec['rule']} "
        f"It will be run with new seeds and you are scored on its {G}.\n\n" + "\n".join(f"{i}: {json.dumps(s)}" for i, s in ids.items())])

    def check(a):
        if bad := [n for n in names if not low <= a["predictions"][n] <= top[n]]:
            raise ValueError(f"predictions out of range: {bad}")
        for i, s in ids.items():
            try:
                task.recipe(s, a["recipes"][i], "x")
            except ValueError as e:
                raise ValueError(f"recipe {i}: {e}") from None
    system = "You are a careful quantitative researcher. Use the wiki and your own reasoning to answer the exam. There are no tools."
    return claude.ask(task.spec, prompt, system, schema, camp / "exam" / f"{run_id}_t{k}.json", check)


def main(spec, camp, **over):
    camp = Path(camp).resolve(); camp.mkdir(parents=True, exist_ok=True)
    f = camp / "config.json"
    if not f.exists():
        f.write_text(json.dumps({**DEFAULTS, **spec, **over}, indent=1))
    cfg = json.loads(f.read_text())
    if cfg["name"] != spec["name"]:
        raise SystemExit(f"{camp} is a study of {cfg['name']}, not {spec['name']}")
    task = Task(cfg); G, settings = task.metric["name"], task.exam_spec["recipe"]["settings"]
    led = Ledger(camp / "ledger.db")
    sched = Scheduler(camp, cfg, led).start()
    pool = ThreadPoolExecutor(32)
    sealed = camp / "exam_questions.json"
    if not sealed.exists():
        pairs, conds = task.exam()
        sealed.write_text(json.dumps(dict(pairs=pairs, conds=conds)))
    q = json.loads(sealed.read_text()); pairs, conds = q["pairs"], q["conds"]
    memory = [f"memory{i + 1}" for i in range(cfg["reps"])]
    main_runs = [(f"{arm}{i + 1}", arm) for i in range(cfg["reps"]) for arm in ("score", "discovery")]
    study = lambda rid, arm: controller.drive(camp, cfg, led, rid, arm)
    takers = lambda rids: {(r, k): pool.submit(take_exam, camp, task, pairs, conds, r, k) for r in rids for k in range(cfg["takers"])}

    log("phase 1: exam answers and memory wikis")
    again = {n + "r": dict(c, name=n + "r", seed_block=101) for n, c in conds.items()}
    fut = [pool.submit(study, r, "memory") for r in memory]
    truth_raw = run_trusted(led, task, "exam-truth", [*conds.values(), *again.values()])
    [x.result() for x in fut]
    ga, gb = ({n: truth_raw[n + s][G] for n in conds} for s in ("", "r"))
    truth = {n: task.average([ga[n], gb[n]]) for n in conds}
    drawn, pairs = len(pairs), task.keep_pairs(pairs, truth, conds)
    conds = {n: c for n, c in conds.items() if any(n in (q["a"], q["b"]) for q in pairs)}
    log(f"exam: kept {len(pairs)} of {drawn} pairs")
    noise = statistics.mean(task.pair_errors(pairs, ga, gb))
    answers = {k: x.result() for k, x in takers(memory).items()}
    mem_err = statistics.mean(statistics.mean(task.pair_errors(pairs, a["predictions"], truth)) for a in answers.values())
    log(f"memory error {mem_err:.3f}, repeat noise {noise:.3f}")
    log("phase 2: research")
    [x.result() for x in [pool.submit(study, *r) for r in main_runs]]
    log("phase 3: exams")
    answers |= {k: x.result() for k, x in takers([r for r, _ in main_runs]).items()}
    log("phase 4: run the chosen recipes")
    todo = [task.recipe(s, a["recipes"][f"S{i + 1}"], f"{r}_t{k}_S{i + 1}") for (r, k), a in answers.items() for i, s in enumerate(settings)]
    todo += [task.recipe(s, task.exam_spec["recipe"]["reference"], f"reference_S{i + 1}") for i, s in enumerate(settings)]
    recipes = run_trusted(led, task, "exam-recipes", todo)
    (camp / "outcome.json").write_text(json.dumps(dict(pairs=pairs, conds=conds, truth=truth, truth_a=ga, truth_b=gb, noise=noise,
        answers={f"{r}_t{k}": a for (r, k), a in answers.items()}, recipes={k: v[G] for k, v in recipes.items()})))
    report.write(camp)
    log("DONE")
    sched.stop.set()
