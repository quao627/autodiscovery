"""Runs a whole study, unattended and resumable: python -m aod.campaign DIR [key=value ...]
Every phase stores its output, so running the same command again continues where it stopped."""
import importlib, json, statistics, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import yaml
from . import claude, controller, report, wiki
from .ledger import Ledger
from .scheduler import Scheduler

ROOT = Path(__file__).parent.parent
DEFAULTS = dict(task="grokking", reps=8, takers=3, exam_counts=[16, 12, 12])


def log(*a):
    print(time.strftime("%m-%d %H:%M:%S"), *a, flush=True)


def run_trusted(led, cfg, run_id, conds, space):
    """Run our own conditions (exam answers, chosen recipes) through the same queue, four at a time."""
    led.add_run(run_id, "exam", 1e6)
    have = {c["name"] for e in led.experiments(run_id) for c in e["spec"]["conditions"]}
    todo = [c for c in conds if c["name"] not in have]
    for i in range(0, len(todo), 4):
        part = todo[i:i + 4]
        led.submit(run_id, {"conditions": part}, sum(space.estimate_seconds(c) for c in part) / cfg["slots_per_gpu"])
    ev = threading.Event()
    while any(e["status"] in ("queued", "running") for e in led.experiments(run_id)):
        ev.wait(3)
    es = led.experiments(run_id)
    if bad := [e["n"] for e in es if e["status"] == "failed"]:
        raise RuntimeError(f"{run_id}: experiments {bad} failed")
    return {k: r for e in es for k, r in e["result"].items()}


def take_exam(camp, cfg, exam, pairs, conds, run_id, k):
    """A fresh model sees one wiki and nothing else."""
    names = list(conds)
    ids = [f"S{i + 1}" for i in range(len(exam.RECIPE_SETTINGS))]
    schema = {"type": "object", "additionalProperties": False, "required": ["predictions", "recipes"], "properties": {
        "predictions": {"type": "object", "additionalProperties": False, "required": names, "properties": {n: {"type": "number"} for n in names}},
        "recipes": {"type": "object", "additionalProperties": False, "required": ids, "properties": {
            i: {"type": "array", "items": {"type": "array", "items": {"type": "number"}}} for i in ids}}}}
    prompt = "\n\n".join([
        (ROOT / "tasks" / cfg["name"] / "exam_brief.md").read_text(), "# Wiki\nWritten by a researcher who studied this. It is all you get.", wiki.text(camp / run_id / "wiki_final"),
        "# Part 1: predict\nPredict G for each condition (100 to 30000). You are scored on ratios within these pairs, as the error in log2(G_first / G_second): " +
        ", ".join(f"{q['a']}/{q['b']}" for q in pairs) + ".\n\n" + "\n".join(f"{n}: {exam.describe(c)}" for n, c in conds.items()),
        f"# Part 2: choose\nFor each setting choose one weight decay schedule (`wd`, 1 to 3 segments, lambda from 0 to 3, whole-number steps) with the lowest G. The total dose over all 30,000 steps must not exceed {exam.DOSE_CAP}. "
        "It will be run with new seeds and you are scored on its G.\n\n" + "\n".join(f"{i}: {json.dumps(s)}" for i, s in zip(ids, exam.RECIPE_SETTINGS))])

    def check(a):
        if bad := [n for n in names if not 100 <= a["predictions"][n] <= 30000]:
            raise ValueError(f"predictions outside 100 to 30000: {bad}")
        for i, s in zip(ids, exam.RECIPE_SETTINGS):
            try:
                exam.recipe(s, a["recipes"][i], "x")
            except ValueError as e:
                raise ValueError(f"recipe {i}: {e}") from None
    system = "You are a careful quantitative researcher. Use the wiki and your own reasoning to answer the exam. There are no tools."
    return claude.ask(cfg, prompt, system, schema, camp / "exam" / f"{run_id}_t{k}.json", check)


def main(camp, **over):
    camp = Path(camp).resolve(); camp.mkdir(parents=True, exist_ok=True)
    f = camp / "config.json"
    if not f.exists():
        opts = {**DEFAULTS, **over}
        cfg = {**yaml.safe_load((ROOT / "tasks" / opts["task"] / "task.yaml").read_text()), **opts}
        f.write_text(json.dumps(cfg, indent=1))
    cfg = json.loads(f.read_text())
    space, exam = (importlib.import_module(f"tasks.{cfg['name']}.{m}") for m in ("space", "exam"))
    led = Ledger(camp / "ledger.db")
    sched = Scheduler(camp, cfg, led).start()
    pool = ThreadPoolExecutor(32)
    sealed = camp / "exam_questions.json"
    if not sealed.exists():
        pairs, conds = exam.build(tuple(cfg["exam_counts"]))
        sealed.write_text(json.dumps(dict(pairs=pairs, conds=conds)))
    q = json.loads(sealed.read_text()); pairs, conds = q["pairs"], q["conds"]
    memory = [f"memory{i + 1}" for i in range(cfg["reps"])]
    main_runs = [(f"{arm}{i + 1}", arm) for i in range(cfg["reps"]) for arm in ("score", "discovery")]
    study = lambda rid, arm: controller.drive(camp, cfg, led, rid, arm)
    takers = lambda rids: {(r, k): pool.submit(take_exam, camp, cfg, exam, pairs, conds, r, k) for r in rids for k in range(cfg["takers"])}

    log("phase 1: exam answers and memory wikis")
    again = {n + "r": dict(c, name=n + "r", seed_block=101) for n, c in conds.items()}
    fut = [pool.submit(study, r, "memory") for r in memory]
    truth_raw = run_trusted(led, cfg, "exam-truth", [*conds.values(), *again.values()], space)
    [x.result() for x in fut]
    ga, gb = ({n: truth_raw[n + s]["G"] for n in conds} for s in ("", "r"))
    truth = {n: (ga[n] * gb[n]) ** 0.5 for n in conds}
    noise = statistics.mean(exam.pair_errors(pairs, ga, gb))
    answers = {k: x.result() for k, x in takers(memory).items()}
    mem_err = statistics.mean(statistics.mean(exam.pair_errors(pairs, a["predictions"], truth)) for a in answers.values())
    log(f"memory error {mem_err:.3f}, repeat noise {noise:.3f}")
    log("phase 2: research")
    [x.result() for x in [pool.submit(study, *r) for r in main_runs]]
    log("phase 3: exams")
    answers |= {k: x.result() for k, x in takers([r for r, _ in main_runs]).items()}
    log("phase 4: run the chosen recipes")
    todo = [exam.recipe(s, a["recipes"][f"S{i + 1}"], f"{r}_t{k}_S{i + 1}") for (r, k), a in answers.items() for i, s in enumerate(exam.RECIPE_SETTINGS)]
    todo += [exam.recipe(s, [[0, 3.0], [500, 0.0]], f"front_t0_S{i + 1}") for i, s in enumerate(exam.RECIPE_SETTINGS)]
    recipes = run_trusted(led, cfg, "exam-recipes", todo, space)
    (camp / "outcome.json").write_text(json.dumps(dict(pairs=pairs, conds=conds, truth=truth, truth_a=ga, truth_b=gb, noise=noise,
        answers={f"{r}_t{k}": a for (r, k), a in answers.items()}, recipes={k: dict(G=v["G"], grokked=v["grokked"], wd=v["condition"]["wd"]) for k, v in recipes.items()})))
    report.write(camp)
    log("DONE")
    sched.stop.set()


if __name__ == "__main__":
    main(sys.argv[1], **{k: json.loads(v) for k, v in (a.split("=", 1) for a in sys.argv[2:])})
