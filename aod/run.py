"""Runs the conditions of one experiment: python -m aod.run TASK job.json outdir
tasks/TASK/run.py provides run(condition, outdir) -> dict with the metric; it may also leave files in outdir for the agent."""
import importlib, json, sys, time
from pathlib import Path


def main(task, job, outdir):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    run, res = importlib.import_module(f"tasks.{task}.run").run, {}
    for c in json.loads(Path(job).read_text())["conditions"]:
        t0 = time.time()
        res[c["name"]] = dict(condition=c, **run(c, out), seconds=round(time.time() - t0, 2))
        tmp = out / "summary.tmp"; tmp.write_text(json.dumps(res)); tmp.rename(out / "summary.json")


if __name__ == "__main__":
    main(*sys.argv[1:4])
