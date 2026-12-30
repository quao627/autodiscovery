"""python autodiscovery.py --spec tasks/grokking/task.yaml --out /data/aod/runs/NAME [key=value ...]"""
import argparse, json, os, subprocess, sys
from pathlib import Path
from aod import campaign
from aod.task import load_spec

ap = argparse.ArgumentParser(description="Run a study, or continue one that stopped.")
ap.add_argument("--spec", required=True, help="a task.yaml, or the name of a folder in tasks/")
ap.add_argument("--out", required=True, help="where everything is stored; the same folder resumes the study")
ap.add_argument("--service", action="store_true", help="run in the background, outlive the login, restart after a crash; log in OUT.log")
ap.add_argument("override", nargs="*", metavar="key=value", help="change a top-level setting of the spec, e.g. reps=2")
a = ap.parse_args()
out = Path(a.out).resolve()

if a.service:
    out.parent.mkdir(parents=True, exist_ok=True)
    props = ["Restart=on-failure", "RestartSec=60", "StartLimitIntervalSec=0", f"StandardOutput=append:{out}.log", f"StandardError=append:{out}.log"]
    subprocess.run(["sudo", "systemd-run", f"--unit=aod-{out.name}", f"--uid={os.getuid()}", f"--gid={os.getgid()}", f"--working-directory={os.getcwd()}",
                    f"--setenv=HOME={Path.home()}", f"--setenv=PATH={os.environ['PATH']}", *(f"--property={p}" for p in props),
                    sys.executable, os.path.abspath(__file__), "--spec", a.spec, "--out", str(out), *a.override], check=True)
    print(f"progress: tail -f {out}.log\nstop:     sudo systemctl stop aod-{out.name}")
else:
    campaign.main(load_spec(a.spec), out, **{k: json.loads(v) for k, v in (x.split("=", 1) for x in a.override)})
