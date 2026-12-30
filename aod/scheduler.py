"""Owns the GPUs. One thread per slot takes experiments from the ledger and runs the task's trusted code."""
import ctypes, json, os, shutil, signal, subprocess, sys, threading, time
from pathlib import Path
from . import sandbox
from .task import ROOT, Task


def _die_with_parent():
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)


class Scheduler:
    def __init__(self, camp, cfg, ledger):
        self.camp, self.cfg, self.led = Path(camp), cfg, ledger
        self.task, self.src = Task(cfg), self.camp / "src"
        self.stop = threading.Event()
        self.threads = []

    def start(self):
        self.led.requeue_orphans(); self.stage()
        for g in self.cfg["gpus"]:
            for k in range(self.cfg["slots_per_gpu"]):
                t = threading.Thread(target=self.loop, args=(g,), name=f"gpu{g}.{k}", daemon=True)
                t.start(); self.threads.append(t)
        return self

    def loop(self, gpu):
        while not self.stop.is_set():
            e = None
            try:
                e = self.led.claim()
                if e:
                    self.execute(e, gpu)
                    continue
            except Exception as err:  # a slot must survive anything
                print(f"[scheduler] slot error: {err!r}", flush=True)
                if e:
                    self.led.fail(e["run_id"], e["n"], repr(err))
            self.stop.wait(1)

    def stage(self):
        """A copy of the training code without the exam or anything else agents must not see. It also pins the code for the whole study."""
        if not self.src.exists():
            tmp = self.camp / "src.tmp"; shutil.rmtree(tmp, ignore_errors=True); (tmp / "aod").mkdir(parents=True)
            shutil.copy(ROOT / "aod" / "run.py", tmp / "aod")
            shutil.copytree(self.task.dir, tmp / "tasks" / self.task.name, ignore=shutil.ignore_patterns("hooks.py", "*.yaml", "*.md", "__pycache__"))
            tmp.chmod(0o755); tmp.rename(self.src)

    def command(self, job, out, gpu, own_code, run_id, limit):
        cmd = ["-m", "aod.run", self.task.name]
        if not own_code:
            return [sys.executable, *cmd, str(job), str(out)], dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TORCHINDUCTOR_CACHE_DIR=str(self.camp.parent / ".compile_cache"), OMP_NUM_THREADS="1")
        cache = self.camp / run_id / "compile_cache"; cache.mkdir(exist_ok=True)  # its own: agent code could tamper with a shared one
        for d in (out, cache):
            d.chmod(0o777)
        inner = " ".join(["cd /home/src && exec python", *cmd, "/home/job.json", "/home/out"])
        mounts = [(self.src, "/home/src", False), (job, "/home/job.json", False), (out, "/home/out", True), (cache, "/home/cache", True)]
        return sandbox.command(out, inner, limit, gpu, mounts, dict(TORCHINDUCTOR_CACHE_DIR="/home/cache", PYTHONPATH="/home/src:/home/site")), None

    def execute(self, e, gpu):
        tag, run = f"E{e['n']:03d}", self.camp / e["run_id"]
        out, job, log = run / "raw" / tag, run / "raw" / f"{tag}.json", run / "raw" / f"{tag}.log"
        shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
        conds = json.loads(e["spec"])["conditions"]
        job.write_text(json.dumps({"conditions": conds})); job.chmod(0o644)
        own_code, slots = self.task.has_code(conds), self.cfg["slots_per_gpu"]
        limit = int(e["reserved"] * slots * (1 if own_code else 3) + 120)
        cmd, env = self.command(job, out, gpu, own_code, e["run_id"], limit)
        t0 = time.time()
        with open(log, "w") as f:
            try:
                code = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=f, env=env, timeout=limit + 30, cwd=self.src, preexec_fn=_die_with_parent).returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        charge = min((time.time() - t0) / slots, e["reserved"])
        files = [p for p in out.iterdir() if p.is_file() and not p.is_symlink()]  # agent code wrote here: never follow a link
        try:
            if code != 0:
                raise RuntimeError(f"exit {code}: {log.read_text(errors='replace')[-1500:]}")
            if out / "summary.json" not in files:
                raise RuntimeError("no summary.json")
            result = json.loads((out / "summary.json").read_text())
            if bad := [c["name"] for c in conds if not self.task.valid(result[c["name"]][self.task.metric["name"]], c)]:
                raise RuntimeError(f"invalid {self.task.metric['name']} for {bad}")
        except (RuntimeError, ValueError, KeyError, TypeError) as err:
            status = self.led.fail(e["run_id"], e["n"], str(err), charge if own_code else None)
            print(f"[scheduler] {e['run_id']} {tag} {str(err)[:200]} -> {status}", flush=True)
            time.sleep(5)
            return
        if (run / "work").exists():
            dst = run / "work" / "results" / tag; dst.mkdir(parents=True, exist_ok=True); dst.chmod(0o755)
            for p in files:
                shutil.copyfile(p, dst / p.name); (dst / p.name).chmod(0o644)
        for p in out.glob("*.pt"):  # the agent's copy is enough, and it cannot change it
            p.unlink()
        self.led.complete(e["run_id"], e["n"], result, charge)
