"""Owns the GPUs. One thread per slot takes experiments from the ledger and runs the task's trusted code."""
import ctypes, json, os, shutil, signal, subprocess, sys, threading, time
from pathlib import Path


def _die_with_parent():
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)


class Scheduler:
    def __init__(self, camp, cfg, ledger, runner=None):
        self.camp, self.cfg, self.led = Path(camp), cfg, ledger
        self.runner = runner or [sys.executable, "-m", f"tasks.{cfg['name']}.run"]
        self.stop = threading.Event()
        self.threads = []

    def start(self):
        self.led.requeue_orphans()
        for g in self.cfg["gpus"]:
            for k in range(self.cfg["slots_per_gpu"]):
                t = threading.Thread(target=self.loop, args=(g,), name=f"gpu{g}.{k}", daemon=True)
                t.start(); self.threads.append(t)
        return self

    def loop(self, gpu):
        while not self.stop.is_set():
            try:
                e = self.led.claim()
                if e:
                    self.execute(e, gpu)
                    continue
            except Exception as err:  # a slot must survive anything
                print(f"[scheduler] slot error: {err!r}", flush=True)
            self.stop.wait(1)

    def execute(self, e, gpu):
        tag = f"E{e['n']:03d}"
        out = self.camp / e["run_id"] / "raw" / tag
        shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
        (out / "job.json").write_text(json.dumps({"conditions": json.loads(e["spec"])["conditions"]}))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TORCHINDUCTOR_CACHE_DIR=str(self.camp.parent / ".compile_cache"), OMP_NUM_THREADS="1")
        limit = 3 * e["reserved"] * self.cfg["slots_per_gpu"] + 120
        t0 = time.time()
        with open(out / "log.txt", "w") as log:
            try:
                code = subprocess.run([*self.runner, str(out / "job.json"), str(out)], stdout=log, stderr=log, env=env, timeout=limit,
                                      cwd=Path(__file__).parent.parent, preexec_fn=_die_with_parent).returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        seconds = (time.time() - t0) / self.cfg["slots_per_gpu"]
        if code != 0:
            err = (out / "log.txt").read_text(errors="replace")[-1500:]
            status = self.led.infra_failure(e["run_id"], e["n"], f"exit {code}: {err}")
            print(f"[scheduler] {e['run_id']} {tag} exit {code} -> {status}", flush=True)
            time.sleep(5)
            return
        result = json.loads((out / "summary.json").read_text())
        work = self.camp / e["run_id"] / "work"
        if work.exists():
            dst = work / "results" / tag
            shutil.copytree(out, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("log.txt", "job.json"))
            for p in [dst, *dst.iterdir()]:
                p.chmod(0o755 if p.is_dir() else 0o644)
        for p in out.glob("*.pt"):  # the agent's copy is enough, and it cannot change it
            p.unlink()
        self.led.complete(e["run_id"], e["n"], result, min(seconds, e["reserved"]))
