"""Keeps one research agent going until its wiki is accepted."""
import json, shutil, subprocess, sys, time, uuid
from pathlib import Path
from . import claude, sandbox, wiki

ROOT = Path(__file__).parent.parent
GOAL = {"score": "score", "discovery": "discovery", "memory": "discovery"}
CODA = {"score": "", "discovery": " A good answer predicts experiments nobody has run yet."}


def prepare(camp, cfg, led, run_id, arm):
    d = Path(camp) / run_id
    led.add_run(run_id, arm, 0 if arm == "memory" else cfg["agent_gpu_hours"])
    sandbox.make_workspace(d / "work")
    (d / "claude").mkdir(exist_ok=True)
    goal = GOAL[arm]
    (d / "goal.md").write_text(f"# Your goal\n**{cfg['goals'][goal]}**{CODA[goal]}\n")
    task = ROOT / "tasks" / cfg["name"]
    if arm != "memory" and (task / "public").exists():
        shutil.copytree(task / "public", d / "work" / "code", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__*"))
    (d / "mcp.json").write_text(json.dumps({"mcpServers": {"lab": {"command": sys.executable, "args": ["-m", "aod.mcp_server", str(camp), run_id], "env": {"PYTHONPATH": str(ROOT)}}}}))
    return d


def run_claude(cmd, prompt, d, deadline, silent_s=3600):
    """One Claude Code process. Killed when it writes nothing for an hour (no tool blocks that long) or at the deadline."""
    log = d / "transcript.jsonl"
    with open(log, "a") as out, open(d / "stderr.txt", "a") as err:
        t0 = time.time()
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=out, stderr=err, text=True, env=claude.env(), cwd=d / "claude")
        p.stdin.write(prompt); p.stdin.close()
        while p.poll() is None:
            time.sleep(2)
            if time.time() > deadline or time.time() - max(t0, log.stat().st_mtime) > silent_s:
                p.kill(); p.wait()
                return "killed"
        return p.returncode


def drive(camp, cfg, led, run_id, arm):
    d = prepare(camp, cfg, led, run_id, arm)
    system = (ROOT / "guidance" / ("memory.md" if arm == "memory" else "meta.md")).read_text().replace("{metric}", cfg["metric"]["name"])
    brief = (ROOT / "tasks" / cfg["name"] / "brief.md").read_text()
    goal = (d / "goal.md").read_text()
    sid_file, fails = d / "session", 0
    deadline = led.run(run_id)["created"] + 3600 * (cfg["wall_hours"] + cfg["grace_hours"])
    while not led.run(run_id)["finished"]:
        if time.time() > deadline:  # one stuck agent must not cost us the study
            wiki.freeze(d / "work" / "wiki", d / "wiki_final"); (d / "FORCED").touch(); led.finish(run_id)
            print(f"[{run_id}] out of time: wiki taken as it stands", flush=True)
            break
        fresh = not sid_file.exists()
        if fresh:
            sid_file.write_text(str(uuid.uuid4()))
            prompt = f"{brief}\n{goal}\nBegin."
        else:
            prompt = f"You are not finished: `finish` has not accepted your wiki yet. Your goal again:\n\n{goal}\nCall `status` if you have one, then continue." if arm != "memory" else f"`finish` has not accepted your wiki yet. {goal}\nContinue."
        sid = sid_file.read_text()
        cmd = [*claude.base(cfg), "--mcp-config", str(d / "mcp.json"), "--allowedTools", "mcp__lab", "--system-prompt", system, "--verbose", "--output-format", "stream-json",
               *(["--session-id", sid] if fresh else ["--resume", sid])]
        t0 = time.time()
        err0 = (d / "stderr.txt").stat().st_size if (d / "stderr.txt").exists() else 0
        code = run_claude(cmd, prompt, d, deadline)
        lost = "No conversation found" in (d / "stderr.txt").read_text()[err0:]
        last = (d / "transcript.jsonl").read_text().strip().rsplit("\n", 1)[-1]
        ok = code == 0 and '"type":"result"' in last and '"is_error":false' in last
        print(f"[{run_id}] claude exited {code} ok={ok} after {time.time() - t0:.0f}s {'' if ok else last[-300:]}", flush=True)
        if ok:
            fails = 0
            continue
        fails += 1
        if lost or (fresh and time.time() - t0 < 60):
            sid_file.unlink()  # the session never got going
        time.sleep(max(0, min(1800, 60 * 2 ** (fails - 1), deadline - time.time())))  # rate limits and outages: wait and resume
