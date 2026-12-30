"""Calls the installed Claude Code with every built-in tool off."""
import json, os, subprocess, time
from pathlib import Path


def env():
    e = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC"))}
    return dict(e, MCP_TOOL_TIMEOUT="1900000", MCP_TIMEOUT="60000", MAX_MCP_OUTPUT_TOKENS="30000", DISABLE_AUTOUPDATER="1")


BASE = ["--tools", "", "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands"]


def base(cfg):
    return ["claude", "-p", "--model", cfg["model"], "--effort", cfg["effort"], "--max-budget-usd", str(cfg["max_usd_per_call"]), *BASE]


def ask(cfg, prompt, system, schema, log, check, tries=6):
    """One question, structured answer, no tools. `check` raises ValueError to reject an answer."""
    log = Path(log)
    if log.exists():
        return json.loads(log.read_text())["answer"]
    log.parent.mkdir(parents=True, exist_ok=True)
    note = ""
    for k in range(tries):
        r = subprocess.run([*base(cfg), "--no-session-persistence", "--system-prompt", system, "--output-format", "json", "--json-schema", json.dumps(schema)],
                           input=prompt + note, capture_output=True, text=True, env=env(), cwd=log.parent, timeout=3600)
        try:
            d = json.loads(r.stdout)
            d = d[-1] if isinstance(d, list) else d
            if d.get("is_error") or d.get("structured_output") is None:
                raise RuntimeError(str(d.get("result"))[:300])
            check(d["structured_output"])
        except ValueError as e:
            if isinstance(e, json.JSONDecodeError):
                print(f"[ask] {log.name}: {r.stdout[-200:]} {r.stderr[-200:]}", flush=True); time.sleep(min(900, 30 * 2 ** k)); continue
            note = f"\n\nYour previous answer was rejected: {e}. Answer again in full."
            continue
        except RuntimeError as e:
            print(f"[ask] {log.name}: {e}", flush=True); time.sleep(min(900, 30 * 2 ** k)); continue
        log.write_text(json.dumps(dict(answer=d["structured_output"], usd=d.get("total_cost_usd"), usage=d.get("usage"), prompt=prompt)))
        return d["structured_output"]
    raise RuntimeError(f"no valid answer for {log}")
