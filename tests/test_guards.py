"""The guarantees a study rests on: the sandbox holds, predictions are locked, budgets are kept, the exam stays unseen."""
import json, re, shutil, sqlite3, uuid
from pathlib import Path
import pytest
from aod import sandbox
from aod.ledger import Ledger, OverBudget
from aod.mcp_server import Session
from aod.task import Task, load_spec

ROOT = Path(__file__).parent.parent
TASKS = sorted(p.parent.name for p in (ROOT / "tasks").glob("*/task.yaml"))
SPEC = dict(question="q", expect="x", conditions=[dict(name="A", wd=[[0, 1.0]], max_steps=3000)],
            hypotheses=[dict(name="x", claim="c", predicted={"A": 2000}), dict(name="y", claim="c", predicted={"A": 1000})])


@pytest.fixture
def camp():
    p = Path("/data/aod/test") / uuid.uuid4().hex[:8]; p.mkdir(parents=True)
    yield p
    shutil.rmtree(p, ignore_errors=True)


@pytest.fixture
def sess(camp):
    (camp / "config.json").write_text(json.dumps(dict(load_spec("grokking"), max_in_flight=99)))
    Ledger(camp / "ledger.db").add_run("r1", "discovery", 0.2)
    return Session(camp, "r1")


def test_sandbox(camp):
    w = camp / "w"; sandbox.make_workspace(w); (camp / "secret.txt").write_text("ANSWER")
    _, out = sandbox.run(w, f"""echo hi > a.txt && cat a.txt
cat {camp}/secret.txt; cat {Path.home()}/.claude.json | head -c 20; sudo -n id
(exec 3<>/dev/tcp/1.1.1.1/443) && echo NETWORK
python -c "import torch; print('cuda', torch.cuda.is_available())"
mv results r2 && echo SWAPPED; rm -rf wiki && echo SWAPPED; touch results/x && echo WROTE; ls /home""", 60)
    assert "hi" in out and "cuda False" in out
    assert not [bad for bad in ("ANSWER", "oauth", "uid=0", "NETWORK", "SWAPPED", "WROTE") if bad in out], out
    assert out.split()[-3:] == ["python", "site", "work"]


def test_predictions_locked(sess):
    sess.submit(**SPEC)
    for q in ("UPDATE experiments SET spec='{}'", "DELETE FROM experiments"):
        with pytest.raises(sqlite3.IntegrityError), sess.led.tx() as c:
            c.execute(q)


def test_budget_kept(sess):
    with pytest.raises(OverBudget):
        while True:
            sess.submit(**SPEC)
    r = sess.led.run("r1"); assert 0 < r["used_s"] <= r["budget_s"]


@pytest.mark.parametrize("name", TASKS)
def test_task(name):
    """The spec is complete, and nothing in the exam could have been run, or even heard of, by an agent."""
    t = Task(load_spec(name)); pairs, conds = t.exam(); assert (pairs, conds) == t.exam()
    for c in t.spec["example"]:
        assert t.seconds(t.normalise(c)) > 0
    for q in pairs:
        with pytest.raises(ValueError):
            for n in (q["a"], q["b"]):
                t.normalise(dict(conds[n], seed_block=0))
    rec = t.exam_spec["recipe"]
    for s in rec["settings"]:
        t.recipe(s, rec["reference"], "x")
    told = "".join(p.read_text() for p in [ROOT / "aod/mcp_server.py", *(ROOT / "guidance").glob("*.md"), t.dir / "brief.md"]) + str(t.spec["goals"])
    assert not re.search(r"\bexam\b", told.lower())
