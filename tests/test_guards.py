"""The guarantees a study rests on: the sandbox holds, predictions are locked, budgets are kept, the exam stays unseen."""
import json, re, shutil, sqlite3, uuid
from pathlib import Path
import pytest
from aod import sandbox
from aod.ledger import Ledger, OverBudget
from aod.mcp_server import Session
from tasks.grokking import exam, space

ROOT = Path(__file__).parent.parent
SPEC = dict(question="q", expect="x", conditions=[dict(name="A", wd=[[0, 1.0]], max_steps=3000)],
            hypotheses=[dict(name="x", claim="c", predicted_G={"A": 2000}), dict(name="y", claim="c", predicted_G={"A": 1000})])


@pytest.fixture
def camp():
    p = Path("/data/aod/test") / uuid.uuid4().hex[:8]; p.mkdir(parents=True)
    yield p
    shutil.rmtree(p, ignore_errors=True)


@pytest.fixture
def sess(camp):
    (camp / "config.json").write_text(json.dumps(dict(name="grokking", slots_per_gpu=2, max_conditions=4, max_in_flight=99)))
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


def test_exam_unseen():
    pairs, conds = exam.build(); assert (pairs, conds) == exam.build()
    for q in pairs:  # agents cannot run any pair: the setting or the schedule is outside what they are allowed
        with pytest.raises(ValueError):
            for n in (q["a"], q["b"]):
                space.normalise(dict(conds[n], seed_block=0))
    told = [ROOT / "aod/mcp_server.py", *(ROOT / "guidance").glob("*.md"), ROOT / "tasks/grokking/brief.md", ROOT / "tasks/grokking/public/model.py"]
    assert not re.search(r"113|\bexam\b|\bmul\b", "".join(p.read_text() for p in told).lower())
