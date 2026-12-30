"""The record of every prediction, run and charge. SQLite; specs can never be edited or deleted."""
import json, sqlite3, time
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, arm TEXT, budget_s REAL, created REAL, finished REAL);
CREATE TABLE IF NOT EXISTS experiments(
  run_id TEXT, n INTEGER, spec TEXT NOT NULL, created REAL NOT NULL, status TEXT NOT NULL,
  reserved REAL NOT NULL, charged REAL NOT NULL DEFAULT 0, started REAL, ended REAL, retries INTEGER DEFAULT 0,
  result TEXT, shown INTEGER DEFAULT 0, PRIMARY KEY(run_id, n));
CREATE TRIGGER IF NOT EXISTS spec_locked BEFORE UPDATE OF run_id, n, spec, created ON experiments
  BEGIN SELECT RAISE(ABORT, 'predictions are locked'); END;
CREATE TRIGGER IF NOT EXISTS no_delete BEFORE DELETE ON experiments BEGIN SELECT RAISE(ABORT, 'append only'); END;
"""


class OverBudget(ValueError):
    pass


class Ledger:
    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.tx() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def tx(self):
        c = sqlite3.connect(self.path, timeout=60, isolation_level=None)
        c.row_factory = sqlite3.Row
        try:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("BEGIN IMMEDIATE")
            yield c
            if c.in_transaction:
                c.execute("COMMIT")
        except BaseException:
            if c.in_transaction:
                c.execute("ROLLBACK")
            raise
        finally:
            c.close()

    def add_run(self, run_id, arm, gpu_hours):
        with self.tx() as c:
            c.execute("INSERT OR IGNORE INTO runs VALUES(?,?,?,?,NULL)", (run_id, arm, gpu_hours * 3600, time.time()))

    def finish(self, run_id):
        with self.tx() as c:
            c.execute("UPDATE runs SET finished=? WHERE id=?", (time.time(), run_id))

    def run(self, run_id):
        with self.tx() as c:
            r = dict(c.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone())
            r["used_s"] = self._used(c, run_id)
            return r

    @staticmethod
    def _used(c, run_id):
        return c.execute("SELECT COALESCE(SUM(CASE WHEN status IN ('queued','running') THEN reserved ELSE charged END),0) FROM experiments WHERE run_id=?", (run_id,)).fetchone()[0]

    def submit(self, run_id, spec, reserve_s, max_in_flight=None):
        text = json.dumps(spec, sort_keys=True)
        with self.tx() as c:
            r = c.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            left = r["budget_s"] - self._used(c, run_id)
            if r["finished"]:
                raise ValueError("this run is finished")
            if reserve_s > left:
                raise OverBudget(f"this needs up to {reserve_s / 3600:.3f} GPU hours but only {left / 3600:.3f} are free; use fewer conditions, fewer seeds or a smaller max_steps")
            live = c.execute("SELECT COUNT(*) FROM experiments WHERE run_id=? AND status IN ('queued','running')", (run_id,)).fetchone()[0]
            if max_in_flight and live >= max_in_flight:
                raise ValueError(f"{live} experiments are already in flight; wait for one to finish")
            n = c.execute("SELECT COALESCE(MAX(n),0)+1 FROM experiments WHERE run_id=?", (run_id,)).fetchone()[0]
            c.execute("INSERT INTO experiments(run_id,n,spec,created,status,reserved) VALUES(?,?,?,?,'queued',?)", (run_id, n, text, time.time(), reserve_s))
            return n

    def claim(self):
        """Next queued experiment, favouring the run with the fewest running."""
        with self.tx() as c:
            r = c.execute("""SELECT e.*, (SELECT COUNT(*) FROM experiments x WHERE x.run_id=e.run_id AND x.status='running') busy
                             FROM experiments e WHERE status='queued' ORDER BY busy, created LIMIT 1""").fetchone()
            if r:
                c.execute("UPDATE experiments SET status='running', started=? WHERE run_id=? AND n=?", (time.time(), r["run_id"], r["n"]))
            return dict(r) if r else None

    def complete(self, run_id, n, result, charged):
        with self.tx() as c:
            c.execute("UPDATE experiments SET status='done', result=?, charged=?, ended=? WHERE run_id=? AND n=?", (json.dumps(result), charged, time.time(), run_id, n))

    def fail(self, run_id, n, error, charge=None, max_retries=2):
        """With charge: the agent's own code crashed, so it pays and learns why. Without: the crash is ours, so retry and never charge."""
        with self.tx() as c:
            k = c.execute("SELECT retries FROM experiments WHERE run_id=? AND n=?", (run_id, n)).fetchone()[0]
            status = "queued" if charge is None and k < max_retries else "failed"
            c.execute("UPDATE experiments SET status=?, retries=retries+1, result=?, charged=? WHERE run_id=? AND n=?", (status, json.dumps({"error": error}), charge or 0, run_id, n))
            return status

    def requeue_orphans(self):
        with self.tx() as c:
            return c.execute("UPDATE experiments SET status='queued' WHERE status='running'").rowcount

    def experiments(self, run_id):
        with self.tx() as c:
            rows = [dict(r) for r in c.execute("SELECT * FROM experiments WHERE run_id=? ORDER BY n", (run_id,))]
        for r in rows:
            r["spec"] = json.loads(r["spec"]); r["result"] = json.loads(r["result"]) if r["result"] else None
        return rows

    def mark_shown(self, run_id, n):
        with self.tx() as c:
            c.execute("UPDATE experiments SET shown=1 WHERE run_id=? AND n=?", (run_id, n))
