"""Trains conditions on the GPUs. Used for the agent's experiments and for the test alike."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from queue import Queue

from . import sandbox


class Lab:
    def __init__(self, workspace, spec):
        self.workspace, self.spec = workspace, spec
        self.free_gpus = Queue()  # a GPU is listed once for every run it can take at the same time
        for gpu in spec.gpus * spec.runs_per_gpu:
            self.free_gpus.put(gpu)

    def run_all(self, conditions, folder):
        """{name: condition} -> {name: result}, as many at once as the GPUs allow."""
        with ThreadPoolExecutor(max_workers=len(self.spec.gpus) * self.spec.runs_per_gpu) as pool:
            results = pool.map(lambda name: self.run(conditions[name], folder / name), conditions)
            return dict(zip(conditions, results))

    def run(self, condition, folder):
        """Runs the case's train.py. Returns what it wrote to result.json, or {"error": ...}; always with gpu_seconds."""
        folder.mkdir(parents=True, exist_ok=True)
        folder.chmod(0o777)
        condition_file = folder.with_suffix(".json")
        condition_file.write_text(json.dumps(condition))
        mounts = [
            sandbox.Mount(folder, "work", writable=True),
            sandbox.Mount(self.workspace.cache, "cache", writable=True),
            sandbox.Mount(self.workspace.code / "train.py", "train.py"),
            sandbox.Mount(condition_file, "condition.json"),
        ]
        gpu = self.free_gpus.get()
        start = time.time()
        try:
            code, output = sandbox.run("python3 /home/train.py /home/condition.json /home/work", mounts, seconds=60 * self.spec.max_minutes, gpu=gpu)
        finally:
            self.free_gpus.put(gpu)
        seconds = time.time() - start

        result = self._read_result(folder / "result.json", code)
        if result is None:
            result = {"error": f"exit code {code} after {seconds:.0f}s (limit {self.spec.max_minutes} min)\n{output[-1500:]}"}
        return {**result, "gpu_seconds": round(seconds / self.spec.runs_per_gpu, 1)}

    def _read_result(self, file, code):
        """None if there is no valid result. The agent's code ran in this folder, so do not trust the file or follow links."""
        if code != 0 or file.is_symlink():
            return None
        try:
            result = json.loads(file.read_text())
            self.spec.metric.check(result[self.spec.metric.name])
            return result
        except (OSError, ValueError, KeyError, TypeError):
            return None
