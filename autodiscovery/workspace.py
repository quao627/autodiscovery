"""The run folder. Every path is defined here and nowhere else."""
import shutil
from pathlib import Path


class Workspace:
    def __init__(self, root):
        self.root = Path(root)
        self.spec = self.root / "spec.json"              # holds the test, so the agent never sees it
        self.case = self.root / "case.md"

        # what the agent sees as its working folder
        self.work = self.root / "work"
        self.wiki = self.work / "wiki"                   # the agent writes here
        self.code = self.work / "code"                   # read-only: the training code
        self.results = self.root / "results"             # read-only, shown to the agent as work/results

        # research
        self.chat = self.root / "chat"                   # Claude Code's own folder
        self.transcript = self.root / "transcript.jsonl"
        self.finished = self.root / "finished"           # exists once the agent is done
        self.cache = self.root / "cache"                 # compiled networks

        # exam
        self.exam_runs = self.root / "test"
        self.answers = self.root / "answers.json"
        self.truth = self.root / "truth.json"
        self.report = self.root / "report.md"

    def create(self, case, spec):
        """`case` is a folder in cases/. The spec is written last, so its presence means that setup is complete."""
        for folder in (self.work, self.wiki, self.code, self.work / "results", self.results, self.cache, self.chat):
            folder.mkdir(parents=True, exist_ok=True)
        self.wiki.chmod(0o777)
        self.cache.chmod(0o777)
        self.work.chmod(0o1777)  # sticky: the agent can add files but not replace wiki/ or code/
        shutil.copy(case / "train.py", self.code)
        shutil.copy(case / "case.md", self.case)
        spec.save(self.spec)

    def read_wiki(self):
        """All pages as one text, index.md first. Links are skipped: they could point at files outside the wiki."""
        inside = self.wiki.resolve()
        pages = [p for p in self.wiki.rglob("*.md") if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(inside)]
        pages.sort(key=lambda p: (p != self.wiki / "index.md", str(p)))
        return "\n\n".join(f"===== {p.relative_to(self.wiki)} =====\n{p.read_text(errors='replace')}" for p in pages)
