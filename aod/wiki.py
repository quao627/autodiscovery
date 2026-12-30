"""Checks a wiki for form, never for content."""
import shutil, re
from pathlib import Path


def files(root):
    root = Path(root)
    return sorted((p for p in root.rglob("*.md") if p.is_file() and not p.is_symlink()), key=lambda p: (p.name != "index.md", str(p)))


def text(root):
    return "\n\n".join(f"===== {p.relative_to(root)} =====\n{p.read_text(errors='replace')}" for p in files(root))


def lint(root, done_runs, max_words, need_citations=True):
    problems, fs = [], files(root)
    if Path(root) / "index.md" not in fs:
        return ["wiki/index.md is missing"]
    body = "\n".join(p.read_text(errors="replace") for p in fs)
    words = len(body.split())
    if words > max_words:
        problems.append(f"the wiki has {words} words; the limit is {max_words}")
    cited = {int(x) for x in re.findall(r"\bE(\d{3})\b", body)}
    if bad := sorted(cited - set(done_runs)):
        problems.append("cites runs that do not exist or did not finish: " + ", ".join(f"E{x:03d}" for x in bad))
    if need_citations and not cited:
        problems.append("no run is cited; cite runs as E001")
    for p in fs:
        for link in re.findall(r"\]\(([^)#\s]+\.md)(?:#[^)]*)?\)", p.read_text(errors="replace")):
            if "://" not in link and not (p.parent / link).exists():
                problems.append(f"{p.relative_to(root)} links to {link}, which does not exist")
    return problems


def freeze(root, final):
    """Copy the wiki out of the agent's reach. This copy is what the exam uses."""
    shutil.rmtree(final, ignore_errors=True); final.mkdir(parents=True)
    for p in files(root):
        q = final / p.relative_to(root); q.parent.mkdir(parents=True, exist_ok=True); q.write_text(p.read_text(errors="replace"))
