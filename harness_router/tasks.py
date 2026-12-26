"""Görev formatı, cevap çıkarma ve puanlama.

JSONL satırı:
  {"id": "m1", "category": "math", "question": "...", "answer": "42"}
  {"id": "c1", "category": "code", "question": "...", "entry_point": "f",
   "tests": ["assert f(1) == 2"]}
  {"id": "t1", "category": "tool", "question": "...", "answer": "1234"}
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Task:
    id: str
    category: str                       # math | code | tool
    question: str
    answer: str = ""
    entry_point: str = ""
    tests: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def load_tasks(path: str | Path, categories: list[str] | None = None,
               limit_per_category: int | None = None) -> list[Task]:
    tasks, counts = [], {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        t = Task(**{k: d[k] for k in Task.__dataclass_fields__ if k in d})
        if categories and t.category not in categories:
            continue
        if limit_per_category and counts.get(t.category, 0) >= limit_per_category:
            continue
        counts[t.category] = counts.get(t.category, 0) + 1
        tasks.append(t)
    return tasks


# ---------------------------------------------------------------- cevap çıkarma

_CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
_ANSWER_RE = re.compile(r"(?:ANSWER|Final Answer)\s*:\s*(.+)", re.I)
_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def extract_answer(text: str, task: Task, fallback_text: str | None = None) -> str:
    if task.category == "code":
        for src in (text, fallback_text or ""):
            blocks = _CODE_RE.findall(src)
            if blocks:
                return blocks[-1].strip()
        return text.strip()
    m = _ANSWER_RE.findall(text)
    ans = m[-1].strip() if m else text.strip()
    # sayısal görevlerde son sayıyı al ("$1,200 dollars" -> "1200")
    nums = _NUM_RE.findall(ans) or (_NUM_RE.findall(text) if not m else [])
    if nums:
        return nums[-1].replace(",", "").rstrip(".")
    return ans.splitlines()[0] if ans else ""


def _to_float(s: str) -> float | None:
    try:
        return float(str(s).replace(",", "").replace("$", "").strip())
    except ValueError:
        return None


def normalize_for_vote(ans: str, task: Task) -> str:
    if task.category == "code":
        lines = [l.rstrip() for l in ans.splitlines()
                 if l.strip() and not l.strip().startswith("#")]
        return "\n".join(lines)
    f = _to_float(ans)
    return f"{f:.6g}" if f is not None else ans.strip().lower()


# ---------------------------------------------------------------- puanlama

def grade(task: Task, answer: str) -> bool:
    if task.category == "code":
        return _run_code_tests(answer, task.tests)
    a, b = _to_float(answer), _to_float(task.answer)
    if a is not None and b is not None:
        return abs(a - b) <= 1e-6 * max(1.0, abs(b))
    return answer.strip().lower() == task.answer.strip().lower()


def _run_code_tests(code: str, tests: list[str], timeout: float = 10.0) -> bool:
    """Model kodunu ayrı bir süreçte, izole modda (-I) ve zaman aşımıyla çalıştırır.
    Not: Bu gerçek bir sandbox değil; güvenilmeyen ölçekte Docker kullan."""
    if not code.strip():
        return False
    src = code + "\n\n" + "\n".join(tests) + "\n"
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "solution.py"
        f.write_text(src, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-I", str(f)], cwd=d, capture_output=True,
                               timeout=timeout)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False
