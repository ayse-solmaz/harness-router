"""Yaz-test et-düzelt yönteminin testleri (Ollama gerekmez):  python -X utf8 tests/test_code_repair.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from experiments.code_repair.harness import TestAndRepair, check, unsafe, visible_test  # noqa: E402
from harness_router.harnesses import DirectAnswer  # noqa: E402
from harness_router.llm import Completion  # noqa: E402
from harness_router.tasks import Task, load_tasks  # noqa: E402

TestAndRepair.__test__ = False       # pytest bunu test sınıfı sanmasın
Q = "Write a function to add.\nYour code should pass this test:\nassert add(1, 2) == 3"
TASK = Task(id="c", category="code", question=Q, entry_point="add",
            tests=["assert add(1, 2) == 3", "assert add(5, 5) == 10"])
GOOD, BAD = "def add(a, b):\n    return a + b", "def add(a, b):\n    return a - b"


class Scripted:
    def __init__(self, codes):
        self.codes, self.seen = list(codes), []

    def chat(self, model, messages, **kw):
        self.seen.append((messages, kw))
        return Completion(f"```python\n{self.codes.pop(0)}\n```", 1, 1, 0.0)


def test_repair_shows_error_and_stops_when_passing():
    c, h = Scripted([BAD, GOOD, BAD]), TestAndRepair()
    r = h.run(c, "m", TASK)
    assert r.answer == GOOD and r.n_calls == 2 and h.passed_at == 2 and h.first == BAD, r
    fb = c.seen[1][0][-1]["content"]
    assert "returned -1" in fb and "add(5, 5)" not in fb          # gizli test modele gösterilmez


def test_first_try_is_identical_to_direct():
    a, b = Scripted([GOOD]), Scripted([GOOD])
    DirectAnswer().run(a, "m", TASK)
    TestAndRepair().run(b, "m", TASK)
    assert a.seen == b.seen


def test_falls_back_to_first_answer():
    r = TestAndRepair(tries=3).run(Scripted([BAD, "def add(a, b): return 0", "x ="]), "m", TASK)
    assert r.answer == BAD and r.n_calls == 3 and not r.error


def test_resample_never_shows_feedback():
    c = Scripted([BAD, BAD, GOOD])
    r = TestAndRepair(feedback=False).run(c, "m", TASK)
    assert r.answer == GOOD and all(m == c.seen[0][0] for m, _ in c.seen)
    assert [k.get("seed") for _, k in c.seen] == [None, 1, 2]


def test_unsafe_code_is_not_run():
    mark = ROOT / "tests" / "_kacak.txt"
    for code in ("import os\nos.remove('x')", "import subprocess", "from pathlib import Path",
                 "import socket", f"open({str(mark)!r}, 'w').write('x')", "().__class__.__bases__",
                 "import sys\nsys.modules['os'].system('dir')", "from sys import modules"):
        assert unsafe(code), code
        assert not check(code + "\n" + GOOD, "assert add(1, 2) == 3")[0]
    assert not mark.exists()
    assert unsafe("import math, re\nfrom collections import Counter\nclass A:\n    def __init__(self): pass") is None


def test_check_reports_reason():
    t = "assert add(1, 2) == 3"
    assert check(GOOD, t) == (True, "")
    assert "SyntaxError" in check("def add(:", t)[1] and "NameError" in check("def sub(): pass", t)[1]
    assert "did not finish" in check("while True: pass", t, timeout=1)[1]


def test_fresh_tasks_were_never_used():
    fresh = load_tasks(ROOT / "experiments/code_repair/data/fresh.jsonl")
    used = {json.loads(x)["id"] for f in ("tasks_small", "tasks_large")
            for x in (ROOT / f"data/{f}.jsonl").read_text(encoding="utf-8").splitlines()}
    assert len({t.id for t in fresh}) == 100 and not used & {t.id for t in fresh}
    assert all(visible_test(t.question) and visible_test(t.question) in [x.strip() for x in t.tests] for t in fresh)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
