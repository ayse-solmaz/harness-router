"""Ollama gerektirmeyen hızlı testler:  python -m pytest tests  veya  python tests/test_grading.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from harness_router.tasks import extract_answer, grade, load_tasks, normalize_for_vote  # noqa: E402
from harness_router.tools import calculator, call_tool  # noqa: E402

TASKS = {t.id: t for t in load_tasks(Path(__file__).parent.parent / "data" / "sample_tasks.jsonl")}

GOOD_RLE = '''def rle(s):
    out, i = [], 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        out.append(s[i] + str(j - i))
        i = j
    return "".join(out)'''


def test_code_grader():
    t = TASKS["c4"]
    assert grade(t, extract_answer(f"Here:\n```python\n{GOOD_RLE}\n```", t))
    assert not grade(t, "def rle(s): return s")
    assert not grade(t, "")


def test_math_extraction():
    t = TASKS["m6"]
    assert extract_answer("so it is $37.40.\nANSWER: $37.40", t) == "37.40"
    assert grade(t, "37.40")
    assert extract_answer("Final Answer: 1,200 dollars", t) == "1200"
    assert normalize_for_vote("18.0", t) == normalize_for_vote("18", t)


def test_tools():
    assert calculator("48213 // 127") == "379"
    assert calculator("__import__('os')").startswith("ERROR")
    assert call_tool("lookup", "zorvak_population") == "48213"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
