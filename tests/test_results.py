"""README'deki sayıları ham sonuçlardan yeniden hesaplar (Ollama gerekmez, birkaç saniye).

    python -X utf8 tests/test_results.py      veya      python -m pytest tests
"""
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from harness_router.config import cost_units  # noqa: E402
from harness_router.report import (accuracy, cell, load, rule_vs_baseline,  # noqa: E402
                                   table)
from harness_router.tasks import load_tasks  # noqa: E402

SMALL, LARGE = load("small"), load("large")
README = (ROOT / "README.md").read_text(encoding="utf-8")


def _complete(rows, tasks_file, models, limit):
    ids = {t.id for t in load_tasks(ROOT / "data" / tasks_file, None, limit)}
    seen = Counter((r["model"], r["harness"], r["task_id"]) for r in rows)
    assert max(seen.values()) == 1, "aynı hücre iki kez yazılmış"
    assert len(seen) == models * 6 * len(ids), "eksik hücre var"
    assert {r["task_id"] for r in rows} == ids


def test_matrices_complete():
    _complete(SMALL, "tasks_small.jsonl", 4, 25)      # 4 model x 6 harness x 75 görev = 1800
    _complete(LARGE, "tasks_large.jsonl", 2, 100)      # 2 model x 6 harness x 200 görev = 2400
    assert (len(SMALL), len(LARGE)) == (1800, 2400)


def test_costs_match_formula():
    for r in SMALL + LARGE:
        want = cost_units(r["model"], r["prompt_tokens"], r["completion_tokens"])
        assert abs(r["cost"] - want) < 1e-9, r["task_id"]


def test_failed_runs_are_not_correct():
    assert not any(r["correct"] for r in SMALL + LARGE if r["error"])


def test_readme_tables():
    for line in (table(LARGE, ["1.5b", "7b"], ["math", "code"])
                 + table(SMALL, ["0.5b", "1.5b", "3b", "7b"], ["math", "code", "tool"])):
        assert line in README, f"README güncel değil: {line}"


def test_simple_rule():
    r = rule_vs_baseline(LARGE)
    assert round(r["rule_acc"], 4) == 0.745 and round(r["base_acc"], 4) == 0.735
    assert round(r["rule_cost"], 2) == 3.38 and round(r["base_cost"], 2) == 5.32
    assert round(r["saving"], 3) == 0.365
    d, lo, hi = r["diff"]
    assert lo < 0 < hi, "doğruluk farkı artık anlamlı; README'deki yorumu güncelle"
    assert "| 74,5 | 3,38 |" in README and "| 73,5 | 5,32 |" in README and "%36,5" in README


def test_small_sample_was_lucky():
    # README'deki uyarı: 7B + direct matematikte ilk 25 soru ile sonraki 75 soru
    first = {r["task_id"] for r in SMALL}
    c = cell(LARGE, "7b", "math", "direct")
    old = {k: v for k, v in c.items() if k in first}
    new = {k: v for k, v in c.items() if k not in first}
    assert (len(old), len(new)) == (25, 75)
    assert round(accuracy(old) * 100) == 72 and round(accuracy(new) * 100) == 31
    cut = [r for r in c.values() if r["completion_tokens"] >= 128]
    assert len(cut) == 17 and sum(r["correct"] for r in cut) == 2


def test_readme_matches_saved_curves():
    # kayıtlı learning_curve çıktısı; yeniden üretmek için README'deki komut
    joint = (ROOT / "results/curve_joint.txt").read_text(encoding="utf-8")
    harness = (ROOT / "results/curve_harness.txt").read_text(encoding="utf-8")

    def last(text, name):       # 160 eğitim görevindeki (doğruluk, maliyet)
        row = next(l for l in text.splitlines() if l.startswith(name + " "))
        return re.findall(r"([\d.]+) \(([\d.]+)\)", row)[-1]

    tr = lambda s: s.replace(".", ",")
    for text, names in ((joint, ["router", "tablo kuralı", "router λ=0.05"]),
                        (harness, ["router", "tablo kuralı", "router λ=0.05"])):
        for n in names:
            acc, c = last(text, n)
            want = f"| {tr(f'{float(acc) * 100:.1f}')} | {tr(c)} |"
            assert any(n.replace("0.05", "0,05") in l and want in l
                       for l in README.splitlines()), (n, want)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
