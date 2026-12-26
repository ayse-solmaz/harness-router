"""Kayıtlı bütün cevapları yeniden puanlar ve kayıttaki doğru/yanlış ile karşılaştırır (~1 dk).

    python -X utf8 tests/regrade.py

Dikkat: modellerin yazdığı Python kodunu ayrı süreçte çalıştırır; bu bir sandbox değildir.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from harness_router.report import load  # noqa: E402
from harness_router.tasks import grade, load_tasks  # noqa: E402

bad = 0
for name in ("small", "large"):
    tasks = {t.id: t for t in load_tasks(ROOT / f"data/tasks_{name}.jsonl")}
    rows = load(name)
    with ThreadPoolExecutor(6) as ex:
        again = list(ex.map(lambda r: not r["error"] and grade(tasks[r["task_id"]], r["answer"]), rows))
    diff = [r for r, ok in zip(rows, again) if ok != r["correct"]]
    bad += len(diff)
    print(f"{name}: {len(rows)} cevap, {len(diff)} fark")
    for r in diff:
        print("  ", r["model"], r["harness"], r["task_id"])
sys.exit(bool(bad))
