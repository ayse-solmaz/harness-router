"""Bir (model, harness, kategori) hücresini Ollama ile yeniden koşup kayıtla karşılaştırır.

    python -X utf8 tests/rerun_cell.py --model qwen2.5:7b --harness direct --category math
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from harness_router.harnesses import HARNESSES, SelfConsistency  # noqa: E402
from harness_router.llm import make_client  # noqa: E402
from harness_router.report import accuracy, cell, load  # noqa: E402
from harness_router.tasks import grade, load_tasks  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen2.5:7b")
ap.add_argument("--harness", default="direct", choices=list(HARNESSES))
ap.add_argument("--category", default="math", choices=["math", "code"])
ap.add_argument("--limit", type=int, default=None)
a = ap.parse_args()

HARNESSES["self_consistency"] = SelfConsistency(k=3)      # matristeki ayar
rec = cell(load("large"), a.model.split(":")[1], a.category, a.harness)
client, n, ok, same = make_client("ollama", None), 0, 0, 0
for t in load_tasks(ROOT / "data/tasks_large.jsonl", [a.category], a.limit):
    r = HARNESSES[a.harness].run(client, a.model, t)
    n += 1
    ok += not r.error and grade(t, r.answer)
    same += r.answer[:2000] == rec[t.id]["answer"]
    print(f"[{n}] {t.id} {'aynı' if r.answer[:2000] == rec[t.id]['answer'] else 'FARKLI'}", flush=True)
print(f"\nyeni doğruluk {ok / n:.2f} | kayıt (tüm hücre) {accuracy(rec):.2f} | aynı cevap {same}/{n}")
