"""Görev setini doğrular: MBPP referans çözümleri kendi testlerini geçmeli, matematik ve
araç cevapları sayı olmalı, araç görevlerinin anahtarları KB'de bulunmalı.

    python tests/validate_tasks.py data/tasks_small.jsonl
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from harness_router.tasks import _to_float, grade, load_tasks  # noqa: E402
from harness_router.tools import lookup  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else "data/tasks_small.jsonl"
tasks = load_tasks(path)
bad = []
for t in tasks:
    if t.category == "code":
        if not grade(t, t.meta["reference"]):
            bad.append((t.id, "referans çözüm testleri geçmiyor"))
    elif _to_float(t.answer) is None:
        bad.append((t.id, f"sayısal olmayan cevap: {t.answer!r}"))
    if t.category == "tool":
        names = [w for w in t.question.replace("?", " ").replace(",", " ").split()
                 if w[0].isupper() and w.lower() not in {"what", "how", "a", "use", "the"}]
        for n in names:
            r = lookup(n)
            if r.startswith("NOT_FOUND") and "Candidate keys" in r and "..." in r:
                bad.append((t.id, f"KB'de yok: {n}"))

print(f"{len(tasks)} görev, {len(bad)} sorun")
for b in bad:
    print("  ", *b)

# lookup'ın doğal dil varyasyonlarını çözebildiğini kontrol et
for q in ["Otdra population", "population of otdra", "oten_population", "Oten"]:
    print(f"lookup({q!r}) -> {lookup(q)[:90]}")
