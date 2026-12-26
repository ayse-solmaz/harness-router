"""Mevcut görev setini bozmadan büyütür (yalnızca matematik ve kod).

Eski görevler aynı sırayla başta kalır, yenileri arkaya eklenir; böylece daha önce
koşulmuş hücreler geçerliliğini korur. data/kb.json'a dokunmaz.

    python -m harness_router.extend_tasks --n 100 --out data/tasks_large.jsonl
"""
from __future__ import annotations

import argparse
import json
import random

from .prepare_data import ROOT, gsm8k_tasks, mbpp_tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/tasks_small.jsonl")
    ap.add_argument("--n", type=int, default=100, help="kategori başına toplam görev")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="data/tasks_large.jsonl")
    a = ap.parse_args()

    base = [json.loads(l) for l in (ROOT / a.base).read_text(encoding="utf-8").split("\n") if l.strip()]
    rng = random.Random(a.seed)
    out = []
    for cat, make in (("math", gsm8k_tasks), ("code", mbpp_tasks)):
        old = [t for t in base if t["category"] == cat][:a.n]
        seen = {t["id"] for t in old}
        new = [t for t in make(10 ** 6, rng) if t["id"] not in seen]
        out += old + new[:a.n - len(old)]
    (ROOT / a.out).write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in out),
                              encoding="utf-8")
    print(f"{len(out)} görev -> {a.out}")


if __name__ == "__main__":
    main()
