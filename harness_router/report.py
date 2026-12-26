"""README'deki ölçüm tablolarını ham sonuçlardan üretir.

    python -X utf8 -m harness_router.report

tests/test_results.py bu tabloların README'de aynen durduğunu denetler; sayılar elle yazılmaz.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
HARNESS_ORDER = ["direct", "cot", "constrained", "react", "plan_execute", "self_consistency"]


def load(name: str) -> list[dict]:
    """results/matrix_<name>.jsonl satırları."""
    with open(ROOT / f"results/matrix_{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def cell(rows, model, category, harness) -> dict[str, dict]:
    return {r["task_id"]: r for r in rows
            if (r["model"], r["category"], r["harness"]) == (f"qwen2.5:{model}", category, harness)}


def accuracy(c: dict) -> float:
    return sum(r["correct"] for r in c.values()) / len(c)


def cost(c: dict) -> float:
    return sum(r["cost"] for r in c.values()) / len(c)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Oran için %95 güven aralığı."""
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def paired_diff(a: np.ndarray, b: np.ndarray, reps: int = 10_000) -> tuple[float, float, float]:
    """a-b ortalaması ve görev bazında eşleştirilmiş bootstrap %95 aralığı."""
    d = a - b
    idx = np.random.RandomState(0).randint(0, len(d), (reps, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def table(rows, models, categories) -> list[str]:
    """Doğruluk % ve parantezde %95 güven aralığı; satırdaki en yüksek değer kalın."""
    out = ["| Soru türü | Model | " + " | ".join(HARNESS_ORDER) + " |",
           "|---|---|" + "---|" * len(HARNESS_ORDER)]
    for cat in categories:
        for m in models:
            cs = [cell(rows, m, cat, h) for h in HARNESS_ORDER]
            top = max(accuracy(c) for c in cs)
            line = []
            for c in cs:
                lo, hi = wilson(sum(r["correct"] for r in c.values()), len(c))
                s = f"{accuracy(c) * 100:.0f}"
                line.append((f"**{s}**" if top > 0 and accuracy(c) == top else s)
                            + f" ({lo * 100:.0f}–{hi * 100:.0f})")
            out.append(f"| {cat} | {m} | " + " | ".join(line) + " |")
    return out


def rule_vs_baseline(rows) -> dict:
    """Basit kural (7B: matematik cot, kod direct) ile her soruda 7B+cot karşılaştırması."""
    base = {**cell(rows, "7b", "math", "cot"), **cell(rows, "7b", "code", "cot")}
    rule = {**cell(rows, "7b", "math", "cot"), **cell(rows, "7b", "code", "direct")}
    ids = sorted(base)
    d = paired_diff(*(np.array([float(x[t]["correct"]) for t in ids]) for x in (rule, base)))
    return {"rule_acc": accuracy(rule), "base_acc": accuracy(base), "rule_cost": cost(rule),
            "base_cost": cost(base), "saving": 1 - cost(rule) / cost(base), "diff": d}


def main():
    small, large = load("small"), load("large")
    print("\n".join(table(large, ["1.5b", "7b"], ["math", "code"])), "\n")
    print("\n".join(table(small, ["0.5b", "1.5b", "3b", "7b"], ["math", "code", "tool"])), "\n")
    print(rule_vs_baseline(large))


if __name__ == "__main__":
    main()
