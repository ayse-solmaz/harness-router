"""Görev setini hazırlar: GSM8K (matematik) + MBPP (kod) + şablonla üretilen araç görevleri.

    python -m harness_router.prepare_data --n 40 --out data/tasks_small.jsonl

- GSM8K ve MBPP ham dosyaları ilk çalıştırmada data/raw/ altına indirilir (yalnızca JSONL veri).
- Araç görevleri için uydurma varlıklar üretilir ve data/kb.json'a eklenir;
  model bu değerleri bilemez, `lookup` kullanmak zorundadır.
- Aynı --seed her zaman aynı görev setini verir.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path

import requests

ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw"
KB_PATH = ROOT / "data" / "kb.json"

SOURCES = {
    "gsm8k_test.jsonl": "https://raw.githubusercontent.com/openai/grade-school-math/master/"
                        "grade_school_math/data/test.jsonl",
    "mbpp.jsonl": "https://raw.githubusercontent.com/google-research/google-research/master/"
                  "mbpp/mbpp.jsonl",
}


def fetch(name: str) -> list[dict]:
    RAW.mkdir(parents=True, exist_ok=True)
    p = RAW / name
    if not p.exists():
        print(f"indiriliyor: {SOURCES[name]}")
        r = requests.get(SOURCES[name], timeout=60)
        r.raise_for_status()
        p.write_bytes(r.content)
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


# ---------------------------------------------------------------- GSM8K

def gsm8k_tasks(n: int, rng: random.Random) -> list[dict]:
    rows = fetch("gsm8k_test.jsonl")
    out = []
    for i, r in enumerate(rows):
        ans = r["answer"].split("####")[-1].strip().replace(",", "")
        out.append({"id": f"gsm{i}", "category": "math", "question": r["question"],
                    "answer": ans, "meta": {"source": "gsm8k_test"}})
    return rng.sample(out, min(n, len(out)))


# ---------------------------------------------------------------- MBPP

_DEF_RE = re.compile(r"^def\s+(\w+)\s*\(", re.M)


def mbpp_tasks(n: int, rng: random.Random) -> list[dict]:
    rows = [r for r in fetch("mbpp.jsonl") if 11 <= r["task_id"] <= 510]   # resmi test bölümü
    out = []
    for r in rows:
        # giriş noktası: testlerde çağrılan fonksiyon (kodda yardımcı fonksiyonlar da olabilir)
        called = re.findall(r"(\w+)\s*\(", r["test_list"][0])
        defs = _DEF_RE.findall(r["code"])
        entry = next((c for c in called if c in defs), defs[-1] if defs else None)
        if not entry:
            continue
        # standart MBPP promptu: imzayı belli etmek için ilk test gösterilir
        q = f"{r['text']}\nYour code should pass this test:\n{r['test_list'][0]}"
        tests = ([r["test_setup_code"]] if r.get("test_setup_code") else []) + r["test_list"]
        out.append({"id": f"mbpp{r['task_id']}", "category": "code", "question": q,
                    "entry_point": entry, "tests": tests,
                    "meta": {"source": "mbpp", "reference": r["code"]}})
    return rng.sample(out, min(n, len(out)))


# ---------------------------------------------------------------- araç görevleri

_SYL = ["ka", "ro", "vel", "tu", "mi", "zor", "an", "lis", "be", "qu", "dra", "en", "sil", "ot", "ny"]


def _name(rng, used):
    while True:
        s = "".join(rng.choice(_SYL) for _ in range(rng.randint(2, 3)))
        if s not in used:
            used.add(s)
            return s


def tool_tasks(n: int, rng: random.Random, kb: dict) -> list[dict]:
    used = {k.split("_")[0] for k in kb}
    tasks = []

    def city():
        c = _name(rng, used)
        kb[f"{c}_population"] = rng.randint(10_000, 900_000)
        kb[f"{c}_area_km2"] = rng.randint(20, 900)
        return c

    def product():
        p = _name(rng, used)
        kb[f"{p}_price"] = rng.randint(5, 250)
        return p

    def warehouse():
        w = _name(rng, used)
        kb[f"{w}_stock"] = rng.randint(200, 9000)
        return w

    def t_sum_pop(i):
        a, b = city(), city()
        return (f"What is the combined population of {a.title()} and {b.title()}?",
                kb[f"{a}_population"] + kb[f"{b}_population"])

    def t_density(i):
        a = city()
        return (f"What is the population density of {a.title()} in people per km2, "
                "rounded down to an integer?", kb[f"{a}_population"] // kb[f"{a}_area_km2"])

    def t_basket(i):
        p, q = product(), product()
        x, y = rng.randint(2, 9), rng.randint(2, 9)
        return (f"A customer buys {x} {p.title()} and {y} {q.title()}. What is the total price?",
                x * kb[f"{p}_price"] + y * kb[f"{q}_price"])

    def t_stock(i):
        w, v = warehouse(), warehouse()
        shipped = rng.randint(50, 400)
        return (f"How many units are in warehouses {w.title()} and {v.title()} together, "
                f"after {shipped} units were shipped out?",
                kb[f"{w}_stock"] + kb[f"{v}_stock"] - shipped)

    def t_pop_diff(i):
        a, b = city(), city()
        return (f"How many more people live in the larger of {a.title()} and {b.title()} "
                "than in the smaller one?", abs(kb[f"{a}_population"] - kb[f"{b}_population"]))

    templates = [t_sum_pop, t_density, t_basket, t_stock, t_pop_diff]
    for i in range(n):
        tpl = templates[i % len(templates)]
        q, a = tpl(i)
        tasks.append({"id": f"tool{i}", "category": "tool",
                      "question": q + " Use the lookup tool for facts.",
                      "answer": str(a), "meta": {"source": "generated", "template": tpl.__name__}})
    return tasks


# ---------------------------------------------------------------- ana

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="kategori başına görev sayısı")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/tasks_small.jsonl")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    kb = json.loads(KB_PATH.read_text(encoding="utf-8")) if KB_PATH.exists() else {}
    tasks = gsm8k_tasks(a.n, rng) + mbpp_tasks(a.n, rng) + tool_tasks(a.n, rng, kb)
    KB_PATH.write_text(json.dumps(kb, indent=2, ensure_ascii=False), encoding="utf-8")

    out = ROOT / a.out if not Path(a.out).is_absolute() else Path(a.out)
    out.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in tasks) + "\n",
                   encoding="utf-8")
    counts = {c: sum(t["category"] == c for t in tasks) for c in ("math", "code", "tool")}
    print(f"{len(tasks)} görev yazıldı -> {out}  {counts}  (KB: {len(kb)} anahtar)")


if __name__ == "__main__":
    main()
