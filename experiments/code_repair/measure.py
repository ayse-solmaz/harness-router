"""Yöntemi, projede daha önce hiç kullanılmamış 100 MBPP sorusunda ölçer.

    python -X utf8 -m experiments.code_repair.measure make
    python -X utf8 -m experiments.code_repair.measure run --model qwen2.5:1.5b
    python -X utf8 -m experiments.code_repair.measure report

direct    : tek cevap
resample  : test geçene kadar aynı soruyu yeniden sorar (en çok 4 deneme)
repair    : test geçene kadar hatayı gösterip düzelttirir (en çok 4 deneme)
resample ile repair farkı, kazancın çok denemekten mi yoksa geri bildirimden mi geldiğini ayırır.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from harness_router.config import cost_units
from harness_router.llm import make_client
from harness_router.prepare_data import mbpp_tasks
from harness_router.report import ROOT, paired_diff, wilson
from harness_router.run_matrix import INFRA_ERRORS
from harness_router.tasks import Task, grade, load_tasks

from .harness import TestAndRepair

HERE = Path(__file__).parent
TASKS, OUT = HERE / "data/fresh.jsonl", HERE / "results"
N, SEED = 100, 7


def make() -> list[dict]:
    used = {t.id for f in ("tasks_small", "tasks_large") for t in load_tasks(ROOT / f"data/{f}.jsonl")}
    out = []
    for t in mbpp_tasks(10 ** 6, random.Random(SEED)):
        if t["id"] not in used and grade(Task(**{k: t[k] for k in Task.__dataclass_fields__ if k in t}),
                                         t["meta"]["reference"]):
            out.append(t)            # referans çözümü kendi testini geçmeyen sorular alınmaz
        if len(out) == N:
            return out
    raise SystemExit("yeterli yeni soru yok")


def rows(model: str) -> list[dict]:
    p = OUT / f"{model.replace(':', '_')}.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def run(model: str, limit: int | None = None):
    OUT.mkdir(exist_ok=True)
    client, tasks = make_client("ollama", None), load_tasks(TASKS, None, limit)
    done = {(r["method"], r["task_id"]) for r in rows(model)}
    with (OUT / f"{model.replace(':', '_')}.jsonl").open("a", encoding="utf-8") as f:
        for i, t in enumerate(tasks, 1):
            for method in ("resample", "repair"):
                if (method, t.id) in done:
                    continue
                h = TestAndRepair(feedback=method == "repair")
                r = h.run(client, model, t)
                if r.error and r.error.startswith(INFRA_ERRORS):
                    raise SystemExit(f"Ollama hatası, yeniden çalıştırınca devam eder: {r.error[:200]}")
                f.write(json.dumps({
                    "method": method, "task_id": t.id, "correct": bool(not r.error and grade(t, r.answer)),
                    "first_correct": bool(h.first and grade(t, h.first)), "first": h.first,
                    "answer": r.answer, "passed_at": h.passed_at, "calls": r.n_calls,
                    "cost": cost_units(model, r.prompt_tokens, r.completion_tokens),
                    "seconds": round(r.latency_s, 2),
                    "error": r.error.splitlines()[0][:200] if r.error else None}, ensure_ascii=False) + "\n")
                f.flush()
            print(f"[{i}/{len(tasks)}] {t.id}", flush=True)


def report(model: str) -> dict:
    by = {m: {r["task_id"]: r for r in rows(model) if r["method"] == m} for m in ("resample", "repair")}
    ids = sorted(set(by["resample"]) & set(by["repair"]))
    if not ids:
        return {}
    v = {"direct": np.array([by["repair"][t]["first_correct"] for t in ids], float),
         **{m: np.array([by[m][t]["correct"] for t in ids], float) for m in by}}
    out = {"model": model, "n": len(ids)}
    for m, x in v.items():
        out[m] = (int(x.sum()), *(round(100 * z) for z in wilson(int(x.sum()), len(ids))))
    for a, b in (("resample", "direct"), ("repair", "direct"), ("repair", "resample")):
        out[f"{a}-{b}"] = tuple(round(100 * z, 1) for z in paired_diff(v[a], v[b]))
    for m in by:
        out[f"{m}_calls"] = round(float(np.mean([by[m][t]["calls"] for t in ids])), 2)
        out[f"{m}_seconds"] = round(float(np.mean([by[m][t]["seconds"] for t in ids])), 1)
        out[f"{m}_cost"] = round(float(np.mean([by[m][t]["cost"] for t in ids])), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["make", "run", "report"])
    ap.add_argument("--model", default="qwen2.5:1.5b")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.mode == "make":
        TASKS.parent.mkdir(exist_ok=True)
        TASKS.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in make()), encoding="utf-8")
        print(f"{N} soru -> {TASKS.name}")
    elif a.mode == "run":
        run(a.model, a.limit)
    else:
        for p in sorted(OUT.glob("*.jsonl")):
            print(json.dumps(report(p.stem.replace("_", ":")), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
