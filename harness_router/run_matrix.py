"""Model x harness x görev matrisini çalıştırır, her hücreyi JSONL'e yazar.
Kaldığı yerden devam eder: aynı (model, harness, task_id) tekrar çalıştırılmaz.

    python -m harness_router.run_matrix --tasks data/sample_tasks.jsonl --out results/matrix.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .config import MODELS, cost_units
from .harnesses import HARNESSES, SelfConsistency
from .llm import make_client
from .tasks import grade, load_tasks

INFRA_ERRORS = ("HTTPError", "ReadTimeout", "ConnectionError", "ConnectTimeout",
                "ChunkedEncodingError")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="data/sample_tasks.jsonl")
    ap.add_argument("--out", default="results/matrix.jsonl")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--harnesses", nargs="+", default=list(HARNESSES))
    ap.add_argument("--categories", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None, help="kategori başına en fazla görev")
    ap.add_argument("--backend", default="ollama", choices=["ollama", "openai", "mock"])
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--save-trace", action="store_true", help="tüm LLM adımlarını da kaydet")
    ap.add_argument("--sc-k", type=int, default=5, help="self-consistency örnek sayısı")
    args = ap.parse_args()
    HARNESSES["self_consistency"] = SelfConsistency(k=args.sc_k)

    client = make_client(args.backend, args.base_url)
    tasks = load_tasks(args.tasks, args.categories, args.limit)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["model"], r["harness"], r["task_id"]))

    total = len(args.models) * len(args.harnesses) * len(tasks)
    i = 0
    t_start = time.time()
    with out.open("a", encoding="utf-8") as f:
        # model dış döngüde: Ollama her modeli bir kez yükler
        for model in args.models:
            for hname in args.harnesses:
                harness = HARNESSES[hname]
                for task in tasks:
                    i += 1
                    if (model, hname, task.id) in done:
                        continue
                    # altyapı hataları (Ollama 500, zaman aşımı, bağlantı kopması) modelin
                    # suçu değil: tekrar dene, olmazsa YAZMA ki devam ederken yeniden çalışsın
                    for attempt in range(3):
                        res = harness.run(client, model, task)
                        if not (res.error and res.error.startswith(INFRA_ERRORS)):
                            break
                        time.sleep(15 * (attempt + 1))
                    else:
                        print(f"[{i}/{total}] ATLANDI (altyapı hatası) {model} {hname} {task.id}: "
                              f"{res.error.splitlines()[0][:120]}", flush=True)
                        continue
                    correct = grade(task, res.answer) if not res.error else False
                    row = {
                        "model": model, "params_b": MODELS.get(model, {}).get("params_b"),
                        "harness": hname, "task_id": task.id, "category": task.category,
                        "correct": correct, "answer": res.answer[:2000],
                        "prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens,
                        "total_tokens": res.prompt_tokens + res.completion_tokens,
                        "cost": cost_units(model, res.prompt_tokens, res.completion_tokens),
                        "n_calls": res.n_calls, "latency_s": round(res.latency_s, 3),
                        "error": res.error,
                    }
                    if args.save_trace:
                        row["trace"] = res.trace
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    mark = "OK " if correct else ("ERR" if res.error else "-- ")
                    print(f"[{i}/{total}] {mark} {model:14s} {hname:16s} {task.id:6s} "
                          f"tok={row['total_tokens']:5d} {res.latency_s:5.1f}s "
                          f"(geçen {time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
