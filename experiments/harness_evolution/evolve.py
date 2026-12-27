"""Kendini geliştiren harness: teşhis -> tek düzenleme -> koş -> kapı (SearchEvo'nun küçük hali).

    python -X utf8 -m experiments.harness_evolution.evolve loop  --iters 8
    python -X utf8 -m experiments.harness_evolution.evolve final      # gizli sınav, bir kez

Ajan modelinin ağırlıklarına dokunulmaz. Döngü yalnızca alıştırma sorularını okur; gizli
setleri yalnızca `final` açar. Her adım ledger.jsonl'e yazılır, yarıda kalırsa devam eder.
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

import requests

from harness_router import tools
from harness_router.llm import make_client
from harness_router.run_matrix import INFRA_ERRORS
from harness_router.tasks import grade, load_tasks

from .harness import DEFAULT, FIELDS, EvolvableReAct, apply_edit

HERE = Path(__file__).parent
AGENT, EVOLVER = "qwen2.5:1.5b", "qwen3:8b"
ALPHA, SCREEN = 0.10, 30


class InfraError(Exception):
    """Ollama kaynaklı hata: aday suçlu değil, sonuç geçersiz (Invalidate)."""


def load_set(name: str):
    tools._KB = json.loads((HERE / "data/kb.json").read_text(encoding="utf-8"))
    return load_tasks(HERE / "data" / f"{name}.jsonl")


def sign_test(wins: int, losses: int) -> float:
    """Tek yönlü işaret testi: fark yokken en az bu kadar kazanç görme olasılığı."""
    n = wins + losses
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2 ** n if n else 1.0


def compare(old: dict, new: dict) -> tuple[int, int]:
    return (sum(new[t]["correct"] and not old[t]["correct"] for t in new),
            sum(old[t]["correct"] and not new[t]["correct"] for t in new))


def run_task(client, cfg, task) -> dict:
    h = EvolvableReAct(cfg)
    for _ in range(3):
        r = h.run(client, AGENT, task)
        if not (r.error and r.error.startswith(INFRA_ERRORS)):
            break
    else:
        raise InfraError(r.error.splitlines()[0][:200])
    return {"task_id": task.id, "correct": bool(not r.error and grade(task, r.answer)),
            "answer": r.answer[:300], "tokens": r.prompt_tokens + r.completion_tokens,
            "calls": r.n_calls, "seconds": round(r.latency_s, 2), "signals": h.signals,
            "error": r.error.splitlines()[0][:200] if r.error else None, "trace": r.trace}


def read_rows(path: Path) -> list[dict]:
    """JSONL okur; kapanma yüzünden yarım kalmış son satırı dosyadan atar."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    try:
        return [json.loads(x) for x in lines]
    except json.JSONDecodeError:
        rows = [json.loads(x) for x in lines[:-1]]        # ortadaki bozukluk gizlenmez, hata verir
        path.write_text("".join(x + "\n" for x in lines[:-1]), encoding="utf-8")
        return rows


def run_cached(client, cfg, tasks, path: Path, stop=None) -> dict[str, dict]:
    """Görevleri koşar ve satır satır yazar; dosyadakileri atlar. stop(sonuçlar) True ise bırakır."""
    done = {r["task_id"]: r for r in read_rows(path)}
    with path.open("a", encoding="utf-8") as f:
        for t in tasks:
            if t.id not in done:
                done[t.id] = run_task(client, cfg, t)
                f.write(json.dumps(done[t.id], ensure_ascii=False) + "\n")
                f.flush()
            if stop and stop(done):
                break
    return done


# ---------------------------------------------------------------- teşhis ve düzenleme

def diagnose(res: dict) -> dict:
    n, s = len(res), [r["signals"] for r in res.values()]
    pct = lambda k: round(100 * sum(bool(x[k]) for x in s) / n)
    return {"accuracy_pct": round(100 * sum(r["correct"] for r in res.values()) / n),
            "L4_runs_with_failed_lookup_pct": pct("not_found"),
            "L4_runs_with_calculator_error_pct": pct("calc_error"),
            "L4_runs_that_used_calculator_pct": pct("calculator"),
            "L2_runs_out_of_steps_pct": pct("out_of_steps"),
            "L2_runs_with_invalid_format_pct": pct("invalid"),
            "L1_final_answer_never_seen_in_an_observation_pct": pct("unsupported_answer")}


def transcript(r: dict, task) -> str:
    steps = "\n".join(x["out"].strip() for x in r["trace"])
    return (f"QUESTION: {task.question}\nCORRECT ANSWER: {task.answer}\n"
            f"AGENT ANSWER: {r['answer'][:80]}\nAGENT STEPS:\n{steps[:900]}")


EDIT_SCHEMA = {"type": "object", "properties": {
    "diagnosis": {"type": "string"}, "field": {"type": "string", "enum": list(FIELDS)},
    "value": {"type": "string"}, "expected_effect": {"type": "string"}},
    "required": ["diagnosis", "field", "value", "expected_effect"]}


def evolver_prompt(cfg, res, tasks, ledger, it) -> str:
    bad = [t for t in tasks if t.id in res and not res[t.id]["correct"]]
    shown = [bad[(it * 4 + i) % len(bad)] for i in range(min(4, len(bad)))]      # her turda başka hatalar
    fields = "\n".join(f"- {k} ({FIELDS[k][0]}): {FIELDS[k][2]}. Current: {json.dumps(cfg[k])}" for k in FIELDS)
    past = "\n".join(f"- {e['field']} = {json.dumps(e['value'])[:200]} -> {e['verdict']}"
                     f" (fixed {e.get('wins', 0)}, broke {e.get('losses', 0)})" for e in ledger) or "(none)"
    return ("You improve the harness of a small tool-using language model. You cannot change the model.\n"
            "Look at the failures, find the most common root cause, and propose exactly ONE edit to ONE field. "
            "The edit must be general and must not mention names or numbers from the tasks.\n\n"
            f"EDITABLE FIELDS:\n{fields}\n\nMEASURED BEHAVIOUR ON PRACTICE TASKS:\n"
            f"{json.dumps(diagnose(res), indent=1)}\n\nPREVIOUS EDITS (do not repeat rejected ones):\n{past}\n\n"
            "FAILED RUNS:\n\n" + "\n\n".join(transcript(res[t.id], t) for t in shown)
            + "\n\nAnswer in JSON. `value` is the full new value as text (for `rules`: only the new rule).")


def ask_evolver(prompt: str, seed: int) -> dict:
    r = requests.post("http://localhost:11434/api/chat", timeout=900, json={
        "model": EVOLVER, "messages": [{"role": "user", "content": prompt}], "stream": False,
        "think": False, "format": EDIT_SCHEMA, "keep_alive": 0,
        "options": {"temperature": 0.7, "seed": seed, "num_ctx": 8192, "num_predict": 700}})
    if not r.ok:
        raise InfraError(f"{r.status_code}: {r.text[:200]}")
    return json.loads(r.json()["message"]["content"])


# ---------------------------------------------------------------- döngü

def gate(old: dict, new: dict, n_total: int) -> tuple[str, int, int, float]:
    w, l = compare(old, new)
    p = sign_test(w, l)
    return ("accept" if len(new) == n_total and p <= ALPHA else "reject"), w, l, p


def loop(client, tasks, out: Path, iters: int, evolver=ask_evolver, log=print) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    led = out / "ledger.jsonl"
    ledger = read_rows(led)
    forbidden = {w.lower() for t in tasks for w in t.question.split()[1:]
                 for w in [w.strip("?.,")] if w.istitle() and w.lower() not in {"use", "what", "how"}}
    cfg = next((e["config"] for e in reversed(ledger) if e["verdict"] == "accept"), DEFAULT)
    best = next((e["iter"] for e in reversed(ledger) if e["verdict"] == "accept"), 0)
    inc = run_cached(client, cfg, tasks, out / f"run_{best:02d}.jsonl")
    log(f"başlangıç: {diagnose(inc)}")
    pending = out / "pending.json"         # koşusu süren öneri: devam ederken aynısı kullanılır
    for it in range(len(ledger) + 1, iters + 1):
        prompt, why, cand, edit = evolver_prompt(cfg, inc, tasks, ledger, it), "", None, {}
        saved = json.loads(pending.read_text(encoding="utf-8")) if pending.exists() else {}
        if saved.get("iter") == it:
            edit, cand = saved["edit"], saved["config"]
        else:
            (out / f"run_{it:02d}.jsonl").unlink(missing_ok=True)      # hangi öneriye ait olduğu bilinmiyor
        for attempt in range(0 if cand else 3):       # geçersiz öneriye iki düzeltme hakkı
            try:
                edit = evolver(prompt + why, it * 10 + attempt)
                cand = apply_edit(cfg, edit["field"], edit["value"], forbidden)
                if any(e["field"] == edit["field"] and e["value"] == edit["value"] for e in ledger):
                    cand = None
                    raise ValueError("this exact edit was already tried")
                break
            except (ValueError, KeyError) as e:
                why = f"\n\nYour previous proposal was invalid: {e}. Propose a different edit."
        entry = {"iter": it, "field": edit.get("field"), "value": edit.get("value"),
                 "layer": FIELDS.get(edit.get("field"), ("?",))[0], "diagnosis": edit.get("diagnosis"),
                 "expected_effect": edit.get("expected_effect")}
        if cand is None:
            entry |= {"verdict": "invalid", "reason": why.strip()}
        else:
            # yarı yolda kazancı kaybından fazla değilse kalanını koşma
            pending.write_text(json.dumps({"iter": it, "edit": edit, "config": cand}, ensure_ascii=False),
                               encoding="utf-8")

            def stop(done, n=SCREEN):
                w, l = compare(inc, done)
                return len(done) == n and len(tasks) > n and w <= l
            new = run_cached(client, cand, tasks, out / f"run_{it:02d}.jsonl", stop)
            verdict, w, l, p = gate(inc, new, len(tasks))
            entry |= {"verdict": verdict, "wins": w, "losses": l, "p": round(p, 4), "n": len(new),
                      "behaviour": diagnose(new), "config": cand}
            if verdict == "accept":
                cfg, inc = cand, new
        ledger.append(entry)
        with led.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        log(f"[{it}/{iters}] {entry['verdict']} {entry['field']} = {entry['value']!r} "
            f"+{entry.get('wins', 0)} -{entry.get('losses', 0)} doğruluk={diagnose(inc)['accuracy_pct']}")
    (out / "best.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
    return cfg


def final(client, out: Path, log=print):
    cfg = json.loads((out / "best.json").read_text(encoding="utf-8"))
    if cfg == DEFAULT:
        raise SystemExit("Hiçbir düzenleme kabul edilmedi; karşılaştıracak yeni harness yok.")
    lock = out / "final_config.json"          # ilk açılışta kilitlenir, sonradan değiştirilemez
    if lock.exists() and json.loads(lock.read_text(encoding="utf-8")) != cfg:
        raise SystemExit("Gizli sınav başka bir ayarla zaten açılmış; yeni ayar için yeni set üret.")
    lock.write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
    for name in ("heldout", "ood"):
        tasks = load_set(name)
        old = run_cached(client, DEFAULT, tasks, out / f"{name}_base.jsonl")
        new = run_cached(client, cfg, tasks, out / f"{name}_evolved.jsonl")
        w, l = compare(old, new)
        log(f"{name}: ilk {diagnose(old)['accuracy_pct']} -> son {diagnose(new)['accuracy_pct']} "
            f"(+{w} -{l}, p={sign_test(w, l):.4f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["loop", "final"])
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    a = ap.parse_args()
    client = make_client("ollama", None)
    log = lambda s: print(s, flush=True)
    if a.mode == "loop":
        loop(client, load_set("practice"), a.out, a.iters, log=log)
    else:
        final(client, a.out, log)


if __name__ == "__main__":
    main()
