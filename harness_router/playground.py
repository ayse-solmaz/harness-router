"""Harness'ları tarayıcıdan denemek için küçük yerel sayfa.

    python -m harness_router.playground      ->  http://localhost:8765

"Otomatik" seçimi ölçülmüş tablodan gelir: doğruluk - LAMBDA x göreli maliyet en yüksek olan
(model, harness). Öğrenilmiş router bu kuralı geçemediği için kullanılmıyor
(bkz. learning_curve.py). Matematik ve kod 100'er, diğerleri 25'er soruyla ölçüldü.
"""
from __future__ import annotations

import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

from .config import MODELS, cost_units
from .harnesses import HARNESSES, SelfConsistency
from .llm import make_client
from .tasks import Task, grade, load_tasks

ROOT = Path(__file__).parent.parent
PORT = 8765
HARNESSES["self_consistency"] = SelfConsistency(k=3)      # matristeki ayarla aynı
CLIENT = make_client("ollama", None)
CATS = ("math", "code", "tool")


LAMBDA = 0.05


def load_scores():
    """(tablo, otomatik model seçiminde aday çiftler). Tablo hücresi: [doğruluk, maliyet, soru sayısı]."""
    small = pd.read_json(ROOT / "results/matrix_small.jsonl", lines=True)
    large = pd.read_json(ROOT / "results/matrix_large.jsonl", lines=True)
    out: dict = {}
    for df in (small, large):                      # büyük ölçüm varsa küçüğün yerine geçer
        g = df.groupby(["model", "category", "harness"]).agg(
            acc=("correct", "mean"), cost=("cost", "mean"), n=("correct", "size"))
        for (m, c, h), r in g.iterrows():
            out.setdefault(m, {}).setdefault(c, {})[h] = [
                round(float(r["acc"]), 3), float(r["cost"]), int(r["n"])]
    # farklı soru setleriyle ölçülen modelleri yarıştırma: her türde en çok sorulu ölçüm
    cand = {}
    for c in CATS:
        top = max(cell[2] for m in out for cell in out[m][c].values())
        cand[c] = [(m, h) for m in out for h, cell in out[m][c].items() if cell[2] == top]
    return out, cand, float(large["cost"].median())


SCORES, CANDIDATES, REF_COST = load_scores()
SAMPLES = {t.id: t for t in load_tasks(ROOT / "data/tasks_small.jsonl", None, 6)}


def guess_category(q: str) -> str:
    if re.search(r"\b(python|function|assert|code|fonksiyon|kod)\b", q, re.I):
        return "code"
    return "tool" if re.search(r"\blookup\b", q, re.I) else "math"


def choose(cat: str, model: str = "auto", harness: str = "auto") -> tuple[str, str]:
    """Boş bırakılan ("auto") seçimleri ölçüm tablosundan doldurur."""
    pairs = CANDIDATES[cat] if model == "auto" else [(model, h) for h in SCORES[model][cat]]
    if harness != "auto":
        pairs = [p for p in pairs if p[1] == harness]
    return max(pairs, key=lambda p: SCORES[p[0]][cat][p[1]][0]
               - LAMBDA * SCORES[p[0]][cat][p[1]][1] / REF_COST)


def run(d: dict) -> dict:
    q, model = str(d.get("question", "")).strip(), d.get("model")
    if not q or len(q) > 8000:
        raise ValueError("Soru boş ya da çok uzun.")
    if model != "auto" and model not in MODELS:
        raise ValueError("Bilinmeyen model.")
    sample = next((t for t in SAMPLES.values() if t.question.strip() == q), None)
    cat = sample.category if sample else d.get("category")
    if cat not in CATS:
        cat = guess_category(q)
    h = d.get("harness")
    if h != "auto" and h not in HARNESSES:
        raise ValueError("Bilinmeyen harness.")
    auto = "auto" in (h, model)
    if model == "auto" and d.get("compare"):       # karşılaştırmada bütün harness'lar aynı modelde
        model = choose(cat)[0]
    model, h = choose(cat, model, h)
    entry = re.search(r"assert\s+\(*(\w+)\s*\(", q)
    task = sample or Task("deneme", cat, q, entry_point=entry.group(1) if entry else "solution")
    r = HARNESSES[h].run(CLIENT, model, task)
    # yalnızca cevabı bilinen örnek sorular puanlanır; serbest sorunun kodu çalıştırılmaz
    ok = None if not sample else (False if r.error else bool(grade(sample, r.answer)))
    return {"model": model, "harness": h, "auto": auto, "category": cat, "answer": r.answer,
            "correct": ok, "expected": sample.answer if sample else "",
            "tokens": r.prompt_tokens + r.completion_tokens, "calls": r.n_calls,
            "seconds": round(r.latency_s, 1),
            "cost": round(cost_units(model, r.prompt_tokens, r.completion_tokens), 2),
            "measured": SCORES[model][cat][h][0],
            "measured_n": SCORES[model][cat][h][2],
            "trace": r.trace, "error": r.error.splitlines()[0] if r.error else None}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json")

    def _local(self) -> bool:      # başka sitelerin bu sunucuyu kullanmasını engelle
        return self.headers.get("Host") in (f"localhost:{PORT}", f"127.0.0.1:{PORT}")

    def do_GET(self):
        if not self._local():
            return self._json(403, {"error": "yalnızca yerel"})
        if self.path == "/":
            return self._send(200, (Path(__file__).parent / "playground.html").read_bytes(),
                              "text/html")
        if self.path in ("/tokens.css", "/components.css", "/gorseller.css"):
            return self._send(200, (Path(__file__).parent / "static" / self.path[1:]).read_bytes(),
                              "text/css")
        if self.path == "/api/info":
            return self._json(200, {"models": list(MODELS), "harnesses": list(HARNESSES),
                                    "scores": SCORES,
                                    "samples": [{"category": t.category, "question": t.question}
                                                for t in SAMPLES.values()]})
        self._json(404, {"error": "yok"})

    def do_POST(self):
        if not self._local() or self.headers.get("Content-Type") != "application/json":
            return self._json(403, {"error": "yalnızca yerel"})
        if self.path != "/api/run":
            return self._json(404, {"error": "yok"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            self._json(200, run(json.loads(self.rfile.read(min(n, 100_000)))))
        except ValueError as e:
            self._json(400, {"error": str(e)})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"http://localhost:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
