"""Sahte LLM: boru hattını Ollama olmadan uçtan uca test etmek için.
Doğruluk olasılığı model boyutu ve harness'a bağlı, böylece router'ın
öğrenebileceği yapay bir sinyal oluşur. Gerçek sonuç DEĞİLDİR."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from .config import MODELS
from .llm import Completion

_TASKS = Path(__file__).parent.parent / "data" / "sample_tasks.jsonl"


class MockClient:
    def __init__(self):
        self.tasks = [json.loads(l) for l in _TASKS.read_text(encoding="utf-8").splitlines() if l.strip()]

    def _task(self, messages):
        blob = " ".join(m["content"] for m in messages)
        return next((t for t in self.tasks if t["question"][:60] in blob), None)

    def chat(self, model, messages, *, temperature=0.0, max_tokens=512, stop=None,
             json_schema=None, seed=None):
        blob = " ".join(m["content"] for m in messages)
        h = hashlib.md5(f"{model}|{blob}|{seed}|{temperature}".encode()).hexdigest()
        rng = random.Random(int(h, 16))
        p = MODELS.get(model, {"params_b": 1.0})["params_b"]
        task = self._task(messages) or {"category": "math", "answer": "0"}

        # yapay hipotez: küçük model yapıdan fayda görür, büyük model serbestlikten
        structured = json_schema is not None or "Execute ONE step" in blob
        p_ok = min(0.95, 0.25 + 0.1 * p + (0.2 if structured and p <= 1.5 else 0)
                   - (0.1 if structured and p >= 7 else 0)
                   + (0.25 if task["category"] == "tool" and "Observation" in blob else 0))
        ok = rng.random() < p_ok
        ans = task.get("answer", "0") if ok else str(rng.randint(1, 500))
        code = (f"def {task.get('entry_point', 'f')}(*a):\n    return None"
                if task["category"] == "code" else "")

        if json_schema is not None:
            props = json_schema.get("properties", {})
            if "steps" in props:
                obj = {"steps": ["Identify quantities", "Compute result"]}
            elif "tool" in props:
                obj = {"tool": "none", "tool_input": "", "result": ans}
            elif "code" in props:
                obj = {"code": code}
            else:
                obj = {"reasoning": "Short reasoning.", "answer": ans}
            text = json.dumps(obj)
        elif "Thought:" in (messages[0]["content"] if messages else ""):
            if task["category"] == "tool" and "Observation" not in blob:
                text = "Thought: I need a fact.\nAction: lookup\nAction Input: zorvak_population\n"
            else:
                text = f"Thought: done.\nFinal Answer: {f'```python\n{code}\n```' if code else ans}"
        else:
            text = f"Some reasoning.\n```python\n{code}\n```" if code else f"Reasoning...\nANSWER: {ans}"

        n_out = rng.randint(20, 60) * (3 if "step by step" in blob else 1)
        return Completion(text, len(blob) // 4, n_out, latency_s=0.0)
