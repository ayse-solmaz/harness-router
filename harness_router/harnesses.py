"""Harness havuzu. Her harness aynı arayüze sahip:

    harness.run(client, model, task) -> HarnessResult

Promptlar İngilizce (küçük modeller ve GSM8K/MBPP İngilizce olduğu için),
açıklamalar Türkçe."""
from __future__ import annotations

import json
import re
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field

from .llm import Completion, LLMClient
from .tasks import Task, extract_answer, normalize_for_vote
from .tools import call_tool, tool_descriptions


# ---------------------------------------------------------------- altyapı

@dataclass
class HarnessResult:
    answer: str                     # grader'a gidecek son cevap
    prompt_tokens: int = 0
    completion_tokens: int = 0
    n_calls: int = 0
    latency_s: float = 0.0
    trace: list[dict] = field(default_factory=list)   # hata ayıklama için tüm adımlar
    error: str | None = None


class _Tracker:
    """İstemciyi sarar; bir harness çalışmasının tüm token/süre/çağrı sayısını toplar."""

    def __init__(self, client: LLMClient, model: str):
        self.client, self.model = client, model
        self.pt = self.ct = self.calls = 0
        self.latency = 0.0
        self.trace: list[dict] = []

    def chat(self, messages, **kw) -> Completion:
        c = self.client.chat(self.model, messages, **kw)
        self.pt += c.prompt_tokens
        self.ct += c.completion_tokens
        self.calls += 1
        self.latency += c.latency_s
        self.trace.append({"in": messages[-1]["content"][-500:], "out": c.text})
        return c

    def result(self, answer: str, error: str | None = None) -> HarnessResult:
        return HarnessResult(answer, self.pt, self.ct, self.calls, self.latency, self.trace, error)


def format_instruction(task: Task) -> str:
    if task.category == "code":
        return (f"Write a Python function named `{task.entry_point}`. "
                "Return only one ```python code block containing the full function.")
    return "End your response with a final line of the form 'ANSWER: <answer>' (a number if numeric)."


def max_tokens_for(task: Task, base: int) -> int:
    # MBPP çözümleri 256 token'da kesiliyordu: kod için en az 1024
    return max(base * 2, 1024) if task.category == "code" else base


class Harness:
    name: str = "base"

    def run(self, client: LLMClient, model: str, task: Task) -> HarnessResult:
        tr = _Tracker(client, model)
        t0 = time.perf_counter()
        try:
            ans = self._run(tr, task)
            res = tr.result(ans)
        except Exception as e:
            res = tr.result("", error=f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")
        res.latency_s = max(res.latency_s, time.perf_counter() - t0)
        return res

    def _run(self, tr: _Tracker, task: Task) -> str:
        raise NotImplementedError


# ---------------------------------------------------------------- 1. direkt cevap

class DirectAnswer(Harness):
    name = "direct"

    def _run(self, tr, task):
        sys = "Answer the question directly. Do not explain your reasoning."
        msgs = [{"role": "system", "content": sys},
                {"role": "user", "content": f"{task.question}\n\n{format_instruction(task)}"}]
        c = tr.chat(msgs, max_tokens=max_tokens_for(task, 128))
        return extract_answer(c.text, task)


# ---------------------------------------------------------------- 2. chain-of-thought

COT_SYS = "Think step by step. Show your reasoning briefly, then give the final answer."


class ChainOfThought(Harness):
    name = "cot"

    def __init__(self, temperature: float = 0.0):
        self.temperature = temperature

    def _run(self, tr, task, seed=None):
        msgs = [{"role": "system", "content": COT_SYS},
                {"role": "user", "content": f"{task.question}\n\n{format_instruction(task)}"}]
        c = tr.chat(msgs, max_tokens=max_tokens_for(task, 512),
                    temperature=self.temperature, seed=seed)
        return extract_answer(c.text, task)


# ---------------------------------------------------------------- 3. ReAct

REACT_SYS = """You solve problems by interleaving reasoning and tool calls.

Available tools:
{tools}

Use EXACTLY this format, one step at a time:
Thought: <your reasoning>
Action: <tool name>
Action Input: <tool input>

After you receive an Observation, continue with another Thought.
When you know the answer, write:
Thought: <reasoning>
Final Answer: <answer>"""

_ACTION_RE = re.compile(r"Action:\s*(\S+)\s*\n\s*Action Input:\s*(.+?)\s*$", re.S)


class ReAct(Harness):
    name = "react"

    def __init__(self, max_steps: int = 6):
        self.max_steps = max_steps

    def _run(self, tr, task):
        extra = f"\n\n{format_instruction(task)}" if task.category == "code" else ""
        msgs = [{"role": "system", "content": REACT_SYS.format(tools=tool_descriptions())},
                {"role": "user", "content": f"Question: {task.question}{extra}"}]
        scratch = ""
        for _ in range(self.max_steps):
            c = tr.chat(msgs + ([{"role": "assistant", "content": scratch}] if scratch else []),
                        max_tokens=max_tokens_for(task, 256), stop=["Observation:"])
            step = c.text.strip()
            m = _ACTION_RE.search(step)
            fa = step.find("Final Answer:")
            # Final Answer yalnızca kendisinden önce çalıştırılmamış bir Action yoksa geçerli;
            # aksi halde model araç sonucunu görmeden cevap uydurmuş demektir
            if fa != -1 and (m is None or fa < m.start()):
                final = step[fa + len("Final Answer:"):].strip()
                return extract_answer(final, task, fallback_text=step)
            if m:
                m = _ACTION_RE.search(step[:fa] if fa != -1 else step)
            if not m:
                # format bozuldu: modele düzeltme şansı ver
                obs = "Invalid format. Use 'Action:'/'Action Input:' or 'Final Answer:'."
            else:
                arg = m.group(2).strip().splitlines()[0]
                # küçük modeller tek turda birden fazla Action ve uydurma sonuç yazar:
                # yalnızca ilk Action Input satırına kadar olan kısmı tut
                step = step[:m.start(2)] + arg
                obs = call_tool(m.group(1), arg)
            scratch += f"{step}\nObservation: {obs}\n"
        # adım bütçesi bitti: zorla cevap iste
        msgs.append({"role": "assistant", "content": scratch})
        msgs.append({"role": "user", "content": f"Stop using tools now. {format_instruction(task)}"})
        c = tr.chat(msgs, max_tokens=max_tokens_for(task, 128))
        return extract_answer(c.text, task)


# ---------------------------------------------------------------- 4. plan-and-execute

PLAN_SCHEMA = {
    "type": "object",
    "properties": {"steps": {"type": "array", "items": {"type": "string"},
                             "minItems": 1, "maxItems": 5}},
    "required": ["steps"],
}

STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "tool": {"type": "string", "enum": ["none", "calculator", "lookup"]},
        "tool_input": {"type": "string"},
        "result": {"type": "string"},
    },
    "required": ["tool", "tool_input", "result"],
}


class PlanAndExecute(Harness):
    name = "plan_execute"

    def _run(self, tr, task):
        # 1) plan: sıkı JSON şeması ile en fazla 5 adım
        plan_msgs = [
            {"role": "system", "content": "Break the problem into at most 5 short, concrete steps. "
                                          "Do not solve it yet. Respond in JSON."},
            {"role": "user", "content": task.question},
        ]
        c = tr.chat(plan_msgs, max_tokens=384, json_schema=PLAN_SCHEMA)
        steps = json.loads(c.text)["steps"][:5]

        # 2) adımları tek tek yürüt; her adım araç kullanabilir
        notes: list[str] = []
        for i, step in enumerate(steps, 1):
            done = "\n".join(notes) or "(none)"
            msgs = [
                {"role": "system", "content":
                    "Execute ONE step of a plan. If the step needs arithmetic or a fact lookup, "
                    "set `tool` and `tool_input`; otherwise set tool to 'none' and put the "
                    f"step's result in `result`.\nTools:\n{tool_descriptions()}"},
                {"role": "user", "content":
                    f"Problem: {task.question}\n\nCompleted steps:\n{done}\n\n"
                    f"Current step ({i}/{len(steps)}): {step}"},
            ]
            c = tr.chat(msgs, max_tokens=max_tokens_for(task, 256), json_schema=STEP_SCHEMA)
            try:
                out = json.loads(c.text)
            except json.JSONDecodeError:
                # token sınırında yarım kalan JSON: adımı atla, ama kayda geçir
                tr.trace.append({"event": "malformed_step_json", "step": i})
                notes.append(f"{i}. {step} -> (step failed)")
                continue
            result = call_tool(out["tool"], out["tool_input"]) if out["tool"] != "none" else out["result"]
            notes.append(f"{i}. {step} -> {result}")

        # 3) sentez
        msgs = [{"role": "system", "content": "Use the executed plan to give the final answer."},
                {"role": "user", "content": f"Problem: {task.question}\n\nExecuted plan:\n"
                                            + "\n".join(notes) + f"\n\n{format_instruction(task)}"}]
        c = tr.chat(msgs, max_tokens=max_tokens_for(task, 256))
        return extract_answer(c.text, task)


# ---------------------------------------------------------------- 5. kısıtlı çıktı

class Constrained(Harness):
    """Çıktı grammar ile JSON şemasına zorlanır. `reasoning` alanı önce gelir,
    böylece model cevaptan önce kısa bir düşünme alanına sahip olur."""
    name = "constrained"

    def _run(self, tr, task):
        if task.category == "code":
            schema = {"type": "object", "properties": {"code": {"type": "string"}},
                      "required": ["code"]}
            instr = (f"Write a Python function named `{task.entry_point}`. "
                     "Respond in JSON with the full source in `code`.")
        else:
            # sayısal cevap tipi: string serbestliğinde 1.5B model "bytes" gibi
            # anlamsız değerler üretti; grammar'ı sayıya kısıtlamak bunu engeller
            schema = {"type": "object",
                      "properties": {"reasoning": {"type": "string"}, "answer": {"type": "number"}},
                      "required": ["reasoning", "answer"]}
            instr = ("Respond in JSON. Put brief reasoning (max 3 sentences) in `reasoning` "
                     "and only the final answer (a number if numeric) in `answer`.")
        msgs = [{"role": "user", "content": f"{task.question}\n\n{instr}"}]
        c = tr.chat(msgs, max_tokens=max_tokens_for(task, 384), json_schema=schema)
        obj = json.loads(c.text)
        # model JSON'un `code` alanına da ```python çitleri koyabiliyor: onları soy
        return extract_answer(obj["code"], task) if task.category == "code" else extract_answer(
            f"ANSWER: {obj['answer']}", task)


# ---------------------------------------------------------------- 6. self-consistency

class SelfConsistency(Harness):
    """k adet sıcak (temperature>0) CoT örneği üretip çoğunluk oyu alır.
    Kod görevlerinde normalize edilmiş kaynak koda göre oylar (testleri kullanmak
    etiket sızıntısı olurdu)."""
    name = "self_consistency"

    def __init__(self, k: int = 5, temperature: float = 0.7):
        self.k, self.cot = k, ChainOfThought(temperature)

    def _run(self, tr, task):
        answers = []
        for i in range(self.k):
            try:
                answers.append(self.cot._run(tr, task, seed=i))
            except Exception:
                continue
        answers = [a for a in answers if a]
        if not answers:
            return ""
        votes = Counter(normalize_for_vote(a, task) for a in answers)
        winner = votes.most_common(1)[0][0]
        return next(a for a in answers if normalize_for_vote(a, task) == winner)


HARNESSES: dict[str, Harness] = {h.name: h for h in [
    DirectAnswer(), ChainOfThought(), ReAct(), PlanAndExecute(), Constrained(), SelfConsistency(),
]}
