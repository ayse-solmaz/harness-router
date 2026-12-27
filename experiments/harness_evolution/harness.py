"""Ayarlarla değişebilen ReAct. Varsayılan ayar, projedeki ReAct ile birebir aynı davranır.

Düzenleyici model kod yazamaz; yalnızca aşağıdaki alanlardan birini değiştirebilir.
Katmanlar SearchEvo'daki sırayı izler: L4 araçlar, L3 bellek, L2 döngü, L1 planlama.
"""
from __future__ import annotations

import re

from harness_router.harnesses import _ACTION_RE, REACT_SYS, Harness, max_tokens_for
from harness_router.tasks import _NUM_RE, _to_float, extract_answer
from harness_router.tools import TOOLS, call_tool

DEFAULT = {
    "calculator_desc": TOOLS["calculator"][1],                                      # L4
    "lookup_desc": TOOLS["lookup"][1],                                              # L4
    "show_facts": False,                                                            # L3
    "max_steps": 6,                                                                 # L2
    "check_answer": False,                                                          # L2
    "check_message": "That number does not appear in any Observation.",             # L2
    "invalid_message": "Invalid format. Use 'Action:'/'Action Input:' or 'Final Answer:'.",  # L2
    "rules": [],                                                                    # L1
}
FIELDS = {     # alan -> (katman, tür, düzenleyiciye açıklama)
    "calculator_desc": ("L4", str, "description of the calculator tool shown to the agent"),
    "lookup_desc": ("L4", str, "description of the lookup tool shown to the agent"),
    "show_facts": ("L3", bool, "if true, every Observation also lists all facts found so far"),
    "max_steps": ("L2", int, "maximum number of tool steps, 4 to 12"),
    "check_answer": ("L2", bool, "if true, a final number that never appeared in an Observation is "
                                 "sent back to the agent with check_message (at most 2 times)"),
    "check_message": ("L2", str, "message used by check_answer; has no effect while it is false"),
    "invalid_message": ("L2", str, "message shown to the agent when its step has an invalid format"),
    "rules": ("L1", str, "one new general rule that is ADDED to the agent's system prompt"),
}


def system_prompt(cfg: dict) -> str:
    tools = f"- calculator: {cfg['calculator_desc']}\n- lookup: {cfg['lookup_desc']}"
    s = REACT_SYS.format(tools=tools)
    if cfg["rules"]:
        s += "\n\nRules:\n" + "\n".join(f"- {r}" for r in cfg["rules"])
    return s


class EvolvableReAct(Harness):
    name = "react_evolved"

    def __init__(self, cfg: dict | None = None):
        self.cfg = {**DEFAULT, **(cfg or {})}

    def _run(self, tr, task):
        cfg, facts, seen, checks, scratch = self.cfg, {}, set(), 0, ""
        # doğruluktan bağımsız davranış sinyalleri; teşhiste kullanılır
        self.signals = sig = {"not_found": 0, "invalid": 0, "calculator": 0, "calc_error": 0,
                              "out_of_steps": False, "unsupported_answer": False}
        msgs = [{"role": "system", "content": system_prompt(cfg)},
                {"role": "user", "content": f"Question: {task.question}"}]

        def supported(ans):
            v = _to_float(ans)
            return v is not None and any(abs(v - s) < 1e-6 for s in seen)

        for _ in range(cfg["max_steps"]):
            c = tr.chat(msgs + ([{"role": "assistant", "content": scratch}] if scratch else []),
                        max_tokens=max_tokens_for(task, 256), stop=["Observation:"])
            step = c.text.strip()
            m, fa = _ACTION_RE.search(step), step.find("Final Answer:")
            if fa != -1 and (m is None or fa < m.start()):
                ans = extract_answer(step[fa + len("Final Answer:"):].strip(), task, fallback_text=step)
                if cfg["check_answer"] and checks < 2 and not supported(ans):
                    checks += 1
                    scratch += f"{step[:fa].strip()}\nObservation: {cfg['check_message']}\n"
                    continue
                sig["unsupported_answer"] = not supported(ans)
                return ans
            if m:
                m = _ACTION_RE.search(step[:fa] if fa != -1 else step)
            if not m:
                sig["invalid"] += 1
                obs = cfg["invalid_message"]
            else:
                arg = m.group(2).strip().splitlines()[0]
                step = step[:m.start(2)] + arg
                tool = m.group(1).strip().lower()
                obs = call_tool(tool, arg)
                sig["calculator"] += tool == "calculator"
                sig["calc_error"] += tool == "calculator" and obs.startswith("ERROR")
                sig["not_found"] += obs.startswith("NOT_FOUND")
                if re.fullmatch(r"-?\d+(\.\d+)?", obs):
                    seen.add(float(obs))
                    if tool == "lookup":
                        facts[arg] = obs
                if cfg["show_facts"] and facts:
                    obs += "\nFacts so far: " + "; ".join(f"{k} = {v}" for k, v in facts.items())
            scratch += f"{step}\nObservation: {obs}\n"
        sig["out_of_steps"] = True
        msgs.append({"role": "assistant", "content": scratch})
        msgs.append({"role": "user", "content": "Stop using tools now. End your response with a final line "
                                                "of the form 'ANSWER: <answer>' (a number if numeric)."})
        c = tr.chat(msgs, max_tokens=max_tokens_for(task, 128))
        ans = extract_answer(c.text, task)
        sig["unsupported_answer"] = not supported(ans)
        return ans


def apply_edit(cfg: dict, field: str, value, forbidden: set[str]) -> dict:
    """Tek alanlık düzenlemeyi uygular; geçersizse ValueError verir."""
    if field not in FIELDS:
        raise ValueError(f"unknown field {field}")
    typ, text = FIELDS[field][1], str(value).strip()
    if typ is bool:
        if text.lower() not in ("true", "false"):
            raise ValueError("value must be true or false")
        new = text.lower() == "true"
    elif typ is int:
        if not text.isdigit() or not 4 <= int(text) <= 12:
            raise ValueError("value must be an integer from 4 to 12")
        new = int(text)
    else:
        if not 10 <= len(text) <= 300:
            raise ValueError("text must have 10 to 300 characters")
        # alıştırma sorusunun kendisi harness'a sızmasın
        words = set(re.findall(r"[a-z]+", text.lower()))
        if words & forbidden or any(len(n.replace(",", "")) > 2 for n in _NUM_RE.findall(text)):
            raise ValueError("text must be general: no names or numbers taken from the tasks")
        new = [*cfg["rules"], text] if field == "rules" else text
        if field == "rules" and text in cfg["rules"]:
            raise ValueError("this rule already exists")
    if new == cfg[field]:
        raise ValueError("this edit changes nothing")
    if field == "check_message" and not cfg["check_answer"]:
        raise ValueError("check_message has no effect while check_answer is false")
    return {**cfg, field: new}
