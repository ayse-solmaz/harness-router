"""Kod için "yaz, test et, düzelt".

Yalnızca SORUDA GÖRÜNEN test kullanılır; puanlamadaki gizli testlere bakılmaz.
Model kodu, yazılı olduğu gibi puanlanmadan önce burada da çalışır. Bu yüzden dosya, ağ ve
süreç erişimi olan kod hiç çalıştırılmaz; bu bir süzgeçtir, gerçek bir sandbox değildir.
"""
from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from harness_router.harnesses import Harness, format_instruction, max_tokens_for
from harness_router.tasks import extract_answer, normalize_for_vote

SYS = "Answer the question directly. Do not explain your reasoning."      # DirectAnswer ile aynı
SAFE_IMPORTS = {"math", "re", "collections", "itertools", "functools", "heapq", "bisect", "string",
                "operator", "datetime", "cmath", "fractions", "decimal", "statistics", "typing",
                "copy", "random", "sys", "array", "calendar", "numbers"}
BANNED = {"open", "eval", "exec", "compile", "input", "__import__", "getattr", "setattr", "globals",
          "locals", "vars", "breakpoint", "modules", "stdin", "stdout", "settrace"}


def unsafe(code: str) -> str | None:
    """Çalıştırılmaması gereken kodun nedeni; temizse None. Sözdizimi hatası burada elenmez."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    for n in ast.walk(tree):
        names = ([a.name for a in n.names] if isinstance(n, ast.Import) else
                 [n.module or "."] if isinstance(n, ast.ImportFrom) else [])
        for m in names:
            if m.split(".")[0] not in SAFE_IMPORTS:
                return f"import of '{m}' is not allowed"
        name = n.id if isinstance(n, ast.Name) else n.attr if isinstance(n, ast.Attribute) else ""
        imported = [a.name for a in n.names] if isinstance(n, ast.ImportFrom) else []
        for x in [name, *imported]:
            if x in BANNED or (x.startswith("__") and x not in ("__init__", "__name__")):
                return f"'{x}' is not allowed"
    return None


def visible_test(question: str) -> str:
    """Soru metnindeki ilk assert (çok satırlı olabilir)."""
    i = question.find("assert ")
    return question[i:].strip() if i != -1 else ""


def check(code: str, test: str, timeout: float = 10.0) -> tuple[bool, str]:
    """(geçti mi, modele gösterilecek geri bildirim)."""
    if not code.strip():
        return False, "No code was found in your answer."
    if why := unsafe(code):
        return False, f"The code was not run: {why}. Use plain Python."
    # assert a == b ise gerçek dönen değeri de göster
    show = ""
    try:
        t = ast.parse(test).body[0].test
        if isinstance(t, ast.Compare) and isinstance(t.ops[0], ast.Eq):
            show = f"print('RETURNED', repr({ast.unparse(t.left)})[:200])\n"
    except (SyntaxError, IndexError, AttributeError):
        pass
    env = {k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "PATH", "TEMP", "TMP")}
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "solution.py"
        f.write_text(f"{code}\n\n{show}{test}\n", encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-I", "-X", "utf8", str(f)], cwd=d, env=env, text=True,
                               encoding="utf-8", errors="replace", capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "The code did not finish (possible infinite loop)."
    if r.returncode == 0:
        return True, ""
    err = (r.stderr.strip().splitlines() or ["unknown error"])[-1][:200]
    got = re.findall(r"^RETURNED (.*)$", r.stdout, re.M)
    if err.startswith("AssertionError") and got:
        return False, f"The function returned {got[-1]}, which is not what the test expects."
    return False, f"Running it raised: {err}"


class TestAndRepair(Harness):
    """feedback=True: hatayı gösterip düzelttirir. False: aynı soruyu yeniden sorar (kontrol grubu)."""

    def __init__(self, tries: int = 4, feedback: bool = True):
        self.tries, self.feedback = tries, feedback
        self.name = "repair" if feedback else "resample"

    def _run(self, tr, task):
        self.first = self.passed_at = None
        test = visible_test(task.question)
        base = [{"role": "system", "content": SYS},
                {"role": "user", "content": f"{task.question}\n\n{format_instruction(task)}"}]
        msgs, seen = base, set()
        for i in range(self.tries):
            # ilk deneme DirectAnswer ile birebir aynı; tekrara düşerse biraz rastgelelik eklenir
            kw = {} if i == 0 or (self.feedback and len(seen) == i) else {"temperature": 0.7, "seed": i}
            c = tr.chat(msgs, max_tokens=max_tokens_for(task, 128), **kw)
            code = extract_answer(c.text, task)
            self.first = code if i == 0 else self.first
            ok, why = check(code, test) if test else (True, "")
            if ok:
                self.passed_at = i + 1
                return code
            seen.add(normalize_for_vote(code, task))
            if self.feedback:
                msgs = base + [{"role": "assistant", "content": f"```python\n{code}\n```"},
                               {"role": "user", "content": f"This code fails the test:\n{test}\n{why}\n"
                                "Find the mistake and write the corrected full function. "
                                + format_instruction(task)}]
        return self.first            # hiçbiri geçmediyse ilk cevap: direkt cevaptan kötü olmasın
