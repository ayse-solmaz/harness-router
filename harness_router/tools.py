"""ReAct ve plan-and-execute'un kullandığı araçlar. Hepsi deterministik ve
yerel, böylece araç görevlerinin doğru cevabı sabit."""
from __future__ import annotations

import ast
import json
import operator
import re
from pathlib import Path

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        if isinstance(node.op, ast.Pow) and abs(_eval(node.right)) > 100:
            raise ValueError("üs çok büyük")
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("desteklenmeyen ifade")


def calculator(expression: str) -> str:
    try:
        v = _eval(ast.parse(expression.strip(), mode="eval").body)
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        return str(v)
    except Exception as e:  # modele hata metni geri dönsün
        return f"ERROR: {e}"


_KB_PATH = Path(__file__).parent.parent / "data" / "kb.json"
_KB: dict | None = None


def lookup(key: str) -> str:
    """Küçük bir sahte bilgi tabanı (data/kb.json). Model bu değerleri ezberden
    bilemez, bu yüzden araç kullanmak zorunda kalır."""
    global _KB
    if _KB is None:
        _KB = json.loads(_KB_PATH.read_text(encoding="utf-8")) if _KB_PATH.exists() else {}
    k = re.sub(r"[^\w\s\-]", "", key.strip().lower())          # "Zorqutu." -> zorqutu
    k = re.sub(r"[\s\-]+", "_", k).strip("_")
    if k in _KB:
        return str(_KB[k])
    # "Zorvak population" -> zorvak_population; "Zorvak" -> tek eşleşme varsa o
    words = [w for w in k.split("_") if w]
    hits = [kk for kk in _KB if words and all(w in kk for w in words)]
    if not hits:
        # "population of otdra": varlık adı tam kelime olarak geçen anahtarlar,
        # sonra öznitelik kelimesi de geçenler ("oten" "otenbe"ye eşleşmez)
        hits = [kk for kk in _KB if kk.split("_")[0] in words]
        attr = [kk for kk in hits if any(w in kk.split("_")[1:] for w in words)]
        hits = attr or hits
    elif len(hits) > 1:
        exact_entity = [kk for kk in hits if kk.split("_")[0] in words]
        hits = exact_entity or hits
    if len(hits) == 1:
        return str(_KB[hits[0]])
    shown = sorted(hits) if hits else sorted(_KB)[:20] + ["..."]
    return f"NOT_FOUND: '{k}'. Candidate keys: {', '.join(shown)}"


TOOLS = {
    # açıklamalar modele gider: İngilizce ve kopyalanabilecek somut örnek içermez
    # (1.5B model '12*(3+4)' örneğini kod sorusunda aynen kopyaladı)
    "calculator": (calculator, "Evaluates a pure arithmetic expression with numbers only "
                               "(+ - * / // % **, parentheses)."),
    "lookup": (lookup, "Returns the value stored for a key in the knowledge base. "
                       "Input: a key such as <entity>_<attribute>."),
}


def tool_descriptions() -> str:
    return "\n".join(f"- {name}: {desc}" for name, (_, desc) in TOOLS.items())


def call_tool(name: str, arg: str) -> str:
    name = name.strip().lower()
    if name not in TOOLS:
        return f"ERROR: bilinmeyen araç '{name}'. Mevcut: {', '.join(TOOLS)}"
    return TOOLS[name][0](arg)
