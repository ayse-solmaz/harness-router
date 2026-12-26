"""ReAct ayrıştırıcısının küçük model davranışlarına karşı testi (Ollama gerekmez)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from harness_router.harnesses import ReAct  # noqa: E402
from harness_router.llm import Completion  # noqa: E402
from harness_router.tasks import Task  # noqa: E402


class Scripted:
    def __init__(self, outputs):
        self.outputs, self.seen = list(outputs), []

    def chat(self, model, messages, **kw):
        self.seen.append(messages)
        return Completion(self.outputs.pop(0), 10, 10, 0.0)


TASK = Task(id="t", category="tool", question="Population of Zorvak plus Teluna?", answer="140090")


def test_hallucinated_final_answer_is_not_accepted():
    # model iki Action ve uydurma bir Final Answer'ı tek turda yazıyor
    c = Scripted([
        "Thought: x\nAction: lookup\nAction Input: Zorvak population\n"
        "Action: lookup\nAction Input: Teluna population\nFinal Answer: 99",
        "Thought: y\nAction: lookup\nAction Input: teluna_population",
        "Thought: z\nAction: calculator\nAction Input: 48213 + 91877",
        "Thought: done\nFinal Answer: 140090",
    ])
    r = ReAct().run(c, "m", TASK)
    assert r.answer == "140090", r
    # ikinci çağrının bağlamında yalnızca İLK aksiyon ve gerçek gözlem olmalı
    scratch = c.seen[1][-1]["content"]
    assert "Observation: 48213" in scratch and "Final Answer: 99" not in scratch
    assert scratch.count("Action:") == 1


def test_direct_final_answer_accepted():
    r = ReAct().run(Scripted(["Thought: I know it.\nFinal Answer: 42"]), "m", TASK)
    assert r.answer == "42" and r.n_calls == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
