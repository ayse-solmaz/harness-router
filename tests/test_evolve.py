"""Harness evrimi döngüsünün testleri (Ollama gerekmez):  python -X utf8 tests/test_evolve.py"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from experiments.harness_evolution import evolve as ev  # noqa: E402
from experiments.harness_evolution import make_tasks  # noqa: E402
from experiments.harness_evolution.harness import DEFAULT, EvolvableReAct, apply_edit  # noqa: E402
from harness_router import tools  # noqa: E402
from harness_router.harnesses import ReAct  # noqa: E402
from harness_router.llm import Completion  # noqa: E402
from harness_router.tasks import Task  # noqa: E402

DATA = Path(ev.__file__).parent / "data"
TASK = Task(id="t", category="tool", question="Population of Zorvak plus Teluna?", answer="30")


class Scripted:
    def __init__(self, outputs):
        self.outputs, self.seen = list(outputs), []

    def chat(self, model, messages, **kw):
        self.seen.append((messages, kw))
        return Completion(self.outputs.pop(0), 1, 1, 0.0)


def _raises(f, *a):
    try:
        f(*a)
    except ValueError:
        return True
    return False


def test_default_is_identical_to_react():
    tools._KB = {"zorvak_population": 10}
    outs = ["Thought: a\nAction: lookup\nAction Input: zorvak_population\nFinal Answer: 5", "saçma",
            "Action: calculator\nAction Input: 10 +", "Action: lookup\nAction Input: yok"] + \
           ["Action: calculator\nAction Input: 10 + 20"] * 2 + ["ANSWER: 30"]
    a, b = Scripted(outs), Scripted(outs)
    ra, rb = ReAct().run(a, "m", TASK), EvolvableReAct().run(b, "m", TASK)
    assert not ra.error and not rb.error, (ra.error, rb.error)
    assert a.seen == b.seen and ra.answer == rb.answer == "30"


def test_check_answer_sends_back_guesses():
    tools._KB = {"zorvak_population": 10}
    outs = ["Final Answer: 99", "Action: calculator\nAction Input: 10+20", "Final Answer: 30"]
    r = EvolvableReAct({"check_answer": True}).run(Scripted(outs), "m", TASK)
    assert r.answer == "30" and r.n_calls == 3
    # iki uyarıdan sonra inatçı cevap kabul edilir, sonsuz döngü olmaz
    r = EvolvableReAct({"check_answer": True}).run(Scripted(["Final Answer: 99"] * 3), "m", TASK)
    assert r.answer == "99" and r.n_calls == 3


def test_edit_validation():
    bad = {"zorvak"}
    assert apply_edit(DEFAULT, "check_answer", "true", bad)["check_answer"] is True
    assert apply_edit(DEFAULT, "rules", "Always use the calculator.", bad)["rules"] and not DEFAULT["rules"]
    for f, v in [("max_steps", "99"), ("show_facts", "false"), ("yok", "x"), ("rules", "kısa"),
                 ("rules", "The population of Zorvak is known."), ("rules", "The answer is always 583812."),
                 ("check_message", "Please use the calculator.")]:
        assert _raises(apply_edit, DEFAULT, f, v, bad), (f, v)


def test_gate():
    assert ev.sign_test(4, 0) == 1 / 16 and ev.sign_test(0, 0) == 1
    mk = lambda s: {i: {"correct": c == "1"} for i, c in enumerate(s)}
    assert ev.gate(mk("0000"), mk("1111"), 4)[0] == "accept"
    assert ev.gate(mk("0001"), mk("1110"), 4)[0] == "reject"
    assert ev.gate(mk("0000"), mk("1111"), 60)[0] == "reject"      # yarıda kesilen aday kabul edilmez


def test_task_sets_are_separate_and_reproducible():
    sets, kb = make_tasks.build()
    saved = {n: [json.loads(x) for x in (DATA / f"{n}.jsonl").read_text(encoding="utf-8").splitlines()]
             for n in sets}
    assert saved == sets and json.loads((DATA / "kb.json").read_text(encoding="utf-8")) == kb
    names = {n: {w.strip("?.,").lower() for t in ts for w in t["question"].split()} & {k.split("_")[0] for k in kb}
             for n, ts in sets.items()}
    assert not names["practice"] & names["heldout"] and not names["practice"] & names["ood"]
    tmpl = {n: {t["meta"]["template"] for t in ts} for n, ts in sets.items()}
    assert tmpl["practice"] == tmpl["heldout"] and not tmpl["practice"] & tmpl["ood"]


def test_loop_accepts_resumes_and_reports_infra_errors():
    # "calculator" kuralı varsa doğru cevap veren sahte ajan
    class Agent:
        def chat(self, model, messages, **kw):
            good = "always use" in messages[0]["content"]
            return Completion("Final Answer: " + ("30" if good else "1"), 1, 1, 0.0)
    tasks = [Task(id=f"t{i}", category="tool", question="Sum?", answer="30") for i in range(8)]
    edits = [{"field": "max_steps", "value": "8", "diagnosis": "", "expected_effect": ""},
             {"field": "rules", "value": "always use the calculator", "diagnosis": "", "expected_effect": ""}]
    with tempfile.TemporaryDirectory() as d:
        calls = []
        evo = lambda p, seed: calls.append(p) or edits[seed // 10 - 1]
        quiet = lambda s: None
        ev.loop(Agent(), tasks, Path(d), 1, evo, quiet)
        cfg = ev.loop(Agent(), tasks, Path(d), 2, evo, quiet)
        led = [json.loads(x) for x in (Path(d) / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [e["verdict"] for e in led] == ["reject", "accept"] and len(calls) == 2
        assert cfg["rules"] == ["always use the calculator"] and cfg["max_steps"] == 6
        assert "max_steps" in calls[1].split("PREVIOUS EDITS")[1]

    class Down:
        def chat(self, *a, **k):
            import requests
            raise requests.ConnectionError("kapalı")
    try:
        ev.run_task(Down(), DEFAULT, tasks[0])
    except ev.InfraError:
        pass
    else:
        raise AssertionError("altyapı hatası adayın hatası sayıldı")


def test_interrupted_candidate_keeps_its_edit():
    class Agent:
        left = 10 ** 6

        def chat(self, model, messages, **kw):
            if self.left == 0:
                raise KeyboardInterrupt          # uygulama koşunun ortasında kapandı
            self.left -= 1
            return Completion("Final Answer: 1", 1, 1, 0.0)
    tasks = [Task(id=f"t{i}", category="tool", question="Sum?", answer="30") for i in range(8)]
    asked = []

    def evo(prompt, seed):                       # her soruluşunda başka bir öneri verir
        asked.append(seed)
        return {"field": "max_steps", "value": str(6 + len(asked)), "diagnosis": "", "expected_effect": ""}
    with tempfile.TemporaryDirectory() as d:
        a, out, quiet = Agent(), Path(d), lambda s: None
        a.left = 8 + 3
        try:
            ev.loop(a, tasks, out, 1, evo, quiet)
        except KeyboardInterrupt:
            pass
        with (out / "run_01.jsonl").open("a", encoding="utf-8") as f:
            f.write('{"task_id": "t3", "corr')       # yarım satır
        a.left = 10 ** 6
        ev.loop(a, tasks, out, 1, evo, quiet)
        led = ev.read_rows(out / "ledger.jsonl")
        assert len(asked) == 1 and led[0]["value"] == "7" and led[0]["n"] == 8


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
