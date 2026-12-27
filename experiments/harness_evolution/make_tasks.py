"""Alıştırma, gizli sınav ve görülmemiş soru tipi setlerini üretir (kendi bilgi tabanıyla).

    python -X utf8 -m experiments.harness_evolution.make_tasks

practice : 60 soru, 5 bilinen şablon      -> döngü yalnızca bunları görür
heldout  : 100 soru, aynı 5 şablon, yeni varlıklar  -> en sonda bir kez
ood      : 50 soru, 5 YENİ şablon         -> en sonda bir kez
"""
import json
import random
from pathlib import Path

from harness_router.prepare_data import _name, tool_tasks

HERE = Path(__file__).parent
SEED = 2026


def ood_tasks(n, rng, kb):
    used = {k.split("_")[0] for k in kb}

    def add(**attrs):
        e = _name(rng, used)
        kb.update({f"{e}_{k}": v for k, v in attrs.items()})
        return e, attrs

    def city():
        return add(population=rng.randint(10_000, 900_000), area_km2=rng.randint(20, 900))

    def stock_value():
        (w, a), (p, b) = add(stock=rng.randint(200, 9000)), add(price=rng.randint(5, 250))
        return (f"Warehouse {w.title()} holds only {p.title()}. What is the total value of its stock "
                f"at the price of {p.title()}?", a["stock"] * b["price"])

    def change():
        (p, a), x = add(price=rng.randint(5, 90)), rng.randint(2, 9)
        paid = a["price"] * x + rng.randint(1, 200)
        return (f"A customer pays {paid} for {x} {p.title()}. How much change should they get?",
                paid - x * a["price"])

    def three_cities():
        cs = [city() for _ in range(3)]
        names = [c.title() for c, _ in cs]
        return (f"What is the combined area in km2 of {names[0]}, {names[1]} and {names[2]}?",
                sum(a["area_km2"] for _, a in cs))

    def growth():
        (c, a), pct = city(), rng.choice([10, 20, 25, 50])
        return (f"The population of {c.title()} grows by {pct} percent. What is the new population, "
                "rounded down to an integer?", a["population"] * (100 + pct) // 100)

    def trucks():
        (w, a), cap = add(stock=rng.randint(200, 9000)), rng.randint(20, 90)
        return (f"One truck carries {cap} units. How many full trucks can be loaded from the stock "
                f"of warehouse {w.title()}?", a["stock"] // cap)

    out, makers = [], [stock_value, change, three_cities, growth, trucks]
    for i in range(n):
        f = makers[i % len(makers)]
        q, ans = f()
        out.append({"id": f"ood{i}", "category": "tool",
                    "question": q + " Use the lookup tool for facts.", "answer": str(ans),
                    "meta": {"source": "generated", "template": f.__name__}})
    return out


def build():
    rng, kb = random.Random(SEED), {}
    known = tool_tasks(160, rng, kb)
    sets = {"practice": known[:60], "heldout": known[60:], "ood": ood_tasks(50, rng, kb)}
    for name in ("practice", "heldout"):
        for i, t in enumerate(sets[name]):
            t["id"] = f"{name}{i}"
    return sets, kb


def main():
    (HERE / "data").mkdir(exist_ok=True)
    sets, kb = build()
    for name, ts in sets.items():
        (HERE / "data" / f"{name}.jsonl").write_text(
            "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in ts), encoding="utf-8")
        print(name, len(ts))
    (HERE / "data" / "kb.json").write_text(json.dumps(kb, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
