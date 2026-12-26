"""Özellik grubu ablasyonu: hangi özellikler router'a gerçekten yardım ediyor?

    python -m harness_router.ablate                       # tüm görevler
    python -m harness_router.ablate --exclude-tool        # araç kategorisi hariç
    python -m harness_router.ablate --joint

Her yapılandırma için λ=0 ve λ=0.1'deki doğruluk/maliyet ile sabit taban çizgileri yazılır.
Not: C ve özellik seti burada test katları üzerinden seçiliyor; küçük veride bu iyimser
bir tahmindir. Farkları ~±3 puanlık gürültüyle birlikte okuyun.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .router import Featurizer, build_probe, evaluate, load_wide
from .tasks import load_tasks

CONFIGS = [
    ("eski: text+base", ["text", "base"]),
    ("base", ["base"]),
    ("base+mxc", ["base", "mxc"]),
    ("base+mxc+diff", ["base", "mxc", "diff"]),
    ("base+mxc+probe", ["base", "mxc", "probe"]),
    ("base+mxc+diff+probe", ["base", "mxc", "diff", "probe"]),
    ("text+base+mxc+diff+probe", ["text", "base", "mxc", "diff", "probe"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/matrix_small.jsonl")
    ap.add_argument("--tasks", default="data/tasks_small.jsonl")
    ap.add_argument("--exclude-tool", action="store_true")
    ap.add_argument("--joint", action="store_true")
    ap.add_argument("--Cs", nargs="+", type=float, default=[0.1, 1.0])
    ap.add_argument("--repeats", type=int, default=3, help="farklı görev karıştırmalarıyla CV tekrarı")
    args = ap.parse_args()

    tasks = {t.id: t for t in load_tasks(args.tasks)}
    df = pd.read_json(args.results, lines=True)
    if args.exclude_tool:
        df = df[df["category"] != "tool"]
    tmp = f"results/_ablate_tmp_{int(args.exclude_tool)}{int(args.joint)}.jsonl"
    df.to_json(tmp, orient="records", lines=True, force_ascii=False)
    piv, harnesses, params = load_wide(tmp)
    probe, probe_cost = build_probe(args.results, tasks, cache_path="results/probe_cache.json")
    cats = {k: t.category for k, t in tasks.items()}
    qs = {k: t.question for k, t in tasks.items()}

    lambdas = [0.0, 0.1]
    rows, base = [], None
    for name, groups in CONFIGS:
        for C in args.Cs:
            accs = {lam: [] for lam in lambdas}
            costs = {lam: [] for lam in lambdas}
            for rep in range(args.repeats):
                feat = Featurizer(qs, cats, groups=groups, probe=probe, model_sizes=params.values())
                res = evaluate(piv, harnesses, params, feat, cats, lambdas, args.joint, 5, C=C,
                               extra_cost=probe_cost if "probe" in groups else None,
                               seed=rep)
                r = res.set_index("policy")
                for lam in lambdas:
                    accs[lam].append(r.loc[f"learned:λ={lam}", "accuracy"])
                    costs[lam].append(r.loc[f"learned:λ={lam}", "mean_cost"])
                if base is None:
                    base = r
            rows.append({"features": name, "C": C,
                         "acc λ=0": np.mean(accs[0.0]), "±": np.std(accs[0.0]),
                         "cost λ=0": np.mean(costs[0.0]),
                         "acc λ=0.1": np.mean(accs[0.1]), "cost λ=0.1": np.mean(costs[0.1])})
            print(f"  {name:28s} C={C:<4} acc={rows[-1]['acc λ=0']:.3f}", flush=True)

    pd.set_option("display.width", 200)
    print("\n=== Ablasyon ({}{}) ===".format("model+harness" if args.joint else "harness",
                                           ", araç hariç" if args.exclude_tool else ""))
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n=== Taban çizgileri ===")
    b = base[~base.index.str.startswith("learned")].sort_values("accuracy", ascending=False)
    print(b.head(6)[["accuracy", "mean_cost"]].to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
