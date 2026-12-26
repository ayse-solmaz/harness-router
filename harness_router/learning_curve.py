"""Eğitim verisi arttıkça router iyileşiyor mu?

    python -m harness_router.learning_curve [--joint]

Test görevleri her boyutta AYNIDIR (tekrarlı 5 katlı CV); yalnızca eğitimdeki görev sayısı
değişir. Güven aralıkları görev bazında eşleştirilmiş bootstrap ile hesaplanır.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .router import Featurizer, build_probe, fit_clf, load_wide
from .tasks import load_tasks

PROBE = [("qwen2.5:1.5b", "direct"), ("qwen2.5:1.5b", "cot")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/matrix_large.jsonl")
    ap.add_argument("--tasks", default="data/tasks_large.jsonl")
    ap.add_argument("--joint", action="store_true")
    ap.add_argument("--sizes", nargs="+", type=int, default=[20, 40, 80, 120, 160])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--lam", type=float, default=0.05)
    a = ap.parse_args()

    T = {t.id: t for t in load_tasks(a.tasks)}
    cats = {k: t.category for k, t in T.items()}
    qs = {k: t.question for k, t in T.items()}
    piv, H, params = load_wide(a.results)
    models = sorted(params, key=params.get)
    tasks = np.array(sorted(T))
    n = len(tasks)
    idx = pd.MultiIndex.from_product([models, tasks])
    A = piv["correct"].loc[idx].values.reshape(len(models), n, len(H))      # model, görev, harness
    C = piv["cost"].loc[idx].values.reshape(len(models), n, len(H))
    cat = np.array([cats[t] for t in tasks])
    ref = float(np.median(C))
    probe, pcost = build_probe(a.results, T, PROBE, "results/probe_cache_large.json")
    pc = np.array([pcost[t] for t in tasks])

    variants = {"router": (["text", "base"], 0.0), "router+mxc": (["base", "mxc"], 0.0),
                "router+probe": (["base", "mxc", "probe"], 0.0),
                f"router λ={a.lam}": (["base", "mxc"], a.lam)}
    log: dict = {}      # (politika, boyut) -> görev başına [doğruluk toplamı, maliyet toplamı]

    def add(name, size, te, pick, extra=0.0):
        """pick: (M, len(te)) harness indeksleri; ortak modda (mi, hi) çifti."""
        s = log.setdefault((name, size), np.zeros((n, 2)))
        if a.joint:
            mi, hi = pick
            s[te, 0] += A[mi, te, hi]; s[te, 1] += C[mi, te, hi] + extra
        else:
            for m in range(len(models)):
                s[te, 0] += A[m, te, pick[m]] / len(models)
                s[te, 1] += (C[m, te, pick[m]] + extra) / len(models)

    def choose(S):      # S: (M, len(te), H) skor
        if not a.joint:
            return S.argmax(2)
        flat = S.transpose(1, 0, 2).reshape(S.shape[1], -1).argmax(1)
        return np.divmod(flat, len(H))

    for rep in range(a.repeats):
        folds = np.array_split(np.random.RandomState(rep).permutation(n), 5)
        for i, te in enumerate(folds):
            tr_all = np.concatenate([f for j, f in enumerate(folds) if j != i])
            for size in a.sizes:
                tr = tr_all[:size]
                acc_m = A[:, tr].mean(1)                                    # en iyi sabit (eğitimden)
                add("sabit (eğitimde en iyi)", size, te,
                    choose(np.repeat(acc_m[:, None], len(te), 1) if a.joint
                           else np.repeat(np.broadcast_to(acc_m.mean(0), acc_m.shape)[:, None], len(te), 1)))
                tab = np.stack([[(A[m, tr[cat[tr] == c]].mean(0) if (cat[tr] == c).any() else acc_m[m])
                                 - 1e-6 * C[m, tr].mean(0) for c in cat[te]] for m in range(len(models))])
                add("tablo kuralı", size, te, choose(tab))
                cst = np.stack([[C[m, tr[cat[tr] == c]].mean(0) if (cat[tr] == c).any() else C[m, tr].mean(0)
                                 for c in cat[te]] for m in range(len(models))])
                for name, (groups, lam) in variants.items():
                    f = Featurizer(qs, cats, groups, probe, params.values()).fit(list(tasks[tr]))
                    Xtr = f(list(tasks[tr]) * len(models), [params[m] for m in models for _ in tr])
                    Xte = f(list(tasks[te]) * len(models), [params[m] for m in models for _ in te])
                    P = np.stack([fit_clf(Xtr, A[:, tr, h].reshape(-1), 0.1).predict_proba(Xte)[:, 1]
                                  .reshape(len(models), len(te)) for h in range(len(H))], 2)
                    add(name, size, te, choose(P - lam * cst / ref),
                        pc[te] if "probe" in groups else 0.0)

    for v in log.values():
        v /= a.repeats
    names = list(dict.fromkeys(k[0] for k in log))
    print(f"\n=== {'model+harness' if a.joint else 'harness'} | doğruluk (maliyet) ===")
    print(pd.DataFrame({s: {p: "{:.3f} ({:.2f})".format(*log[p, s].mean(0)) for p in names}
                        for s in a.sizes}).to_string())
    if a.joint:
        fixed = {f"{m}+{h}": np.c_[A[i, :, j], C[i, :, j]] for i, m in enumerate(models) for j, h in enumerate(H)}
        AA, CC = A.transpose(1, 0, 2).reshape(n, -1), C.transpose(1, 0, 2).reshape(n, -1)
        orc = np.c_[AA.max(1), np.where(AA.max(1) > 0, np.where(AA > 0, CC, np.inf).min(1), CC.min(1))]
    else:
        fixed = {h: np.c_[A[:, :, j].mean(0), C[:, :, j].mean(0)] for j, h in enumerate(H)}
        best = np.where(A.max(2) > 0, np.where(A > 0, C, np.inf).min(2), C.min(2))
        orc = np.c_[A.max(2).mean(0), best.mean(0)]
    print("\nsabit seçenekler:")
    for k, v in sorted(fixed.items(), key=lambda kv: -kv[1][:, 0].mean())[:6]:
        print("  {:32s} {:.3f} ({:.2f})".format(k, *v.mean(0)))
    print("  {:32s} {:.3f} ({:.2f})".format("oracle", *orc.mean(0)))

    s = a.sizes[-1]
    top = max(fixed, key=lambda k: fixed[k][:, 0].mean())
    B = np.random.RandomState(0).randint(0, n, (5000, n))
    print(f"\nfark, {s} eğitim görevi, %95 aralık (puan):")
    for p in names[1:]:
        for ref_n, r in (("tablo kuralı", log["tablo kuralı", s]), (top, fixed[top])):
            if p == ref_n:
                continue
            d = (log[p, s][:, 0] - r[:, 0]) * 100
            lo, hi = np.percentile(d[B].mean(1), [2.5, 97.5])
            print(f"  {p:14s} - {ref_n:24s} {d.mean():+5.1f}  [{lo:+.1f}, {hi:+.1f}]")


if __name__ == "__main__":
    main()
