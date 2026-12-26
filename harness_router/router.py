"""Router eğitimi ve karşılaştırma.

Fikir: Her harness h için bir sınıflandırıcı P(doğru | soru, model, h) öğrenir.
Maliyet tahmini eğitim katındaki ortalama maliyetten gelir. Router şunu seçer:

    argmax_h  P(doğru | h)  -  lambda * maliyet(h) / referans_maliyet

Aynı skorlayıcı model özelliklerini de girdi olarak aldığı için `--joint` modunda
(model, harness) çiftini birlikte seçebilir.

Değerlendirme GroupKFold ile görev bazında yapılır: router test sorularını hiç görmez.

    python -m harness_router.router --results results/matrix.jsonl --tasks data/sample_tasks.jsonl
    python -m harness_router.router ... --joint
"""
from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from .tasks import load_tasks

CATEGORIES = ["math", "code", "tool"]


# ---------------------------------------------------------------- veri

def load_wide(results_path: str):
    df = pd.read_json(results_path, lines=True)
    df["correct"] = df["correct"].astype(float)
    harnesses = sorted(df["harness"].unique())
    piv = {v: df.pivot_table(index=["model", "task_id"], columns="harness", values=v,
                             aggfunc="first")[harnesses]
           for v in ["correct", "cost", "total_tokens"]}
    keep = piv["correct"].dropna().index          # tüm harness'ları olan satırlar
    piv = {k: v.loc[keep] for k, v in piv.items()}
    params = df.drop_duplicates("model").set_index("model")["params_b"].to_dict()
    return piv, harnesses, params


FEATURE_GROUPS = ("text", "base", "mxc", "diff", "probe")

MATH_CUES = ["each", "per", "every", "twice", "half", "times", "more", "less", "remain",
             "total", "percent", "%", "average", "after", "left", "profit", "week", "hour"]
CODE_CUES = ["string", "list", "tuple", "dict", "sort", "prime", "regex", "recurs", "matrix",
             "binary", "sum", "count", "max", "min", "substring", "digit", "char", "path"]
_NUM = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def difficulty_features(q: str, cat: str) -> list[float]:
    """Metinden ucuz zorluk sinyalleri (kategoriye göre ayrı bloklar, diğerleri 0)."""
    ql = q.lower()
    nums = [float(x.replace(",", "")) for x in _NUM.findall(q)]
    f = [len(q.split()) / 60, len(nums) / 5,
         np.log10(max(nums) + 1) / 4 if nums else 0.0,
         len(re.findall(r"[.?!](\s|$)", q)) / 5,
         float(bool(re.search(r"\d+/\d+|%|percent", ql))),
         float(bool(re.search(r"\d\.\d", q)))]
    if cat == "math":
        f += [float(c in ql) for c in MATH_CUES]
    else:
        f += [0.0] * len(MATH_CUES)
    if cat == "code":
        test = q.split("assert", 1)[1] if "assert" in q else ""
        depth = cur = 0
        for ch in test:
            cur += ch in "([{"
            cur -= ch in ")]}"
            depth = max(depth, cur)
        f += [len(test) / 100, test.count(",") / 5, depth / 3]
        f += [float(c in ql) for c in CODE_CUES]
    else:
        f += [0.0] * (3 + len(CODE_CUES))
    return f


class Featurizer:
    """Özellik grupları (`groups` ile seçilir):

    text  : soru metni TF-IDF
    base  : kategori one-hot, log2(boyut), uzunluk, sayı adedi, kategori x boyut
    mxc   : model one-hot ve model x kategori one-hot (tablo kuralını ifade edebilsin diye)
    diff  : elle zorluk sinyalleri (difficulty_features), log2(boyut) ile etkileşimli
    probe : ucuz ön-koşum sinyalleri (build_probe), log2(boyut) ile etkileşimli
    """

    def __init__(self, questions: dict[str, str], categories: dict[str, str],
                 groups=("text", "base"), probe: dict[str, list[float]] | None = None,
                 model_sizes=(), text_features: int = 300):
        self.q, self.cat = questions, categories
        self.groups = set(groups)
        self.probe = probe or {}
        self.sizes = sorted(model_sizes)
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=text_features)

    def fit(self, task_ids):
        if "text" in self.groups:
            self.tfidf.fit([self.q[t] for t in task_ids])
        return self

    def __call__(self, task_ids, params_b):
        dense = []
        for t, p in zip(task_ids, params_b):
            q, c_ = self.q[t], self.cat[t]
            cat = [float(c_ == c) for c in CATEGORIES]
            lp = np.log2(p)
            row: list[float] = []
            if "base" in self.groups:
                row += cat + [lp, lp ** 2, len(q) / 300, len(re.findall(r"\d+", q)) / 5]
                row += [c * lp for c in cat]
            if "mxc" in self.groups:
                m1 = [float(p == s) for s in self.sizes]
                row += m1 + [a * b for a in m1 for b in cat]
            if "diff" in self.groups:
                d = difficulty_features(q, c_)
                row += d + [x * lp for x in d]
            if "probe" in self.groups:
                pr = self.probe[t]
                row += pr + [x * lp for x in pr]
            dense.append(row)
        parts = [csr_matrix(np.array(dense))]
        if "text" in self.groups:
            parts.insert(0, self.tfidf.transform([self.q[t] for t in task_ids]))
        return hstack(parts).tocsr()


# ---------------------------------------------------------------- probe

PROBE_PAIRS = [("qwen2.5:0.5b", "direct"), ("qwen2.5:1.5b", "direct")]


def build_probe(results_path: str, tasks: dict, pairs=PROBE_PAIRS,
                cache_path: str | None = None):
    """Her görev için ucuz harness'ların çıktılarından güven sinyalleri.

    Gerçek kullanımda router karar vermeden önce bu ucuz çiftler koşulur; maliyetleri
    ilgili politikaya eklenir. Doğruluk etiketi (correct) KULLANILMAZ. Kodda yalnızca
    soruda görünen ilk test çalıştırılır (MBPP soruda gösterir), gizli testler değil.

    Döner: (özellikler {task: [..]}, maliyet {task: float})
    """
    import json
    import os
    from .tasks import _run_code_tests, normalize_for_vote

    cache = {}
    if cache_path and os.path.exists(cache_path):
        cache = json.load(open(cache_path, encoding="utf-8"))
    rows = {}
    with open(results_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if (r["model"], r["harness"]) in pairs:
                rows[(r["model"], r["harness"], r["task_id"])] = r

    feats, costs = {}, {}
    for tid, task in tasks.items():
        rs = [rows.get((m, h, tid)) for m, h in pairs]
        if any(r is None for r in rs):
            continue
        answers = [(r.get("answer") or "").strip() for r in rs]
        norm = [normalize_for_vote(a, task) if a else "" for a in answers]
        agree = float(len(set(norm)) == 1 and norm[0] != "")
        empty = float(any(a == "" for a in answers))
        if task.category == "code":
            vis = []
            for (m, h), a in zip(pairs, answers):
                key = f"{m}|{h}|{tid}"
                if key not in cache:
                    cache[key] = bool(a) and bool(task.tests) and _run_code_tests(a, task.tests[:1])
                vis.append(float(cache[key]))
        else:
            vis = [0.0] * len(pairs)
        toks = [np.log2(r["completion_tokens"] + 1) / 8 if r.get("completion_tokens") is not None
                else np.log2(r["total_tokens"] + 1) / 10 for r in rs]
        feats[tid] = [agree, empty] + vis + [float(all(vis) and task.category == "code")] + toks
        costs[tid] = float(sum(r["cost"] for r in rs))
    if cache_path:
        json.dump(cache, open(cache_path, "w", encoding="utf-8"))
    return feats, costs


class _Const:
    def __init__(self, p): self.p = p
    def predict_proba(self, X): return np.column_stack([1 - np.full(X.shape[0], self.p),
                                                        np.full(X.shape[0], self.p)])


def fit_clf(X, y, C: float = 1.0):
    if len(set(y)) < 2:
        return _Const(float(y[0]) if len(y) else 0.5)
    return LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(X, y)


# ---------------------------------------------------------------- değerlendirme

def evaluate(piv, harnesses, params, featurizer, cats, lambdas, joint=False, n_folds=5,
             C: float = 1.0, extra_cost: dict[str, float] | None = None, seed: int | None = None):
    """extra_cost: öğrenilmiş politikaların görev başına ödediği ek maliyet (probe)."""
    extra_cost = extra_cost or {}
    acc, cost, tok = piv["correct"], piv["cost"], piv["total_tokens"]
    rows = acc.index.to_frame(index=False)
    task_ids = rows["task_id"].unique()
    models = sorted(rows["model"].unique(), key=lambda m: params[m])
    ref_cost = float(np.median(cost.values))
    k = min(n_folds, len(task_ids))
    if seed is None:
        splits = list(GroupKFold(n_splits=k).split(task_ids, groups=task_ids))
    else:   # görevleri karıştırıp k parçaya böl (tekrarlı CV için)
        perm = np.random.RandomState(seed).permutation(len(task_ids))
        folds = np.array_split(perm, k)
        splits = [(np.concatenate([f for j, f in enumerate(folds) if j != i]), folds[i])
                  for i in range(k)]

    # politika -> birim başına (doğru, maliyet, token) listesi
    log: dict[str, list[tuple[float, float, float]]] = {}

    def record(name, a, c, t):
        log.setdefault(name, []).append((a, c, t))

    for tr_idx, te_idx in splits:
        tr_tasks, te_tasks = set(task_ids[tr_idx]), list(task_ids[te_idx])
        tr = rows[rows["task_id"].isin(tr_tasks)]
        featurizer.fit(sorted(tr_tasks))
        Xtr = featurizer(tr["task_id"].tolist(), [params[m] for m in tr["model"]])
        clfs = {h: fit_clf(Xtr, acc.loc[list(zip(tr["model"], tr["task_id"])), h].values, C)
                for h in harnesses}

        # maliyet tahmini: eğitim katında (model, kategori, harness) ortalaması
        tr_cost = cost.loc[list(zip(tr["model"], tr["task_id"]))].copy()
        tr_cost["cat"] = [cats[t] for t in tr["task_id"]]
        cost_tab = tr_cost.groupby([tr_cost.index.get_level_values(0), "cat"]).mean()

        # tablo kuralı: eğitimde (model, kategori) için en yüksek doğruluklu harness
        tr_acc = acc.loc[list(zip(tr["model"], tr["task_id"]))].copy()
        tr_acc["cat"] = [cats[t] for t in tr["task_id"]]
        acc_tab = tr_acc.groupby([tr_acc.index.get_level_values(0), "cat"]).mean()

        def score(task, model):
            X = featurizer([task], [params[model]])
            p = np.array([clfs[h].predict_proba(X)[0, 1] for h in harnesses])
            key = (model, cats[task])
            c = cost_tab.loc[key].values if key in cost_tab.index else cost.mean().values
            return p, c

        if not joint:
            for task in te_tasks:
                for model in models:
                    a, c, t = acc.loc[(model, task)], cost.loc[(model, task)], tok.loc[(model, task)]
                    for h in harnesses:                                   # sabit harness
                        record(f"fixed:{h}", a[h], c[h], t[h])
                    h = rule_based(params[model], cats[task])             # el yazımı kural
                    record("rule:hand", a[h], c[h], t[h])
                    key = (model, cats[task])                             # tablo kuralı
                    h = acc_tab.loc[key].idxmax() if key in acc_tab.index else "cot"
                    record("rule:table", a[h], c[h], t[h])
                    p, ce = score(task, model)                            # öğrenilmiş
                    for lam in lambdas:
                        h = harnesses[int(np.argmax(p - lam * ce / ref_cost))]
                        record(f"learned:λ={lam}", a[h], c[h] + extra_cost.get(task, 0.0), t[h])
                    ok = [h for h in harnesses if a[h] == 1]              # kahin
                    h = min(ok, key=lambda h: c[h]) if ok else min(harnesses, key=lambda h: c[h])
                    record("oracle", a[h], c[h], t[h])
        else:
            pairs = [(m, h) for m in models for h in harnesses]
            for task in te_tasks:
                for m, h in pairs:
                    record(f"fixed:{m}+{h}", acc.loc[(m, task), h], cost.loc[(m, task), h],
                           tok.loc[(m, task), h])
                scored = {m: score(task, m) for m in models}
                for lam in lambdas:
                    best = max(pairs, key=lambda mh: scored[mh[0]][0][harnesses.index(mh[1])]
                               - lam * scored[mh[0]][1][harnesses.index(mh[1])] / ref_cost)
                    m, h = best
                    record(f"learned:λ={lam}", acc.loc[(m, task), h],
                           cost.loc[(m, task), h] + extra_cost.get(task, 0.0),
                           tok.loc[(m, task), h])
                ok = [(m, h) for m, h in pairs if acc.loc[(m, task), h] == 1]
                m, h = min(ok or pairs, key=lambda mh: cost.loc[(mh[0], task), mh[1]])
                record("oracle", acc.loc[(m, task), h], cost.loc[(m, task), h],
                       tok.loc[(m, task), h])

    res = pd.DataFrame([{"policy": k, "accuracy": np.mean([x[0] for x in v]),
                         "mean_cost": np.mean([x[1] for x in v]),
                         "mean_tokens": np.mean([x[2] for x in v]), "n": len(v)}
                        for k, v in log.items()])
    return res.sort_values(["accuracy", "mean_cost"], ascending=[False, True])


def rule_based(params_b: float, category: str) -> str:
    """İlk hipotezler; matris sonuçlarına bakıp güncelle."""
    small = params_b <= 1.5
    if category == "tool":
        return "plan_execute" if small else "react"
    if category == "math":
        return "constrained" if small else "cot"
    return "cot" if small else "direct"


def pareto(res: pd.DataFrame) -> pd.DataFrame:
    """Hiçbir politikanın hem daha ucuz hem daha doğru olmadığı politikalar."""
    r = res[res["policy"] != "oracle"].sort_values("mean_cost")   # kahin gerçekçi değil
    front, best = [], -1.0
    for _, row in r.iterrows():
        if row["accuracy"] > best:
            front.append(row["policy"])
            best = row["accuracy"]
    return res[res["policy"].isin(front)].sort_values("mean_cost")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/matrix_small.jsonl")
    ap.add_argument("--tasks", default="data/tasks_small.jsonl")
    ap.add_argument("--joint", action="store_true", help="(model, harness) çiftini birlikte seç")
    ap.add_argument("--lambdas", nargs="+", type=float, default=[0.0, 0.05, 0.1, 0.2, 0.5])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--features", nargs="+", default=["text", "base"], choices=FEATURE_GROUPS)
    ap.add_argument("--C", type=float, default=1.0, help="lojistik regresyon düzenlileştirme")
    ap.add_argument("--probe-from", default=None,
                    help="probe sinyallerinin okunacağı sonuç dosyası (varsayılan --results)")
    args = ap.parse_args()

    tasks = {t.id: t for t in load_tasks(args.tasks)}
    piv, harnesses, params = load_wide(args.results)
    probe, probe_cost = None, None
    if "probe" in args.features:
        probe, probe_cost = build_probe(args.probe_from or args.results, tasks,
                                        cache_path="results/probe_cache.json")
        print(f"probe: {len(probe)} görev, ort. ek maliyet {np.mean(list(probe_cost.values())):.3f}")
    feat = Featurizer({k: t.question for k, t in tasks.items()},
                      {k: t.category for k, t in tasks.items()},
                      groups=args.features, probe=probe, model_sizes=params.values())
    cats = {k: t.category for k, t in tasks.items()}
    res = evaluate(piv, harnesses, params, feat, cats, args.lambdas, args.joint, args.folds,
                   C=args.C, extra_cost=probe_cost)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    print(f"\n=== Politika karşılaştırması ({'model+harness' if args.joint else 'harness'}) ===")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n=== Pareto sınırı (maliyet artarken doğruluk) ===")
    print(pareto(res).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
