"""Matris sonuçlarını özetler: model x harness doğruluk, token ve süre tabloları.

    python -m harness_router.analyze --results results/matrix.jsonl
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/matrix.jsonl")
    ap.add_argument("--csv-dir", default="results")
    args = ap.parse_args()

    df = pd.read_json(args.results, lines=True)
    df["correct"] = df["correct"].astype(float)
    model_order = df.drop_duplicates("model").sort_values("params_b")["model"].tolist()
    pd.set_option("display.width", 200)

    def pivot(values, by=None, fmt="{:.2f}"):
        idx = ["model"] + ([by] if by else [])
        t = df.pivot_table(index=idx, columns="harness", values=values, aggfunc="mean")
        t = t.reindex(model_order, level=0) if by else t.reindex(model_order)
        return t, t.map(fmt.format)

    out = Path(args.csv_dir)
    out.mkdir(parents=True, exist_ok=True)
    for title, values, by, fmt in [
        ("DOĞRULUK (model x harness)", "correct", None, "{:.2f}"),
        ("DOĞRULUK (model x kategori x harness)", "correct", "category", "{:.2f}"),
        ("ORT. TOPLAM TOKEN", "total_tokens", None, "{:.0f}"),
        ("ORT. SÜRE (s)", "latency_s", None, "{:.1f}"),
        ("ORT. MALİYET (params_b x token birimi)", "cost", None, "{:.2f}"),
    ]:
        raw, shown = pivot(values, by, fmt)
        print(f"\n=== {title} ===")
        print(shown.to_string())
        raw.to_csv(out / f"pivot_{values}{'_' + by if by else ''}.csv")

    # her model için en iyi harness ve "kaybettiren" harness
    acc = df.pivot_table(index="model", columns="harness", values="correct", aggfunc="mean")
    acc = acc.reindex(model_order)
    print("\n=== Her model için en iyi / en kötü harness ===")
    for m, row in acc.iterrows():
        print(f"{m:14s} en iyi: {row.idxmax():16s} ({row.max():.2f})   "
              f"en kötü: {row.idxmin():16s} ({row.min():.2f})")

    errs = df[df["error"].notna()]
    if len(errs):
        print(f"\n{len(errs)} hücrede hata var (çoğu JSON/format bozulması):")
        print(errs.groupby(["model", "harness"]).size().to_string())


if __name__ == "__main__":
    main()
