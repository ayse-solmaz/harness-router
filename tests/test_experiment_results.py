"""experiments/README.md'deki sayıları ham kayıtlardan denetler:  python -X utf8 tests/test_experiment_results.py"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from experiments.code_repair.measure import report, rows  # noqa: E402
from harness_router.report import paired_diff  # noqa: E402

EVO = ROOT / "experiments/harness_evolution/results"


def _load(name):
    return {r["task_id"]: r for r in map(json.loads, (EVO / f"{name}.jsonl").read_text(encoding="utf-8").splitlines())}


def _diff(a, b):
    x, y = (np.array([float(d[t]["correct"]) for t in sorted(a)]) for d in (a, b))
    return int(x.sum()), int(y.sum()), [round(100 * z) for z in paired_diff(y, x)]


def test_code_repair():
    r = report("qwen2.5:1.5b")
    assert r["n"] == 100 and (r["direct"][0], r["resample"][0], r["repair"][0]) == (35, 46, 36)
    assert r["resample-direct"] == (11.0, 5.0, 17.0) and r["repair-direct"] == (1.0, 0.0, 3.0)
    assert r["repair-resample"] == (-10.0, -17.0, -4.0) and round(r["resample_calls"], 1) == 2.4
    passed = [x for x in rows("qwen2.5:1.5b") if x["method"] == "resample" and x["passed_at"]]
    assert len(passed) == 63 and sum(not x["correct"] for x in passed) == 17


def test_harness_evolution():
    assert _diff(_load("run_00"), _load("run_01"))[:2] == (35, 41)          # 60 soruda %58 -> %68
    assert _diff(_load("heldout_base"), _load("heldout_evolved")) == (62, 62, [0, -5, 5])
    assert _diff(_load("ood_base"), _load("ood_evolved")) == (23, 26, [6, -2, 16])
    led = [json.loads(x) for x in (EVO / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(led) == 8 and [e["field"] for e in led if e["verdict"] == "accept"] == ["check_answer"]
    warned = [r for r in _load("heldout_evolved").values() if any("does not appear" in x["in"] for x in r["trace"])]
    assert len(warned) == 41 and sum(r["signals"]["calculator"] > 0 for r in warned) == 8


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
