"""İki Ollama sunucusunun hızını karşılaştırır (token/s ve GPU'ya yüklenen bellek).

    python bench_backend.py --ports 11434 11435 --model qwen2.5:1.5b
"""
import argparse
import time

import requests

PROMPT = ("A baker makes 24 muffins per tray and bakes 7 trays. She sells 150 muffins. "
          "How many are left? Think step by step.")


def wait_ready(base, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            requests.get(f"{base}/api/version", timeout=2)
            return True
        except requests.RequestException:
            time.sleep(1)
    return False


def bench(port, model, runs=3):
    base = f"http://127.0.0.1:{port}"
    if not wait_ready(base):
        return f"{port}: sunucu cevap vermiyor"
    # ilk çağrı modeli yükler; ölçüme katma
    requests.post(f"{base}/api/generate", json={"model": model, "prompt": "hi", "stream": False,
                                                "options": {"num_predict": 1}}, timeout=600)
    gen, pre = [], []
    for _ in range(runs):
        d = requests.post(f"{base}/api/generate", json={
            "model": model, "prompt": PROMPT, "stream": False,
            "options": {"num_predict": 200, "temperature": 0}}, timeout=600).json()
        gen.append(d["eval_count"] / (d["eval_duration"] / 1e9))
        pre.append(d.get("prompt_eval_count", 0) / max(d.get("prompt_eval_duration", 1) / 1e9, 1e-9))
    ps = requests.get(f"{base}/api/ps", timeout=5).json()["models"]
    vram = next((m.get("size_vram", 0) for m in ps if m["name"] == model), 0)
    return (f"{port}: üretim {sum(gen) / runs:6.1f} tok/s | prompt {sum(pre) / runs:7.1f} tok/s | "
            f"GPU'da {vram / 2**30:.2f} GiB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ports", nargs="+", type=int, default=[11434, 11435])
    ap.add_argument("--model", default="qwen2.5:1.5b")
    a = ap.parse_args()
    for p in a.ports:
        print(bench(p, a.model), flush=True)
