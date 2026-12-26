"""Model havuzu. `params_b` router'a özellik olarak girer, maliyet modeli de ona dayanır."""

MODELS = {
    "qwen2.5:0.5b": {"params_b": 0.5},
    "qwen2.5:1.5b": {"params_b": 1.5},
    "qwen2.5:3b": {"params_b": 3.0},
    "qwen2.5:7b": {"params_b": 7.0},
}


def cost_units(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Basit maliyet modeli: token sayısı x parametre sayısı (milyar).
    Üretilen token'lar prompt token'larından ~3x pahalı sayılır.
    Gerçek ölçüm olarak latency de kaydediliyor; ikisini de raporla."""
    p = MODELS.get(model, {"params_b": 1.0})["params_b"]
    return p * (prompt_tokens + 3 * completion_tokens) / 1000.0
