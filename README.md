# Harness Router

> **Bu deneysel bir çalışmadır.** Küçük yerel modeller ve az sayıda soruyla yapıldı.
> Sayılar bu kurulum için geçerlidir; başka modellere veya görevlere genellenemez.

Soru: aynı model farklı harness'larla (soruyu modele sorma ve cevabı alma biçimi) ne kadar farklı
sonuç verir? Bir router, soruya bakıp en iyi (model, harness) çiftini seçebilir mi?

## Sonuç

1. **Harness önemli.** 1.5B model matematikte direkt cevapla %12, adım adım düşününce %63 doğru yapıyor.
2. **En iyi harness soru türüne ve modele göre değişiyor.** Matematikte `cot` ve `self_consistency`,
   araç sorularında `react` öne çıkıyor. 7B'nin kod sorularında ise farklar güven aralıklarının içinde kalıyor.
3. **Öğrenen router'ın ek faydası gösterilemedi.** Basit bir kural aynı sonucu veriyor:
   7B modelde matematik için `cot`, kod için `direct`.
4. **Bu kuralın kazancı maliyette.** Her soruda 7B + `cot` kullanmaya göre %36,5 daha ucuz.
   Doğruluk farkı +1 puan, %95 aralık [−3, +5]; yani daha doğru olduğu söylenemez.

Küçük modeli geliştirme denemeleri ayrı bir belgede: [experiments/README.md](experiments/README.md).

## Ölçümler

Modeller: qwen2.5 0.5b, 1.5b, 3b, 7b (Ollama, yerel). Değerler doğruluk yüzdesi, parantez içi
%95 Wilson güven aralığı, kalın olan satırın en yükseği.

### Büyük ölçüm: tür başına 100 soru

| Soru türü | Model | direct | cot | constrained | react | plan_execute | self_consistency |
|---|---|---|---|---|---|---|---|
| math | 1.5b | 12 (7–20) | **63** (53–72) | 33 (25–43) | 40 (31–50) | 21 (14–30) | 58 (48–67) |
| math | 7b | 41 (32–51) | **91** (84–95) | 58 (48–67) | 78 (69–85) | 76 (67–83) | 90 (83–94) |
| code | 1.5b | 36 (27–46) | 39 (30–49) | 34 (25–44) | 22 (15–31) | 35 (26–45) | **43** (34–53) |
| code | 7b | **58** (48–67) | 56 (46–65) | 55 (45–64) | 55 (45–64) | 52 (42–62) | 46 (37–56) |

### Küçük ölçüm: tür başına 25 soru

Aralıklar geniş, yalnızca fikir verir. Buradaki matematik ve kod soruları büyük ölçümün ilk 25
sorusudur, yani iki tablo birbirinden bağımsız değildir. Araç sorularının cevabı yalnızca `lookup`
ile bulunabilir; araç kullanmayan dört harness bu yüzden tasarım gereği 0 alır.

| Soru türü | Model | direct | cot | constrained | react | plan_execute | self_consistency |
|---|---|---|---|---|---|---|---|
| math | 0.5b | 16 (6–35) | 48 (30–67) | 36 (20–55) | 12 (4–30) | 24 (11–43) | **60** (41–77) |
| math | 1.5b | 20 (9–39) | **72** (52–86) | 24 (11–43) | 48 (30–67) | 28 (14–48) | 64 (45–80) |
| math | 3b | 20 (9–39) | 84 (65–94) | 72 (52–86) | 56 (37–73) | 72 (52–86) | **88** (70–96) |
| math | 7b | 72 (52–86) | **92** (75–98) | 64 (45–80) | 80 (61–91) | 80 (61–91) | **92** (75–98) |
| code | 0.5b | 28 (14–48) | 24 (11–43) | 0 (0–13) | 4 (1–20) | **32** (17–52) | 24 (11–43) |
| code | 1.5b | 40 (23–59) | 44 (27–63) | 40 (23–59) | 24 (11–43) | 36 (20–55) | **52** (33–70) |
| code | 3b | **44** (27–63) | 20 (9–39) | 40 (23–59) | **44** (27–63) | 32 (17–52) | 28 (14–48) |
| code | 7b | 68 (48–83) | **72** (52–86) | 68 (48–83) | 64 (45–80) | 52 (33–70) | 40 (23–59) |
| tool | 0.5b | 0 (0–13) | 0 (0–13) | 0 (0–13) | 0 (0–13) | 0 (0–13) | 0 (0–13) |
| tool | 1.5b | 0 (0–13) | 0 (0–13) | 0 (0–13) | **40** (23–59) | 16 (6–35) | 0 (0–13) |
| tool | 3b | 0 (0–13) | 0 (0–13) | 0 (0–13) | **88** (70–96) | 32 (17–52) | 0 (0–13) |
| tool | 7b | 0 (0–13) | 0 (0–13) | 0 (0–13) | **84** (65–94) | 80 (61–91) | 0 (0–13) |

### Router karşılaştırması

Büyük ölçüm, matematik + kod, 160 eğitim sorusu, 5 kez tekrarlı 5 katlı çapraz doğrulama.
Maliyet birimi: `params_b × (prompt + 3×completion) / 1000`; para veya süre değildir.

**Model ve harness birlikte seçilince**

| Politika | Doğruluk % | Maliyet |
|---|---|---|
| kahin (ulaşılamaz üst sınır) | 83,5 | 1,65 |
| basit kural: matematik `cot`, kod `direct`, hep 7B | 74,5 | 3,38 |
| router λ=0,05 (maliyet cezalı) | 74,5 | 3,38 |
| router | 74,1 | 4,59 |
| hep 7B + `cot` | 73,5 | 5,32 |
| tablo kuralı | 72,9 | 4,07 |

Basit kural, sonuçlara bakıldıktan sonra yazıldı. Yine de λ=0,05 router'ı test sorularını görmeden aynı
seçime vardı ve aynı sonucu verdi.

**Model sabitken yalnızca harness seçilince** (1.5B ve 7B ortalaması)

| Politika | Doğruluk % | Maliyet |
|---|---|---|
| kahin (ulaşılamaz üst sınır) | 73,8 | 1,91 |
| tablo kuralı | 63,0 | 2,74 |
| hep `cot` | 62,3 | 3,04 |
| router λ=0,05 (maliyet cezalı) | 62,0 | 2,04 |
| router | 60,8 | 2,88 |

"Tablo kuralı", eğitim sorularında o model ve soru türü için en iyi çıkan seçeneği kullanır.

## Sayılar nasıl doğrulandı

| Denetim | Komut | Sonuç |
|---|---|---|
| Matris eksiksiz mi, maliyetler formüle uyuyor mu, README ham veriyle aynı mı | `python -X utf8 tests/test_results.py` | hepsi geçti |
| Kayıtlı 4200 cevabın yeniden puanlanması | `python -X utf8 tests/regrade.py` | 0 fark |
| Router sonuçlarının baştan hesaplanması | `python -X utf8 -m harness_router.learning_curve [--joint]` | kayıtlı çıktıyla aynı |
| 7B + `direct` + matematik hücresinin modelle yeniden koşulması | `python -X utf8 tests/rerun_cell.py` | 100/100 aynı cevap |

Modelle yeniden koşulan tek hücre sonuncusudur; diğer hücreler yalnızca kayıtlı cevaplardan doğrulandı.

## Sınırlar

- **25 soru yanıltabiliyor.** 7B + `direct` matematikte ilk 25 soruda %72, sonraki 75 soruda %31 yaptı.
  Hücreyi yeniden koşunca aynı sonuç çıktı: hata değil, soru örneklemi. Araç soruları için yalnızca bu
  boyutta ölçüm var.
- **`direct` 128 token ile sınırlı.** 7B matematikte 100 cevabın 17'si bu sınıra takıldı ve yalnızca 2'si
  doğru çıktı; sınır daha yüksek olsaydı `direct` biraz daha iyi görünebilirdi.
- Tek model ailesi (qwen2.5) ve üç soru türü var. Araç soruları şablonla üretildi.
- GSM8K ve MBPP herkese açık; modeller eğitimde bu soruları görmüş olabilir.
- Güven aralıkları çoklu karşılaştırma için düzeltilmedi.
- Her hücre bir kez koşuldu.

## Çalıştırma

```powershell
pip install -r requirements.txt
ollama pull qwen2.5:0.5b; ollama pull qwen2.5:1.5b; ollama pull qwen2.5:3b; ollama pull qwen2.5:7b
```

Deneme sayfası (http://localhost:8765):

```powershell
python -X utf8 -m harness_router.playground
```

Ölçümü baştan yapmak (saatler sürer, kaldığı yerden devam eder):

```powershell
python -m harness_router.run_matrix --tasks data/tasks_small.jsonl --limit 25 --sc-k 3 --out results/yeni_small.jsonl
python -m harness_router.run_matrix --tasks data/tasks_large.jsonl --sc-k 3 --models qwen2.5:1.5b qwen2.5:7b --out results/yeni_large.jsonl
```

Kod soruları modelin yazdığı Python'u `python -I` alt sürecinde çalıştırır. **Bu bir sandbox değildir.**

Ollama Intel Arc iGPU'yu varsayılan olarak kullanmaz; `OLLAMA_IGPU_ENABLE=1` ayarlayıp Ollama'yı yeniden
başlatmak gerekir (7B'de yaklaşık 1,5 kat hız).

## Yapı

| Dosya | Görevi |
|---|---|
| `harness_router/harnesses.py` | 6 harness |
| `harness_router/llm.py` | Ollama, OpenAI uyumlu ve sahte istemci |
| `harness_router/tasks.py`, `tools.py` | Görev formatı, puanlama; `calculator` ve `lookup` |
| `harness_router/prepare_data.py`, `extend_tasks.py` | Görev setlerini hazırlama |
| `harness_router/run_matrix.py` | Model × harness × görev matrisi |
| `harness_router/analyze.py`, `report.py` | Özet tablolar; README tabloları |
| `harness_router/router.py`, `ablate.py`, `learning_curve.py` | Router, özellik denemeleri, veri miktarının etkisi |
| `harness_router/playground.py`, `playground.html` | Deneme sayfası |

## Veri kaynakları

Matematik: [GSM8K](https://github.com/openai/grade-school-math) test bölümü. Kod:
[MBPP](https://github.com/google-research/google-research/tree/master/mbpp) test bölümü. Bu soruların
hakları ve lisansları kaynaklarına aittir. Araç soruları bu projede üretildi.
