# Küçük modelin doğruluğunu harness ile artırma denemeleri

> **Deneysel çalışma.** Tek model (`qwen2.5:1.5b`), az sayıda soru, her koşu bir kez.
> Modelin ağırlıkları değişmez; yalnızca çevresindeki kod değişir.

| Deney | Başta | Sonra | Fark (%95 aralık) | Sonuç |
|---|---|---|---|---|
| Kod: test geçene kadar yeniden sor | 35 | 46 | +11 [+5, +17] | **işe yaradı** |
| Kod: hatayı gösterip düzelttir | 35 | 36 | +1 [0, +3] | kazanç yok denecek kadar az |
| Araç: kendini geliştiren harness | 62 | 62 | 0 [−5, +5] | kazanç yok |

Doğruluk yüzde olarak, her satır daha önce kullanılmamış 100 soruda.

## 1. Kod: yaz, test et, yeniden dene (`code_repair/`)

Model kodu yazar, kod **soruda görünen** testle çalıştırılır, geçmezse en çok 4 denemeye kadar sürer.
Doğruluk, modele gösterilmeyen testlerle ölçülür. İki yol karşılaştırıldı:

- **Yeniden sormak** 35'ten 46'ya çıkardı. Soru başına ortalama 2,4 model çağrısı gerekti.
- **Hatayı göstermek** yeniden sormaktan 10 puan geride kaldı [−17, −4]. Bakılan 15 soruda 45 düzeltmenin
  39'u önceki bir cevabın aynısıydı: 1.5B model kendi hatalı kodunu görünce onu kopyalıyor. Bu, tek bir
  geri bildirim metniyle ölçüldü; başka metinler veya daha büyük modeller farklı davranabilir.
- Görünen testi geçen kod her zaman doğru değil: yeniden sormada 63 cevap testi geçti, 17'si gizli
  testlerden kaldı.

## 2. Araç: kendini geliştiren harness (`harness_evolution/`)

[SearchEvo](https://arxiv.org/abs/2612.15230) fikrinin küçük hali. `qwen3:8b` hatalara bakar, ReAct'in 8
ayarından **birini** değiştirmeyi önerir; 60 alıştırma sorusunda belirgin kazanç varsa değişiklik kalır.
Ayarları insan belirledi, öneren model kod yazmaz.

- 8 öneriden 1'i kabul edildi: araç sonuçlarında geçmeyen sayıyı modele geri göndermek.
- Alıştırmada 58'den 68'e çıktı, **gizli 100 soruda 62'den 62'ye**. Kazanç alıştırma sorularına özgüymüş.
- Hiç görülmemiş soru tiplerinde (50 soru) 46'dan 52'ye, +6 [−2, +16]; şans olabilir.
- Uyarı metni ne yapılacağını söylemiyor: uyarı alan 41 sorunun 8'inde model hesap makinesi kullandı.

Gizli sorular artık görüldü; yeni bir yöntem yeni sorularla ölçülmelidir.

## Çalıştırma

```powershell
python -X utf8 tests/test_code_repair.py
python -X utf8 tests/test_evolve.py
python -X utf8 tests/test_experiment_results.py
python -X utf8 -m experiments.code_repair.measure run --model qwen2.5:1.5b
python -X utf8 -m experiments.harness_evolution.evolve loop
python -X utf8 -m experiments.harness_evolution.evolve final
```

Koşular kaldığı yerden devam eder. Yeniden ölçmek için önce ilgili `results/` klasörünü taşı.

`code_repair` modelin yazdığı kodu çalıştırır. Dosya, ağ ve süreç erişimi isteyen kod deneme sırasında
çalıştırılmaz; son puanlamada bu süzgeç yoktur. **Bu bir sandbox değildir.**
