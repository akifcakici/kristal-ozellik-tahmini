# AFLOW: kristal başına yönlendirmenin geliştirme sınaması

Önceden kayıtlı seçicinin kör testi açılmadı. Aşağıdaki iki yeni yaklaşım, bileşim grupları ayrık geliştirme katlarında, aynı maskeli sorgu ve uzman çıktılarıyla sınandı. Önceki MP/JARVIS sonuçları bu çalışmada yalnız geliştirme kaynağıdır.

| Hedef | Yöntem | LLM-Prop | Sabit uzman | Eşit ortalama | Öğrenilmiş sabit karışım | Router |
|---|---|---:|---:|---:|---:|---:|
| volume MAE | Bağlama göre karışım | 97.31295 | 91.22009 | 85.75718 | 87.44101 | 89.41721 |
| band_gap MAE | Bağlama göre karışım | 1.20943 | 0.58332 | 0.72410 | 0.58003 | 0.63609 |
| volume MAE | Seçici düzeltme | 97.31295 | 91.25411 | 85.75718 | 88.74383 | 88.29393 |
| band_gap MAE | Seçici düzeltme | 1.20943 | 0.58332 | 0.72410 | 0.59410 | 0.60601 |

En iyi uzmanın gerçek etikete bakılarak seçildiği oracle yalnız tanı içindir; sorgu başında kullanılabilecek bir model değildir.
- volume: Oracle MAE 58.71629; en iyi sabit uzman hybrid 90.57265. 105/120 kristalde başka bir uzman daha iyi.
- band_gap: Oracle MAE 0.23062; en iyi sabit uzman hybrid 0.58332. 71/120 kristalde başka bir uzman daha iyi.

Doğrudan sınıfı 10/120. Örnekleme hesabı: doğrudan sınıf oranı %5 kabul edilirse, en az 10 doğrudan örneği %95 olasılıkla bulmak için yaklaşık 311 kayıt/bölüm gerekir. Bu, AUC için güç hesabı değildir.

Geliştirme ön elemesini geçen adaylar: volume: yok, band_gap: yok, is_gap_direct: yok.
