# Yeni 1.200 kristalin kilitli doğrulaması

Girdi taraması 28.702 adayda tamamlandı. Kohort 600 TRAIN-formülü görülmüş ve 600 görülmemiş kristal içerir. Modeller, karşılaştırmalar ve aday sırası önceki kayıtlarında korunur. Bu belge sonuç raporu değildir; sonuç ancak `results/real_research/fresh_gain_confirmation/score_commit.json` doğrulandığında tamamlanmış sayılır.

## Çalıştırma

`run_gain_confirmation_evaluate.ps1` aşamaları:

- `check`: girdi/model kayıtlarını ve yerel Ollama model kimliğini kontrol eder; çıkarım veya etiket isteği yapmaz.
- `predict`: puanlama kodunu ve çalışma ortamını kaydeder, ortak uzman paketini üretir, bütün karşılaştırmaların tahminlerini ve ağırlıklarını SHA-256 ile kilitler. Yeni etiket açmaz. Aynı bağlamdaki checkpoint'leri kullanır.
- `score`: tahmin kilidini doğrular; sonra etiket açma işaretini kaydedip resmî AFLOW kimlik/geometri/hedef kontrollerini yapar. Eksik hedef için satır çıkarmaz veya değiştirmez. Dondurulmuş tahminleri puanlayıp rapor ve commit üretir.
- `status`: kilitleri ve tamamlanma kaydını salt-okunur doğrular.

Model servisi kapalıysa `check` durur. Ollama başlatıldıktan sonra aynı komut tekrarlanabilir. Bağlantı arızaları puanlama sırasında en fazla beş kez, 60 saniye arayla yeniden denenir. Model, checksum veya veri bütünlüğü hataları otomatik geçilmez. Aynı anda tek işlem çalışır.

## Karşılaştırmalar ve yorum

Birincil aile, kayıtlı altı tekil uzman, karma kaynak ve AFLOW verisinde öğrenilmiş dört sabit karışım ve eşit ortalamadır. Bütün 11 kontrolde pozitif Bonferroni tek yönlü alt sınır ve Holm p < 0,05 gerekir. 10.000 bileşim-bootstrap ve 10.000 eşleştirilmiş küme rastgeleleştirmesi kullanılır. Diğer dondurulmuş dinamik aday ile geliştirme girdilerindeki ortalama seçici ağırlıklarından elde edilen sabit kontrol ikincildir; sonuçtan sonra birincil kazanan seçilmez.

Bu doğrulama yalnız band aralığını kapsar. Tahmin ağırlıkları kaydedilir ve uzman tahminlerinden aday çıktısını yeniden oluşturdukları doğrulanır. Tahmin değişimi sayısı tek başına başarı göstergesi değildir. Etiketlerden sonra model, eşik ve kohort değiştirilemez. Sonuç negatif veya belirsiz olduğunda aynı sonuç korunur.

Tamamlanmış çıktı: `results/real_research/fresh_gain_confirmation/report.md`. Girdi, model, tahmin, hedef ve puanlama kayıtları aynı çalışma dizininde ayrı tutulur; önceki 400 kristallik değerlendirme yeniden yazılmaz.
