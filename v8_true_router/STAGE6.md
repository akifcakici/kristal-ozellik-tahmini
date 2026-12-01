# Aşama 6 — kilitli tahminlerin puanlanması

`run_v8_stage6.ps1` yalnız puanlama yapar. Ollama gerekmez. Qwen, yoğun
vektör, komşu araması ve hiçbir eğitim tekrarlanmaz. Gerçek bootstrap ve
permutation hesapları nedeniyle birkaç dakika veya donanıma göre daha uzun
sürebilir; her istatistik karşılaştırması anında ayrı checkpoint'e yazılır.

1. Son tahmin kilidi ve bütün artifact hashleri doğrulanır.
2. Matematik yardımcılarının geçmiş hashleri ve hızlı AUC/medyan eşdeğerlik
   kontrolleri doğrulanır. Bunlar kullanıcı scriptinin içinde çalışır.
3. Puanlama protokolü, kontrast listesi ve etiket hashleri değerler açılmadan
   kaydedilir. Ardından etiket erişim kaydı yazılır ve gerçek değerler okunur.
4. Sabit 2.599 satır korunur; missing hedef/prediction hata verir. Satır silme,
   imputation, testten uzman seçimi, politika güncellemesi veya yeniden fit yok.
5. Altı uzman, en iyi sabit uzman, eşit birleşim, tanısal hard router, fiilen
   seçilen politika ve arşivlenmiş V7 aynı kohortta ayrı raporlanır.

Hacim/band-gap: MAE, RMSE, MedAE, R². Sınıflama: ROC-AUC, Brier, log-loss.
2000 bileşim-grubu bootstrap tekrarı ile metrik/fark CI95; grup ortalamalı
mutlak/Brier hata farklarında iki taraflı Wilcoxon ve paired-t; AUC için
eşleştirilmiş grup-swap permutation testi. Bütün benzersiz kontrast/testler
tek Holm ailesinde düzeltilir. Aynı tahmin vektörlerinin isim aliasları tek
hipotezdir; birebir eşit tahminler üstünlük testi sayılmaz. Küçük p-değeri
kötüleşme yönünde de olabilir. CI95 noktasaldır, eşzamanlı güven aralığı değil.

Çıktı: `artifacts/evaluation_scores/evaluation.json`, `RESULTS.md`,
`results.tex`, `all_methods.csv`, `score_commit.json`. Eski V7 raporu veya
sonuçları değiştirilmez. Sonuçlar görülmeden başarı sözü verilmez.

Bu karşılaştırma retrospektiftir. Sınıflamada fiili politika sabit birleşim,
band-gap'te LLM-Prop'tur; bu hedeflerde uzman seçicinin aktif başarısı diye
anlatılmaz. Hacimde gerçek seçici ile sabit stratejilerin farkı ayrıca ölçülür.
Testte en iyi çıkan uzman otomatik yeni politika yapılmaz.

Bu teslimde script veya test asistan tarafından çalıştırılmadı.
