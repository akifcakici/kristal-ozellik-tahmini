# Cuma Danışman Sunumu — Fizik-Bilgili V4 Router

Rapor oluşturma (UTC): 2026-10-28T05:15:57.648331+00:00

## 1. Çalışmanın sorusu ve sonuçların statüsü

Amaç; LLM-Prop hacim tahminini atom başına hacim, yarıçap tabanlı paketlenme göstergeleri ve ölçeklenmiş eğitim-komşusu bilgisiyle iyileştirirken, ek fizik bilgisi ile RAG-router katkısını ayrı bir No-RAG kontrolüyle karşılaştırmaktır.

**Mevcut 2.000 kristal keşifsel değerlendirmedir.** Standard, Composition-OOD ve Structural-stress sonuçları V4 mimarisi tasarlanırken daha önce görülmüştür. Kontrol baseline’ının sonradan eklenmesi bu geçmişi ortadan kaldırmaz. Yeni lockbox sonuçları ancak aşağıdaki kullanım-geçmişi ve kilit kayıtlarının izin verdiği kapsamda bağımsız doğrulama olarak yorumlanır.

Tarihsel RouterRapor örneklemiyle aynı kimlikler ve protokol yeniden elde edilmediği için yeni yüzdeler tarihsel %6,87 sonucunun birebir tekrarı olarak sunulmaz.

## 2. Modeller ve adil fizik kontrolü

- **LLM-Prop:** değiştirilmemiş gerçek temel tahminler.
- **V3:** önceki donmuş router; mevcut kümelerdeki kayıtlı tahminler korunur.
- **No-RAG fizik kontrolü (`llmprop_physics_control`):** LLM-Prop temel tahmini ve girdiden elde edilen CIF/atom, bileşim, yarıçap ve simetri öznitelikleri. Eğitim-komşusu araması, komşu etiketleri, RAG skorları, HyDE hipotezleri veya Qwen kararları bu kontrolün girdisi değildir. Ayrıntılı kullanılan öznitelikler ve seçim yolu aşağıdaki kontrol politikası kaydındadır.
- **V4:** donmuş V3 ve fizik-bilgili log-hacim uzmanının rejime göre birleşimi. Sorgu atom sayısını ve eğitimdeki atom başına hacim/radius-küp bilgisini kullanır. Test hücresinin gerçek hacmi, kafes determinantı veya gerçek hedef hatası yönlendirme özniteliği olarak kullanılmaz.

Kontrol ve V4 parametre seçimi yalnızca validation/guard geliştirme verilerine dayanır. Guard bağımsız test olarak sayılmaz. Kontrolün V4’ten daha iyi veya farksız çıkması da nihai sonuçtur; başarıyı garanti eden bir seçim uygulanmaz.

## 3. Hacim sonuçları

| Küme | N | Model | MAE (Å³) | RMSE (Å³) | R² | MedAE (Å³) | MAE CI95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Standard | 1000 | LLM-Prop | 61.9826 | 164.9771 | 0.8452 | 25.9522 | [52.66, 74.09] |
| Standard | 1000 | V3 | 53.3395 | 161.4518 | 0.8518 | 18.0380 | [44.18, 65.44] |
| Standard | 1000 | No-RAG fizik kontrolü | 59.5179 | 168.6347 | 0.8383 | 22.8460 | [50.02, 71.44] |
| Standard | 1000 | V4 | 49.5891 | 147.1960 | 0.8768 | 17.9259 | [41.16, 60.84] |
| Composition-OOD | 500 | LLM-Prop | 216.0204 | 472.5227 | 0.7143 | 40.2607 | [178.57, 255.79] |
| Composition-OOD | 500 | V3 | 217.0604 | 484.4767 | 0.6996 | 33.3603 | [178.06, 257.99] |
| Composition-OOD | 500 | No-RAG fizik kontrolü | 224.4946 | 491.1435 | 0.6913 | 39.8607 | [185.11, 265.83] |
| Composition-OOD | 500 | V4 | 195.1632 | 436.6435 | 0.7560 | 30.6289 | [160.55, 231.91] |
| Structural stress | 500 | LLM-Prop | 238.7362 | 485.3732 | 0.6802 | 59.4463 | [200.05, 278.00] |
| Structural stress | 500 | V3 | 238.6887 | 496.5373 | 0.6654 | 44.3982 | [199.18, 279.20] |
| Structural stress | 500 | No-RAG fizik kontrolü | 247.6282 | 503.2464 | 0.6563 | 53.5867 | [207.54, 288.24] |
| Structural stress | 500 | V4 | 212.8316 | 447.7722 | 0.7279 | 39.6286 | [176.84, 249.78] |

Düşük MAE/RMSE/MedAE, yüksek R² daha iyidir. Bütün modeller aynı kümenin aynı etiketli satırlarında karşılaştırılmalıdır; eksik tahminler daha kolay satırları seçerek dışlanamaz. Tamamlanmış örneklem ve etiket sayıları değerlendirme JSON’unda kayıtlıdır.

### Tüm hacim metriklerinin güven aralıkları

| Küme | Model | Metrik | Nokta tahmini | CI95 |
| --- | --- | --- | --- | --- |
| Standard | LLM-Prop | MAE | 61.9826 | [52.6609, 74.0879] |
| Standard | LLM-Prop | RMSE | 164.9771 | [96.2828, 230.7140] |
| Standard | LLM-Prop | R2 | 0.8452 | [0.7945, 0.9204] |
| Standard | LLM-Prop | MedAE | 25.9522 | [23.4873, 28.8454] |
| Standard | V3 | MAE | 53.3395 | [44.1750, 65.4393] |
| Standard | V3 | RMSE | 161.4518 | [88.9509, 229.0489] |
| Standard | V3 | R2 | 0.8518 | [0.7991, 0.9318] |
| Standard | V3 | MedAE | 18.0380 | [15.8444, 20.1854] |
| Standard | No-RAG fizik kontrolü | MAE | 59.5179 | [50.0179, 71.4392] |
| Standard | No-RAG fizik kontrolü | RMSE | 168.6347 | [93.9968, 238.0797] |
| Standard | No-RAG fizik kontrolü | R2 | 0.8383 | [0.7840, 0.9241] |
| Standard | No-RAG fizik kontrolü | MedAE | 22.8460 | [20.5213, 26.1544] |
| Standard | V4 | MAE | 49.5891 | [41.1565, 60.8392] |
| Standard | V4 | RMSE | 147.1960 | [81.2483, 208.4547] |
| Standard | V4 | R2 | 0.8768 | [0.8301, 0.9432] |
| Standard | V4 | MedAE | 17.9259 | [15.6156, 20.1704] |
| Composition-OOD | LLM-Prop | MAE | 216.0204 | [178.5704, 255.7887] |
| Composition-OOD | LLM-Prop | RMSE | 472.5227 | [407.4043, 535.8892] |
| Composition-OOD | LLM-Prop | R2 | 0.7143 | [0.6776, 0.7504] |
| Composition-OOD | LLM-Prop | MedAE | 40.2607 | [36.6518, 45.6856] |
| Composition-OOD | V3 | MAE | 217.0604 | [178.0583, 257.9943] |
| Composition-OOD | V3 | RMSE | 484.4767 | [417.9375, 549.8303] |
| Composition-OOD | V3 | R2 | 0.6996 | [0.6621, 0.7372] |
| Composition-OOD | V3 | MedAE | 33.3603 | [28.6571, 40.6101] |
| Composition-OOD | No-RAG fizik kontrolü | MAE | 224.4946 | [185.1060, 265.8318] |
| Composition-OOD | No-RAG fizik kontrolü | RMSE | 491.1435 | [423.3301, 555.6132] |
| Composition-OOD | No-RAG fizik kontrolü | R2 | 0.6913 | [0.6540, 0.7290] |
| Composition-OOD | No-RAG fizik kontrolü | MedAE | 39.8607 | [33.5063, 46.7523] |
| Composition-OOD | V4 | MAE | 195.1632 | [160.5511, 231.9067] |
| Composition-OOD | V4 | RMSE | 436.6435 | [375.3811, 494.8506] |
| Composition-OOD | V4 | R2 | 0.7560 | [0.7233, 0.7886] |
| Composition-OOD | V4 | MedAE | 30.6289 | [26.9554, 37.2808] |
| Structural stress | LLM-Prop | MAE | 238.7362 | [200.0526, 277.9988] |
| Structural stress | LLM-Prop | RMSE | 485.3732 | [423.6449, 543.8710] |
| Structural stress | LLM-Prop | R2 | 0.6802 | [0.6358, 0.7265] |
| Structural stress | LLM-Prop | MedAE | 59.4463 | [48.0190, 72.6223] |
| Structural stress | V3 | MAE | 238.6887 | [199.1767, 279.1953] |
| Structural stress | V3 | RMSE | 496.5373 | [432.2082, 556.9532] |
| Structural stress | V3 | R2 | 0.6654 | [0.6191, 0.7130] |
| Structural stress | V3 | MedAE | 44.3982 | [35.1618, 63.5577] |
| Structural stress | No-RAG fizik kontrolü | MAE | 247.6282 | [207.5439, 288.2386] |
| Structural stress | No-RAG fizik kontrolü | RMSE | 503.2464 | [438.6312, 563.5564] |
| Structural stress | No-RAG fizik kontrolü | R2 | 0.6563 | [0.6105, 0.7040] |
| Structural stress | No-RAG fizik kontrolü | MedAE | 53.5867 | [44.5570, 62.3826] |
| Structural stress | V4 | MAE | 212.8316 | [176.8401, 249.7754] |
| Structural stress | V4 | RMSE | 447.7722 | [389.4292, 501.9809] |
| Structural stress | V4 | R2 | 0.7279 | [0.6870, 0.7684] |
| Structural stress | V4 | MedAE | 39.6286 | [32.4817, 56.3427] |

## 4. Ablation ve eşleştirilmiş karşılaştırmalar

| Küme | Model / ablation | Hacim MAE (Å³) | LLM-Prop’a göre kazanım % |
| --- | --- | --- | --- |
| Standard | LLM-Prop | 61.9826 | 0.00 |
| Standard | V3 | 53.3395 | 13.94 |
| Standard | No-RAG fizik kontrolü | 59.5179 | 3.98 |
| Standard | V4 | 49.5891 | 20.00 |
| Composition-OOD | LLM-Prop | 216.0204 | 0.00 |
| Composition-OOD | V3 | 217.0604 | -0.48 |
| Composition-OOD | No-RAG fizik kontrolü | 224.4946 | -3.92 |
| Composition-OOD | V4 | 195.1632 | 9.66 |
| Structural stress | LLM-Prop | 238.7362 | 0.00 |
| Structural stress | V3 | 238.6887 | 0.02 |
| Structural stress | No-RAG fizik kontrolü | 247.6282 | -3.72 |
| Structural stress | V4 | 212.8316 | 10.85 |

| Küme | Karşılaştırma | Kazanım % | Kazanım CI95 (%) | MAE azalışı CI95 (Å³) | Wilcoxon p (Holm) | Eşleştirilmiş t p (Holm) | Bileşim grubu | Holm aile N |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Standard | V4 vs LLM-Prop | 20.00 | [16.99, 23.21] | [10.68, 14.15] | 1.03e-46 | 2.02e-35 | 872 | 24 |
| Standard | V4 vs V3 | 7.03 | [5.16, 8.96] | [2.51, 5.19] | 1.95e-09 | 9.36e-07 | 872 | 24 |
| Standard | No-RAG fizik kontrolü vs LLM-Prop | 3.98 | [1.60, 6.56] | [0.97, 3.95] | 1.43e-10 | 0.00495 | 872 | 24 |
| Standard | V4 vs No-RAG fizik kontrolü | 16.68 | [13.55, 19.86] | [8.00, 11.91] | 1.25e-37 | 2.42e-19 | 872 | 24 |
| Composition-OOD | V4 vs LLM-Prop | 9.66 | [8.58, 10.88] | [17.47, 24.74] | 7e-33 | 3.68e-24 | 451 | 24 |
| Composition-OOD | V4 vs V3 | 10.09 | [8.95, 11.22] | [17.32, 26.85] | 2.65e-20 | 5.32e-18 | 451 | 24 |
| Composition-OOD | No-RAG fizik kontrolü vs LLM-Prop | -3.92 | [-5.15, -2.73] | [-11.44, -5.57] | 0.0182 | 1.03e-08 | 451 | 24 |
| Composition-OOD | V4 vs No-RAG fizik kontrolü | 13.07 | [11.74, 14.52] | [24.14, 34.69] | 3.41e-35 | 6.16e-24 | 451 | 24 |
| Structural stress | V4 vs LLM-Prop | 10.85 | [9.48, 12.48] | [21.83, 30.23] | 2.38e-32 | 7.89e-28 | 445 | 24 |
| Structural stress | V4 vs V3 | 10.83 | [9.55, 12.18] | [20.98, 30.86] | 8.37e-22 | 5.48e-22 | 445 | 24 |
| Structural stress | No-RAG fizik kontrolü vs LLM-Prop | -3.72 | [-5.23, -2.26] | [-12.51, -5.12] | 0.0144 | 2.3e-06 | 445 | 24 |
| Structural stress | V4 vs No-RAG fizik kontrolü | 14.05 | [12.49, 15.86] | [29.11, 40.44] | 1.68e-36 | 8.06e-28 | 445 | 24 |

Pozitif kazanım/MAE azalışı V4 veya karşılaştırmadaki aday model lehinedir. Bootstrap, aynı indirgenmiş bileşime ait kristalleri birlikte yeniden örnekler. CI95 aralıkları noktasal yüzdebirlik bootstrap aralıklarıdır; eşzamanlı veya Holm-düzeltilmiş güven aralığı değildir. Holm ailesi ve karşılaştırmalar ilgili protokol/istatistik kaydında verilmiştir.

Bu raporun genişletilmiş tablosunda önceki ve yeni karşılaştırmalar birlikte **24 testlik tek Holm ailesi** içinde düzeltilmiştir. Korunan orijinal V4 dosyasındaki 12 testlik aile ayrı bir geçmiş sonuç kaydıdır; eski p-değerleri genişletilmiş ailenin p-değeri gibi sunulmaz.

Birincil Wilcoxon ve eşleştirilmiş t testleri bileşim-grubu ortalama **mutlak hata farkını** değerlendirir. Bu p-değerleri RMSE, R², MedAE veya ROC-AUC için ayrı anlamlılık testleri değildir. Wilcoxon bağımsız grup farkları ve simetri varsayımına dayanır. Çok küçük p-değerleri veri geçmişinden doğan mimari uyarlamayı düzeltmez.

### No-RAG kontrolünün söylediği

- **Standard:** V4, No-RAG fizik kontrolünden daha düşük MAE gösteriyor; farkın %95 CI alt sınırı pozitif ve Holm-Wilcoxon/eşleştirilmiş t p<0.05. Bu örneklemde ek tahmin katkısını destekler; tek başına belirli bir RAG kanalının nedensel kanıtı değildir.
- **Composition-OOD:** V4, No-RAG fizik kontrolünden daha düşük MAE gösteriyor; farkın %95 CI alt sınırı pozitif ve Holm-Wilcoxon/eşleştirilmiş t p<0.05. Bu örneklemde ek tahmin katkısını destekler; tek başına belirli bir RAG kanalının nedensel kanıtı değildir.
- **Structural stress:** V4, No-RAG fizik kontrolünden daha düşük MAE gösteriyor; farkın %95 CI alt sınırı pozitif ve Holm-Wilcoxon/eşleştirilmiş t p<0.05. Bu örneklemde ek tahmin katkısını destekler; tek başına belirli bir RAG kanalının nedensel kanıtı değildir.

Bu ablation ek CIF/atom bilgisinin tek başına yeterli olup olmadığını sınar. RAG, Qwen, HyDE ve simetri kanallarının her birinin bağımsız nedensel etkisini tek bir kontrolle kanıtlamaz; bunun için eşleştirilmiş girdi ve kanal ablationları gerekir.

## 5. Tamamlanmış Bağımsız Dış Kaynak Doğrulaması — JARVIS Kota Protokolü

**600 kristallik hedef tamamlandı: 200 + 200 + 200.**

| Küme | Hedef N | Gerçek N | Durum |
| --- | --- | --- | --- |
| Standard | 200 | 200 | Kota tamamlandı |
| Composition-OOD | 200 | 200 | Kota tamamlandı |
| Structural stress | 200 | 200 | Kota tamamlandı |

Donmuş dört modelin sonuçları aşağıdadır. Eski 2.000 kristalin keşifsel statüsü değişmez; eski rapor eklerindeki bağımsız doğrulama alanları o eski aşamanın kayıtlarıdır.

| Küme | N | Model | MAE (Å³) | RMSE (Å³) | R² | MedAE (Å³) |
| --- | --- | --- | --- | --- | --- | --- |
| Standard | 200 | LLM-Prop | 66.71182 | 145.27009 | 0.35620 | 29.98363 |
| Standard | 200 | No-RAG fizik kontrolü | 65.57206 | 142.93099 | 0.37676 | 30.48848 |
| Standard | 200 | V3 | 64.42782 | 143.41959 | 0.37250 | 29.40229 |
| Standard | 200 | V4 | 58.74336 | 138.30795 | 0.41643 | 28.50643 |
| Composition-OOD | 200 | LLM-Prop | 38.74341 | 90.50570 | -0.45502 | 14.78015 |
| Composition-OOD | 200 | No-RAG fizik kontrolü | 38.85715 | 91.16567 | -0.47632 | 14.30031 |
| Composition-OOD | 200 | V3 | 38.30723 | 88.05139 | -0.37717 | 15.65587 |
| Composition-OOD | 200 | V4 | 35.13692 | 77.71330 | -0.07277 | 15.37453 |
| Structural stress | 200 | LLM-Prop | 331.95148 | 423.68586 | -3.35891 | 262.40976 |
| Structural stress | 200 | No-RAG fizik kontrolü | 328.81420 | 423.93474 | -3.36403 | 263.33394 |
| Structural stress | 200 | V3 | 313.80182 | 405.31757 | -2.98915 | 244.52527 |
| Structural stress | 200 | V4 | 273.35409 | 349.80679 | -1.97130 | 217.60282 |

| Küme | N | Karşılaştırma | Kazanım % | Kazanım CI95 (%) | MAE azalışı CI95 (Å³) | Wilcoxon p (Holm) | Eşleştirilmiş t p (Holm) | Bileşim grubu |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Standard | 200 | V4 vs LLM-Prop | 11.945 | [8.100, 16.094] | [5.436, 10.319] | 1.74e-07 | 2.414e-08 | 197 |
| Standard | 200 | V4 vs V3 | 8.823 | [5.809, 12.402] | [3.757, 7.693] | 4.759e-07 | 9.929e-07 | 197 |
| Standard | 200 | No-RAG fizik kontrolü vs LLM-Prop | 1.708 | [-1.264, 4.266] | [-0.802, 2.854] | 0.4463 | 0.9523 | 197 |
| Standard | 200 | V4 vs No-RAG fizik kontrolü | 10.414 | [6.326, 15.186] | [4.165, 9.464] | 2.042e-05 | 1.599e-05 | 197 |
| Composition-OOD | 200 | V4 vs LLM-Prop | 9.309 | [4.933, 12.472] | [1.544, 5.794] | 0.4463 | 0.01389 | 200 |
| Composition-OOD | 200 | V4 vs V3 | 8.276 | [4.234, 11.280] | [1.332, 5.109] | 0.2978 | 0.01288 | 200 |
| Composition-OOD | 200 | No-RAG fizik kontrolü vs LLM-Prop | -0.294 | [-3.060, 2.162] | [-1.125, 0.798] | 0.9523 | 0.9523 | 200 |
| Composition-OOD | 200 | V4 vs No-RAG fizik kontrolü | 9.574 | [4.496, 13.409] | [1.481, 6.142] | 0.9523 | 0.03172 | 200 |
| Structural stress | 200 | V4 vs LLM-Prop | 17.652 | [16.267, 18.954] | [50.526, 67.502] | 4.022e-23 | 2.495e-28 | 169 |
| Structural stress | 200 | V4 vs V3 | 12.890 | [11.426, 14.220] | [33.352, 48.053] | 1.316e-18 | 1.165e-19 | 169 |
| Structural stress | 200 | No-RAG fizik kontrolü vs LLM-Prop | 0.945 | [-0.296, 2.238] | [-0.976, 7.266] | 0.9523 | 0.4463 | 169 |
| Structural stress | 200 | V4 vs No-RAG fizik kontrolü | 16.867 | [15.299, 18.388] | [46.597, 64.715] | 4.921e-20 | 1.018e-21 | 169 |

Holm ailesi 24 testtir; CI95 bileşim-grubu bootstrap aralıkları noktasaldır. Raporlanan gerçek N esas alınır; hedef kota ile gerçekleşmiş sayı karıştırılmaz. Bu kaynakta hacim, gerçek DFT gevşetilmiş hücresinin determinantıdır; deneysel ölçüm değildir. Açıklamalar gerçek yerel Robocrystallographer çıktısıdır. Daha geniş örneklem pozitif sonucu garanti etmez; negatif/belirsiz karşılaştırmalar da korunur.

Tüm metriklerin CI95, ablation ve metodolojik kayıtları: `C:\Users\b_cakici\Desktop\son_proje\results\real_research\jarvis_lockbox_600\QUOTA_LOCKBOX_REPORT.md`.

## 6. Band-gap ve Direct/Indirect sonuçları

| Küme | Model | Band-gap MAE (eV) | Direct/Indirect ROC-AUC | Brier |
| --- | --- | --- | --- | --- |
| Standard | LLM_Prop | 0.6587 | 0.72806 | 0.1195 |
| Standard | V3 | 0.6587 | 0.80979 | 0.0942 |
| Standard | V4 | 0.6587 | 0.80979 | 0.0942 |
| Composition-OOD | LLM_Prop | 1.1579 | 0.67285 | 0.2159 |
| Composition-OOD | V3 | 1.1579 | 0.79050 | 0.1729 |
| Composition-OOD | V4 | 1.1579 | 0.79050 | 0.1729 |
| Structural stress | LLM_Prop | 1.3958 | 0.59724 | 0.2686 |
| Structural stress | V3 | 1.3958 | 0.78648 | 0.2060 |
| Structural stress | V4 | 1.3958 | 0.78648 | 0.2060 |

Mevcut 2.000 kristalde band-gap ve Direct/Indirect tahminleri V3 ile aynı donmuş tahminlerdir; V4 hacim değişikliği bu hedefler için yeni başarı iddiası üretmez. Yeni lockbox için bu hedefler hesaplanmadıysa eski metrikler yeni kümenin sonucu gibi aktarılmaz. Eski 300-kristal rapor metrikleri yeni 2.000 kristalin metriği olarak kullanılmaz.

## 7. Metodolojik dürüstlük ve sızıntı denetimi

- **Geliştirme / değerlendirme ayrımı:** validation uzmanı öğrenir; guard geliştirme seçimi yapar. Kör test/lockbox etiketleri model veya gate seçimine girdi olamaz. Keşifsel eski kümelerin rolü açıkça bildirilir.
- **İndeks sınırı:** fizik/RAG donörleri yalnızca dondurulmuş eğitim kümesindendir; kimlik ve yapı kontrolleri ayrı ayrı raporlanır.
- **Girdi sınırı:** CIF’ten dolu hücre atom sayısı/bileşim ve desteklenen yarıçaplar alınır. Gerçek hedef hacim, hücre uzunluğu/açısı/determinantı veya hedef hatası öznitelik değildir. Eksik iyon yarıçapı tahmin edilerek gerçekmiş gibi doldurulmaz.
- **Kilit sırası:** yeni model ve seçim kuralları, ardından tüm yeni tahminler etiketli son puanlamadan önce kilitlenmelidir. Aşağıdaki manifest kayıtları bu uygulamanın izini sağlar; genel bir “%100 sızıntısız” garantisi değildir.
- **Saklama:** mevcut Qwen, embedding, MP ve V4 dosyaları değiştirilmez; yeni deney/istatistik dosyaları ayrı dizine yazılır. Kaynak dosya hash’leri ve paket/model sürümleri tekrarlanabilirlik için tutulur.

- **Ön eğitim belirsizliği:** LLM-Prop, embedding ve Qwen ön eğitim korpuslarının bütün kimlikleri erişilebilir olmadığından olası ön eğitim maruziyeti tümüyle dışlanamaz. Denetlenen eğitim/deney ayrıklığı bu ayrı belirsizliği giderdiği şeklinde yorumlanmaz.

## 8. Danışmana sunulabilecek sonuç ve kalan sınırlar

Mevcut 2.000 kristalde V4’ün hacim MAE kazanımı Standard’da yaklaşık %20,00, Composition-OOD’de %9,66 ve Structural-stress’te %10,85’tir. Bu değerler keşifsel V4 değerlendirmesinin sonuçlarıdır. Kontrol ve lockbox hakkındaki nihai cümleler yukarıdaki tamamlanmış karşılaştırmalara göre kurulmalıdır.

Makalede etki büyüklüğü ve güven aralıkları p-değerleriyle birlikte verilir. Lockbox küçükse belirsizlik ve güç sınırlaması belirtilir. Kontrol üstünlüğü veya lockbox genellemesi desteklenmezse hipotez doğrulanmış olarak yazılmaz. Bu rapor hakem kabulünü garanti etmez; incelenebilir yöntem ve kayıtları sağlar.

## Ek — Deney protokolü

```json
{
  "version": "final-advisor-controls-v1",
  "sources": {
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\physics_v4\\evaluation_full_statistics.json": "4fac6c018c3b1749aaa135662f0e73669b6ae681614ee71f1d82a35a3d80140b",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\physics_v4\\all_predictions_frozen.json": "fc15b1e62dddd3d1ec8c77a52e4eaf4b2b8139161a311c47fc98af39c345883d",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\physics_v4\\router_policy_frozen.json": "7b62d984239e155efaf6c140e111c9556793a7eff13b429a3fcf064d98cc53a8",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\physics_v4\\source_manifest.json": "e6964c8dcd269a3e29a262de9ef7b86519d306a3b369ce231b59ea7402e9872a",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\publication_benchmark_mp_fresh\\protocol.json": "b443eb9319cda02c3769f4984be900f30d787b801e5295357535ded832d6e639",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\publication_benchmark_mp_fresh\\all_predictions_frozen.json": "ba4ea608fa90e0027cfcea0ef27ade2944dba6800aea45ca8adfac53ec281eeb",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\publication_benchmark_mp_fresh\\exposure_ledger.json": "2b595dd319760fb3eee1aed77892821c3f81e942f3bdb25d7cdf81d53b65e88f",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\publication_benchmark_mp_fresh\\eligibility_report.json": "943c8f118fc4990ba27cd6dcb5c61aa43ad754cc3825bbfde9b7240d973feaa1",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\data\\materials_project_publication\\candidates.csv": "71c64bb6775077bdfdd1496cf442b003c0f29787452113560084e9e0a48bafa6",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\semantic_v2\\validation_blind.csv": "9d0571dcd68794f874fd0523b04bc7eb4b844a315c69f55a215d3a9338215769",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\semantic_v2\\validation_labels.csv": "aca7fb6c3be745089fbb6fa9f45876406a400de84153f6f16ba85f0eab821838",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\semantic_v2\\llmprop_validation.csv": "94c3bf572efba45cc57043e342dc2798109576fb3b0021884d32ce9f2a84d441",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\semantic_v2\\guard_blind.csv": "b34bf627e54811ac82cceabd30fbe63df2d3b76bbf5de5911c0faee2f28cec78",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\semantic_v2\\guard_labels.csv": "bcb934e01362c16f7903b549341ff2e677b174ffb2bc0c716242e6da4c782254",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\semantic_v2\\llmprop_guard.csv": "3bc80d4941f4bb9af1294d1093871146f22f14b8d14f7bfd8c736d93f4db8300",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\physics_v4\\standard_predictions.csv": "526bccab0d5ef9a569fb5ea895888d8fa8dc91544b602bac7a9b86b99bb37416",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\publication_benchmark_mp_fresh\\cohorts\\standard\\standard_blind.csv": "d225acce9aab843caade0b8a2ba7122c8963d3660b65c83c6d2262c677222ce7",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\physics_v4\\composition_ood_predictions.csv": "bfc2dbcb8f6f45f849054b3d915e76c2abc9ecf06a9d1e00aa10c5856d79f69e",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\publication_benchmark_mp_fresh\\cohorts\\composition_ood\\composition_ood_blind.csv": "1c7d7ff6244a17d821b3dcd3ec4ac7b9d70e0c6dd49bc5e65a10f7c7a4a8f571",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\physics_v4\\structural_stress_predictions.csv": "15eeaa08bcdda1a12dd04af9fae99c85bded2f6b8471698fe81af9a20232b665",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\publication_benchmark_mp_fresh\\cohorts\\structural_stress\\structural_stress_blind.csv": "896530cda915f7c18ba4633f11ad953fb75eb2f600c2214e9e87d934c0b91102",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\final_advisor_pipeline.py": "50d28121e4a7eea19c1758d91b5fb3c29c28ed1b7c2a1d4e3c360a6e69e5226d",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\advisor_physics_control.py": "f8dbf289a9315371a3bc11dc715bd130d0ebb1b23cfd6ec19b7208c194398433",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\advisor_lockbox_audit.py": "5154c53cf8084484861ff67e8f76a08307ee790bd9e9164d0edde073459e8be4",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\advisor_report.py": "0791e69d904c871e59afa16857c7fd3bd4b2fdfae9155bcb2c01232a90ec1745",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\run_final_advisor.ps1": "bcb556d0f95920dc1dc6e91f82f9e36d1545bf8392062c2793c9644b6eef65fc",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\physics_volume_features.py": "75b3c16905cd74fd37ed9639b5799ae68e4ebf2e8e617b5653b91ae0183ea9ed",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\physics_volume_router.py": "29fa7e2df05ca416683172933cea545feec6db5f286fa37e116e059d5506e038",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\publication_metrics.py": "ab35a275505653e3d2bc226dcbee5c9e7d0e95218a1743b2107c089436ef3734",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\publication_integrity.py": "e8757e28c4882532574089cf31f6583f055f1bb56c21af3665db5c8e13a90b50",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\textedge_router\\composition.py": "0c8d42d9e318533585f2066bd425a0a995263bbb787f07c1dd677d54deeaae08",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\textedge_router\\split_keys.py": "d00fec8c665636b2c67e1ac5a388ed1c07ec1ff0aafea62cec86d62aec4aaae7",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\textedge_router\\structured_predictor.py": "e14a4958935b02b3b077d60746e8bc94b938017e452d6345ef95c5771a8d2865"
  },
  "v4_policy_sha256": "7b62d984239e155efaf6c140e111c9556793a7eff13b429a3fcf064d98cc53a8",
  "v4_prediction_lock_sha256": "fc15b1e62dddd3d1ec8c77a52e4eaf4b2b8139161a311c47fc98af39c345883d",
  "original_v4_full_statistics_sha256": "4fac6c018c3b1749aaa135662f0e73669b6ae681614ee71f1d82a35a3d80140b",
  "sealed_labels_source": "C:\\Users\\b_cakici\\Desktop\\son_proje\\data\\materials_project_publication\\labels.csv",
  "sealed_labels_sha256": "2394fc7920ef6047edf7b6c7e7e06f44d769d9a7471b54564bf5efc78c349459",
  "candidate_source": "C:\\Users\\b_cakici\\Desktop\\son_proje\\data\\materials_project_publication\\candidates.csv",
  "fit": "validation only; composition-grouped CV",
  "selection": "guard development only",
  "exposed_cohorts_status": "exploratory after prior outcomes motivated v4",
  "control": "LLM-Prop plus input-only composition/occupied-cell/radius/symmetry; no RAG/Qwen/HyDE",
  "primary_new_contrasts": [
    "llmprop_physics_control_vs_LLM_Prop",
    "V4_vs_llmprop_physics_control"
  ],
  "combined_holm_family": "3 cohorts x 4 contrasts x 2 primary tests = 24",
  "bootstrap": 2000,
  "seed": 731,
  "bootstrap_unit": "reduced composition",
  "selection_uses_candidate_labels_or_errors": false,
  "v4_refit_or_parameter_changes": false,
  "new_llm_embedding_download_calls": 0,
  "packages": {
    "numpy": "2.5.4",
    "pandas": "2.3.3",
    "scipy": "1.18.1",
    "scikit-learn": "1.9.1",
    "joblib": "1.6.0",
    "pymatgen": "2026.10.24",
    "pymatgen-core": "2026.10.16"
  }
}
```

## Ek — Kontrol politikası

```json
{
  "version": "no-rag-physics-control-1",
  "created_utc": "2026-10-28T05:15:51.361125+00:00",
  "development_signature": "e76bdb000d4b4202351e33e58b89118256542940bf3eda4342e970f8235c82ae",
  "feature_names": [
    "log_baseline",
    "log_baseline_per_occupied_atom",
    "log_occupied_atoms",
    "cell_atoms_available",
    "log_covalent_basis",
    "log_covalent_basis_per_atom",
    "log_baseline_per_covalent_basis",
    "covalent_available",
    "log_ionic_basis_per_atom",
    "log_baseline_per_ionic_basis",
    "ionic_available",
    "element_count",
    "composition_entropy",
    "largest_atomic_fraction",
    "symmetry_0",
    "symmetry_1",
    "symmetry_2",
    "symmetry_3",
    "symmetry_4",
    "symmetry_5",
    "symmetry_6",
    "symmetry_7",
    "symmetry_8",
    "symmetry_9",
    "symmetry_10",
    "symmetry_11",
    "symmetry_12",
    "symmetry_13",
    "symmetry_14",
    "symmetry_15",
    "symmetry_16",
    "symmetry_17",
    "symmetry_18",
    "symmetry_19",
    "symmetry_20",
    "symmetry_21",
    "symmetry_22",
    "symmetry_23",
    "fraction_H",
    "fraction_He",
    "fraction_Li",
    "fraction_Be",
    "fraction_B",
    "fraction_C",
    "fraction_N",
    "fraction_O",
    "fraction_F",
    "fraction_Ne",
    "fraction_Na",
    "fraction_Mg",
    "fraction_Al",
    "fraction_Si",
    "fraction_P",
    "fraction_S",
    "fraction_Cl",
    "fraction_Ar",
    "fraction_K",
    "fraction_Ca",
    "fraction_Sc",
    "fraction_Ti",
    "fraction_V",
    "fraction_Cr",
    "fraction_Mn",
    "fraction_Fe",
    "fraction_Co",
    "fraction_Ni",
    "fraction_Cu",
    "fraction_Zn",
    "fraction_Ga",
    "fraction_Ge",
    "fraction_As",
    "fraction_Se",
    "fraction_Br",
    "fraction_Kr",
    "fraction_Rb",
    "fraction_Sr",
    "fraction_Y",
    "fraction_Zr",
    "fraction_Nb",
    "fraction_Mo",
    "fraction_Tc",
    "fraction_Ru",
    "fraction_Rh",
    "fraction_Pd",
    "fraction_Ag",
    "fraction_Cd",
    "fraction_In",
    "fraction_Sn",
    "fraction_Sb",
    "fraction_Te",
    "fraction_I",
    "fraction_Xe",
    "fraction_Cs",
    "fraction_Ba",
    "fraction_La",
    "fraction_Ce",
    "fraction_Pr",
    "fraction_Nd",
    "fraction_Pm",
    "fraction_Sm",
    "fraction_Eu",
    "fraction_Gd",
    "fraction_Tb",
    "fraction_Dy",
    "fraction_Ho",
    "fraction_Er",
    "fraction_Tm",
    "fraction_Yb",
    "fraction_Lu",
    "fraction_Hf",
    "fraction_Ta",
    "fraction_W",
    "fraction_Re",
    "fraction_Os",
    "fraction_Ir",
    "fraction_Pt",
    "fraction_Au",
    "fraction_Hg",
    "fraction_Tl",
    "fraction_Pb",
    "fraction_Bi",
    "fraction_Po",
    "fraction_At",
    "fraction_Rn",
    "fraction_Fr",
    "fraction_Ra",
    "fraction_Ac",
    "fraction_Th",
    "fraction_Pa",
    "fraction_U",
    "fraction_Np",
    "fraction_Pu",
    "fraction_Am",
    "fraction_Cm",
    "fraction_Bk",
    "fraction_Cf",
    "fraction_Es",
    "fraction_Fm",
    "fraction_Md",
    "fraction_No",
    "fraction_Lr",
    "fraction_Og",
    "fraction_times_log_atoms_H",
    "fraction_times_log_atoms_He",
    "fraction_times_log_atoms_Li",
    "fraction_times_log_atoms_Be",
    "fraction_times_log_atoms_B",
    "fraction_times_log_atoms_C",
    "fraction_times_log_atoms_N",
    "fraction_times_log_atoms_O",
    "fraction_times_log_atoms_F",
    "fraction_times_log_atoms_Ne",
    "fraction_times_log_atoms_Na",
    "fraction_times_log_atoms_Mg",
    "fraction_times_log_atoms_Al",
    "fraction_times_log_atoms_Si",
    "fraction_times_log_atoms_P",
    "fraction_times_log_atoms_S",
    "fraction_times_log_atoms_Cl",
    "fraction_times_log_atoms_Ar",
    "fraction_times_log_atoms_K",
    "fraction_times_log_atoms_Ca",
    "fraction_times_log_atoms_Sc",
    "fraction_times_log_atoms_Ti",
    "fraction_times_log_atoms_V",
    "fraction_times_log_atoms_Cr",
    "fraction_times_log_atoms_Mn",
    "fraction_times_log_atoms_Fe",
    "fraction_times_log_atoms_Co",
    "fraction_times_log_atoms_Ni",
    "fraction_times_log_atoms_Cu",
    "fraction_times_log_atoms_Zn",
    "fraction_times_log_atoms_Ga",
    "fraction_times_log_atoms_Ge",
    "fraction_times_log_atoms_As",
    "fraction_times_log_atoms_Se",
    "fraction_times_log_atoms_Br",
    "fraction_times_log_atoms_Kr",
    "fraction_times_log_atoms_Rb",
    "fraction_times_log_atoms_Sr",
    "fraction_times_log_atoms_Y",
    "fraction_times_log_atoms_Zr",
    "fraction_times_log_atoms_Nb",
    "fraction_times_log_atoms_Mo",
    "fraction_times_log_atoms_Tc",
    "fraction_times_log_atoms_Ru",
    "fraction_times_log_atoms_Rh",
    "fraction_times_log_atoms_Pd",
    "fraction_times_log_atoms_Ag",
    "fraction_times_log_atoms_Cd",
    "fraction_times_log_atoms_In",
    "fraction_times_log_atoms_Sn",
    "fraction_times_log_atoms_Sb",
    "fraction_times_log_atoms_Te",
    "fraction_times_log_atoms_I",
    "fraction_times_log_atoms_Xe",
    "fraction_times_log_atoms_Cs",
    "fraction_times_log_atoms_Ba",
    "fraction_times_log_atoms_La",
    "fraction_times_log_atoms_Ce",
    "fraction_times_log_atoms_Pr",
    "fraction_times_log_atoms_Nd",
    "fraction_times_log_atoms_Pm",
    "fraction_times_log_atoms_Sm",
    "fraction_times_log_atoms_Eu",
    "fraction_times_log_atoms_Gd",
    "fraction_times_log_atoms_Tb",
    "fraction_times_log_atoms_Dy",
    "fraction_times_log_atoms_Ho",
    "fraction_times_log_atoms_Er",
    "fraction_times_log_atoms_Tm",
    "fraction_times_log_atoms_Yb",
    "fraction_times_log_atoms_Lu",
    "fraction_times_log_atoms_Hf",
    "fraction_times_log_atoms_Ta",
    "fraction_times_log_atoms_W",
    "fraction_times_log_atoms_Re",
    "fraction_times_log_atoms_Os",
    "fraction_times_log_atoms_Ir",
    "fraction_times_log_atoms_Pt",
    "fraction_times_log_atoms_Au",
    "fraction_times_log_atoms_Hg",
    "fraction_times_log_atoms_Tl",
    "fraction_times_log_atoms_Pb",
    "fraction_times_log_atoms_Bi",
    "fraction_times_log_atoms_Po",
    "fraction_times_log_atoms_At",
    "fraction_times_log_atoms_Rn",
    "fraction_times_log_atoms_Fr",
    "fraction_times_log_atoms_Ra",
    "fraction_times_log_atoms_Ac",
    "fraction_times_log_atoms_Th",
    "fraction_times_log_atoms_Pa",
    "fraction_times_log_atoms_U",
    "fraction_times_log_atoms_Np",
    "fraction_times_log_atoms_Pu",
    "fraction_times_log_atoms_Am",
    "fraction_times_log_atoms_Cm",
    "fraction_times_log_atoms_Bk",
    "fraction_times_log_atoms_Cf",
    "fraction_times_log_atoms_Es",
    "fraction_times_log_atoms_Fm",
    "fraction_times_log_atoms_Md",
    "fraction_times_log_atoms_No",
    "fraction_times_log_atoms_Lr",
    "fraction_times_log_atoms_Og"
  ],
  "model_path": "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\final_advisor\\control\\control_model.joblib",
  "validation_selection": {
    "alpha": 100.0,
    "log_limit": 0.22314355131420976,
    "validation_oof_mae": 67.6391586446682
  },
  "guard_selection": {
    "weight": 0.5,
    "guard_mae": 41.2041179984784
  },
  "fit_rows": 599,
  "fit_composition_groups": 585,
  "validation_ids": [
    "mp-1217423",
    "mp-1282430",
    "mp-756879",
    "mp-554150",
    "mp-774795",
    "mp-570555",
    "mp-3963",
    "mp-1193896",
    "mp-705390",
    "mp-1097588",
    "mp-1195490",
    "mp-1023193",
    "mp-29834",
    "mp-1031870",
    "mp-23333",
    "mp-936",
    "mp-1217971",
    "mp-1099761",
    "mp-1203629",
    "mp-1191044",
    "mp-1205779",
    "mp-1245888",
    "mp-1177652",
    "mp-850943",
    "mp-767945",
    "mp-1234404",
    "mp-1014212",
    "mp-756182",
    "mp-1310532",
    "mp-37255",
    "mp-22653",
    "mp-1194661",
    "mp-1029",
    "mp-1228219",
    "mp-755478",
    "mp-1198805",
    "mp-1232849",
    "mp-541256",
    "mp-722193",
    "mp-1214184",
    "mp-1201830",
    "mp-29128",
    "mp-752533",
    "mp-1022142",
    "mp-568469",
    "mp-1213299",
    "mp-1519024",
    "mp-1104681",
    "mp-867155",
    "mp-1209858",
    "mp-1245690",
    "mp-1235566",
    "mp-755657",
    "mp-1211916",
    "mp-1521702",
    "mp-10481",
    "mp-1175870",
    "mp-756367",
    "mp-1199653",
    "mp-23299",
    "mp-1209320",
    "mp-760353",
    "mp-31124",
    "mp-631317",
    "mp-1227665",
    "mp-773982",
    "mp-778556",
    "mp-774644",
    "mp-707071",
    "mp-12771",
    "mp-1220434",
    "mp-1222238",
    "mp-1195989",
    "mp-1009551",
    "mp-1199868",
    "mp-1173060",
    "mp-1521595",
    "mp-779704",
    "mp-1218374",
    "mp-1204653",
    "mp-1212445",
    "mp-1019554",
    "mp-1200830",
    "mp-1226708",
    "mp-1178437",
    "mp-754535",
    "mp-7193",
    "mp-1100974",
    "mp-1201158",
    "mp-774474",
    "mp-1174568",
    "mp-1110701",
    "mp-1044440",
    "mp-1026868",
    "mp-1257377",
    "mp-757826",
    "mp-1198207",
    "mp-1185045",
    "mp-559615",
    "mp-1079825",
    "mp-1218816",
    "mp-1215581",
    "mp-1103453",
    "mp-1217585",
    "mp-1212838",
    "mp-864981",
    "mp-676778",
    "mp-1209452",
    "mp-1233372",
    "mp-28578",
    "mp-1186531",
    "mp-857349",
    "mp-2243",
    "mp-1209582",
    "mp-677431",
    "mp-704991",
    "mp-777291",
    "mp-16431",
    "mp-8800",
    "mp-1516493",
    "mp-1184176",
    "mp-1110578",
    "mp-759016",
    "mp-978493",
    "mp-1205866",
    "mp-1273748",
    "mp-1184832",
    "mp-1228125",
    "mp-1185732",
    "mp-1101291",
    "mp-21422",
    "mp-1186679",
    "mp-568326",
    "mp-30062",
    "mp-647532",
    "mp-1016566",
    "mp-849474",
    "mp-981251",
    "mp-667373",
    "mp-1209821",
    "mp-3824",
    "mp-1044636",
    "mp-1199236",
    "mp-1037531",
    "mp-1216671",
    "mp-1221705",
    "mp-1027870",
    "mp-1043287",
    "mp-1214155",
    "mp-556877",
    "mp-971683",
    "mp-973444",
    "mp-631344",
    "mp-1046049",
    "mp-1187320",
    "mp-31011",
    "mp-758970",
    "mp-1233119",
    "mp-640054",
    "mp-1181751",
    "mp-756007",
    "mp-672654",
    "mp-696867",
    "mp-1210480",
    "mp-1224645",
    "mp-1038744",
    "mp-757456",
    "mp-7771",
    "mp-34284",
    "mp-1237078",
    "mp-1215553",
    "mp-764791",
    "mp-1227587",
    "mp-1105906",
    "mp-753682",
    "mp-1275116",
    "mp-13907",
    "mp-1175778",
    "mp-1018795",
    "mp-1176794",
    "mp-1079563",
    "mp-672205",
    "mp-5367",
    "mp-1246797",
    "mp-1245395",
    "mp-1210618",
    "mp-755984",
    "mp-1210734",
    "mp-1234839",
    "mp-1197623",
    "mp-782",
    "mp-560160",
    "mp-1205022",
    "mp-1203724",
    "mp-557828",
    "mp-1048717",
    "mp-28863",
    "mp-553954",
    "mp-531343",
    "mp-17927",
    "mp-1079882",
    "mp-699554",
    "mp-555170",
    "mp-1040822",
    "mp-1213771",
    "mp-20012",
    "mp-15733",
    "mp-1217403",
    "mp-13994",
    "mp-669434",
    "mp-1228031",
    "mp-1181854",
    "mp-21971",
    "mp-1028158",
    "mp-1027341",
    "mp-1043643",
    "mp-530141",
    "mp-1201724",
    "mp-557347",
    "mp-1008755",
    "mp-1217722",
    "mp-1277117",
    "mp-19881",
    "mp-1218759",
    "mp-5723",
    "mp-557137",
    "mp-1047563",
    "mp-1220395",
    "mp-1208944",
    "mp-759067",
    "mp-1215535",
    "mp-504398",
    "mp-1245173",
    "mp-1194254",
    "mp-578606",
    "mp-1212155",
    "mp-2559",
    "mp-769077",
    "mp-1195370",
    "mp-1187543",
    "mp-1178047",
    "mp-1236405",
    "mp-758036",
    "mp-1228270",
    "mp-1222476",
    "mp-1176428",
    "mp-762632",
    "mp-777412",
    "mp-1207310",
    "mp-570054",
    "mp-1185810",
    "mp-1074465",
    "mp-28250",
    "mp-30101",
    "mp-1638941",
    "mp-1031240",
    "mp-1219354",
    "mp-1022643",
    "mp-1047145",
    "mp-1236870",
    "mp-753884",
    "mp-1097315",
    "mp-626256",
    "mp-1185607",
    "mp-7984",
    "mp-1175253",
    "mp-770559",
    "mp-755808",
    "mp-754762",
    "mp-561226",
    "mp-1102468",
    "mp-768098",
    "mp-1519705",
    "mp-1001784",
    "mp-2652",
    "mp-763831",
    "mp-15322",
    "mp-754602",
    "mp-681165",
    "mp-1036802",
    "mp-651907",
    "mp-760981",
    "mp-1323850",
    "mp-697921",
    "mp-23611",
    "mp-6115",
    "mp-1901",
    "mp-1199260",
    "mp-1219484",
    "mp-1197029",
    "mp-9945",
    "mp-16457",
    "mp-1228225",
    "mp-542934",
    "mp-1367883",
    "mp-1102354",
    "mp-18212",
    "mp-675634",
    "mp-1105604",
    "mp-1027440",
    "mp-1176820",
    "mp-1233523",
    "mp-1229077",
    "mp-761142",
    "mp-1044375",
    "mp-1179953",
    "mp-27473",
    "mp-1245208",
    "mp-560714",
    "mp-1215430",
    "mp-1016646",
    "mp-973876",
    "mp-1353130",
    "mp-704436",
    "mp-1073455",
    "mp-1198707",
    "mp-556865",
    "mp-556076",
    "mp-570399",
    "mp-560684",
    "mp-667315",
    "mp-1857",
    "mp-30677",
    "mp-1193600",
    "mp-18096",
    "mp-977433",
    "mp-972130",
    "mp-1245320",
    "mp-1195077",
    "mp-1293029",
    "mp-1205353",
    "mp-753494",
    "mp-1094907",
    "mp-8263",
    "mp-1235957",
    "mp-1522476",
    "mp-1244992",
    "mp-1198832",
    "mp-23289",
    "mp-1522436",
    "mp-650858",
    "mp-558610",
    "mp-1097092",
    "mp-1048419",
    "mp-1113118",
    "mp-19860",
    "mp-982321",
    "mp-1179832",
    "mp-972808",
    "mp-777789",
    "mp-1220170",
    "mp-1277622",
    "mp-683946",
    "mp-1183367",
    "mp-1211627",
    "mp-1191760",
    "mp-1520897",
    "mp-12487",
    "mp-1179261",
    "mp-1184311",
    "mp-756308",
    "mp-557322",
    "mp-774333",
    "mp-1018692",
    "mp-1245011",
    "mp-632724",
    "mp-1209188",
    "mp-12553",
    "mp-1184772",
    "mp-1188386",
    "mp-862994",
    "mp-1193387",
    "mp-1323814",
    "mp-1235313",
    "mp-1076215",
    "mp-1079874",
    "mp-755121",
    "mp-1224683",
    "mp-1176390",
    "mp-779072",
    "mp-755029",
    "mp-1046495",
    "mp-698711",
    "mp-9789",
    "mp-28961",
    "mp-1078035",
    "mp-1202958",
    "mp-1197146",
    "mp-1210887",
    "mp-1033462",
    "mp-558115",
    "mp-761146",
    "mp-766499",
    "mp-973748",
    "mp-1245978",
    "mp-776448",
    "mp-1113433",
    "mp-1202996",
    "mp-1209409",
    "mp-1190888",
    "mp-1523133",
    "mp-1209760",
    "mp-1077722",
    "mp-28932",
    "mp-542897",
    "mp-22198",
    "mp-1208986",
    "mp-1174534",
    "mp-1102923",
    "mp-1016058",
    "mp-1229073",
    "mp-24242",
    "mp-13405",
    "mp-1212153",
    "mp-1274278",
    "mp-1009835",
    "mp-10623",
    "mp-1097637",
    "mp-7049",
    "mp-1227246",
    "mp-568450",
    "mp-1046264",
    "mp-973757",
    "mp-10668",
    "mp-17389",
    "mp-752458",
    "mp-560363",
    "mp-505104",
    "mp-571435",
    "mp-862945",
    "mp-756019",
    "mp-1097232",
    "mp-1235775",
    "mp-570801",
    "mp-866286",
    "mp-1097228",
    "mp-10054",
    "mp-1232097",
    "mp-758114",
    "mp-1105722",
    "mp-553976",
    "mp-1027549",
    "mp-1016285",
    "mp-22961",
    "mp-29761",
    "mp-1093982",
    "mp-1084770",
    "mp-631574",
    "mp-555131",
    "mp-768334",
    "mp-12160",
    "mp-1245879",
    "mp-10991",
    "mp-1157205",
    "mp-1220054",
    "mp-541075",
    "mp-1663944",
    "mp-1522429",
    "mp-1376543",
    "mp-1211968",
    "mp-1518830",
    "mp-972641",
    "mp-1112206",
    "mp-698350",
    "mp-1173911",
    "mp-1302713",
    "mp-1175147",
    "mp-1200340",
    "mp-1190263",
    "mp-755031",
    "mp-768659",
    "mp-1522614",
    "mp-675006",
    "mp-558216",
    "mp-680193",
    "mp-1031221",
    "mp-1245947",
    "mp-3847",
    "mp-776130",
    "mp-1182191",
    "mp-1224696",
    "mp-978994",
    "mp-1379",
    "mp-1212485",
    "mp-865259",
    "mp-780206",
    "mp-1201531",
    "mp-25388",
    "mp-606777",
    "mp-12469",
    "mp-754640",
    "mp-1200700",
    "mp-1220164",
    "mp-866001",
    "mp-552113",
    "mp-1193300",
    "mp-530284",
    "mp-1113108",
    "mp-1222360",
    "mp-758067",
    "mp-728349",
    "mp-1247897",
    "mp-758465",
    "mp-11629",
    "mp-1222192",
    "mp-752587",
    "mp-1212806",
    "mp-1247444",
    "mp-777909",
    "mp-1206718",
    "mp-554685",
    "mp-1215893",
    "mp-1274148",
    "mp-1216565",
    "mp-1037840",
    "mp-1233450",
    "mp-1073227",
    "mp-1147688",
    "mp-1216274",
    "mp-1245645",
    "mp-1272932",
    "mp-555742",
    "mp-1228721",
    "mp-1205748",
    "mp-1047071",
    "mp-1233455",
    "mp-1113598",
    "mp-1187087",
    "mp-31112",
    "mp-1198429",
    "mp-650954",
    "mp-758038",
    "mp-1227515",
    "mp-24565",
    "mp-1206950",
    "mp-20777",
    "mp-774631",
    "mp-1048709",
    "mp-1207316",
    "mp-1185265",
    "mp-1022917",
    "mp-1041627",
    "mp-866811",
    "mp-1223335",
    "mp-1203998",
    "mp-758356",
    "mp-1221041",
    "mp-1191167",
    "mp-1211334",
    "mp-776480",
    "mp-1028765",
    "mp-29331",
    "mp-638038",
    "mp-582794",
    "mp-631544",
    "mp-715333",
    "mp-581990",
    "mp-11887",
    "mp-1147610",
    "mp-1219455",
    "mp-31100",
    "mp-1245832",
    "mp-28975",
    "mp-756085",
    "mp-776244",
    "mp-1079886",
    "mp-613327",
    "mp-1197854",
    "mp-1193713",
    "mp-1518286",
    "mp-1223919",
    "mp-755025",
    "mp-554002",
    "mp-1175843",
    "mp-1019280",
    "mp-1024051",
    "mp-1179780",
    "mp-976061",
    "mp-19264",
    "mp-1223272",
    "mp-1049271",
    "mp-1218196",
    "mp-1210911",
    "mp-777924",
    "mp-1186756",
    "mp-862711",
    "mp-22471",
    "mp-754055",
    "mp-1232372",
    "mp-1246256",
    "mp-1022649",
    "mp-757076",
    "mp-30080",
    "mp-1188728",
    "mp-1217516",
    "mp-1022620",
    "mp-1204338",
    "mp-3374",
    "mp-1223493",
    "mp-19332"
  ],
  "guard_ids": [
    "mp-1205697",
    "mp-1360264",
    "mp-1228015",
    "mp-698349",
    "mp-1211924",
    "mp-684497",
    "mp-864741",
    "mp-1196393",
    "mp-675834",
    "mp-981387",
    "mp-550751",
    "mp-1198328",
    "mp-1101301",
    "mp-978518",
    "mp-1095632",
    "mp-29368",
    "mp-555657",
    "mp-768342",
    "mp-13192",
    "mp-22745",
    "mp-1105552",
    "mp-1195169",
    "mp-861906",
    "mp-3635",
    "mp-1008785",
    "mp-1095690",
    "mp-1186448",
    "mp-1080243",
    "mp-1104254",
    "mp-21857",
    "mp-1197806",
    "mp-1184047",
    "mp-554540",
    "mp-1175004",
    "mp-753737",
    "mp-849504",
    "mp-753078",
    "mp-29819",
    "mp-673844",
    "mp-1217411",
    "mp-770348",
    "mp-1661736",
    "mp-1232981",
    "mp-1198641",
    "mp-28987",
    "mp-22039",
    "mp-1041789",
    "mp-1228240",
    "mp-581425",
    "mp-1246567",
    "mp-1214383",
    "mp-1402304",
    "mp-1111874",
    "mp-1390919",
    "mp-1186355",
    "mp-1219709",
    "mp-1227261",
    "mp-752532",
    "mp-753408",
    "mp-505429",
    "mp-976812",
    "mp-867775",
    "mp-867134",
    "mp-1186263",
    "mp-1181934",
    "mp-5443",
    "mp-1518614",
    "mp-10316",
    "mp-707734",
    "mp-1182936",
    "mp-863422",
    "mp-31235",
    "mp-16209",
    "mp-1518592",
    "mp-1225151",
    "mp-542122",
    "mp-1113004",
    "mp-780423",
    "mp-757239",
    "mp-1233905",
    "mp-1522943",
    "mp-21820",
    "mp-1204733",
    "mp-1186245",
    "mp-1184039",
    "mp-1521661",
    "mp-1222155",
    "mp-1185803",
    "mp-16892",
    "mp-1101265",
    "mp-754129",
    "mp-1199565",
    "mp-693409",
    "mp-1184594",
    "mp-1213351",
    "mp-1233822",
    "mp-1226885",
    "mp-1220224",
    "mp-1027902",
    "mp-757915",
    "mp-1215951",
    "mp-1045901",
    "mp-865187",
    "mp-743601",
    "mp-686467",
    "mp-559070",
    "mp-1009207",
    "mp-569334",
    "mp-767778",
    "mp-1214853",
    "mp-28328",
    "mp-1078468",
    "mp-757256",
    "mp-1196246",
    "mp-1191379",
    "mp-759988",
    "mp-1226381",
    "mp-1235016",
    "mp-775993",
    "mp-1095736",
    "mp-772969",
    "mp-1203150",
    "mp-18807",
    "mp-758397",
    "mp-2567",
    "mp-1175857",
    "mp-1174759",
    "mp-757505",
    "mp-28138",
    "mp-1227086",
    "mp-1182648",
    "mp-1219679",
    "mp-1199715",
    "mp-758049",
    "mp-1221093",
    "mp-1076782",
    "mp-1106023",
    "mp-559700",
    "mp-18721",
    "mp-1211359",
    "mp-774246",
    "mp-554228",
    "mp-19401",
    "mp-1193919",
    "mp-1200122",
    "mp-2221",
    "mp-1026492",
    "mp-1097319",
    "mp-1408698",
    "mp-704645",
    "mp-1043132",
    "mp-1189212",
    "mp-17382",
    "mp-761068",
    "mp-759373",
    "mp-1106402",
    "mp-865899",
    "mp-1111095",
    "mp-1211948",
    "mp-13138",
    "mp-989624",
    "mp-1113981",
    "mp-558135",
    "mp-1184895",
    "mp-753451",
    "mp-1071293",
    "mp-1044860",
    "mp-132",
    "mp-1245766",
    "mp-19046",
    "mp-636950",
    "mp-1224551",
    "mp-19464",
    "mp-759774",
    "mp-557249",
    "mp-1245829",
    "mp-608595",
    "mp-1045307",
    "mp-1198436",
    "mp-773116",
    "mp-1199670",
    "mp-1227125",
    "mp-706620",
    "mp-974386",
    "mp-1211899",
    "mp-1078753",
    "mp-1175650",
    "mp-22793",
    "mp-1188317",
    "mp-1220276",
    "mp-7643",
    "mp-1233248",
    "mp-867972",
    "mp-1218264",
    "mp-1245518",
    "mp-1095560",
    "mp-1202133",
    "mp-1213558",
    "mp-1009018",
    "mp-774355",
    "mp-33631",
    "mp-1069922",
    "mp-1247116",
    "mp-1101890",
    "mp-722212",
    "mp-1226447",
    "mp-1049239",
    "mp-1207358",
    "mp-1048253",
    "mp-1215839",
    "mp-1018755",
    "mp-28407",
    "mp-676284",
    "mp-1026459",
    "mp-1197400",
    "mp-1184793",
    "mp-1222823",
    "mp-1184369",
    "mp-6113",
    "mp-1055956",
    "mp-1186135",
    "mp-980663",
    "mp-1220300",
    "mp-1227175",
    "mp-1206555",
    "mp-1239226",
    "mp-560086",
    "mp-1247355",
    "mp-22444",
    "mp-1022553",
    "mp-722541",
    "mp-1187756",
    "mp-1104755",
    "mp-865860",
    "mp-1213048",
    "mp-35269",
    "mp-698468",
    "mp-755006",
    "mp-542459",
    "mp-1226396",
    "mp-1019541",
    "mp-1226261",
    "mp-1207068",
    "mp-1097601",
    "mp-505149",
    "mp-1982329",
    "mp-754288",
    "mp-1189949",
    "mp-4419",
    "mp-1193410",
    "mp-1018122",
    "mp-1227952",
    "mp-1192549",
    "mp-757517",
    "mp-1095633",
    "mp-1096354",
    "mp-1087532",
    "mp-1232055",
    "mp-865192",
    "mp-21541",
    "mp-1022600",
    "mp-1103261",
    "mp-1195347",
    "mp-1215619",
    "mp-31082",
    "mp-30754",
    "mp-1177969",
    "mp-1180514",
    "mp-758183",
    "mp-776288",
    "mp-13608",
    "mp-1218669",
    "mp-1077263",
    "mp-1211480",
    "mp-756440",
    "mp-637918",
    "mp-29807",
    "mp-1110950",
    "mp-1208605",
    "mp-1193587",
    "mp-1183788",
    "mp-1217641",
    "mp-1193261",
    "mp-1219829",
    "mp-34650",
    "mp-1201149",
    "mp-1028323",
    "mp-728474",
    "mp-1221299",
    "mp-1225023",
    "mp-1234559",
    "mp-629430",
    "mp-1045036",
    "mp-867350",
    "mp-1183999",
    "mp-14324",
    "mp-1213850",
    "mp-770785",
    "mp-676312",
    "mp-645719"
  ],
  "fitting": "validation-only composition-grouped Ridge log residual",
  "selection": "validation grouped OOF MAE; guard development-only global log mixture",
  "no_rag": true,
  "no_qwen": true,
  "no_hyde": true,
  "excluded_inputs": [
    "neighbors",
    "retrieval",
    "HyDE",
    "Qwen",
    "target_volume",
    "cell_volume",
    "lattice_lengths",
    "density",
    "coordinates"
  ],
  "evaluation_targets_used_for_fit_or_selection": false,
  "guard_is_independent_test": false,
  "packages": {
    "numpy": "2.5.4",
    "scikit-learn": "1.9.1",
    "joblib": "1.6.0",
    "pymatgen": "2026.10.24",
    "pymatgen-core": "2026.10.16"
  },
  "artifacts": {
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\final_advisor\\control\\control_model.joblib": "4b243d98d86fb5ae0513dd0dbb8e3e6e4b47cecd995e06b7481b643396e5b74e",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\final_advisor\\control\\development_snapshot.json": "a3c91933e27ea1146102926e681500661adcb0ce74f937c074d75a1f95e57b80",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\results\\real_research\\final_advisor\\control\\development_trials.json": "16b0966e0bfa33e19c829e5317ea6cf35bc8d1fee806befa29341bf9565966c3",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\advisor_physics_control.py": "f8dbf289a9315371a3bc11dc715bd130d0ebb1b23cfd6ec19b7208c194398433",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\physics_volume_features.py": "75b3c16905cd74fd37ed9639b5799ae68e4ebf2e8e617b5653b91ae0183ea9ed",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\textedge_router\\composition.py": "0c8d42d9e318533585f2066bd425a0a995263bbb787f07c1dd677d54deeaae08",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\textedge_router\\split_keys.py": "d00fec8c665636b2c67e1ac5a388ed1c07ec1ff0aafea62cec86d62aec4aaae7",
    "C:\\Users\\b_cakici\\Desktop\\son_proje\\textedge_router\\structured_predictor.py": "e14a4958935b02b3b077d60746e8bc94b938017e452d6345ef95c5771a8d2865"
  }
}
```

## Ek — Denetim kayıtları

```json
{
  "v4_policy_and_predictions_unchanged": true,
  "control_fit_labels": "validation only; guard development selection",
  "test_targets_used_for_new_fit_or_selection": false,
  "all_control_predictions_frozen_before_new_scoring": true,
  "no_rag_control_uses_neighbors_hyde_qwen": false,
  "no_rag_control_does_not_read_train_target_donors": true,
  "uses_cif_volume_lattice_density_or_determinant_as_feature": false,
  "exposed_2000_are_exploratory": true,
  "additional_metadata_budget_control_added": true,
  "unknown_released_model_pretraining_exposure": "cannot be ruled out by local audit",
  "independent_lockbox_completed": false,
  "publication_readiness": "independent untouched validation remains unresolved",
  "neighbor_only_causality": "not isolated: v4 also differs in Qwen flags, model/gating and donor features",
  "historical_6_87_percent_exact_replication": false
}
```

## Ek — Kaynak / çıktı izleri

```json
{
  "protocol_sha256": "24ac28a5137edcec7b2a712937c8fea7f61916cd45201f333d4e025cffb0972f",
  "prediction_lock_sha256": "cbf01c7bd9342a24c9c2a89231a577dd8f415662627b766ef97a5476bcd7990a",
  "original_v4_full_statistics_sha256": "4fac6c018c3b1749aaa135662f0e73669b6ae681614ee71f1d82a35a3d80140b",
  "new_llm_calls": 0,
  "new_embedding_calls": 0,
  "downloads": 0,
  "statistical_note": "CI95 are pointwise composition-cluster percentile intervals; Holm covers 24 reported tests, not prior architecture adaptation."
}
```

## Ek — Korunan V4 sonuç kimliği

- Politika SHA256: `7b62d984239e155efaf6c140e111c9556793a7eff13b429a3fcf064d98cc53a8`
- Tahmin kilidi SHA256: `fc15b1e62dddd3d1ec8c77a52e4eaf4b2b8139161a311c47fc98af39c345883d`
- Önceki V4 Holm ailesi: `12`

<!-- FAIR_V6_START -->

## Bölüm 6: V6 akademik düzeltmeler

### V6 — Eş-girdili karşılaştırma ve düzeltilmiş bilimsel kapsam

**Bütün mevcut MP/JARVIS sonuçları bu yeni sürüm için keşifseldir. Yeni bağımsız doğrulama bekleniyor.**

Önceki V4 sayıları silinmedi. V6 hiçbir başarı yüzdesini hedefe zorlamaz. Band-gap ve direct/indirect bu kez ayrı modellerle ve geliştirme verisinde seçilen karışımlarla hesaplanır. Sıfır ağırlık seçilmişse bu karar açıkça raporlanır.

Kontrol ve RAG varyantları aynı sayısal bağ uzunluğu, atom/radyus/simetri, bileşim, hem kısa pencere hem tam metin yoğun sorgu vektörlerini ve sorgu-bazlı residual özelliklerini alır. Aynı Ridge/Logistic ailesi, aynı alfa listesi, aynı gruplu CV ve aynı guard karışım taraması kullanılır. Qwen komşu-koşullu oyları kontrol girdisine gizlenmez: iki taraftan da çıkarılmıştır. HyDE yalnızca açıkça adlandırılan komşu kanalında kalır.

Graph kolunun doğru adı **element-bileşim komşu kanalıdır**; GraphRAG community reader değildir. Hacim hedefi kaynak gevşetilmiş hücreye aittir; girdi CIF geometrisi varsa determinantla hesaplanabilir. Model bu determinantı özellik olarak almaz; bu deney bilinmeyen geometrinin ileriye dönük keşfi değildir.

| Küme | Hedef | Model | N | MAE / AUC | RMSE | R² | MedAE |
|---|---|---|---:|---:|---:|---:|---:|
| mp_standard | volume | LLM_Prop | 999 | 62.0038 | 165.055 | 0.84511 | 25.9428 |
| mp_standard | volume | matched_no_rag | 999 | 58.2463 | 163.155 | 0.848655 | 20.6802 |
| mp_standard | volume | vector | 999 | 53.5338 | 164.065 | 0.846963 | 19.3337 |
| mp_standard | volume | element_composition | 999 | 57.0024 | 167.696 | 0.840114 | 20.3116 |
| mp_standard | volume | hyde | 999 | 53.9672 | 164.257 | 0.846605 | 19.5519 |
| mp_standard | volume | full | 999 | 51.463 | 167.374 | 0.840726 | 18.1908 |
| mp_standard | volume | minus_vector | 999 | 53.3728 | 167.515 | 0.840459 | 19.0066 |
| mp_standard | volume | minus_element_composition | 999 | 51.8414 | 164.868 | 0.845461 | 18.7187 |
| mp_standard | volume | minus_hyde | 999 | 52.9661 | 167.222 | 0.841017 | 18.8155 |
| mp_standard | band_gap | LLM_Prop | 999 | 0.6594 | 1.28253 | 0.303182 | 0.152234 |
| mp_standard | band_gap | matched_no_rag | 999 | 0.6594 | 1.28253 | 0.303182 | 0.152234 |
| mp_standard | band_gap | vector | 999 | 0.6594 | 1.28253 | 0.303182 | 0.152234 |
| mp_standard | band_gap | element_composition | 999 | 0.6594 | 1.28253 | 0.303182 | 0.152234 |
| mp_standard | band_gap | hyde | 999 | 0.6594 | 1.28253 | 0.303182 | 0.152234 |
| mp_standard | band_gap | full | 999 | 0.6594 | 1.28253 | 0.303182 | 0.152234 |
| mp_standard | band_gap | minus_vector | 999 | 0.6594 | 1.28253 | 0.303182 | 0.152234 |
| mp_standard | band_gap | minus_element_composition | 999 | 0.6594 | 1.28253 | 0.303182 | 0.152234 |
| mp_standard | band_gap | minus_hyde | 999 | 0.6594 | 1.28253 | 0.303182 | 0.152234 |
| mp_standard | is_gap_direct | LLM_Prop | 999 | 0.727815 | -- | -- | -- |
| mp_standard | is_gap_direct | matched_no_rag | 999 | 0.766922 | -- | -- | -- |
| mp_standard | is_gap_direct | vector | 999 | 0.779627 | -- | -- | -- |
| mp_standard | is_gap_direct | element_composition | 999 | 0.786064 | -- | -- | -- |
| mp_standard | is_gap_direct | hyde | 999 | 0.778347 | -- | -- | -- |
| mp_standard | is_gap_direct | full | 999 | 0.790479 | -- | -- | -- |
| mp_standard | is_gap_direct | minus_vector | 999 | 0.78939 | -- | -- | -- |
| mp_standard | is_gap_direct | minus_element_composition | 999 | 0.782031 | -- | -- | -- |
| mp_standard | is_gap_direct | minus_hyde | 999 | 0.790654 | -- | -- | -- |
| mp_composition_ood | volume | LLM_Prop | 500 | 216.02 | 472.523 | 0.714258 | 40.2607 |
| mp_composition_ood | volume | matched_no_rag | 500 | 221.597 | 486.764 | 0.696775 | 38.7887 |
| mp_composition_ood | volume | vector | 500 | 200.558 | 440.69 | 0.751461 | 34.9437 |
| mp_composition_ood | volume | element_composition | 500 | 214.43 | 472.549 | 0.714226 | 37.0737 |
| mp_composition_ood | volume | hyde | 500 | 202.408 | 444.353 | 0.747312 | 35.6788 |
| mp_composition_ood | volume | full | 500 | 189.852 | 416.662 | 0.777825 | 33.5556 |
| mp_composition_ood | volume | minus_vector | 500 | 198.662 | 436.784 | 0.755847 | 34.8711 |
| mp_composition_ood | volume | minus_element_composition | 500 | 192.252 | 421.48 | 0.772656 | 34.3753 |
| mp_composition_ood | volume | minus_hyde | 500 | 197.014 | 433.461 | 0.759549 | 33.8286 |
| mp_composition_ood | band_gap | LLM_Prop | 500 | 1.1579 | 1.72742 | -0.800176 | 0.740081 |
| mp_composition_ood | band_gap | matched_no_rag | 500 | 1.1579 | 1.72742 | -0.800176 | 0.740081 |
| mp_composition_ood | band_gap | vector | 500 | 1.1579 | 1.72742 | -0.800176 | 0.740081 |
| mp_composition_ood | band_gap | element_composition | 500 | 1.1579 | 1.72742 | -0.800176 | 0.740081 |
| mp_composition_ood | band_gap | hyde | 500 | 1.1579 | 1.72742 | -0.800176 | 0.740081 |
| mp_composition_ood | band_gap | full | 500 | 1.1579 | 1.72742 | -0.800176 | 0.740081 |
| mp_composition_ood | band_gap | minus_vector | 500 | 1.1579 | 1.72742 | -0.800176 | 0.740081 |
| mp_composition_ood | band_gap | minus_element_composition | 500 | 1.1579 | 1.72742 | -0.800176 | 0.740081 |
| mp_composition_ood | band_gap | minus_hyde | 500 | 1.1579 | 1.72742 | -0.800176 | 0.740081 |
| mp_composition_ood | is_gap_direct | LLM_Prop | 500 | 0.67285 | -- | -- | -- |
| mp_composition_ood | is_gap_direct | matched_no_rag | 500 | 0.706177 | -- | -- | -- |
| mp_composition_ood | is_gap_direct | vector | 500 | 0.688992 | -- | -- | -- |
| mp_composition_ood | is_gap_direct | element_composition | 500 | 0.752866 | -- | -- | -- |
| mp_composition_ood | is_gap_direct | hyde | 500 | 0.684129 | -- | -- | -- |
| mp_composition_ood | is_gap_direct | full | 500 | 0.710646 | -- | -- | -- |
| mp_composition_ood | is_gap_direct | minus_vector | 500 | 0.727043 | -- | -- | -- |
| mp_composition_ood | is_gap_direct | minus_element_composition | 500 | 0.673337 | -- | -- | -- |
| mp_composition_ood | is_gap_direct | minus_hyde | 500 | 0.729637 | -- | -- | -- |
| mp_structural_stress | volume | LLM_Prop | 500 | 238.736 | 485.373 | 0.680238 | 59.4463 |
| mp_structural_stress | volume | matched_no_rag | 500 | 244.145 | 497.775 | 0.663689 | 51.7384 |
| mp_structural_stress | volume | vector | 500 | 221.691 | 453.94 | 0.720314 | 48.7731 |
| mp_structural_stress | volume | element_composition | 500 | 235.936 | 483.236 | 0.683048 | 50.5205 |
| mp_structural_stress | volume | hyde | 500 | 223.556 | 457.297 | 0.716162 | 49.1187 |
| mp_structural_stress | volume | full | 500 | 209.774 | 430.484 | 0.748471 | 44.6571 |
| mp_structural_stress | volume | minus_vector | 500 | 219.079 | 449.329 | 0.725967 | 48.1607 |
| mp_structural_stress | volume | minus_element_composition | 500 | 212.786 | 435.732 | 0.742301 | 46.1227 |
| mp_structural_stress | volume | minus_hyde | 500 | 217.437 | 446.322 | 0.729622 | 47.2816 |
| mp_structural_stress | band_gap | LLM_Prop | 500 | 1.39581 | 1.95583 | -0.821392 | 1.104 |
| mp_structural_stress | band_gap | matched_no_rag | 500 | 1.39581 | 1.95583 | -0.821392 | 1.104 |
| mp_structural_stress | band_gap | vector | 500 | 1.39581 | 1.95583 | -0.821392 | 1.104 |
| mp_structural_stress | band_gap | element_composition | 500 | 1.39581 | 1.95583 | -0.821392 | 1.104 |
| mp_structural_stress | band_gap | hyde | 500 | 1.39581 | 1.95583 | -0.821392 | 1.104 |
| mp_structural_stress | band_gap | full | 500 | 1.39581 | 1.95583 | -0.821392 | 1.104 |
| mp_structural_stress | band_gap | minus_vector | 500 | 1.39581 | 1.95583 | -0.821392 | 1.104 |
| mp_structural_stress | band_gap | minus_element_composition | 500 | 1.39581 | 1.95583 | -0.821392 | 1.104 |
| mp_structural_stress | band_gap | minus_hyde | 500 | 1.39581 | 1.95583 | -0.821392 | 1.104 |
| mp_structural_stress | is_gap_direct | LLM_Prop | 500 | 0.597242 | -- | -- | -- |
| mp_structural_stress | is_gap_direct | matched_no_rag | 500 | 0.696356 | -- | -- | -- |
| mp_structural_stress | is_gap_direct | vector | 500 | 0.707124 | -- | -- | -- |
| mp_structural_stress | is_gap_direct | element_composition | 500 | 0.747132 | -- | -- | -- |
| mp_structural_stress | is_gap_direct | hyde | 500 | 0.706909 | -- | -- | -- |
| mp_structural_stress | is_gap_direct | full | 500 | 0.746274 | -- | -- | -- |
| mp_structural_stress | is_gap_direct | minus_vector | 500 | 0.749805 | -- | -- | -- |
| mp_structural_stress | is_gap_direct | minus_element_composition | 500 | 0.709055 | -- | -- | -- |
| mp_structural_stress | is_gap_direct | minus_hyde | 500 | 0.750078 | -- | -- | -- |
| jarvis_standard | volume | LLM_Prop | 200 | 66.7118 | 145.27 | 0.356199 | 29.9836 |
| jarvis_standard | volume | matched_no_rag | 200 | 66.8975 | 143.774 | 0.369392 | 30.5024 |
| jarvis_standard | volume | vector | 200 | 61.0218 | 139.145 | 0.409342 | 31.5443 |
| jarvis_standard | volume | element_composition | 200 | 65.423 | 142.203 | 0.383097 | 32.9774 |
| jarvis_standard | volume | hyde | 200 | 61.56 | 139.424 | 0.406975 | 31.74 |
| jarvis_standard | volume | full | 200 | 58.6091 | 137.277 | 0.425097 | 29.0444 |
| jarvis_standard | volume | minus_vector | 200 | 60.9722 | 138.805 | 0.412228 | 31.2635 |
| jarvis_standard | volume | minus_element_composition | 200 | 58.9089 | 137.596 | 0.422425 | 29.1307 |
| jarvis_standard | volume | minus_hyde | 200 | 60.4701 | 138.556 | 0.414332 | 30.8998 |
| jarvis_composition_ood | volume | LLM_Prop | 200 | 38.7434 | 90.5057 | -0.455018 | 14.7801 |
| jarvis_composition_ood | volume | matched_no_rag | 200 | 40.0031 | 95.5081 | -0.620306 | 16.1655 |
| jarvis_composition_ood | volume | vector | 200 | 34.5291 | 76.9162 | -0.0508768 | 14.7255 |
| jarvis_composition_ood | volume | element_composition | 200 | 38.349 | 90.2252 | -0.446013 | 15.5281 |
| jarvis_composition_ood | volume | hyde | 200 | 35.2852 | 78.8171 | -0.103462 | 14.8746 |
| jarvis_composition_ood | volume | full | 200 | 32.541 | 70.3388 | 0.121166 | 13.0213 |
| jarvis_composition_ood | volume | minus_vector | 200 | 34.5952 | 76.8914 | -0.0502001 | 14.1513 |
| jarvis_composition_ood | volume | minus_element_composition | 200 | 32.8984 | 71.2964 | 0.0970758 | 13.6917 |
| jarvis_composition_ood | volume | minus_hyde | 200 | 33.9096 | 75.1448 | -0.00302985 | 14.2282 |
| jarvis_structural_stress | volume | LLM_Prop | 200 | 331.951 | 423.686 | -3.35891 | 262.41 |
| jarvis_structural_stress | volume | matched_no_rag | 200 | 337.326 | 431.143 | -3.51369 | 271.299 |
| jarvis_structural_stress | volume | vector | 200 | 288.785 | 360.358 | -2.15324 | 236.006 |
| jarvis_structural_stress | volume | element_composition | 200 | 322.727 | 409.487 | -3.07164 | 259.73 |
| jarvis_structural_stress | volume | hyde | 200 | 292.461 | 365.549 | -2.24475 | 238.444 |
| jarvis_structural_stress | volume | full | 200 | 267.625 | 330.113 | -1.64615 | 224.143 |
| jarvis_structural_stress | volume | minus_vector | 200 | 286.071 | 356.331 | -2.08316 | 235.845 |
| jarvis_structural_stress | volume | minus_element_composition | 200 | 271.337 | 335.392 | -1.73146 | 228.034 |
| jarvis_structural_stress | volume | minus_hyde | 200 | 282.71 | 351.613 | -2.00206 | 233.247 |

## Hedef kullanılmadan yapılan yapı dışlamaları

Kohort sırası ve yapı toleransları protokolde önceden sabittir. Eşdeğer veya çözülemeyen yapılar hedef/hata kullanılmadan dışlanır. Kayıtlar bütün modeller için aynıdır; mevcut örneklemler zaten görülmüş olduğundan bu temizlik yeni bir kör test iddiası üretmez.

| Küme | Özgün N | Denetim sonrası N | Dışlanan |
|---|---:|---:|---:|
| validation | 600 | 567 | 33 |
| guard | 300 | 282 | 18 |
| mp_standard | 1000 | 999 | 1 |
| mp_composition_ood | 500 | 500 | 0 |
| mp_structural_stress | 500 | 500 | 0 |
| jarvis_standard | 200 | 200 | 0 |
| jarvis_composition_ood | 200 | 200 | 0 |
| jarvis_structural_stress | 200 | 200 | 0 |

## Eş-girdili tam model − RAG’siz kontrol

| Küme | Hedef | MAE kazanımı % / AUC farkı | CI95 | Holm-Wilcoxon p | Holm paired-t p |
|---|---|---:|---|---:|---:|
| mp_standard | volume | 11.6459 | [7.33319, 15.2356] | 9.27416e-55 | 1.25406e-05 |
| mp_standard | band_gap | 0 | [0, 0] | 1 | 1 |
| mp_standard | is_gap_direct | 0.0235573 | [0.00702087, 0.0426221] | 1.62348e-10 | 0.0598166 |
| mp_composition_ood | volume | 14.3253 | [13.3764, 15.2895] | 4.64641e-35 | 2.41096e-20 |
| mp_composition_ood | band_gap | 0 | [0, 0] | 1 | 1 |
| mp_composition_ood | is_gap_direct | 0.00446977 | [-0.0249413, 0.0359972] | 1 | 1 |
| mp_structural_stress | volume | 14.0779 | [12.9767, 15.1486] | 2.7432e-35 | 7.96453e-25 |
| mp_structural_stress | band_gap | 0 | [0, 0] | 1 | 1 |
| mp_structural_stress | is_gap_direct | 0.0499181 | [0.0285128, 0.0735042] | 0.0223036 | 1 |
| jarvis_standard | volume | 12.3897 | [8.19085, 16.8049] | 2.72436e-13 | 1.61444e-06 |
| jarvis_composition_ood | volume | 18.6536 | [13.4497, 23.0616] | 5.949e-13 | 0.0218808 |
| jarvis_structural_stress | volume | 20.6628 | [18.9821, 22.1833] | 3.25132e-25 | 8.7577e-21 |

Classification satırındaki Wilcoxon/t testleri Brier kaybını sınar; AUC için eşleştirilmiş permutation p-değeri JSON’daki ilgili alandadır. Tüm modellerin metrik CI95 ve ablation karşılaştırmaları evaluation.json içindedir.

## Geliştirme verisiyle verilen gerçek yönlendirme kararları

| Model | Hedef | Guard seçimi ağırlığı | Karar |
|---|---|---:|---|
| matched_no_rag | volume | 1.0 | active_development_selected |
| matched_no_rag | band_gap | 0.0 | baseline_selected_by_development_evidence |
| matched_no_rag | is_gap_direct | 0.5 | active_development_selected |
| vector | volume | 1.0 | active_development_selected |
| vector | band_gap | 0.0 | baseline_selected_by_development_evidence |
| vector | is_gap_direct | 0.5 | active_development_selected |
| element_composition | volume | 1.0 | active_development_selected |
| element_composition | band_gap | 0.0 | baseline_selected_by_development_evidence |
| element_composition | is_gap_direct | 0.5 | active_development_selected |
| hyde | volume | 1.0 | active_development_selected |
| hyde | band_gap | 0.0 | baseline_selected_by_development_evidence |
| hyde | is_gap_direct | 0.5 | active_development_selected |
| full | volume | 1.0 | active_development_selected |
| full | band_gap | 0.0 | baseline_selected_by_development_evidence |
| full | is_gap_direct | 0.5 | active_development_selected |
| minus_vector | volume | 1.0 | active_development_selected |
| minus_vector | band_gap | 0.0 | baseline_selected_by_development_evidence |
| minus_vector | is_gap_direct | 0.5 | active_development_selected |
| minus_element_composition | volume | 1.0 | active_development_selected |
| minus_element_composition | band_gap | 0.0 | baseline_selected_by_development_evidence |
| minus_element_composition | is_gap_direct | 0.5 | active_development_selected |
| minus_hyde | volume | 1.0 | active_development_selected |
| minus_hyde | band_gap | 0.0 | baseline_selected_by_development_evidence |
| minus_hyde | is_gap_direct | 0.5 | active_development_selected |

## Kalan doğrulama sınırı

PENDING: an independently sourced, preregistered outcome-unseen cohort is required

Bu sürüm mevcut sonuçları gördükten sonra tasarlandığından aynı 2.600 kristal tekrar untouched olarak adlandırılamaz. Yeni veri üzerinde çalışma yapılacaksa önce bu politika hash ile kilitlenmeli; kaynak, seçim ve etiket erişim protokolü önceden kaydedilmeli. Eski örneklemden olumlu alt küme seçilerek bağımsızlık üretilmez.



## Geliştirme etiketlerinin eksikliği için kayıtlı düzeltme

Eksik etiketler tahmin edilmedi veya doldurulmadı. Test kümeleri değiştirilmedi. Bütün modeller ve hedefler aynı complete-case geliştirme satırlarıyla eğitildi. Dışlama yalnız boş geliştirme etiketi nedeniyle yapıldı; hedef büyüklüğü veya model hatası kullanılmadı.

- validation: yapı denetimi sonrası 567, eğitimde 566.
- mp-30101: eksik volume, is_gap_direct.
- guard: yapı denetimi sonrası 282, eğitimde 282.

<!-- FAIR_V6_END -->
