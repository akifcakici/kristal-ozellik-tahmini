# Üç kristal özelliği: LLM-Prop karşılaştırması

| Hedef | N | Ölçüt | LLM-Prop | Sistem | Kazanç | %95 GA | Holm p (üç hedef) | Destek |
|---|---:|---|---:|---:|---:|---|---:|---|
| volume | 1191 | MAE | 123.911838 | 118.048482 | 5.863355 | [4.811778, 6.948851] | 0.000300 | Evet |
| band_gap | 1200 | MAE | 1.389861 | 0.665488 | 0.724372 | [0.645329, 0.801919] | 0.000300 | Evet |
| is_gap_direct | 608 | ROC_AUC | 0.549596 | 0.600761 | 0.051165 | [-0.012679, 0.113796] | 0.113689 | Hayır |

Hacim birimi Å³, band aralığı birimi eV. MAE düşük, ROC-AUC yüksek oldukça iyidir. Pozitif kazanç sistem lehinedir.

Üç hedefin tamamında LLM-Prop üstünlük koşulu: **sağlanmadı**.

## volume

Eğitim bileşimi/kimliği nedeniyle dışlanan: 9.

| Yöntem | MAE | RMSE | R² | MedAE |
|---|---:|---:|---:|---:|
| llmprop | 123.911838 | 201.638941 | 0.633978 | 71.435954 |
| vector | 243.904474 | 355.991607 | -0.140876 | 159.183029 |
| hybrid | 226.284598 | 331.224174 | 0.012350 | 153.578416 |
| graph | 202.930633 | 337.735065 | -0.026860 | 122.610839 |
| hyde | 172.174679 | 264.306319 | 0.371111 | 107.955351 |
| structured | 213.045836 | 281.692169 | 0.285654 | 173.458291 |
| best_single | 123.911838 | 201.638941 | 0.633978 | 71.435954 |
| learned_static | 120.896009 | 196.926208 | 0.650887 | 69.445252 |
| equal_mean | 157.030790 | 218.438776 | 0.570445 | 117.940118 |
| selected | 118.048482 | 194.762426 | 0.658517 | 67.639266 |

| Kontrol | Kazanç | %95 GA | Düzeltilmiş alt sınır | Holm p (hedef içinde) |
|---|---:|---|---:|---:|
| llmprop | 5.863355 | [4.811778, 6.948851] | 4.480942 | 0.000900 |
| vector | 125.855991 | [111.626128, 140.587587] | 107.479925 | 0.000900 |
| hybrid | 108.236115 | [94.875610, 121.576708] | 90.328206 | 0.000900 |
| graph | 84.882151 | [70.212966, 100.415646] | 65.675479 | 0.000900 |
| hyde | 54.126196 | [43.159693, 65.529130] | 40.166834 | 0.000900 |
| structured | 94.997353 | [83.914516, 105.860398] | 80.641768 | 0.000900 |
| best_single | 5.863355 | [4.811778, 6.948851] | 4.480942 | 0.000900 |
| learned_static | 2.847526 | [1.966910, 3.760448] | 1.716195 | 0.000900 |
| equal_mean | 38.982308 | [30.329427, 47.680233] | 27.729975 | 0.000900 |

## is_gap_direct

Eğitim bileşimi/kimliği nedeniyle dışlanan: 0.
Direct: 179; indirect: 429. Sınıf eşiği 0,5; metaller indirect sayılmaz.

| Yöntem | ROC-AUC | Brier | Accuracy | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|
| llmprop | 0.549596 | 0.288492 | 0.697368 | 0.500684 | 0.041667 |
| vector | 0.571903 | 0.225801 | 0.705592 | 0.537439 | 0.204444 |
| hybrid | 0.584665 | 0.221786 | 0.712171 | 0.543729 | 0.215247 |
| graph | 0.628882 | 0.213128 | 0.708882 | 0.549537 | 0.246809 |
| hyde | 0.581201 | 0.225348 | 0.690789 | 0.518811 | 0.160714 |
| structured | 0.542368 | 0.232008 | 0.702303 | 0.505808 | 0.052356 |
| best_single | 0.542368 | 0.232008 | 0.702303 | 0.505808 | 0.052356 |
| learned_static | 0.609629 | 0.207722 | 0.722039 | 0.537700 | 0.159204 |
| equal_mean | 0.607128 | 0.213671 | 0.707237 | 0.502793 | 0.011111 |
| selected | 0.600761 | 0.211598 | 0.712171 | 0.527451 | 0.137931 |

| Kontrol | Kazanç | %95 GA | Düzeltilmiş alt sınır | Holm p (hedef içinde) |
|---|---:|---|---:|---:|
| llmprop | 0.051165 | [-0.012679, 0.113796] | -0.031064 | 0.771323 |
| vector | 0.028858 | [-0.015067, 0.072630] | -0.027355 | 0.771323 |
| hybrid | 0.016096 | [-0.029666, 0.060847] | -0.042241 | 0.993901 |
| graph | -0.028122 | [-0.077763, 0.021520] | -0.093084 | 1.000000 |
| hyde | 0.019560 | [-0.018660, 0.058109] | -0.029221 | 0.889911 |
| structured | 0.058392 | [0.005805, 0.109734] | -0.008218 | 0.175482 |
| best_single | 0.058392 | [0.005805, 0.109734] | -0.008218 | 0.175482 |
| learned_static | -0.008868 | [-0.041444, 0.023641] | -0.050530 | 1.000000 |
| equal_mean | -0.006368 | [-0.037831, 0.025634] | -0.047951 | 1.000000 |

Bütün tahminler hedef erişiminden önce kilitlenmiştir; modeller yeniden eğitilmemiştir. Band aralığı kayıtlı ana değerlendirmeden, hacim ve direct/indirect sabit modellerin ek değerlendirmesinden alınmıştır.
Güven aralıkları sabit modellere koşullu bileşim-kümesi bootstrap sonuçlarıdır. Sonuçların kapsamı bu AFLOW kohortudur; hedeflere göre uygun örnek sayıları farklıdır.
