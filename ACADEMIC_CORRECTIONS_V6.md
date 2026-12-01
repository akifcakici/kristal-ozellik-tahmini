# V6 — Eş-girdili karşılaştırma ve düzeltilmiş bilimsel kapsam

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
