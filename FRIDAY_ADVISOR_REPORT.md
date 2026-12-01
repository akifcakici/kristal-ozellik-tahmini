# V7 - Özelliğe özgü uzmanlar ve eş-girdili karşılaştırma

Hacimde V6 uzmanını koruyup geliştirme verisinde clipping koruması seçtim. Elektronik hedeflerde atom sayısı/hacim/radyus-küp ölçeklemesi kullanmadım. Aynı elektronik/simetri ve sorgu vektörlerini RAG’siz kontrole de verdim; yalnız router yerel eğitim komşularını ve komşu güven kapısını kullandı.

V6 band-gap tahminini atom sayısıyla çarpmıyordu; ortak girdilerinde hacimle ilgili özellikler vardı. V7’de bu girdileri elektronik koldan çıkardım. Önceki sıfır ağırlığın tek nedenini bu girdilerin oluşturduğunu kanıtladığımı iddia etmedim.

Yalnız 566 validation ve 282 guard kaydıyla model/kapı seçtim. Mimariyi önceki MP/JARVIS sonuçlarını gördükten sonra geliştirdiğim için bu karşılaştırmayı yeni bağımsız kör doğrulama diye sunmadım. Gevşetilmiş yapıdan türetilen girdilerle kaynak hücre özelliklerini kestirdim; bilinmeyen geometri keşfi iddia etmedim. Eş-girdili kontrol farkını komşu kanalının katkısına destek olarak yorumladım; kesin nedensellik veya bütün metriklerde üstünlük garantisi vermedim.

| Küme | Hedef | Model | N | MAE/AUC | RMSE | R² | MedAE |
|---|---|---|---:|---:|---:|---:|---:|
| mp_standard | volume | LLM_Prop | 999 | 62.0038 | 165.055 | 0.84511 | 25.9428 |
| mp_standard | volume | matched_no_rag_control | 999 | 58.3288 | 162.686 | 0.849524 | 21.2935 |
| mp_standard | volume | V7_Router | 999 | 51.4829 | 167.385 | 0.840707 | 18.3332 |
| mp_standard | band_gap | LLM_Prop | 999 | 0.6594 | 1.28253 | 0.303182 | 0.152234 |
| mp_standard | band_gap | matched_no_rag_control | 999 | 0.6594 | 1.28253 | 0.303182 | 0.152234 |
| mp_standard | band_gap | V7_Router | 999 | 0.658401 | 1.28212 | 0.303625 | 0.152234 |
| mp_standard | is_gap_direct | LLM_Prop | 999 | 0.727815 | -- | -- | -- |
| mp_standard | is_gap_direct | matched_no_rag_control | 999 | 0.76135 | -- | -- | -- |
| mp_standard | is_gap_direct | V7_Router | 999 | 0.731157 | -- | -- | -- |
| mp_composition_ood | volume | LLM_Prop | 500 | 216.02 | 472.523 | 0.714258 | 40.2607 |
| mp_composition_ood | volume | matched_no_rag_control | 500 | 218.738 | 480.716 | 0.704264 | 39.1821 |
| mp_composition_ood | volume | V7_Router | 500 | 190.592 | 418.551 | 0.775806 | 33.5556 |
| mp_composition_ood | band_gap | LLM_Prop | 500 | 1.1579 | 1.72742 | -0.800176 | 0.740081 |
| mp_composition_ood | band_gap | matched_no_rag_control | 500 | 1.1579 | 1.72742 | -0.800176 | 0.740081 |
| mp_composition_ood | band_gap | V7_Router | 500 | 1.1579 | 1.72742 | -0.800176 | 0.740081 |
| mp_composition_ood | is_gap_direct | LLM_Prop | 500 | 0.67285 | -- | -- | -- |
| mp_composition_ood | is_gap_direct | matched_no_rag_control | 500 | 0.705991 | -- | -- | -- |
| mp_composition_ood | is_gap_direct | V7_Router | 500 | 0.674425 | -- | -- | -- |
| mp_structural_stress | volume | LLM_Prop | 500 | 238.736 | 485.373 | 0.680238 | 59.4463 |
| mp_structural_stress | volume | matched_no_rag_control | 500 | 241.117 | 492.762 | 0.670429 | 51.6325 |
| mp_structural_stress | volume | V7_Router | 500 | 210.512 | 432.379 | 0.746251 | 44.6571 |
| mp_structural_stress | band_gap | LLM_Prop | 500 | 1.39581 | 1.95583 | -0.821392 | 1.104 |
| mp_structural_stress | band_gap | matched_no_rag_control | 500 | 1.39581 | 1.95583 | -0.821392 | 1.104 |
| mp_structural_stress | band_gap | V7_Router | 500 | 1.39426 | 1.95555 | -0.820877 | 1.104 |
| mp_structural_stress | is_gap_direct | LLM_Prop | 500 | 0.597242 | -- | -- | -- |
| mp_structural_stress | is_gap_direct | matched_no_rag_control | 500 | 0.712196 | -- | -- | -- |
| mp_structural_stress | is_gap_direct | V7_Router | 500 | 0.584952 | -- | -- | -- |
| jarvis_standard | volume | LLM_Prop | 200 | 66.7118 | 145.27 | 0.356199 | 29.9836 |
| jarvis_standard | volume | matched_no_rag_control | 200 | 66.72 | 143.705 | 0.369996 | 29.9065 |
| jarvis_standard | volume | V7_Router | 200 | 57.9929 | 136.981 | 0.427571 | 29.0444 |
| jarvis_composition_ood | volume | LLM_Prop | 200 | 38.7434 | 90.5057 | -0.455018 | 14.7801 |
| jarvis_composition_ood | volume | matched_no_rag_control | 200 | 39.6567 | 92.6682 | -0.525378 | 16.1655 |
| jarvis_composition_ood | volume | V7_Router | 200 | 32.4233 | 70.4711 | 0.117857 | 13.0213 |
| jarvis_structural_stress | volume | LLM_Prop | 200 | 331.951 | 423.686 | -3.35891 | 262.41 |
| jarvis_structural_stress | volume | matched_no_rag_control | 200 | 336.627 | 429.952 | -3.48879 | 271.299 |
| jarvis_structural_stress | volume | V7_Router | 200 | 267.793 | 330.235 | -1.64811 | 224.871 |

## Eş-girdili kontrole göre etki ve belirsizlik

| Küme | Hedef | MAE kazanımı % / AUC farkı | Noktasal CI95 | Holm-W p | Holm-t p | Holm-AUC p |
|---|---|---:|---|---:|---:|---:|
| mp_standard | volume | 11.7367 | [7.84012, 15.4204] | 1.62146e-51 | 2.24942e-11 | -- |
| mp_standard | band_gap | 0.15147 | [-0.0957169, 0.423649] | 1 | 1 | -- |
| mp_standard | is_gap_direct | -0.0301929 | [-0.0658468, 0.00386382] | 1.84172e-16 | 0.00118586 | 1 |
| mp_composition_ood | volume | 12.8676 | [11.9133, 13.7354] | 2.06108e-34 | 5.04078e-20 | -- |
| mp_composition_ood | band_gap | 0 | [0, 0] | 1 | 1 | -- |
| mp_composition_ood | is_gap_direct | -0.0315663 | [-0.091714, 0.0261887] | 1 | 1.99148e-10 | 1 |
| mp_structural_stress | volume | 12.6929 | [11.566, 13.8642] | 1.57627e-30 | 2.80365e-23 | -- |
| mp_structural_stress | band_gap | 0.110872 | [0.0148346, 0.229649] | 1 | 1 | -- |
| mp_structural_stress | is_gap_direct | -0.127243 | [-0.17522, -0.0792739] | 1 | 1.74378e-08 | 0.085957 |
| jarvis_standard | volume | 13.0802 | [9.19053, 17.1747] | 5.36997e-14 | 2.91086e-10 | -- |
| jarvis_composition_ood | volume | 18.2401 | [13.8887, 21.7292] | 1.7955e-13 | 0.00121336 | -- |
| jarvis_structural_stress | volume | 20.4481 | [18.8152, 21.9595] | 1.33327e-25 | 3.73025e-21 | -- |

Komşu LLM-Prop band-gap/direct eğitim tahminleri mevcut olmadığından bunları uydurmadım. Yerel residual, gerçek komşu hedefi eksi sorgunun mevcut temel tahminidir. Yeni LLM, embedding, yapı eşleştirme veya indirme çalıştırmadım.

Tüm CI95, Holm-Wilcoxon/paired-t ve AUC permutation sonuçlarını evaluation.json içine yazdım. Wilcoxon/t testleri sınıflandırmada Brier, regresyonda mutlak hata farklarını sınar; AUC farkı için ayrı permutation testi kullandım. Pozitif kazanım veya 165,05 Å³ RMSE eşiğine ulaşmayı seçim koşulu yapmadım.

Önceki danışman raporunu bu koşunun `FRIDAY_ADVISOR_REPORT_before_v7.md` dosyasında korudum.
