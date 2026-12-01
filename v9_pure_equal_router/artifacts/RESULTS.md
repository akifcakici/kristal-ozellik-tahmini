# V9 — Eşit Girdili Saf Metin RAG-Router

Retrospektif değerlendirme; V7/V8 ek girdili ablation, matematiksel üst sınır değil.

| Küme | Hedef | LLM-Prop | V9 | Hata azalması % | Holm-W p |
|---|---|---:|---:|---:|---:|
| mp_standard | volume (MAE) | 62.0254 | 62.0254 | 0 | 1 |
| mp_standard | band_gap (MAE) | 0.659401 | 0.659376 | 0.00372142 | 0.00497461 |
| mp_standard | is_gap_direct (Brier) | 0.119635 | 0.0972253 | 18.7319 | 0.720183 |
| mp_composition_ood | volume (MAE) | 215.988 | 215.988 | 0 | 1 |
| mp_composition_ood | band_gap (MAE) | 1.1579 | 1.1579 | 0 | 1 |
| mp_composition_ood | is_gap_direct (Brier) | 0.21587 | 0.209506 | 2.94805 | 0.0682887 |
| mp_structural_stress | volume (MAE) | 238.681 | 238.681 | 0 | 1 |
| mp_structural_stress | band_gap (MAE) | 1.39581 | 1.39581 | -0.000254653 | 1 |
| mp_structural_stress | is_gap_direct (Brier) | 0.268706 | 0.242895 | 9.60563 | 1 |
| jarvis_standard | volume (MAE) | 66.7669 | 66.7669 | 0 | 1 |
| jarvis_composition_ood | volume (MAE) | 38.7434 | 38.7434 | 0 | 1 |
| jarvis_structural_stress | volume (MAE) | 331.945 | 331.945 | 0 | 1 |

Sınıflama kazanımı Brier azalmasıdır; ROC-AUC yüzdesi değildir. Negatif değer kötüleşmedir.

Her uzman, sabit kontroller, üç hedefte router kararları, tüm CI95 ve testler evaluation.json içindedir.

V9 sayılarının V8 kadar iyi olması beklenmez veya zorlanmaz. Geometri avantajı kaldırılmıştır.
