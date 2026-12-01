# AFLOW dış testi: LLM-Prop ve RAG-Router

Bu ayrı karşılaştırma, AFLOW geliştirme sonuçlarından sonra ve 180 son test etiketi açılmadan önce kayda alındı. İki yöntem aynı maskeli kristal betimini kullandı. Son test etiketleri, tüm tahminler kilitlendikten sonra alındı. Önceki, ek karşılaştırmaları olan protokoldeki veto değişmedi.

| Hedef | N | Ölçüt | LLM-Prop | RAG-Router | Router lehine fark | %95 GA | Düzeltilmiş alt sınır |
|---|---:|---|---:|---:|---:|---|---:|
| volume | 180 | mae | 122.50456 | 113.03126 | 9.47330 | [5.22619, 14.25836] | 4.91835 |
| band_gap | 180 | mae | 1.44462 | 0.66523 | 0.77939 | [0.56112, 1.00166] | 0.54286 |
| is_gap_direct | 91 | roc_auc | 0.57523 | 0.68519 | 0.10995 | [-0.07635, 0.29216] | -0.09140 |

Üstünlük yalnız üç hedef için düzeltilmiş alt sınır sıfırın üzerindeyse ilgili hedefte desteklenir. R², RMSE, MedAE, Brier ve müdahale sayıları JSON dosyasındadır.
Direct/Indirect yalnız pozitif bant aralığı ve açık tür etiketi bulunan kristalleri kapsar. Bileşim bazlı yapısal ayrıklık denetimi kayıtlı kaynaklarla sınırlıdır.
