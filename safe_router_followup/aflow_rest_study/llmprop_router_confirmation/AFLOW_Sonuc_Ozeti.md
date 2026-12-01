# Kristal özellik tahmini: AFLOW dış test sonucu

Donmuş RAG-Router, aynı maskeli kristal betimlerini kullanan resmî LLM-Prop ile 180 AFLOW kristali üzerinde karşılaştırıldı. Bant aralığı ve birim hücre hacminde hata düşüşü, üç hedef için yapılan düzeltmeden sonra da istatistiksel olarak desteklendi. Direct/Indirect ROC-AUC puanı yükseldi, ancak bu hedefte üstünlük doğrulanmadı.

| Hedef | N | LLM-Prop | RAG-Router | Fark | Fark için %95 güven aralığı |
|---|---:|---:|---:|---:|---:|
| Hacim MAE | 180 | 122,50 Å³ | 113,03 Å³ | 9,47 Å³ (%7,73 azalma) | [5,23; 14,26] Å³ |
| Bant aralığı MAE | 180 | 1,4446 eV | 0,6652 eV | 0,7794 eV (%53,95 azalma) | [0,5611; 1,0017] eV |
| Direct/Indirect ROC-AUC | 91 | 0,5752 | 0,6852 | +0,1100 | [-0,0763; 0,2922] |

Direct/Indirect ölçümü, pozitif bant aralığı ve açık tür etiketi bulunan 91 kristalle sınırlıydı (27 direct, 64 indirect). İkincil ölçüt olan Brier hatası 0,2884 → 0,1957 düştü.

Hacimde RMSE 196,16 → 186,40 Å³, bant aralığında 2,2539 → 1,1542 eV oldu.

Karşılaştırma geliştirmeden sonra, AFLOW son test etiketleri açılmadan önce ayrı bir protokol olarak kaydedildi. Önce model ve tahmin dosyaları kilitlendi, sonra gerçek etiketler alındı. Nokta ölçütleri ayrı bir denetimle kilitli tahminlerden yeniden hesaplandı. Güven aralıkları, bileşim grupları üzerinden eşleştirilmiş bootstrap ile hesaplandı.

Bu deney RAG-Router sisteminin toplam katkısını ölçer. Sorguya göre ek düzeltme hacimde 11/180, bant aralığında 73/180 kristalde devreye girdi. Dolayısıyla toplam kazanımın tamamı kristal başına seçim adımına atfedilemez.
