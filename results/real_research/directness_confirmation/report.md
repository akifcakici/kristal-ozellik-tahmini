# Üç özellik: sabit sistem ve direct/indirect dış doğrulaması

| Hedef | N | Ölçüt | LLM-Prop | Sistem | Durum |
|---|---:|---|---:|---:|---|
| volume | 1191 | MAE | 123.911838 | 118.048482 | Destekleniyor |
| band_gap | 1200 | MAE | 1.389861 | 0.665488 | Destekleniyor |
| is_gap_direct | 644 | ROC-AUC | 0.557602 | 0.604885 | Desteklenmedi |

Direct/indirect AUC kazanımı: 0.047283; %95 GA [-0.018290, 0.112637]; üç hedef için düzeltilmiş tek yönlü alt sınır -0.023893.

| Yöntem | ROC-AUC | Brier | Accuracy | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|
| llmprop | 0.557602 | 0.258734 | 0.728261 | 0.522315 | 0.111675 |
| llmprop_calibrated | 0.557602 | 0.198901 | 0.574534 | 0.546294 | 0.385650 |
| graph | 0.604885 | 0.211503 | 0.725155 | 0.563570 | 0.289157 |
| system | 0.604885 | 0.192359 | 0.684783 | 0.586018 | 0.390390 |

Üç hedefin LLM-Prop koşulu: **henüz sağlanmadı**.
Hacim ve band aralığı önceki kilitli değerlendirmelerden, direct/indirect yeni etiket körü kohorttan alınmıştır. Örnek sayıları farklıdır.
Direct/indirect başlığı geliştirmede seçilen sabit Graph uzmanı ve kalibrasyonu kullanır; bu başlıkta dinamik katkı iddia edilmez.
Doğrudanlık yalnız pozitif band aralığı ve açık tür etiketi bulunan kayıtları kapsar. Hacim Å³, band aralığı eV birimindedir.

İlk hedef 1600 girdiydi. Kayıtlı 26181 adayın tamamı tarandı ve bulunan 1199 uygun kristalin tamamı, hedef etiketleri açılmadan önce değerlendirmeye alındı. Doğrudan/dolaylı ölçütlerinin örnek sayısı, pozitif band aralığı ve açık sınıf etiketi koşullarını karşılayan alt kümeye aittir.
