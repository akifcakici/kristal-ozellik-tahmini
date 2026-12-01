# Kaynak kontrollü seçim: doğrulanmış araştırma bulguları

**Güncel ana sonuç:** Kör band aralığı doğrulamasında önceden kayıtlı birincil üstünlük koşulu sağlanmadı. En güçlü tekil uzmana ve kaynak ağırlıklı sabit karışıma karşı düzeltmeli üstünlük gösterilemedi.

Hocanın istediği karşılaştırma aynı uzman tahminleri, aynı dış katlar ve güçlü sabit kontrollerle genişletildi. Yeni mekanizma yerel yetkinlik kanıtı, girdi desteği ve kaynakları dışarıda bırakan iç kabul kontrolü içeriyor. Yeterli kanıt yoksa uzman değişimi yapmıyor.

## Bileşim ayrımlı ana geliştirme paneli

| Hedef | N | Ölçüt | En iyi tekil uzman* | Satır ağırlıklı sabit | Önceki seçici | Yeni seçim sistemi | Dinamik satır |
|---|---:|---|---:|---:|---:|---:|---:|
| volume | 3627 | MAE | 122.628018 | 122.628018 | 119.904403 | 122.628018 | 0 |
| band_gap | 3027 | MAE | 0.709816 | 0.697230 | 0.632309 | 0.599818 | 894 |
| is_gap_direct | 2938 | ROC_AUC | 0.740299 | 0.785727 | 0.782002 | 0.809505 | 632 |

*Bu sütundaki en iyi tekil uzman puanlama etiketlerinden yalnız tanı amacıyla bulunur. Seçici, eğitim verisinde seçilen uzmanla da karşılaştırılır; değerlendirme etiketi kararına girmez.

Band aralığı ve doğrudanlık ana panelde bütün 11 karşılaştırmada pozitif düzeltmeli alt sınır ve Holm p < 0,05 koşulunu sağladı. Bu, daha önce sonuçları görülmüş geliştirme verisindeki, sabit kat tahminlerine koşullu bulgudur; bağımsız dış test başarısı değildir. Hacimde dinamik etkinlik sıfırdır; sistem LLM-Prop düzeyindeki sabite dönmüştür.

| Hedef | Yeni sistemin satır sabitine göre kazancı [CI %95] | Önceki seçiciye göre kazancı [CI %95] |
|---|---|---|
| volume | 0.000000 [0.000000, 0.000000] | -2.723615 [-3.310372, -2.162721] |
| band_gap | 0.097412 [0.081102, 0.114021] | 0.032491 [0.014263, 0.050765] |
| is_gap_direct | 0.023778 [0.016259, 0.031330] | 0.027504 [0.014137, 0.041061] |

Pozitif kazanç regresyonda MAE azalması, ikili hedefte AUC artışıdır. Yukarıdaki aralıklar noktasaldır. Panel başına 11 karşılaştırma için düzeltilmiş alt sınırlar ve p değerleri JSON içindedir. Hedefler ve paneller arasında ortak doğrulayıcı bir iddia kurulmaz.

## Aktarım sonuçları ve başarısızlıklar

| Hedef / dış kaynak | Ölçüt | En iyi tekil uzman* | Satır sabiti | Önceki seçici | Yeni sistem | Dinamik satır |
|---|---|---:|---:|---:|---:|---:|
| volume / aflow | MAE | 122.504558 | 122.504558 | 120.243802 | 122.504558 | 0 |
| volume / jarvis | MAE | 145.818599 | 145.818599 | 142.989997 | 145.818599 | 0 |
| volume / mp | MAE | 117.748452 | 119.629588 | 190.566594 | 132.242909 | 461 |
| band_gap / aflow | MAE | 0.692697 | 0.882337 | 0.895725 | 0.882337 | 0 |
| band_gap / mp | MAE | 0.710898 | 0.705779 | 0.714334 | 0.705779 | 0 |
| is_gap_direct / aflow | ROC_AUC | 0.664352 | 0.690394 | 0.651620 | 0.690394 | 0 |
| is_gap_direct / mp | ROC_AUC | 0.744703 | 0.756668 | 0.751409 | 0.756668 | 0 |

Kaynak değişimi bütünüyle çözülmedi. MP dışarıda tutulduğunda hacim MAE’si yaklaşık 190,57’den 132,24’e düşse de LLM-Prop’un yaklaşık 117,75 hatasının gerisindedir. AFLOW dışarıda tutulduğunda band aralığında sabit geri dönüş Hybrid uzmanından kötüdür. Sabite geri dönmek, her tekil uzmandan daha iyi olmayı garanti etmez.

## Kör dış doğrulama

Önceden kilitlenmiş 400 AFLOW kristalinin band aralığı değerlendirmesi tamamlandı.

| Yöntem | MAE (eV) |
|---|---:|
| LLM-Prop | 1.310344 |
| En iyi tekil uzman (hybrid, yalnız tanı) | 0.628222 |
| Satır ağırlıklı sabit | 0.729040 |
| Kaynak ağırlıklı sabit | 0.646084 |
| Önceki dondurulmuş dinamik aday | 0.609125 |
| Birincil kaynak kontrollü seçim | 0.623514 |

Önceden kayıtlı bütün karşılaştırmalarda üstünlük koşulu: **sağlanmadı**. Dinamik müdahale sayısı: 65. Hiçbir uzman/eşik/kohort sonuçtan sonra seçilmedi veya değiştirilmedi.

Bu doğrulama yalnız band aralığını kapsar. Formül-görülmüş ve görülmemiş tabakalar ayrıdır; tamamen yeni kimya veya diğer hedeflerde bağımsız üstünlük iddiası yapılamaz.

| Önceden kayıtlı karşılaştırma | MAE kazanımı [CI %95] | Düzeltilmiş tek yönlü alt sınır | Holm p |
|---|---|---:|---:|
| hybrid | 0.004708 [-0.015007, 0.024664] | -0.021650 | 0.913616 |
| source_static | 0.022570 [0.000486, 0.044915] | -0.006330 | 0.114690 |
| previous_selected | -0.014389 [-0.050652, 0.021348] | -0.061782 | 0.913616 |

Önceki dondurulmuş dinamik adayın daha düşük noktasal hatası ikincil sonuçtur; etiketler görüldükten sonra birincil kazanan olarak seçilmez. Bu kohort ileride yeni bir mekanizma tasarlamakta kullanılırsa, o yeni mekanizma için geliştirme verisidir; yeniden bağımsız test diye kullanılamaz.

### Karar ve örtüşme denetimi

65 müdahalenin 27 tanesi hatayı azalttı, 38 tanesi artırdı. Müdahale yapılmayan 335 satır dondurulmuş sabit uzmanla aynı kaldı. Bu döküm puanlama sonrası betimsel denetimdir; seçim kuralını değiştirmek için kullanılmadı.

400 benzersiz kimlik, 400 benzersiz maskeli metin ve 396 bileşim kümesi doğrulandı. 200+200 tabaka, 125098 TRAIN kaydıyla yeniden kontrol edildi. Geliştirme bileşimi/kimliği örtüşmesi sıfır; korunmuş tarama kayıtlarında final girdiler için pozitif yapı eşleşmesi yok. Bu kontrol kayıtları okudu; yapı eşleştiricisini yeniden çalıştırmadı.

## Tekrar üretim ve doğrulama

- Yeni geliştirme çalışmasının 241 kaynak hash’i ve 22 dış kat kilidi doğrulandı.
- Yerel yetkinlik/istatistik için dokuz, kör etiket kapıları için beş test geçti; test girdileri araştırma sonuçlarından ayrı sentetik yazılım fixtürleridir.
- Bütün eski deneyler ve önbellekler korundu. Yeni çalışma kaynakları ve çıktı dizinleri ayrıdır.

Yöntem: [Kaynak kontrollü seçim](SOURCE_GUARDED_SELECTION.md). Komut: `.\.venv\Scripts\python.exe -X utf8 -B audit_competence_study.py`.
