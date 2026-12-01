# Araştırma durumu — 23 Kasım 2026

Hocanın sorusu: Dinamik uzman seçimi gerçekten her tekil uzmana ve sabit karışıma göre avantaj sağlıyor mu?

Gerçek, önceden üretilmiş maskeli metin uzman tahminleriyle iki ayrı kilitli geliştirme deneyi tamamlandı. Hacim ve band aralığında bileşim ayrımlı ana panel olumlu; kaynaklar arasında aktarım sonuçları bu kazanımın genellenebilir olduğunu henüz desteklemiyor. Doğrudanlıkta dinamik sistem güçlü sabit karışımı geçmedi.

Bu sonuçların tamamı retrospektiftir. Yeni kör 400 kristalin etiketleri açılmadı; bağımsız test sonucu yoktur.

## Ana panel: her bileşim dış değerlendirmede bir kez

| Hedef | N | Ölçüt | LLM-Prop | En iyi tekil uzman* | Satır ağırlıklı sabit karışım | İç katlarda seçilen sistem |
|---|---:|---|---:|---|---:|---:|
| volume | 3627 | MAE | 122.628018 | LLM-Prop: 122.628018 | 122.628018 | 119.904403 |
| band_gap | 3027 | MAE | 0.798751 | Hybrid: 0.709816 | 0.697230 | 0.632309 |
| is_gap_direct | 2938 | ROC_AUC | 0.685586 | Structured: 0.740299 | 0.785727 | 0.782002 |

*En iyi tekil uzman burada etiketlerden yalnız tanı amacıyla bulunur. Eğitimde seçilmiş uzman da ana JSON içinde ayrı karşılaştırmadır.

Bu tablo geçmişteki farklı kohort veya kalibrasyonlu hacim tablolarıyla aynı deney değildir. Burada geliştirme/guard ve tarihsel dış kaynak kayıtlarının birleşimi, ham uzman tahminleriyle ele alınmıştır.

## Dinamik katkının kontrolü

Seçicinin eğitim satırlarında ürettiği ağırlıklar ortalanıp her dış değerlendirme kristaline aynı sabit vektör uygulanarak sorguya bağlı ağırlık değişiminin katkısı ayrıca incelendi. Bu ek analiz, ana sonuçlar görüldükten sonra tasarlanmış retrospektif kontroldür.

| Hedef | Dinamik sistem | Sabit ortalama seçici ağırlığı | Satır ağırlıklı sabite göre kazanç [CI %95] | Sabit ortalama ağırlığa göre kazanç [CI %95] |
|---|---:|---:|---|---|
| volume | 119.904403 | 127.865183 | 2.723615 [2.162721, 3.310372] | 7.960781 [7.038474, 8.876813] |
| band_gap | 0.632309 | 0.723729 | 0.064921 [0.048070, 0.081727] | 0.091420 [0.073824, 0.109241] |
| is_gap_direct | 0.782002 | 0.776466 | -0.003725 [-0.017011, 0.008994] | 0.005535 [-0.006812, 0.017538] |

Kazanç regresyonda sabit MAE − sistem MAE, ikili hedefte sistem AUC − sabit AUC olarak tanımlıdır. Pozitif değer sistem lehinedir. Bu aralıklar noktasal bileşim-bootstrap aralıklarıdır; düzeltmeli test ve alt sınırlar JSON kayıtlarında bulunur.

Hacimde ana dış katların tamamı ağaçlarla yumuşak ağırlıklandırmayı seçti; ağaçlarla sert seçim aynı panelde LLM-Prop ile aynı hatayı verdi. Dolayısıyla hacim sonucu sert uzman seçiminin başarısı olarak yazılmamalıdır. Band aralığında doğrusal hata tahminiyle sert/yumuşak seçim iç katlarda seçildi. Doğrudanlıkta bir dış katta sabit karışıma geri dönüldü.

## Kaynak değişimindeki olumsuz sonuçlar

| Hedef / dışarıda tutulan kaynak | Ölçüt | En iyi tekil uzman* | Satır ağırlıklı sabit | Seçilen sistem |
|---|---|---:|---:|---:|
| volume / aflow | MAE | 122.504558 | 122.504558 | 120.243802 |
| volume / jarvis | MAE | 145.818599 | 145.818599 | 142.989997 |
| volume / mp | MAE | 117.748452 | 119.629588 | 190.566594 |
| band_gap / aflow | MAE | 0.692697 | 0.882337 | 0.895725 |
| band_gap / mp | MAE | 0.710898 | 0.705779 | 0.714334 |
| is_gap_direct / aflow | ROC_AUC | 0.664352 | 0.690394 | 0.651620 |
| is_gap_direct / mp | ROC_AUC | 0.744703 | 0.756668 | 0.751409 |

Özellikle MP kaynağı bütünüyle dışarıda tutulduğunda hacimde büyük kötüleşme var. AFLOW dışarıda tutulduğunda band aralığı seçicisi Hybrid uzmanının gerisinde kalıyor. Ana paneldeki olumlu sonuçlara dayanarak bu başarısızlıklar gizlenemez. Kaynak aktarımının etkin örnek sayısı ve eğitim dağılımı da değişmektedir; paneller birleştirilmez.

## Doğrulama ve yeniden üretim

- Ana çalışma: 212 kaynak hash’i, 22 dış kat tahmin kilidi; 10 değerlendirme paneli.
- Altı birim testi: etiket/kaynak/kimliğin çıkarıma girmesinin reddi, bileşim ayrımı, geri dönüş, ağırlıkların geçerliliği ve AUC bağlarının hesaplanması.
- Ek kontrol: ayrı protokol, aynı dış katlar ve ayrı tahmin/puanlama kilitleri.
- Üç hedefin araştırma modeli, aynı iç seçim kuralıyla geliştirme verisinde eğitilip kilitlendi.
- İndirme, yeni LLM veya embedding çıkarımı yapılmadı; tarihsel modeller/sonuçlar yeniden yazılmadı.

| Hedef | Kilitlenmiş aday yöntemi |
|---|---|
| volume | tree_soft |
| band_gap | linear_soft |
| is_gap_direct | tree_soft |

Model kilidi bağımsız başarı kanıtı değildir. Modeller araştırma adayları olarak saklanır; kaynak aktarımı sorunları sürmektedir.

## Sonraki bilimsel adım

Kaynak değişimini hesaba katan bir kabul/geri dönüş mekanizması geliştirme verisinde araştırılmalı. Yeni mekanizma mevcut kör kümeye uygulanacaksa, tüm tekil uzmanlar ve güçlü sabit kontrollerle birlikte karşılaştırma protokolü etiketler açılmadan önce ayrıca kaydedilmeli. Önce girdi/model kilidi, ardından bütün tahminler ve SHA-256 kilidi, en son etiket açma ve puanlama uygulanmalıdır.

Kaynak aktarımındaki bu sınırlar çözülmeden çalışmayı genel üstünlük iddiasıyla makaleye dönüştürmek için erken. Mevcut bulgu daha dardır: aynı kaynakları paylaşan, bileşim ayrımlı geliştirme panelinde dinamik ağırlıklandırma iki regresyon hedefinde fayda gösterdi; bağımsız ve kaynaklar arası genelleme henüz gösterilmedi.

Yöntem ve komutlar: [Dinamik uzman seçimi](DYNAMIC_EXPERT_SELECTION.md).
