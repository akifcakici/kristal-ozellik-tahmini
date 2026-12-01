# Akademik dürüstlük denetimi — 27 Ekim 2026

Bu, kaynak kodu ve mevcut protokol/manifestlerin salt okunur denetimidir.
Bu oturumda hiçbir deney, veri tarama hesabı, çıkarım veya test çalıştırılmadı.
Bu nedenle aşağıdaki bulgular çalışma zamanı yapı eşdeğerliği sertifikası veya
hakem kabulü garantisi değildir. Eski veri, modeller, önbellekler ve sonuçlar korunur.

## Sonuç

**Mevcut v3 için “tamamen kör, her tür sızıntıdan arınmış nihai test” iddiası
desteklenmiyor.** Doğrudan test-hedefiyle yönlendirme saptanmadı; fakat test
geri bildirimiyle mimari geliştirme ve eksik yapı eşdeğerliği denetimi vardır.

| Soru | Statik bulgu | Makale için sonuç |
|---|---|---|
| Test hedefi veya test hatası yönlendirmeye giriyor mu? | `structural`, `meta_features`, `_route`, `hyde_queries` formül/açıklama, gerçek model tahminleri, komşular ve Qwen yanıtlarını kullanıyor. V3 stres seçicisi `usecols` ile hedefleri okumuyor; eğitimde öğrenilmiş hacim tahminini kullanıyor. | Bu yollarda doğrudan hedef sızıntısı saptanmadı. Kodun niyeti, çalışma zamanı kanıtının yerine geçmez. |
| Ham CIF hedef hacmi açığa çıkarabilir mi? | CIF, hücre geometrisini içerir; determinantından hacim hesaplanabilir. Mevcut aktif özellik kodu bunu yapmıyor, fakat eski kör CSV'lerde CIF taşınıyor. | Yayın model girdilerinden CIF tamamen çıkarılır. CIF yalnız ayrı yapı eşdeğerliği denetiminde kullanılır. Açıklamalarda açık hedef değeri içeren satırlar reddedilir. |
| Araştırma problemi gerçekten gelecekte bilinmeyen yapı hacmi mi? | Robocrys açıklamaları atomik yapıdan türetilir; bağ uzunluğu ve koordinasyon gibi geometrik bilgi taşır. | Sonuç, sağlanan yapı açıklamasından özellik kestirimidir. Yalnız formülden, henüz bilinmeyen/gevşetilmemiş bir yapının hacmini ileriye dönük tahmin ettiği iddia edilmemelidir. |
| Komşu havuzu train-only mi? | `semantic_volume_experiment.retrieval_candidates` `DATA/train.csv` ve onun vektör matrisini okuyor. SQLite yardımcılarının genel sorguları önceden tüm splitleri okuyabiliyordu; aktif eski predictor ise `split='train'` filtresi kullanıyordu. | Genel yardımcı varsayılanları train ile sınırlandırıldı. Yeni benchmark indeks sırasını ve kaynak hashlerini de doğrular. |
| Farklı ID altında aynı yapı dışlandı mı? | Önceki `canonicalize_splits` ve `audit_splits` ID ve normalize açıklamaya bakıyor; CIF/StructureMatcher kullanmıyor. Yaklaşık `prototype_key` de tam yapı eşdeğerliği değildir. | Yapı sızıntısı dışlanmış sayılamaz. Yeni benchmark, bilinen eğitim/validation/geçmiş yapılara karşı atom türlerini koruyan StructureMatcher ile kontrol eder; okunamayan yapıları kabul etmez. |
| V3 test sonuçlarından etkilenmedi mi? | V3, v2 `test`, `confirmation`, `composition_ood` sonuçları görüldükten sonra tasarlandı. `architecture_revision_after_v2_test_feedback=True` bunu zaten kaydediyor. Sayısal hiperparametre seçimi validation'da. | Eski üç küme yalnız geliştirme/regresyon karşılaştırmasıdır. Bunlarda p-değeri/CI verilmesi tekrar kör test haline getirmez. |
| Validation kazanımının CI'ı nihai kanıt mı? | Çok sayıda model/karışım arasından aynı OOF skoruyla kazanan seçiliyor. Guard tanısal. Kazananın OOF bootstrap aralığı bu seçimin iyimserliğini düzeltmiyor. | Validation/OOF tablosu model seçimi içindir; makalenin doğrulayıcı istatistiği yalnız yeni kilitli testte hesaplanır. |
| Daha geniş yeni OOD gerçekten hiç kullanılmamış olabilir mi? | V3 seçicisi yaklaşık 5.062 uygun adayın girdisini eğitimde öğrenilmiş modelle taradı; yalnız seçilen 300'ün etiketi açılmış olsa bile tüm aday havuzu girdi düzeyinde görüldü. | Katı “hiçbir aşamada kullanılmamış” mod bu havuzu da dışlar. Mevcut havuzda yeterli yeni OOD kalacağı varsayılmaz. Sayı yetersizse kod durur; örnek sayısını/sızdırmazlık şartını sessizce gevşetmez. |
| 248,04→231,01 veya %6,87 zorlanıyor mu? | V3 seçicisi gerçek test hatasına göre örnek seçmiyor. 248,04 yalnız tarihsel referans. Önceki geliştirme hedefinin başarı baskısı olduğu deney geçmişinde açık. | Bu iki sayıya uyum garanti edilmez; yeni stres kümesinin gerçek zorluğu ayrıca raporlanır. |
| 51.158 MOF vektörü hacim komşularına dahil mi? | Hayır. Bunlar 20.523 MOF'un ayrı soru-cevap grafı/ad indeksidir. Kristal havuzu 125.098 TextEdge eğitim kaydıdır. Hacim Graph kolu malzeme–element grafıdır. | İki görev ve korpus makalede birleştirilmiş tek kristal indeksi veya aynı GraphRAG deneyi diye sunulmamalıdır. |
| Resmî LLM-Prop ve modellerin geçmişi tamamen kanıtlı mı? | Aktif checkpoint yüklemesi gerçek ve strict. Yerel kaynak train/validation/test listeleri kontrol edilebilir; yayımlanmış ağırlıkların bağımsız eğitim günlüğü veya genel dil modellerinin ön eğitim külliyatı burada yok. | Kamuya açık checkpoint ve Qwen ön eğitim maruziyeti için bilinmezlik açık yazılır; tamamen yeni/temporal dış veri iddiası yapılmaz. |
| Mock veya TF-IDF kaldı mı? | Demo/uyumluluk modüllerinde açık etiketli mock ve TF-IDF yolları var; aktif v2/v3 semantik hat bunları çağırmıyor. | Yayın modu bu eski yolları engeller. Yazılım test fixture'ları araştırma sonucu sayılmaz. |
| Reader cevabı gerçek LLM cevabı mı? | Boş reader için eklenen dar alias→CSD tamamlama graf ilişkisi/kaynak metninden deterministik cevap verir ve `llm_generated=false` yazar. | Böyle tamamlanan cevap LLM üretim başarısı diye sayılmamalıdır; salt Qwen ve tamamlanmış sistem sonuçları ayrı tutulmalıdır. |

## Kodda yapılan korumalar

- SQLite lookup/lexical varsayılanı train-only; yayın modunda tüm-split erişim yasak.
- Eski mock/TF-IDF araştırma yolları yayın modunda hata verir; mevcut demo/testler silinmez.
- Gelecek validation aramalarında ağırlık 0 (gerçek referans) adayı vardır;
  eşit skorda sırf routed-row sayısı artsın diye daha geniş rota seçilmez.
  Mevcut dondurulmuş v3 modeli değiştirilmez veya yeniden eğitilmez.
- Yayın hazırlığı geçmiş kullanım envanterini ve aday kaynaklarını hashler;
  train, validation, guard, v1/v2/v3 çıktı/önbellekleri ve v3 aday taramasını dışlar.
- Yapı kontrolü yalnız normalize CIF hash'iyle sınırlı değildir. Kimyasal
  bileşim grupları içinde StructureMatcher uygulanır; toleranslar protokolde sabittir.
- Politika, normalizasyon, modeller, indeks, kod ve ablation kontrolleri test
  tahmininden önce kilitlenir. Tahmin aşaması etiket sütunlarını okumaz.
- Etiket değerlendirmesi ayrı süreç/aşamadır. Önce bütün kör tahminler
  tamamlanıp hashlenir; sonra tüm yöntemler aynı etiket/ID kesişiminde puanlanır.
- Bileşen ekleme karşılaştırmaları ve validation'da yeniden fit edilen
  leave-channel-out analizleri farklı adlarla raporlanır. Dondurulmuş modele
  sıfır özellik verip bunu gerçek eğitim ablation'ı diye sunma yapılmaz.
- Bootstrap ve eşleştirilmiş testler bileşim kümelerini dikkate alır;
  çoklu karşılaştırma düzeltmesi ve örnek/kompozisyon sayıları kaydedilir.

## Doğrulanmamış ve geri alınamayacak hususlar

Eski test geri bildirimi geri alınamaz. Bir dosyanın adını lockbox yapmak veya
`test_tuned=false` yazmak deneyin körlüğünü kanıtlamaz. Yeni kod eski skorları
geriye dönük temize çıkarmaz. Tam sızdırmazlık/örnek sayısı raporu, kullanıcının
çalıştıracağı hazırlık aşamasında üretilecektir. Katı modda 1.000/500/500 uygun
kayıt bulunamazsa yeni ve bağımsız bir aday kaynağı gerekir; mevcut testin etiketi
bilinmeyen ama daha önce taranmış kısmına “hiç kullanılmamış” denmez.

## Denetim kapsamı ve kaynaklar

Aktif yollar: `semantic_volume_experiment.py`, `stacked_volume_router.py`,
`semantic_sample_audit.py`, `real_prediction_experiment.py`, `semantic_encoder.py`,
`real_mof_vectors.py`, Qwen önbelleği/reader, gerçek LLM-Prop yükleyicisi,
normalizasyon, split/indeks/QA ve değerlendirme yardımcıları ile PowerShell girişleri.
`textedge_router` demo/uyumluluk yolları ayrıca hedef/split/mock sınırları açısından incelendi.
Bu statik inceleme, tüm olası komut kombinasyonlarının dinamik olarak doğrulandığı
veya dış modellerin eğitim geçmişinin yeniden üretildiği anlamına gelmez.

İstatistik varsayımları: [SciPy Wilcoxon](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html).
Yapı eşleştirme ayarları: [pymatgen StructureMatcher](https://pymatgen.org/pymatgen.core.html).
