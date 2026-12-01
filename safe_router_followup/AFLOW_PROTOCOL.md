# AFLOW: güvenli seçicinin yeni dış doğrulama protokolü

**Araştırma sorusu:** Koşullu uzman kullanımı, ayrı bir dış veri kaynağında LLM-Prop, geliştirmede seçilen sabit uzman ve eşit ağırlıklı uzman ortalamasından daha iyi sonuç veriyor mu? Test sonucuna bakılarak uzman, eşik veya girdi seçilmez.

## Veri ve sınırlar

- Kaynak: AFLOW ICSD kataloğu, [AFLUX](https://aflowlib.org/documentation/). Gevşetilmiş hücre geometrisi ve atom konumları Robocrys betimine dönüştürülür; LLM-Prop ve beş uzman aynı V9 maskeli sorguyu görür. Atom sayısı ve hücre hacmi model girdisi değildir. AFLOW hedefleri kendi DFT protokolüne aittir; Materials Project ile ölçüm protokolü farkı dış alan değişiminin bir parçasıdır.
- Hedeflerin varlığı AFLUX ile sınanır, ancak değerleri `$` (mute) ile istenmez. Kod beklenmeyen bir alan gelirse aday seçimini durdurur. İlk sayfa ve API yoklamasında görülen diğer kimlikler seçim dışında kalır. Canlı katalog tam bir tarihsel sürüm olarak tanımlanmaz; sorgu, cevap, zaman ve içerik özetleri kaydedilir. Hedef alınırken geometri değişmişse veya hacim girişteki hücreyle uyuşmazsa puanlama durur.
- Geliştirme: **120 validation + 120 guard**. Son test: **300**. Her bölümde eğitimde görülen bileşim, yeni bileşim ve yapısal stres için eşit kota vardır. Bölümler, kaynak bileşim grubunun sabit özetiyle ayrılır; stres, maskeli metnin TRAIN uzunluk eşiğiyle tanımlanır. Bunlar AFLOW nüfus oranları değildir. Kota dolmazsa çalışma durur; eşik veya kota otomatik gevşetilmez.
- Bilinen kimlik ve tam maskeli metin tekrarları reddedilir. Aynı bileşimli yapılar, kayıtlı TRAIN/MP/JARVIS yapı arşivlerine ve önceki AFLOW adaylarına karşı çift yönlü `StructureMatcher` ile denetlenir. Bu kapsam kayıtlı referanslarla sınırlıdır; önceden eğitilmiş modellerin bilinmeyen maruziyetini ortadan kaldırmaz.
- Bant aralığı ve hacim için MAE; direct/indirect için ana ölçüt ROC-AUC, ikincil ölçüt Brier. Direct/indirect, **yalnız pozitif bant aralığı ve açık direct/indirect türü** olan kayıtlar için puanlanır. Metaller indirect sayılmaz. Bu alt küme hedef okunduktan sonra ölçüt kapsamı için kullanılır; aday veya yönlendirme seçmek için kullanılmaz. Her iki sınıf için asgari 10 kayıt yoksa sonuç yetersiz olarak işaretlenir. Kota bir güç garantisi değildir.

## Karar ve deney sırası

1. `prepare`: Kör adayları, veri/uzman kaynaklarını ve referans yapı arşivlerini kilitler.
2. `dev-predict`: Sadece iki geliştirme bölümünde aynı uzman başlıklarını çalıştırır. Hazır resmî LLM-Prop, MiniLM, Qwen ve TRAIN indeksini kullanır; model eğitmez.
3. `dev-freeze`: Yalnız geliştirme etiketlerini ister. Validation bir kural önerir; guard kabul veya veto eder. Veto sonrası başka aday denenmez.
4. `final-predict`: Donmuş politikayla final tahminleri ve üç karşılaştırma yöntemi kaydedilir. Üç hedef de LLM-Prop’a dönmüşse final açılmadan durur: doğrulanacak uzman müdahalesi yoktur.
5. `final-score`: Sadece kilitli AUID’lerin etiketleri istenir. Her hedefte üç karşılaştırma için bileşim kümesi bootstrap alt sınırı hesaplanır. Dokuz önceden belirlenmiş karşılaştırma için tek taraflı Bonferroni düzeltmesi kullanılır. Güven sınırı sıfırın üzerinde olmadıkça üstünlük desteklendi sayılmaz.

`run_aflow_safe_router.ps1` sırasıyla beş aşamayı çalıştırır. `-Phase register` aday indirmeden protokolü kilitler; `-Phase prepare` yalnız kör veri hazırlığını başlatır. Yerel Qwen, model sürümleri ve Robocrys ortamı gereklidir. MP API anahtarı gerekmez. Aday taraması, Robocrys ve gerçek HyDE yeni sorgular için zaman alır. Ayrı çalışma dizini: `aflow_study/`. Eski V9/V10 önbellekleri yazılmaz. Son ölçüm tamamlanırsa `final_evaluation.json` ve danışman incelemesi için `review_summary.md` üretilir.
