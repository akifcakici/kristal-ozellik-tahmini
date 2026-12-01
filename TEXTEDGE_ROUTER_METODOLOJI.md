# TextEdge için ölçeklenebilir router uyarlaması

Bu modül LLM-Prop'u bir RAG yöntemi gibi göstermiyor. LLM-Prop, kristal açıklamasından özellik tahmini yapan denetimli bir T5-encoder modelidir. Router içindeki görevi, veritabanında cevabı olmayan yeni bir kristal için tahmin uzmanı olmaktır.

## Neden 145 bin LLM çağrısı yapılmıyor?

TextEdge'nin 144.931 kullanılabilir kaydı bir defa, parça parça okunarak indekslenir. Exact alanlar ve sayısal özellikler SQLite tablosuna; açıklamalar FTS indeksine yazılır. Vektör embeddingleri sonraki aşamada toplu batch olarak ve bir kez hesaplanacaktır. Kullanıcı sorgusu geldiğinde yalnız küçük bir aday kümesi getirilir. HyDE ancak semantic, comparison, cross-property veya multi-hop sorgusunda ve ilk retrieval kanıtı yetersizse çağrılır. Böylece maliyet kristal sayısıyla değil, gerçek sorgu sayısıyla büyür.

## Yöntemlerin görevleri

- Structured: material_id ile kesin özellik araması ve sayısal aggregation.
- Graph: karşılaştırma, cross-property ve multi-hop ilişkileri.
- Hybrid: açıklama metninde lexical ve vektör kanıtını birleştirme.
- Vector: anlamsal benzer kristalleri getirme.
- HyDE: kısa varsayımsal belgeyle zor semantik sorguyu genişletme; varsayımsal metin kanıt değildir.
- LLM-Prop: yalnız indeks dışı kristalin band gap, volume ve diğer yayımlanmış hedeflerini tahmin etme.

## Bilimsel güvenlik

Train/validation/test ayrımı indeks katmanında korunur. Test etiketleri router kalibrasyonunda kullanılmaz. Router planı sadece soru metni, material_id varlığı, istenen özellikler, yöntem kanıt tamlığı ve validation üzerinde önceden ölçülmüş güven değerlerini kullanabilir. Expected değer, yöntemin doğru/yanlış etiketi ve oracle seçimi çalışma anında yasaktır.

İlk teslimde farklı cevap veren yeni bir yöntemin mevcut güvenli cevabı değiştirmesi kapalıdır. Böyle bir kural yalnız validation kümesinde, önceden belirlenmiş metrikte ve güven aralığıyla kazanç gösterirse açılacaktır. Test kümesi yalnız bir defa nihai değerlendirme için kullanılacaktır.

## İlk train-only retrieval ablation'ı

İlk ucuz challenger olarak validation açıklaması/formülünden yalnız train kayıtlarını getiren 8-komşulu lexical kNN kuruldu. Tam validation koşusu 38,5 saniyede tamamlandı. Sonuçları band gap için 0,550 eV MAE, volume için 303,97 Å³ MAE ve is-gap-direct için 0,677 ROC-AUC oldu; üçü de LLM-Prop tabanından kötüydü. Aynı formül bulunan alt grupta ve düşük komşu varyansı eşiklerinde de toplam MAE iyileşmedi. Bu nedenle lexical kNN routerda etkinleştirilmedi. Bu negatif sonuç korunur; yalnız bazı sorularda daha iyi olması oracle bilgisiyle runtime seçimine çevrilmez.

## Resmî veri paketinde doğrulanan şema farkı

Nature makalesi altı hedefi (band gap, volume, is-gap-direct, formation energy per atom, energy per atom ve energy above hull) açıklıyor. Buna karşılık resmî TextEdge v1 indirmesindeki CSV'lerde yalnız ilk üç hedef yayımlanmış durumda. Örnek CSV `structure`, tam CSV ise `cif_structure` sütun adını kullanıyor. Veri katmanı iki yapı sütununu da destekler ve bulunmayan üç hedefi denetim raporunda açıkça eksik gösterir; bu alanlar doldurulmuş gibi kabul edilmez.

Resmî checkpointler, güncel resmî `T5Predictor` sınıfında bulunmayan eski RNN/CNN/FC ağırlık anahtarları da içeriyor. Resmî evaluation kodu `strict=False` kullandığı için bunları sessizce yok sayıyor. Yeni inference katmanı yalnız bu belgelenmiş eski anahtarları allowlist ile yok sayar ve sonuç manifestine yazar; aktif T5 encoder veya linear regressor anahtarı eksikse çalışmayı durdurur.

Band-gap checkpoint pilotunda bir başka metadata farkı doğrulandı: makale ve güncel kod z-score'u varsayılan olarak anlatsa da yayımlanan band-gap checkpoint çıktısı min-max geri ölçeklemeyle anlamlı sonuç veriyor. Normalizasyon yöntemi artık komut satırı parametresi ve sonuç manifesti alanıdır. Seçim yalnız validation splitinde yapılır; test sonucuna bakılarak değiştirilmez.

Tam CSV'lerde `volume` ve `is_gap_direct` hedeflerinde train için 33, validation için 5 ve sızıntı-temiz test için 2 eksik etiket bulunuyor. Normalizasyon istatistikleri yalnız mevcut train etiketlerinden hesaplanır; metrik yalnız etiketi mevcut evaluation satırlarında hesaplanır. Toplam tahmin satırı, metrikte kullanılan satır ve dışlanan eksik etiket sayısı ayrı raporlanır.

## Önceki prediction tabanı

Validation iki deterministik hash yarısına ayrıldı. İlk yarıda birleşim ağırlıkları seçildi; ikinci yarıda eşleştirilmiş holdout kontrolü yapıldı. Politika test açılmadan önce JSON ve girdi hashleriyle donduruldu. Leakage-clean testte band-gap MAE 0,26423'ten 0,25762 eV'ye düştü; bootstrap %95 iyileşme aralığı 0,00428–0,00887 eV oldu. `is_gap_direct` ROC-AUC 0,80939'dan 0,85688'e yükseldi; iyileşme aralığı 0,03829–0,05707 oldu. Volume için validation güven aralığı sıfırı içerdiğinden retrieval etkinleştirilmedi ve test MAE 56,78055 Å³ olarak tabanla aynı bırakıldı.

## Indexed QA router sonucu

Eksik etiketi `False` veya `NaN` altın cevap olarak kullanan ilk benchmark üretim hatası giderildi. Ancak indexed-QA benchmarkındaki toplu `%94,83` değeri ana araştırma sonucu değildir: 600 test sorusunun 500'ü, hedef değeri aynı veritabanında bulunan kesin lookup/aggregation/relation sorgularıdır. Bu sonuç yalnız veritabanı sorgu doğruluğunu gösterir ve görülmemiş kristal özellik tahminiyle karşılaştırılmaz.

HyDE yalnız dense mesafesi validation'da dondurulan eşiği aştığında veya sparse retrieval aday bulamadığında çalışır. Varsayımsal belge cevap kanıtı değildir; token sınırında kesilmiş JSON içindeki kullanılabilir metin de retrieval sorgusuna dönüştürülür. HyDE belgesi ve özgün kristal açıklamasının train-only dense sıralamaları RRF ile birleştirilir. Tamamen boş üretimde HyDE adayı bulunmaz; diğer uzmanlar çalışmaya devam eder.

## Beş uzmanlı prediction router

Yeni router makalenin gerçek görevinde Vector RAG, Hybrid RAG, HyDE RAG, Relation-Graph RAG ve Structured ML adaylarını birlikte değerlendirir. Her retrieval uzmanı LLM-Prop ile validation'da kalibre edilen bir tahmin adayı üretir. Etiket görmeyen güven özelliklerinden aday hata tahmini yapan kapı modeli yalnız validation calibration yarısında eğitilir; diğer validation yarısında güvenli tabanı istatistiksel olarak geçmeyen rota kapalı kalır. Test etiketleri politika, eşik veya ağırlık seçiminde kullanılmaz.
