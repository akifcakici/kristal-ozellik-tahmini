# Aşama 5 — donmuş politikayla değerlendirme tahmini

İlk dört aşama ve bütün eski kodlar değişmeden kalır. `run_v8_stage5.ps1`
yalnız tahmin üretir, query gerçek hedeflerini açmaz ve skor hesaplamaz.
Ollama açık olmalıdır. Eksik HyDE sayısına göre saatler sürebilir. Asistan
bu komutu veya testleri çalıştırmadı; kullanıcı çalıştıracaktır.

## Sabit kapsam

Yalnız önceki yapı denetiminde kabul edilmiş 2.599 kimlik: MP 999+500+500,
JARVIS 200+200+200. ID'ler train ve 848 geliştirme kristaliyle ayrık kalır.
Yeni StructureMatcher koşusu, kaynak havuz taraması, etiket tabanlı seçim,
örnek azaltma veya eşik değişimi yapılmaz. Bunlar daha önce incelenmiş
kümelerdir; bağımsız/untouched nihai doğrulama olarak sunulmaz.

MP'de üç hedef, JARVIS'te mevcut protokoldeki yalnız hacim değerlendirilir.
JARVIS için band-gap veya direct/indirect etiketi/tahmini üretilmiş gibi
gösterilmez. Ortak retrieval fonksiyonunun TRAIN hedeflerinden hesapladığı
kullanılmayan elektronik adaylar dışarı aktarılmaz.

## Dondurulmuş kararlar

- Hacim: gerçek hard router; her kristalde tek uzmanın çıktısı seçilir.
- Band-gap: validation'da en iyi sabit uzman olarak LLM-Prop.
- Direct/indirect: altı uzmanın sabit eşit ağırlıklı birleşimi.

Her uzman tek başına, en iyi sabit uzman, eşit birleşim, öğrenilmiş seçicinin
tanısal çıktısı ve fiilen seçilmiş politika ayrıca kaydedilir. Böylece sabit
birleşim başarısı gerçek koşullu uzman seçimiyle karıştırılamaz. Testte daha
iyi görünen alternatif yeni politika olarak otomatik devreye alınmaz.

## Önbellek ve dürüstlük

Var olan kohort Qwen hipotezleri ve embeddingleri metin hashleri, kimlik,
model/revision ve kaynak digest eşleştiğinde yeniden kullanılır. Eksiklerde
yeni gerçek çağrılar yalnız V8'in yeni cache'ine yazılır. Query dense,
LLM-Prop ve train Structured modelleri yeniden hesaplanmaz. Yeni hipotezler,
geliştirmede kullanılan aynı Qwen digest ve aynı yerel MiniLM modelini
kullanır. Boş hipotez kural tabanlı cümleyle doldurulmaz.

Her yanıt/vektör SQLite'a commit edilir; her kristalin altı uzman çıktısı ve
donor ID'leri ayrı JSON ile checkpoint edilir. Kesilince aynı komut devam
eder. Tamamlanmış kohort ve final kilit SHA256 ile doğrulanır. Eski önbellek
ve politikaların değişmediği son kez kontrol edilir.

Query hedefleri bu aşamada açılmasa da geçmiş deneylerde görülmüştür:
bu süreç kod düzeyinde tahmin/puanlama ayrımı sağlar, geçmiş maruziyeti silmez.
Etiket yolları ve tarihsel hashleri yalnız sonraki puanlama için kaydedilir.

Çıktı: `artifacts/evaluation_predictions/all_predictions_frozen.json`, altı
kohortun `*_predictions.npz` dosyaları, donor kayıtları ve routing_counts.json.
Sonraki aşama ayrı süreçte bu kilidi doğrulayıp gerçek metrikleri hesaplar.
