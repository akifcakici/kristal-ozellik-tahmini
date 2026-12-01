# Gerçek semantik araştırma hattı

## Güncel sürüm: v3 stacked router

`run_real_research.ps1` artık `semantic_volume_experiment.py --stacked` yolunu
kullanır. Mevcut v2 Qwen yanıtları, yoğun vektörler, komşuluk tahminleri ve
eğitilmiş uzmanlar korunur; yeni politika ve sonuçlar
`results/real_research/semantic_v3/` altına yazılır. Eski v2 testleri sonuçları
görüldüğü için yeni çalışmada karşılaştırma kümeleri olarak adlandırılır.

Yeni katman; semantik vektörleri, Graph/Vector/HyDE komşuluklarını, yapısal
özellikleri ve gerçek residual uzmanlarını birlikte kullanır. Qwen kararları
sert veto yerine öğrenilen güvenilirlik özellikleridir. Beş katlı örnek dışı
tahminlerle validation taraması yapılır; ayrı guard kümesi tanısal raporlanır.
Band-gap ve direct/indirect hesapları önceki sabit kuralları korur.

Ek 300 örneklik yeni stres kümesi, eğitimde görülmeyen bileşimlerden seçilir.
Üst hacim çeyreği, yalnız eğitim verisiyle öğrenilmiş modelin tahminiyle
belirlenir; gerçek test hacmi veya baseline hatası seçime girmez. Bu yeni
kristaller için yeni tahmin ve Qwen çağrıları gerekir. Tamamlanan her yeni
aşama da cache'e yazılır. Tarihsel 250/750 ofsetleri farklı bir envantere
aittir ve yeni veri üzerinde aynı MP örneklemini sağlıyormuş gibi uygulanmaz.
`0.3` kullanılabilir açıklamaların havuzdaki oranıdır; kristal zorluğu eşiği değildir.

Reader `qwen3:4b`, `think=False`, `/no_think`, 2048/4096 token ve önbellekli
gerçek yeniden deneme kullanır. Yeni reader uç noktası 11438'dir; eski 11437
süreci tekrar kullanılmaz. Yalnız belirsiz olmayan alias→CSD sorularında,
boş LLM yanıtı ilişki ve kaynak metinle doğrulanarak tamamlanabilir. Bu cevap
`reader_completion` alanında `llm_generated=false` ile açıkça belirtilir.

Güncel çıktı: `results/real_research/semantic_v3/evaluation.json`.
Metrikler hesaplanınca dosya önce `metrics_complete_checks_pending` durumuyla
kaydedilir; reader ve testler başarıyla tamamlanınca `complete` olur.
Hedef %6,87'dir; gerçek skor ve 248,04 referansından farkı ölçülerek yazılır.
Bu kod güncellemesi sırasında script veya test çalıştırılmamıştır.

## Önceki v2 hattının teknik kaydı

`run_real_research.ps1` tamamlanmış verileri, modelleri ve vektörleri yeniden
hesaplamadan yükler. Son rapor:
`results/real_research/semantic_v2/evaluation.json`.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\b_cakici\Desktop\son_proje\run_real_research.ps1"
```

## Gerçek modeller ve iki ayrı indeks

- 51.158 MOF/ad kaydı: `mof_graphrag_expanded/output/lancedb_semantic`.
- 125.098 eğitim kristali: `results/real_research/semantic_v2/train_dense.npy`.
- Her ikisinde sabit revizyonlu `sentence-transformers/all-MiniLM-L6-v2`,
  384 boyut, FP32 ONNX. Gerçek retriever yolunda TF-IDF/SVD yoktur.
- Eğitim kristallerinin tamamlanmış tam metin vektörleri korunur. Retrieval
  sorguları aynı tam metin parçalama yöntemini kullanır. Önceden hesaplanmış
  residual model öznitelikleri ayrı 254 içerik tokenlik gösterimi kullanır;
  bunlar yeniden eğitilmeden kendi uyumlu sorgu vektörleriyle yüklenir.
- LLM-Prop üç resmî checkpointten gerçek tahmin üretir. Hacim hata düzeltme
  uzmanları 2.048 eğitim kristalinin gerçek LLM-Prop artıklarını kullanır.
- Kristal ilişki grafı malzeme-element komşuluğudur. MOF soru-cevap grafıyla
  farklı bir veri alanıdır; MOF değerleri inorganik kristal hacim etiketi yerine
  kullanılmaz.

## Qwen zorunluluğu

Model tam olarak `qwen3:4b`, kaynak `http://localhost:11434`.
Qwen her değerlendirme kristalinde yapısal tutarlılığı ve hacim düzeltmesine
izin verilip verilmeyeceğini değerlendirir. Validation benzerliğinin alt %10'u
ile dondurulan eşik altında gerçek HyDE metni de üretir. Qwen kararları sayısal
router kapısına girer. Geçersiz model yanıtı çalışma hatasıdır; yerine kural,
boş metin veya başka model yanıtı konulmaz.

`results/real_research/qwen_responses.sqlite3` hem ham istek/yanıtları hem
kristal kararlarını saklar. Anahtarlar model digestini ve bütün girdileri içerir.
SQLite WAL/FULL commit kullanılır; tamamlanan aynı kristal isteği tekrar
gönderilmez. Aynı malzemenin farklı girdisi/model sürümü farklı bir istektir.
GraphRAG de aynı gerçek modeli kullanan kalıcı önbellekli yerel uç noktadan
çalışır (`127.0.0.1:11437/v1`). Embedding uç noktası `127.0.0.1:11436/v1`.

## Model seçimi ve ölçüm

- 600 validation örneği; hacim etiketi bulunan 599 örnek puanlanır.
- Graph/Vector/HyDE ağırlıkları, k=1/4/8/16/32, sıcaklık, benzerlik eşiği,
  ayrışma eşiği ve yedi ensemble ağırlığı taranır.
- Eğitimde öğrenilen residual uzmanlara ek olarak validation üzerinde
  beş katlı örnek dışı mutlak hata kalibrasyonu adayları değerlendirilir.
- Ayrı 300 validation örneği seçilen tek adayın tanısal kontrolüdür.
  Kullanıcının talebiyle otomatik hacim kapatma yapılmaz; bu kümedeki zarar
  veya belirsizlik varsa raporda görünür, başka aday seçmek için kullanılmaz.
- Band-gap ve direct/indirect için önceki gerçek deneyin sabit kuralları
  korunur. LLM-Prop'un gerçek referans tahmini bir mock geçiş değildir.
- Test tahminleri ve politika dosyaları etiket değerlendirmesinden önce
  SHA-256 ile kaydedilir. Test sonuçlarına bakılarak parametre değiştirilmez.

Üç sonuç ayrı verilir: önceden görülen 300 örneklik karşılaştırma testi,
yeni 300 örneklik bağımsız doğrulama, eğitimde görülmeyen bileşimlerden
önceden seçilmiş 300 örneklik OOD kontrolü. Son ikisi ilk testle çakışmaz.
İyileşme oranı ve eşleştirilmiş bootstrap %95 güven aralığı birlikte raporlanır.
Yazılım testlerinin geçmesi, belirli bir bilimsel skorun garantisi değildir.

## Tarihsel raporun sınırı

`RouterRapor.pdf` 248,04 → 231,01 Å³ ve %6,87 hacim kazanımı bildirir.
PDF, bu 300 kristalin kimlik listesini veya dağılımını yeniden kurabilecek
filtre/seed bilgilerini içermez. Eski 150 örneklik komutlarda 250/750 ofset,
500 aday, 150 çıktı ve Robocrys kapsam eşiği bulunmuştur. Bunlar 300 örneklik
listenin yerine geçmez. Yeni test, hatası yüksek örnekler seçilerek tarihsel
MAE'ye benzetilmez; `sample_alignment_audit.json` ayrıntıları kaydeder.

## Kesilme ve yeniden başlatma

Tamamlanan embedding parçaları ve matrisleri diskten yüklenir; metin/model
imzası veya dosya özeti uyuşmazsa çalışma durur. Yeni parçalar geçici dosyadan
atomik olarak taşınır. Retrieval her 10 kristalde checkpoint yazar. Resmî
LLM-Prop ham tahminleri kristal bazında JSONL'de, Qwen yanıtları SQLite'ta
saklanır. Başarılı model ve tahminler tekrar hesaplanmaz; henüz commit
edilmemiş bir işlem kesilirse yalnız o işlem yeniden çalışabilir.

İlerleme `tqdm` ile terminalde görünür. Bu oturumun çalışma günlüğü
`results/real_research/semantic_v2/run.log` dosyasındadır.
