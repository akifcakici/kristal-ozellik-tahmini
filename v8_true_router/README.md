# V8: gerçek çok uzmanlı seçici — ilk teslim

Bu klasör V7'den bağımsız yeni geliştirme alanıdır. Henüz tamamlanmış deney,
başarı yüzdesi veya bağımsız doğrulama sonucu içermez. Eski sonuçlar V8 sonucu
olarak taşınmaz. Hiçbir mevcut model/vektör/Qwen önbelleği değiştirilmez.

## İlk komut ne yapar?

`run_v8_stage1.ps1` yalnızca kayıtlı V7 dosyalarını doğrular, V7 sonuç dizininin
tamamını ve kayıtlı kaynak kodlarını `history/v7_snapshot` altına kopyalar,
SHA256 manifesti üretir ve `artifacts/protocol.json` kaydını oluşturur.
Kaynaklar silinmez veya taşınmaz. Tekrar çalıştırma kopyayı doğrular; çakışmada
üzerine yazmaz. Mevcut ZIP yedeğinin yerine geçmez. Snapshot disk alanı ister.
Kesilirse dosya bazında devam eder; `artifacts/prepare.running` kaldıysa önce
içindeki PID'nin artık çalışmadığını kontrol edip yalnız o kilidi kaldırın.

Bu teslimde hiçbir script çalıştırılmadı; kod henüz çalışma zamanı testinden
geçirilmedi. Hazırlık komutu da model modüllerini import etmez.

## Gerçek uzman sınırları

| Uzman | Ayrı tahmin kaynağı | Sınır |
|---|---|---|
| LLM-Prop | Gerçek, mevcut model tahmini | Eksik cache kaydı hata verir |
| Vector | Dense benzerlikle seçilen TRAIN hedefleri | TF-IDF yok |
| Graph | Element–kristal bileşim ilişkili TRAIN komşuları | Tam community GraphRAG değil |
| HyDE | Gerçek önbellekli Qwen hipotezinin dense komşuları | Hipotez yoksa uydurulmaz |
| Hybrid | Vector+composition sıralamalarının RRF birleşimi | Lexical hybrid diye adlandırılmaz |
| Structured | TRAIN üzerinde ayrı ExtraTrees modeli | Veritabanından sorgu hedefi okuma yok |

Retrieval uzmanlarının hiçbiri sorgunun LLM-Prop tahminini kullanmaz.
Hacim uzmanlarında gerçek hücre atom sayısıyla atom-başı transfer; elektronik
özelliklerde atom sayısı ölçeklemesi yok. V7 fizik-düzeltme modeli şimdilik
ayrı tarihsel karşılaştırmadır, yeni uzmanmış gibi yeniden adlandırılmamıştır.

## Seçici

`selector.py` her uzman için beklenen hatayı öğrenip tek uzman seçen
`HardRouter` içerir. Regression için mutlak hata, sınıflamada Brier kullanılır.
Validation bileşim-gruplu CV'de aday hata modelleri karşılaştırılır. Guard,
öğrenilmiş seçici / validation'da seçilmiş en iyi sabit uzman / eşit ağırlıklı
sabit birleşim arasında seçim yapar. Sabit yaklaşım kazanırsa o sonuç korunur;
aktif routing veya olumlu yüzde zorlanmaz. ROC-AUC sonraki değerlendirmede
ayrıca raporlanacak; satır bazında AUC kaybı uydurulmaz.

## Veri sözleşmesi

Uzman sırası sabittir: llmprop, vector, graph, hyde, hybrid, structured.
Her hedef için `predictions`: [N,6]; `diagnostics`: [N,6,4]. Son eksen:
semantic_similarity, composition_similarity, donor_spread, donor_count.
Komşusu olmayan iki uzmanda bu dört değer açıkça sıfırdır; eksik uzman
tahmini sıfır veya LLM-Prop ile doldurulmaz. Eğitim bundle'ı ayrıca ids,
composition groups, labels ve role=validation/guard taşır. Tahmin fonksiyonu
etiket almaz. Yalnız bu diziler, kaynakların gerçekten train-only olduğunu
kanıtlayamaz: bir sonraki aşamanın doğrulanmış veri adaptörü zorunludur.

## Sonraki aşama — henüz tamamlanmadı

1. Mevcut denetlenmiş ID/yapı ayrımlarını, dense satır kimliklerini ve Qwen
   hipotez kökenlerini doğrulayan cache adaptörü; hücre atom sayısı eşlemesi.
2. Hedefe özgü Structured girdi allowlist'i; hacim/determinant gizli girdi
   yasakları; bütün uzmanlar için kaynak/komşu/protokol hash kayıtları.
3. Ayrı uzman çıktıları ve batch checkpoint'leri; ardından geliştirme fit'i.
4. Dondurma, etiketsiz tahmin kilidi, ayrı etiket açma/değerlendirme işlemi.
5. Tek uzmanlar, sabit birleşim, gerçek seçici ve tarihsel V7 karşılaştırması;
   kapsam, maliyet, MAE/RMSE/MedAE/R², AUC/Brier ve çoklu-test istatistikleri.

Eski MP/JARVIS sonuçları yeni mimari açısından retrospektiftir. Yeni körlük
iddiası yoktur. Sağlanan yapı açıklamasından hacim kestirimi, bilinmeyen
geometrinin keşfi olarak sunulmaz. Önceki %6,87 yeni deney hedefi değildir.
