# Aşama 3: gerçek bağımsız uzman çıktıları

Bu aşamayı kullanıcı çalıştırır. Uzun sürebilir. Ollama açık olmalıdır.
Yeni Qwen çağrıları ve küçük HyDE embedding hesapları yalnız eksik 749
geliştirme kaydı içindir. Hazır 99 HyDE ve bütün kristal yoğun vektörleri
yeniden üretilmez. Eski dosyalar değişmez, model indirilmez.

## Sabit uzmanlar

- LLM-Prop: hash doğrulanmış mevcut V6 complete-case cache'inin gerçek
  `base_volume`, `base_band_gap`, `base_is_gap_direct` alanları. Düzeltme yok.
- Vector: TRAIN gerçek hedeflerinden semantik 8-komşu tahmini.
- Graph: element-bileşim Jaccard ilişkili 8-komşu tahmini. Community GraphRAG değil.
- HyDE: gerçek Qwen hipotezinin gerçek MiniLM vektörüyle 8-komşu tahmini.
- Hybrid: vector+composition RRF (60 sabiti) ile bağımsız 8-komşu tahmini.
- Structured: TRAIN üzerinde ayrı StandardScaler+Ridge(alpha100) veya
  LogisticRegression(C1). Formül fraksiyonları, hazır gerçek semantik vektör,
  açıklamadaki kristal sistemi kategorileri. Komşu veya LLM-Prop çıktısı yok.

Hacimde TRAIN atom-başı hedef kullanılır ve sorgunun gerçek hücre atom
sayısıyla ölçeklenir. Elektronik hedeflerde atom sayısı ölçeklemesi yok.
Komşularda eksik train etiketleri veya geçersiz volume atom metadata'sı olan
donor kullanılmaz; seçim nedenleri girdiye/etiket mevcudiyetine dayanır,
test hatasına dayanmaz. Sorgu düşürme veya eksik uzman yerine LLM-Prop koyma yok.
Fiziksel negatif hacim/band-gap çıktıları Structured tahmininde sıfıra
sınırlandırılır; bu kural test açılmadan kaydedilir.

## Körlük ve kayıt

Yalnız TRAIN etiketleri okunur. Validation/guard gerçek hedefleri, test
kümeleri ve V7 router politikaları bu aşamada açılmaz. Uzmanların katsayıları
train'de öğrenilir; hedefe özel router seçimi sonraki aşamada development'ta
yapılır. Şu an MAE/başarı yüzdesi veya bağımsız doğrulama iddiası yoktur.

Yeni Qwen isteği tam prompt/model-digest/parametre anahtarıyla, her yanıt
SQLite'a anında commit edilir. Her yeni HyDE vektörünün SHA256'sı saklanır.
Her tamamlanmış kristal bütün hedef/uzman çıktıları ve donor kimlikleriyle
ayrı JSON checkpoint'ine yazılır. Aynı komut kesilme sonrası devam eder.
Boş/thinking/truncated Qwen çıktısı en fazla üç kez gerçek çağrıyla yeniden
denenir; sonra açık hata verilir, hipotez uydurulmaz. Tamamlanmış yanıtlar
silinmez. Başarısız boş yanıtlar geçerli cache sayılmaz.

Son çıktılar `artifacts/expert_predictions/{validation,guard}_experts.npz`:
her hedef için [N,6] tahmin ve [N,6,4] tanısal matris. Uzman sırası protokolle
birlikte saklanır. Komşusuz LLM-Prop/Structured tanı değerleri açıkça sıfırdır;
bu bir eksik tahmin doldurma işlemi değildir. Donor kayıtları `rows/` altında.

Sonraki aşama: yalnız validation/guard üzerinde seçici fit'i; tek uzman,
en iyi sabit uzman ve sabit birleşim karşılaştırması. Parametre seçimi bittikten
sonra eski değerlendirme kohortları retrospektif değerlendirme için açılacak.

Bu teslimde kod çalıştırılmadı veya test edilmedi. Uzmanların iyi çıkacağı
garanti edilmez; router'ın katkısı sonuçlara bakılarak ayrıca ölçülecek.
