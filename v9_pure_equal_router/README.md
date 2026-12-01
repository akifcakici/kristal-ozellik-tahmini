# V9 — Eşit Girdili Saf Metin RAG-Router (Ana Model)

Bu klasör izole yeni deneydir. V7/V8 kodlarına, indekslerine, modellerine,
önbelleklerine veya sonuçlarına yazılmaz. Sonuçlar henüz üretilmedi. Asistan
hiçbir pipeline, eğitim, inference, test veya PDF üretimi çalıştırmadı.

## Tek komut

PowerShell: `powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\b_cakici\Desktop\son_proje\v9_pure_equal_router\run_v9_pure_equal.ps1"`

Ollama'da qwen3:4b açık olmalı. Yerel MiniLM dosyaları kullanılır; yeni model
indirilmez. Eski PDF ortamı varsa salt kullanım yapılır; yoksa yalnız V9'a
özel PDF ortamı oluşturulur. Araştırma paketleri otomatik güncellenmez.

## Değişmez bilgi sınırı

- Her uzman ve seçici yalnız ortak `masked_description` bilgisinden özellik
  üretir. Resmi ölçüm regexleri stopword temizliğinden ÖNCE uygulanır, ardından
  `official_llmprop.preprocess` ve gerçek T5 888-token penceresi kullanılır.
  Bu sıra gereklidir: resmi stopword listesinde tek başına `Å` ve `°` var;
  önce kelime silmek bazı biçimlerde sayıyı maskelenmeden bırakabilir.
- LLM-Prop'un mevcut gerçek tahminleri yalnız eski ve yeni tam T5 token-ID
  dizisi BİREBİR aynıysa yeniden kullanılır. Karşılaştırma bayrağı uzman veya
  router özelliği değildir. Değişen sorgularda yalnız o kayıt aynı resmi donmuş
  ağırlıklarla CPU'da yeniden hesaplanır; eğitim/normalizasyon ayarı yapılmaz.
  Yenilemeler V9 altında checkpoint edilir; eski tahminler değiştirilmez.
- Ayrı formül sütunu modele verilmez. İndirgenmiş oranlar yalnız görünür
  metnin formülünden türetilir; bulunamazsa girdinin bilinmediği açıkça kodlanır.
  Bu bir hedef değer doldurma işlemi değildir. Bilinmeyen formüller bootstrap
  için tek muhafazakâr grup olarak tutulur.
- CIF dosyası veya fizik-feature NPZ okunmaz. Hedef crystal atom sayısı,
  yoğunluk, yarıçap, kafes, koordinat veya determinant uzmanlara verilmez.
- Eğitim CSV'lerinden yalnız açıkça seçilmiş ID/metin veya TRAIN hedef
  sütunları okunur. Ham source tablonun diğer sütunları modellere taşınmaz.
- Bütün uzmanlar hedefi doğrudan öğrenir/tahmin eder. Per-atom hedef,
  hücre ölçeklemesi ve başlangıç modele residual düzeltme yoktur.
- Train etiketleri retrieval kanıtı ve Structured eğitimi için meşrudur.
  Aynı sorgu bilgisi, aynı model kapasitesi/ön-eğitim veya aynı maliyet
  demek değildir; bunlar raporda birbirine karıştırılmaz.

## Altı ayrı uzman

1. LLM-Prop: mevcut resmi gerçek model tahminleri.
2. Vector: yeni MASKELİ MiniLM vektörlerinin kosinüs komşuluğu.
3. Hybrid: token tabanlı gerçek BM25 (k1=1.5,b=.75) + Dense RRF(c=60).
   Bileşim/graf skoru Hybrid'e karıştırılmaz.
4. Element-Motif Graph: görünür indirgenmiş element, kristal sistemi, uzay
   grubu ve motif düğümleri ile TRAIN malzemeleri arasında açık incidence
   grafiği; query -> özellik düğümü -> train malzemesi geçişi. Community
   GraphRAG veya koordinatlardan çıkarılmış bağ grafiği iddiası yoktur.
5. HyDE: yalnız ortak maskeli sorgudan yeni kısa gerçek Qwen hipotezi.
   Hipotez de resmi maskelemeden geçer. Arama skoru query/hypothesis
   dense benzerliğinin eşit birleşimidir; varsayım ölçülmüş kanıt değildir.
6. Structured: MASKELİ dense + metinden türeyen indirgenmiş element
   fraksiyonları + metinsel simetri bayraklarında doğrudan Ridge/Logistic.

Retrieval başlığı, seçilen en fazla 8 TRAIN komşunun doğrudan hedeflerinin
benzerlik ağırlıklı ortalamasıdır. Structured negatif volume/band-gap
tahminini önceden belirlenmiş fiziksel alt sınır 0'a kırpar. Testten öğrenilen
eşik veya % hedef yoktur. Bir uzman gerçekten kanıt bulamazsa sahte çıktı
veya LLM-Prop fallback'i üretmek yerine açık hata verilir.

## HyDE için kullanıcının seçtiği sıkı seçenek

Eski ham bağ uzunluklarıyla üretilmiş hipotezi yalnız sonradan maskelemek
girdi kaynağını eşitlemez. Bu nedenle kullanıcı yeni, kısa ve toplu gerçek
HyDE üretimini seçti. Eski Qwen metinleri ana deneyde okunmaz/kullanılmaz.
Yeni istekler 8'lik iş kuyruklarında, en fazla iki bağımsız API çağrısı
paralel olacak biçimde üretilir. Sorgular aynı prompta doldurulmaz: her
yanıt yalnız kendi ortak maskeli girdisini görür; çapraz-sorgu dikkat yoktur.
Gerçek yanıtlar SQLite'a anında commit edilir; yarım batch'te tamamlanmış
yanıtlar yeniden çağrılmaz. Boş/bozuk yanıt en fazla 3 gerçek deneme alır,
sonra durulur. Uydurma hipotez veya sessiz alias yoktur.

## Gerçek üç hedefli seçici

Ana model her kristalde altı uzmanın koşullu hata tahminlerinden bir uzman
seçer. Sorgu girdileri, komşu güven/spread ve uzmanlar arası sapma kullanılır.
Hacim/band-gap için MAE, direct/indirect için Brier koşullu kaybı öğrenilir.
Validation bileşim-gruplu CV ve guard yalnız iki öğrenilmiş yaprak ayarını
seçer; global best_fixed/static replacement yapılmaz.

LLM-Prop'un bir kristalde veya bütün kristallerde seçilmesi mümkündür. Bu,
o hedefte router katkısının olmadığı anlamına gelir; sonuç zorla değiştirilmez.
Validation-best sabit uzman ve eşit ağırlıklı statik ensemble ayrı kontrollerdir.

## İşlem sırası / önbellek

1. Ortak maskeli paketler ve tarihsel kaynaklar doğrulanır.
   LLM-Prop eski-yeni token eşitliği kayıt bazında kontrol edilir; yalnız
   uyumsuz kayıtlarda gerçek inference yenilenir. Sayılar ekranda raporlanır.
2. Yeni train MASKELİ vektörleri 256-kayıtlık parçalarla üretilir; her parça
   checksum ile kaydedilir. GPU varsa kullanılır; varsayılan encode batch128.
   Birebir aynı maskeli metin yalnız bir kez encode edilir, ardından vektör
   özgün malzeme sırasına geri açılır. Hiçbir donor/etiket/kayıt düşürülmez.
3. TRAIN üzerinde saf uzmanlar ve gerçek BM25/graf indeksleri kurulur.
4. Validation/guard uzman tahminleri, yalnız yeni maskeli HyDE ile üretilir.
5. Geliştirme etiketleri ayrı süreçte açılır, üç kristal-bazlı politika dondurulur.
6. Donmuş uzman/politikalarla sabit 2599 değerlendirme girdisi için tahmin yapılır.
7. Bütün tahminler SHA256 ile kilitlenir; ayrı süreç gerçek hedefleri açar.
8. Bootstrap CI95, Wilcoxon/paired-t, AUC permutation ve Holm; JSON/CSV/LaTeX.
9. Yalnız tamamlanmış JSON'dan 30 sayfalık PDF, şekiller ve PNG önizlemeleri.

32-query vektör/matris retrieval, ortak bir kez yapılan sıralamalar, kısa
HyDE batch'leri ve dosya/yanıt/kristal bazlı checkpoint vardır. Yeni maskeli
125k train embeddingi ve gerçek HyDE bedelsiz değildir; süre donanıma bağlıdır,
birkaç dakika veya belirli bir hız garantisi verilmez. Bilimsel cache'ler
kesilince korunur; kod/girdi/model hash değişimi sessizce kabul edilmez.

## Rapor ve dürüst yorum

Ana çıktı `artifacts/evaluation.json`; PDF bu klasörün içindeki
`Kristal_LLMProp_Router_Raporu.pdf`. Eski masaüstü/proje PDF'leri üzerine
yazılmaz. Mat renkli şekiller, siyah Segoe UI/Arial yazı, üst/alt bilgisiz
16:9 sayfalar, birinci tekil şahıs açıklamalar ve mimari şemalar kullanılır.
PDF'de yazı rengi/boyut/taşma denetimi ve PNG önizlemeleri otomatik üretilir.
Asistan görsel QA'yı henüz yapmadı; gerçek PDF oluşunca önizlemeler incelenmeli.
`-ReportOnly` yalnız PDF'i tekrar çizer, modelleri veya istatistikleri çalıştırmaz.

V7/V8, **CIF atom-ölçekli referans / Structure-Scaled Ablation** olarak
gösterilir. Matematiksel üst sınır değildir. V9 ile fark yalnız atom ölçeklemesi
etkisi sayılmaz; retrieval/mimari de değişmiştir. Saf fizik katkısını izole etmek
ayrı, aynı-mimari kontrollü deney gerektirir.

MP/JARVIS kümeleri önceki mimari kararlarında görülmüştür: V9 değerlendirmesi
retrospektiftir, yeni untouched doğrulama iddiası yoktur. Kayıtlar eşit sorgu
bilgisini denetler; bütün dış modellerin bilinmeyen ön eğitim maruziyetini
ve her olası bilimsel yanlılığı %100 dışlayan bir sertifika değildir.
