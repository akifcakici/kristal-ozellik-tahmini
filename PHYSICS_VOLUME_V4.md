# Fizik bilgili hacim router'ı v4

Bu güncelleme kod olarak kaydedilmiştir. Hazırlama, eğitim, komşu arama,
çıkarım, skor veya test çalıştırılmamıştır. Yeni dosyalar eski v3, yayın
protokolü, Qwen, embedding ve indirme önbelleklerini değiştirmez.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\b_cakici\Desktop\son_proje\run_physics_volume_v4.ps1"
```

## Aktarımın fiziksel ölçeği

Komşu hacmi artık yeni fizik uzmanına ham toplam hacim olarak aktarılmaz.
Gerçek train komşuları için iki temel yoğunlaştırma kullanılır:

\[
N_q\,\operatorname{wmedian}_j(V_j/N_j),\qquad
B_q\,\operatorname{wmedian}_j(V_j/B_j),\quad
B_i=\sum_e n_{ie}r_e^3.
\]

Uygulama bu ağırlıklı medyanları log uzayında hesaplar; pozitif değişkenlerde
medyanın monoton dönüşüm özelliği geçerlidir. N, indirgenmiş formüldeki atom
toplamı değildir: CIF'nin tam giriş hücresi bileşimi ile atom-site doluluk ×
çokluk toplamı karşılaştırılarak doğrulanan doluluk ağırlıklı atom sayısıdır.
Kısmi doluluk varsa konumsal site sayısı ile aynı olmak zorunda değildir.
`_cell_formula_units_Z` ile tekrar çarpılmaz.

Yalnız atom tipi, doluluk/çokluk ve tam hücre bileşimi okunur. Hücre hacmi,
örgü uzunluk/açıları, determinant veya gerçek yoğunluk bir model girdisi
olarak çıkarılmaz. Hacim etiketi yalnız train komşularında ve dev hedeflerinde
kullanılır. Giriş hücresinin atom sayısının bilindiği, yapıdan türetilmiş
metne koşullu tahmin görevi devam eder; yalnız formülden ileriye dönük keşif
olarak yorumlanamaz.

V4, v3'ün metin girdilerine ek olarak denetim CIF'sinden doğrulanmış atom
sayısı/boyut metaverisi kullanır. Olası kazanım bu ek bilgi ve yeni mimarinin
birlikte etkisidir; aynı bilgiyi alan metadata-only kontrol olmadan tamamı
tek başına RAG normalizasyonuna atfedilmemelidir.

Kovalent boyut bazının yarıçapları kurulu pymatgen'in gerçek Cordero tablosudur.
Bu baz bir boyut/paketlenme proxy'sidir; tam Vegard yasası veya durum denklemi
değildir. İyonik baz yalnız kaynak atom türü/oksidasyon tablosunda açık değer
ve uygun `Element.ionic_radii` girdisi bulunduğunda oluşturulur. Oksidasyon
veya koordinasyon sayısı tahmin edilmez; tam koordinasyona özgü yarıçap
bilgisi olduğu iddia edilmez. İyonik bilgi yoksa ayrı unavailable bayrağı
vardır. Atom sayısı doğrulanamıyorsa fizik uzmanı uygulanmaz ve v3 tahmini
korunur; değerlendirme satırı atılmaz veya indirgenmiş atom sayısıyla doldurulmaz.

## Göreli hata, semantik ve yapı kanalları

Uzman hedefi `log(V_validation / V_LLMProp_validation)` olur. Girdiler; komşu
atom-başı/radius-başı hacim uzmanlarının baseline'a log oranları, gerçek komşu
destek bayrakları, bileşim yakınlığı, mevcut semantik/HyDE vektör skorları,
önbellekteki Qwen kararları ve açıklamadan çıkarılan kristal sistemi/HM uzay
grubu kategorileridir. CIF yazıcısının P1 başlığı gerçek simetri diye kullanılmaz.

RAG için validation ve üç yayın kümesinde kaydedilmiş gerçek top-32 train
kimlikleri aynen okunur. Bu adaylar üzerindeki skor/ağırlıklar mevcut tam-metin
vektörlerinden yeniden hesaplanır. K = 4/8/16/32 ve iki sıcaklık için fiziksel
kanallar ayrı özelliklerdir; Ridge katsayıları validation'da öğrenilir. Graph
kolu train malzeme–element ağıdır; ayrı MOF QA indeksinin etiketleri buraya
taşınmaz. Hibrit davranış öğrenilmiş bu kanalları ve simetri uyumunu birleştirir.

Tam 125.098 train kaydı için LLM-Prop baseline önbelleği yoktur. Bu nedenle
komşu bazında `log(V_true/V_LLMProp)` yalnız gerçekten önbellekli 2.048 train
baseline'ına sahip komşularda hesaplanır; kapsama özellik olarak raporlanır.
Diğer komşular için hata uydurulmaz. Yeni LLM-Prop, Qwen veya embedding
çıkarımı yapan bir kod yolu bulunmaz.

## Öğrenme ve rejim seçimi

Ridge alpha ve göreli düzeltme sınırı yalnız validation üzerinde, indirgenmiş
bileşim grupları ayrılan beş katlı CV ile seçilir. Seçim metriği exp dönüşümünden
sonraki gerçek Å³ MAE'dir; log-MSE sonucu hacim MAE'si diye sunulmaz.
Önceden belirlenen log sınırları 1,25/1,5/2 kat değişimdir.

Mevcut v3 tüm validation etiketleriyle öğrenildiği için, v3'ün validation'daki
in-sample tahminleri yeni politika seçimi için OOF sayılmaz. Validation yalnız
yeni uzmanın parametrelerini seçer; ayrı guard etiketleri v3/v4 log-karışımını
seçer. Guard bu sürümde **geliştirme verisidir**, bağımsız test değildir.

Benzerlik eşikleri ve hücre atom sayısı/atom-başı hacim uyuşmazlığı eşikleri
validation girdilerinin quantile'larından gelir. Guard'da düşük benzerlikli/
büyük hücreli girdi rejimine önceden sabit iki kat ağırlık verilir; aday gate'e
göre değişen etiket alt kümesi seçilmez. Karşılaştırma bütün geçerli guard
etiketlerinde yapılır. Sıfır fizik karışımı da adil karşılaştırmaya dahildir.
En yüksek benzerlik rejiminde v3 uzmanı aynen korunur. Diğer seçilen rejimlerde
pozitif ve sınırlı log-karışım uygulanır.

V3'te eski gate zaten açıktı (`similarity_min=-1`, weight=1,
disagreement_min=0). Stres MAE kazanımının yaklaşık sıfır olması az yönlendirme
yapıldığını kanıtlamıyordu. Yeni çıktılar v3'ün baseline'dan değiştirdiği ve
v4'ün v3'ten değiştirdiği gerçek satır sayılarını ayrıca kaydeder. Korunan v3
dalı, yeni standart kümenin toplam kazanımının tam %13,94 kalacağı garantisi
değildir; gate bazı standart satırlarda da fizik uzmanını seçebilir.

## Çalışma süresi ve devam

İlk çalışmada yeni atom sayısı/radius metaverisi hazırlanıp SQLite/NPZ'ye
kaydedilir. Guard'ın gerçek komşu kimlikleri daha önce kaydedilmediğinden,
yalnız guard için mevcut vektörlerle bir defa komşu araması yapılır. Bu işlem
yeni embedding değildir; fakat ilk hazırlama/eğitimin saniyeler süreceği
garanti edilemez. Birkaç dakika veya donanıma/veriye göre daha uzun sürebilir.
İlerleme çubukları ve kontrol noktaları vardır; aynı komut kaldığı yerden devam eder.

İlk v4 tahminleri tamamlandıktan sonra aynı komuta `-RescoreOnly` eklemek
hazırlamayı/eğitimi atlar ve yalnız hazır v4 tahminlerinin nokta metriklerini
puanlar. Bu küçük aşama saniyeler ölçeğini hedefler. Sadece bu seçenek ilk
kez yeni bir v4 modeli veya tahmini oluşturamaz.

Varsayılan skor MAE, RMSE, R², MedAE ve mevcut band-gap/direct karşılaştırmalarıdır.
Hızlı çıktıda yeni CI veya p-değeri hesaplandığı iddia edilmez. İstenirse
`-FullStatistics` ayrıca hacim için 2.000 bileşim bootstrap'ı, eşleştirilmiş
testler ve önceden tanımlı 12 testlik Holm ailesi üretir; bu daha uzun sürer.
Tam istatistik dosyası ayrı tutulur, hızlı puanlama üstüne yazmaz.

Çıktılar `results/real_research/physics_v4/` altındadır:

- `source_manifest.json`, `cell_metadata.sqlite3`, `train_physics.npz`;
- `guard_neighbor_ids.npz`, `features/*.npz` ve checksum kayıtları;
- `development_trials.json`, `log_volume_expert.joblib`, `router_policy_frozen.json`;
- üç `*_predictions.csv`, `all_predictions_frozen.json`;
- `evaluation.json`, `volume_comparison.md`;
- isteğe bağlı `evaluation_full_statistics.json` ve istatistik checkpointleri.

## Akademik yorum

Yeni uzman/politika yalnız validation/guard etiketlerini kullanır. Üç kümenin
v4 tahminleri tamamen kaydedilip hash ile kilitlenmeden değerlendirme etiketleri
okunmaz. Eski v3 sonuçları, protokolleri ve tahmin dosyaları değiştirilmez.

V4 mimarisi bu 2.000 örneğin önceki sonuçları görüldükten sonra önerilmiştir.
Bu yüzden aynı örneklerdeki yeni v4 sonuçları **keşifsel yeniden değerlendirme**
olarak etiketlenir. Yalnız validation/guard üzerinde fit edilmesi, daha önce
görülmüş bu testleri yeniden kör yapmaz. OOD/stres kazancı veya %6,87 hedefi
zorlanmaz; gerçekleşen sonuç aynen raporlanır.
