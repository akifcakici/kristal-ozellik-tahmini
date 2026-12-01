# Kör yayın benchmark'ı

Önce `ACADEMIC_AUDIT.md` okunmalıdır. Bu kod güncellemesinde hiçbir deney veya
test çalıştırılmadı. Eski sonuçlara geriye dönük sızdırmazlık onayı verilmedi.

## Tek komut

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\b_cakici\Desktop\son_proje\run_publication_benchmark.ps1" -Install
```

Komut bağımlılıkları hazırlar ve dört **ayrı Python sürecini** sırasıyla çalıştırır:

1. `prepare`: kullanım geçmişi, indeks hizalaması, yapı eşdeğerliği ve kohort seçimi.
2. `controls`: yalnız validation'da ekleme/çıkarma karşılaştırmalarını öğrenip kilitleme.
3. `predict`: tüm kohort/yöntemlerin kör tahminlerini üretme ve hashleme.
4. `score`: ancak tüm tahminler tamamlandıktan sonra hedef sütunlarını açma.

Ana v3 router modeli yeniden eğitilmez. Guard tanısal verisi model seçimi için
tekrar kullanılmaz. Eksik bir kontrol modeli test tahmininden sonra yeniden
fit edilmez. Her kaynak/model/kod değişimi hash kontrolünü durdurur.

## Uygunluk sorunu gizlenmez

### Yeni gerçek Materials Project envanteri

Yerel kaynaktaki ilk denetim 3.813 kullanılmamış aday, fakat **0 yeni
composition-OOD** bulduğu için durdu. Aynı kaynakla tekrar çalıştırmak bu
eksikliği gidermez. Yeni veri toplama girişi:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\b_cakici\Desktop\son_proje\run_fresh_mp_publication.ps1"
```

Bu komut önce gerçek MP verisini toplar, sonra yalnız `prepare` denetimini
çalıştırır. Yeni LLM/embedding çıkarımı başlatmaz. API anahtarı ortamda yoksa
yerel terminalde gizli giriş ister; anahtarı sohbete göndermeyin. Anahtar MP
hesabınızın [dashboard](https://next-gen.materialsproject.org/dashboard)
sayfasından alınır. Yeni paket kurulmaz; önceki publication bağımlılıkları kullanılır.

`collect_mp_publication.py` önce yalnız MP kimliklerini indirir; geçmiş TextEdge
ID'lerini dışlar ve en çok 20.000 yeni ID'yi önceden sabit hash sırasıyla seçer.
Gerçek Robocrys açıklaması ve yapı istenir; açıklama uydurulmaz. En az 80
karakter açıklama ve geçerli yapı girdi koşuludur. Scalar hedefler, hata,
kazanç yüzdesi veya model skorları indirme sırasını/seçimini belirlemez.
Eksik etiketler doldurulmaz ve etiket eksikliği nedeniyle aday elenmez.

Standart kohort için önceki gerçek TextEdge test **envanteri** de aday CSV'ye
eklenir. Bundan yalnız kullanım geçmişi ve yapı denetimini geçen kayıtlar
seçilebilir. Yeni MP sürümüyle eski TextEdge etiketlerinin kaynak farkı satır
düzeyinde `row_provenance.jsonl` dosyasında belirtilir; bu karma havuz tek bir
tarihsel dış testmiş gibi raporlanmamalıdır. Yeni MP ID'si tek başına bağımsızlık
kanıtı değildir. 500 uygun OOD ya da 2.000 uygun toplam kayıt garantisi verilmez.

Önbellek: `data/materials_project_publication/acquisition.sqlite3`; her başarılı
API sayfası ve işlenen kayıt anında commit edilir. Veritabanı sürümü heartbeat
ile sabitlenir; sürüm değişirse kaynaklar karıştırılmaz. API anahtarı diske
yazılmaz. Tamamlanmış CSV'ler, kaynak manifesti ve satır provenansı hashlenir;
kesilen indirme aynı komutla devam eder. Yarım kalan tek HTTP isteğinin yeniden
alınması gerekebilir. Tamamlanmış eski Qwen/embedding/model önbellekleri korunur.

MP'nin geçerli AlphaID'leri (`mp-aaaieinu` gibi) de desteklenir. Resmî Emmet
kimlik eşlemesiyle sayısal/harfli gösterimler aynı kimliğe indirgenir; tarihsel
ID dışlaması ve API batch eşleştirmesi bu kimliği kullanır. Böylece yalnız
gösterim farkı yeni kristal sayılmaz. Yeni AlphaID'ler eski sayısal ID'ye
zorlanmaz. Geçiş eşiği 3.347.529 ve harflerin base-26 karşılığı kaynak
protokolüne yazılır. Yapı eşdeğerliği denetimi ayrıca uygulanır.

İlk sürümün yalnız sayısal ID kabul etme hatasından devam için dar bir kod
geçişi vardır: yalnız bilinen eski kod özeti, henüz ID planı bulunmayan,
etiket/yapı indirilmemiş envanter kabul edilir. Özgün kod ve konfigürasyon
korunur; `acquisition_code_migration.json` geçişi kaydeder. API yanıtı
önbelleğinin içeriği/anahtarları, veri sürümü, seed ve örnekleme sayısı
değişmez. Genel kod/parametre değişikliklerine bu istisna uygulanmaz.

Eski TextEdge eğitim verisinde dört gerçek `mvc-` kaydı vardır. Bu tarihsel
MVC kimlikleri kendi ad alanlarında korunur; `mvc-14772`, `mp-14772` olarak
değiştirilmez. Referanslar CSV'lerden yalnız ID sütunu okunarak, ağ erişiminden
önce topluca denetlenir; `historical_identity_audit.json` sayıları ve kimlikleri
kaydeder. Önceden kullanılan bütün yapılar son structure audit'e dahil kalır.
MVC'den güncel MP kimliğine bir eşleme tahmin edilmez; yalnız ID'lere dayanarak
yeniden adlandırılmış malzemelerin ayrık olduğu iddia edilmez. Bu ek hatanın
kod geçişi de yalnız örnekleme/etiket indirmesi başlamamış bilinen sürümde
yapılabilir; önceki geçiş günlüğü ve kaynak kopyaları korunur.

Robocrys uç noktası aynı material ID için birden fazla gerçek belge döndürebilir.
Aynı açıklama metinleri tek model girdisi olarak işlenir; bütün belge özetleri,
sürüm/tarihleri ve seçilen kaynak satırının hash'i `robocrys_batch_audit/`
altında tutulur. Aynı ID'de farklı metinler varsa yalnız bütün tarihler
okunabilir olduğunda tek bir en yeni açıklama kullanılabilir. En yeni tarihte
farklı metinler veya eksik tarihler varsa kayıt girdi belirsizliği olarak
karantinaya alınır; açıklama uydurulmaz. Eksik/karantinalı kayıt sayıları raporlanır.
Özet etiket uç noktasında çoklu kayıtlar otomatik birleştirilmez veya ortalanmaz.
Belge seçimi gerçek hedef, model tahmini veya kazanç yüzdesini kullanmaz.

Bu parser düzeltmesi örneklenmiş 11.718 ID'yi yeniden seçmez. Henüz hiçbir
kristal işlenmemiş ve etiketler indirilmemiş bilinen sürümden geçişte özgün ID
planı hash'i kaydedilir; 155 envanter sayfası ve ilk gerçek Robocrys yanıtı
aynen yeniden kullanılır. Kesilme sonrası API batch sınırları da sabit kalır.

Yeni denetim sonuçları ayrı dizine gider:
`results/real_research/publication_benchmark_mp_fresh/`.
Denetim geçtikten sonra aynı komuta `-RunBenchmark` eklemek sabit adayları ve
önbelleği kullanarak `controls`, `predict`, `score` aşamalarını tamamlar.
Skor görüldükten sonra `-MaxNew`, seed veya kohort kuralları iyi sonuç aramak
için değiştirilmemelidir. Sürüm/protokol değişimi ayrı ve açıklanmış bir deneydir.

Varsayılan aday kaynağı mevcut TextEdge test dosyasıdır. Ancak v1/v2/v3'te
tahmin edilmiş, hazırlanmış veya yalnız girdi düzeyinde modelle taranmış
**bütün** kayıtlar dışlanır. V3'ün 5.062 adaylık eski tarama havuzu da buna
dahildir. Bu nedenle mevcut kaynakta katı anlamda yeni 500 OOD örneği kalacağı
varsayılamaz. Sayılar yetersizse `eligibility_report.json` yazılır ve işlem
**tahmin/etiket açma aşamasına geçmeden durur**. Sayı veya ayrıklık şartı
otomatik gevşetilmez; farklı seed deneyip iyi skor arama yapılmaz.

Yeni bağımsız bir envanter bulunduğunda aynı giriş `-Candidates` ve `-Labels`
parametrelerini kabul eder. Bu, otomatik temin edilmiş bir dış veri kaynağı
iddiası değildir. Aday girdisinin gerekli alanları:

| Dosya | Sütunlar | Kullanım |
|---|---|---|
| Aday CSV | `material_id, formula, description, cif_structure` | Seçim ve yapı denetimi |
| Ayrı etiket CSV | `material_id, volume, band_gap, is_gap_direct` | Yalnız son `score` süreci |

Harici kaynak için `-SourceManifest` de gerekir: `source_release`, `source_url`,
`candidate_sha256`, `labels_sha256`, `volume_units="angstrom^3"`,
`volume_definition="input_unit_cell"`, `band_gap_units="eV"`,
`positive_class="direct"`. Kaynak sürümü ve birim eşitliği tahmin edilmez.

Aynı dosyada etiketler varsa seçim `usecols` ile yalnız girdi sütunlarını
okur. Etiket dosyasının SHA-256 özeti önceden kaydedilir; içeriği modele verilmez.
Modelin asıl kör girdisi yalnız ID, formül ve açıklamadır; CIF modele taşınmaz.
Bu bir programatik körlük protokolüdür; dosyaları operatörden şifreleyen bir
erişim kontrolü değildir. Yerel kayıt dışındaki insan/model maruziyeti bilinmez.

## Kohortlar

- En az 1.000 standart test: bilinen bileşimlerde yeni, eşdeğer olmayan yapılar.
- En az 500 composition-OOD: train ve tüm validation envanterlerinde olmayan bileşimler.
- En az 500 stres testi: train üzerinde öğrenilmiş hacim proxy'sinin veya
  açıklama karmaşıklığının üst çeyreğinde yer alan yeni yapılar.

Kohortlar arasında aynı ID, normalize açıklama veya eşdeğer yapı kabul edilmez.
Seçim hash sırası ve seed protokolde sabittir. Test hacmi, baseline hatası,
router hatası veya hedef %6,87 seçim girdisi değildir. Stres testinin ortalama
hatasının 248,04 olması dayatılmaz. Aday yapı eşleştirmesi başarısızsa örnek
reddedilir; referans yapının okunamaması da temiz eşleşme sayılmaz.

StructureMatcher: `ltol=.1, stol=.1, angle_tol=2, primitive_cell=True,
scale=False, attempt_supercell=True`, atom türleri korunarak iki yönde kontrol.
`ElementComparator` oksidasyon etiketi farklarını yok sayar; aynı atomik yapının
sırf etiketleme farkıyla yeni kabul edilmesini önler. Bu yüzden bazı eşdeğer
geometri/farklı elektronik durumlar da ihtiyatlı biçimde dışlanabilir.
Toleranslar seçilmiş model skorlarına göre değiştirilmez. Bu koşullu yapı
eşdeğerliği, bütün manyetik/defekt/fonksiyonel durumlarının aynı olduğu iddiası değildir.

## Karşılaştırmalar

- Gerçek resmî LLM-Prop.
- Yalnız validation'da kalibre edilmiş LLM-Prop (hacim).
- Eğitimde öğrenilmiş Structured uzmanıyla validation'da seçilmiş karışım.
- `+Vector`, `+ElementGraph`, `+HyDE`: train-only komşular, validation'da
  dondurulmuş k/sıcaklık/karışım ağırlıkları. Graph kolunun eşitlik bozması
  malzeme ID'sidir; gizli bir dense sıralaması kullanılmaz.
- Değiştirilmemiş dondurulmuş tam v3 router.
- Validation'da aynı v3 estimator ayarlarıyla yeniden fit edilmiş üç
  leave-channel-out model. Çıkarılan özellik adları JSON'a tek tek yazılır.
  Hibrit bir özellik birden fazla bileşene bağlıysa bağımlılığı da çıkarılır.
  Bunlar “tüm dense teknolojisini kaldırma” deneyleri değil, kayıtlı kanal
  çıkarma deneyleridir. Sıfırla-maskelenmiş dondurulmuş model ablation diye sunulmaz.

Tam modelin sınıflandırma kolu Structured karışımı içerir; tek başına RAG'in
sınıflandırma katkısı diye yorumlanmamalıdır. Kalibrasyon ve Structured
kontrolleri bu karışıklığı görünür kılar. HyDE etkinleşme kapsamı eksik örnekleri
puanlamadan atarak artırılmaz; bütün yöntemler aynı kohort ve etiket maskesinde ölçülür.

## Metrikler ve istatistik

Band-gap/hacim: MAE, RMSE, R², MedAE, gain yüzdesi; yöntem, referans ve
eşleştirilmiş farklar için composition-cluster bootstrap CI95. R² tanımsızsa
NA yazılır. Sınıflandırma: ROC-AUC, Brier, log-loss; tek sınıfta AUC NA'dır.

Regresyonda eşleştirilmiş testler mutlak hata farkları üzerindedir.
Sınıflandırmada Wilcoxon/paired-t Brier kaybı farkı içindir; AUC farkının
p-değeri kompozisyon gruplarını birlikte değiştiren eşleştirilmiş permütasyondur.
Birincil testler bileşim düzeyindeki ortalama kayıp farklarına uygulanır;
kristal düzeyindeki p-değerleri yalnız keşifsel olarak etiketlenir.
Wilcoxon simetrik fark dağılımı, paired-t bağımsız küme ortalamaları varsayar;
testlerin varsayımları kaydedilir, p-değeri tek başına üstünlük kanıtı sayılmaz.

Varsayılan 2.000 bootstrap ve 2.000 permütasyon tekrarıdır. En az yarısı geçerli
olmayan bootstrap metriği için CI üretilmez. Tüm önceden belirtilmiş kohort,
hedef ve yöntem kontrastları tek Holm düzeltme ailesinde ele alınır.
Tam router ile her çıkarılmış-kanal modeli arasındaki doğrudan kontrastlar da
önceden tanımlıdır; bunların fark CI'ları ve p-değerleri aynı aileye dahildir.
Örnek sayısı, bağımsız bileşim grubu sayısı ve eksik etiket sayıları raporlanır.
Bu protokol, yüksek istatistiksel güç veya anlamlı p-değeri garantisi değildir.

## Disk çıktıları ve devam

### Literal `NaN` formülünden sonra yalnız skorlamaya devam

`mp-1009221` malzemesinin gerçek kimyasal formülü `NaN` (Na + N) pandas'ın
varsayılan CSV okumasında eksik değer sayılabiliyordu. `predict` aşaması
formülleri koruyarak tamamlanmıştır; hata yalnız `score` aşamasının formül
okumasındadır. Dondurulmuş 2.000 tahmin ve özgün protokol değiştirilmez.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\b_cakici\Desktop\son_proje\run_publication_score_resume.ps1"
```

Yeni giriş yalnız özgün `score()` fonksiyonunu çağırır. Üç tam kör-girdi dosya
yoluyla sınırlı bir okuyucu, formülleri metin olarak okur (`keep_default_na=False`,
`na_filter=False`, `dtype=str`). Etiket ve tahmin CSV'leri özgün okuyucuyu kullanır;
sayısal eksik etiketlerin işlenmesi değişmez. Formül satırı doldurulmaz/atılmaz.
Pandas'ın global okuyucusu veya özgün dondurulmuş Python dosyası değiştirilmez.

`scoring_reader_repair.json`, yeni girişin kod hash'ini, özgün benchmark/protokol/
tahmin kilidi hash'lerini ve daha önce tamamlanmış istatistiklerin hash'lerini
kaydeder. Bütün özgün kaynak/model/paket/etiket hash kontrolleri çalışmaya devam
eder. Standart kümede tamamlanan 39 istatistik yeniden kullanılabilir; kalan
OOD/stres istatistikleri aynı seed, bootstrap ve test tanımlarıyla hesaplanır.
Nihai `evaluation.json` düzeltme kaydına provenans bağlantısı içerir. Model,
politika, örneklem, seed veya metrik tanımı değişmez. Bu kod güncellemesinde
skorlama, çıkarım veya test çalıştırılmamıştır.

Kök: `results/real_research/publication_benchmark/`
`-Output` kullanılırsa dizin proje içinde kalmalıdır.

- `eligibility_report.json`, `exposure_ledger.json`, `historical_structure_coverage.json`
- `retrieval_corpus_audit.json`, `structure_audit.sqlite3`, `protocol.json`
- `frozen_controls.json`, `all_predictions_frozen.json`
- `evaluation.json`, `paper_tables.md/.tex`
- `confidence_intervals.md/.tex`, `significance_tables.md/.tex`

V2/v3 önbellekleri değişmez; yeni çalışma kendi dizinlerini kullanır. Tamamlanan
Qwen yanıtları SQLite'ta, resmî LLM-Prop tahminleri JSONL/CSV'de, embedding
parçaları ve komşu aramaları checkpointlerde saklanır. Başarılı kohort tahmini
ve yöntem istatistiği yeniden hesaplanmaz. Henüz commit edilmemiş bir batch
kesilirse yalnız o işlem tekrarlanabilir. Etiket açıldıktan sonra aynı protokole
model/hiperparametre/seed eklenmez; ek analizler açıkça keşifsel olarak ayrılmalıdır.
