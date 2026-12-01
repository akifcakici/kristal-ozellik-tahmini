# Kristal özellik tahmini ve dinamik uzman seçimi

Güncel çalışma, LLM-Prop ile beş tahmin uzmanını aynı maskeli kristal metni üzerinde karşılaştırır. Araştırma sorusu, kristale göre uzman seçiminin her tekil uzmana ve sabit karışıma karşı genellenebilir fayda sağlayıp sağlamadığıdır.

Nihai kapsam üç hedeftir: hacim, band aralığı ve direct/indirect. Üç hedefin değerlendirmesi tamamlandı. Hacimde 1.191 kristalde MAE 123,911838'den 118,048482'ye, band aralığında 1.200 kristalde 1,389861'den 0,665488'e düştü. Direct/indirect için 608 kristalde ROC-AUC 0,549596'dan 0,600761'e yükseldi; bu farkın üstünlük koşulu sağlanmadı. Güncel geliştirme yalnız sınıflandırma başlığına odaklanır; hacim ve band aralığı sonuçları korunur.

- Üç hedefin değerlendirme akışı: [Python sürücüsü](complete_crystal_validation.py), [PowerShell komutu](run_complete_crystal_validation.ps1).
- Tamamlanmış üç hedefin kayıtlarını doğrulama: `powershell -NoProfile -ExecutionPolicy Bypass -File .\run_complete_crystal_validation.ps1 -Phase status`.
- Birleşik çıktı: `results/real_research/three_property_validation/report.md`; tamamlanma kaydı `score_commit.json` dosyasıdır.
- Hacimde eğitim bileşimi/kimliği örtüşen 9 kayıt dışarıda bırakılır. Direct/indirect yalnız pozitif band aralığı ve açık sınıf etiketi olan kayıtları kapsar; metaller indirect sayılmaz.
- Direct/indirect görev uyumu: [geliştirme sürücüsü](directness_task_alignment.py). Aynı AFLOW dış/iç bileşim katlarında iki eğitim popülasyonu karşılaştırılır; 1.043 sıfır band aralıklı MP kaydının etkisi ayrılır. Bu deney mevcut etiketleri geliştirmede kullanır, yeni LLM/embedding veya veri indirme işlemi yapmaz. Komut: `powershell -NoProfile -ExecutionPolicy Bypass -File .\run_directness_task_alignment.ps1 -Phase develop`.
- Görev uyumu sonucu: pozitif band aralığıyla eğitimde seçilen sistem AUC 0,610032, tüm kayıtlarla eğitimde 0,611165; dinamik seçim 0/5 katta etkin. Kayıt çıkarmanın faydası gösterilmedi. Sonraki mekanizma [çiftli sıralama hedefli ağırlıklandırma](directness_ranking/experiment.py); sabit/dinamik ağırlıklar aynı sıralama kaybıyla karşılaştırılır ve iç kat skor kalibrasyonu ayrı kontrol edilir. Komut: `powershell -NoProfile -ExecutionPolicy Bypass -File .\run_directness_ranking.ps1 -Phase develop`.
- Sıralama deneyi: sistem ROC-AUC 0,624044 ve Brier 0,197498; kalibre edilmiş sabit kontrolle aynı çıktı, dinamik seçim 0/5. Nihai sınıflandırma adayı Graph + kalibrasyon olarak sabitlendi. [Üç özellik modeli](crystal_system/system.py) hacim ve band aralığı adaylarını korur. [Yeni direct/indirect dış doğrulaması](crystal_system/confirmation.py) 1.600 etiket körü girdi üzerinde yalnız Graph ve resmî LLM-Prop çıkarımı yapar; Qwen, HyDE ve embedding üretimi yoktur. Akış: `powershell -NoProfile -ExecutionPolicy Bypass -File .\run_directness_confirmation.ps1 -Phase all`. Model paketi `results/real_research/directness_confirmation/system.joblib`, değerlendirme çıktısı aynı dizindeki `report.md` dosyasıdır.
- Gece çalışması: mevcut komut Ctrl+C ile durdurulup PowerShell istemi döndükten sonra `powershell -NoProfile -ExecutionPolicy Bypass -File .\run_overnight_confirmation.ps1 -MaxHours 24` çalıştırılır. Kaydedilmiş checkpoint'lerden devam eder; geçici bağlantı hatalarında en fazla 5 dakika arayla yeniden dener, otomatik uykuyu geçici olarak engeller ve 30 dakika ilerleme olmayan kendi alt sürecini en fazla üç kez yeniden başlatır. Gerçek program/veri bütünlüğü hataları atlanmaz. Win+L kullanılabilir; oturum ve PowerShell açık kalmalıdır. Durum ve alt süreç günlükleri `results/project_maintenance/` içindedir. Deney kodu ve kayıtlı model parametreleri değiştirilmez.
- Önceki yöntem: [Kaynak kontrollü yerel uzman yetkinliği](SOURCE_GUARDED_SELECTION.md).
- Önceki bulgular ve aktarım sınırları: [Araştırma bulguları](KAYNAK_KONTROLLU_BULGULAR.md).
- Kör dış doğrulama: [Model, tahmin ve etiket açma sırası](INDEPENDENT_VALIDATION.md).
- Yeni 1.200 kristalin aşamaları: [Kilitli kazanç doğrulaması](FRESH_GAIN_VALIDATION.md).
- Önceki geliştirme deneyi: [Dinamik uzman seçimi](DYNAMIC_EXPERT_SELECTION.md) ve [sonuçları](ARASTIRMA_DURUMU.md).
- Geliştirme kodu: `expert_selection/`.
- Yeni çalışma kayıtları: `results/real_research/dynamic_expert_selection/`.
- Proje temizliği kayıtları: `results/project_maintenance/`.

Yeni çalışmanın tamamlandığı yalnız değerlendirme ve hash kayıtları doğrulanınca kabul edilir. Aşağıdaki MOF soru-cevap çalışması tarihsel, ayrı bir görevdir; doğruluk yüzdeleri kristal özellik tahmininin hata ölçütleriyle birleştirilmez.

## Tarihsel MOF-ChemUnity GraphRAG çalışması

> **Gerçek kaynaklarla yeni koşu:** MOF-ChemUnity kaynakları, tam TextEdge ve
> üç resmî LLM-Prop checkpointi indirilerek gerçek veri hattı kuruldu.
> `run_real_research.ps1` yeni gerçek deneyi ve tüm testleri çalıştırır.
> [REAL_RESEARCH.md](REAL_RESEARCH.md) veri kaynaklarını, protokolü ve tarihsel
> Materials Project raporundan farklarını açıklar. Aşağıdaki sentetik giriş
> yalnız yazılım demosu olarak korunur.

> **26 Ekim 2026 — Yerel yeniden kurulum:** Kayıp TextEdge paketi mevcut
> test ve script sözleşmelerinden yeniden yazıldı. Çalışan sentetik örnek için
> `run_reconstructed.ps1 -Test`, panel için `run_textedge_project.ps1` kullanın.
> Yeni veri ve simülasyon metrikleri eski bilimsel sonuçlar değildir.
> Mimari, komutlar ve sınırlılıklar: [RECONSTRUCTION.md](RECONSTRUCTION.md).
> Aşağıdaki tarihsel sonuçlar mevcut kopyada yeniden doğrulanmış değildir.

Bu proje, MOF-ChemUnity açık verilerinin Microsoft GraphRAG ile sorgulanmasını ve GraphRAG'in farklı soru türlerindeki davranışını inceler. Makaledeki gerçek Neo4j + LLM-to-Cypher sistemi açık olmadığı için bu paket onun doğruluğunu ölçtüğünü veya birebir karşılaştırma yaptığını iddia etmez.

100 MOF'luk ilk deneme yerine resmî açık kaynakların tamamından oluşturulan indeks kullanılır:

- 20.523 kanonik MOF/CSD kaydı
- 12.406 yayın/DOI
- 121.712 entity
- 108.151 relationship ve text unit
- 51.158 MOF/ad embedding'i
- 16 toplu analiz raporu

Makaledeki 70.299 deneysel özellik, 15.143 sentez kaydı ve 2.509 uygulamanın tam dökümü telif/TDM nedeniyle açık paylaşılmadığı için, geniş indeksin tüm MOF'larında bu alanlar varmış gibi bir iddia kurulmaz. Ayrıntılı deneysel veri yalnız yayımlanan 100 kayıtlık `demo.json` içinde bulunur.

## Sistem nasıl çalışıyor?

```text
Resmî CSV/JSON dosyaları
        ↓
Deterministik BYOG dönüşümü (Parquet graph)
        ↓
LanceDB + embeddinggemma
        ↓
Microsoft GraphRAG local / global retrieval
        ↓
qwen3:4b ile cevap üretimi
```

- **Local search:** Belirli bir MOF, CSD kodu, su kararlılığı veya hesaplamalı özellik sorusu.
- **Global search:** Tüm veri kümesindeki sayım, dağılım ve en büyük/en küçük değer sorusu; 16 topluluk raporu cevap anahtarından bağımsız, deterministik bir report reducer ile birleştirilir.
- **Entity linker:** Soruda açıkça geçen resmî alias veya CSD kodunu GraphRAG başlangıç entity'sine bağlar. Özellik cevabını doğrudan tablodan getirmez.
- **Metin araması:** Yayın gerekçesi ve sentez metni sorularında text-unit + MOF-düzeyi vektör adayları, kaynak/satır yeniden sıralaması ve graph-komşuluğu genişletmesi kullanılır.
- **HyDE RAG v2:** Kontrollü ve kısa bir varsayımsal MOF paragrafı üretir; orijinal soru, CSD/DOI/MOF tanımlayıcıları ve varsayımsal belgeyi ayrı retrieval sinyalleri olarak birleştirir. Uydurulan CSD/DOI örnekleri temizlenir. Varsayımsal metin nihai cevap kanıtına hiçbir zaman eklenmez.
- **Router v5:** Vector RAG, Hybrid RAG, HyDE RAG, GraphRAG ve Structured kontrolün beşini de aynı 1100 soru üzerinde değerlendirir. Yönlendirme sırasında cevap anahtarı, yöntem doğruluğu veya gold-derived recall alanları kullanılmaz. Aggregation soruları Structured'a gider; diğer intentlerde eski güvenli GraphRAG/Structured kararı temel alınır. Vector/Hybrid/HyDE, gerekli alanlarda bu güvenli cevapla kanonik olarak uyuştuğunda seçilebilir. Farklı cevapla değiştirme kuralları, validation kümesinde ölçülmüş kazanç olmadığı için kapalıdır.

HyDE uygulaması Gao ve arkadaşlarının “Hypothetical Document Embeddings” akışını izler: soru → varsayımsal belge → embedding → gerçek belge retrieval. Bu ek adım nedeniyle HyDE'nin gecikmesi diğer retrieval yöntemlerinden yüksek olabilir; başarı ve süre 1100 soruda ayrıca ölçülür.

## İlk çalıştırma

Gerekenler: Windows, Python 3.11–3.13 ve çalışan Ollama.

Önce PowerShell'de `teslim_genisletilmis` klasörüne girin, ardından:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
ollama pull qwen3:4b
ollama pull embeddinggemma
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_graphrag.ps1
```

Son komut etkileşimli soru ekranını açar. Tek soru da verilebilir:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_graphrag.ps1 --method local "What CSD refcode does 'NJU-Bai16' map to?"
```

Beş yöntemli router benchmark panelini açmak için önce kurulumu, sonra paneli çalıştırın:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_router_benchmark.ps1
```

Panel donmuş beş yöntem sonucunun SHA-256 bütünlüğünü denetler, eski checkpointlerdeki tekrar satırları raporlar, her soru için tekil kanonik snapshot üretir ve router analizini yeniden hesaplar. Bu işlem 1100 soruyu LLM'e tekrar sormaz; mevcut deney sonuçlarını doğrular. Yeni bir retrieval deneyi yapılacaksa ayrı checkpoint üretilmeli ve validation sonucu görülmeden routerın uyuşmazlık kuralları değiştirilmemelidir.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_graphrag.ps1 --method global "Tüm açık veri setinde kaç hesaplamalı profil ve kaç su kararlılığı gözlemi var? Stable ve Unstable sayılarını ayrı ver."
```

`.env` veya gerçek API anahtarı gerekmez. Uygulama yerel Ollama bağlantısı için gizli olmayan `GRAPHRAG_API_KEY=ollama` yer tutucusunu kendisi ayarlar.

## Doğrulama

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Donmuş 600 soruluk benchmark, karşılaştırma ve örneklem-büyüklüğü trendi yeniden doğrulanmak istenirse:

```powershell
.\.venv\Scripts\python.exe .\benchmark_mof_600.py validate
.\.venv\Scripts\python.exe .\compare_mof_150_fair.py evaluate --system both --run-name fair_v6_600 --benchmark .\data\mof_benchmark_600_v1.json
.\.venv\Scripts\python.exe .\analyze_mof_trend.py --comparison .\results\mof_600_fair_v6_600_comparison.json --output-prefix mof_600_fair_v6_600_trend
```

600 soruluk benchmark ilk 150 vakayı değiştirmeden korur ve 450 yeni vakayla genişletir. Canlı karşılaştırmayı sıfırdan çalıştırmak için ikinci komutta `evaluate` yerine `run` yazılır; bu işlem Ollama kullanır ve uzun sürebilir.

Önceden üretilmiş indeks teslim klasöründe vardır. Sıfırdan yeniden oluşturmak için:

```powershell
.\.venv\Scripts\python.exe .\expanded_pipeline.py
.\.venv\Scripts\python.exe .\expanded_embeddings.py
.\.venv\Scripts\python.exe .\build_rich_evidence_index.py
```

İkinci komut Ollama `embeddinggemma` modelini kullanır ve ilk kurulumda zaman alabilir.

Yalnız global topluluk raporlarının türetilmiş özetleri yenilenecekse entity embedding'lerini silmeden şu komut kullanılabilir:

```powershell
.\.venv\Scripts\python.exe .\expanded_pipeline.py --reports-only
```

## Önemli dosyalar

- `RAPOR.md`: yöntem, karşılaştırma, sonuçlar ve sınırlılıklar
- `graphrag_app.py`: local/global GraphRAG uygulaması
- `expanded_pipeline.py`: geniş açık veri → GraphRAG BYOG dönüşümü
- `expanded_embeddings.py`: LanceDB embedding indeksi
- `entity_linker.py`: CSD/alias başlangıç entity eşleştirmesi
- `benchmark_mof_600.py`: ilk 150 vakayı koruyan 600 soruluk benchmark üretimi ve doğrulaması
- `compare_mof_150_fair.py`: structured query control ile hybrid GraphRAG'in eşit cevap koşullarındaki 150/600 değerlendirmesi
- `analyze_mof_trend.py`: 30–600 soru arasında tekrarlı, dengeli alt örneklem trend analizi
- `BENCHMARK_600_METODOLOJI.md`: 600 soruluk testin dağılımı, adalet protokolü ve bilimsel sınırı
- `build_rich_evidence_index.py`: yayın text-unit arama indeksi
- `mof_graphrag_expanded/output/manifest.json`: veri-build sayıları, kaynak hash'leri ve build kimliği
- `mof_graphrag_expanded/query_manifest.json`: teslimde kullanılan canlı sorgu ayarı ve prompt hash'leri
- `mof_graphrag_expanded/embedding_environment.json`: teslim edilen embedding modelinin digest'i
- `results/`: donmuş benchmark sonuçları
- `baseline_manifest.json`: benchmark ve beş yöntem checkpointinin donmuş SHA-256 kimlikleri
- `router_policy_v5.py`: cevap anahtarı kullanmayan, doğruluk-korumalı beş yöntemli yönlendirme politikası
- `analyze_router_v5.py`: yöntem, split, intent, router ve oracle analizini tek tabloda üretir
- `canonicalize_router_v5_checkpoints.py`: tekrar kayıt denetimi ve 1100 tekil satırlık kanonik snapshot üretimi
- `results/mof_1100_router_v5_all_methods.csv`: her soru için beş yöntemin sonucu ve seçilen router kararı

## Router v5 kısa sonucu

Donmuş 1100 soruluk deneyde Vector RAG `%7,9`, Hybrid RAG `%31,3`, HyDE RAG `%33,2`, GraphRAG `%66,5` ve Structured `%49,5` exact accuracy verdi. Beş yöntemi aday olarak kullanan güvenli router `804/1100 = %73,1` doğruluğa ulaştı; önceki güvenli router sonucunu birebir korudu. Yöntem seçimi Vector `14`, Hybrid `82`, HyDE `317`, GraphRAG `437`, Structured `250` soru oldu. Beş yöntemin oracle üst sınırı `%85,0` olsa da bu oran deploy edilebilir router sonucu değildir; cevap anahtarına bakılarak her soru için sonradan en doğru yöntemin seçilmesini gösterir.

Validation kümesinde Vector/Hybrid/HyDE'nin GraphRAG+Structured ikilisinin ikisinin de yanlış olduğu bir soruyu tek başına kurtardığı doğrulanmadı. Bu nedenle farklı cevapla override kuralı açılmadı. Test kümesinde görülen potansiyel kazanç, validation ile desteklenmeden politika tasarımında kullanılmadı. Bu karar doğruluğu düşürmemek ve test sızıntısını önlemek için bilinçlidir.

## Önceki GraphRAG sonucu

GraphRAG 20.523 MOF'a ölçeklendi. 600 soruluk finalde GraphRAG kanonik tam cevapta `437/600 (%72,8)`, alan doğruluğunda `%90,6`; yapılandırılmış sorgu kontrolü ise `304/600 (%50,7)` ve `%82,7` aldı. GraphRAG yalnız-yayın-metni sorularında `%87,5`, karma sorularda `%81,8` tam cevap verdi; yapılandırılmış kontrol global/trend sorularında `%73,9` ile GraphRAG'in `%67,2` sonucunu geçti. 30–600 soruluk dengeli alt örneklem trendinde genel fark yaklaşık 22 yüzde puanında kararlı kaldı. Katı JSON exact bilgi puanından ayrı tutuldu. Yapılandırılmış kontrol gerçek Neo4j/Knowledge Graph değildir; ayrıntı `RAPOR.md` dosyasındadır.

Lisans: kaynak kod MIT; MOF-ChemUnity veri dosyaları CC BY-NC 4.0 koşullarına tabidir.

## TextEdge / LLM-Prop genişletmesi

Nature'da yayımlanan LLM-Prop çalışmasının resmî kodu `external/LLM-Prop` altında, resmî tam TextEdge v1 verisi ve üç checkpoint ise proje içindeki veri/artifact klasörlerinde korunur. Bu çalışma LLM-Prop'u RAG olarak adlandırmaz: LLM-Prop görülmemiş kristal açıklamasından özellik tahmini yapan T5-encoder uzmanıdır; Vector, Hybrid, HyDE, Graph ve Structured ise bilgi getirme/yönlendirme uzmanlarıdır.

Tam veri denetiminde şu yeniden üretilebilirlik sorunları bulundu:

- Makale altı hedef özellik açıklıyor; indirilebilir CSV yalnız `band_gap`, `volume`, `is_gap_direct` içeriyor.
- Örnek CSV `structure`, tam CSV `cif_structure` adını kullanıyor.
- Test CSV 11.531 fiziksel satır içeriyor; 53 material_id'nin her biri 32 kez yer alıyor. Material_id başına tek satır bırakılınca makaledeki 9.888 test kaydı elde ediliyor.
- Resmî splitlerde 69 train-test material_id çakışması ve birebir aynı açıklama tekrarları var.
- `volume` ve `is_gap_direct` için train/validation/testte eksik etiketler bulunuyor.

`data/textedge_protocols/paper_compatible` makaledeki `125.098 / 9.945 / 9.888 = 144.931` sayısını yeniden üretir. `data/textedge_protocols/leakage_clean` ise daha önceki splitte aynı kimlik veya açıklaması geçen evaluation kayıtlarını çıkarır ve `125.098 / 9.902 / 9.775 = 144.775` sızıntısız kayıt bırakır. Son denetimde splitler arası kimlik ve açıklama çakışması sıfırdır.

Bu exact temizleme kimyasal yakınlığı engellemez. Yayın adayı deney için iki ek protokol vardır:

- `data/textedge_protocols/robust/composition_disjoint`: aynı indirgenmiş bileşimi tek splitte tutan, baştan gruplanmış eğitim protokolü.
- `data/textedge_protocols/robust/prototype_disjoint`: aynı anonim stokiyometri + uzay grubu + adlandırılmış yapı ailesini tek splitte tutan daha zor protokol.
- `data/textedge_protocols/ood_holdouts/composition_ood`: resmî train'i korur; validation/testte daha önce görülmüş bileşimleri çıkarır.
- `data/textedge_protocols/ood_holdouts/prototype_ood`: resmî train'i korur; validation/testte daha önce görülmüş prototipleri çıkarır.

İlk iki protokol modellerin baştan eğitilmesini gerektirir. OOD holdout protokolleri ise resmî train ile eğitilmiş checkpointleri yeniden eğitim yapmadan adil bir dağılım-dışı testte ölçmek içindir. Grup ataması hedef değerlerini kullanmaz.

Resmî makale altı kristal özelliğinin toplandığını yazsa da yayımlanan TextEdge CSV, açık kod ve checkpointler yalnız `band_gap`, `volume` ve `is_gap_direct` görevlerini içerir. `formation_energy_per_atom`, `energy_per_atom` ve `energy_above_hull` bu dağıtımda yoktur; proje bunları varmış gibi üretmez.

Eksik üç hedefi güncel Materials Project kaydıyla ayrı ve sürümlü bir veri setine eklemek için `MP_API_KEY` tanımlandıktan sonra `run_enrich_textedge_from_mp.ps1` çalıştırılır. Çıktı, 2022 etiketlerinin rekonstrüksiyonu olarak değil **güncel temporal snapshot** olarak işaretlenir; API anahtarı hiçbir dosyaya yazılmaz.

Yayın adayı nihai dış-test için ayrıca `run_build_mp_external_lockbox.ps1` bulunur. Güncel MP sürümü alfasayısal yeni bir kimlik ad alanı kullandığı için yalnız `material_id` ayrıklığı yeterli kabul edilmez. Ana protokol, eski TextEdge ile hem indirgenmiş bileşim hem de elementten bağımsız stokiyometri + uzay grubu prototipi çakışmayan 5.916 kayıtlık havuzdan hedef değerlerine bakmadan deterministik olarak 500 kristal seçer. Daha önce dondurulan 5.000 kayıtlık küme isteğe bağlı genişletme deneyi olarak korunur. Model girdileri ile etiketler ayrı dosyalara yazılır; veri tabanı sürümü ve dosya SHA-256 izleri manifestte saklanır. Materials Project `last_updated` alanı ilk oluşturulma tarihi olmadığından kesin creation-date temporal split iddiası yapılmaz.

```powershell
$env:MP_API_KEY="KENDI_MATERIALS_PROJECT_ANAHTARINIZ"
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_build_mp_external_lockbox.ps1
```

İlk çalıştırmada ayrı `.venv-mp` ortamı kurulur ve envanter indirilir. API anahtarı dosyaya kaydedilmez. Envanter önbelleği oluştuktan sonra aynı kilitli veri seti API çağrısı yapmadan yeniden üretilebilir.

LLM-Prop ile adil girdi eşleşmesi için kısa simetri cümlesi tek başına nihai girdi sayılmaz. Önce 20 kristallik Robocrystallographer uyumluluk pilotu, ardından kesilip devam ettirilebilen tam betimleme üretimi çalıştırılır:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_mp_robocrys_pilot.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_mp_robocrys_full.ps1
```

Tam çıktının en az `%95` Robocrys kapsamasına ulaşması zorunludur. Başarısız satırlar sessizce kısa betimlemeyle değiştirilmez; deney durur ve hata manifesti yazılır. Bu aşama etiket dosyasını okumaz.

Yeni veri protokollerini oluşturmak ve denetlemek için:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_build_robust_textedge.ps1
```

Mevcut validation-dondurulmuş routerı OOD test alt kümelerinde ölçmek için:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_evaluate_ood_router.ps1
```

OOD validation üzerinde ayrı router kapıları öğrenmek için:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_fit_ood_routers.ps1
```

Composition-OOD validation HyDE uzmanını etkinleştirirse, kapalı testte gerekli koşullu HyDE kayıtlarını üretip sonucu kesinleştirmek için aşağıdaki devam-komutu kullanılır. İşlem JSONL önbelleği sayesinde kesilirse kaldığı yerden devam eder:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_complete_composition_ood_hyde.ps1
```

Tamamlanan rastgele, yeni-bileşim ve yeni-prototip deneylerini tek hata atlasında karşılaştırmak için:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_textedge_research_analysis.ps1
```

Bu testler artık görülmüş olduğundan, sonraki model veya kapı ayarında kullanılmayacaklarını ve bir sonraki ana testin Materials Project temporal dış-kümesi olacağını dondurmak için:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_freeze_research_lockbox.ps1
```

Bu komut `results/textedge_research_lockbox_protocol_v3.json` dosyasına sonuç dosyalarının SHA-256 izlerini de yazar. Böylece daha sonra hangi sonucu gördükten sonra hangi kararın verildiği denetlenebilir.

Resmî checkpointlerin sızıntı-temiz validation tabanı `results/llmprop_validation_manifest.json` içinde dondurulmuştur:

- band gap: `0,260 eV MAE` (9.902/9.902 etiket)
- volume: `52,63 Å³ MAE` (9.897/9.902 etiket)
- is-gap-direct: `0,813 ROC-AUC` (9.897/9.902 etiket)

Band-gap checkpointinin anlamlı çıktısı, makale/koddaki z-score varsayımının aksine min-max geri ölçeklemeyle elde edilmiştir. Volume z-score, sınıflandırma ise ölçeklemesiz çalışır. Bu seçim validation'da sabitlenmiştir; test sonuçlarına göre ayar yapılmayacaktır.

TextEdge veri denetimi ve indeksleme:

```powershell
.\.venv\Scripts\python.exe -m textedge_router.audit --train .\data\textedge_protocols\leakage_clean\train.csv --validation .\data\textedge_protocols\leakage_clean\validation.csv --test .\data\textedge_protocols\leakage_clean\test.csv --output .\results\textedge_leakage_clean_audit.json
.\.venv\Scripts\python.exe -m textedge_router.index --train .\data\textedge_protocols\leakage_clean\train.csv --validation .\data\textedge_protocols\leakage_clean\validation.csv --test .\data\textedge_protocols\leakage_clean\test.csv --output .\data\textedge_protocols\leakage_clean\textedge.sqlite
```

Ayrıntılı bilimsel sınırlar ve router protokolü `TEXTEDGE_ROUTER_METODOLOJI.md` dosyasındadır.

### TextEdge sonuç panelini açma

VS Code terminalinde proje kökünde şu komut yeterlidir:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_textedge_project.ps1
```

Panel yalnız görülmemiş kristal özellik tahmini deneyini gösterir. Önceki indexed-QA testindeki `%94,83`, soruların büyük çoğunluğunun veritabanında mevcut değerlerden kesin sorguyla cevaplanması nedeniyle genel router başarısı veya LLM-Prop iyileşmesi olarak kullanılmaz. Yayın adayı ana deney; Vector, Hybrid, HyDE, Relation-Graph ve Structured uzmanların yalnız eğitim kayıtlarından kanıt getirdiği, seçimin validation'da dondurulduğu leakage-clean prediction testidir.

Beş uzmanlı prediction deneyini kaldığı yerden yürütmek için:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_five_expert_router.ps1
```

İlerlemeyi ve doğrulanmış final sonucu ayrı terminalde açmak için:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_textedge_project.ps1
```
