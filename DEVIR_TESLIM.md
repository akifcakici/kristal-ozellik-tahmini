# KAPSAMLI DEVİR TESLİM — MOF RAG Router ve TextEdge Yayın Çalışması

**Son güncelleme:** 27 Ağustos 2026  
**Proje sahibi:** Akif Emre Çakıcı  
**Aktif dizin:** `C:\Users\B082567\Desktop\son_proje`  
**Durum:** Yeni ve bağımsız 150 kristallik nihai doğrulama çalışıyor.

## 1. Bu dosyanın amacı

Bu dosya yalnız son kod durumunu değil, sohbet boyunca gelişen araştırma amacını, hocanın beklentilerini, kavramsal ve teknik hataları, deneylerin neden değiştiğini, hangi sonucun hangi görev için geçerli olduğunu ve yeni bir sohbetin kullanıcıyla nasıl devam etmesi gerektiğini aktarır.

Yeni sohbet önce bu dosyayı tamamen okumalıdır. Eski bir yüzdeyi yeni deneyin sonucu gibi kullanmamalı, indexed-QA ile kristal özellik tahminini karıştırmamalı ve test sonucuna bakarak yapay başarı üretmemelidir.

## 2. Kullanıcı ve iletişim bağlamı

- Kullanıcı **Akif Emre Çakıcı**, staj çalışmasını **Aydın Bey** ile yürütüyor.
- Akif teknik ayrıntılara tamamen hâkim olmadığını söylüyor. Önce sade Türkçe, ardından gerekirse teknik ayrıntı verilmeli.
- Sık sorduğu sorular: “Ben ne yaptım?”, “Router nedir?”, “MAE nedir?”, “Hocaya ne diyeceğim?”
- Hocaya WhatsApp mesajları kısa olmalı; akademik rapor metni WhatsApp’a aynen verilmemeli.
- Hoca Akif’in istekli, deneyen, öğrenen ve yeni bir şey keşfeden biri olduğunu görmek istiyor.
- Hoca grafiklerden hoşlanıyor; yalnız literatür özeti değil deneysel keşif istiyor.
- Hoca önceki router sonucunu beğendi ve başarılı olursa çalışmayı makale olarak yayımlamak istediğini söyledi.
- Akif umut verici sonuç istiyor; buna rağmen sonuç uydurulmamalı, metodolojik hata saklanmamalı.
- Geçmişte hatalı pipeline’lar saat kaybettirdi. Uzun çalıştırmadan önce split, veri yolu, politika/model hash’i, resume ve etiket körlüğü kontrol edilmeli.

## 3. Hocanın beklentisinin gelişimi

### İlk MOF hedefi

Yaklaşık 20 bin MOF için Knowledge Graph yerine GraphRAG kullanılıp kullanılamayacağını ve doğruluğun artıp artmadığını araştırmak.

### RAG ailesi ve router hedefi

Hoca Vector, Hybrid, Graph ve Structured sonuçlarını aynı 1100 soru üzerinde görmek; soruları intent sınıflarına ayırmak ve her soruyu uygun uzmana gönderen router tasarlamak istedi. Özellikle GraphRAG’in başarısız olduğu `comparison`, `aggregation`, `cross-property` ve `multi-hop` soruların diğer uzmanlara gönderilmesini söyledi.

### Yayın çalışmasına dönüşüm

Hoca Nature/npj Computational Materials tarafındaki TextEdge/LLM-Prop çalışmasının veri tabanı ve yöntem tarafında geliştirilebileceğini, mevcut router yaklaşımının bu sisteme bağlanmasının güçlü sonuç verebileceğini söyledi.

Bugünkü ana araştırma sorusu:

> Tek bir LLM-Prop tahminine güvenmek yerine Vector, Hybrid, HyDE, Relation-Graph ve Structured uzmanları özellik ve güven durumuna göre yönlendiren, sızıntıya dayanıklı bir router yeni ve görülmemiş kristallerde hatayı azaltabilir mi?

## 4. Eski proje sınırları

- `projem2tekrar` eski projedir. Akif bu proje ile bağlantının kesilmesini istedi. Silinmemeli fakat aktif kaynak olarak kullanılmamalıdır.
- Aktif çalışma yalnız `C:\Users\B082567\Desktop\son_proje` içindedir.
- Eski MOF klasörleri ve eski teslimler yeni TextEdge çalışmasının kaynağı gibi gösterilmemelidir.

## 5. İlk MOF soru-cevap projesi

İlk sistem yaklaşık 20 bin MOF ve 30’dan 1100’e genişleyen soru benchmarkı üzerinde çalıştı.

### İlk değerlendirme hatası

`strict_typed_equal` nedeniyle GraphRAG içerik olarak doğru yanıt verse bile biçim yüzünden yanlış sayılabiliyordu. Örneğin beklenen `1.25` iken `"1.25"` veya `1.25 eV` sıfır puan alabiliyordu.

Düzeltmeler:

- Bilgi doğruluğu ve JSON biçim doğruluğu ayrıldı.
- Sayı/birim/metin normalizasyonu eklendi.
- Global GraphRAG bölüm sonuçları birleştirildi.
- Gereksiz bağlam temizlendi.

### Knowledge Graph kavram hatası

Structured yöntem gerçek Neo4j/LLM-to-Cypher Knowledge Graph değildi. Tablo/Parquet üzerinde deterministik yapılandırılmış tahmin/sorgu kontrolüydü.

Bu nedenle:

- “Neo4j kullandık” denmemeli.
- “Knowledge Graph’in kusursuz üst sınırı” kesin iddiası yapılmamalı.
- Doğru ad: **Structured / yapılandırılmış sorgu kontrolü**.

Hoca “Neo4j kullanmadıysan ne kullandın?” derse:

> Neo4j kurmadım. MOF özelliklerini yapılandırılmış tablolardan deterministik olarak sorgulayan bir Structured baseline kullandım; GraphRAG ve retrieval yöntemlerini bununla karşılaştırdım.

### 1100 soruluk indexed-QA sonuçları

| Yöntem | Accuracy |
|---|---:|
| Vector RAG | %7,9 |
| Hybrid RAG | %31,3 |
| HyDE RAG | %33,2 |
| GraphRAG | %66,5 |
| Structured | %49,5 |
| Router | %73,1 |
| Oracle üst sınırı | %85,0 |

Bu sonuçlar **indexed soru-cevap** deneyine aittir. TextEdge görülmemiş kristal tahminiyle aynı görev değildir. Bu yüzdeler mevcut MAE/ROC-AUC sonuçlarıyla karıştırılmamalıdır.

### Intent ve router

Kullanılan ana intent sınıfları:

- direct lookup
- aggregation
- comparison
- cross-property
- multi-hop
- semantic

Router ayrı bir RAG değildir; soru veya tahmin örneği için uygun uzmanı seçen yönlendirme katmanıdır.

## 6. TextEdge/LLM-Prop görevi

LLM-Prop, kristal yapısından üretilen doğal dil açıklamasını T5 tabanlı modele vererek özellik tahmin eder. Resmi checkpointler güvenli taban olarak kullanılır.

Erişilebilir hedefler:

- `band_gap`
- `volume`
- `is_gap_direct`

Makale daha fazla hedef tanımlasa bile yayımlanan CSV/checkpointlerde bulunmayan hedefler uydurulmadı.

### Metrikler

- Band gap ve hacim: **MAE**, düşük iyidir.
- Direct/indirect: **ROC-AUC**, yüksek iyidir.
- Tek bir “router doğruluğu %X” kullanmak bilimsel olarak doğru değildir.

### Basit kavramlar

- **Band gap:** Elektronun iletken hâle geçmesi için gereken enerji farkı.
- **Direct gap:** Momentum değiştirmeden enerji geçişi mümkündür.
- **Indirect gap:** Geçiş için momentum/fonon katkısı gerekir.
- **MAE:** Tahmin-gerçek mutlak farklarının ortalaması; azalması iyidir.
- **LLM-Prop:** RAG değil; T5 tabanlı özellik tahmin modeli ve güvenli baseline’dır.

## 7. Uzmanlar ve teknolojiler

- **LLM-Prop:** Resmi T5 checkpointleri; güvenli fallback.
- **Vector RAG:** 512 boyutlu T5 embedding, LanceDB, cosine benzerliği, train-only komşular.
- **Hybrid RAG:** Dense Vector + lexical retrieval; ağırlıklar validation’da belirlenir.
- **HyDE RAG:** Qwen3:4b varsayımsal kristal açıklaması üretir; dense/sparse ayrışmasında koşullu çalışır.
- **Relation-Graph:** Neo4j değildir; malzeme-element ilişkilerinden train-only komşuluk kurar.
- **Structured:** Bileşimden 94 özellik çıkaran dondurulmuş gradient boosting uzmanı.
- **Router:** Uzmanları ve güvenli fallback’i seçer; kendi başına RAG değildir.

## 8. Veri tabanı ve lockbox

- Kaynak: Materials Project Summary API
- Snapshot: `2026.04.13`
- Envanter: 154.377 kristal
- Uygun dış satır: 154.373
- Leakage-clean train: yaklaşık 125 bin kristal
- Dış lockbox: 5.000 satır
- Etiketler ayrı `external_labels_sealed.csv` dosyasında

Bu split katı creation-date temporal split değildir. `last_updated` oluşturulma tarihi olmadığı için “post-TextEdge temporal test” denmemeli. Doğru ad: **current external material-ID-disjoint snapshot**.

Materials Project API anahtarı dosyaya/loga yazılmamalı ve sohbet içinde paylaşılmamalıdır.

## 9. Bilimsel protokol

1. Test etiketi router kararına verilmez.
2. Tahmin tamamlanır ve SHA-256 ile dondurulur.
3. Etiketler bundan sonra açılır.
4. Sonucu görülüp politika değiştirilen küme artık nihai test değil validation’dır.
5. Yeni politika yeni dokunulmamış test gerektirir.
6. Başarısız sonuç saklanmaz.
7. Her hedef kendi metriğiyle raporlanır.
8. Bootstrap %95 güven aralığı kullanılır.
9. Farklı zorluktaki kümelerin ham MAE’si doğrudan “başarı düştü/arttı” diye yorumlanmaz; tabana göre etki de incelenir.

## 10. TextEdge deney kronolojisi

### 10.1 İlk 249 kristal — kalibrasyon

Klasör: `results\mp_external_249`

Doğru dondurulmuş kaynaklar:

- Politika: `results\ood_router\composition_ood\router_policy.json`
- Model: `results\ood_router\composition_ood\router_model.joblib`
- Politika SHA-256: `F7CF4502DEF7063496794E36FAC338E01D6A56ED1A6A31725F36C1AD88488C72`

**Kritik:** `results\five_expert_router_policy.json` sonradan değişmiştir. 25 pilotunun doğru politikası değildir.

### 10.2 İlk pilot — 25 kristal

Klasör: `results\mp_external_confirm25`

Eski V/S/S:

- Band gap → Vector
- Volume → Structured
- Direct/indirect → Structured

| Hedef | Güvenli taban | Router | Etki |
|---|---:|---:|---:|
| Band gap MAE | 1,44185 | 1,42377 | %1,25 hata azalması |
| Volume MAE | 1195,13 | 1098,52 | %8,08 hata azalması |
| Direct ROC-AUC | 0,54487 | 0,71154 | +0,16667 |

Hoca sonucu ilginç buldu fakat 25 kristali az bulup 150 istedi.

İlk 25 dağılımı:

- Ortalama band gap: 1,943 eV
- Medyan band gap: 2,355 eV
- Metalik oran: %4
- Ortalama hacim: 1549,95 Å³
- Direct-gap oranı: %52

Küme büyük hacimli ve yarı iletken ağırlıklı olduğu için iyimserdi.

### 10.3 Eski router ile genişletilmiş 150

Klasör: `results\mp_external_confirm150`

- 150 benzersiz kristal
- Eski 25’in tamamı içeride
- Önceki 249 ile overlap: 0
- Tahmin sırasında hedefler boş
- Aynı V/S/S politika

| Hedef | Güvenli taban | Eski router | Etki |
|---|---:|---:|---:|
| Band gap MAE | 1,13336 | 1,14312 | %0,86 hata artışı |
| Volume MAE | 353,935 | 343,269 | %3,01 hata azalması |
| Direct ROC-AUC | 0,57657 | 0,76242 | +0,18585 |

Bootstrap %95 CI:

- Band gap: yaklaşık `[-0,01736, -0,00200]` — Vector zarar verdi.
- Volume: yaklaşık `[0,70, 20,64]` — toplam iyileşme destekli.
- Direct: yaklaşık `[0,0369, 0,3299]` — güçlü iyileşme.

Yeni eklenen 125 ayrı incelendi:

- Band gap: %1,43 kötüleşme
- Volume: %3,51 kötüleşme
- Direct: 0,6062 → 0,7537

Yeni 125 dağılımı:

- Ortalama band gap: 0,975 eV
- Medyan band gap: 0,0893 eV
- Metalik oran: %40,8
- Ortalama hacim: 427,90 Å³
- Direct-gap oranı: %16,8

Keşif:

- Direct/indirect Structured rotası genellendi.
- Hacim başarısı kristal rejimine bağlı.
- Vector band-gap tahminini yaklaşık +0,048 eV kaydırıp metalik/düşük-gap grupta zarar verdi.

Bu 150’nin sonucu politika geliştirmede kullanıldığı için artık **secondary validation**’dır; yeni politikanın nihai testi değildir.

## 11. Yakalanan ve düzeltilen hatalar

### Eksik Vector split

Hata: `missing external_confirm150 vector for mp-aaafyirb`

Neden: Yeni kristallerin dense sorgu embeddingleri LanceDB’ye eklenmemişti. Pipeline’a T5 external embedding aşaması eklendi.

### Yanlış politika sürümü

İlk 150 çalıştırmasında sonradan değişen politika kullanıldı. Hash denetiminde yakalandı.

- Yanlış hash: `13EF14AC...`
- Doğru hash: `F7CF4502...`

Composition-OOD politika/model bağlandı ve sonuç yeniden üretildi.

### Robocrys donmaları

Bazı kristaller CrystalNN/StructureMatcher’da çok uzun kalıyordu. Çözüm:

- Her yöntem ayrı process
- Yöntem başına timeout
- default CrystalNN, relaxed CrystalNN, MinimumDistanceNN
- Anlık JSONL cache
- Resume
- Kaynak sırasını koruyan üç worker
- Yeterli usable satırda durma

### HyDE doğrulama

Geçersiz/token sınırındaki üretimler “başarılı HyDE” diye raporlanmamalı. Durum ve coverage kaydediliyor. HyDE yalnız bir uzman; tek başına güçlü varsayılmıyor.

### Görev/metrik karışıklığı

Eski `%94,83`, `%73,1` gibi sonuçlar indexed-QA accuracy’sidir. TextEdge prediction MAE/ROC-AUC’tur.

## 12. Yeni muhafazakâr router

Geliştirme verileri:

- 249 kristal: beş katlı hash tabanlı CV
- Eski 150: secondary validation

Dosya: `results\conservative_router_policy_frozen.json`  
Kod: `textedge_router\conservative_router.py`  
SHA-256: `5507B0B5C70871A266B4D30AD3D58AFC0521423BFAB9AA1CA75EA70C169EA48F`

Kurallar:

1. Band gap → güvenli taban; Vector secondary validation’da başarısız.
2. Volume → `abs(structured - safe_baseline) > 80 Å³` ise Structured, değilse taban.
3. Direct/indirect → Structured.

Hacim eşiği beş fold’un beşinde de tam 80 Å³ çıktı. MAE kazançları: 59,70; 66,32; 72,96; 70,81; 81,48.

Direct Structured AUC kazançları beş fold’da da pozitif: +0,1713; +0,2015; +0,4524; +0,1807; +0,1889.

Eski 150’de yalnız keşifsel yeni politika:

- Band gap: tabanla eşit; zarar önlenir.
- Volume: yaklaşık %5,87 hata azalması; eski politika %3,01.
- Direct: 0,5766 → 0,7624.

Bu nihai yayın testi değildir çünkü eski 150 politika seçiminde kullanıldı.

## 13. Şu anda çalışan yeni 150 nihai test

Amaç: Muhafazakâr politikayı önceki 249 ve secondary-validation 150 ile çakışmayan, etiketi politika geliştirilirken açılmamış 150 yeni kristalde sınamak.

Komut:

```powershell
cd "C:\Users\B082567\Desktop\son_proje"
$env:MP_API_KEY = (Get-Clipboard -Raw).Trim()
$env:MP_API_KEY.Length
& .\run_mp_external_confirm150.ps1 -NewTest
```

API key uzunluğu 32 olmalı; anahtar paylaşılmamalı.

Çıktı: `results\mp_external_conservative_test150`

Pencere:

- Offset 750–1249
- 500 aday
- İlk 150 kullanılabilir Robocrys açıklaması

**27 Ağustos 2026 21:11 durumu:**

- Usable: 116/150
- Timed out: 113
- Pending: 271
- Ana PID: 24180
- Alt PID: 27744
- Process aktif; final manifest henüz yok.

Uzun sürme nedeni: zor kristallerde üç yöntem 35 saniyeye kadar bekleyebilir. Oxidation state/radius, OpenBabel ve `gcd deprecated` mesajları uyarıdır, hata değildir.

Terminal kapanırsa cache korunur; aynı komut resume eder. Aktifken ikinci kez başlatma.

## 14. Nihai deney bitince zorunlu denetim

1. `13/13 Tamamlandi` görülmeli.
2. `results\mp_external_conservative_test150\confirmation_evaluation.json` oluşmalı.
3. Satır = 150, benzersiz ID = 150.
4. Önceki 249 ile overlap = 0.
5. Eski validation 150 ile overlap = 0.
6. Blind hedef sütunları tahminden önce boş.
7. Source policy hash = `F7CF4502...`.
8. Conservative policy hash = `5507B0B5...`.
9. Prediction hash manifestle eşleşmeli.
10. Band-gap router her satırda safe baseline ile aynı olmalı.
11. Volume seçimleri Structured ve safe_baseline içermeli.
12. Direct seçimleri 150 Structured olmalı.
13. Bootstrap %95 CI incelenmeli.
14. Testler yeniden çalışmalı.

```powershell
.\.venv\Scripts\python.exe -m pytest .\test_textedge_router.py -q --basetemp=.\.pytest_tmp_final
```

Son bilinen test: `28 passed`.

## 15. Nihai test nasıl yorumlanacak?

Beklenti:

- Band gap: tabanla aynı, zarar yok.
- Volume: koşullu Structured MAE’yi azaltmalı.
- Direct: Structured ROC-AUC’yi yükseltmeli.

İyi çıkarsa ana yayın sonucu olabilir. Bazı hedeflerde iyi çıkarsa iddia daraltılır:

> Router her hedefi iyileştirmez; özellik ve güven rejimine bağlı güvenli yönlendirme belirli hedeflerde tutarlı kazanç sağlar.

Kötü çıkarsa sonuç saklanmaz ve aynı 150 üzerinde yeniden ayar yapılmaz. Yeni değişiklik gerekirse bu küme geliştirme verisine dönüşür ve başka dokunulmamış test gerekir.

## 16. Hedeflenen makale katkısı

1. TextEdge/LLM-Prop hattının sızıntıya dayanıklı yeniden değerlendirilmesi.
2. Güncel Materials Project dış lockbox.
3. LLM-Prop, Vector, Hybrid, HyDE, Relation-Graph ve Structured uzmanların aynı görülmemiş kristallerde karşılaştırılması.
4. Özellik bazlı fallback destekli güvenli router.
5. Dağılım değişiminde küçük pilotun neden yanıltıcı olduğunun gösterilmesi.
6. Metalik/düşük-gap ve büyük hacim rejimi hata analizi.
7. Hash, manifest, blind prediction ve bootstrap ile tekrar üretilebilir protokol.

Muhtemel ana mesaj:

> Tek bir uzman bütün kristal özelliklerinde üstün değildir. Özellik ve güven rejimine göre dondurulmuş, fallback destekli router bazı hedeflerde genellenebilir iyileşme sağlarken zayıf hedeflerde tabanı korur.

## 17. Hocaya anlatılacak sade metin

> Hocam, önceki 25 kristallik pilotta router üç hedefte de iyi görünmüştü. Örneklemi 150’ye çıkarınca ilk 25’in büyük hacimli ve çoğunlukla yarı iletken kristallerden oluştuğunu gördüm. Yeni kristallerde direct/indirect yönlendirmesi güçlü kaldı, hacim başarısı kristal rejimine bağlı çıktı, band-gap Vector rotası ise metalik kristallerde zarar verdi. Bunun üzerine test etiketine göre rastgele ayar yapmak yerine 249 kristalde beş katlı çapraz doğrulama yaptım. Band gap’i güvenli tabana aldım, hacimde yalnız uzmanlar 80 Å³’ten fazla ayrışınca Structured kullandım ve direct/indirect için Structured rotasını korudum. Şimdi bu dondurulmuş politikayı önceki örneklerle çakışmayan 150 yeni kristalde test ediyorum.

## 18. Rapor kuralları

Akif’in kesin istekleri:

- Beyaz arka plan
- Siyah başlıklar
- İçindekiler yok
- Kaynakça bölümü yok (yeniden istemedikçe)
- Alt/üst bilgi yok
- Bol grafik
- Tablolar tamamen siyah-beyaz ve cansız olmayacak
- Yazılar üst üste binmeyecek; PDF sayfa sayfa render edilip kontrol edilecek
- Önce çalışma ve araştırma sorusu açıklanacak
- Deneysel birinci tekil dil kullanılabilir
- Yapay zekâ klişeleri ve aşırı iddia olmayacak
- “v2/v3/v4”, “yayın iddialarının kanıt düzeyi” gibi tuhaf başlıklar kullanılmayacak
- Ad: **Akif Emre Çakıcı**

Nihai test bitmeden rapor güncellenmemeli.

## 19. Kaçınılacak ifadeler

- “Neo4j kullandık.”
- “Structured, KG’nin kusursuz üst sınırıdır.”
- “Router doğruluğu %X” (TextEdge için tek yüzde yok).
- “Her hedefte başarı arttı.”
- “Materials Project split kesin temporal split.”
- “HyDE her kristalde çalıştı.”
- “Relation-Graph Neo4j’dir.”

Doğru ifadeler:

- “Structured bileşim tabanlı tahmin uzmanı.”
- “Relation-Graph train-only komşuluk uzmanı.”
- “150 secondary validation’da band-gap rotası genellenmedi.”
- “Yeni politika bağımsız testten önce donduruldu.”
- “Hacimde MAE, direct/indirect için ROC-AUC raporlandı.”

## 20. Önemli dosyalar

### Çalıştırma

- `run_mp_external_confirm150.ps1`
  - Normal: eski 150
  - `-NewTest`: yeni muhafazakâr final 150

### Kod

- `textedge_router\mp_robocrys_enrichment.py`
- `textedge_router\dense_retriever.py`
- `textedge_router\vector_predictor.py`
- `textedge_router\lexical_predictor.py`
- `textedge_router\graph_predictor.py`
- `textedge_router\structured_predictor.py`
- `textedge_router\hyde_predictor.py`
- `textedge_router\prediction_router_v2.py`
- `textedge_router\confirmation_router.py`
- `textedge_router\conservative_router.py`
- `textedge_router\external_lockbox_evaluate.py`
- `textedge_router\confirmation_audit.py`

### Sonuç/politika

- 249: `results\mp_external_249`
- 25: `results\mp_external_confirm25`
- Eski 150 validation: `results\mp_external_confirm150`
- Yeni final 150: `results\mp_external_conservative_test150`
- Doğru kaynak politika: `results\ood_router\composition_ood\router_policy.json`
- Doğru kaynak model: `results\ood_router\composition_ood\router_model.joblib`
- Yeni politika: `results\conservative_router_policy_frozen.json`

### Veri

- `data\textedge_protocols\leakage_clean`
- `data\textedge_protocols\mp_current_external_strict_lockbox_500`
- `data\textedge_protocols\mp_current_external_strict_lockbox`

## 21. Yeni sohbetin ilk adımları

1. Bu dosyayı tamamen oku.
2. Aktif process kontrolü yap; aynı deneyi ikinci kez başlatma.
3. Yeni final pencerenin usable/timed_out/pending durumunu kontrol et.
4. Final oluşmuşsa bütün hash, overlap ve satır denetimlerini yap.
5. Sonucu üç hedef için ayrı ve sade açıkla.
6. Kontroller bitmeden rapor veya hocaya kesin başarı mesajı hazırlama.

## 22. En kısa mevcut durum

İlk 25 umut vericiydi fakat temsil edici değildi. Eski router 150’ye genişletilince direct başarısı korundu, hacim etkisi zayıfladı ve band-gap Vector rotası zarar verdi. 249 kristalde beş katlı CV ve 150 secondary validation ile band gap’te fallback, hacimde 80 Å³ güven kapısı ve direct’te Structured içeren muhafazakâr politika donduruldu. Şu anda bu politika önceki tüm kümelerden bağımsız 150 yeni kristalde test ediliyor. Makale kararı bu test ve alt grup analizi tamamlandıktan sonra verilecek.

