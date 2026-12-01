# Yerel yeniden kurulum

Bu paket kayıp kaynaklardan kurtarılmadı; mevcut test, import ve PowerShell
arayüzlerinden yeniden yazıldı. Eski bilimsel sonuçları veya resmi model
ağırlıklarını yeniden ürettiğini iddia etmez.

## Sözleşmeler

- CSV: `material_id`, `formula`, `description` (veya `cif_structure`),
  `band_gap`, `volume`, `is_gap_direct`. Eksik etiketler boş bırakılır.
- Tahmin: `material_id`, `prediction_<property>`; router:
  `safe_baseline_<property>`, `router_<property>`,
  `selected_method_<property>`. Gold yalnız değerlendirme aşamasında eklenir.
- İndeks sadece train etiketlerini tahmin uzmanlarına açar. QA için
  ayrı, split etiketli SQLite/FTS5 tablosu vardır.
- Vector: yerel TF-IDF + cosine; Graph: material-element iki parçalı grafı;
  Hybrid: lexical/dense RRF; HyDE: açıkça seçilen simülasyon veya Ollama.
- LLM-Prop: açıkça seçilen deterministik simülasyon ya da kullanıcının
  gerçek model adapteri. Simülasyon hiçbir zaman resmi T5 modeli sayılmaz.
- Structured: bileşim özelliklerinde train-only ExtraTrees.
- Router: validation'ın deterministik calibration/holdout yarıları;
  calibration'da aday seçimi, holdout'ta eşleştirilmiş bootstrap testi.
  Kazanç yoksa temel model korunur. Test etiketi seçimde kullanılmaz.
  Yeniden yazılan ana kapı özellik başına sabit uzman seçer; kayıp eski
  örnek-bazlı hata tahmin modelinin birebir kopyası değildir. Joblib model
  dosyası bu validation-seçilmiş rota tablosunu saklar. Ayrı muhafazakâr
  router, açık uzman tahminleri üzerinden örnek bazında anlaşmazlık eşiği uygular.
- Varsayılan örnekler tamamen SENTETİKTİR. Tarihsel hash dosyaları korunur;
  sentetik dosyalar onların yerine yazılmaz.

## Çalıştırma

`run_reconstructed.ps1` örnek veriyi hazırlar, indeksi kurar, tüm uzmanları
çalıştırır, politikayı validation ile dondurur ve ayrılmış testte değerlendirir.
`run_reconstructed.ps1 -Test` ayrıca tüm yerel testleri çalıştırır.

Eski tam veri gerektiren testler kaynakları yoksa açık gerekçeyle skip edilir;
başarılı olarak gösterilmez. Mevcut eski benchmark sonuçları doğrulanmamıştır.
Örnek panel `run_textedge_project.ps1` ile açılır.

Yeni bir kristal açıklamasını tüm uzmanlara vermek için:

```powershell
.\.venv\Scripts\python.exe -m textedge_router.predict_new --backend mock --formula NaCl --description "NaCl crystallizes in the cubic Fm-3m space group."
```

Buradaki tahminler de sentetik eğitim ve simülasyon kullanır. Ayrı küçük MOF
grafı `build_demo_mof_index.py` ile `mof_graphrag_expanded/demo/output` altında
oluşturulur. Bu dosyalar eski Microsoft GraphRAG indeksinin yerine geçirilmez.
Tarihsel tam veri/API/checkpoint gerektiren komut dosyaları özgün deneyleri
geri getirmez; yeni yerel giriş `run_reconstructed.ps1`'dir.

## Gerçek model adapteri

`python -m textedge_router.llmprop_inference --backend adapter --adapter
module:function ...` seçeneği, `(rows, property_name, checkpoint)` alan ve
aynı sırada sayısal tahmin döndüren bir fonksiyonu çağırır. Resmi checkpoint
elde olmadan sessizce simülasyona dönmez. Torch/Transformers ve resmi
checkpoint mimarisi bu yeniden kurulumun doğrulanmış parçası değildir.

## Sınırlar

Eski 125 bin train / 150 bağımsız test, eski öğrenilmiş kapı ve 80 Å³
eşiğinin bilimsel doğrulaması geri getirilemez. Bu hat çalıştırılabilir bir
yeniden uygulamadır. Küçük örneklerin metrikleri araştırma sonucu değildir.
Robocrys modülü önceden üretilmiş açıklama cache'lerini işler; gerçek CIF'ten
açıklama üretimi için Robocrystallographer sağlayıcısı ayrıca gerekir.

## 26 Ekim 2026 doğrulaması

- Python 3.12 ortamı ve bağımlılıklar kuruldu; `pip check` temiz.
- 43 Python modülü yazıldı. Mevcut kaynaklardaki 33 modül / 66 import
  sembolünün tamamı bulundu (`results/demo/contract-audit.json`).
- Tam koşu: **94 geçti, 35 atlandı, 0 hata**. Atlananlar özgün araştırma
  kaynaklarını gerektirir. Hiçbiri sahte dosyalarla başarılı gösterilmedi.
- Örnek deney, yeni kristal tahmin komutu, 28 CLI yardım girişi, veri sızıntısı
  karşı kontrolleri, politika/model bütünlüğü ve eski robust-split komutu doğrulandı.
- Panel HTTP 200 döndürdü ve sentetik uyarısı denetlendi.
- Ayrıntılı kayıtlar: `results/demo/test-results.xml`, `verification.json`,
  `summary.json`, `router_policy.json`, `evaluation.json`.

Sentetik örnekte validation güçlü kazanç göstermediği için üç hedefte de
güvenli temel model korunmuştur. Kontrollü ayrı test, açıkça daha iyi uzman
olduğunda kapının etkinleştiğini; daha kötü adaylarda kapalı kaldığını doğrular.
