# PROJE DEVİR TESLİMİ — RAG-Router / LLM-Prop Kristal Özellik Tahmini

Bu belge başka bir ChatGPT hesabına doğrudan gönderilecek çalışma bağlamıdır. Önce tamamı okunmalı, sonra yalnızca burada yazan dosya ve sonuçlara dayanılarak ilerlenmelidir.

## 0. Kritik kimlik ve çalışma kuralları

- Proje sahibi: Akif Emre Çakıcı.
- Güncel çalışma dizini: C:\Users\b_cakici\Desktop\son_proje.
- Eski DEVIR_TESLIM.md dosyası daha eski bir aşamaya ve eski kullanıcı yoluna aittir; bu dosya güncel durum için önceliklidir.
- V7, V8, V9 ve V10 klasörleri tarihsel deneyleri içerir. Eski sonuçlar ve önbellekler silinmemeli, üzerine yazılmamalı ve birbirine karıştırılmamalıdır.
- API anahtarları, Ollama cevapları ve kişisel sırlar sohbet mesajına yazılmamalıdır.
- Uzun süren indirme, embedding, Qwen, Robocrys, StructureMatcher veya test çalıştırmadan önce salt-okunur durum kontrolü yapılmalıdır.
- Bir sonuç yalnızca JSON/manifest/lock dosyası gerçekten tamamlandıysa raporlanmalıdır.
- Test etiketleri politika veya uzman seçimi için kullanılamaz. Doğru sıra: girdi kilidi → tahmin kilidi → SHA-256 → etiket açma → puanlama.
- Sonuç görülüp eşik değiştirilen küme artık bağımsız test değildir; geliştirme/retrospektif olarak adlandırılmalıdır.
- Başarısız veya belirsiz sonuçlar gizlenmemeli, “router her hedefte kazanır” gibi bir cümle kurulmamalıdır.

## 1. Projenin gerçek amacı

İlk staj projesinin amacı, tek başına çalışan LLM-Prop kristal özellik tahminini birden fazla retrieval/öğrenme uzmanıyla karşılaştırmak ve her kristal için en güvenilir kanalı seçen bir Router kurmaktı.

Ana araştırma sorusu:

Aynı maskelenmiş kristal metnini gören LLM-Prop, Vector RAG, Hybrid RAG, Element-Motif Graph, HyDE ve Structured uzmanları arasında güven sinyallerine göre seçim yapan, sızıntısız bir Router; volume, band_gap ve is_gap_direct hedeflerinde LLM-Prop’un hatasını dış ve görülmemiş kristallerde azaltabilir mi?

Hedefler:
- volume: sürekli değer, Å³, temel ölçüt MAE/RMSE/R²/MedAE.
- band_gap: sürekli değer, eV, temel ölçüt MAE/RMSE/R²/MedAE.
- is_gap_direct: ikili hedef, temel ölçüt ROC-AUC; ikincil ölçüt Brier kaybı.

MAE ve Brier düşük oldukça, ROC-AUC yüksek oldukça iyidir. MOF soru-cevap benchmarkındaki accuracy yüzdeleri bu kristal tahmin metrikleriyle karıştırılmamalıdır.

## 2. İki ayrı tarihi hat

### 2.1 Eski MOF / GraphRAG hattı

İlk çalışma yaklaşık 20 bin MOF ve 30–1100 soru üzerinde GraphRAG, Vector, Hybrid, HyDE ve Structured karşılaştırmasıydı. Bu hat indexed soru-cevap görevidir; TextEdge kristal tahmini değildir.

Eski indexed-QA sonuçları: Vector %7,9; Hybrid %31,3; HyDE %33,2; GraphRAG %66,5; Structured %49,5; Router %73,1. Bu yüzdeler yalnızca eski MOF soru-cevap görevinde kullanılmalıdır.

Structured burada Neo4j değildir. Tablo/Parquet özelliklerinden deterministik yapılandırılmış sorgu/tahmin kontrolüdür. “Neo4j kullandık” denmemelidir.

Ana eski dosyalar:
- textedge_router/
- mof_graphrag_expanded/
- benchmark_mof_150.py, benchmark_mof_600.py, benchmark_mof_1100.py
- test_textedge_router.py, test_graphrag_app.py, graphrag_app.py
- run_reconstructed.ps1, run_real_research.ps1

### 2.2 Güncel TextEdge / LLM-Prop hattı

Bu hat doğal dil kristal açıklamasından özellik tahmin eder. LLM-Prop güvenli baseline’dır; Router onun yerine geçen sihirli tek model değil, uzman tahminlerini birleştiren/seçen karar katmanıdır.

## 3. Dizin haritası

### Kök dosyalar

- README.md: tarihsel genel açıklama.
- REAL_RESEARCH.md, SEMANTIC_RESEARCH.md, PUBLICATION_BENCHMARK.md: yöntem ve yayın protokolleri.
- ACADEMIC_AUDIT.md, CODE_INTEGRITY_AUDIT_2026_10_30.md: sızıntı ve bütünlük denetimleri.
- RAPOR.md, FRIDAY_ADVISOR_REPORT.md: önceki raporlar; güncel sonuç kaynağı olarak JSON’larla karşılaştırılmalıdır.
- requirements-real.lock.txt, requirements-publication.txt, requirements.txt: bağımlılık listeleri.
- .venv/: ana Python ortamı; .venv_pdf_report/ ve .venv_robocrys_lockbox/ özel ortamlarıdır.

### Veri ve dış model

- data/: MP, TextEdge protokolleri, leakage-clean splitler, OOD splitler ve manifestler.
- external/LLM-Prop/: upstream LLM-Prop kaynak/örnek verileri; external/LLM-Prop/README.md ve upstream/README.md okunmalıdır.
- mof_graphrag_expanded/: MOF GraphRAG snapshotı, community reports, LanceDB ve manifestler.
- qwen_research_cache.py, qwen_cache_server.py: Qwen/HyDE önbellek katmanı. Qwen modeli qwen3:4b, Ollama adresi normalde http://localhost:11434.

### Orijinal TextEdge uzman kodları

textedge_router/ içinde:
- dense_retriever.py, vector_predictor.py: dense komşuluk.
- lexical_predictor.py: lexical retrieval.
- graph_predictor.py: train-only ilişkisel/element-motif komşuluk.
- hyde_predictor.py: HyDE sorgu/hipotez kanalı.
- structured_predictor.py: bileşim tabanlı Structured uzmanı.
- prediction_router_v2.py, confirmation_router.py, conservative_router.py: farklı router politikaları.
- mp_robocrys_enrichment.py, external_lockbox_evaluate.py, confirmation_audit.py: açıklama, dış doğrulama ve audit.
- protocol.py, policy.py: protokol/politika yardımcıları.

### V8 — bağımsız uzmanların ilk izole mimarisi

Dizin: v8_true_router/.

Stage 1–2 kaynak ve kimlikleri bağlar; Stage 3 TRAIN-only Structured modelleri ve altı bağımsız uzman tahminini üretir; Stage 4 yalnız validation/guard üzerinde hard selector/fixed stratejileri karşılaştırıp politikayı dondurur; Stage 5 geçmiş MP/JARVIS kohortlarına retrospektif tahmin üretir.

Önemli dosyalar:
- run_v8_stage1.ps1 … run_v8_stage5.ps1
- artifacts/protocol.json
- artifacts/cache_bindings/bindings.json
- artifacts/expert_predictions/complete.json
- artifacts/router_development/policy_frozen.json
- artifacts/evaluation_predictions/all_predictions_frozen.json
- artifacts/evaluation_scores/evaluation.json

V8 tarihsel ablation’dır; atom/fizik ölçekli sonuçlarla saf metin sonucu gibi karıştırılmamalıdır.

### V9 — eşit girdili saf metin RAG-Router

Dizin: v9_pure_equal_router/.

V9’un amacı haksız CIF/fiziksel bilgi avantajını kaldırmaktır. Her uzman aynı masked_description görür. CIF dosyası, n_atoms, hücre hacmi, yoğunluk, yarıçap, koordinat ve maskelenmemiş bağ uzunlukları query uzmanlarına verilmez. Sayılar ve açılar maskelemeden önce resmi kurallarla [NUM] ve [ANG] yapılır.

Uzman tanımları:
1. LLM-Prop: resmi model tahminleri.
2. Vector: maskeli metin MiniLM/dense vektör cosine komşuları; en fazla 8 TRAIN komşunun hedeflerinin benzerlik ağırlıklı ortalaması.
3. Hybrid: gerçek BM25 (k1=1.5, b=.75) + dense RRF (c=60); bileşim skoru ayrıca karıştırılmaz.
4. Element-Motif Graph: indirgenmiş elementler, kristal sistemi/uzay grubu ve metinsel motif düğümleriyle TRAIN-only incidence grafı; Neo4j/koordinat bağı iddiası yoktur.
5. HyDE: yalnız ortak maskeli sorgudan yeni kısa Qwen hipotezi; hipotez de tekrar maskelenir. Eski ham geometri hipotezleri ana V9 deneyinde kullanılmaz.
6. Structured: maskeli metin/dense + indirgenmiş element fraksiyonları + metinsel simetri bayraklarında doğrudan Ridge/Logistic; n_atoms çarpanı ve per-atom hedef yoktur.

V9 dosyaları:
- v9_pure_equal_router/README.md
- inputs.py, experts.py, selector.py, pipeline.py, report.py
- run_v9_pure_equal.ps1
- artifacts/inputs/manifest.json
- artifacts/masked_vectors/
- artifacts/evaluation.json, artifacts/policy_frozen.json, artifacts/scoring_protocol.json

V9 MP/JARVIS ölçümleri artık V10 tasarımına girdi olmuş retrospektif değerlendirmelerdir; yeni bağımsız test diye sunulamaz.

### V10 — mevcut ana router hattı

Dizin: v10_final_internship_router/.

Ana dosyalar:
- pipeline.py, heads.py, router.py, scoring.py
- run_v10_final.ps1
- regime_router/evidence.py, regime_router/policy.py, regime_router/run.py, regime_router/scoring.py
- volume_fix/run.py, volume_fix/scoring.py
- policy_refresh/policy.py, policy_refresh/run.py
- calibrated_channels.py

Her alt hattın kendi artifacts dizini vardır. all_predictions_frozen.json, policy_frozen.json, evaluation_labels_opened.json, score_commit.json, terminal_table.txt ve evaluation.json birlikte okunmalıdır.

V10 volume_fix değerlendirmesi completed_retrospective olarak işaretlidir. Yaklaşık 2.022 exact token-match volume calibration çifti vardır; bu sayı 125k TRAIN’in tamamı değildir. V10 hacim kalibrasyonu genel olarak B_q + s Σ w_i(y_i-B_i) veya pozitif hedefte B_q exp(s Σ w_i log(y_i/B_i)) tipindedir. Bu formülün OOD’ye otomatik genellendiği iddia edilmemelidir.

### AFLOW güvenli dış çalışma

Ana kodlar:
- aflow_rest_safe_router.py
- aflow_llmprop_router_confirmation.py
- aflow_router_mixture_study.py
- aflow_router_research_summary.py
- safe_router_followup/AFLOW_PROTOCOL.md
- safe_router_followup/aflow_rest_study/
- run_aflow_rest_safe_router.ps1

İlk AFLUX hattı sayfa 469’da DB Fail!null ile durdu; checkpoint’ler korunmuştur. REST/ICSD hattı ayrı bir çalışma olarak oluşturuldu. AFLOW ile MP arasında DFT/ölçüm protokolü farklıdır.

## 4. Tarihsel V10 sonuçlarının doğru yorumu

Ana dosya: v10_final_internship_router/volume_fix/artifacts/evaluation.json.

Bu dosyada:
- status = completed_retrospective.
- evaluation_design = retrospective; only volume changed, electronic arrays copied unchanged.
- train_volume_calibration.exact_input_token_match = 2022.
- politika ve tahmin SHA-256 kilitleri bulunur.

Özet volume MAE:
- MP standard: LLM-Prop 62.03 → V10 volume_fix 57.38 (yaklaşık %7.49).
- MP composition-OOD: 215.99 → 215.86 (yaklaşık %0.06).
- MP structural-stress: 238.68 → 237.35 (yaklaşık %0.56).
- JARVIS standard: 66.77 → 65.62 (yaklaşık %1.72).
- JARVIS composition-OOD: 38.74 → 38.61 (yaklaşık %0.34).
- JARVIS structural-stress: 331.95 → 323.19 (yaklaşık %2.64).

Band-gap ve direct/indirect V10 tabloları aynı JSON’dadır; ancak elektronik diziler volume_fix hattında yeniden üretilmemiş, önceki frozen V10 dizileri taşınmıştır. Bu açıkça raporlanmalıdır.

V10 regime_router, policy_refresh ve calibrated_channels ayrı tarihsel karşılaştırmalardır. calibrated_channels ham percentile normalizasyonunun MP OOD/stress’te kötüleşebildiğini gösteren tanı hattıdır; nihai model diye seçilmemelidir.

## 5. AFLOW confirmation uyarıları

AFLOW confirmation’da 180 final kristal üzerinde:
- volume: LLM-Prop MAE yaklaşık 122.50 → Router 113.03; yaklaşık %7.73.
- band_gap: LLM-Prop 1.4446 → Router 0.6652; görünür %53.95 kazanç LLM-Prop’un pozitif gap’lerde sıfıra yığılmasıyla etkilenir. Pozitif 101 satırda LLM-Prop ortalaması yaklaşık 0.107 eV, gerçek ortalama yaklaşık 2.65 eV; 88/101 tahmin <0.2 eV civarındadır. Koşulsuz temiz router kanıtı değildir.
- is_gap_direct: yalnız 91 pozitif-gap satırında ROC-AUC; LLM-Prop yaklaşık 0.575, Router yaklaşık 0.685, fakat güven aralığı bağımsız üstünlüğü kesin desteklememiştir.

safe_router_followup/aflow_rest_study/llmprop_router_confirmation/frozen_v10_band_gap_audit.json ayrıntısına göre 180 AFLOW satırının 131’inde reduced-formula örtüşmesi, en az 93’ünde formula+spacegroup örtüşmesi vardır; exact CIF yapı eşleşmesi 0’dır. Bu nedenle AFLOW sonucu “tamamen yeni kimya” diye yazılmamalıdır.

## 6. Yeni bağımsız AFLOW aday çalışmasının durumu

Dizin: results/real_research/router_prospective_bandgap/.

Bu çalışma politika ve aday sırası dondurulduktan sonra girdi-temelli kör tarama yapar:
- Hedef: band_gap.
- Kaynak: yeni AFLOW arşiv yapıları.
- Kota: 200 train_formula_seen + 200 train_formula_unseen = 400.
- Tarama sırasında Egap/etiket istenmedi; target_access=false.
- Önceden görülen AFLUX/REST/MP/JARVIS kimlikleri ve geliştirme bileşimleri dışlandı.
- Yapı eşdeğerliği ve maskeli metin tekrarları dışlandı.
- Politika frozen_router.joblib içinde donduruldu.

Güncel salt-okunur durum:
- input_screen_status.json: checked=9047, accepted 200+200, completed=true, target_access=false.
- cohorts_blind.json: 400 final girdisi ve cohorts_key mevcut.
- registration_status.json: politika/kandidat sırası frozen; 53.824 aday yolu, 6.568 dışlanan yol kaydedilmiş.
- protocol.json: kod hashleri, quota, seed ve selected_gate bulunur.
- input_checkpoints.sqlite3, structure_audit.sqlite3, screen_stdout.log: resume/audit kayıtlarıdır.

Final tahmin ve puanlama henüz yapılmış kabul edilmemelidir. Önce şu komut çalıştırılır (kullanıcı onayı ve süre bildirimi sonrası):

    powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\b_cakici\Desktop\son_proje\run_router_prospective.ps1" -Phase predict

Bu adım 400 AFLOW girdisi için maskeli paket/uzman tahminleri üretip final_predictions.npz ve final_prediction_lock.json yazar. Süre uzun olabilir; ikinci süreç açılmamalıdır.

Tahmin kilidi ve hashler doğrulandıktan sonra:

    powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\b_cakici\Desktop\son_proje\run_router_prospective.ps1" -Phase score

Bu aşama etiketleri ilk kez açar; politika/refit yapmaz. Çıktı results/real_research/router_prospective_bandgap/evaluation.json ve sealed_targets/ dizinidir. beats_both yalnız iki karşılaştırmada da bileşim-bootstrap alt sınırı pozitifse true olur.

## 7. PDF ve raporlar

- Güncel ana PDF: output/pdf/Kristal_LLMProp_Router_Raporu.pdf.
- Üretici: generate_crystal_research_report.py.
- Wrapper: run_generate_final_pdf.ps1.
- Eski/superseded PDF ve scriptler: generate_crystal_final_pdf.py ve results/real_research/pdf_review/.

PDF yalnız kilitlenmiş JSON’dan çizilmelidir. Prospective AFLOW sonuçları evaluation.json oluşmadan rapora eklenmemelidir.

## 8. Yeni ChatGPT’nin ilk yapması gerekenler

1. Bu dosyayı tamamen oku.
2. Get-CimInstance Win32_Process ile aynı projede çalışan Python/PowerShell süreci var mı kontrol et.
3. input_screen_status.json ve cohorts_blind.json ile 400 aday taramasını doğrula.
4. v10_final_internship_router/volume_fix/artifacts/evaluation.json içindeki status, evaluation_design, policy_sha256 ve prediction_lock_sha256 alanlarını oku.
5. V9, V10, AFLOW ve eski MOF sonuçlarını tek bir başarı yüzdesinde birleştirme.
6. Hiçbir tarihsel JSON’u silme veya üzerine yazma.
7. Yeni sonuç üretmeden önce hangi aşamanın uzun süreceğini, etiketlerin açılıp açılmayacağını ve resume dosyasını açıkla.

## 9. Yeni ChatGPT’ye kopyalanacak ana prompt

Bu metni yeni hesaptaki ilk mesaja doğrudan yapıştır:

“Bu projeyi devralıyorsun. Çalışma dizini C:\Users\b_cakici\Desktop\son_proje; proje sahibi Akif Emre Çakıcı’dır. Önce DEVIR_TESLIM_PROMPT_FINAL.md dosyasını tamamen oku ve mevcut dosyaları salt-okunur biçimde denetle. Eski DEVIR_TESLIM.md tarihsel/eskimiş bir belgedir; güncel durum için bu dosyayı esas al.

Projenin amacı, aynı maskelenmiş kristal metnini gören LLM-Prop, Vector RAG, Hybrid RAG, Element-Motif Graph, HyDE ve Structured uzmanları arasında kristal başına seçim yapan adil bir RAG-Router kurmak ve volume, band_gap, is_gap_direct hedeflerinde LLM-Prop’a göre gerçekten genellenebilir kazanım olup olmadığını ölçmektir. Eski MOF indexed-QA sonuçlarını TextEdge kristal tahminleriyle karıştırma.

V7/V8/V9/V10 klasörlerini ve tüm önbelleklerini koru. CIF atom sayısı, hücre hacmi, yarıçap, koordinat veya maskelenmemiş bağ uzunluğu query uzmanlarına verilmişse bunu açıkça işaretle; V9 saf eşit-girdili ana karşılaştırmadır. V8/V10 fizik/ölçekli sürümlerini üst sınır/ablation olarak adlandır, saf metin sonucu gibi sunma.

Hiçbir test/OOD hedef etiketini router kararına verme. Doğru deney sırasını zorunlu tut: girdi kilidi → tahminlerin checkpoint ve SHA-256 kilidi → etiketleri açma → puanlama. Etiket görüldükten sonra eşik, uzman, kohort veya PDF metni değiştirme. Her sonucun evaluation_design alanını kontrol et; retrospective sonuçları bağımsız blind doğrulama diye yazma.

Önce şu durumu doğrula: results/real_research/router_prospective_bandgap/input_screen_status.json içinde 9047 aday taranmış, 200 train_formula_seen ve 200 train_formula_unseen kabul edilmiş, target_access=false ve completed=true olmalıdır. cohorts_blind.json mevcutsa taramayı tekrar başlatma. Tahmin kilidi yoksa yalnız kullanıcı açıkça devam etmemi isterse run_router_prospective.ps1 -Phase predict, tahmin kilidi ve hashler doğrulandıktan sonra -Phase score çalıştır. Bu aşamalar uzun sürebilir; aynı sürecin ikinci kopyasını açma.

Ana tarihsel sonuç kaynağı v10_final_internship_router/volume_fix/artifacts/evaluation.json dosyasıdır. Bu dosyada volume için MP standard yaklaşık 62.03→57.38 MAE, MP OOD yaklaşık 215.99→215.86, MP stress yaklaşık 238.68→237.35, JARVIS standard yaklaşık 66.77→65.62, JARVIS OOD yaklaşık 38.74→38.61, JARVIS stress yaklaşık 331.95→323.19 görülür. Dosya completed_retrospective olarak işaretlidir; elektronik dizilerin bu volume_fix hattında kopyalandığını raporda saklama.

AFLOW confirmation’daki yaklaşık %53.95 band-gap kazancını koşulsuz başarı olarak sunma: LLM-Prop pozitif gap’lerde sıfıra yığılmıştır; 180 AFLOW satırının yalnız 91’inde direct/indirect etiketi vardır; 131 satırda reduced-formula örtüşmesi vardır. safe_router_followup/aflow_rest_study/llmprop_router_confirmation/ ve frozen_v10_band_gap_audit.json bu uyarıların kaynağıdır.

Yeni kod yazmadan önce mevcut dosyaları ve JSON şemalarını incele. Uzun işlem gerekiyorsa önce komutu ve tahmini süreyi bildir; onay olmadan terminalde uzun indirme/eğitim/LLM/embedding çalıştırma. Küçük salt-okunur denetimleri yapabilirsin. Sonuç yoksa sayı uydurma; eksik, başarısız veya retrospektif durumu açıkça yaz.

Nihai hedef; LLM-Prop, her tekil uzman, sabit karışım ve Router’ı aynı kohortlarda MAE/RMSE/R²/MedAE, Brier/ROC-AUC, bootstrap CI ve uygun paired testlerle karşılaştıran, veri sızıntısı ve formül/yapı örtüşmesi sınırlarını açıkça raporlayan tekrarlanabilir makale düzeyinde bir çalışmadır.”

## 10. Beklenen teslim sırası

1. Salt-okunur durum raporu.
2. Prospective 400 girdinin tahmin kilidi.
3. Etiket açma ve evaluation.json.
4. Bağımsızlık/örtüşme ve route-count denetimi.
5. Başarı destekleniyorsa sonuç tablosu; desteklenmiyorsa dürüst null/negatif sonuç.
6. En son, yalnız tamamlanmış JSON’dan PDF güncellemesi.

Bu sıra bozulmamalıdır. PDF, iyi görünmesi için sonuçları değiştiren bir araç değildir; yalnız kilitlenmiş değerlendirme çıktısını görselleştirir.

## 11. Hesap değiştirirken pratik paketleme

Yeni hesaba yalnız sohbet promptunu göndermek yeterli değildir; aynı çalışma dizinine erişilecekse şu dosyalar korunmalıdır:

1. `DEVIR_TESLIM_PROMPT_FINAL.md`.
2. `v9_pure_equal_router/` ve `v10_final_internship_router/` içindeki `artifacts/` ve `README.md` dosyaları.
3. `results/real_research/router_prospective_bandgap/` içindeki protocol, frozen router, candidate plan, cohorts blind ve checkpoint SQLite dosyaları.
4. `safe_router_followup/aflow_rest_study/` içindeki evaluation, policy lock, protocol ve audit dosyaları.
5. `data/`, `external/` ve `mof_graphrag_expanded/` manifestleri.
6. Kök Python/PowerShell scriptleri ve `requirements-*.txt` dosyaları.

`.venv/`, `.venv_pdf_report/` ve büyük model/embedding cache’leri başka makineye taşınmayacaksa yeniden kurulabilir; ancak JSON/NPZ/SQLite/manifest/hash dosyaları taşınmadan sonuçlar yeniden üretilebilir kabul edilmemelidir. API anahtarı, Ollama SQLite-shm/wal geçici dosyaları ve kişisel kimlik bilgileri paylaşım paketine konulmamalıdır.
