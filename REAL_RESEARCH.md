# Gerçek kaynaklardan yeniden çalıştırma

Sentetik demo korunur; gerçek araştırma girdileri ve çıktıları ayrı dizinlerdedir.

## Kaynaklar ve doğrulama

- MOF-ChemUnity: `karunabal/mof_chemunity`, commit
  `a01304ca91ef020a349d7e353d67435394dc04e6`. Beş kaynak dosyanın tümü eski
  testlerdeki SHA-256 değerleriyle birebir eşleşir.
- LLM-Prop kodu: `vertaix/LLM-Prop`, indirilen commit
  `external/source_metadata/LLM-Prop_tree.json` içinde kaydedilir.
- TextEdge: resmî README'deki tam veri arşivi. 125098 train, 9945 validation,
  9888 test; kimlik/açıklama çakışmaları temizlenince 125098/9902/9775.
- Üç gerçek checkpoint: makalenin Data Availability bölümündeki herkese açık
  Google Drive klasörü `1YCDBzwjwNRIc1FRkB662G3Y5AOWaokUG`.
- `weights_only=True` ve aktif model ağırlıklarında `strict=True` kullanılır.
  Eski FC/RNN/CNN anahtarları ayrı kayıtla dışlanır. Rastgele ağırlıkla veya
  mock ile sessiz devam edilmez.

## Dizinler

- Gerçek MOF CSV'leri: `data/mof_chemunity`
- Gerçek graf ve vektörler: `mof_graphrag_expanded/output`
- Gerçek TextEdge protokolleri: `data/textedge_real`
- Resmî kod: `external/LLM-Prop/upstream`
- Resmî ağırlıklar: `external/LLM-Prop/official_artifacts/paper_release/checkpoints`
- Yeni tahmin deneyi: `results/real_research/textedge_public`
- Tüm testlerin kaydı: `results/real_research/all-tests.xml`

## Yeni deneyin kapsamı

Raporun tarihsel Materials Project dış testindeki 300 kimlik ve öğrenilmiş
politika bu PDF'de bulunmuyor. Bu çalışma o örneklemi geri getirdiğini iddia
etmez. Kamuya açık TextEdge validation/testinden hedeflere bakmadan hash ile
600 validation ve 300 test kristali seçilir. Retrieval ve Structured modeller
tam 125098 eğitim kaydından öğrenir. Validation deterministik calibration ve
holdout yarılarına ayrılır. Normalizasyon, uzman/birleşim ağırlığı ve anlaşmazlık
eşiği calibration'da seçilir. Ayrı holdout'ta bootstrap kazancı desteklenmeyen
rota kapalı kalır. Test etiketleri politika/tahmin hashleri sabitlendikten sonra
puanlama için kullanılır; hedef %6,87'ye ulaşana kadar ayar yapılmaz.

MOF ve TextEdge vektörleri bu CPU çalışmasında TF-IDF/SVD128 kullanır. Bu
gerçek metinden öğrenilmiş bir indeks olmakla birlikte kayıp T5/embeddinggemma
embedding koşusunun birebir kopyası değildir. Qwen3:4b gerçek yerel Ollama
modelidir. HyDE yalnız validation'da sabitlenen uzaklık eşiğinde çağrılır;
üretilen metin hedef etiket veya nihai cevap kanıtı değildir.

Band-gap ve hacim MAE; direct/indirect ROC-AUC ile raporlanır. Tarihsel %6,87
ile fark ayrıca hesaplanır; farklı örneklemdeki fark doğrudan tekrar üretim
başarısı olarak yorumlanmaz. Ham uzmanlar ve yönlendirme kapsamı da kaydedilir.

## Çalıştırma

Mevcut hazırlanmış kurulum:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\b_cakici\Desktop\son_proje\run_real_research.ps1"
```

Yeni kurulumda aynı girişe `-Install -Download` eklenir. Yalnız tüm testleri
çalıştırmak için `-TestOnly` kullanılır. İndirme, inference ve HyDE cache'leri
kaldığı yerden devam eder; değişmiş tahmin/checkpoint hashleri reddedilir.

MOF GraphRAG sorguları için Ollama'ya ek olarak yerel embedding sunucusu
`python real_mof_vectors.py serve` komutuyla 127.0.0.1:11435 üzerinde açılır.

226 source-derived alias/CSD regression vakası yeniden oluşturulmuştur.
Bu yeni vaka dosyası kayıp eski heldout soru listesinin aynısı diye sunulmaz.

## Ölçülen yeni sonuçlar

Tüm **129 test geçti; 0 skipped, 0 failed**. Test koşusu gerçek kaynaklarla
tamamlandı; eksik dosya kontrolleri kapatılmadı ve eski test beklentileri
değiştirilmedi.

| 300 gerçek TextEdge test kristali | Resmî LLM-Prop | Yeni router |
|---|---:|---:|
| Band-gap MAE (eV) | 0,30761 | 0,30761 |
| Hacim MAE (Å³) | 58,08559 | 58,08559 |
| Direct/indirect ROC-AUC | 0,79300 | 0,84219 |

Hacim rotası validation holdout'ta kazanç vermediği için kapalı tutuldu.
Hacimde yeni kazanım %0; tarihsel %6,87 sonucu bu deneyle tekrar üretilmedi.
Direct/indirect için validation'da seçilen %50 LLM-Prop / %50 Structured
birleşimi testte ROC-AUC'yi 0,04919 artırdı; eşleştirilmiş bootstrap %95 aralığı
0,01290–0,09297. Test sonucu görülerek politika değiştirilmedi.

HyDE, validation'da 6 ve testte 1 kristalde çağrıldı. Kısmi JSON'lar kayıtta
`salvaged_truncated_json` olarak belirtilir; tam geçerli üretim gibi sayılmaz.
HyDE uzmanının düşük kapsamlı tek başına skoru tüm 300 kristalin skoru diye
sunulmaz. Bütün gerçek tahminler ve kaynak komşu kimlikleri CSV'lerde korunur.

MOF soru-cevap okuyucusu için açık `qwen3:4b-instruct-2507-q4_K_M` etiketi
kullanılır. İndirilen `qwen3:4b` etiketi thinking-only varyantına çözündüğünden
OpenAI uyumlu GraphRAG çağrısında kısa cevap bütçesi içinde boş içerik verdi.
TextEdge HyDE koşusunun modeli ve çıktıları değiştirilmedi; bunlar kendi
kaydında gerçek `qwen3:4b` digest'iyle korunur.
