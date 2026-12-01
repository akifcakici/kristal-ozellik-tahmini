# Gerçek yeni 300-kristallik lockbox hattı

Bu belge sonuç değildir. Yeni hattın kaynakları kaydedilmiştir; indirme, çıkarım ve puanlama kullanıcının terminalinde başlar.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\b_cakici\Desktop\son_proje\run_true_lockbox_final.ps1"
```

Komut MP API anahtarını gerekirse yerel olarak gizli ister; anahtar diske veya komut satırı argümanlarına yazılmaz. Mevcut ortam değişkeni `MP_API_KEY` de kullanılabilir. Ollama'daki `qwen3:4b` ağırlık özeti eski donmuş Qwen özetiyle aynı olmalıdır; farklıysa tahmin durur. Gerçek LLM-Prop checkpoint'i ve gerçek yoğun embedding modeli kullanılır. Eğitim veya yeni eşik araması yoktur.

## “Yeni” koşulu

Eski 19.264 adayın yanında, daha önce indirilen tüm MP API envanter kimlikleri de dışlanır; eski tamamlanmış ID taraması yaklaşık 154.377 kimlik içerir. Eğitim, geliştirme, eski aday/tahmin/hazırlık dosyaları, Qwen istekleri, API istek/yanıt kimlikleri ve taranan havuzlar yeni deneyin ilk ağ isteğinden önce değişmez kullanım-geçmişi kaydına alınır. Sayısal/alfabetik MP takma kimlikleri aynı kanonik kimliğe çevrilir; MVC isim alanı korunur.

Bu katı koşul nedeniyle mevcut MP sürümünde 300 yeni uygun kayıt olacağı garanti değildir. Aynı sürümün tamamı daha önce listelenmişse, aynı sürümü tekrar indirip eski kimlikleri yeni diye göstermek yerine bilimsel duruş raporu yazılır. Yeni sürümde de her üç alt kümeden 100 uygun kristal yoksa eksik sayı başka rejimden tamamlanmaz, etiketlere göre örneklem değiştirilmez. Mevcut danışman raporu bu durumda değiştirilmez.

## Ayrı süreçlerde aşamalar

1. **prepare:** Modeller, kodlar, paket sürümleri ve önceden ilan edilen örneklem/istatistik tanımı kilitlenir. API sürümü sabitlenir. Yalnızca girdiler istenir; yeni kimliklerin formülü, gerçek yapısı ve gerçek Robocrys açıklaması alınır. Hacim/band-gap/direct hedef alanları istenmez. Formül ve doğrulanmış dolu hücre atom sayısı rejimleri belirler; tahmin edilmiş hacim veya hata kullanılmaz. Kimlik, açıklama ve kristal yapı eşdeğerliği denetimleri sonrası 100/100/100 kimlik kilitlenir.
2. **predict:** Dört donmuş model bütün 300 satır için hacim tahmini yapar: LLM-Prop, No-RAG fizik kontrolü, V3, V4. Yeni kristaller için gerekli gerçek Qwen ve embedding çıktıları ayrı yeni dizinde önbelleğe alınır. Eski dosyalar değiştirilmez. Bütün tahminler ve girdiler SHA256 kayıtlarıyla kilitlenir.
3. **labels:** Ancak bütün tahminler kilitlendikten sonra, aynı sabitlenmiş MP sürümünden 300 kimliğin gerçek hacim alanı istenir. Eksik/geçersiz hedefler görülünce başka kristal seçilmez; hat sabit örneklemi koruyarak durur.
4. **score:** Dört model aynı 100'er satırda değerlendirilir. MAE/RMSE/R²/MedAE, 2.000 tekrarlı bileşim-grubu bootstrap CI95 ve grup ortalama mutlak hata farkları için Wilcoxon/eşleştirilmiş t testleri hesaplanır. Önceden ilan edilen 3 küme × 4 karşılaştırma × 2 test için tek 24-testlik Holm düzeltmesi uygulanır. Her tamamlanan istatistik karşılaştırması diske kaydedilir.
5. **report:** Yalnızca 300 satırın tamamı gerçekten puanlandıysa yeni rapor ve LaTeX tabloları yazılır; kökteki `FRIDAY_ADVISOR_REPORT.md` Bölüm 5 güncellenir. Önceki raporun hash'li yedeği alınır; `final_advisor` içindeki tarihsel rapor korunur. Olumsuz ve belirsiz sonuçlar da aynen raporlanır.

İlerleme çubukları ve aşama mesajları bulunur. Aynı komut kendi yeni önbelleğinden devam eder. Özellikle yapı eşdeğerliği denetimi, Qwen ve CPU LLM-Prop çıkarımı uzun sürebilir; saniyeler süreceği söylenmez.

## Çıktı dizini

`results/real_research/true_lockbox_final/`

- Donmuş model/kod manifesti, kullanım-geçmişi anlık görüntüsü ve ayrı API önbelleği.
- Girdi/kimlik/yapı denetimi ve kilitli kohortlar.
- Her kohortun dört model tahmini ve `all_predictions_frozen.json`.
- Sonradan edinilen `labels.csv` ve tahmin kilidine bağlanan etiket manifesti.
- `evaluation_full_statistics.json`, istatistik checkpoint'leri ve `TRUE_LOCKBOX_REPORT.md`.
- `true_lockbox_*.tex` tabloları ve `true_lockbox_tables.tex`.
- 300 uygun kayıt bulunamazsa uygunluk/duruş raporu; tamamlanmış doğrulama iddiası üretilmez.

## İddia sınırları

Bu deney yerel kayıtlarla gerçekten görülmemiş veri üzerinde donmuş modellerin son doğrulamasıdır; yayımlanmış modellerin bilinmeyen ön eğitim içeriği için küresel bir görülmemişlik garantisi değildir. Aynı MP kaynağının DFT ve veri üretim önyargıları sürer. Her rejimde N=100, istatistiksel gücün her küçük etkiyi yakalayacağı garantisi değildir. CIF ve Robocrys açıklamaları hesaplanmış yapılardan geldiği için görev yalnızca formülden prospektif tahmin olarak sunulmaz. Gerçek test hacmi/kafes determinantı uzman özniteliği değildir; geometrik yapı eşdeğerliği denetimi öznitelik üretiminden ayrıdır.

Yeni 300 kristalin puanları görüldükten sonra V4 veya kontrol üzerinde ayar yapılırsa bu kümenin son kör doğrulama rolü sona erer. Kazancın pozitif olması veya makalenin kabul edilmesi garanti edilmez. Yeni band-gap/ROC-AUC değerlendirmesi bu hacim hattının kapsamına eklenmemiştir; önceki değerler yeni 300 kristalin sonucu gibi kullanılmaz.

API alan seçimi için [resmî Materials Project sorgu belgeleri](https://docs.materialsproject.org/downloading-data/using-the-api/querying-data) esas alınır: tüm alanları getiren varsayılan sorgu yerine açık girdi alan listesi kullanılır.
