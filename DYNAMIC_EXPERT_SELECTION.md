# Dinamik uzman seçimi araştırması

Araştırma sorusu: Kristale göre uzman seçmek, her tekil uzmandan ve öğrenilmiş sabit karışımdan daha iyi genelleniyor mu?

Bu çalışma `expert_selection/` altında geliştirilir. Tarihsel kaynakların adları ve hash ile bağlanmış dosyalar korunur. Yeni modeller yöntemleriyle adlandırılır: doğrusal hata tahmini, ağaçlarla hata tahmini, sert seçim ve yumuşak ağırlıklandırma.

## Girdi ve karşılaştırmalar

Ana çalışma, ortak maskeli metin üzerinden önceden üretilmiş altı **ham** uzman tahminini kullanır: LLM-Prop, Vector, Hybrid, Element-Motif Graph, HyDE ve Structured. Hacim kalibrasyonu uygulanmış başlıklar ana matrise katılmaz. Seçiciye kaynak adı, kimlik, dış CIF bilgisi veya değerlendirme etiketi verilmez. Metinden çıkarılan özellikler ve TRAIN komşularının güven/destek sinyalleri kullanılabilir.

Her panelde altı uzmanın tamamı, eğitimde seçilmiş tekil uzman, eşit ortalama, öğrenilmiş sabit karışım, dört dinamik aday ve yalnız iç değerlendirmede seçilmiş sistem raporlanır. Değerlendirme etiketlerinde en iyi görünen uzman ayrıca tanı sütunudur; üretim için seçilmiş uzman olarak sunulmaz.

## Seçim ve değerlendirme

Beş dış kat gerçek indirgenmiş bileşim gruplarını ayırır. Her dış eğitim kümesinde üç iç kat aynı bileşim ayrımını uygular. Ön işleme, hata modelleri, tekil uzman seçimi ve sabit ağırlıklar yalnız ilgili eğitim satırlarında öğrenilir. Dinamik aday iç değerlendirmede hem tekil uzmanı hem sabit karışımı geçmezse sistem iç değerlendirmedeki daha iyi sabit yönteme döner. Ayrıca bir kaynağın bütünü dışarıda tutularak aktarım tanısı yapılır; o kaynağın bileşimleri diğer eğitim kaynaklarından da çıkarılır.

Regresyonda birincil metrik MAE; ikili hedefte ROC-AUC'dir. RMSE, R², MedAE ve Brier uygun hedeflerde ayrıca verilir. Bileşim kümeleriyle 10.000 bootstrap örneklemesi ve 2.048 eşleştirilmiş rastgeleleştirme uygulanır. Dokuz önceden belirlenmiş karşılaştırma için panel içinde Holm p düzeltmesi ve Bonferroni tek yönlü alt sınırlar hesaplanır. Farklı hedef ve paneller arasında ortak doğrulayıcı iddia kurulmaz.

Statik karışım regresyonda MAE'yi, ikili olasılıklarda Brier'i minimize eden simplex ağırlıklarıyla eğitilir. İkili hedefte mekanizma seçimi ROC-AUC ile yapılır; bu amaç farklılığı kayıt altındadır. Rastgeleleştirme testi, sıfır hipotezi altında bağımsız bileşim kümeleri içinde iki tahmin vektörünün değiştirilebilirliğini varsayar.

## Çalıştırma ve kayıtlar

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m pytest expert_selection/test_policy.py -q -p no:cacheprovider --basetemp tmp/expert_selection_tests
.\.venv\Scripts\python.exe -X utf8 -u -B -m expert_selection.experiment
.\.venv\Scripts\python.exe -X utf8 -u -B expert_selection_controls.py
.\.venv\Scripts\python.exe -X utf8 -u -B freeze_selection_models.py
.\.venv\Scripts\python.exe -X utf8 -B verify_expert_selection.py
```

Çıktılar `results/real_research/dynamic_expert_selection/` altındadır. Protokol ve kaynak hashleri ilk çalıştırmada kaydedilir. Her katın modeli ve tahmini kilitlenir; puanlama bu kilitlerden sonra yapılır. Tamamlanmış çalışma farklı kod/protokolle yeniden yazılmaz. Yarım kalan aynı çalışma checkpoint'lerden sürdürülür. Tamamlanma yalnız `evaluation.json` ve `score_commit.json` doğrulandıktan sonra raporlanır.

Bu bir önbellek deneyidir; indirme, LLM çıkarımı veya embedding üretimi yapmaz. Yeni kör AFLOW kümesini ve hedeflerini okumaz. Eski sonuçlar geliştirme verisidir; yeni iç içe değerlendirme de retrospektiftir. Uzman modellerinin/temsillerinin daha önce yapılan seçimi dış katlarda geri alınmış değildir; hesaplanan belirsizlik sabit kat tahminlerine koşulludur. Bağımsız doğrulama için son model ve karşılaştırmalar kör etiketler açılmadan önce ayrıca dondurulmalıdır.

## Ek kontroller ve model paketi

`expert_selection_controls.py`, tamamlanmış dış katları aynen kullanarak iki ayrı kontrol ekler: her eğitim satırına eşit ağırlıkla öğrenilmiş sabit karışım ve seçicinin yalnız dış eğitim satırlarında hesaplanan ortalama uzman ağırlıklarını bütün değerlendirme satırlarına sabit uygulama. Bu kontrol, kazanımın yalnız farklı ortalama ağırlıklardan kaynaklanıp kaynaklanmadığını araştırır. Ayrı protokol ve tahmin kilitleri `results/real_research/dynamic_expert_controls/` altındadır; asıl deneyin kayıtları değiştirilmez. Ek kontroller ana sonuçlar görüldükten sonra tasarlanmıştır ve açıkça retrospektif ek analizdir.

`freeze_selection_models.py`, aynı iç seçim kuralıyla bütün mevcut geliştirme kayıtlarında üç hedefin seçicisini eğitir ve `results/real_research/expert_selection_models/` altında model/hash kilidi oluşturur. Bu modeller araştırma adaylarıdır; kaynak aktarımı sınırlılıkları devam eder. Bu adım yeni kör kohortun girdi hash'ine bağlanır ve etiket açma kaydı varsa durur. Kör girdilerin dosyası yalnız hash ile bağlanır; tahmin veya puanlama yapılmaz.

Model paketindeki `model.predict()` yalnız `p`, `f`, `conf`, `support`, `regimes` alanlarını kabul eder; etiket, kimlik veya kaynak adı içeren bir sözlük reddedilir. Çıktıdaki `selected` yöntemi paket kaydından okunur. İki sabit geri dönüş ve dört dinamik aday aynı API ile bulunur. Paketler yalnız proje tarafından oluşturulmuş, hash'i doğrulanmış yerel dosyalardan yüklenmelidir.

Güncel sayılar ve olumsuz sonuçların yorumu: [Araştırma durumu](ARASTIRMA_DURUMU.md).

## Yöntem kaynakları

- [İç içe çapraz doğrulama, scikit-learn](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)
- [Gruplu değerlendirme, scikit-learn](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Cawley ve Talbot: Model seçiminde aşırı uyum ve değerlendirme yanlılığı](https://www.jmlr.org/papers/v11/cawley10a.html)

## Proje temizliği

Yalnız kök dizindeki pytest geçici çıktıları ve Python/pytest önbellekleri temizlendi. Silme kapsamı, dosya sayıları ve boyutları `results/project_maintenance/` altında kayıtlıdır. Tarihsel deneyler, sonuçlar, modeller, SQLite kayıtları ve araştırma önbellekleri korunmuştur.
