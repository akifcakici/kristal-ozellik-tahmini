# Danışman raporu ve No-RAG fizik kontrolü

Bu dosya yeni hesaplamanın sonucu değildir. Kullanıcının terminalinde çalıştıracağı hattı ve bilimsel sınırlarını açıklar.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\b_cakici\Desktop\son_proje\run_final_advisor.ps1"
```

## Hesaplanacak kontrol

`advisor_physics_control.py` yalnızca kayıtlı LLM-Prop hacim tahmini, girdiden doğrulanan dolu hücre atom sayısı, bileşim oranları, desteklenen kovalent/iyonik yarıçap-küp tabanları ve metinden simetri öznitelikleri kullanır. Komşu ID'leri, komşu hedefleri, vektör benzerlikleri, Qwen kararları ve HyDE hipotezleri kontrol modelinin girdisi değildir. Kafes uzunluğu/açısı, hücre hacmi/determinantı veya gerçek hedef hatası da özellik değildir.

Ridge log-göreli düzeltmesi validation üzerinde bileşime göre ayrılmış beş katlı çapraz doğrulamayla öğrenilir; alpha ve log sınırı validation OOF hacim MAE'si ile seçilir. Guard yalnızca LLM-Prop ile global log-karışım ağırlığını seçen geliştirme kümesidir. Guard bağımsız test sayılmaz. Kimlik karışımı (ağırlık sıfır) da geçerli adaydır. Kontrolün V4'ü geçmesi veya farkın belirsiz kalması sansürlenmez.

V4 kaynak dosyaları/politikası/tahminleri değişmez. Yeni sonuçlarda kontrol ayrı bir sütundur. Eski `physics_v4/evaluation_full_statistics.json` üzerine yazılmaz. Bütün yeni kontrol tahminleri kilitlenmeden eski 2.000 kristalin hedef değerleri bu yeni hat tarafından puanlama amacıyla açılmaz.

## Lockbox hakkında bulunan sınır

Eski `publication_benchmark.py` hazırlık aşaması `pool['volume_proxy']=...predict(...)` ile **bütün uygun havuzu**, yalnızca seçilen 2.000 kristali değil, modelden geçirmiştir. Kayıtlı `eligibility_report.json` bu havuz için 13.301 satır bildirir. Aday kaynağının tamamı 19.264 satırdır; diğer satırlar önceki kullanım/kimlik/girdi dışlamalarına tabidir.

Bu yüzden aynı envanterden geriye kalan satırlar önceki katı **hiç hazırlanmış/tahmin edilmiş/modelle taranmış olmama** koşuluyla untouched değildir. `advisor_lockbox_audit.py` bütün eski envanteri muhafazakâr biçimde dışlar, mevcut çıktıları ve Qwen istek kimliklerini salt okunur denetler. Böyle bir kaynakla gerçek sonuç `unavailable_no_untouched_candidates` olur. Sıfır uygun satırda yapı eşdeğerliği kontrolü yapılmaz ve yapılmış gibi işaretlenmez. Bu, mevcut V4 kazanımlarını geçersiz saymak anlamına gelmez; bağımsız doğrulamanın kapanmadığını gösterir.

Bu sürüm eski havuzdan sözde yeni bir lockbox üretmez; başka bir bağımsız envanter indirmez ve API anahtarı istemez. Bağımsız doğrulama için daha önce taranmamış ayrı bir kaynak edinimi ve kimlik/açıklama/yapı denetimi gerekir. Yeni denetim raporu bu eksikliği açık bırakır.

## İstatistik ve çıktı

Komut yeni kontrolün validation/guard hesaplarını, 2.000 satırlık tahminlerini ve 2.000 tekrarlı bileşim-grubu bootstrap istatistiklerini kullanıcının bilgisayarında çalıştırır. Her alpha/kat, özellik kümesi ve tamamlanmış istatistik karşılaştırması diske yazılır. Aynı komut kesilme sonrasında kaldığı yerden devam eder. Sabit süre garantisi yoktur; Qwen, embedding veya MP indirmesi çalıştırılmaz.

Yeni iki karşılaştırma: kontrol–LLM-Prop ve V4–kontrol. Eski V4–LLM-Prop/V3 karşılaştırmalarıyla birlikte genişletilmiş raporda **24 testlik** bir Holm ailesi uygulanır: 3 küme × 4 karşılaştırma × 2 birincil test. Korunan eski V4 JSON dosyasının 12 testlik ailesi değiştirilmez. CI95 aralıkları noktasal bileşim-grubu bootstrap aralıklarıdır; eşzamanlı değildir. P-değerleri grup ortalama mutlak hata farklarını değerlendirir; ayrı RMSE/R²/AUC testleri değildir. Bu düzeltme önceki test sonuçlarına bakılarak mimari geliştirilmesini düzeltmez.

Oluşacak dosyalar:

- Proje kökünde ve `results/real_research/final_advisor/` içinde `FRIDAY_ADVISOR_REPORT.md`.
- Aynı yeni dizinde kontrolü ekleyen `evaluation_full_statistics.json` ve hash kaydı.
- `control/control_policy_frozen.json`, model, geliştirme kayıtları ve tahmin kilidi.
- `lockbox/untouched_lockbox_audit.json` ve değişmez kullanım-geçmişi kayıtları.
- `volume_metrics.tex`, `physics_ablation.tex`, `paired_statistics.tex`, `confidence_intervals.tex`, `other_properties.tex` ve hepsini çağıran `latex_tables.tex`.

Tamamlanmış çıktılardan sadece raporları yeniden yazmak için aynı PowerShell dosyasına `-ReportOnly` eklenebilir; model veya istatistik hesaplanmaz.

## İddia sınırı

V4'ün kontrol modelinden anlamlı biçimde üstün olması, bu örneklemde daha geniş router bileşiminin ek katkısını destekler. Tek başına ölçeklenmiş komşu bilgisinin nedensel ispatı değildir: V4 ayrıca Qwen bayrakları ve farklı model/yönlendirme bileşenleri kullanır. 2.000 kristallik değerlendirme keşifsel olarak kalır. Bilinmeyen ön eğitim maruziyeti dışlanamaz. Tarihsel %6,87 sonucunun birebir tekrarı ve bağımsız nihai doğrulama, bu yeni kontrol eklenince otomatik olarak tamamlanmış olmaz.
