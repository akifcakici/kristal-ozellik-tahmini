# Kota ile duran, donmuş JARVIS dış doğrulaması

Kullanıcının çalıştıracağı tek komut:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\b_cakici\Desktop\son_proje\run_external_lockbox_600.ps1"
```

Önce eski JARVIS koşusu hâlâ çalışıyorsa Ctrl+C ile durdurulur. Yeni hazırlık aşaması eski koşunun kilidini denetler; iki süreç aynı denetim veritabanını eşzamanlı değiştirmez. Yeni çıktı dizini `results/real_research/jarvis_lockbox_600/` olur. Eski çalışma dizini ve kaynak/model dosyaları korunur.

## Değişen ve sabit kalan tanımlar

Hedef 200 Standard, 200 Composition-OOD ve 200 Structural Stress olmak üzere 600 kristaldir. Örneklem büyütme yalnızca önceki kaynakta model tahminleri veya hedef değerlendirmesi başlamamışsa yapılır. Hazırlık bunu kontrol eder. Eski V4, V3, No-RAG kontrol ve LLM-Prop ağırlıkları/normalizasyonları/eşikleri değişmez; yeni eğitim veya eşik araması yapılmaz.

Stres örneklemi önceki v2'nin atom sayısı sıralamasını devam ettirir. Daha önce seçilmiş temiz girdiler korunur; kalan kota, atom sayısı azalan ve sabit seed/ID hash sırasındaki uygun girdilerle tamamlanır. OOD ve standard için önceki bileşim tanımları ve deterministik sıra kullanılır. Önceden başka kohorta ayrılmış bir girdi tekrar seçilmez. Bu örneklem protokolünün 600 hedefi için büyütülmesidir; eski sabit 64 atom sınırı deneyi olarak sunulmaz.

## Süre ve erken durdurma

Eski kaynakta `break` zaten vardı, ancak aday sayısını toplam kabul sayısı gibi gösteren ilerleme çubuğu yanıltıcı uzun ETA üretebiliyordu. Yeni hazırlık her kohortta kabul sayısını ve incelenen aday sayısını ayrı gösterir; geçerli kabul sayısı 200'e ulaşınca başka adayın `StructureMatcher` denetimine geçmez. İki aşamalı yapı/metin kontrolü bittikten sonra bir satır kotaya sayılır.

Yeni kopyada kimlik indeksi oluşturulur ve aynı CIF'e ait tekrar referansları birden fazla pahalı eşleştirmeye sokulmaz. Önceki yapı karşılaştırmaları, seçilmiş girdiler ve gerçek Robocrys açıklamaları yeniden kullanılır. Her tamamlanmış adayın kararı ve seçim durumu diske yazılır. Kabul edilmemiş adayın eski olumlu kararı, sonradan eklenen seçilmiş yapılarla olası çakışmayı atlamak için kullanılmaz.

İndeks/önbellek optimizasyonu bağımsızlık denetimini gevşetmez. Tek bir çok karmaşık yapı uzun sürebilir; sabit tamamlanma süresi garanti edilmez. Yeterli temiz aday bulunamazsa 600 sayısı zorla doldurulmaz: kullanılan gerçek sayılar ve havuzun tükendiği raporlanır. Bir kohortta değerlendirmeye yetmeyecek kadar az örnek varsa neden kaydedilir ve tamamlanmış doğrulama iddia edilmez.

## Kesintiden devam ve sonuçlar

Aynı komut tekrar çalıştırılabilir. Model tahminleri başlamadan kohort kimlikleri ve gerçek geometri dosyaları kilitlenir. Qwen/HyDE, yoğun vektörler ve gerçek LLM-Prop tahminleri kendi yeni dizinlerinde checkpoint kullanır. Bütün dört modelin bütün satırları kilitlenmeden referans hacimler hesaplanmaz.

Referans hedef, değiştirilmemiş JARVIS-DFT gevşetilmiş hücre matrisinin mutlak determinantıdır; deneysel hacim değildir. Kaynak toplu arşivi başka özellikler de içerir; seçici yalnızca önceden oluşturulmuş kimlik/geometri projeksiyonunu okur. Hacim determinantı modellerin özniteliği olarak kullanılmaz. Açıklamalar gerçek Robocrystallographer ile üretilir.

Puanlama gerçek satır sayılarıyla MAE, RMSE, R², MedAE ve 2.000 tekrarlı bileşim-grubu bootstrap CI95 hesaplar. Dört karşılaştırma × üç kohort × iki birincil mutlak hata testi için 24 testlik Holm ailesi önceden ilan edilir. Tanımsız test p-değerleri uydurulmaz; diğer testler 24 testlik aileye göre muhafazakâr düzeltilir. CI95 aralıkları noktasaldır, eşzamanlı değildir.

Oluşacak çıktılar:

- `evaluation_full_statistics.json`, `score_commit.json`;
- `QUOTA_LOCKBOX_REPORT.md` ve LaTeX tablo paketi;
- proje kökündeki `FRIDAY_ADVISOR_REPORT.md` dosyasında güncellenmiş Bölüm 5;
- eski raporun yedeği, donmuş protokol/model/tahmin kayıtları ve aday karar checkpoint'leri.

Negatif veya belirsiz sonuçlar da raporlanır. Daha fazla örnek başarı yüzdesini veya her etki için yeterli gücü garanti etmez. Önceki 2.000 MP sonucu keşifsel kalır; yayımlanmış modellerin bilinmeyen ön eğitim maruziyeti ve tek bir kontrolle RAG kanalının nedensel etkisinin ayrılamaması sınırlamaları sürer. Bu hat yeni band-gap veya Direct/Indirect AUC ölçümü üretmez.

Bu geliştirme sırasında terminal komutu, indirme, eğitim, model, test veya deney çalıştırılmamıştır.
