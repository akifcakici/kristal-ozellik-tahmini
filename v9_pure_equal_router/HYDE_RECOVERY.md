# HyDE birim maskeleme ve yeniden başlatma onarımı — 3 Kasım 2026

Koşu, `eval-experts / mp_standard` aşamasında üretilen bir HyDE cevabı
geometri denetiminden geçmediği için durdu. Eski kodda son maskeleme denetimi,
Qwen çağrısının üç denemelik hata yönetiminin dışındaydı. Hata veren ham cevap
saklanmadığı için o cevabın tam birim yazımı geriye dönük belirlenemiyor.

SQLite üzerinde yalnız okuma yaparak 1.007 mevcut cevap saptadım. Bunların
birinde (`mp-1104293`, değerlendirme girdisi) `2.60-Å` ve `2.09-Å`
ifadeleri eski denetimi geçmişti. Genişletilmiş birim kontrolünde geliştirme
cevaplarında eşleşme yoktu. Bu sırada değerlendirme için HyDE vektörleri,
uzman çıktıları, tahmin kilidi ve hedef okuma kaydı henüz oluşmamıştı.
Etiketleri veya test hatalarını incelemedim.

## Kaydettiğim değişiklik

- Üretilen HyDE metnindeki alternatif uzunluk/açı birimlerini, tireleri,
  aralıkları ve bilimsel gösterimi `[NUM]` / `[ANG]` ile maskeliyorum.
  Birimler durak sözcüklerle silinmeden önce de koruma uyguluyorum.
- Gerçek cevapların ayrıştırılması ve son denetimi aynı üç denemelik Qwen
  hata yönetiminin içinde. Boş/geçersiz cevap yerine kural tabanlı hipotez
  üretmiyorum; denemeler tükenirse kimliği belirten hata ve tüm sağlam
  checkpoint'ler korunuyor.
- Yeni gerçek API cevaplarını ayrıştırmadan önce `response_attempts`
  tablosuna kaydediyorum. Kesinti sonrası kullanılabilir bir tamamlanmış
  cevap varsa tekrar Qwen çağrısı yapmıyorum.
- Mevcut `responses` kayıtlarını silmiyorum veya güncellemiyorum. Eski bir
  değerlendirme cevabında ek maskeleme gerekirse `normalized_responses`
  tablosuna ana kayda bağlı ayrı bir kayıt ekliyorum. Donmuş geliştirme
  cevabının değişmesi gerekirse otomatik yeniden eğitim yerine duruyorum.

## Donmuş deneyin korunması

`artifacts/protocol.json` aynen korunuyor; böylece mevcut giriş, vektör,
uzman ve politika önbelleklerinin bağlamı değişmiyor. `pipeline.py`,
yalnız bu üç dosyanın (`hyde.py`, `pipeline.py`, `scoring.py`) açıkça
kaydedilmiş eski/yeni kaynak izlerini kabul ediyor; diğer değişiklikler
hata veriyor. Eski kaynaklar ve korunan geliştirme dosyalarının izleri:

`artifacts/recovery/hyde_geometry_retry_20261103/repair.json`

Bu kayıt nihai tahmin kilidine ve `evaluation.json` içine de bağlanıyor.
Sorgu metinleri, maskeleme paketleri, Qwen istemi/modeli/seçenekleri,
geliştirme tahminleri, TRAIN uzmanları ve router parametreleri değişmedi.
Bu birim/yanıt işleme onarımı; test sonuçlarına göre model seçimi değil.

Asistan hiçbir Python hattı, model, indirme, embedding veya test çalıştırmadı.
Yalnız dosya/önbellek incelemesi ve kaynak kod kaydı yaptı.

## Devam komutu

Ollama ve `qwen3:4b` açıkken aynı komut kullanılabilir:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\b_cakici\Desktop\son_proje\v9_pure_equal_router\run_v9_pure_equal.ps1"
```

Tamamlanmış yoğun vektörler, geliştirme uzmanları ve router eğitimi
önbellekten geçer. Değerlendirmede yalnız eksik gerçek HyDE çağrıları yapılır;
sonra donmuş uzman tahminleri, kilit, istatistikler ve rapor aşamaları sürer.
