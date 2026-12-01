# Hazırlık aşaması maskeleme düzeltmesi

Kök neden dosya okumasıyla doğrulandı: `galago_rmstop.txt` içinde tek başına
`Å` ve `°` bulunuyor. Değiştirilmemiş resmi ön işlem önce stopword silip sonra
ölçüm regexlerini çalıştırdığı için `2.35 Å and ...` gibi biçimlerde birim
silinip sayı açık kalabilir. `2.35 Å.` gibi noktalı birimlerde aynı sorun
zorunlu olarak oluşmaz. Bu yüzden bütün geçmiş tahminleri bozuk ilan etmek
de, kontrolü kaldırıp geçmek de doğru değildir.

V9 aynı resmi sayı/açı regexlerini ÖNCE uygular, sonra resmi fonksiyonu ve
tokenizer'ı kullanır. `Å`/`Å.`/`Å)` ve derece biçimlerini sınayan invariant
korundu ve genişletildi. V7/V8/resmi kaynak dosyaları değiştirilmedi.

Önbellek kararı gerçek sorgu bazında verilir: eski resmi girişin tam 888-token
ID dizisi ile yeni ortak görünür metnin modele girecek token-ID dizisi
karşılaştırılır. Aynıysa mevcut model tahmini korunur. Farklıysa yalnız o
satır aynı resmi checkpoint ile yeniden infer edilir. Hiçbir hedef değeri
bu kararda kullanılmaz. Yenileme sadece V9'un yeni önbelleğine yazılır.

Bu, eski önbelleği sessizce yeni maskeli baseline gibi göstermekten kaçınır.
Maskenin değişmesi sabit pretrained modelin dağılımına etki edebilir;
yeniden eğitim yapılmadığı raporda açık tutulmalıdır.

İlk koşu `Canonicalizer.__init__` içinde, veri/model/embedding üretmeden durdu.
Diskte yalnız `protocol.json` ve boş `inputs/` bulunduğu doğrulandı. Başarısız
kayıt ve ilk V9 kaynakları `artifacts/recovery/mask_order_prepare_failure/`
altında korundu; yalnız başlangıç protokolü yeniden kayıt için kaldırıldı.
Tamamlanmış bilimsel artifact veya pahalı hesaplama önbelleği silinmedi.

Asistan Python, model, test veya pipeline komutu çalıştırmadı. Kullanıcı aynı
PowerShell komutuyla tekrar başlatır; gerçek kontroller o koşuda çalışır.
