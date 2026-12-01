# İkinci aşama: doğrulanmış önbellek adaptörü

İlk aşama 314 dosyalık V7 kopyasıyla tamamlandı. Bu aşama ilk aşamanın
dosyalarını/protokolünü değiştirmez. Eski araştırma modüllerini import etmez.

Komut: `run_v8_stage2.ps1`. Model veya test çalıştırmaz; disk hash kontrolü,
CSV kimlik okuması, hazır vektörlerin norm kontrolü ve küçük girdi bundle'ları
oluşturur. Büyük train vektörünü kopyalamaz. Sonuç `artifacts/cache_bindings`.
Hash kontrolleri disk hızına bağlı olarak zaman alabilir.

Kontroller:

- Tarihsel V7/V6 hash zinciri ve mevcut yapı denetimi sonucu doğrulanır.
- Train kimlik/formül sırası, gerçek dense metin/model/revision/pooling ve
  fizik önbelleğindeki hücre atom sayısı eşleştirilir.
- 566 validation + 282 guard, mevcut complete-case kararından aynen alınır;
  yeni hedef/hata tabanlı örnek seçimi yapılmaz.
- Train/development kimlik ayrıklığı ve kabul edilmiş yapı denetimi üyeliği
  kontrol edilir; StructureMatcher yeniden çalıştırılmaz.
- NPZ'deki eski tahmin/etiket/öğrenilmiş özellik alanları yüklenmez. Yalnız
  ids, formül ve n_atoms gibi açıkça belirtilmiş girdiler okunur.
- Test/evaluation verileri bu aşamada okunmaz. Train CSV de hedef kolonları
  açılmadan okunur. Etiket/baseline yolları yalnız sonraki aşama için kaydedilir.
- Qwen `correct` alanı yönlendirme özelliği olarak kullanılmaz. Gerçek,
  dolu hipotezler, kendi embedding metin hashleriyle eşleştirilir.

Önemli bulgu: Eski HyDE yalnız belirli sorgularda çalışmıştı. Bu yüzden
her kristalde gerçek HyDE tahmini varmış gibi davranılamaz. Eksikler ayrı
JSON listelerine yazılır; normal query vektörü HyDE diye sunulmaz. Sonraki
aşama yeni V8 önbelleğine yalnız eksik gerçek çağrıları yazacak veya önceden
tanımlı açık uzman-kullanılabilirliği politikasını uygulayacak. Mevcut
altı-uzman seçici tam tahmin matrisi beklediği için eksikler çözülmeden fit
edilmeyecek. Yeni çağrıları da kullanıcı çalıştıracak.

Geçersiz gerçek atom metadata'sı sıfırla doldurulmaz; availability maskesiyle
raporlanır. Sonraki uzman üretimi bu maskeleri açıkça ele almak zorundadır.

Bağlantılar ikinci kez çalıştırıldığında hash/protokol değişimi sessizce
kabul edilmez. Eski sonuçlar ve Qwen SQLite dosyaları yazılabilir açılmaz.
Tamamlanmış çıktı varsa bu aşamayı tekrarlamak gerekmez. Yeni V8 modülleri
eklendikten sonra stage1'i yeniden koşturmayın; kayıtlı stage1 protocol
değiştirilmeden stage2 kendi kaynak manifestini üretir.

Bu teslimde komutlar/testler çalıştırılmadı; çalışma zamanı doğrulaması henüz
yapılmadı. Bu aşama sonuç üretmez, üçüncü aşamadaki bağımsız uzman üretimi
için girdi ve önbellek bağlarını kurar.
