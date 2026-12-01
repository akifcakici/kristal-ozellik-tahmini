# V6 düzeltme protokolü

Bu dosya, yeni hesaplamalar yapılmadan önce kaydedildi. Eski sonuçlar ve donmuş
model kodları değiştirilmez. Yeni çıktı dizini `results/real_research/fair_router_v6`.

- RAG'siz kontrol ve bütün retrieval varyantlarında aynı sorgu metni, sayısal bağ
  uzunluğu özetleri, atom/radyus/simetri, bileşim, hem kısa pencere hem tam metin
  yoğun sorgu vektörleri ve
  eğitimde öğrenilmiş sorgu-bazlı residual özellikleri kullanılır.
- Kontrolün girdisine komşu bilgisi gizlenmez. Komşu-koşullu Qwen oyları iki
  taraftan da çıkarılır. HyDE yalnızca adı belirtilen retrieval kanalındadır.
- Aynı estimator ailesi, alfa listesi, bileşim-gruplu validation CV ve guard
  karışım taraması bütün varyantlara uygulanır. Model seçiminde mevcut test/OOD
  etiketleri okunmaz. Başarı yüzdesi veya pozitif düzeltme zorlanmaz.
- Hacim, band-gap ve direct/indirect ayrı politikalarla değerlendirilir. Bir
  hedefin guard ağırlığı sıfır seçilirse bunun gerekçesi rapora yazılır; çıktılar
  hard-coded bir band-gap geçişiyle kopyalanmaz.
- Graph kolu element-bileşim benzerliği kolu olarak adlandırılır. Ayrı MOF
  GraphRAG okuyucusu hacim başarısının mekanizması olarak gösterilmez.
- Görev, bilinen gevşetilmiş yapı/metin girdilerinden kaynak hücre özelliğini
  kestirmektir. Tam geometrinin determinantıyla hesaplanabilen hacim,
  bilinmeyen yapının ileriye dönük keşfi diye sunulmaz.
- Mevcut bütün 2.000 MP ve 600 JARVIS sonuçları yeni V6 için keşifseldir. Bu
  dosyayı hazırlarken bu sonuçlar zaten bilindiğinden yeni bağımsız doğrulama
  tamamlandı denmez. Sonraki bağımsız doğrulama için yeni kaynak/protokol ve bu
  sürümün önceden donmuş politikası gerekir.
- Önce tahminler kilitlenir, sonra ayrı süreçte scoring yapılır. İstatistikler
  disk checkpoint'leriyle sürdürülür. MAE/RMSE/R²/MedAE, CI95, Holm düzeltilmiş
  eşleştirilmiş testler ve kanal ablationları raporlanır; negatif sonuçlar korunur.

Mevcut Qwen ve embedding dosyaları yeniden üretilmez. Guard için daha önce
üretilmemiş band-gap/direct temel tahminleri gerekirse gerçek LLM-Prop ile yeni
dizinde önbelleklenir. JARVIS-600'de bu protokol yalnızca hacim etiketi kullanır;
eksik band-gap/direct etiketi icat edilmez.

Çalıştırma yalnızca kullanıcı tarafından yapılacak. Kod yazımı sırasında test,
model, indirme veya deney çalıştırılmadı; başarı henüz iddia edilmiyor.

Ek yapısal temizlik: Seçili 900 geliştirme ve 2.600 eski değerlendirme girdisi,
eğitim ve önceki kabul edilen yapılara karşı ölçekten bağımsız StructureMatcher
ile denetlenir. Önceki karşılaştırmalar salt okunur alınır; kararlar her satırda
checkpoint edilir. Eşdeğer veya çözülemeyen girdiler yalnız girdi bilgisiyle
dışlanır. Bütün modeller aynı kalan satırlarda karşılaştırılır. Özgün ve kalan
sayılar, dışlanan kimlikler ve gerekçeleri raporlanır; kalan sayı 2.600'den az
olabilir. Kaynak evrenindeki 75.993 adayın tamamı yeniden taranmaz. Eşdeğerlik
toleransları veya sıra yeni sonuçları daha iyi göstermek için değiştirilemez.
