# V10 — Eşit girdili, rejim farkında staj router’ı

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\b_cakici\Desktop\son_proje\v10_final_internship_router\run_v10_final.ps1"
```

Komut Ollama gerektirmez. Qwen, LLM-Prop veya embedding modeli çalıştırmaz;
PDF üretmez. V9 dosyalarını salt okunur kullanır. İlk koşu 125.098 satırlık
maskeli TRAIN metinlerini, kaydedilmiş komşuları ve hazır vektörleri okuyup
küçük bir V10 önbelleği kurar. Süre diske bağlıdır; tamamlanmış bir koşunun
tekrarı yalnız sonuç tablosunu açar. V10 çıktılarını kendi `artifacts`
dizinine kaydeder.

**Hacim.** Vector, Hybrid, Graph ve HyDE'nin geniş TRAIN havuzundaki
kaydedilmiş komşuları doğrudan hedef tahminini oluşturur. Gerçek resmi
LLM-Prop hacim çıktısı olan 2.048 adayın tamamı TRAIN üyesidir. Yalnız
resmi giriş token dizisi ile V9 maskeli metninin token dizisi aynı olan,
sonlu ve pozitif ölçekli eşleşmeler kalibrasyona girer. Kalan adayları her
kanal kendi arama yöntemiyle yeniden sıralar; vektörler ve indeksler V9'dan
gelir. Hybrid sıralaması yalnız BM25 ve dense RRF'dir. Sıralama sonrası
ağırlıkta indirgenmiş bileşim örtüşmesi, metindeki kristal sistemi ve uzay
grubu eşleşmesi kullanılır. Bu başlık hiçbir CIF, atom sayısı veya Z okumaz.

`B_q` sorgunun dondurulmuş LLM-Prop tahmini, `y_i` TRAIN etiketi ve `B_i`
aynı checkpoint'in TRAIN tahmini olmak üzere, aday düzeltmeler
`B_q + s * sum(w_i * (y_i - B_i))` ve
`B_q * exp(s * sum(w_i * log(y_i / B_i)))` biçimindedir. Pozitif hacim için
sayısal alt sınır, TRAIN %2–98 kırpması ve etkili komşu sayısından gelen
`s = ESS/(ESS+4)` kullanılır. Bir aday oran tahminini doğrudan komşu hacmiyle
birleştirir. Yetersiz yerel Graph kanıtında kendi doğrudan tahmini kalır;
kalibrasyon kapsamı dosyaya yazılır. Genel TRAIN oranı ayrı bir kontrol
olarak, yerel retrieval'ın ek katkısını sınar. Bu yaklaşım Z varyansını
azaltmayı dener; ortadan kaldırdığını veya OOD'ye genellediğini varsaymaz.
TRAIN hataları resmi checkpoint'in kayıtlı eğitim içi tahminlerinden gelir;
bunları out-of-fold hata olarak adlandırmıyoruz.

**Elektronik hedefler.** Band-gap ve direct/indirect için resmi TRAIN
LLM-Prop tahmini yok. Bu kanallar orijinal V9 komşu tahmini, eşleşme ağırlıklı
TRAIN hedefi ve sorgunun LLM-Prop tahminine doğru daraltılmış adayları
karşılaştırır. Daraltma, TRAIN LLM-Prop residual'ı olarak raporlanmaz.
Structured ve LLM-Prop, V9'dan aynen alınır. JARVIS'te yalnız hacim
kayıtlıdır; diğer hedefler `N/A` görünür.

**Seçici.** Validation, başlıkları, sabit uzman kontrolünü ve göreli risk
regresyonunu belirler. Guard; Ridge düzenlemesini, rejim ortalamasına
daraltmayı, top-k ve softmax sıcaklığını seçer. Girdiler TRAIN bileşim
sıklığı, indirgenmiş element örtüşmesi, maskeli metin uzunluğu ve motif
sayısı, kanal komşu benzerliği/yayılımı ve uzman uyuşmazlığıdır. Rejim
özellikten türetilir; kohort adı, kimlik veya hedef router girdisi değildir.
Validation ve guard'da sırasıyla 241 ve 136 görünür bileşim TRAIN'de birebir
bulunmuyor; bunlar yeni bir bağımsız OOD testi değildir. Router hiçbir
uzmanın seçilmesini zorunlu kılmaz. Anlamlı fark olup olmadığı, sonuçlara
bakıldıktan sonra ölçülür; router'ın üstün çıkması bir kabul koşulu değildir.

**Çıktı.** Ekranda MAE, Brier ve ROC-AUC, altı uzman, Best Fixed, eşit
ortalama ve V10; ayrıca birinci uzman ve top-k katılım sayıları gösterilir.
`evaluation.json` tüm metrikleri, rejim ve kalibrasyon kapsamını, güven
aralıklarını ve Holm düzeltmeli karşılaştırmaları içerir. Anlamlılık testleri
MAE/Brier farkı içindir; AUC yalnız betimleyicidir. `all_methods.csv`
makine tarafından okunur, `terminal_table.txt` aynı ekran tablosudur.

Politika ve tüm değerlendirme tahminleri, değerlendirme etiketleri
açılmadan önce kaydedilip SHA-256 ile kilitlenir. V9'un yayınlanmış sonuçları
V10 tasarımına gerekçe olduğundan aynı MP/JARVIS kümeleri üzerindeki ölçüm
**retrospektiftir**. Bu kümeler V10 ağırlıklarına/başlık seçimine girmez.
