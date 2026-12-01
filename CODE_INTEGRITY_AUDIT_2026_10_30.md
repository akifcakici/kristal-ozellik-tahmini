# Kod ve akademik dürüstlük denetimi — 30 Ekim 2026

## Sonuç

İncelenen etkin V3/V4 ve JARVIS-600 tahmin yolunda testin gerçek hacmini tahmine kopyalayan, başarı yüzdesini zorla uygulayan veya rapordaki hacim MAE değerlerini uyduran bir işlem saptamadım. Bu bulgu, bütün geçmiş çalışmalar için “%100 sızıntısızlık” garantisi değildir.

**Bununla birlikte, “üç özelliği de iyileştiren, kazanımı yalnızca RAG'den gelen ve henüz yapısı bilinmeyen kristallerin hacmini öngören genel router” iddiası mevcut kodla desteklenmiyor.** Aşağıdaki kapsam ve karşılaştırma sorunları makalede açıkça belirtilmeli. Donmuş deney kodu, politikalar, önbellekler ve sonuçlar bu denetimde değiştirilmedi.

## 1. Band-gap neden hiç değişmiyor? Kesin kod bulgusu

- `publication_benchmark.py:457-464`: direct/indirect çıktısı LLM-Prop ile bileşim modelinin sabit 50/50 karışımı. Full-router band-gap sütunu doğrudan `LLM_Prop::band_gap` sütunundan kopyalanıyor.
- `physics_volume_router.py:265`: V4 yalnızca `volume` değerini değiştiriyor; diğer hedefler önceki router çıktısından aynen kopyalanıyor.
- `semantic_volume_experiment.py:324-325`: aynı ayrım daha eski deneyde de mevcut.
- `true_lockbox_predict.py:435-438`: yeni JARVIS lockbox yalnızca hacmi değerlendiriyor.

Dolayısıyla band-gap'in aynı kalması deneysel bir koruma başarısı veya router'ın band-gap uzmanının başarılı olduğuna dair kanıt değil, uygulamanın açık tercihidir. Direct/indirect kazancı da bu sürümde öğrenilmiş hacim gate'inin başarısı olarak sunulmamalı. Eski 300 kristallik band-gap/AUC değerleri yeni 600 kristalin sonucu değildir.

## 2. Hacim karşılaştırmasında eşit olmayan bilgi bütçesi var

`textedge_router/official_llmprop.py:20-24`, resmi modele verilen metindeki Å cinsinden sayısal bağ uzunluklarını `[NUM]`, açıları `[ANG]` yapıyor. Bu davranış yereldeki resmi LLM-Prop yardımcı koduyla uyumlu bir ön işleme; tek başına modeli kasıtlı zayıflatma kanıtı değil.

Ancak `semantic_volume_experiment.py:122-133`, router'ın yapısal özelliklerinde **ham sayısal bağ uzunluklarının ortalama ve standart sapmasını** kullanıyor. `stacked_volume_router.py:102-105` bu özellikleri ve ham metinden gelen yoğun vektörleri modele ekliyor. V4 ayrıca CIF'ten doğrulanmış tam hücre atom sayısı ve yarıçap tabanları alıyor.

Bu nedenle router ile yalın LLM-Prop aynı bilgi bütçesine sahip değil. Hacim ölçeğiyle ilişkili ek fizik bilgisi ve ek denetimli kalibrasyon, kazanımın makul bir açıklaması. Şu iddia desteklenebilir: “Ek fizik/metin/komşu özellikli birleşik model, bu LLM-Prop baseline'ını geçti.” Şu iddia henüz desteklenmez: “Eşit girdiler altında yalnızca RAG sayesinde bu kadar kazandık.”

No-RAG kontrolü atom/bileşim/radyus/simetri bilgisini kullanıyor (`advisor_physics_control.py:123-156`), fakat V3'ün sayısal bağ uzunluğu özelliklerini, Qwen özelliklerini, aynı uzman ailesini ve aynı rejim gate'ini bütünüyle eşleştirmiyor. Kontrolü geçmek yararlı kanıt; bütün farkın nedensel olarak RAG'den kaynaklandığını tek başına ispatlamaz.

## 3. JARVIS hacim hedefi, verilen gevşetilmiş geometriden hesaplanıyor

`jarvis_lockbox_worker.py:20-27`, Robocrystallographer metnini kaynak JARVIS'in tam kafes matrisi ve atom koordinatlarından üretiyor. `jarvis_quota_inference.py:196-208`, referans hacmi aynı kaynak hücrenin `abs(det(lattice_mat))` değeri olarak hesaplıyor.

**Bu referans uydurma bir etiket değildir; gerçek kaynak geometrinin hacmidir. Fakat bağımsız deneysel hacim ölçümü veya henüz geometri bilinmeden yapılan ileriye dönük hacim öngörüsü de değildir.** Tam CIF/geometri mevcut olduğunda hedef matematiksel olarak zaten hesaplanabilir. Hedefin hesaplanmasını tahmin kilidinden sonraya bırakmak, geometrinin daha önce verilmiş olması gerçeğini değiştirmez.

Etkin fizik özellik çıkarıcısının `_ALLOWED_SCALARS` listesi yalnızca `_chemical_formula_sum` içeriyor; atom döngüsünden tür/doluluk/çokluk alınıyor (`physics_volume_features.py:29-32,145-250,281-385`). Kafes uzunluğu, açısı, koordinat veya determinant bu özelliklere doğrudan alınmıyor. İncelenen yolda test hacminin doğrudan özelliğe aktarıldığını saptamadım. Bununla beraber metin ve gömüler, aynı gevşetilmiş geometrinin bağ uzunluğu gibi dolaylı boyut bilgisini taşıyor. Görev tanımı bunu açıkça kapsamalı.

JARVIS arşivinin tamamı başka hedef alanlarını da içeriyor. Seçiciye ID/geometri projeksiyonu verilmesi ve hedef hacmin sonradan hesaplanması, “etiketler internette ancak tahminlerden sonra indirildi” anlamına gelmiyor. Etiket manifesti bunu dürüstçe `fetched_after_all_predictions_frozen: false` olarak kaydediyor.

## 4. Eğitim, test geri bildirimi ve komşu sızıntısı

- V4 log-hacim Ridge uzmanı validation etiketlerinden öğreniliyor; alfa/clip seçimi bileşime göre ayrılan CV ile, karışım ve rejim seçimi guard ile yapılıyor (`physics_volume_router.py:125-205`). Guard bir geliştirme kümesi.
- No-RAG kontrolünde de validation eğitimi ve guard karışım seçimi var (`advisor_physics_control.py:232-270`).
- V3 ayar taraması validation üzerinde (`stacked_volume_router.py:183-245`). V3 CV'si normal KFold; V4 ve fizik kontrolünün aksine bileşim gruplarını ayırmıyor. Validation CV sonuçları bağımsız test kanıtı olarak sunulmamalı.
- **V3/V4 mimarisi daha eski test sonuçlarına bakıldıktan sonra değiştirildi.** V3 politika kodunda bu durum açıkça kayıtlı (`stacked_volume_router.py:244-245`); V4 politikası da MP sonuçlarını keşifsel sayıyor (`physics_volume_router.py:220`). Parametre fit'inde test etiketi kullanılmaması, mimari düzeyindeki test geri bildirimini ortadan kaldırmaz. MP-2000 bu nedenle kör nihai kanıt değildir.
- Etkin hacim komşu korpusu `data/textedge_real/leakage_clean/train.csv` kaynaklı 125.098 kristal. `physics_volume_runtime.py:182-208,339-377` içindeki gerçek komşu hacimleri ve residual etiketleri **train** kaynaklı. Eğitim komşularının hedeflerinin kullanılması RAG için meşru; sorgunun test etiketiyle karıştırılmamalı.
- JARVIS kabul kodu ID/metin/CIF kopyalarını ve aynı bileşimdeki ölçekten bağımsız eşdeğer yapıları reddediyor; parse/karşılaştırma hatasında aday kabul edilmiyor (`jarvis_quota_selection.py:109-169,336-346`).
- Kayıtlı JARVIS denetimi 200+200+200 kabul, 0 geçmiş ID örtüşmesi gösteriyor. Bu turda pahalı StructureMatcher karşılaştırmaları yeniden çalıştırılmadı; kod ve mevcut kayıtlar incelendi. Bilinmeyen yayımlanmış model ön-eğitim maruziyeti bu kayıtlarla tamamen dışlanamaz.

## 5. “GraphRAG” adının kapsamı daraltılmalı

`publication_benchmark.py:294-331` içindeki kristal hacim graph kolu, element fraksiyonlarının ağırlıklı Jaccard benzerliğiyle komşu seçiyor. `semantic_volume_experiment.py:171-178` de aynı tür bileşim benzerliğini kullanıyor. Bu hesap, makaledeki yöntem bölümünde **element/bileşim temelli komşu kolu** olarak tarif edilmeli.

Bu tahmin yolu; MOF GraphRAG community report'ları üzerinden LLM ile çok adımlı bilgi çıkaran bir okuyucu değildir. Projedeki ayrı MOF/GraphRAG soru-cevap hattının varlığı, o mekanizmanın V4 hacim kazanımını ürettiğini kanıtlamaz. 51.158 MOF kaydı da 125.098 kristallik hacim komşu havuzuyla aynı korpus gibi sunulmamalı.

## 6. Sonuç dosyaları gerçekten ne gösteriyor?

Mevcut 600 JARVIS kristalinin `labels.csv` ve üç `predictions.csv` dosyası okunarak, model çalıştırmadan MAE/RMSE/R² aritmetiği yeniden kontrol edildi. Her kohortta 200 satır ve dört modelde de sonlu tahmin mevcut. Hesaplanan değerler değerlendirme JSON'uyla uyuşuyor:

| JARVIS kohortu | N | LLM-Prop MAE | V4 MAE | Kazanım | V4 R² |
|---|---:|---:|---:|---:|---:|
| Standard | 200 | 66,71182 | 58,74336 | %11,94460 | 0,41643 |
| Composition-OOD | 200 | 38,74341 | 35,13692 | %9,30866 | -0,07277 |
| Structural stress | 200 | 331,95148 | 273,35409 | %17,65240 | -1,97130 |

MAE birimi Å³. Kazanım `(MAE_baseline - MAE_V4) / MAE_baseline` olarak hesaplanıyor. Kod taramasında %6,87/248,04/231,01 sabitlerinin tahminleri hedefe zorladığı bir işlem bulunmadı; bunlar tarihsel karşılaştırma/metaveri alanlarında geçiyor.

Kazanımın yüksek görünmesi tek başına hile belirtisi değil: stres kümesinde baseline çok hatalı ve V4'ün 273 Å³ MAE'si hâlâ büyük. Negatif R², ilgili kohortta karesel hata bakımından kohortun gerçek-hedef ortalamasını kullanmanın bile daha düşük hata verdiği anlamına gelir; burada bu ortalama bir deploy edilebilir kör baseline olarak denenmiş değildir.

İstatistik kodu MAE, RMSE ve R²'yi standart formüllerle hesaplıyor (`publication_metrics.py:6-16`). Eşleştirilmiş mutlak hata farkları üzerinde bileşim-grubu testleri ve grup bootstrap'ı var; Wilcoxon p-değeri doğrudan RMSE/R² testi değildir (`publication_metrics.py:30-66`).

Composition-OOD'de V4–LLM-Prop karşılaştırmasının Holm-Wilcoxon p-değeri **0,44631**; Holm paired-t p-değeri **0,01389**. OOD MedAE 14,78015'ten 15,37453'e kötüleşiyor. Bu yüzden “her ölçütte ve her testte üstünlük kanıtlandı” denemez. Standard ve stres için kayıtlı Holm-Wilcoxon sonuçları anlamlı. %95 bootstrap aralıkları noktasal; eşzamanlı bütün karşılaştırmaları kapsayan aralıklar değil.

## 7. Bu denetimde bağımsız kontrol edilen dosya bağları

- Değerlendirme JSON SHA256'sı `score_commit.json` ile eşleşiyor.
- Tahmin kilidi SHA256'sı scoring commit ile eşleşiyor.
- Donmuş model manifesti SHA256'sı scoring commit ile eşleşiyor.
- V3, V4 ve No-RAG kontrol politika dosyalarının SHA256'ları donmuş manifestle eşleşiyor.
- Donmuş manifestteki **31 Python/PowerShell kaynak dosyasının tamamı** mevcut dosyalarla eşleşiyor.
- Etiket dosyasının SHA256'sı ve etiket manifestindeki tahmin-kilidi bağı eşleşiyor.

Bu kontroller kayıtların sonradan değişmediğine destek verir; tek başına doğru görev tanımı, adil ablation veya tüm tarihçe için bağımsız körlük sertifikası değildir. Büyük ağırlık/vektör dosyaları ve yapı eşleşmeleri bu turda yeniden hesaplanmadı. Terminal, deney, model, indirme, bootstrap veya test komutu çalıştırılmadı.

## 8. Makale ve danışman için kullanılabilecek dürüst iddia

“Donmuş fizik/bileşim/metin/komşu özellikli hacim modeli, yerel deney geçmişinden ayrıştırılmış JARVIS-DFT örnekleminde mevcut LLM-Prop uygulamasına göre kohorta bağlı MAE azalması sağladı. Band-gap bu sürümde değiştirilmedi. Görev, sağlanan gevşetilmiş yapı/metin temsillerinden kaynak hücre hacmini kestirmektir. Birleşik modelin bilgi ve kalibrasyon bütçesi yalın LLM-Prop'tan geniştir; toplam kazancın yalnızca RAG'ye atfedilmesi için eş-girdili, eş-uzmanlı kanal ablationları gerekir.”

Yayımdan önce öncelik yeni bir başarı yüzdesi aramak değil; girdi farklarını açık yazmak, band-gap/direct kolunu doğru adlandırmak, gerçek graph mekanizmasını tarif etmek ve aynı bağ-uzunluğu/atom/simetri/kalibrasyon bütçesiyle RAG'siz karşılaştırmayı tamamlamaktır. Mevcut MP ve JARVIS etiketleri artık görülmüş olduğundan yeni tasarım seçimi için kullanılırsa aynı kümeler tekrar “untouched” diye adlandırılamaz. Eski donmuş sonuçlar korunmalı, yeni değerlendirmeler ayrı sürüm olarak raporlanmalı.
