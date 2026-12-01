# Kaynak kontrollü yerel uzman yetkinliği

Amaç, bir kristal için uzman değiştirmenin güvenilir geliştirme kanıtı olup olmadığını ölçmek ve yetersiz kanıtta güçlü sabit yönteme dönmektir.

## Mekanizma

Altı uzmanın ortak maskeli metinden elde edilmiş ham tahminleri kullanılır. Seçiciye yalnız tahmin matrisi, metinden türeyen TRAIN desteği, uzman güven sinyalleri ve metinsel rejim verilir. Kimlik, kaynak adı, CIF ve değerlendirme etiketi çıkarım sözlüğünde kabul edilmez.

Özellik uzayında yakın geliştirme örneklerinin eşleştirilmiş hata farkları yerel yetkinlik kanıtıdır. Komşular 32 veya 96 örnektir; müdahale tek uzmana tamamen veya yarı yarıya geçiştir. Karşılaştırılan sabit yöntemler eğitimde seçilmiş tekil uzman, eşit satır ağırlığıyla öğrenilmiş karışım ve kaynakları dengeleyen karışımdır.

Tekrarlanan bileşimlerin ağırlıkları birlikte toplanır. En az 12 farklı ve 12 etkin bileşim, pozitif yerel alt sınır ve girdi desteği gerekir. Girdi desteğinin kesme noktası yalnız eğitim girdilerindeki en yakın farklı bileşim uzaklıklarının %95 yüzdeliğidir. Yerel alt sınır 1,96 standart hata kullanır; bu, kapsama garantisi olmayan bir kabul sezgisidir.

## İç kabul ve dış ölçüm

Üç bileşim ayrımlı iç katın yanında her kullanılabilir kaynak iç değerlendirme için bütünüyle dışarıda tutulur. Aynı bileşimler diğer eğitim kaynaklarından da çıkarılır. En az iki yeterli kaynak kontrolü gerekir. Dinamik aday iç ana metrikte üç sabitin en iyisini geçmeli ve hiçbir kaynak kontrolünde o kontrolün en güçlü sabitinden izin verilen toleranstan fazla kötüleşmemelidir. Tolerans MAE'de %1, AUC'de 0,005'tir. Bir koşul sağlanmazsa iç katlarda seçilmiş sabit yönteme dönülür.

Beş dış bileşim katı ve kaynak tutma panelleri önceki kilitli deneyin aynısıdır. Böylece önceki seçiciyle eşleştirilmiş karşılaştırma yapılır. Kaynak toleransı ve girdi desteği yeni bir dağılımda hatanın sınırlanacağını garanti etmez. Bu çalışma önceki geliştirme sonuçlarından sonra tasarlanmıştır; yeni bir kör dış test gibi sunulamaz.

## Ölçütler ve kayıtlar

Regresyon için MAE birincil; RMSE, R² ve MedAE ikincildir. İkili hedefte ROC-AUC birincil, Brier ikincildir. 10.000 bileşim-bootstrap örneklemesi, 2.048 eşleştirilmiş küme rastgeleleştirmesi ve panel başına 11 karşılaştırmada Holm/Bonferroni düzeltmesi kullanılır. Hedef ve paneller arasında doğrulayıcı ortak bir iddia kurulmaz.

Çıktılar `results/real_research/source_guarded_competence/` altındadır. Önce protokol ve kaynak kod hashleri, sonra her katın modeli ve tahmini, ardından hedefin bütün kat kilitleri ve son olarak puanlama kaydedilir. Tamamlanma değerlendirme ve puanlama commit'i doğrulandıktan sonra kabul edilir. Aynı bağlam checkpoint'lerden sürdürülebilir; protokol/kod değişiminde geçmiş kayıtların üzerine yazılmaz.

```powershell
.\run_competence_research.ps1 -Phase status
.\run_competence_research.ps1 -Phase test
.\.venv\Scripts\python.exe -X utf8 -B -m pytest competence_selection -q -p no:cacheprovider --basetemp tmp/competence_selection_tests
.\.venv\Scripts\python.exe -X utf8 -u -B -m competence_selection.experiment
```

Tek giriş betiğinde `develop` geliştirme deneyini, `register` kör model kaydını, `predict` tahmin üretimini, `score` ise kilit kontrolünden sonra etiket açma/puanlamayı çalıştırır. Varsayılan aşama yalnız salt-okunur `status` denetimidir. Çalışan sürecin ikinci kopyası başlatılmaz.

Dinamik etkin satır sıfırsa olumlu bir karşılaştırma dahi dinamik seçimin başarısı olarak adlandırılmaz. Sabit geri dönüşün faydası ayrı raporlanır. Kör AFLOW hedefleri bu geliştirme deneyi tarafından açılmaz.
