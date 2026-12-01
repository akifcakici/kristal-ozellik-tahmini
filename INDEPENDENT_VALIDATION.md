# Kör dış doğrulama: band aralığı

Bu doğrulama, önceden girdi taraması tamamlanmış 400 AFLOW kristalini kullanır: 200 TRAIN formülü görülmüş, 200 TRAIN formülü görülmemiş. Sonuçlar yalnız `results/real_research/prospective_expert_comparison/evaluation.json` ve `score_commit.json` tamamlanıp doğrulandıktan sonra raporlanır.

**Çalışma tamamlandı ve doğrulandı.** Önceden kayıtlı birincil üstünlük koşulu sağlanmadı. Sonuçlar ve güven aralıkları [güncel bulgular](KAYNAK_KONTROLLU_BULGULAR.md) belgesindedir. Bu 400 kayıt artık etiketleri açılmış bir değerlendirmedir; ileride yeni mekanizma tasarlamak için kullanılırsa o mekanizmanın geliştirme verisi sayılır. Aynı kümede yeniden kör doğrulama iddiası kurulmaz.

## Etiket öncesi kayıt

Kaynak kontrollü yerel yetkinlik modelinin bütün geliştirme verisindeki iç seçim sonucu birincil yöntemdir. Önceki dondurulmuş dinamik aday ek karşılaştırmadır. Altı ham uzman tahmini, eğitimde seçilmiş tekil uzman, satır ve kaynak ağırlıklı sabit karışımlar, eşit ortalama ve önceki dinamik aday birlikte kilitlenir. Seçicinin geliştirme girdilerindeki ortalama ağırlıklarıyla sabit kontrol ikincil analizdir.

Birincil başarı, 11 karşılaştırmanın tamamında pozitif Bonferroni tek yönlü bileşim-bootstrap alt sınırı ve Holm düzeltmeli p < 0,05 koşuludur. 10.000 bootstrap ve 2.048 eşleştirilmiş küme rastgeleleştirmesi önceden kaydedilir. 400 satırın tamamı ana popülasyondur; iki formül tabakası ayrıca betimlenir. Etiket görüldükten sonra mekanizma, eşik, kohort veya birincil karşılaştırma değiştirilmez. Başka bir yöntem sonuçta iyi görünürse yeni bir doğrulayıcı kazanan olarak seçilmez.

## Zorunlu sıra

1. Geliştirme ve geçmiş model kilitlerinin hashlerini doğrula; bütün kör hedeflerin kapalı olduğunu denetle.
2. Yeni modeli ve karşılaştırma protokolünü kaydet, model kilidini oluştur.
3. Mevcut kayıtlı ortak uzman-paketi üreticisini değiştirmeden çalıştır. Bu adım gerçek yerel Qwen, embedding ve LLM-Prop çıkarımı içerir.
4. Eski ve yeni karşılaştırmaların bütün tahminlerini SHA-256 ile kilitle.
5. Her iki tahmin kilidini bağlayan etiket öncesi commit'i oluştur.
6. Resmî AFLOW etiketlerini eski kayıtlı getiriciyle aç; geometri/kimlik değişmişse dur, kohorttan sessizce satır çıkarma.
7. Kilitli tahminleri puanla; hedef checkpoint'leri ve değerlendirmeyi commit ile bağla.

```powershell
.\.venv\Scripts\python.exe -X utf8 -u -B prospective_expert_study.py register
.\.venv\Scripts\python.exe -X utf8 -u -B prospective_expert_study.py predict
.\.venv\Scripts\python.exe -X utf8 -u -B prospective_expert_study.py score
.\.venv\Scripts\python.exe -X utf8 -B audit_competence_study.py
```

Aynı anda yalnız bir tahmin/puanlama süreci çalışabilir; hem yeni çalışma kilidi hem ortak paketin özgün çalışma kilidi alınır. Kısmi Qwen cevapları, embedding'ler, resmî model tahminleri ve uzman partileri aynı bağlama bağlı checkpoint'lerden sürdürülür. Gerçek cevap üretilemezse sentetik tamamlayıcı kullanılmaz.

Kör tarama ve ortak uzman-paketi kayıtları önceki dizinde korunur. Yeni karşılaştırma kendi protokol/model/tahmin/puanlama kilitlerini ayrı dizinde tutar. Anahtarlar ve ham model cevapları rapora yazılmaz.

## Yorum sınırları

Bu tek hedefli doğrulama hacim veya doğrudanlık üstünlüğünü kanıtlayamaz. Formül-görülmüş yarı tamamen yeni kimya değildir; yenilik taranan referanslarla sınırlıdır. AFLOW ve eğitim kaynaklarının DFT protokolleri farklı olabilir. Sıfır/negatif veya belirsiz sonuç, tamamlanmış değerlendirmenin geçerli bir araştırma sonucudur; kaybeden tekil uzman karşılaştırmaları saklanmaz.
