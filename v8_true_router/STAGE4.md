# Aşama 4 — gerçek seçicinin geliştirme eğitimi

Önkoşul: `expert_predictions/complete.json` ile kilitlenmiş, her biri 6 ayrı
uzman tahmini içeren 566 validation ve 282 guard satırı. Eski Qwen, embedding,
Structured ve LLM-Prop hesapları tekrarlanmaz. Ollama gerekmez.

`run_v8_stage4.ps1` yalnızca mevcut `HardRouter` sınıfını kullanır; önceki
aşamaların donmuş kodları ve manifestleri değiştirilmez. 857 uzman çıktı
dosyası, kaynaklar, etiket kimlikleri ve tarihsel etiket hashleri doğrulanır.

Validation etiketleriyle her uzman için koşullu hata öğrenilir. Yaprak boyutu
8/24 arasındaki seçim validation'ın bileşim-gruplu OOF sonuçlarına dayanır.
Model validation'ın tamamında fit edilir. Guard, önceden tanımlı üç stratejiden
birini seçer: tek uzmanı seçen hard router, validation'da en iyi sabit uzman,
altı uzmanın sabit eşit ağırlıklı birleşimi. Eşitlikte sade strateji önceliklidir.
Hacim/band-gap seçim ölçütü MAE; direct/indirect Brier'dir. AUC ayrıca raporlanır.

Sabit strateji kazanırsa bu sonuç korunur; gerçek seçicinin başarılı olduğu
iddia edilmez. Öğrenilmiş seçicinin hangi uzmanları seçtiği ve fiilen devreye
alınan stratejinin kapsamı ayrı sayılır. Guard model/strateji seçim verisidir:
buradaki farklara test başarısı, CI veya anlamlılık etiketi konmaz.

Geliştirme etiketlerinin açıldığı olay önceden kaydedilir. Her hedefin modeli,
guard tanısal çıktıları ve politikası ayrı checkpoint ile kaydedilir. Kesilirse
tamamlanan hedef yeniden eğitilmez. Etiket eksikse satır silinmez veya
doldurulmaz; açık hata verilir. Değerlendirme kümelerinin hedefleri açılmaz.

Çıktılar: `artifacts/router_development/policy_frozen.json`, üç ayrı
`*_router.joblib`, hedef bazlı geliştirme metrikleri ve
`DEVELOPMENT_COMPARISON.md`. Bu aşamada bağımsız dış başarı iddiası yoktur.

Sonraki aşama: bu donmuş modeller ve train uzmanlarıyla değerlendirme
girdilerinin bağımsız uzman tahminleri; sonra tahmin kilidi; sonra ayrı scoring.
Önceden görülmüş MP/JARVIS kümesi bu yeni mimari için retrospektiftir.

Bu dosyalar kaydedildi; asistan tarafından script veya test çalıştırılmadı.
