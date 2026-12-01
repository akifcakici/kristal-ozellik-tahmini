# Staj projesinin devamı: güvenli uzman seçimi

Araştırma sorusu: **Bir uzmanı yalnız güvenilir olduğu kristallerde kullanmak, LLM-Prop, sabit uzman ve sabit ortalamaya karşı ne kazandırıyor?**

İlk rapordaki üç davranış korundu: tabanı koruma, koşullu uzman seçimi ve direct/indirect için doğrulamanın desteklemesi halinde sabit uzman. Hacim ve bant aralığında her kristale uygulanan uzman, router başarısı değil, kontrol olarak raporlanır. Önceki PDF’ler, V10 sonuçları ve tahmin önbellekleri tarihsel olarak korunur.

## Çalışan akış

1. Kaynak olarak aynı maskeli sorgulara dayanan donmuş uzman tahminleri alınır. CIF veya sorgu hücresindeki atom sayısı kullanılmaz. Hacimde resmî TRAIN LLM-Prop tahmini olan komşulardan üretilmiş mevcut oran başlıkları kullanılır.
2. 566 validation kaydı her hedef için en fazla bir kural önerir. Koşullu kural, uzman ile LLM-Prop tahmininin ayrışmasını ve mevcut komşu kanıtını kullanır. Koşullu tahmin validation’da hem tabandan hem aynı uzmanın her kayda uygulanmasından daha düşük hata vermelidir. Staj çalışmasındaki 80 Å³ farkı hacim için aday eşiklerden biridir; yeni kümelere zorla uygulanmaz.
3. Guard’dan validation ile aynı bileşim grubuna sahip 96 kayıt çıkarıldı; 186 kayıt kaldı. Bu guard geçmişte de kullanıldığı için bağımsız dış test değildir. Guard yalnızca tek öneriyi kabul eder veya reddeder; veto gelince ikinci bir aday denenmez. Kabul için müdahale kapsamı, müdahale edilenlerde hata dengesi ve bileşim bootstrap’ında üç hedef için düzeltilmiş pozitif alt sınır aranır. Sınıflandırmada ayrıca AUC’nin düşmemesi gerekir.
4. Politika ve geçmiş kümelerin tahminleri, geçmiş etiketlerden hata hesabı yapılmadan önce ayrı kaydedilir. Puanlama, LLM-Prop, validation’da seçilen sabit uzman ve altı yöntemin eşit ortalamasını aynı kayıtlar üzerinde karşılaştırır. Kayıt bazında iyileşen, kötüleşen ve aynı kalan sonuçlar ayrı sayılır. Geçmiş 2.599 kayıt, politika için yeni bağımsız doğrulama olarak kullanılmaz.

## Ölçülen sonuç

Koşullu hacim veya bant aralığı adayı validation koşullarını geçmedi. Direct/indirect için önerilen HyDE kuralı guard’da 10 tahmini değiştirdi (5 daha iyi, 5 daha kötü); kapsam ve güven koşullarını sağlamadı. Donmuş politika üç hedefte de LLM-Prop’a döndü. Geçmiş kümelerde 12 karşılaştırmanın tamamında çıktı bu nedenle LLM-Prop ile aynıdır: **yeni yönlendirme kazanımı gösterilmedi.**

Sabit uzmana her hedefte izin veren ilk denetim ayrı tutuldu (`artifacts/`). Guard, hacimde Vector’u her kayıtta kullanmayı destekledi. Bu yaklaşım MP Standart’ta hata düşürürken MP Bileşim-OOD ve MP Yapısal stres’te hatayı artırdı. Bu sonuç, koşullu hacim yönlendirmesinin kazanımı olarak kullanılmaz. İlk denetimin kaynak kopyaları `artifacts/source_snapshot/` altında saklanır.

## Yeniden çalıştırma ve dosyalar

`run_safe_router_followup.ps1` yalnız mevcut önbellekleri okur ve sayısal denetimi çalıştırır. Model çıkarımı, embedding, eğitim, indirme veya PDF adımı yoktur. `artifacts_selective/policy.json` aday, guard kanıtı ve veto nedenlerini; `artifacts_selective/historical_diagnostic.json` geçmiş karşılaştırmaları içerir.

## Yeni veri için açık kalan aşama

Diskteki MP uygunluk denetimi, daha önce taranan sabit veri sürümünden hiç görülmemiş bir küme çıkarılamadığını kaydediyor. Bu proje henüz yeni bir bağımsız doğrulama üretmedi. Yeni geliştirme verisinde özellikle komşu kanıtının azaldığı ve yapı karmaşıklığının arttığı durumları temsil etmek, ardından politikanın görmediği başka kayıtları son ölçüme ayırmak gerekir. Eski 150 kristal tarihsel bağımsız sonuçtur; yeni politika için tekrar kullanılınca yeni bir bağımsız test sayılmaz.

`python -m safe_router_followup.run predict-external --packet <blind.npz> --source <receipt.json>` mevcut dondurulmuş politikayı etiket içermeyen uzman paketine uygular. Paket, V10 ile aynı uzman sırası ve başlık şemasını kullanmalıdır; gerekli alanlar `run.py` içindeki `blind_packet` denetiminde listelenmiştir. Kaynak kaydı `packet_sha256`, `policy_sha256`, `source_release` ve `expert_order` alanlarını taşır. Bu adım bilinen TRAIN, geliştirme ve test kimlikleriyle çakışmayı reddeder; yapısal eşdeğerlik veya bütün geçmiş envanterle çakışmama garantisi vermez. Önceden etiket görülmediği ve yapı ayrıklığı ayrı denetlenmeden bağımsızlık iddia edilmez.

`python -m safe_router_followup.run score-external --labels <labels.csv>` yalnız kilitlenmiş tahminleri puanlar. Etiket dosyasında `material_id,volume,band_gap,is_gap_direct` sütunları bulunur. Bu komut politikayı yeniden ayarlamaz.
