# AFLOW REST: geliştirme sonucu ve kör test kararı

Önceden belirlenen veto uygulandı. 180 son test kristalinin etiketi açılmadı. Donmuş politika üç hedefte LLM-Prop’a döndü.

| Bant aralığı, guard (N=60) | MAE (eV) |
|---|---:|
| LLM-Prop | 1.29911 |
| Seçici aday | 0.73925 |
| Sabit hybrid | 0.73486 |

Sabit uzman MAE − seçici aday MAE: -0.00439 eV (betimsel eşleştirilmiş bileşim bootstrap %95 GA: [-0.01685, 0.00532]). Pozitif fark seçici lehine olurdu. Guard, bağımsız son test değildir.

Direct örneği: validation 7, guard 3; kural her iki kümede sınıf başına 10 örnek ister.

Sonradan yapılan ayrı tanı: aynı 120 geliştirme örneğinde, bileşim grupları ayrık beş katlı değerlendirme. Her katın uzman ve risk seçimi yalnız eğitim bölümünde yapıldı. Bu tablo yeni bir kör doğrulama veya politika dondurma değildir.

| Hedef | LLM-Prop | Kat içinde seçilen sabit uzman | Eşit ortalama | Deneme seçicisi |
|---|---:|---:|---:|---:|
| volume | 97.31295 | 91.22009 | 85.75718 | 89.34365 |
| band_gap | 1.20943 | 0.58332 | 0.72410 | 0.58445 |
