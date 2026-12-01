# 150 Soruluk Karşılaştırma — Yöntem Notu

## Neyi düzelttik?

Bu çalışma 150 soruluk, kaynaktan otomatik cevap anahtarlı ve dondurulmuş bir test seti kullanır. Eski oracle ve 30-soru deneyleri bu teslimin karşılaştırması değildir. Test sorularına bakılarak prompt ayarı yapılmamalıdır.

## Veri kapsamı

- 20.523 kanonik CSD/MOF kaydı
- 20.523 hesaplamalı özellik profili
- 14.277 geometrik/RAC tanımlayıcı profili
- 30.636 alias–CSD eşleştirmesi
- 1.803 su kararlılığı gözlemi
- Deneysel özellik, uygulama, gerekçe ve sentez metni içeren 100 zengin açık demo kaydı

Metinsel/anlamsal soruların yalnız 100 zengin kayıttan gelmesinin nedeni, makaledeki tüm yayınların çıkarılmış tam metin ve deneysel özellik tablolarının açık veri paketinde bulunmamasıdır. Diğer kategoriler 20.523 MOF’luk geniş veri üzerinde hazırlanmıştır.

## Soru dağılımı

| Kategori | Soru | Oran |
|---|---:|---:|
| Doğrudan özellik / nokta arama | 38 | %25,3 |
| Çok aşamalı / ilişkisel arama | 45 | %30,0 |
| Küresel / topluluk / trend | 45 | %30,0 |
| Bulanık / anlamsal / serbest metin | 22 | %14,7 |
| **Toplam** | **150** | **%100** |

Her soru; beklenen alanları, CSD kodunu, kaynak DOI’yi, kanıt metnini, yapılandırılmış sorgu planını ve GraphRAG local/global yöntemini birlikte taşır. Cevap anahtarı GraphRAG veya karşılaştırılan sistemin çıktısından değil, dondurulmuş kaynak tablolardan yeniden hesaplanır.

## Adil karşılaştırma protokolü

İki ayrı sonuç raporlanmalıdır:

1. **Bilgi getirme başarısı:** Her sistem doğru MOF’u ve gerekli kanıt alanlarını bulabildi mi?
2. **Nihai cevap başarısı:** Her sistemin bulduğu kanıt aynı LLM’e, aynı prompta, aynı sıcaklık değerine ve aynı çıktı şemasına verilmelidir.

Ölçümler:

- Retrieval Recall@k
- Alan bazlı precision, recall ve F1
- Sayısal değer doğruluğu
- Liste/küme exact match
- Kaynak DOI doğruluğu
- JSON/çıktı biçimi uyumu — bilgi doğruluğundan ayrı
- Kategori bazında başarı ve toplam makro ortalama

Yapılandırılmış kontrol, her sorudaki dondurulmuş sorgu tanımını gerçek kaynak tablolarında çalıştırır. Beklenen cevap değerleri kanıt olarak verilmez. GraphRAG tarafı da aynı cevap anahtarını görmez. Her iki kanıt aynı Qwen3-4B modelinden geçirilir.

Sorular kanıt erişimine göre ayrıca ayrılır:

- 113 yapılandırılmış alan sorusu,
- 15 yapılandırılmış alan + yayın metni gerektiren karma soru,
- 22 yalnız yayın metninden çözülebilen anlamsal soru.

GraphRAG karma ve metin sorularında text-unit vektör araması, cevap anahtarından bağımsız aday yeniden sıralaması ve graph-komşuluk genişletmesi kullanır. Böylece karşılaştırma yalnız Neo4j tablosunun güçlü olduğu exact-lookup sorularından oluşmaz.

Global sorularda LLM'den 16 partition'ın sayılarını zihinden toplaması beklenmez. İndeksleme sırasında genel amaçlı sayım, min/max/sum, kategorik sayım, grup özeti ve korelasyon için yeterli istatistikler topluluk raporlarına yazılır. Sorgu zamanındaki reducer yalnız bu GraphRAG raporlarını birleştirir; normalize kaynak tablolarını ve benchmark cevap anahtarını okumaz. Bu bileşen “saf üretken GraphRAG” değil, ilan edilmiş hybrid GraphRAG report-reduction katmanıdır.

Puanlama iki ayrı tam-cevap metriği verir:

- **Kanonik tam cevap:** sayısal string/birim, Unicode, ilan edilmiş eşanlamlılar ve DOI kaynak numarası gibi temsil farklarını bilgi doğruysa kabul eder.
- **Katı JSON exact:** ham JSON tipi ve yazımı da birebir ister; biçim duyarlılığını gösterir.

JSON şema uyumu da ayrıca raporlanır. Böylece doğru bilgi sırf `"1.25 eV"` biçiminde geldi diye ana bilgi metriğinde sıfır olmaz.

## Bilimsel sınır

Makaledeki tam Neo4j grafı ve LLM-to-Cypher soru-cevap uygulaması açık olarak yayımlanmadığı için yerel yapılandırılmış kontrol, makaledeki sistemin birebir kopyası değildir. Burada sınanan araştırma sorusu şudur:

> Aynı MOF kanıtları üzerinde iyimser yapılandırılmış sorgu kontrolü ile hybrid Microsoft GraphRAG farklı soru türlerinde nasıl davranmaktadır?

Bu nedenle yeni 150 soru çalıştırılmadan “GraphRAG daha başarısız” veya “GraphRAG daha başarılı” sonucu verilmemelidir.

## Dosyalar

- `data/mof_benchmark_150_v4.json`: makineler için dondurulmuş test seti ve cevap anahtarı
- `SORULAR_150_SADECE.md`: sistemlere verilecek 150 soru; cevap anahtarı içermez
- `SORU_LISTESI_150.md`: insan denetimi için sorular ve cevap anahtarı
- `benchmark_mof_150.py`: soruları kaynaklardan yeniden üretir ve doğrular
- `test_benchmark_mof_150.py`: veri, dağılım ve cevap anahtarı bütünlüğünü test eder

## Çalıştırma

```cmd
.venv_graphrag\Scripts\python.exe benchmark_mof_150.py validate
.venv_graphrag\Scripts\python.exe -m pytest -q test_benchmark_mof_150.py
.venv_graphrag\Scripts\python.exe compare_mof_150_fair.py evaluate --system both --run-name fair_v5_final
```

Beklenen doğrulama: 150 soru ve `38 + 45 + 45 + 22` kategori dağılımı.
