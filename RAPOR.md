# MOF-ChemUnity GraphRAG Deneyi — 600 Soruluk Final Raporu

## Araştırma sorusu

MOF-ChemUnity verileri GraphRAG ile sorgulanabilir mi ve GraphRAG farklı soru türlerinde nasıl davranır?

Bu çalışma, makaledeki gerçek Neo4j + LLM-to-Cypher sisteminin doğruluğunu ölçtüğünü iddia etmez. Orijinal Neo4j veritabanı ve çalışan LLM-to-Cypher uygulaması açık olmadığı için birebir KG–GraphRAG karşılaştırması yapılamamıştır.

## Veri ve indeks

- 20.523 kanonik MOF
- 121.712 entity
- 108.151 relationship/text unit
- 20.523 hesaplamalı özellik profili
- 14.277 descriptor profili
- 1.803 su kararlılığı gözlemi
- Yayın gerekçesi, uygulama ve sentez metni bulunan 100 zengin açık demo kaydı

Makaledeki 70.299 deneysel özellik, 15.143 sentez kaydı, 2.509 uygulama ve 3,2 milyon ilişkinin tam çıkarılmış verisi açık pakette bulunmadığından bunlar sisteme eklenmiş gibi gösterilmemiştir.

## Karşılaştırılan sistemler

1. **Structured query control + Qwen:** Dondurulmuş sorgu tanımını gerçek Parquet kaynaklarında çalıştırır, ardından bulunan kanıtı Qwen3-4B'ye verir. Bu bir oracle cevap anahtarı değildir; fakat sorgu türü ve alanı önceden tanımlandığı için iyimser bir yapılandırılmış kontroldür. Neo4j, Cypher veya LLM-to-Cypher değildir.
2. **Hybrid GraphRAG + Qwen:** Microsoft GraphRAG local/global bağlamı kullanır. Kesin alias/CSD eşleşmelerinde ilgili graph mahallesini öne alır. Karma ve metin sorularında text-unit ile MOF-düzeyi vektör adaylarını birleştirir, cevap anahtarından bağımsız kaynak/satır yeniden sıralaması ve MOF graph-komşuluğu genişletmesi uygular. Global sorularda 16 GraphRAG topluluk raporundaki birleştirilebilir istatistikleri deterministik olarak indirger; bu reducer ham kaynak tablolarını veya gold cevapları okumaz.

İki sistem de aynı Qwen3-4B cevap modeli, sıcaklık, JSON şeması ve puanlama kurallarıyla çalıştırılmıştır. Beklenen cevap değerleri iki sisteme de kanıt olarak verilmemiştir.

## 600 soru

| Kategori | Soru |
|---|---:|
| Doğrudan özellik | 152 |
| Çok aşamalı / ilişkisel | 180 |
| Küresel / trend | 180 |
| Anlamsal / serbest metin | 88 |

Kanıt türüne göre 457 soru yapılandırılmış alanlardan, 55 soru alan + yayın metninden, 88 soru yalnız yayın metninden cevaplanır. İlk 150 vaka değiştirilmeden korunmuş, 450 yeni vaka dondurulmuş kaynaklardan deterministik biçimde eklenmiştir. Veri kümesinin tamamen dışından soru sorulmamıştır; kaynağın bilmediği dış bilgi RAG başarısını ölçmez.

## Puanlama

- **Kanonik tam cevap:** Bütün alanlar bilgi bakımından doğruysa soru doğru sayılır.
- **Alan doğruluğu:** İstenen her bilgi alanı ayrıca değerlendirilir.
- **Katı JSON exact:** Ham tip ve yazımın da birebir aynı olmasını isteyen biçim metriğidir; bilgi metriğinden ayrı raporlanır.
- Sayısal alanlarda `1.25`, `"1.25"` ve `"1.25 eV"` içindeki sayı toleranslı karşılaştırılır.
- `m²/g` ve `m2/g` gibi Unicode/birim yazım farkları normalize edilir.
- `max`/`maximum`, `average`/`mean`, DOI önündeki kaynak numarası ve anlamca eşdeğer özellik etiketi gibi temsil farkları kontrollü olarak normalize edilir.
- JSON şema uyumu ve katı JSON exact bilgi doğruluğundan ayrı raporlanır.

Dolayısıyla yalnız veri tipi veya birim yazımı yüzünden doğru sayısal cevap otomatik olarak sıfır almamaktadır.

## Sonuç

| Kanıt türü | Soru | Structured kanonik tam / alan | GraphRAG kanonik tam / alan |
|---|---:|---:|---:|
| Yapılandırılmış alan | 457 | %61,3 / %90,7 | **%68,9 / %89,6** |
| Karma: alan + yayın metni | 55 | %43,6 / %93,1 | **%81,8 / %96,6** |
| Yalnız yayın metni | 88 | %0,0 / %6,4 | **%87,5 / %87,6** |
| Tüm sorular | 600 | %50,7 / %82,7 | **%72,8 / %90,6** |

GraphRAG'in katı JSON exact oranı `%33,5`, JSON şema uyumu `%100` ve DOI doğruluğu `%96,8` oldu. Yapılandırılmış kontrolün katı JSON exact oranı `%34,8`, sayısal doğruluğu `%97,4`; GraphRAG'in sayısal doğruluğu `%81,5` oldu. Böylece biçim/tip farkının bilgi doğruluğuyla aynı şey olmadığı ve sistemlerin güçlü yanlarının farklı olduğu görülebilir. Eşleştirilmiş sonuçta structured-only doğru 68, GraphRAG-only doğru 201 sorudur (iki taraflı exact McNemar `p=1,99×10⁻¹⁶`).

Kategori bazında GraphRAG; doğrudan özellikte `%88,8`, çok aşamalıda `%57,8`, global/trend sorularında `%67,2` ve anlamsal sorularda `%87,5` kanonik tam cevap verdi. Yapılandırılmış kontrol aynı kategorilerde sırasıyla `%54,6`, `%48,9`, `%73,9` ve `%0,0` aldı. Yapılandırılmış kontrol global/trend grubunda daha başarılıdır. Global GraphRAG başarısı, saf bir LLM'in 16 parçayı zihinden toplamasıyla değil, GraphRAG topluluk raporları üzerindeki ilan edilmiş deterministik reducer ile elde edilmiştir. Bu nedenle sonuç “GraphRAG her soru türünde üstündür” veya “üretken model aritmetikte tek başına üstündür” şeklinde yorumlanmamalıdır.

## Soru sayısı trendi

Kategori ve kanıt türü oranları korunarak her ara boyutta 500 tekrarlı dengeli alt örnekleme yapılmıştır:

| Soru sayısı | Structured ortalama | GraphRAG ortalama | Fark |
|---:|---:|---:|---:|
| 30 | %51,5 | %73,5 | 22,0 puan |
| 50 | %50,7 | %73,5 | 22,8 puan |
| 100 | %50,6 | %72,9 | 22,3 puan |
| 150 | %50,7 | %72,8 | 22,1 puan |
| 250 | %50,6 | %72,8 | 22,2 puan |
| 350 | %50,8 | %72,8 | 22,0 puan |
| 500 | %50,7 | %72,8 | 22,2 puan |
| 600 | %50,7 | %72,8 | 22,2 puan |

Bu tablo, 600 soruluk sabit havuzdan yapılan dengeli alt örneklemelerin ortalama eğilimini gösterir; eski 150 soruluk koşunun kronolojik yeniden oynatımı değildir. Örneklem büyüdükçe belirsizlik aralıkları daralırken fark yaklaşık 22 yüzde puanında kalmıştır.

## Bilimsel sonuç

GraphRAG, MOF-ChemUnity'nin açık verileri üzerinde kurulmuş ve 20.523 MOF'a ölçeklenmiştir. Ancak mevcut çalışma orijinal knowledge graph sisteminin doğruluğunu ölçmemektedir. Savunulabilecek sonuç şudur:

> Hybrid GraphRAG, bu açık veri ve soru karışımında güçlü retrieval ile rapor-indirgeme katmanı birlikte kullanıldığında yapılandırılmış kontrolü geçmiştir; fakat bu sonuç makaledeki yayımlanmamış Neo4j/LLM-to-Cypher sisteminin yerine ölçülmüş bir KG skoru değildir.

Gerçek “Neo4j/LLM-to-Cypher karşı GraphRAG” yüzdesi için makaledeki Neo4j snapshot'ı, Cypher şeması, LLM-to-Cypher promptları ve aynı 600 sorunun iki çalışan sistemde yürütülmesi gerekir.

## Doğrulama

- Benchmark: `data/mof_benchmark_600_v1.json`
- Cevapsız soru listesi: `SORULAR_600_SADECE.md`
- İnsan denetimi için cevaplı liste: `SORU_LISTESI_600.md`
- Ayrıntılı sonuç: `results/mof_600_fair_v6_600_comparison.json`
- Okunabilir sonuç: `results/mof_600_fair_v6_600_comparison.md`
- Trend raporu/grafiği: `results/mof_600_fair_v6_600_trend.md` ve `results/mof_600_fair_v6_600_trend.svg`
- Benchmark hash: `45da03e04a643cc255b69ae2a36eedd078c6275f4c076472ddd9ced9ae36e574`
- 512 yapılandırılmış/karma sorgunun kaynak tablolardaki sonucu cevap anahtarıyla 512/512; 180 global sorunun report reducer kanıtı 180/180 eşleşmiştir.
- Tam otomatik test paketi: 30/30 başarılı.
