# 600 Soruluk MOF Karşılaştırması — Yöntem Notu

## Amaç

Bu çalışma, soru sayısı arttıkça hybrid GraphRAG ile yapılandırılmış sorgu kontrolü arasındaki doğruluk farkının kararlı kalıp kalmadığını ölçer. Yapılandırılmış kontrol gerçek Neo4j, Cypher veya LLM-to-Cypher uygulaması değildir; kaynak Parquet tablolarında dondurulmuş sorgu planlarını çalıştıran iyimser bir kontroldür.

## Dondurulmuş test kümesi

600 soruluk `v1` kümesi, önceki 150 vakayı aynen korur ve 450 yeni vakayı kaynak tablolardan deterministik biçimde üretir. Dağılım şöyledir:

| Kategori | Soru | Oran |
|---|---:|---:|
| Doğrudan özellik / nokta arama | 152 | %25,3 |
| Çok aşamalı / ilişkisel arama | 180 | %30,0 |
| Küresel / topluluk / trend | 180 | %30,0 |
| Bulanık / anlamsal / serbest metin | 88 | %14,7 |
| **Toplam** | **600** | **%100** |

Kanıt erişimine göre 457 yapılandırılmış, 55 karma ve 88 yalnız-yayın-metni sorusu vardır. Metin soruları, tam yayın çıkarımları yalnız açık demo kayıtlarında bulunduğu için 100 zengin kayıttan seçilir; diğer kategoriler 20.523 MOF'luk geniş kaynakta hazırlanır.

## Adil karşılaştırma

- İki sistem aynı Qwen3-4B cevap modelini, promptu, sıcaklığı ve JSON şemasını kullanır.
- Cevap anahtarındaki değerler iki sisteme de kanıt olarak verilmez.
- Yapılandırılmış kontrol, her vakadaki sorgu planını kaynak tablolarda çalıştırır.
- GraphRAG; local entity-linked bağlam, metin/vector adayları, graph-komşuluğu ve global topluluk raporlarını kullanır.
- Global reducer yalnız GraphRAG topluluk raporlarını birleştirir; ham kaynak tablolarını veya cevap anahtarını okumaz.
- Kanonik bilgi doğruluğu ile katı JSON biçim doğruluğu ayrı raporlanır.

## Bütünlük kontrolleri

- Toplam 600 benzersiz soru ve ilan edilmiş kategori/kanıt dağılımı doğrulanır.
- İlk 150 vakanın değişmediği test edilir.
- 512 yapılandırılmış/karma sorgu planının kaynak sonucu cevap anahtarıyla karşılaştırılır.
- 180 global sorunun topluluk raporu reducer çıktısı cevap anahtarıyla karşılaştırılır.
- Yeni anlamsal vakaların kayıt seçimi ve kaynak kimlikleri denetlenir.

Benchmark vaka hash'i:

`45da03e04a643cc255b69ae2a36eedd078c6275f4c076472ddd9ced9ae36e574`

## Trend yöntemi

30, 50, 100, 150, 250, 350 ve 500 soruluk ara noktalarda kategori ile kanıt türü oranları korunarak 500 tekrarlı dengeli alt örnekleme yapılır. 600 noktası tam veri kümesidir. Bu yöntem, tek bir rastgele soru sırasının yarattığı oynaklığı azaltır ve örneklem büyüdükçe belirsizliğin nasıl daraldığını gösterir.

## Çalıştırma

```cmd
.venv\Scripts\python.exe benchmark_mof_600.py validate
.venv\Scripts\python.exe compare_mof_150_fair.py evaluate --system both --run-name fair_v6_600 --benchmark data\mof_benchmark_600_v1.json
.venv\Scripts\python.exe analyze_mof_trend.py --comparison results\mof_600_fair_v6_600_comparison.json --output-prefix mof_600_fair_v6_600_trend
```

Canlı karşılaştırmayı sıfırdan yürütmek için ikinci komutta `evaluate` yerine `run` kullanılır. `evaluate`, daha önce tamamlanmış checkpoint kayıtlarını yeniden puanlar.

## Bilimsel sınır

Bu sonuçlar, makaledeki yayımlanmamış Neo4j/LLM-to-Cypher sisteminin skoru değildir. Savunulabilir sonuç, bu açık veri ve bu soru karışımında hybrid GraphRAG'in yapılandırılmış sorgu kontrolüne göre davranışıdır. Gerçek KG–GraphRAG karşılaştırması için aynı çalışan Neo4j şeması, LLM-to-Cypher bileşeni ve aynı 600 soruluk test gerekir.
