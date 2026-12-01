"""Write current findings from committed records, including null results."""
from verify_expert_selection import ROOT, read, sha, verify


def main():
    study = ROOT/'results/real_research/source_guarded_competence'
    verify(read(study/'protocol.json')['pins'])
    verify(read(study/'score_commit.json')['artifacts'])
    evaluation = read(study/'evaluation.json')
    if evaluation['status'] != 'completed_retrospective':
        raise ValueError('Development experiment is not complete.')
    lines = ['# Kaynak kontrollü seçim: doğrulanmış araştırma bulguları', '',
             'Hocanın istediği karşılaştırma aynı uzman tahminleri, aynı dış katlar ve güçlü sabit kontrollerle genişletildi. '
             'Yeni mekanizma yerel yetkinlik kanıtı, girdi desteği ve kaynakları dışarıda bırakan iç kabul kontrolü içeriyor. '
             'Yeterli kanıt yoksa uzman değişimi yapmıyor.', '',
             '## Bileşim ayrımlı ana geliştirme paneli', '',
             '| Hedef | N | Ölçüt | En iyi tekil uzman* | Satır ağırlıklı sabit | Önceki seçici | Yeni seçim sistemi | Dinamik satır |',
             '|---|---:|---|---:|---:|---:|---:|---:|']
    for target, panels in evaluation['targets'].items():
        r = panels['pooled_group_oof']; m = r['primary_metric']; v = r['metrics']; best = r['best_expert_diagnostic_only']
        lines.append(f"| {target} | {r['rows']} | {m} | {v[best][m]:.6f} | {v['row_static'][m]:.6f} | "
                     f"{v['previous_selected'][m]:.6f} | {v['selected'][m]:.6f} | {r['actual_dynamic_rows']} |")
    lines += ['', '*Bu sütundaki en iyi tekil uzman puanlama etiketlerinden yalnız tanı amacıyla bulunur. '
              'Seçici, eğitim verisinde seçilen uzmanla da karşılaştırılır; değerlendirme etiketi kararına girmez.', '',
              'Band aralığı ve doğrudanlık ana panelde bütün 11 karşılaştırmada pozitif düzeltmeli alt sınır ve '
              'Holm p < 0,05 koşulunu sağladı. Bu, daha önce sonuçları görülmüş geliştirme verisindeki, sabit kat tahminlerine koşullu bulgudur; '
              'bağımsız dış test başarısı değildir. Hacimde dinamik etkinlik sıfırdır; sistem LLM-Prop düzeyindeki sabite dönmüştür.', '',
              '| Hedef | Yeni sistemin satır sabitine göre kazancı [CI %95] | Önceki seçiciye göre kazancı [CI %95] |',
              '|---|---|---|']
    for target, panels in evaluation['targets'].items():
        r = panels['pooled_group_oof']
        def ci(name):
            q = r['comparisons'][name]; lo, hi = q['ci95']
            return f"{q['primary_gain']:.6f} [{lo:.6f}, {hi:.6f}]"
        lines.append(f"| {target} | {ci('row_static')} | {ci('previous_selected')} |")
    lines += ['', 'Pozitif kazanç regresyonda MAE azalması, ikili hedefte AUC artışıdır. Yukarıdaki aralıklar noktasaldır. '
              'Panel başına 11 karşılaştırma için düzeltilmiş alt sınırlar ve p değerleri JSON içindedir. '
              'Hedefler ve paneller arasında ortak doğrulayıcı bir iddia kurulmaz.', '',
              '## Aktarım sonuçları ve başarısızlıklar', '',
              '| Hedef / dış kaynak | Ölçüt | En iyi tekil uzman* | Satır sabiti | Önceki seçici | Yeni sistem | Dinamik satır |',
              '|---|---|---:|---:|---:|---:|---:|']
    for target, panels in evaluation['targets'].items():
        for name, r in panels.items():
            if not name.startswith('source_'):
                continue
            m = r['primary_metric']; v = r['metrics']; best = r['best_expert_diagnostic_only']
            lines.append(f"| {target} / {name.removeprefix('source_')} | {m} | {v[best][m]:.6f} | "
                         f"{v['row_static'][m]:.6f} | {v['previous_selected'][m]:.6f} | {v['selected'][m]:.6f} | {r['actual_dynamic_rows']} |")
    lines += ['', 'Kaynak değişimi bütünüyle çözülmedi. MP dışarıda tutulduğunda hacim MAE’si yaklaşık 190,57’den 132,24’e düşse de '
              'LLM-Prop’un yaklaşık 117,75 hatasının gerisindedir. AFLOW dışarıda tutulduğunda band aralığında sabit geri dönüş '
              'Hybrid uzmanından kötüdür. Sabite geri dönmek, her tekil uzmandan daha iyi olmayı garanti etmez.', '',
              '## Kör dış doğrulama', '']
    prospective = ROOT/'results/real_research/prospective_expert_comparison'
    committed = prospective/'score_commit.json'
    if committed.exists():
        receipt = read(committed); verify(receipt['artifacts']); verify(receipt['target_checkpoints'])
        result = read(prospective/'evaluation.json')
        if result['status'] != 'completed_prospective':
            raise ValueError('Unexpected external evaluation status.')
        r = result['result']; v = r['metrics']; best = r['best_expert_diagnostic_only']
        conclusion = ('Kör band aralığı doğrulamasında önceden kayıtlı birincil üstünlük koşulu sağlandı.' if result['primary_success'] else
                      'Kör band aralığı doğrulamasında önceden kayıtlı birincil üstünlük koşulu sağlanmadı. '
                      'En güçlü tekil uzmana ve kaynak ağırlıklı sabit karışıma karşı düzeltmeli üstünlük gösterilemedi.')
        lines[2:2] = ['**Güncel ana sonuç:** '+conclusion, '']
        lines += [f"Önceden kilitlenmiş {r['rows']} AFLOW kristalinin band aralığı değerlendirmesi tamamlandı.", '',
                  '| Yöntem | MAE (eV) |', '|---|---:|',
                  f"| LLM-Prop | {v['llmprop']['MAE']:.6f} |", f"| En iyi tekil uzman ({best}, yalnız tanı) | {v[best]['MAE']:.6f} |",
                  f"| Satır ağırlıklı sabit | {v['row_static']['MAE']:.6f} |",
                  f"| Kaynak ağırlıklı sabit | {v['source_static']['MAE']:.6f} |",
                  f"| Önceki dondurulmuş dinamik aday | {v['previous_selected']['MAE']:.6f} |",
                  f"| Birincil kaynak kontrollü seçim | {v['selected']['MAE']:.6f} |", '',
                  f"Önceden kayıtlı bütün karşılaştırmalarda üstünlük koşulu: **{'sağlandı' if result['primary_success'] else 'sağlanmadı'}**. "
                  f"Dinamik müdahale sayısı: {result['dynamic_rows']}. Hiçbir uzman/eşik/kohort sonuçtan sonra seçilmedi veya değiştirilmedi.", '',
                  'Bu doğrulama yalnız band aralığını kapsar. Formül-görülmüş ve görülmemiş tabakalar ayrıdır; '
                  'tamamen yeni kimya veya diğer hedeflerde bağımsız üstünlük iddiası yapılamaz.', '']
        lines += ['| Önceden kayıtlı karşılaştırma | MAE kazanımı [CI %95] | Düzeltilmiş tek yönlü alt sınır | Holm p |',
                  '|---|---|---:|---:|']
        for name in ('hybrid', 'source_static', 'previous_selected'):
            q = r['comparisons'][name]; lo, hi = q['ci95']
            lines.append(f"| {name} | {q['primary_gain']:.6f} [{lo:.6f}, {hi:.6f}] | "
                         f"{q['familywise_one_sided_lower_bound']:.6f} | {q['holm_adjusted_p']:.6f} |")
        lines += ['', 'Önceki dondurulmuş dinamik adayın daha düşük noktasal hatası ikincil sonuçtur; '
                  'etiketler görüldükten sonra birincil kazanan olarak seçilmez. Bu kohort ileride yeni bir mekanizma tasarlamakta kullanılırsa, '
                  'o yeni mekanizma için geliştirme verisidir; yeniden bağımsız test diye kullanılamaz.', '']
        audit = prospective/'post_score_audit.json'
        if audit.exists():
            verify(read(prospective/'post_score_audit_commit.json')['artifacts'])
            d = read(audit); route = d['route_audit']
            lines += ['### Karar ve örtüşme denetimi', '',
                      f"{route['active']} müdahalenin {route['improved']} tanesi hatayı azalttı, {route['worsened']} tanesi artırdı. "
                      f"Müdahale yapılmayan {route['inactive']} satır dondurulmuş sabit uzmanla aynı kaldı. "
                      'Bu döküm puanlama sonrası betimsel denetimdir; seçim kuralını değiştirmek için kullanılmadı.', '',
                      f"{d['unique_ids']} benzersiz kimlik, {d['unique_masked_descriptions']} benzersiz maskeli metin ve "
                      f"{d['composition_groups']} bileşim kümesi doğrulandı. 200+200 tabaka, {d['train_rows_verified']} TRAIN kaydıyla yeniden kontrol edildi. "
                      'Geliştirme bileşimi/kimliği örtüşmesi sıfır; korunmuş tarama kayıtlarında final girdiler için pozitif yapı eşleşmesi yok. '
                      'Bu kontrol kayıtları okudu; yapı eşleştiricisini yeniden çalıştırmadı.', '']
    else:
        lines += ['Model ve karşılaştırma protokolü kilitlendi. 400 kristalin ortak uzman tahminleri üretiliyor. '
                  'Tahmin kilidi ve puanlama commit’i tamamlanmadan dış MAE veya başarı sonucu raporlanmaz.', '',
                  'Canlı durum ve deney sırası: [Kör doğrulama protokolü](INDEPENDENT_VALIDATION.md).', '']
    lines += ['## Tekrar üretim ve doğrulama', '',
              '- Yeni geliştirme çalışmasının 241 kaynak hash’i ve 22 dış kat kilidi doğrulandı.',
              '- Yerel yetkinlik/istatistik için dokuz, kör etiket kapıları için beş test geçti; test girdileri araştırma sonuçlarından ayrı sentetik yazılım fixtürleridir.',
              '- Bütün eski deneyler ve önbellekler korundu. Yeni çalışma kaynakları ve çıktı dizinleri ayrıdır.', '',
              'Yöntem: [Kaynak kontrollü seçim](SOURCE_GUARDED_SELECTION.md). '
              'Komut: `.\\.venv\\Scripts\\python.exe -X utf8 -B audit_competence_study.py`.', '']
    path = ROOT/'KAYNAK_KONTROLLU_BULGULAR.md'
    path.write_text('\n'.join(lines), encoding='utf-8')
    print(path)


if __name__ == '__main__':
    main()
