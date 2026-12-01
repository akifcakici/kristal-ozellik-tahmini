"""Generate the repository findings document only from completed locked JSON."""
from pathlib import Path
import json

from verify_expert_selection import ROOT, read, sha, verify


def main():
    studies = {name: ROOT/'results/real_research'/name for name in
               ('dynamic_expert_selection', 'dynamic_expert_controls', 'expert_selection_models')}
    for name in ('dynamic_expert_selection', 'dynamic_expert_controls'):
        d = studies[name]
        verify(read(d/'protocol.json')['pins'])
        verify(read(d/'score_commit.json')['artifacts'])
    model_directory = studies['expert_selection_models']
    verify(read(model_directory/'protocol.json')['pins'])
    model_lock = read(model_directory/'model_lock.json')
    verify(model_lock['artifacts'])
    a = read(studies['dynamic_expert_selection']/'evaluation.json')
    c = read(studies['dynamic_expert_controls']/'evaluation.json')
    if any(r['status'] != 'completed_retrospective' or r['prospective_targets_accessed'] is not False for r in (a, c)):
        raise ValueError('Only completed retrospective records can be reported.')
    labels = {'llmprop': 'LLM-Prop', 'vector': 'Vector', 'hybrid': 'Hybrid',
              'graph': 'Element-Motif Graph', 'hyde': 'HyDE', 'structured': 'Structured'}
    lines = ['# Araştırma durumu — 23 Kasım 2026', '',
             'Hocanın sorusu: Dinamik uzman seçimi gerçekten her tekil uzmana ve sabit karışıma göre avantaj sağlıyor mu?', '',
             'Gerçek, önceden üretilmiş maskeli metin uzman tahminleriyle iki ayrı kilitli geliştirme deneyi tamamlandı. '
             'Hacim ve band aralığında bileşim ayrımlı ana panel olumlu; kaynaklar arasında aktarım sonuçları bu kazanımın '
             'genellenebilir olduğunu henüz desteklemiyor. Doğrudanlıkta dinamik sistem güçlü sabit karışımı geçmedi.', '',
             'Bu sonuçların tamamı retrospektiftir. Yeni kör 400 kristalin etiketleri açılmadı; bağımsız test sonucu yoktur.', '',
             '## Ana panel: her bileşim dış değerlendirmede bir kez', '',
             '| Hedef | N | Ölçüt | LLM-Prop | En iyi tekil uzman* | Satır ağırlıklı sabit karışım | İç katlarda seçilen sistem |',
             '|---|---:|---|---:|---|---:|---:|']
    for target, panels in a['targets'].items():
        r = panels['pooled_group_oof']; control = c['targets'][target]['pooled_group_oof']
        metric = r['primary_metric']; best = r['best_expert_on_heldout_labels_diagnostic_only']; m = r['metrics']
        lines.append(f"| {target} | {r['rows']} | {metric} | {m['llmprop'][metric]:.6f} | "
                     f"{labels[best]}: {m[best][metric]:.6f} | {control['metrics']['row_trained_static'][metric]:.6f} | "
                     f"{m['selected'][metric]:.6f} |")
    lines += ['', '*En iyi tekil uzman burada etiketlerden yalnız tanı amacıyla bulunur. Eğitimde seçilmiş uzman da ana JSON içinde ayrı karşılaştırmadır.', '',
              'Bu tablo geçmişteki farklı kohort veya kalibrasyonlu hacim tablolarıyla aynı deney değildir. '
              'Burada geliştirme/guard ve tarihsel dış kaynak kayıtlarının birleşimi, ham uzman tahminleriyle ele alınmıştır.', '',
              '## Dinamik katkının kontrolü', '',
              'Seçicinin eğitim satırlarında ürettiği ağırlıklar ortalanıp her dış değerlendirme kristaline aynı sabit vektör uygulanarak '
              'sorguya bağlı ağırlık değişiminin katkısı ayrıca incelendi. Bu ek analiz, ana sonuçlar görüldükten sonra tasarlanmış retrospektif kontroldür.', '',
              '| Hedef | Dinamik sistem | Sabit ortalama seçici ağırlığı | Satır ağırlıklı sabite göre kazanç [CI %95] | Sabit ortalama ağırlığa göre kazanç [CI %95] |',
              '|---|---:|---:|---|---|']
    for target, panels in c['targets'].items():
        r = panels['pooled_group_oof']; metric = r['primary_metric']
        def interval(name):
            q = r['comparisons'][name]; lo, hi = q['ci95']
            return f"{q['primary_gain']:.6f} [{lo:.6f}, {hi:.6f}]"
        lines.append(f"| {target} | {r['metrics']['selected'][metric]:.6f} | "
                     f"{r['metrics']['constant_training_gate'][metric]:.6f} | {interval('row_trained_static')} | {interval('constant_training_gate')} |")
    lines += ['', 'Kazanç regresyonda sabit MAE − sistem MAE, ikili hedefte sistem AUC − sabit AUC olarak tanımlıdır. '
              'Pozitif değer sistem lehinedir. Bu aralıklar noktasal bileşim-bootstrap aralıklarıdır; düzeltmeli test ve alt sınırlar JSON kayıtlarında bulunur.', '',
              'Hacimde ana dış katların tamamı ağaçlarla yumuşak ağırlıklandırmayı seçti; ağaçlarla sert seçim aynı panelde LLM-Prop ile aynı hatayı verdi. '
              'Dolayısıyla hacim sonucu sert uzman seçiminin başarısı olarak yazılmamalıdır. Band aralığında doğrusal hata tahminiyle sert/yumuşak '
              'seçim iç katlarda seçildi. Doğrudanlıkta bir dış katta sabit karışıma geri dönüldü.', '',
              '## Kaynak değişimindeki olumsuz sonuçlar', '',
              '| Hedef / dışarıda tutulan kaynak | Ölçüt | En iyi tekil uzman* | Satır ağırlıklı sabit | Seçilen sistem |',
              '|---|---|---:|---:|---:|']
    for target, panels in a['targets'].items():
        for panel, r in panels.items():
            if not panel.startswith('source_'):
                continue
            metric = r['primary_metric']; best = r['best_expert_on_heldout_labels_diagnostic_only']
            control = c['targets'][target][panel]
            lines.append(f"| {target} / {panel.removeprefix('source_')} | {metric} | {r['metrics'][best][metric]:.6f} | "
                         f"{control['metrics']['row_trained_static'][metric]:.6f} | {r['metrics']['selected'][metric]:.6f} |")
    lines += ['', 'Özellikle MP kaynağı bütünüyle dışarıda tutulduğunda hacimde büyük kötüleşme var. AFLOW dışarıda tutulduğunda '
              'band aralığı seçicisi Hybrid uzmanının gerisinde kalıyor. Ana paneldeki olumlu sonuçlara dayanarak bu başarısızlıklar gizlenemez. '
              'Kaynak aktarımının etkin örnek sayısı ve eğitim dağılımı da değişmektedir; paneller birleştirilmez.', '',
              '## Doğrulama ve yeniden üretim', '',
              '- Ana çalışma: 212 kaynak hash’i, 22 dış kat tahmin kilidi; 10 değerlendirme paneli.',
              '- Altı birim testi: etiket/kaynak/kimliğin çıkarıma girmesinin reddi, bileşim ayrımı, geri dönüş, ağırlıkların geçerliliği ve AUC bağlarının hesaplanması.',
              '- Ek kontrol: ayrı protokol, aynı dış katlar ve ayrı tahmin/puanlama kilitleri.',
              '- Üç hedefin araştırma modeli, aynı iç seçim kuralıyla geliştirme verisinde eğitilip kilitlendi.',
              '- İndirme, yeni LLM veya embedding çıkarımı yapılmadı; tarihsel modeller/sonuçlar yeniden yazılmadı.', '',
              '| Hedef | Kilitlenmiş aday yöntemi |', '|---|---|']
    for target, method in model_lock['selected_methods'].items():
        lines.append(f'| {target} | {method} |')
    lines += ['', 'Model kilidi bağımsız başarı kanıtı değildir. Modeller araştırma adayları olarak saklanır; kaynak aktarımı sorunları sürmektedir.', '',
              '## Sonraki bilimsel adım', '',
              'Kaynak değişimini hesaba katan bir kabul/geri dönüş mekanizması geliştirme verisinde araştırılmalı. '
              'Yeni mekanizma mevcut kör kümeye uygulanacaksa, tüm tekil uzmanlar ve güçlü sabit kontrollerle birlikte karşılaştırma protokolü '
              'etiketler açılmadan önce ayrıca kaydedilmeli. Önce girdi/model kilidi, ardından bütün tahminler ve SHA-256 kilidi, en son etiket açma ve puanlama uygulanmalıdır.', '',
              'Kaynak aktarımındaki bu sınırlar çözülmeden çalışmayı genel üstünlük iddiasıyla makaleye dönüştürmek için erken. '
              'Mevcut bulgu daha dardır: aynı kaynakları paylaşan, bileşim ayrımlı geliştirme panelinde dinamik ağırlıklandırma iki regresyon hedefinde fayda gösterdi; '
              'bağımsız ve kaynaklar arası genelleme henüz gösterilmedi.', '',
              'Yöntem ve komutlar: [Dinamik uzman seçimi](DYNAMIC_EXPERT_SELECTION.md).', '']
    document = ROOT/'ARASTIRMA_DURUMU.md'
    document.write_text('\n'.join(lines), encoding='utf-8')
    receipt = ROOT/'results/project_maintenance/findings_receipt.json'
    source_files = [studies[n]/'score_commit.json' for n in ('dynamic_expert_selection', 'dynamic_expert_controls')]
    source_files += [model_directory/'model_lock.json', Path(__file__).resolve(), document]
    receipt.write_text(json.dumps({'source_artifacts': {str(p): sha(p) for p in source_files},
                                   'claim_scope': 'Retrospective only'}, indent=2), encoding='utf-8')
    print(document)


if __name__ == '__main__':
    main()
