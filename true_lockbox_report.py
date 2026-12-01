"""Render completed true-lockbox evaluations; never run models or statistics.

The caller must freeze protocol, models and every prediction before scoring.
This module accepts the resulting JSON data and writes human-readable reports.
It never opens a label source and never edits a frozen historical report.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent
OLD_ADVISOR = ROOT / 'results/real_research/final_advisor/FRIDAY_ADVISOR_REPORT.md'
ROOT_REPORT = ROOT / 'FRIDAY_ADVISOR_REPORT.md'
COHORTS = ('standard', 'composition_ood', 'structural_stress')
METHODS = ('LLM_Prop', 'V3', 'llmprop_physics_control', 'V4')
CONTRASTS = ('V4_vs_LLM_Prop', 'V4_vs_V3',
             'llmprop_physics_control_vs_LLM_Prop', 'V4_vs_llmprop_physics_control')
LABELS = {'standard': 'Standard', 'composition_ood': 'Composition-OOD',
          'structural_stress': 'Structural stress', 'LLM_Prop': 'LLM-Prop',
          'V3': 'V3', 'V4': 'V4', 'llmprop_physics_control': 'No-RAG fizik kontrolü'}


def _num(value, digits=4):
    try:
        value = float(value)
    except (ValueError, TypeError):
        return '—'
    return f'{value:.{digits}f}' if math.isfinite(value) else '—'


def _p(value):
    try:
        value = float(value)
    except (ValueError, TypeError):
        return '—'
    return f'{value:.3g}' if math.isfinite(value) else '—'


def _ci(value, digits=2):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        return '—'
    return '[' + ', '.join(_num(item, digits) for item in value) + ']'


def _md(headers, rows):
    def safe(value):
        return str(value).replace('|', '\\|').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(map(safe, headers)) + ' |',
                      '| ' + ' | '.join('---' for _ in headers) + ' |',
                      *['| ' + ' | '.join(map(safe, row)) + ' |' for row in rows]])


def _tex(value):
    escape = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$',
              '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}',
              '~': r'\textasciitilde{}', '^': r'\textasciicircum{}',
              '—': r'\textemdash{}'}
    return ''.join(escape.get(character, character) for character in str(value))


def _latex(headers, rows, caption, label):
    return '\n'.join([
        r'% Requires \usepackage{graphicx}; use a font supporting UTF-8 Turkish.',
        r'\begin{table}[htbp]', r'\centering', r'\scriptsize',
        r'\resizebox{\linewidth}{!}{%',
        r'\begin{tabular}{' + 'l' * len(headers) + '}', r'\hline',
        ' & '.join(map(_tex, headers)) + r' \\', r'\hline',
        *[' & '.join(map(_tex, row)) + r' \\' for row in rows],
        r'\hline', r'\end{tabular}}', r'\caption{' + _tex(caption) + '}',
        r'\label{' + label + '}', r'\end{table}', ''])


def _safe(value):
    if isinstance(value, dict):
        return {key: ('[redacted]' if re.search(r'api.?key|password|secret|token', str(key), re.I)
                      else _safe(item)) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    return str(value) if isinstance(value, Path) else value


def _sha(content):
    return hashlib.sha256(content).hexdigest()


def _write(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    # Byte writes preserve existing CRLF text outside the replaced section and
    # keep the recorded root_after_sha256 equal to the actual saved bytes.
    temporary.write_bytes(content.encode('utf-8'))
    temporary.replace(path)


def _validate(report):
    """Reject empty/incomplete runs before touching any existing report."""
    status = str(report.get('lockbox', {}).get('status', '')).lower()
    if status not in {'complete', 'completed', 'evaluated', 'scored'}:
        raise ValueError('True lockbox is not scored and complete; existing advisor report stays unchanged.')
    if not report.get('provenance', {}).get('prediction_lock_sha256'):
        raise ValueError('Missing frozen prediction provenance; do not render a completed lockbox report.')
    if report.get('holm_family_size') != 24:
        raise ValueError('Expected the declared 24-test true-lockbox family.')
    cohorts = report.get('cohorts', {})
    if set(cohorts) != set(COHORTS):
        raise ValueError('True lockbox requires all three prespecified cohorts.')
    for name in COHORTS:
        cohort = cohorts[name]
        if cohort.get('rows') != 100:
            raise ValueError('Do not claim a balanced 300-crystal lockbox without all 100 rows per cohort.')
        values = cohort.get('properties', {}).get('volume', {})
        for method in METHODS:
            for metric in ('MAE', 'RMSE', 'R2', 'MedAE'):
                value = values.get(method, {}).get(metric)
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f'Incomplete true-lockbox metrics: {name}/{method}/{metric}.')
        stats = cohort.get('statistics', {})
        for contrast in CONTRASTS:
            paired = stats.get(contrast, {})
            if (paired.get('status') != 'complete' or paired.get('n') != 100 or
                    paired.get('bootstrap_replicates', 0) < 2000 or paired.get('clusters', 0) < 2):
                raise ValueError(f'Incomplete true-lockbox paired statistics: {name}/{contrast}.')
            for test in ('wilcoxon_p_holm', 'paired_t_p_holm'):
                value = paired.get('primary_cluster_paired_tests', {}).get(test)
                if value is not None and (not isinstance(value, (int, float)) or
                                          not math.isfinite(value) or not 0 <= value <= 1):
                    raise ValueError('Invalid corrected p-value in true-lockbox statistics.')
    return cohorts


def _metric_ci(cohort, method, metric):
    for contrast in CONTRASTS:
        left, right = contrast.split('_vs_', 1)
        paired = cohort['statistics'][contrast]
        if left == method:
            value = paired.get('metric_ci95', {}).get(metric)
        elif right == method:
            value = paired.get('baseline_metric_ci95', {}).get(metric)
        else:
            continue
        if value is not None:
            return value
    return None


def _verdict(paired):
    interval = paired.get('improvement_ci95', {}).get('MAE')
    tests = paired.get('primary_cluster_paired_tests', {})
    p, t = tests.get('wilcoxon_p_holm'), tests.get('paired_t_p_holm')
    if interval is None or p is None or t is None:
        return 'CI/test eksik veya tanımsız; ek üstünlük sonucu kurulamaz.'
    if interval[0] > 0 and p < .05 and t < .05:
        return ('V4 lehine ek MAE azalması destekleniyor (pozitif fark CI95; iki düzeltilmiş test p<0.05). '
                'Bu, belirli bir RAG kanalının tek başına nedensel kanıtı değildir.')
    if interval[1] < 0 and p < .05 and t < .05:
        return ('No-RAG fizik kontrolü lehine fark destekleniyor; bu kümede V4 ek katkısı iddiası '
                'desteklenmiyor. Olumsuz sonuç aynen korunmalıdır.')
    return ('V4’ün No-RAG kontrolüne ek üstünlüğü CI95 ve iki düzeltilmiş test birlikte '
            'değerlendirildiğinde gösterilemedi. Bu, modellerin eşdeğer olduğunun kanıtı değildir.')


def render_true_lockbox(report: dict, output: Path,
                        old_advisor: Path = OLD_ADVISOR,
                        root_report: Path | None = ROOT_REPORT):
    """Render only complete, frozen scoring results and update root Section 5.

    ``old_advisor`` is always read-only. Root report update is optional and
    preserves all text outside Section 5; its previous bytes are backed up in
    ``output``. No eligible data or incomplete scoring raises before writes.
    No model, statistical routine or source-label file is ever accessed here.
    """
    cohorts = _validate(report)
    output, old_advisor = Path(output).resolve(), Path(old_advisor).resolve()
    root_report = Path(root_report).resolve() if root_report is not None else None
    if root_report is not None and root_report == old_advisor:
        raise ValueError('The frozen historical advisor report must never be overwritten.')
    metric_rows, ci_rows, ablation_rows, test_rows = [], [], [], []
    for name in COHORTS:
        cohort = cohorts[name]
        values = cohort['properties']['volume']
        base = values['LLM_Prop']['MAE']
        for method in METHODS:
            metrics = values[method]
            metric_rows.append([LABELS[name], 100, LABELS[method], _num(metrics['MAE']),
                                _num(metrics['RMSE']), _num(metrics['R2']), _num(metrics['MedAE'])])
            gain = 100 * (base - metrics['MAE']) / base if base > 0 else None
            ablation_rows.append([LABELS[name], LABELS[method], _num(metrics['MAE']), _num(gain, 2)])
            for metric in ('MAE', 'RMSE', 'R2', 'MedAE'):
                ci_rows.append([LABELS[name], LABELS[method], metric, _num(metrics[metric]),
                                _ci(_metric_ci(cohort, method, metric), 4)])
        for contrast in CONTRASTS:
            left, right = contrast.split('_vs_', 1)
            paired = cohort['statistics'][contrast]
            tests = paired['primary_cluster_paired_tests']
            test_rows.append([LABELS[name], LABELS[left] + ' vs ' + LABELS[right],
                              _num(paired.get('gain_percent'), 2), _ci(paired.get('gain_percent_ci95')),
                              _ci(paired.get('improvement_ci95', {}).get('MAE')),
                              _p(tests.get('wilcoxon_p_holm')), _p(tests.get('paired_t_p_holm')),
                              paired['clusters']])
    mh = ['Küme', 'N', 'Model', 'MAE (Å³)', 'RMSE (Å³)', 'R²', 'MedAE (Å³)']
    ch = ['Küme', 'Model', 'Metrik', 'Nokta tahmini', 'CI95']
    ah = ['Küme', 'Model / ablation', 'Hacim MAE (Å³)', 'LLM-Prop’a göre kazanım %']
    th = ['Küme', 'Karşılaştırma', 'Kazanım %', 'Kazanım CI95 (%)',
          'MAE azalışı CI95 (Å³)', 'Wilcoxon p (Holm)', 'Eşleştirilmiş t p (Holm)', 'Bileşim grubu']
    created = report.get('created_utc', datetime.now(timezone.utc).isoformat())
    lines = ['# Yeni 300-Kristallik Donmuş Lockbox — Son Doğrulama Raporu', '',
             f'Rapor kaydı (UTC): {created}', '',
             '## Kapsam ve deney statüsü', '',
             '**Toplam 300 yeni kristal: 100 Standard, 100 Composition-OOD ve 100 Structural-stress.** '
             'Bu tablo önceki 2.000 kristalin yeniden puanlanması değildir. Donmuş LLM-Prop, '
             'V3, V4 ve No-RAG fizik kontrolü yeni kayıtlı örneklemde karşılaştırılır. Modellerin '
             've yönlendirme parametrelerinin kilitleri korunur; son değerlendirmeye göre '
             'yeniden ayar yapılmaz.', '',
             'Bağımsızlık, yerel deney kayıtlarına ve aşağıdaki envanter/maruziyet denetimine '
             'göredir. Önceki 154.377 kimliklik MP envanterinin ve önceki deney/proxy tarama '
             'havuzlarının dışlanması bu denetimde ayrıca gösterilmelidir. Kaynakların '
             'indirilmesi, filtreler, örneklem kimlikleri ve tahmin kilidi hedefler son '
             'puanlamaya açılmadan kayda alınır. Aynı eski havuzdan seçilmiş ayrık bir alt küme '
             'gerçek yeni lockbox olarak sunulamaz.', '',
             '## Hacim metrikleri', '', _md(mh, metric_rows), '',
             'Düşük MAE/RMSE/MedAE ve yüksek R² daha iyidir. Her model her alt kümenin aynı '
             '100 satırında değerlendirilir. Üç kümenin RMSE/R² değerleri tek bir birleşik '
             '300-satırlık metrikmiş gibi ortalanmaz.', '',
             '## No-RAG fizik kontrolü ve ablation', '', _md(ah, ablation_rows), '',
             'No-RAG kontrolü yalnızca LLM-Prop tahmini ile girdiden elde edilen atom/bileşim, '
             'yarıçap ve simetri bilgisini kullanır; komşu etiketleri, komşu skorları, HyDE '
             've Qwen kararları kontrol girdisi değildir. Donmuş modellerin katsayı/eşik '
             'seçimi validation/guard üzerindedir; V4 mimarisi önceki 2.000 kristalin '
             'sonuçları görüldükten sonra geliştirilmiştir. Bu yeni 300 kristal o süreçte '
             'kullanılmamıştır. Model/gate ailesi farklılıkları nedeniyle '
             'kontrolü aşmak tek başına yalnızca RAG’ın nedensel katkısını izole etmez.', '',
             '## Eşleştirilmiş farklar ve anlamlılık', '', _md(th, test_rows), '',
             '**Holm ailesi: 24 test = 3 küme × 4 karşılaştırma × 2 birincil test.** '
             'Pozitif kazanım/MAE azalışı tablodaki ilk model lehinedir. Bootstrap '
             'indirgenmiş bileşim gruplarını birlikte örnekler; her karşılaştırmada en az '
             '2.000 tekrar kullanılır. CI95 aralıkları noktasal yüzdebirlik bootstrap '
             'aralıklarıdır; çoklu karşılaştırma için eşzamanlı düzeltilmiş aralıklar değildir.', '',
             'Wilcoxon ve eşleştirilmiş t testi, bileşim gruplarının ortalama mutlak hata '
             'farkını sınar. Bu p-değerleri RMSE/R²/MedAE veya AUC için ayrı testler değildir. '
             'Wilcoxon bağımsız ve simetrik grup-farkı varsayımı taşır. Anlamsız p-değeri '
             'eşdeğerlik kanıtı olarak yorumlanmaz.', '',
             '### Kontrol hipotezinin sonucu', '']
    for name in COHORTS:
        lines.append(f'- **{LABELS[name]}:** {_verdict(cohorts[name]["statistics"]["V4_vs_llmprop_physics_control"])}')
    lines += ['', '## Bütün hacim metriklerinin güven aralıkları', '', _md(ch, ci_rows), '',
              '## Bağımsızlık, sızıntı denetimi ve kalan sınırlamalar', '',
              '- Önceki 2.000-kristallik V4 sonuçları keşifsel kalır; yeni doğrulama eski '
              'deneyin görülmemiş olduğu şeklinde geriye dönük bir iddia üretmez.',
              '- V4 politikası ve No-RAG kontrolü bu yeni kümenin sonuçlarıyla seçilemez; '
              'aşağıdaki hash/kilitler bu yerel uygulamanın incelenebilir izidir.',
              '- Donör araması yalnızca donmuş eğitim indeksini kullanır. Kimlik, bileşim '
              'rejimi ve eşdeğer yapı denetimleri ayrı ayrı kaydedilir; yalnızca farklı '
              'MP kimlikleri yapısal ayrıklığı garanti etmez.',
              '- Testin gerçek hacmi, kafes uzunluğu/açısı, yoğunluğu, determinantı veya '
              'tahmin hatası yönlendirme/fizik kontrolü özniteliği değildir.',
              '- Bütün yayımlanmış LLM-Prop/Qwen/embedding ön eğitim korpusları tamamen '
              'gözlenemediğinden küresel ön eğitim maruziyeti kesin biçimde dışlanamaz. '
              'Yerel deney ayrıklığı bu ayrı belirsizliği kapatmaz.',
              '- Her alt kümede N=100 olduğundan güven aralıkları ve istatistiksel güç '
              'sınırlamaları önemlidir. Sonuçlar tüm kimyasal uzaya genellenmez.',
              '- Band-gap ve Direct/Indirect yeni lockbox için bu tabloda hesaplanmamıştır; '
              'önceki kümelerin metrikleri bu 300 kristalin sonucu gibi aktarılmaz.',
              '- Tarihsel %6,87 rapor örneklemi/protokolü farklıdır. Bu yeni deney doğrudan '
              'tarihsel örneklemin replikasyonu veya hakem kabul garantisi değildir.', '',
              '## Denetim ve kilit kayıtları', '']
    for label, key in [('Lockbox uygunluk ve envanter denetimi', 'lockbox'),
                       ('Donmuş deney protokolü', 'protocol'),
                       ('Kaynaklar ve tahmin kilidi', 'provenance'),
                       ('Yayıma hazırlık değerlendirmesi', 'publication_readiness')]:
        lines += [f'### {label}', '', '```json',
                  json.dumps(_safe(report.get(key)), ensure_ascii=False, indent=2, default=str), '```', '']
    content = '\n'.join(lines).rstrip() + '\n'

    # Prepare the exact root update before writes; preserve every other section.
    root_before, root_after, source = None, None, None
    if root_report is not None:
        source = root_report if root_report.exists() else old_advisor
        if not source.exists():
            raise ValueError('Existing advisor report is missing; do not invent or overwrite its other sections.')
        root_before = source.read_bytes()
        previous = root_before.decode('utf-8')
        section_match = re.search(r'(?ms)^## 5\..*?(?=^## 6\.|\Z)', previous)
        if section_match is None:
            raise ValueError('Advisor Section 5 anchor not found; existing report remains unchanged.')
        section = ['## 5. Tamamlanmış Bağımsız Lockbox Doğrulaması', '',
                   f'Yeni deneyin rapor kaydı (UTC): {created}', '',
                   'Bu bölüm önceki havuzda untouched aday kalmadığını bildiren eski Bölüm 5’in '
                   'yerine geçer. Önceki 2.000 kristalin keşifsel statüsü ve diğer tarihsel '
                   'sonuçlar değişmez. Eski raporun eklerindeki `independent_lockbox_completed: '
                   'false` eski aşamanın kaydıdır; bu yeni ayrı deneyin denetim kaydı değildir.', '',
                   'Toplam **300 yeni kristal (100 + 100 + 100)** üzerinde donmuş dört model '
                   'değerlendirilmiştir. Sonuçlar olumlu veya olumsuz oluşuna göre ayıklanmadan '
                   'aşağıda raporlanır.', '', _md(mh, metric_rows), '',
                   _md(th, test_rows), '',
                   '### Kontrol hipotezinin yeni lockbox sonucu', '']
        for name in COHORTS:
            section.append(f'- **{LABELS[name]}:** {_verdict(cohorts[name]["statistics"]["V4_vs_llmprop_physics_control"])}')
        section += ['', 'Bu bölümdeki Holm ailesi 24 testtir; CI95 noktasal bileşim-grubu '
                    'bootstrap aralıklarıdır. N=100/alt küme, model ön eğitim maruziyetinin '
                    'tam bilinmemesi ve RAG/Qwen/model/gate katkılarının tek kontrolle '
                    'nedensel olarak ayrıştırılamaması sınırlamaları sürmektedir.', '',
                    'Tam yeni rapor, bütün metrik CI95 tabloları ve kilit/ayrıklık kayıtları: '
                    f'`{output / "TRUE_LOCKBOX_REPORT.md"}`.', '',
                    '```json', json.dumps(_safe(report['lockbox']), ensure_ascii=False, indent=2, default=str),
                    '```', '', '']
        root_after = previous[:section_match.start()] + '\n'.join(section) + previous[section_match.end():]

    files = {}
    _write(output / 'TRUE_LOCKBOX_REPORT.md', content)
    files['markdown'] = str(output / 'TRUE_LOCKBOX_REPORT.md')
    tables = [('true_lockbox_volume_metrics.tex', mh, metric_rows,
               'Volume metrics on the frozen 300-crystal lockbox; three cohorts of 100.', 'tab:true-lockbox-volume'),
              ('true_lockbox_ablation.tex', ah, ablation_rows,
               'No-RAG physics control and frozen router comparison.', 'tab:true-lockbox-ablation'),
              ('true_lockbox_paired_statistics.tex', th, test_rows,
               'Paired absolute-error contrasts. One Holm family of 24 tests; pointwise CI95.', 'tab:true-lockbox-paired'),
              ('true_lockbox_ci95.tex', ch, ci_rows,
               'Pointwise composition-cluster bootstrap confidence intervals.', 'tab:true-lockbox-ci')]
    for filename, headers, rows, caption, label in tables:
        _write(output / filename, _latex(headers, rows, caption, label))
        files[filename] = str(output / filename)
    _write(output / 'true_lockbox_tables.tex', '\n'.join(
        r'\input{' + filename + '}' for filename, *_ in tables) + '\n')
    files['latex_bundle'] = str(output / 'true_lockbox_tables.tex')
    if root_report is not None and root_before is not None:
        before_sha = _sha(root_before)
        backup = output / f'FRIDAY_ADVISOR_REPORT.before_lockbox.{before_sha[:12]}.md'
        if not backup.exists():
            backup.write_bytes(root_before)
        elif backup.read_bytes() != root_before:
            raise ValueError('Existing advisor backup differs; do not overwrite it.')
        receipt = {'updated_section': 5, 'root_report': str(root_report),
                   'source_before': str(source), 'root_before_sha256': before_sha,
                   'root_after_sha256': _sha(root_after.encode('utf-8')),
                   'unchanged_historical_advisor': str(old_advisor),
                   'historical_advisor_sha256': _sha(old_advisor.read_bytes()) if old_advisor.exists() else None,
                   'previous_root_backup': str(backup),
                   'prediction_lock_sha256': report['provenance']['prediction_lock_sha256']}
        _write(root_report, root_after)
        _write(output / 'advisor_report_update.json', json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
        files['root_report'] = str(root_report)
        files['root_report_backup'] = str(backup)
    return files
