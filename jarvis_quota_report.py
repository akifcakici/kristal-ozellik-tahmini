"""Render actual-size, completed quota lockboxes without running calculations.

No models, statistics, target files or source archives are opened here. Every
number comes from the completed evaluation supplied by the orchestrator.
"""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent
COHORTS = ('standard', 'composition_ood', 'structural_stress')
METHODS = ('LLM_Prop', 'llmprop_physics_control', 'V3', 'V4')
CONTRASTS = ('V4_vs_LLM_Prop', 'V4_vs_V3',
             'llmprop_physics_control_vs_LLM_Prop', 'V4_vs_llmprop_physics_control')
LABELS = {'standard': 'Standard', 'composition_ood': 'Composition-OOD',
          'structural_stress': 'Structural stress', 'LLM_Prop': 'LLM-Prop',
          'llmprop_physics_control': 'No-RAG fizik kontrolü', 'V3': 'V3', 'V4': 'V4'}


def _number(value, digits=5):
    if value is None:
        return '—'
    try:
        value = float(value)
    except (TypeError, ValueError):
        return '—'
    return f'{value:.{digits}f}' if math.isfinite(value) else '—'


def _p(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return '—'
    return f'{value:.4g}' if math.isfinite(value) else '—'


def _ci(value, digits=3):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return '—'
    return '[' + ', '.join(_number(item, digits) for item in value) + ']'


def _md(headers, rows):
    def clean(value):
        return str(value).replace('|', '\\|').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(map(clean, headers)) + ' |',
                      '| ' + ' | '.join('---' for _ in headers) + ' |',
                      *['| ' + ' | '.join(map(clean, row)) + ' |' for row in rows]])


def _tex(value):
    escape = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$',
              '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}',
              '~': r'\textasciitilde{}', '^': r'\textasciicircum{}', '—': r'\textemdash{}'}
    return ''.join(escape.get(character, character) for character in str(value))


def _latex(headers, rows, caption, label):
    return '\n'.join([r'% Requires \usepackage{graphicx}; use a UTF-8 Turkish-capable font.',
        r'\begin{table}[htbp]', r'\centering', r'\scriptsize', r'\resizebox{\linewidth}{!}{%',
        r'\begin{tabular}{' + 'l' * len(headers) + '}', r'\hline',
        ' & '.join(map(_tex, headers)) + r' \\', r'\hline',
        *[' & '.join(map(_tex, row)) + r' \\' for row in rows],
        r'\hline', r'\end{tabular}}', r'\caption{' + _tex(caption) + '}',
        r'\label{' + label + '}', r'\end{table}', ''])


def _write(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(content.encode('utf-8'))
    temporary.replace(path)


def _sha(content):
    return hashlib.sha256(content).hexdigest()


def _safe(value):
    if isinstance(value, dict):
        return {key: ('[redacted]' if re.search(r'api.?key|password|secret|token', str(key), re.I)
                      else _safe(item)) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    return str(value) if isinstance(value, Path) else value


def _stats(cohort):
    values = cohort.get('statistics', {})
    return values.get('properties', {}).get('volume', values)


def _metric_ci(cohort, method, metric):
    for contrast in CONTRASTS:
        paired = _stats(cohort).get(contrast, {})
        challenger, baseline = contrast.split('_vs_', 1)
        if method == challenger:
            result = paired.get('metric_ci95', {}).get(metric)
        elif method == baseline:
            result = paired.get('baseline_metric_ci95', {}).get(metric)
        else:
            continue
        if result is not None:
            return result
    return None


def _verdict(values, comparator):
    interval = values.get('improvement_ci95', {}).get('MAE')
    tests = values.get('primary_cluster_paired_tests', {})
    wp, tp = tests.get('wilcoxon_p_holm'), tests.get('paired_t_p_holm')
    if interval is None or wp is None or tp is None:
        return f'{comparator} karşısında CI veya birincil test tanımsız/eksik; ek üstünlük gösterilmiş sayılmaz.'
    if interval[0] > 0 and wp < .05 and tp < .05:
        return f'V4’ün {comparator} karşısında ek MAE azalması pozitif CI95 ve her iki Holm-düzeltilmiş testle destekleniyor.'
    if interval[1] < 0 and wp < .05 and tp < .05:
        return f'{comparator}, V4’ten daha düşük MAE gösteriyor; bu olumsuz sonuç aynen raporlanmalıdır.'
    return f'V4’ün {comparator} karşısında ek üstünlüğü mevcut CI/testlerle gösterilemedi; bu bir eşdeğerlik kanıtı değildir.'


def _validate(report):
    if str(report.get('lockbox', {}).get('status', '')).lower() not in ('complete', 'completed', 'scored', 'evaluated'):
        raise ValueError('Quota lockbox must be fully scored before updating the advisor report.')
    if not re.fullmatch(r'[0-9a-fA-F]{64}', str(report.get('provenance', {}).get('prediction_lock_sha256', ''))):
        raise ValueError('A real frozen prediction-lock SHA256 is required.')
    cohorts = report.get('cohorts', {})
    if set(cohorts) != set(COHORTS):
        raise ValueError('Report must include all three prespecified cohort statuses.')
    total = 0
    for name in COHORTS:
        cohort = cohorts[name]
        n = cohort.get('rows')
        if not isinstance(n, int) or isinstance(n, bool) or not 0 <= n <= 200:
            raise ValueError('Cohort rows must be the actual integer count, capped at the declared quota of 200.')
        total += n
        if not n:
            continue
        methods = cohort.get('properties', {}).get('volume', {})
        for method in METHODS:
            if method not in methods:
                raise ValueError('A frozen method is missing from the scored cohort.')
            for metric in ('MAE', 'RMSE', 'R2', 'MedAE'):
                number = methods[method].get(metric)
                if number is None and metric == 'R2':
                    continue
                if not isinstance(number, (int, float)) or not math.isfinite(number):
                    raise ValueError(f'Invalid completed metric: {name}/{method}/{metric}.')
        for contrast in CONTRASTS:
            stat = _stats(cohort).get(contrast)
            if not isinstance(stat, dict) or stat.get('n') != n:
                raise ValueError('Statistics must use every scored row; no quiet row dropping.')
            if n > 1 and stat.get('status') == 'complete' and stat.get('bootstrap_replicates', 0) < 2000:
                raise ValueError('Completed bootstrap comparisons require at least 2000 replicates.')
            for key in ('wilcoxon_p_holm', 'paired_t_p_holm'):
                number = stat.get('primary_cluster_paired_tests', {}).get(key)
                if number is not None and (not isinstance(number, (int, float)) or not math.isfinite(number) or not 0 <= number <= 1):
                    raise ValueError('Invalid Holm-adjusted p-value.')
    if not total:
        raise ValueError('An empty source is not a completed independent lockbox.')
    recorded_rows = report.get('lockbox', {}).get('rows')
    if recorded_rows is not None and recorded_rows != total:
        raise ValueError('Scored cohort counts differ from the lockbox manifest.')
    return cohorts, total


def render_quota(report: dict, output: Path):
    """Render completed actual-N results and replace only advisor Section 5.

    This function never reads labels, calls models or calculates statistics.
    Historical reports remain unchanged; the current root report is backed up.
    """
    cohorts, total = _validate(report)
    output = Path(output).resolve()
    root_report = ROOT / 'FRIDAY_ADVISOR_REPORT.md'
    if not root_report.exists():
        raise ValueError('Existing advisor report is missing; do not invent its other sections.')
    original_bytes = root_report.read_bytes()
    previous = original_bytes.decode('utf-8')
    anchor = re.search(r'(?ms)^## 5\..*?(?=^## 6\.|\Z)', previous)
    if anchor is None:
        raise ValueError('Advisor Section 5 anchor is missing; root report was preserved.')
    metric_rows, ablation_rows, test_rows, ci_rows, count_rows = [], [], [], [], []
    for name in COHORTS:
        cohort = cohorts[name]
        n = cohort['rows']
        count_rows.append([LABELS[name], 200, n, 'Kota tamamlandı' if n == 200 else 'Havuz tükendi / temiz sayı daha küçük'])
        if not n:
            continue
        methods = cohort['properties']['volume']
        base_mae = methods['LLM_Prop']['MAE']
        for method in METHODS:
            values = methods[method]
            metric_rows.append([LABELS[name], n, LABELS[method],
                *[_number(values.get(k)) for k in ('MAE', 'RMSE', 'R2', 'MedAE')]])
            gain = 100 * (base_mae - values['MAE']) / base_mae if base_mae > 0 else None
            ablation_rows.append([LABELS[name], n, LABELS[method], _number(values['MAE']), _number(gain, 3)])
            for metric in ('MAE', 'RMSE', 'R2', 'MedAE'):
                ci_rows.append([LABELS[name], n, LABELS[method], metric,
                    _number(values.get(metric)), _ci(_metric_ci(cohort, method, metric), 5)])
        for contrast in CONTRASTS:
            paired = _stats(cohort)[contrast]
            challenger, baseline = contrast.split('_vs_', 1)
            tests = paired.get('primary_cluster_paired_tests', {})
            test_rows.append([LABELS[name], n, LABELS[challenger] + ' vs ' + LABELS[baseline],
                _number(paired.get('gain_percent'), 3), _ci(paired.get('gain_percent_ci95')),
                _ci(paired.get('improvement_ci95', {}).get('MAE')),
                _p(tests.get('wilcoxon_p_holm')), _p(tests.get('paired_t_p_holm')),
                paired.get('clusters', '—')])
    nh = ['Küme', 'Hedef N', 'Gerçek N', 'Durum']
    mh = ['Küme', 'N', 'Model', 'MAE (Å³)', 'RMSE (Å³)', 'R²', 'MedAE (Å³)']
    ah = ['Küme', 'N', 'Model', 'MAE (Å³)', 'LLM-Prop’a göre kazanım %']
    th = ['Küme', 'N', 'Karşılaştırma', 'Kazanım %', 'Kazanım CI95 (%)',
          'MAE azalışı CI95 (Å³)', 'Wilcoxon p (Holm)', 'Eşleştirilmiş t p (Holm)', 'Bileşim grubu']
    ch = ['Küme', 'N', 'Model', 'Metrik', 'Nokta tahmini', 'CI95']
    family = report.get('holm_family_size', '—')
    valid_tests = report.get('holm_valid_tests', report.get('statistical_protocol', {}).get('available_test_p_values', '—'))
    counts = ' + '.join(str(cohorts[name]['rows']) for name in COHORTS)
    size_note = (f'**600 kristallik hedef tamamlandı: {counts}.**' if total == 600 else
        f'**600 kristallik hedefin tamamı sağlanamadı. Gerçek temiz örneklem N={total}: {counts}.** '
        'Eksik kota farklı rejimden, eşdeğer yapılardan veya sahte kayıtlarla tamamlanmamıştır. '
        'Bu sonuç 600 kristallik tamamlanmış deney olarak sunulamaz.')
    lines = ['# Kota Destekli JARVIS-DFT Dış Lockbox Sonuçları', '',
        f'Kayıt (UTC): {report.get("created_utc", datetime.now(timezone.utc).isoformat())}', '',
        size_note, '', _md(nh, count_rows), '',
        '## Deney statüsü ve erken durdurma', '',
        'Her kohortta hedef temiz kayıt sayısına ulaşılınca pahalı yapı eşleştirme araması durdurulur. '
        'İlerleme, 75.993 adayın tamamını bitirme yüzdesi yerine kabul edilmiş temiz kayıt kotasıyla izlenir. '
        'İncelenen aday, elenen aday ve kabul edilen kayıt sayıları ayrı checkpoint kayıtlarıdır. '
        'Havuz tükenirse gerçek temiz sayı açıkça bildirilir. Kotalar, sıralama ve bu örneklem genişletmesi '
        'hedef hacim veya model kaybı açılmadan tanımlanmıştır.', '',
        'Modellerin katsayıları ve router eşikleri değiştirilmemiştir. Çalışma, önceki yapı eşleştirme '
        've gerçek açıklama/vektör/Qwen önbelleklerini doğrulayarak kullanır. Önceki veriyle ilgili '
        'etiket veya tahmin maruziyeti varsa yalnızca henüz kör kalan örnekler bağımsız olarak sayılabilir; '
        'bu kapsam aşağıdaki kullanım-geçmişi kaydına bağlıdır.', '',
        '## Hacim metrikleri', '', _md(mh, metric_rows), '',
        'Düşük MAE/RMSE/MedAE ve yüksek R² daha iyidir. Aynı kohorttaki bütün modeller aynı gerçek N satırda '
        'karşılaştırılır. Kohort RMSE veya R² değerleri tek bir birleşik metriğe basitçe ortalanmaz.', '',
        '## Ablation: donmuş No-RAG fizik kontrolü', '', _md(ah, ablation_rows), '',
        'Kontrol; LLM-Prop tahmini ve atom/bileşim, yarıçap, simetri girdilerini kullanır; komşu hedefleri, '
        'RAG skorları, HyDE veya Qwen kararları kontrol girdisi değildir. V4’ün kontrolü aşması, '
        'bu kontrolün ötesinde ek tahmin katkısını destekler; tek bir komşu/RAG kanalının nedensel '
        'ispatı değildir. V4 ayrıca farklı model/gate ve Qwen girdileri içerir.', '',
        '## Eşleştirilmiş karşılaştırmalar', '', _md(th, test_rows), '',
        f'Bu raporun Holm ailesi: **{family} test**; tanımlı birincil p-değeri sayısı **{valid_tests}**. '
        'Planlanan tam aile üç kohort × dört karşılaştırma × '
        'iki birincil testtir. Tanımsız veya uygulanamayan testler varsa tablo ve değerlendirme JSON’u '
        'bu durumu korur; eksik p-değeri başarı olarak doldurulmaz. Wilcoxon ve eşleştirilmiş t testleri '
        'bileşim grubu ortalama mutlak hata farkını sınar. Bunlar RMSE, R², MedAE veya AUC’nin ayrı '
        'anlamlılık testleri değildir. Wilcoxon bağımsız/simetrik grup farkları varsayımına dayanır.', '',
        'CI95 aralıkları en az 2.000 tekrarlı bileşim-grubu percentile bootstrap aralıklarıdır; '
        'noktasaldır, eşzamanlı/Holm-düzeltilmiş aralıklar değildir. Daha büyük örneklem '
        'istatistiksel gücü destekleyebilir; pozitif veya anlamlı kazancı garanti etmez.', '',
        '### V4 için sonuçların koşullu yorumu', '']
    for name in COHORTS:
        if not cohorts[name]['rows']:
            lines.append(f'- **{LABELS[name]}:** Temiz örnek yok; üstünlük veya genelleme sonucu kurulamaz.')
            continue
        stats = _stats(cohorts[name])
        lines.append(f'- **{LABELS[name]}, LLM-Prop karşılaştırması:** {_verdict(stats["V4_vs_LLM_Prop"], "LLM-Prop")}')
        lines.append(f'- **{LABELS[name]}, fizik kontrolü karşılaştırması:** {_verdict(stats["V4_vs_llmprop_physics_control"], "No-RAG fizik kontrolü")}')
    lines += ['', '## Bütün hacim metriklerinin güven aralıkları', '', _md(ch, ci_rows), '',
        '## Hedef tanımı, kaynak değişimi ve dürüstlük notları', '',
        '- Kaynak gerçek JARVIS-DFT gevşetilmiş yapılardır. Hacim referansı değiştirilmemiş kaynak hücre '
        'matrisinin mutlak determinantıdır (Å³); deneysel hacim ölçümü değildir. Referans hacim ancak '
        'bütün donmuş tahminler kilitlendikten sonra hesaplanır.',
        '- Toplu kaynak arşivi başka hedef alanları da içerir. Girdi projeksiyonu yalnızca JARVIS kimliği '
        've gerçek atom/yapı alanlarını alır; kaynak hedefleri seçim veya eğitime verilmez. Arşivin '
        'önceden indirilmesi, hiç etiket baytı indirilmediği iddiasına dönüştürülmez.',
        '- CIF geometrisinden hacim hesaplanabilse de test determinantı, kafes uzunluğu/açısı veya '
        'gerçek hedef hatası model/router özniteliği değildir. Yapı eşdeğerliği denetiminin geometrik '
        'bilgisi, özellik üretiminden ayrıdır. Görev yalnızca formülden prospektif tahmin değildir.',
        '- Robocrystallographer açıklamaları gerçek yapılardan yerelde üretilir. Yeni DFT kaynağı ve '
        'açıklama üreticisi, MP’ye göre dağılım kaymasıdır; bu fark ve paket sürümleri raporlanmalıdır.',
        '- Önceki MP 2.000-kristallik değerlendirme keşifsel kalır. Yeni dış sonuçlar o eski deneyi '
        'geriye dönük olarak kör/bağımsız yapmaz. V4 mimarisinin eski sonuçlardan etkilenmesi açıklanır.',
        '- Eğitim donörleri ve model dosyaları donmuştur. Yerel kimlik/yapı ayrıklığı denetlenir; '
        'yayımlanmış LLM-Prop, Qwen veya embedding ön eğitim korpuslarının tümü bilinmediğinden '
        'küresel ön eğitim maruziyeti kesin dışlanamaz.',
        '- Olumsuz veya anlamlı olmayan sonuçlar aynı tabloya konur. Bu lockbox sonuçları görülünce '
        'yeni ayar yapılırsa aynı örneklem tekrar son kör doğrulama olarak sunulamaz.',
        '- Band-gap ve Direct/Indirect bu hacim hattında yeniden değerlendirilmemiştir; eski AUC '
        've band-gap metrikleri yeni dış kümenin sonucu gibi taşınmaz. Tarihsel %6,87 örnekleminin '
        'birebir replikasyonu veya hakem kabulü garanti edilmez.', '']
    for label, key in [('Donmuş örneklem protokolü', 'protocol'), ('Lockbox durumu', 'lockbox'),
                       ('Kilit ve kaynak izleri', 'provenance'), ('İstatistik protokolü', 'statistical_protocol'),
                       ('Yayıma hazırlık durumu', 'publication_readiness')]:
        if key in report:
            lines += ['### ' + label, '', '```json',
                json.dumps(_safe(report[key]), ensure_ascii=False, indent=2, default=str), '```', '']
    content = '\n'.join(lines).rstrip() + '\n'
    title = '## 5. Tamamlanmış Bağımsız Dış Kaynak Doğrulaması — JARVIS Kota Protokolü'
    section = [title, '', size_note, '', _md(nh, count_rows), '',
        'Donmuş dört modelin sonuçları aşağıdadır. Eski 2.000 kristalin keşifsel statüsü değişmez; '
        'eski rapor eklerindeki bağımsız doğrulama alanları o eski aşamanın kayıtlarıdır.', '',
        _md(mh, metric_rows), '', _md(th, test_rows), '',
        f'Holm ailesi {family} testtir; CI95 bileşim-grubu bootstrap aralıkları noktasaldır. '
        'Raporlanan gerçek N esas alınır; hedef kota ile gerçekleşmiş sayı karıştırılmaz. '
        'Bu kaynakta hacim, gerçek DFT gevşetilmiş hücresinin determinantıdır; deneysel ölçüm değildir. '
        'Açıklamalar gerçek yerel Robocrystallographer çıktısıdır. Daha geniş örneklem pozitif sonucu '
        'garanti etmez; negatif/belirsiz karşılaştırmalar da korunur.', '',
        'Tüm metriklerin CI95, ablation ve metodolojik kayıtları: '
        f'`{output / "QUOTA_LOCKBOX_REPORT.md"}`.', '', '']
    section_text = '\n'.join(section)
    updated = previous[:anchor.start()] + section_text + previous[anchor.end():]
    files = {}
    _write(output / 'QUOTA_LOCKBOX_REPORT.md', content)
    _write(output / 'FRIDAY_ADVISOR_REPORT.md', updated)
    files['standalone_report'] = str(output / 'QUOTA_LOCKBOX_REPORT.md')
    files['advisor_report_copy'] = str(output / 'FRIDAY_ADVISOR_REPORT.md')
    tables = [('quota_volume_metrics.tex', mh, metric_rows,
               f'Frozen JARVIS-DFT volume evaluation; actual total N={total}.', 'tab:quota-volume'),
              ('quota_physics_ablation.tex', ah, ablation_rows,
               'Frozen no-RAG physical-input control and router comparison; actual cohort N shown.', 'tab:quota-ablation'),
              ('quota_paired_statistics.tex', th, test_rows,
               f'Paired group-mean absolute-error tests; Holm family size {family}; pointwise CI95.', 'tab:quota-paired'),
              ('quota_confidence_intervals.tex', ch, ci_rows,
               'Pointwise composition-cluster bootstrap CI95 for volume metrics.', 'tab:quota-ci95')]
    for filename, headers, rows, caption, label in tables:
        _write(output / filename, _latex(headers, rows, caption, label))
        files[filename] = str(output / filename)
    note = ('\\par\\smallskip\\noindent JARVIS-DFT relaxed-cell reference volume, not an experimental measurement. '
            f'Actual cohort counts: {counts}; total N={total}. '
            f'Pointwise cluster-bootstrap CI95; Holm family size {family}. '
            'Frozen models; no tuning on these outcomes. Negative or inconclusive results are retained.\n')
    _write(output / 'quota_protocol_note.tex', note)
    _write(output / 'quota_tables.tex', '\n'.join(r'\input{' + name + '}' for name, *_ in tables) +
           '\n' + r'\input{quota_protocol_note.tex}' + '\n')
    files['latex_bundle'] = str(output / 'quota_tables.tex')
    before_sha = _sha(original_bytes)
    backup = output / ('FRIDAY.before_quota.' + before_sha[:12] + '.md')
    if backup.exists() and backup.read_bytes() != original_bytes:
        raise ValueError('Historical root-report backup changed; do not overwrite it.')
    if not backup.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_bytes(original_bytes)
    _write(root_report, updated)
    receipt = {'root_before_sha256': before_sha, 'root_after_sha256': _sha(updated.encode('utf-8')),
        'previous_report_backup': str(backup), 'updated_section': 5,
        'actual_cohort_counts': {name: cohorts[name]['rows'] for name in COHORTS}, 'actual_total': total,
        'prediction_lock_sha256': report['provenance']['prediction_lock_sha256']}
    _write(output / 'advisor_report_update.json', json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    files['root_report'] = str(root_report)
    files['root_report_backup'] = str(backup)
    return files
