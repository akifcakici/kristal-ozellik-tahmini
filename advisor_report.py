"""Render the advisor report from completed, frozen evaluation JSON only.

This module performs no fitting, retrieval, embedding, model calls, label reads,
or statistical tests.  The orchestrator supplies already-computed results.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re


METHODS = ('LLM_Prop', 'V3', 'llmprop_physics_control', 'V4')
METHOD_LABELS = {'LLM_Prop': 'LLM-Prop', 'V3': 'V3',
                 'llmprop_physics_control': 'No-RAG fizik kontrolü', 'V4': 'V4'}
COHORT_LABELS = {'standard': 'Standard', 'composition_ood': 'Composition-OOD',
                 'structural_stress': 'Structural stress', 'lockbox': 'Yeni lockbox'}


def _number(value, digits=4):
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
    if not math.isfinite(value):
        return '—'
    return f'{value:.3g}'


def _ci(value, digits=2):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return '—'
    return '[' + ', '.join(_number(item, digits) for item in value) + ']'


def _method(value):
    aliases = {'LLMProp': 'LLM_Prop', 'llmprop': 'LLM_Prop', 'baseline': 'LLM_Prop',
               'control': 'llmprop_physics_control', 'PhysicsControl': 'llmprop_physics_control',
               'physics_control': 'llmprop_physics_control'}
    return aliases.get(str(value), str(value))


def _original(report):
    return report.get('original_v4', report.get('existing_v4', {}))


def _cohorts(report):
    """New scored cohorts override the preserved v4 cohort dictionaries."""
    result = dict(_original(report).get('cohorts', {}))
    for key, value in report.get('cohorts', {}).items():
        previous = result.get(key, {})
        merged = {**previous, **value}
        properties = dict(previous.get('properties', {}))
        for prop, values in value.get('properties', {}).items():
            properties[prop] = {**properties.get(prop, {}), **values}
        merged['properties'] = properties
        result[key] = merged
    return result


def _unwrap_stats(values):
    if not isinstance(values, dict):
        return {}
    if 'properties' in values:
        return values.get('properties', {}).get('volume', {})
    if 'volume' in values and isinstance(values['volume'], dict):
        return values['volume']
    return values


def _statistics(report, name, cohort):
    result = {}
    for owner in (_original(report), report):
        for field in ('volume_statistics', 'statistics'):
            result.update(_unwrap_stats(owner.get(field, {}).get(name, {})))
    for field in ('volume_statistics', 'statistics'):
        result.update(_unwrap_stats(cohort.get(field, {})))
    return {key: value for key, value in result.items()
            if isinstance(value, dict) and ('baseline' in value or 'challenger' in value)}


def _contrast_methods(key, values):
    if values.get('challenger_method') and values.get('baseline_method'):
        return _method(values['challenger_method']), _method(values['baseline_method'])
    parts = str(key).split('_vs_', 1)
    return (_method(parts[0]), _method(parts[1])) if len(parts) == 2 else (str(key), '?')


def _metrics(cohort):
    values = cohort.get('properties', {}).get('volume', cohort.get('metrics', {}))
    return {_method(key): value for key, value in values.items()
            if isinstance(value, dict) and 'MAE' in value}


def _metric_ci(report, name, cohort, method, metric):
    direct = cohort.get('metric_ci95', {}).get(method, {}).get(metric)
    if direct is not None:
        return direct
    for key, values in _statistics(report, name, cohort).items():
        challenger, baseline = _contrast_methods(key, values)
        if challenger == method:
            found = values.get('metric_ci95', {}).get(metric)
        elif baseline == method:
            found = values.get('baseline_metric_ci95', {}).get(metric)
        else:
            continue
        if found is not None:
            return found
    return None


def _markdown_table(headers, rows):
    def clean(value):
        return str(value).replace('|', '\\|').replace('\n', ' ')
    lines = ['| ' + ' | '.join(map(clean, headers)) + ' |',
             '| ' + ' | '.join('---' for _ in headers) + ' |']
    lines.extend('| ' + ' | '.join(map(clean, row)) + ' |' for row in rows)
    return '\n'.join(lines) if rows else '_Bu bölüm için tamamlanmış sonuç yok._'


def _tex(value):
    replacements = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%',
                    '$': r'\$', '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}',
                    '~': r'\textasciitilde{}', '^': r'\textasciicircum{}',
                    '—': r'\textemdash{}'}
    return ''.join(replacements.get(character, character) for character in str(value))


def _latex_table(headers, rows, caption, label):
    lines = [r'% Requires \usepackage{graphicx}; UTF-8 Turkish text needs a suitable document font.',
             r'\begin{table}[htbp]', r'\centering', r'\scriptsize',
             r'\resizebox{\linewidth}{!}{%',
             r'\begin{tabular}{' + 'l' * len(headers) + '}', r'\hline',
             ' & '.join(_tex(value) for value in headers) + r' \\', r'\hline']
    lines.extend(' & '.join(_tex(value) for value in row) + r' \\' for row in rows)
    lines.extend([r'\hline', r'\end{tabular}}', r'\caption{' + _tex(caption) + '}',
                  r'\label{' + label + '}', r'\end{table}', ''])
    return '\n'.join(lines)


def _safe_details(values):
    """Render provenance, never authentication fields if supplied accidentally."""
    if isinstance(values, dict):
        return {key: ('[redacted]' if re.search(r'api.?key|password|secret|token', str(key), re.I)
                      else _safe_details(value)) for key, value in values.items()}
    if isinstance(values, (list, tuple)):
        return [_safe_details(value) for value in values]
    if isinstance(values, Path):
        return str(values)
    return values


def _atomic_write(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(content, encoding='utf-8')
    temporary.replace(path)


def _control_verdict(report, name, cohort):
    for key, values in _statistics(report, name, cohort).items():
        challenger, baseline = _contrast_methods(key, values)
        if challenger != 'V4' or baseline != 'llmprop_physics_control':
            continue
        interval = values.get('improvement_ci95', {}).get('MAE')
        p = values.get('primary_cluster_paired_tests', {}).get('wilcoxon_p_holm')
        t_p = values.get('primary_cluster_paired_tests', {}).get('paired_t_p_holm')
        if interval is None or p is None or t_p is None:
            return 'Kontrole karşı karşılaştırma var; düzeltilmiş test/CI eksik, ek katkı sonucu kesinleştirilmez.'
        if interval[0] > 0 and p < .05 and t_p < .05:
            return ('V4, No-RAG fizik kontrolünden daha düşük MAE gösteriyor; farkın %95 CI alt sınırı '
                    'pozitif ve Holm-Wilcoxon/eşleştirilmiş t p<0.05. Bu örneklemde ek tahmin katkısını destekler; '
                    'tek başına belirli bir RAG kanalının nedensel kanıtı değildir.')
        if interval[1] < 0 and p < .05 and t_p < .05:
            return ('No-RAG kontrolü V4’ten daha düşük MAE gösteriyor. Bu kümede RAG-router ek '
                    'katkısı iddiası desteklenmiyor; sonuç olumluya çevrilmeden raporlanır.')
        return ('V4’ün No-RAG fizik kontrolüne karşı ek üstünlüğü mevcut CI ve düzeltilmiş testle '
                'gösterilemedi. Fizik bilgisi açıklaması kapanmış sayılmaz.')
    return 'V4–No-RAG kontrol karşılaştırması tamamlanmamış; bu hakem sorusu açık.'


def write_advisor_report(report: dict, output: Path, root_report: Path | None = None):
    """Write Markdown/LaTeX from results; never open source labels or run models.

    ``original_v4`` may contain the preserved evaluation_full_statistics.json.
    ``cohorts`` contains augmented existing cohorts and/or a new lockbox, each
    with ``properties.volume.<method>`` metrics and ``statistics.<contrast>``
    paired_statistics records. Global ``volume_statistics`` is also supported.
    Audit/protocol/control/lockbox/provenance dictionaries are printed verbatim
    with authentication-field redaction. Output CI are pointwise, not simultaneous.
    """
    output = Path(output)
    cohorts = _cohorts(report)
    metric_rows, test_rows, ablation_rows, other_rows, ci_rows = [], [], [], [], []
    for name, cohort in cohorts.items():
        label = COHORT_LABELS.get(name, name)
        n = cohort.get('rows', cohort.get('n', '—'))
        methods = _metrics(cohort)
        method_order = [method for method in METHODS if method in methods]
        method_order += [method for method in methods if method not in method_order]
        for method in method_order:
            values = methods[method]
            metric_rows.append([label, n, METHOD_LABELS.get(method, method),
                                _number(values.get('MAE')), _number(values.get('RMSE')),
                                _number(values.get('R2')), _number(values.get('MedAE')),
                                _ci(_metric_ci(report, name, cohort, method, 'MAE'))])
            for metric in ('MAE', 'RMSE', 'R2', 'MedAE'):
                ci_rows.append([label, METHOD_LABELS.get(method, method), metric,
                                _number(values.get(metric)),
                                _ci(_metric_ci(report, name, cohort, method, metric), 4)])
            base_mae = methods.get('LLM_Prop', {}).get('MAE')
            mae = values.get('MAE')
            gain = (100 * (base_mae - mae) / base_mae
                    if isinstance(base_mae, (int, float)) and base_mae > 0
                    and isinstance(mae, (int, float)) else None)
            ablation_rows.append([label, METHOD_LABELS.get(method, method),
                                  _number(mae), _number(gain, 2)])
        for key, values in _statistics(report, name, cohort).items():
            challenger, baseline = _contrast_methods(key, values)
            tests = values.get('primary_cluster_paired_tests', {})
            # The orchestrator reapplies Holm jointly to every old and new
            # contrast in cohort.statistics.  Do not label reused old contrast
            # names as original-family p-values after that joint correction.
            augmented = _unwrap_stats(cohort.get('statistics', {}))
            family = (report.get('holm_family_size', '—') if key in augmented else
                      _original(report).get('holm_family_size', '—'))
            test_rows.append([label, METHOD_LABELS.get(challenger, challenger) + ' vs ' +
                              METHOD_LABELS.get(baseline, baseline),
                              _number(values.get('gain_percent'), 2),
                              _ci(values.get('gain_percent_ci95')),
                              _ci(values.get('improvement_ci95', {}).get('MAE')),
                              _p(tests.get('wilcoxon_p_holm')), _p(tests.get('paired_t_p_holm')),
                              values.get('clusters', '—'), family])
        properties = cohort.get('properties', {})
        for method in ('LLM_Prop', 'V3', 'V4'):
            gap = properties.get('band_gap', {}).get(method, {})
            direct = properties.get('is_gap_direct', {}).get(method, {})
            if gap or direct:
                other_rows.append([label, method, _number(gap.get('MAE')),
                                   _number(direct.get('ROC_AUC'), 5),
                                   _number(direct.get('Brier'))])

    metric_headers = ['Küme', 'N', 'Model', 'MAE (Å³)', 'RMSE (Å³)', 'R²', 'MedAE (Å³)', 'MAE CI95']
    test_headers = ['Küme', 'Karşılaştırma', 'Kazanım %', 'Kazanım CI95 (%)',
                    'MAE azalışı CI95 (Å³)', 'Wilcoxon p (Holm)', 'Eşleştirilmiş t p (Holm)', 'Bileşim grubu', 'Holm aile N']
    ablation_headers = ['Küme', 'Model / ablation', 'Hacim MAE (Å³)', 'LLM-Prop’a göre kazanım %']
    other_headers = ['Küme', 'Model', 'Band-gap MAE (eV)', 'Direct/Indirect ROC-AUC', 'Brier']
    ci_headers = ['Küme', 'Model', 'Metrik', 'Nokta tahmini', 'CI95']
    lockbox = report.get('lockbox', {})
    original = _original(report)
    family_note = (f'Bu raporun genişletilmiş tablosunda önceki ve yeni karşılaştırmalar birlikte '
                   f'**{report.get("holm_family_size", "—")} testlik tek Holm ailesi** içinde '
                   f'düzeltilmiştir. Korunan orijinal V4 dosyasındaki '
                   f'{original.get("holm_family_size", "—")} testlik aile ayrı bir geçmiş '
                   'sonuç kaydıdır; eski p-değerleri genişletilmiş ailenin p-değeri gibi sunulmaz.')
    lockbox_status = str(lockbox.get('status', 'not_complete'))
    lockbox_unavailable = any(word in lockbox_status.lower() for word in
                              ('unavailable', 'ineligible', 'not_complete', 'no_untouched'))
    created = report.get('created_utc', datetime.now(timezone.utc).isoformat())
    lines = ['# Cuma Danışman Sunumu — Fizik-Bilgili V4 Router', '',
             f'Rapor oluşturma (UTC): {created}', '',
             '## 1. Çalışmanın sorusu ve sonuçların statüsü', '',
             'Amaç; LLM-Prop hacim tahminini atom başına hacim, yarıçap tabanlı paketlenme '
             'göstergeleri ve ölçeklenmiş eğitim-komşusu bilgisiyle iyileştirirken, ek fizik '
             'bilgisi ile RAG-router katkısını ayrı bir No-RAG kontrolüyle karşılaştırmaktır.', '',
             '**Mevcut 2.000 kristal keşifsel değerlendirmedir.** Standard, Composition-OOD ve '
             'Structural-stress sonuçları V4 mimarisi tasarlanırken daha önce görülmüştür. '
             'Kontrol baseline’ının sonradan eklenmesi bu geçmişi ortadan kaldırmaz. Yeni lockbox '
             'sonuçları ancak aşağıdaki kullanım-geçmişi ve kilit kayıtlarının izin verdiği '
             'kapsamda bağımsız doğrulama olarak yorumlanır.', '',
             'Tarihsel RouterRapor örneklemiyle aynı kimlikler ve protokol yeniden elde edilmediği '
             'için yeni yüzdeler tarihsel %6,87 sonucunun birebir tekrarı olarak sunulmaz.', '',
             '## 2. Modeller ve adil fizik kontrolü', '',
             '- **LLM-Prop:** değiştirilmemiş gerçek temel tahminler.',
             '- **V3:** önceki donmuş router; mevcut kümelerdeki kayıtlı tahminler korunur.',
             '- **No-RAG fizik kontrolü (`llmprop_physics_control`):** LLM-Prop temel tahmini '
             've girdiden elde edilen CIF/atom, bileşim, yarıçap ve simetri öznitelikleri. '
             'Eğitim-komşusu araması, komşu etiketleri, RAG skorları, HyDE hipotezleri veya '
             'Qwen kararları bu kontrolün girdisi değildir. Ayrıntılı kullanılan öznitelikler '
             've seçim yolu aşağıdaki kontrol politikası kaydındadır.',
             '- **V4:** donmuş V3 ve fizik-bilgili log-hacim uzmanının rejime göre birleşimi. '
             'Sorgu atom sayısını ve eğitimdeki atom başına hacim/radius-küp bilgisini kullanır. '
             'Test hücresinin gerçek hacmi, kafes determinantı veya gerçek hedef hatası yönlendirme '
             'özniteliği olarak kullanılmaz.', '',
             'Kontrol ve V4 parametre seçimi yalnızca validation/guard geliştirme verilerine '
             'dayanır. Guard bağımsız test olarak sayılmaz. Kontrolün V4’ten daha iyi veya '
             'farksız çıkması da nihai sonuçtur; başarıyı garanti eden bir seçim uygulanmaz.', '',
             '## 3. Hacim sonuçları', '', _markdown_table(metric_headers, metric_rows), '',
             'Düşük MAE/RMSE/MedAE, yüksek R² daha iyidir. Bütün modeller aynı kümenin aynı '
             'etiketli satırlarında karşılaştırılmalıdır; eksik tahminler daha kolay satırları '
             'seçerek dışlanamaz. Tamamlanmış örneklem ve etiket sayıları değerlendirme JSON’unda kayıtlıdır.', '',
             '### Tüm hacim metriklerinin güven aralıkları', '',
             _markdown_table(ci_headers, ci_rows), '',
             '## 4. Ablation ve eşleştirilmiş karşılaştırmalar', '',
             _markdown_table(ablation_headers, ablation_rows), '',
             _markdown_table(test_headers, test_rows), '',
             'Pozitif kazanım/MAE azalışı V4 veya karşılaştırmadaki aday model lehinedir. '
             'Bootstrap, aynı indirgenmiş bileşime ait kristalleri birlikte yeniden örnekler. '
             'CI95 aralıkları noktasal yüzdebirlik bootstrap aralıklarıdır; eşzamanlı veya '
             'Holm-düzeltilmiş güven aralığı değildir. Holm ailesi ve karşılaştırmalar ilgili '
             'protokol/istatistik kaydında verilmiştir.', '', family_note, '',
             'Birincil Wilcoxon ve eşleştirilmiş t testleri bileşim-grubu ortalama **mutlak hata '
             'farkını** değerlendirir. Bu p-değerleri RMSE, R², MedAE veya ROC-AUC için ayrı '
             'anlamlılık testleri değildir. Wilcoxon bağımsız grup farkları ve simetri varsayımına '
             'dayanır. Çok küçük p-değerleri veri geçmişinden doğan mimari uyarlamayı düzeltmez.', '',
             '### No-RAG kontrolünün söylediği', '']
    for name, cohort in cohorts.items():
        lines.append(f'- **{COHORT_LABELS.get(name, name)}:** {_control_verdict(report, name, cohort)}')
    lines += ['', 'Bu ablation ek CIF/atom bilgisinin tek başına yeterli olup olmadığını sınar. '
              'RAG, Qwen, HyDE ve simetri kanallarının her birinin bağımsız nedensel etkisini '
              'tek bir kontrolle kanıtlamaz; bunun için eşleştirilmiş girdi ve kanal ablationları gerekir.', '',
              '## 5. Yeni lockbox: seçim, ayrıklık ve donmuş politika', '',
              ('**Bağımsız doğrulama ELEŞTİRİSİ AÇIKTIR.** Mevcut adayların daha önce '
               'girdi/proxy düzeyinde taranmış olması dahi protokolün untouched şartına aykırıdır. '
               'Önceki 2.000 kristalin dışında kalmak tek başına yeterli değildir. Bu koşuda '
               'uygun untouched küme yoksa eski havuzdan yeni bir küme seçip bağımsızmış gibi '
               'sunulmaz. Proje bu iki hakem sorusunun ikisi de kapanmış olarak veya nihai '
               'bağımsız doğrulaması tamamlanmış olarak sunulamaz.' if lockbox_unavailable else
               '**Bağımsızlık kapsamı aşağıdaki kilit ve kullanım-geçmişi denetimiyle sınırlıdır.** '
               'Örneklerin eski 2.000 kristalden ayrık olması tek başına bağımsızlık kanıtı değildir.'), '',
              'Lockbox seçimi hedef hacim, LLM-Prop hatası veya test kazanımı görülmeden yapılır. '
              'Daha önce kullanılan kimliklerin yanında deneysel maruziyet kayıtları ve eşdeğer '
              'yapılar denetlenir. Aşağıdaki durum kaydı `unavailable`, `ineligible` veya '
              '`not_complete` ise bağımsız doğrulama tamamlanmış sayılmaz. Uygun aday kalmaması '
              'başarısızlığı gizlemek için eski kristallerle doldurulmaz.', '',
              '“Untouched”, kayıtlı deneysel kullanım geçmişine göre önceden model seçimine '
              'açılmamış örnekleri ifade eder. Kaynak etiketlerin daha önce indirilmiş olması '
              'ile seçim/eğitime açılması ayrı hususlardır; geçmişi doğrulanamayan veri için '
              'kesin bir körlük iddiası kurulmaz.', '',
              '```json', json.dumps(_safe_details(lockbox), ensure_ascii=False, indent=2, default=str), '```', '',
              '## 6. Band-gap ve Direct/Indirect sonuçları', '',
              _markdown_table(other_headers, other_rows), '',
              'Mevcut 2.000 kristalde band-gap ve Direct/Indirect tahminleri V3 ile aynı donmuş '
              'tahminlerdir; V4 hacim değişikliği bu hedefler için yeni başarı iddiası üretmez. '
              'Yeni lockbox için bu hedefler hesaplanmadıysa eski metrikler yeni kümenin sonucu '
              'gibi aktarılmaz. Eski 300-kristal rapor metrikleri yeni 2.000 kristalin metriği '
              'olarak kullanılmaz.', '',
              '## 7. Metodolojik dürüstlük ve sızıntı denetimi', '',
              '- **Geliştirme / değerlendirme ayrımı:** validation uzmanı öğrenir; guard '
              'geliştirme seçimi yapar. Kör test/lockbox etiketleri model veya gate seçimine '
              'girdi olamaz. Keşifsel eski kümelerin rolü açıkça bildirilir.',
              '- **İndeks sınırı:** fizik/RAG donörleri yalnızca dondurulmuş eğitim kümesindendir; '
              'kimlik ve yapı kontrolleri ayrı ayrı raporlanır.',
              '- **Girdi sınırı:** CIF’ten dolu hücre atom sayısı/bileşim ve desteklenen '
              'yarıçaplar alınır. Gerçek hedef hacim, hücre uzunluğu/açısı/determinantı veya '
              'hedef hatası öznitelik değildir. Eksik iyon yarıçapı tahmin edilerek gerçekmiş '
              'gibi doldurulmaz.',
              '- **Kilit sırası:** yeni model ve seçim kuralları, ardından tüm yeni tahminler '
              'etiketli son puanlamadan önce kilitlenmelidir. Aşağıdaki manifest kayıtları '
              'bu uygulamanın izini sağlar; genel bir “%100 sızıntısız” garantisi değildir.',
              '- **Saklama:** mevcut Qwen, embedding, MP ve V4 dosyaları değiştirilmez; yeni '
              'deney/istatistik dosyaları ayrı dizine yazılır. Kaynak dosya hash’leri ve '
              'paket/model sürümleri tekrarlanabilirlik için tutulur.', '',
              '- **Ön eğitim belirsizliği:** LLM-Prop, embedding ve Qwen ön eğitim '
              'korpuslarının bütün kimlikleri erişilebilir olmadığından olası ön eğitim '
              'maruziyeti tümüyle dışlanamaz. Denetlenen eğitim/deney ayrıklığı bu ayrı '
              'belirsizliği giderdiği şeklinde yorumlanmaz.', '',
              '## 8. Danışmana sunulabilecek sonuç ve kalan sınırlar', '',
              'Mevcut 2.000 kristalde V4’ün hacim MAE kazanımı Standard’da yaklaşık %20,00, '
              'Composition-OOD’de %9,66 ve Structural-stress’te %10,85’tir. Bu değerler '
              'keşifsel V4 değerlendirmesinin sonuçlarıdır. Kontrol ve lockbox hakkındaki '
              'nihai cümleler yukarıdaki tamamlanmış karşılaştırmalara göre kurulmalıdır.', '',
              'Makalede etki büyüklüğü ve güven aralıkları p-değerleriyle birlikte verilir. '
              'Lockbox küçükse belirsizlik ve güç sınırlaması belirtilir. Kontrol üstünlüğü '
              'veya lockbox genellemesi desteklenmezse hipotez doğrulanmış olarak yazılmaz. '
              'Bu rapor hakem kabulünü garanti etmez; incelenebilir yöntem ve kayıtları sağlar.', '']

    for title, key in [('Deney protokolü', 'protocol'), ('Kontrol politikası', 'control_policy'),
                       ('Denetim kayıtları', 'audit'), ('İstatistik ailesi', 'statistical_protocol'),
                       ('Kaynak / çıktı izleri', 'provenance')]:
        if key in report:
            lines += [f'## Ek — {title}', '', '```json',
                      json.dumps(_safe_details(report[key]), ensure_ascii=False, indent=2, default=str), '```', '']
    if original:
        lines += ['## Ek — Korunan V4 sonuç kimliği', '',
                  f'- Politika SHA256: `{original.get("policy_sha256", "—")}`',
                  f'- Tahmin kilidi SHA256: `{original.get("prediction_lock_sha256", "—")}`',
                  f'- Önceki V4 Holm ailesi: `{original.get("holm_family_size", "—")}`', '']

    content = '\n'.join(lines).rstrip() + '\n'
    markdown_path = output / 'FRIDAY_ADVISOR_REPORT.md'
    _atomic_write(markdown_path, content)
    files = {'markdown': str(markdown_path)}
    if root_report is not None and Path(root_report).resolve() != markdown_path.resolve():
        _atomic_write(Path(root_report), content)
        files['root_markdown'] = str(root_report)
    tables = [('volume_metrics.tex', metric_headers, metric_rows,
               'Volume metrics. Confidence intervals are pointwise composition-cluster bootstrap intervals.', 'tab:advisor-volume'),
              ('physics_ablation.tex', ablation_headers, ablation_rows,
               'Matched-cohort no-RAG physics control and frozen router comparison.', 'tab:advisor-ablation'),
              ('paired_statistics.tex', test_headers, test_rows,
               'Paired absolute-error comparisons. Holm corrections apply to the declared families.', 'tab:advisor-paired'),
              ('confidence_intervals.tex', ci_headers, ci_rows,
               'Pointwise composition-cluster bootstrap intervals for volume metrics; not simultaneous intervals.', 'tab:advisor-ci'),
              ('other_properties.tex', other_headers, other_rows,
               'Other target metrics; previously frozen predictions remain unchanged.', 'tab:advisor-other')]
    for filename, headers, rows, caption, label in tables:
        target = output / filename
        _atomic_write(target, _latex_table(headers, rows, caption, label))
        files[filename] = str(target)
    _atomic_write(output / 'latex_tables.tex', '\n'.join(
        r'\input{' + filename + '}' for filename, *_ in tables) + '\n')
    files['latex_tables'] = str(output / 'latex_tables.tex')
    return files
