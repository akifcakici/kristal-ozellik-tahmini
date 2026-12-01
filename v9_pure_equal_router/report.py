"""Draw the completed V9 evaluation only. No model or statistics imports."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
import generate_final_pdf_report as style

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(__file__).resolve().parent
OUT = HOME / 'artifacts'
PALETTE = ('#85817A', '#748B70', '#BD936D', '#9B7E95', '#8C5757', '#AAA89E')
LABELS = ('Standart', 'Bileşim-OOD', 'Yapısal stres')
SUFFIXES = ('standard', 'composition_ood', 'structural_stress')
METHODS = ('llmprop', 'V9_router', 'best_fixed', 'static_ensemble')
NAMES = ('LLM-Prop', 'V9 Router', 'Sabit uzman', 'Sabit birleşim')


def sketch():
    fig, ax = plt.subplots(figsize=(12.2, 3.55))
    fig.subplots_adjust(left=.02, right=.98, top=.96, bottom=.05)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    return fig, ax


def box(ax, x, y, w, h, title, body='', color=PALETTE[1], size=11):
    import textwrap
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=.008,rounding_size=.018',
                               facecolor='#F7F7F7', edgecolor=color, linewidth=1.3))
    ax.text(x + w/2, y + h*.72, textwrap.fill(title, max(12, int(w*90))), ha='center', va='center',
            color='#111111', weight='bold', fontsize=size)
    if body:
        ax.text(x + w/2, y + h*.32, textwrap.fill(body, max(14, int(w*110))), ha='center', va='center',
                color='#111111', fontsize=max(8.5, size-1.8))


def cards(labels, bodies=None, arrows=False):
    fig, ax = sketch()
    n, gap = len(labels), .025
    w = (1 - gap*(n-1) - .02)/n
    for i, label in enumerate(labels):
        x = .01 + i*(w+gap)
        box(ax, x, .24, w, .52, label, (bodies or ['']*n)[i], PALETTE[i % len(PALETTE)])
        if arrows and i < n-1:
            ax.add_patch(FancyArrowPatch((x+w+.003, .5), (x+w+gap-.003, .5), arrowstyle='->',
                                        mutation_scale=12, color=PALETTE[0]))
    return fig


def expert_cards():
    fig, ax = sketch()
    names = ('LLM-Prop', 'Vector', 'Hybrid', 'Element-Motif Graph', 'HyDE', 'Structured')
    desc = ('Ortak maskeli sorgu ve donmuş resmi ağırlıklar', 'Maskeli metinde yoğun vektör komşuluğu',
            'Gerçek BM25 + Dense, RRF birleşimi', 'Element / simetri / motif düğümleri üzerinden kanıt',
            'Yalnız maskeli girdiden yeni kısa hipotez', 'Ortak metin özelliklerinden doğrudan hedef')
    for i, (name, body) in enumerate(zip(names, desc)):
        y = .84 - i*.154
        box(ax, .03, y, .94, .13, name + ' - ' + body, color=PALETTE[i], size=10.4)
    return fig


def chart(e, domain, prop, metric, legacy=False):
    fig, axes = style.axes(3)
    methods = ('llmprop', 'V7_structure_scaled', 'V8_structure_scaled', 'V9_router') if legacy else METHODS
    names = ('LLM-Prop', 'V7 ölçekli', 'V8 ölçekli', 'V9 eşit girdi') if legacy else NAMES
    for ax, suffix, title in zip(axes, SUFFIXES, LABELS):
        data = e['cohorts'][domain + '_' + suffix]
        metrics = data['properties'][prop]['metrics']
        vals = [metrics[m][metric] for m in methods]
        indices = [i for i, v in enumerate(vals) if v is not None]
        bars = ax.bar(indices, [vals[i] for i in indices], color=[PALETTE[i] for i in indices], width=.66)
        ax.set_xticks(np.arange(4), [n.replace(' ', '\n', 1) for n in names], fontsize=8)
        ax.set_title(title + ' | N=' + str(data['rows']), fontsize=11)
        unit = ('eV' if prop == 'band_gap' else 'Å³') if metric in ('MAE', 'RMSE', 'MedAE') else ''
        style.style_axis(ax, ('R²' if metric == 'R2' else metric) + (' (' + unit + ')' if unit else ''))
        digits = 4 if prop == 'is_gap_direct' or metric == 'R2' else 3 if prop == 'band_gap' else 2
        if indices:
            style.label_bars(ax, bars, lambda v: style.tr(v, digits), size=8.4)
        if metric == 'ROC_AUC':
            ax.set_ylim(0, 1.12)
        if any(v is None for v in vals):
            ax.text(.5, .95, 'Tanımsız metrik: boş sütun', transform=ax.transAxes, ha='center', fontsize=8)
    return fig


def routing(e):
    fig, axes = style.axes(3)
    experts = ('llmprop', 'vector', 'hybrid', 'graph', 'hyde', 'structured')
    labels = ('LLM-Prop', 'Vector', 'Hybrid', 'Graph', 'HyDE', 'Structured')
    for ax, prop in zip(axes, ('volume', 'band_gap', 'is_gap_direct')):
        items = [(name.replace('mp_', 'MP ').replace('jarvis_', 'J ').replace('composition_ood', 'OOD').replace('structural_stress', 'stres'),
                  c['rows'], c['routing'][prop]) for name, c in e['cohorts'].items() if prop in c['routing']]
        bottom = np.zeros(len(items))
        for expert, label, color in zip(experts, labels, PALETTE):
            values = np.array([100*r.get(expert, 0)/n for _, n, r in items])
            ax.bar(np.arange(len(items)), values, bottom=bottom, color=color, label=label)
            bottom += values
        ax.set_xticks(np.arange(len(items)), [x[0] for x in items], rotation=35, ha='right', fontsize=7.5)
        ax.set_title(prop, fontsize=11)
        ax.set_ylim(0, 105)
        style.style_axis(ax, 'Seçim oranı (%)')
    axes[1].legend(ncol=3, loc='upper center', bbox_to_anchor=(.5, 1.46), fontsize=8)
    fig.subplots_adjust(top=.75, bottom=.29)
    return fig


def intervals(e):
    fig, ax = style.axes(1)
    ax = ax[0]
    for i, (name, cohort) in enumerate(e['cohorts'].items()):
        pair = cohort['properties']['volume']['vs_llmprop']['V9_router']
        v, ci = pair['gain_percent'], pair['gain_percent_ci95']
        if ci is not None:
            ax.plot(ci, [i, i], color=PALETTE[1], linewidth=2)
        ax.scatter([v], [i], color=PALETTE[4], zorder=3)
    ax.set_yticks(range(len(e['cohorts'])), [n.replace('mp_', 'MP ').replace('jarvis_', 'JARVIS ').replace('composition_ood', 'OOD').replace('structural_stress', 'stres') for n in e['cohorts']], fontsize=9)
    ax.axvline(0, color=PALETTE[0], linestyle='--')
    ax.set_xlabel('LLM-Prop karşısında hacim MAE azalması (%)')
    fig.subplots_adjust(left=.22, top=.92, bottom=.2)
    return fig


def significance(e):
    rows = []
    for name, cohort in e['cohorts'].items():
        r = cohort['properties']['volume']['vs_llmprop']['V9_router']
        rows.append([name.replace('composition_ood', 'OOD').replace('structural_stress', 'stres'),
                     style.tr(r['gain_percent'], 2), style.ci_text(r['gain_percent_ci95']),
                     style.ptext(r['primary_cluster_paired_tests'].get('wilcoxon_p_holm'))])
    return style.table_figure(['Küme', 'MAE azalması %', 'Noktasal CI95', 'Holm-W p'], rows, [.30, .18, .32, .20])


def expert_table(e, domain):
    methods = ('llmprop', 'vector', 'hybrid', 'graph', 'hyde', 'structured', 'V9_router')
    rows = [[m, *[style.tr(e['cohorts'][domain+'_'+s]['properties']['volume']['metrics'][m]['MAE'], 2) for s in SUFFIXES]] for m in methods]
    return style.table_figure(['Yöntem', *LABELS], rows, [.34, .22, .22, .22])


def tail(e):
    rows = []
    for name, c in e['cohorts'].items():
        m = c['properties']['volume']['metrics']['V9_router']
        rows.append([name.replace('composition_ood', 'OOD').replace('structural_stress', 'stres'),
                     style.tr(m['MAE'], 2), style.tr(m['RMSE'], 2), style.tr(m['MedAE'], 2),
                     style.tr(m['RMSE']/m['MAE'], 2) if m['MAE'] else 'Tanımsız'])
    return style.table_figure(['Küme', 'MAE Å³', 'RMSE Å³', 'MedAE Å³', 'RMSE/MAE'], rows, [.32, .17, .17, .17, .17])


def data_chart(e):
    fig, ax = sketch()
    total = sum(c['rows'] for c in e['cohorts'].values())
    values = [sum(c['rows'] for n, c in e['cohorts'].items() if n.startswith(domain)) for domain in ('mp_', 'jarvis_')]
    ax.pie(values, labels=['Materials Project: '+str(values[0]), 'JARVIS: '+str(values[1])],
           colors=PALETTE[:2], wedgeprops={'width': .32, 'edgecolor': 'white'}, textprops={'color': '#111111', 'fontsize': 12})
    ax.text(0, 0, str(total)+'\nkristal', ha='center', va='center', fontsize=20, color='#111111', weight='bold')
    return fig


@dataclass
class Page:
    title: str
    caption: str
    narrative: str
    figure: object
    cover: bool = False
    kpis: object = None


def pages(e):
    n = sum(c['rows'] for c in e['cohorts'].values())
    gains = [c['properties']['volume']['vs_llmprop']['V9_router']['gain_percent'] for c in e['cohorts'].values()]
    wins = sum(g > 0 for g in gains)
    intro = 'LLM-Prop ve beş uzmanı aynı maskeli sorgu bilgisiyle karşılaştırdım. CIF tabanlı ölçeklemeyi ana modelden çıkardım; üç hedef için kristal bazında karar veren router kurdum.'
    result = [
      Page('Eşit Girdili Saf Metin RAG-Router', 'Ana modeli ek yapı bilgili referanslardan ayrı değerlendirdim.', intro,
           lambda:cards(['Ortak maskeleme', 'Beş uzman + LLM-Prop', 'Kristal bazında seçim', 'Kilitli değerlendirme'], arrows=True), True,
           [(str(n), 'değerlendirme kristali'), ('6', 'ayrı uzman'), ('3', 'hedef için seçici'), (str(wins)+'/6', 'hacim MAE azalması görülen küme')]),
      Page('Deneyden çıkardığım beş ana sonuç', 'Olumlu ve olumsuz sonuçları aynı karşılaştırmada tuttum.',
           f'Hacim MAE’sinde {wins} kümede azalma ölçtüm. Aralık %{style.tr(min(gains),2)} ile %{style.tr(max(gains),2)} arasındaydı. Bu aralığı genel başarı garantisi olarak yorumlamadım.',
           lambda:cards(['Ortak bilgi', 'Doğrudan hedef', 'Gerçek Hybrid', 'Üç seçici', 'Ayrı ablation'])),
      Page('Dört araştırma sorusu belirledim', 'Performansın yanında bilgi eşitliğini ve maliyeti de sorguladım.',
           'Uzman seçiminin tek uzmana ve sabit birleşime katkısını ölçtüm. Kazanımın hangi hedeflerde ve hangi dağılımlarda ortaya çıktığını ayrı raporladım.',
           lambda:cards(['1. Eşit bilgi mi?', '2. Hangi uzman?', '3. Hangi hedef?', '4. Hangi maliyet?'])),
      Page('Mimari değişimin nedenini açıkça kaydettim', 'Fizik ölçeklemesi ile saf metin deneyini ayırdım.',
           'V7/V8’deki ek yapı bilgisini ana modelin başarısı gibi sunmadım. V9’da CIF atom sayısı, hücre yoğunluğu ve yarıçap tabanlarını tahmin yolundan çıkardım.',
           lambda:cards(['V7 / V8', 'Girdi denetimi', 'Ortak maskeli metin', 'Saf uzmanlar', 'Donmuş V9'], arrows=True)),
      Page('Veri kapsamını iki kaynakta gösterdim', 'Aynı sabit kohortlarda değerlendirme yaptım.',
           'Mevcut yapı denetiminden geçen kimlikleri korudum. Kümeleri yeni bir başarı yüzdesi elde etmek için yeniden seçmedim. MP/JARVIS kapsamını retrospektif olarak tanımladım.', lambda:data_chart(e)),
      Page('Üç zorluk rejimini ayrı değerlendirdim', 'Standart, bileşim-OOD ve yapısal stres.',
           'Her rejimde aynı uzmanları ve donmuş politikayı kullandım. JARVIS tarafında mevcut protokolün yalnız hacim hedefini değerlendirdim; olmayan elektronik sonuçları üretmedim.',
           lambda:cards(['Standart', 'Bileşim-OOD', 'Yapısal stres'], ['Alışılmış dağılım', 'Farklı bileşim dağılımı', 'Karmaşık kaynak yapıları'])),
      Page('Tek bir ortak sorgu paketi kullandım', 'Ölçüm maskesini stopword temizliğinden önce güvenceye aldım.',
           'Ortak 888-token pencere kullandım. Eski LLM-Prop tahminini yalnız giriş tokenları aynıysa korudum; farklı kayıtlarda aynı resmi ağırlıklarla yeniledim. Element oranını yalnız görünür metinden çıkardım.',
           lambda:cards(['Resmi ön işleme', '[NUM] / [ANG]', 'Ortak görünür metin', 'Bütün uzmanlar'], arrows=True)),
      Page('Altı uzmanın görevini birbirinden ayırdım', 'Retrieval uzmanları kendi kanıt ve komşu kimliklerini kaydetti.',
           'Her uzman aynı sorgu bilgisini aldı. Retrieval tahminlerinde eğitim hedeflerini doğrudan kullandım; hedefi atom sayısına bölmedim veya hücre ölçeğiyle çarpmadım.', expert_cards),
      Page('Hybrid’i gerçek BM25 ve Dense ile kurdum', 'Kelime kanıtını anlamsal komşulukla birleştirdim.',
           'Token tabanlı BM25 ile maskeli yoğun vektör sıralamalarını RRF üzerinden birleştirdim. Element bileşim benzerliğini Hybrid’in içine gizlemedim.',
           lambda:cards(['Maskeli sorgu', 'BM25 + Dense', 'RRF sıralaması', 'Doğrudan hedef'], arrows=True)),
      Page('Element-Motif grafiğinin kapsamını belirttim', 'Düğüm ve kenarlar yalnız izinli ortak metinden geldi.',
           'Element, kristal sistemi, uzay grubu ve metinsel motif düğümlerinden eğitim malzemelerine komşuluk kurdum. Bu kanalı kapsamlı bir community GraphRAG okuyucusu olarak adlandırmadım.',
           lambda:cards(['Sorgu düğümleri', 'Ortak özellik düğümleri', 'TRAIN malzemeleri', 'Kanıt komşuları'], arrows=True)),
      Page('HyDE’yi yalnız maskeli girdiden ürettim', 'Eski ham-geometri hipotezlerini ana deneyde kullanmadım.',
           'Qwen’e yalnız ortak maskeli sorguyu verdim. Kısa hipotezleri toplu ürettim ve her yanıtı diske kaydettim. Varsayımsal hipotezi ölçülmüş hedef veya kanıt yerine koymadım.',
           lambda:cards(['Maskeli sorgu', 'Gerçek Qwen', 'Kısa maskeli hipotez', 'TRAIN araması'], arrows=True)),
      Page('Üç hedefte kristal bazında seçim yaptım', 'Sabit uzman ve sabit ortalama yalnız karşılaştırma modelleridir.',
           'Router’a ortak sorgu özellikleri, uzman tahminleri ve komşu güven sinyallerini verdim. Bir hedefte LLM-Prop’un sürekli seçilmesini gizlemedim veya zorla başka uzmana çevirmedim.',
           lambda:cards(['Sorgu + güven', 'Hacim seçicisi', 'Band-gap seçicisi', 'Direct/indirect seçicisi'])),
      Page('Tahminleri hedefleri açmadan kilitledim', 'Geliştirme verisi ile değerlendirme hedeflerini ayırdım.',
           'Validation/guard üzerinde modeli seçip dondurdum. Eski MP/JARVIS sonuçları mimari gelişiminde görüldüğü için bu değerlendirmeyi yeni bağımsız doğrulama olarak sunmadım.',
           lambda:cards(['Geliştirme', 'Politika kilidi', 'Etiketsiz tahmin', 'Tahmin SHA256', 'Ayrı puanlama'], arrows=True)),
    ]
    for domain, prefix in (('mp', 'MP'), ('jarvis', 'JARVIS')):
        for metric in ('MAE', 'RMSE', 'R2'):
            result.append(Page(prefix+' hacim '+('R²' if metric=='R2' else metric)+' sonuçlarını karşılaştırdım',
                'LLM-Prop, saf router ve önceden belirlenmiş sabit kontroller.',
                'Aynı kristallerde aynı ölçütü kullandım. Daha düşük hatayı ve yüksek R²’yi ayrı değerlendirdim; bir metrikteki kazanımı bütün metriklerde üstünlük olarak yorumlamadım.',
                lambda d=domain, m=metric:chart(e,d,'volume',m)))
    result += [
      Page('Hacim kazanımının belirsizliğini gösterdim', 'Eşleştirilmiş bileşim-grubu bootstrap, noktasal CI95.',
           'Kazanım yüzdesini güven aralığıyla birlikte gösterdim. Güven aralığını çoklu test düzeltmeli eşzamanlı aralık gibi sunmadım.', lambda:intervals(e)),
      Page('İstatistiksel testlerin yönünü kontrol ettim', 'Küçük p-değeri kötüleşme yönünde de oluşabilir.',
           'Wilcoxon ve paired-t testlerini grup ortalamalı hata farklarına uyguladım. AUC için ayrı permutation testi kullandım; bütün benzersiz karşılaştırmaları tek Holm ailesinde düzelttim.', lambda:significance(e)),
      Page('Band-gap MAE’sini bütün uzmanlarla sınadım', 'Her kristal için gerçek uzman seçimini değerlendirdim.',
           'Band-gap sonucunu otomatik olarak LLM-Prop’tan kopyalayan global bir politika kullanmadım. Nokta tahminlerini ve seçicinin gerçekten kullandığı uzmanları ayrı kaydettim.',lambda:chart(e,'mp','band_gap','MAE')),
      Page('Band-gap büyük hatalarını RMSE ile izledim', 'MAE ve RMSE aynı soruyu cevaplamaz.',
           'Büyük hatalara duyarlılığı RMSE ile inceledim. İyileşme bulunmayan kümeleri ve negatif R² gibi zayıflık göstergelerini sonuç dosyasında korudum.',lambda:chart(e,'mp','band_gap','RMSE')),
      Page('Direct/indirect ayrım gücünü AUC ile ölçtüm', 'ROC-AUC, doğruluk yüzdesi değildir.',
           'Ayrım gücünü AUC ile değerlendirdim. Seçici eğitiminde satır bazında uydurma bir AUC kaybı kullanmadım; olasılık hatası için Brier ölçütünü seçtim.',lambda:chart(e,'mp','is_gap_direct','ROC_AUC')),
      Page('Sınıflama olasılık hatasını ayrıca gösterdim', 'Brier azalması ile AUC artışını birbirine karıştırmadım.',
           'Router ve sabit birleşimi ayrı yöntemler olarak tuttum. Birinin başarısını diğerinin mekanizmasına atfetmedim.',lambda:chart(e,'mp','is_gap_direct','Brier')),
      Page('Hangi uzmanın ne zaman seçildiğini saydım', 'Hedef ve kohort bazında gerçek yönlendirme oranları.',
           'Seçilmeyen uzmanları da açıkça gösterdim. Bir kanalın mevcut koşuda seçilmemesini o yöntemin her problemde gereksiz olduğu şeklinde yorumlamadım.',lambda:routing(e)),
      Page('MP’de yapı ölçeklemesini ayrı ablation tuttum', 'Saf metin V9 ile ek yapı bilgili V7/V8 farklı bilgi bütçelerine sahiptir.',
           'V7/V8’i bağlam sağlayan ek girdili referans olarak gösterdim. Bu modelleri matematiksel üst sınır veya V9 ile eşit-girdili kontrol olarak sunmadım.',lambda:chart(e,'mp','volume','MAE',legacy=True)),
      Page('JARVIS’te aynı ablation ayrımını korudum', 'Ana iddiayı yalnız eşit sorgu bilgili yöntemlerden kurdum.',
           'Yapı ölçeklemesinin ek katkısını görebilmek için eski sonuçları korudum. Daha yüksek kazanım yüzdesi uğruna bilgi farkını gizlemedim.',lambda:chart(e,'jarvis','volume','MAE',legacy=True)),
      Page('Büyük hata duyarlılığını özetledim', 'RMSE/MAE oranı boyutsuz bir özet göstergedir.',
           'MAE, RMSE ve medyan hatayı birlikte değerlendirdim. Bu oranı P95/P99 veya bireysel hata kuyruğu analizi olarak adlandırmadım.',lambda:tail(e)),
      Page('Sonraki adımları beş başlıkta sıraladım', 'Yeni mimari kararlarını mevcut testlere göre sessizce değiştirmeyeceğim.',
           'Önce mevcut modeli ve sonuçları korumayı, sonra hataları geliştirme verisinde incelemeyi planladım. Yeni doğrulamayı ayrı bir protokol ve gerçekten yeni veriyle yapacağım.',
           lambda:cards(['1. Arşiv', '2. Hata analizi', '3. Maliyet', '4. Protokol kilidi', '5. Yeni doğrulama'], arrows=True))]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()
    if args.dpi < 300:
        raise ValueError('Publication figures require at least 300 DPI.')
    evaluation_path = OUT / 'evaluation.json'
    evaluation = style.read(evaluation_path)
    commit = style.read(OUT / 'score_commit.json')
    if commit['artifacts'][str(evaluation_path)] != style.sha(evaluation_path):
        raise ValueError('Completed V9 score checksum mismatch.')
    if evaluation.get('status') != 'completed_retrospective_equal_query_evaluation':
        raise ValueError('Only completed real V9 results can be rendered.')
    plan = pages(evaluation)
    fonts, family = style.register_fonts()
    style.configure_plots(family)
    assets = OUT / 'pdf'
    figures = assets / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    definition = {'evaluation_sha256': style.sha(evaluation_path), 'renderer': style.sha(__file__),
                  'style': style.sha(ROOT / 'generate_final_pdf_report.py'), 'fonts': {str(p):style.sha(p) for p in fonts},
                  'dpi': args.dpi, 'pages':len(plan), 'palette':list(PALETTE)}
    signature = hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()
    images = [style.export_figure(page, i, figures, signature, args.dpi) for i,page in enumerate(plan,1)]
    temporary = assets / 'report.tmp.pdf'
    pdf = canvas.Canvas(str(temporary), pagesize=(960,540), pageCompression=1)
    pdf.setTitle('Eşit Girdili Saf Metin RAG-Router: Kristal Özellik Tahmini')
    pdf.setAuthor('Akif Emre Çakıcı')
    for i, (page, image) in enumerate(zip(plan,images),1):
        pdf.setFillColor(HexColor('#FFFFFF'))
        pdf.rect(0,0,960,540,fill=1,stroke=0)
        style.draw_text(pdf,page.title,40,505,880,52,font_size=21,bold=True)
        if page.cover:
            style.draw_text(pdf,page.narrative,44,444,872,65,font_size=11.5)
            pdf.drawImage(str(image),40,183,width=880,height=180,preserveAspectRatio=True,anchor='c',mask='auto')
            style.draw_text(pdf,page.caption,40,160,880,40,font_size=10.2,align=1)
            style.draw_cards(pdf,page.kpis)
        else:
            pdf.drawImage(str(image),40,215,width=880,height=255,preserveAspectRatio=True,anchor='c',mask='auto')
            style.draw_text(pdf,page.caption,40,196,880,31,font_size=10.2,align=1)
            style.draw_text(pdf,page.narrative,44,151,872,113,font_size=11.5)
        pdf.showPage()
        print(f'[PDF] {i}/{len(plan)}',flush=True)
    pdf.save()
    qa = style.verify_and_preview(temporary,assets/'previews',len(plan),90)
    if style.sha(evaluation_path) != definition['evaluation_sha256']:
        raise ValueError('Evaluation changed while rendering; prior PDF preserved.')
    destination = HOME / 'Kristal_LLMProp_Router_Raporu.pdf'
    if destination.exists():
        backup = assets / ('previous_'+style.sha(destination)[:12]+'.pdf')
        if not backup.exists():
            shutil.copyfile(destination,backup)
    temporary.replace(destination)
    style.save(assets/'manifest.json', {'definition':definition,'qa':qa,'pdf_sha256':style.sha(destination),
        'output':str(destination),'no_new_model_or_statistics_runs':True,'headers_footers':False,
        'text_color':'#111111','manual_visual_review':'Preview PNGs are generated; automated QA does not replace human visual review.'})
    print('[PDF complete] '+str(destination),flush=True)


if __name__ == '__main__':
    main()
