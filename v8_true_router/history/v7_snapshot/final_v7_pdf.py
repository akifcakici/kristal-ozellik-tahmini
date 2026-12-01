"""Render completed V7 JSON only. No research/model modules are imported."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import textwrap
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
import generate_final_pdf_report as style

ROOT = Path(__file__).resolve().parent
METHODS = ('LLM_Prop', 'matched_no_rag_control', 'V7_Router')
NAMES = ('LLM-Prop', 'Eş-girdili kontrol', 'Seçici RAG-Router')
COLORS = (style.SLATE, style.ORANGE, style.GREEN)
COHORTS = ('standard', 'composition_ood', 'structural_stress')
LABELS = ('Standart', 'Bileşim-OOD', 'Yapısal stres')


def chart(evaluation, domain, prop, metric):
    fig, axes = style.axes(3)
    unit = '' if metric in ('R2', 'ROC_AUC') else 'eV' if prop == 'band_gap' else 'Å³' if prop == 'volume' else ''
    for ax, cohort, label in zip(axes, COHORTS, LABELS):
        record = evaluation['cohorts'][domain + '_' + cohort]
        values = record['properties'][prop]['point_metrics']
        heights = [values[m][metric] for m in METHODS]
        bars = ax.bar(range(3), heights, color=COLORS, width=.62)
        ax.set_xticks(range(3), ['LLM-Prop', 'Eş-girdili\nkontrol', 'Seçici\nRAG-Router'], fontsize=9)
        ax.set_title(label + ' | N=' + str(record['rows']))
        label_metric = 'R²' if metric == 'R2' else 'ROC-AUC' if metric == 'ROC_AUC' else metric
        style.style_axis(ax, label_metric + (' (' + unit + ')' if unit else ''))
        digits = 6 if prop == 'band_gap' or metric == 'ROC_AUC' else 4 if metric == 'R2' else 2
        style.label_bars(ax, bars, lambda v: style.tr(v, digits), size=8.8 if digits == 6 else 9)
        if metric == 'ROC_AUC':
            ax.set_ylim(0, 1.12)
        if metric == 'R2':
            ax.axhline(0, color=style.SLATE, linewidth=.7)
            ax.yaxis.set_major_formatter(style.FuncFormatter(lambda v, _: style.tr(v, 2)))
    return fig


def significance(evaluation, prop, domain=None):
    rows = []
    for key, cohort in evaluation['cohorts'].items():
        if prop not in cohort['properties'] or (domain and not key.startswith(domain + '_')):
            continue
        stat = cohort['properties'][prop]['statistics']['V7_Router_vs_matched_no_rag_control']
        if prop == 'is_gap_direct':
            effect = stat['challenger']['ROC_AUC'] - stat['baseline']['ROC_AUC']
            interval = stat['improvement_ci95']['ROC_AUC']
            p = stat['auc_paired_cluster_permutation_p_holm']
        else:
            effect, interval = stat['gain_percent'], stat['gain_percent_ci95']
            p = stat['primary_cluster_paired_tests']['wilcoxon_p_holm']
        rows.append([key.replace('composition_ood', 'OOD').replace('structural_stress', 'stres'),
            style.tr(effect, 3), style.ci_text(interval), style.ptext(p)])
    return style.table_figure(['Küme', 'AUC farkı' if prop == 'is_gap_direct' else 'MAE kazanımı (%)',
                               'Noktasal CI95', 'Holm p'], rows, [.32, .20, .30, .18])


def routing(evaluation):
    rows = []
    for key, cohort in evaluation['cohorts'].items():
        if not key.startswith('mp_'):
            continue
        for prop in ('band_gap', 'is_gap_direct'):
            decision = cohort['decisions']['V7_Router::' + prop]
            rows.append([key.replace('mp_', '').replace('composition_ood', 'OOD').replace('structural_stress', 'stres'),
                         'Band-gap' if prop == 'band_gap' else 'Direct/Indirect',
                         str(decision['routed']), str(decision['rows']),
                         style.tr(100 * decision['routed'] / decision['rows'], 1) + '%'])
    return style.table_figure(['Küme', 'Hedef', 'Değişen', 'Toplam', 'Yönlendirme'], rows, [.24, .24, .16, .16, .20])


BURGUNDY = '#7F454D'
PALETTE = (style.SLATE, style.ORANGE, style.GREEN, style.PURPLE, BURGUNDY)
PDF_VERSION = 'v7-expanded-evaluation-only-27-pages-review-3-method-name'


def metric(e, key, prop, method, name):
    return e['cohorts'][key]['properties'][prop]['point_metrics'][method][name]


def contrast(e, key, prop):
    return e['cohorts'][key]['properties'][prop]['statistics']['V7_Router_vs_matched_no_rag_control']


def sketch():
    fig, ax = plt.subplots(figsize=(12.2, 3.55))
    fig.subplots_adjust(left=.012, right=.988, bottom=.035, top=.965)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    return fig, ax


def box(ax, x, y, w, h, title, body='', number=None, edge=None, title_size=12, body_size=10.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=.008,rounding_size=.014',
        facecolor=style.CARD, edgecolor=edge or style.LINE, linewidth=1.35, transform=ax.transAxes))
    prefix = '' if number is None else str(number) + '. '
    ax.text(x+w/2, y+h*.76, textwrap.fill(prefix+title, max(15, int(w*100))),
        ha='center', va='center', color=style.BLACK, weight='bold', fontsize=title_size, transform=ax.transAxes)
    if body:
        ax.text(x+w/2, y+h*.35, textwrap.fill(body, max(16, int(w*105))),
            ha='center', va='center', color=style.BLACK, fontsize=body_size, transform=ax.transAxes, linespacing=1.3)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=14,
        color=style.SLATE, linewidth=1.1, transform=ax.transAxes))


def numbered_questions():
    fig, ax = sketch()
    items = [('Komşu bilgisi katkı sağladı mı?', 'Router ile aynı sorgu girdilerini alan kontrolü karşılaştırdım.'),
             ('Hangi hedefe hangi uzman?', 'Hacim ölçeğini elektronik özelliklerden ayırdım.'),
             ('Hangi rejimde ne oldu?', 'Standart, bileşim-OOD ve yapısal stres sonuçlarını ayrı ölçtüm.'),
             ('Ne kadarını yönlendirdim?', 'Aktif politika ile gerçek satır kapsamını birbirinden ayırdım.')]
    for i, (title, body) in enumerate(items):
        box(ax, .015+(i%2)*.505, .525-(i//2)*.505, .47, .43,
            title, body, i+1, PALETTE[i], 12, 10.6)
    return fig


def horizontal_cards(items, numbered=True, connect=True):
    fig, ax = sketch()
    n = len(items)
    gap = .023
    width = (.97-gap*(n-1))/n
    for i, (title, body) in enumerate(items):
        x = .015+i*(width+gap)
        box(ax, x, .18, width, .66, title, body, i+1 if numbered else None,
            PALETTE[i % len(PALETTE)], 11.2 if n == 5 else 12, 10.2)
        if connect and i < n-1:
            arrow(ax, (x+width+.004, .51), (x+width+gap-.004, .51))
    return fig


def history():
    return horizontal_cards([
        ('İlk benchmark', 'Temel tahmini ve uzman ailelerini karşılaştırdım.'),
        ('V3: OOD aktarımı', 'Komşu güveni ve ölçek aktarımını sorguladım.'),
        ('V4 / V6: fizik', 'Atom-başı hacmi ve eş-girdili kontrolü kurdum.'),
        ('V7: seçici elektronik', 'Elektronik uzmanı ayırıp güven kapısını ölçtüm.')])


def donuts(e):
    fig, axes = style.axes(2)
    handles = None
    for ax, domain, title in zip(axes, ('mp', 'jarvis'), ('Materials Project', 'JARVIS-DFT')):
        counts = [e['cohorts'][domain+'_'+c]['rows'] for c in COHORTS]
        wedges, _ = ax.pie(counts, labels=[str(n) for n in counts], labeldistance=1.10,
            colors=(style.SLATE, style.GREEN, style.PURPLE), startangle=90,
            wedgeprops={'width':.31, 'edgecolor':style.WHITE},
            textprops={'color':style.BLACK,'fontsize':12,'weight':'bold'})
        handles = wedges
        ax.text(0, 0, style.tr(sum(counts), 0)+'\nkristal', ha='center', va='center', color=style.BLACK,
                fontsize=18, weight='bold')
        ax.set_title(title, fontsize=13, pad=8)
    fig.legend(handles, LABELS, loc='lower center', bbox_to_anchor=(.5,.015),
               ncol=3, fontsize=10.5, labelcolor=style.BLACK)
    fig.subplots_adjust(left=.10,right=.90,bottom=.17,top=.88,wspace=.60)
    return fig


def regime_table(e):
    rows = [[label, meaning, str(e['cohorts']['mp_'+c]['rows']), str(e['cohorts']['jarvis_'+c]['rows'])]
        for c, label, meaning in zip(COHORTS, LABELS,
            ('Eğitim bileşimleriyle ilişkili mevcut standart kohort',
             'Bileşim dağılımının kaydığı önceden belirlenmiş kohort',
             'Önceden belirlenmiş büyük/karmaşık yapı stres kohortu'))]
    return style.table_figure(['Rejim', 'Kullandığım mevcut tanım', 'MP N', 'JARVIS N'], rows, [.18,.50,.16,.16])


def expert_cards():
    fig, ax = sketch()
    items = [('LLM-Prop', 'Donmuş LLM-Prop tahminini başlangıç noktası aldım.'),
        ('Vector RAG', 'Metin benzerliğiyle ilgili eğitim komşularını seçtim.'),
        ('ElementGraph', 'Element bileşimi üzerinden kimyasal benzerlik kurdum.'),
        ('Qwen + HyDE', 'Yapısal hipotezlerden gelen komşu adaylarını kullandım.'),
        ('Eş-girdili kontrol', 'Aynı sorgu özelliklerini verdim; komşu bilgisi eklemedim.')]
    for i, (name, body) in enumerate(items):
        y = .82-i*.185
        ax.add_patch(FancyBboxPatch((.02,y),.96,.145,boxstyle='round,pad=.005,rounding_size=.012',
            facecolor=style.CARD,edgecolor=PALETTE[i],linewidth=1.3,transform=ax.transAxes))
        ax.text(.15,y+.072,name,ha='center',va='center',fontsize=12,weight='bold',color=style.BLACK,transform=ax.transAxes)
        ax.text(.325,y+.072,body,ha='left',va='center',fontsize=10.4,color=style.BLACK,transform=ax.transAxes)
    return fig


def lock_flow():
    fig, ax = sketch()
    items = [('Girdi denetimi', 'Mevcut yapı kararlarını korudum.'),
             ('Validation / guard', 'Uzman ve güven kapısını seçtim.'),
             ('Politika kilidi', 'Parametreleri dondurdum.'),
             ('Tüm tahminler', 'Kohort satırlarını aynı tuttum.'),
             ('SHA256 kilidi', 'Tahminleri puanlama öncesi kilitledim.'),
             ('Etiket / puanlama', 'Kayıtlı etiketlerle sonradan ölçtüm.')]
    coords = [(.02,.55),(.35,.55),(.68,.55),(.02,.04),(.35,.04),(.68,.04)]
    for i, ((title, body),(x,y)) in enumerate(zip(items,coords)):
        box(ax,x,y,.30,.36,title,body,i+1,PALETTE[i%5],11.8,10)
    arrow(ax,(.325,.73),(.345,.73)); arrow(ax,(.655,.73),(.675,.73))
    arrow(ax,(.83,.54),(.83,.47)); arrow(ax,(.83,.47),(.17,.47)); arrow(ax,(.17,.47),(.17,.405))
    arrow(ax,(.325,.22),(.345,.22)); arrow(ax,(.655,.22),(.675,.22))
    return fig


def risks():
    fig, ax = sketch()
    items = [('Toplam hücre ölçeği', 'Farklı atom sayısında ham hacim aktarımı riskini ele aldım.'),
             ('Bileşim / semantik destek', 'OOD’de komşu benzerliğinin ve kapsamının değişebileceğini düşündüm.'),
             ('Kapı ve belirsizlik', 'Katı veya güvensiz yönlendirmeyi ölçülmesi gereken risk olarak ayırdım.'),
             ('Hedefin fiziksel türü', 'Extensive hacim ile intensive elektronik hedefleri ayrı modelledim.')]
    for i,(title,body) in enumerate(items):
        box(ax,.015+(i%2)*.505,.525-(i//2)*.505,.47,.43,title,body,i+1,BURGUNDY,12,10.4)
    return fig


def volume_arch():
    return horizontal_cards([
        ('Ortak hacim girdileri', 'Metin, atom/radyus ve sorgu vektörlerini korudum.'),
        ('Donmuş V6 uzmanı', 'Eğitim komşusunu atom-başı/göreli ölçekte aktardım.'),
        ('Geliştirme koruması', 'Düzeltme sınırını katlama dışı tahminler ve guard ile seçtim.'),
        ('Router hacim tahmini', 'MAE ve RMSE sonuçlarını birlikte değerlendirdim.')])


def electronic_arch():
    return horizontal_cards([
        ('Elektronik ortak girdiler', 'Bileşim, elektronik element özellikleri ve simetriyi verdim.'),
        ('Yerel eğitim komşusu', 'Önbellekteki adayları yakınlık/uyumla süzdüm.'),
        ('Güven kapısı', 'Benzerlik, uzay grubu ve hedef dağılımı desteğini kullandım.'),
        ('Seçici karışım', 'Yerel öneriyi temel tahminle harmanladım.')])


def matched_arch():
    fig, ax = sketch()
    box(ax,.02,.31,.26,.43,'Aynı sorgu bilgisi','Hedefe uygun ortak fizik/elektronik girdileri kullandım.',edge=style.SLATE)
    box(ax,.39,.57,.26,.32,'RAG’siz kontrol','Komşu kanalı vermedim.',edge=style.ORANGE)
    box(ax,.39,.10,.26,.32,'Seçici RAG-Router','Ortak girdilere yerel komşu ve güven kapısı ekledim.',edge=style.GREEN)
    box(ax,.76,.31,.22,.43,'Aynı değerlendirme','Aynı satır, aynı hedef ve eşleştirilmiş metrikleri kullandım.',edge=style.PURPLE)
    arrow(ax,(.285,.58),(.385,.73)); arrow(ax,(.285,.43),(.385,.26))
    arrow(ax,(.655,.73),(.755,.58)); arrow(ax,(.655,.26),(.755,.43))
    return fig


def volume_forest(e):
    fig,(ax,) = style.axes()
    records = [(key,contrast(e,key,'volume')) for key in e['cohorts']]
    y = np.arange(len(records))
    for i,(key,stat) in enumerate(records):
        value, interval = stat['gain_percent'],stat['gain_percent_ci95']
        if value is not None and interval is not None:
            ax.plot(interval,[i,i],color=style.GREEN,lw=2)
            ax.scatter([value],[i],color=style.BLACK,s=35,zorder=3)
        ax.text(1.04,i,style.ptext(stat['primary_cluster_paired_tests']['wilcoxon_p_holm']),
                transform=ax.get_yaxis_transform(),ha='left',va='center',fontsize=9.4,color=style.BLACK)
    ax.axvline(0,color=style.SLATE,lw=.9)
    human = {'mp_standard':'MP / Standart', 'mp_composition_ood':'MP / Bileşim-OOD',
             'mp_structural_stress':'MP / Yapısal stres', 'jarvis_standard':'JARVIS / Standart',
             'jarvis_composition_ood':'JARVIS / Bileşim-OOD', 'jarvis_structural_stress':'JARVIS / Yapısal stres'}
    ax.set_yticks(y,[human[key] for key,_ in records],fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel('Eş-girdili kontrole göre hacim MAE kazanımı (%)')
    ax.grid(axis='x',color=style.LINE,lw=.55)
    fig.text(.80,.95,'Holm-Wilcoxon p',color=style.BLACK,fontsize=10,weight='bold')
    fig.subplots_adjust(left=.21,right=.77,bottom=.20,top=.90)
    return fig


def electronic_intervals(e):
    fig,axes = style.axes(2)
    for ax,prop,title in zip(axes,('band_gap','is_gap_direct'),('Band-gap MAE kazanımı (%)','Direct/indirect AUC farkı')):
        annotations=[]
        for i,c in enumerate(COHORTS):
            stat = contrast(e,'mp_'+c,prop)
            value = stat['gain_percent'] if prop=='band_gap' else stat['challenger']['ROC_AUC']-stat['baseline']['ROC_AUC']
            limits = stat['gain_percent_ci95'] if prop=='band_gap' else stat['improvement_ci95']['ROC_AUC']
            if limits is not None:
                ax.plot(limits,[i,i],color=style.PURPLE,lw=2)
                ax.scatter([value],[i],color=style.BLACK,s=34,zorder=3)
            p=(stat['primary_cluster_paired_tests']['wilcoxon_p_holm'] if prop=='band_gap'
               else stat['auc_paired_cluster_permutation_p_holm'])
            annotations.append('p='+style.ptext(p))
        ax.axvline(0,color=style.SLATE,lw=.8)
        ax.set_yticks(range(3),LABELS,fontsize=9)
        ax.invert_yaxis(); ax.set_xlabel(title,fontsize=10)
        ax.grid(axis='x',color=style.LINE,lw=.55)
        lo,hi=ax.get_xlim(); span=max(hi-lo,.01)
        ax.set_xlim(lo,hi+span*.42)
        for i,text in enumerate(annotations):
            ax.text(.985,i,text,transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=8.9,color=style.BLACK)
        ax.set_title('Holm-Wilcoxon p' if prop=='band_gap' else 'Holm-permütasyon p',fontsize=10)
    fig.subplots_adjust(left=.12,right=.98,bottom=.23,top=.94,wspace=.45)
    return fig


def routing_chart(e):
    fig,(ax,) = style.axes()
    x=np.arange(3)
    for j,(prop,color,label) in enumerate((('band_gap',style.PURPLE,'Band-gap'),('is_gap_direct',style.GREEN,'Direct/Indirect'))):
        decisions=[e['cohorts']['mp_'+c]['decisions']['V7_Router::'+prop] for c in COHORTS]
        values=[100*d['routed']/d['rows'] for d in decisions]
        bars=ax.bar(x+(j-.5)*.30,values,.28,color=color,label=label)
        for bar,d in zip(bars,decisions):
            ax.annotate(str(d['routed'])+'/'+str(d['rows']),(bar.get_x()+bar.get_width()/2,bar.get_height()),
                xytext=(0,5),textcoords='offset points',ha='center',fontsize=10,color=style.BLACK)
    ax.set_xticks(x,LABELS); ax.set_ylabel('Gerçekten değişen satırlar (%)')
    ax.set_ylim(0,max(8,max(p.get_height() for p in ax.patches)*1.35))
    ax.legend(loc='upper right',fontsize=10); style.style_axis(ax)
    return fig


def tail_sensitivity(e):
    fig,axes=style.axes(2)
    keys=list(e['cohorts'])
    rows=[]
    ratio1=[]; ratio2=[]
    human = {'mp_standard':'MP / Standart', 'mp_composition_ood':'MP / Bileşim-OOD',
             'mp_structural_stress':'MP / Yapısal stres', 'jarvis_standard':'JARVIS / Standart',
             'jarvis_composition_ood':'JARVIS / Bileşim-OOD', 'jarvis_structural_stress':'JARVIS / Yapısal stres'}
    for key in keys:
        m=e['cohorts'][key]['properties']['volume']['point_metrics']['V7_Router']
        rows.append([human[key],
                     style.tr(m['MAE'],2),style.tr(m['MedAE'],2),style.tr(m['RMSE'],2)])
        ratio1.append(m['RMSE']/m['MAE'] if m['MAE'] else np.nan)
        ratio2.append(m['MAE']/m['MedAE'] if m['MedAE'] else np.nan)
    axes[0].set_axis_off()
    table=axes[0].table(cellText=rows,colLabels=['Küme','MAE (Å³)','MedAE (Å³)','RMSE (Å³)'],cellLoc='center',
                         colWidths=[.46,.18,.18,.18],bbox=[-.06,.05,1.14,.90])
    table.auto_set_font_size(False); table.set_fontsize(9)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor(style.LINE); cell.set_facecolor(style.CARD if r==0 else style.WHITE)
        cell.get_text().set_color(style.BLACK)
        if r==0:cell.get_text().set_weight('bold')
    ax=axes[1]; x=np.arange(len(keys))
    ax.scatter(x-.07,ratio1,marker='o',color=style.PURPLE,label='RMSE / MAE',s=44,zorder=3)
    ax.scatter(x+.07,ratio2,marker='s',color=style.ORANGE,label='MAE / MedAE',s=42,zorder=3)
    ax.set_xticks(x,['MP\nStandart','MP\nOOD','MP\nStres','JARVIS\nStandart','JARVIS\nOOD','JARVIS\nStres'],fontsize=8.8)
    ax.set_ylabel('Oran (boyutsuz)')
    ax.set_ylim(bottom=0)
    ax.legend(loc='upper right',fontsize=9); style.style_axis(ax)
    fig.subplots_adjust(left=.055,right=.985,bottom=.26,top=.96,wspace=.34)
    return fig


def future_timeline():
    fig, ax = sketch()
    positions = np.linspace(.075,.925,5)
    y = .76
    ax.plot([positions[0],positions[-1]],[y,y],color=style.SLATE,lw=1.1,
            transform=ax.transAxes,zorder=1)
    items = [('Kilitli arşiv','Politika ve sonuçları koruyacağım.'),
             ('Yeni doğrulama','Yeni veri protokolünü önceden kaydedeceğim.'),
             ('Kuyruk riski','Uç hacim hatalarını ayrı inceleyeceğim.'),
             ('Elektronik kapsam','Yeni elektronik uzmanları ayrı sınayacağım.'),
             ('Makaleye aktarım','Kod, tablo ve sınırlamaları birlikte sunacağım.')]
    for i,(x,(title,body)) in enumerate(zip(positions,items)):
        ax.scatter([x],[y],s=575,facecolors=style.CARD,edgecolors=PALETTE[i],
                   linewidths=1.7,transform=ax.transAxes,zorder=3)
        ax.text(x,y,str(i+1),ha='center',va='center',fontsize=14,weight='bold',
                color=style.BLACK,transform=ax.transAxes,zorder=4)
        ax.text(x,.51,textwrap.fill(title,19),ha='center',va='center',fontsize=11.2,
                weight='bold',color=style.BLACK,transform=ax.transAxes)
        ax.text(x,.24,textwrap.fill(body,21),ha='center',va='center',fontsize=10,
                color=style.BLACK,linespacing=1.25,transform=ax.transAxes)
    return fig


def findings(e):
    gains=[contrast(e,k,'volume')['gain_percent'] for k in e['cohorts']]
    control=metric(e,'mp_standard','volume','matched_no_rag_control','MAE')
    router=metric(e,'mp_standard','volume','V7_Router','MAE')
    rmse=metric(e,'mp_standard','volume','V7_Router','RMSE')
    return horizontal_cards([
        ('Altı hacim kümesi', 'Kontrole göre MAE’yi %'+style.tr(min(gains),2)+' ile %'+style.tr(max(gains),2)+' azalttım.'),
        ('Kontrol ötesi katkı', 'MP Standard’da '+style.tr(control,2)+' yerine '+style.tr(router,2)+' Å³ MAE ölçtüm.'),
        ('Büyük hata sınırı', 'Standard RMSE’si '+style.tr(rmse,2)+' Å³ kaldı; hedef 165,05’ti.'),
        ('Seçici band-gap', '105/1.999 kayıt yönlendi; fark anlamlı değildi.'),
        ('Elektronik sınır', 'AUC’de üç MP kümesinde kontrolün gerisinde kaldım.')],connect=False)


def expanded_pages(e):
    P=style.Page
    total=sum(c['rows'] for c in e['cohorts'].values())
    mp_total=sum(c['rows'] for k,c in e['cohorts'].items() if k.startswith('mp_'))
    bg=sum(c['decisions'].get('V7_Router::band_gap',{}).get('routed',0) for c in e['cohorts'].values())
    gains=[contrast(e,k,'volume')['gain_percent'] for k in e['cohorts']]
    mp_gains=[contrast(e,'mp_'+c,'volume')['gain_percent'] for c in COHORTS]
    j_gains=[contrast(e,'jarvis_'+c,'volume')['gain_percent'] for c in COHORTS]
    m=lambda method,name: metric(e,'mp_standard','volume',method,name)
    cards=((style.tr(min(gains),2)+' - '+style.tr(max(gains),2)+'%','Kontrole göre hacim MAE kazanımı'),
           (style.tr(m('matched_no_rag_control','MAE'),2)+' → '+style.tr(m('V7_Router','MAE'),2),'MP Standard: MAE (Å³)'),
           (style.tr(total,0),'Değerlendirme kaydı'),
           (str(bg)+' / '+style.tr(mp_total,0),'Band-gap kapsamı: %'+style.tr(100*bg/mp_total,2)))
    common_note=('Model ve eşik seçimini 566 validation ve 282 guard kaydıyla yaptım. Mimariyi geliştirirken '
        'MP/JARVIS sonuçlarını daha önce gördüğüm için bu karşılaştırmayı yeni bağımsız bir kör test olarak '
        'değerlendirmedim. Girdileri gevşetilmiş yapılardan türettim; hedef, kaynak hücrenin özelliğidir. '
        'Kontrol karşılaştırmasını komşu kanallarının katkısına destek olarak yorumladım.')
    plan=[
        P('Fizik Bilgili Seçici RAG-Router','Komşu bilgisinin hacim katkısını aynı girdilerle karşılaştırdım.',
          'MP Standard’da hacim MAE’sini LLM-Prop’un '+style.tr(m('LLM_Prop','MAE'),2)+' Å³ değerinden '
          +style.tr(m('V7_Router','MAE'),2)+' Å³’e indirdim. Eş-girdili kontrol '+style.tr(m('matched_no_rag_control','MAE'),2)
          +' Å³ verdi. Hacimdeki bu katkıyı, elektronik hedeflerdeki daha sınırlı sonuçlardan ayrı değerlendirdim.',
          lambda:style.flow(['Kristal girdisi','LLM-Prop','Uzman kanalları','Seçici yönlendirme','Eş-girdili karşılaştırma'],
                            [style.SLATE,style.ORANGE,style.GREEN,style.PURPLE,style.BLACK]),cards,True),
        P('Deneyden çıkardığım beş ana sonuç','Hacimdeki kazanımı ve elektronik hedeflerin sınırını birlikte değerlendirdim.',
          'Altı hacim kümesinde de kontrolün altında MAE ölçtüm. Ancak MP Standard RMSE hedefini sağlayamadım. '
          'Band-gap’teki küçük değişim Holm sonrasında anlamlı değildi; direct/indirect ayrımında kontrol daha iyi AUC verdi.',
          lambda:findings(e),cards,True),
        P('Araştırmayı dört soruya odakladım','Aynı girdiler, farklı uzmanlar ve üç zorluk rejimi.',
          'Komşu bilgisinin ek katkısını, hedefe uygun uzman tasarımını, dağılım değişimini ve yönlendirme '
          'kapsamını birlikte ele aldım. Her soruyu aynı değerlendirme satırları üzerinde karşılaştırdım.',numbered_questions),
        P('İlk benchmark’tan seçici V7 mimarisine','Hacim ölçeği ve elektronik güven kapısı için farklı çözümler geliştirdim.',
          'İlk benchmark’tan sonra OOD aktarımına odaklandım. V4/V6’da hacim ölçeklemesini ve eş-girdili '
          'kontrolü ekledim; V7’de band-gap ile direct/indirect için ayrı bir yerel uzman kurdum.',history),
        P('İki kaynaktan '+style.tr(total,0)+' kristali değerlendirdim','Yapı denetimi sonrasında kalan gerçek örneklem büyüklükleri.',
          'MP’de üç, JARVIS’te üç kohort kullandım. Model karşılaştırmalarını kaynak ve rejim bazında '
          'ayrı raporladım; her model aynı kohortun aynı satırları üzerinde değerlendirildi.',lambda:donuts(e)),
        P('Standart, bileşim-OOD ve yapısal stres','Kaynaklara özgü girdi ölçütleriyle üç farklı sınama rejimi kurdum.',
          'Kohortları girdi özellikleriyle önceden tanımladım. MP ve JARVIS’te aynı rejim adının aynı '
          'dağılımı ifade etmediğini dikkate alarak kaynakları ayrı değerlendirdim.',lambda:regime_table(e)),
        P('Beş bileşenin görevini birbirinden ayırdım','Temel tahmin, üç komşu kanalı ve karşılaştırma kontrolü.',
          'LLM-Prop’u başlangıç aldım. Semantik, element-bileşim ve HyDE kaynaklı adaylardan komşu bilgisi '
          'elde ettim. Kontrol modeline aynı sorgu özelliklerini verdim; komşu bilgisini eklemedim.',expert_cards),
        P('Model seçimi ile puanlamayı ayırdım','Geliştirme kümelerinden politika kilidine, ardından değerlendirmeye geçtim.',
          'Model ve kapı seçimini validation/guard üzerinde yaptım. Değerlendirme tahminlerinin tamamını '
          'SHA256 ile kilitledikten sonra hedeflerle karşılaştırdım. Yapı denetimi kararlarını bu sırada korudum.',lock_flow),
        P('OOD’deki duraksamayı dört tasarım riskiyle ele aldım','Ölçek, komşu desteği, güven kapısı ve hedefin fiziksel türü.',
          'Bu dört başlığı sonraki sürümlerde farklı tasarım değişiklikleriyle ele aldım. Mevcut '
          'karşılaştırma toplam model etkisini ölçüyor; tek tek mekanizmaların etkisini tamamen ayırmıyor.',risks),
        P('Hacim bilgisini kristalin ölçeğine uyarladım','Donmuş V6 uzmanına geliştirme verisinde seçilen düzeltme sınırını ekledim.',
          'Eğitim komşularının hacmini atom-başı ve göreli ölçekte kullandım. Aykırı düzeltmeleri '
          'sınırlayan kuralı katlama dışı validation tahminleri ve guard ile seçtim.',volume_arch),
        P('Elektronik özellikler için ayrı bir güven kapısı kurdum','Hacim ölçeklemesi yerine elektronik bileşim, simetri ve yerel uyum kullandım.',
          'Band-gap ve direct/indirect için atom sayısı ya da toplam hacim ölçeklemesi kullanmadım. '
          'Komşu değerlerinin uyumunu ve benzerlik desteğini yeterli bulduğum kayıtları yönlendirdim.',electronic_arch),
        P('Komşu katkısını aynı sorgu girdileriyle karşılaştırdım','Karşılaştırmanın yöntemsel kapsamı.',common_note,matched_arch),
        P('MP’de hacim MAE’sini kontrole göre %'+style.tr(min(mp_gains),1)+' - %'+style.tr(max(mp_gains),1)+' azalttım',
          'MAE, Å³; aynı satırlar ve aynı sorgu girdileriyle karşılaştırma.',
          'Standard, OOD ve stres kümelerinde kontrole göre sırasıyla %'+style.tr(mp_gains[0],2)+', %'+style.tr(mp_gains[1],2)
          +' ve %'+style.tr(mp_gains[2],2)+' MAE azalması ölçtüm. Üç karşılaştırmada da Holm-düzeltilmiş mutlak hata farkı anlamlıydı.',
          lambda:chart(e,'mp','volume','MAE')),
        P('MP Standard’da RMSE hedefini sağlayamadım','MAE azalırken RMSE '+style.tr(m('V7_Router','RMSE'),2)+' Å³ oldu.',
          'Router ile '+style.tr(m('V7_Router','RMSE'),2)+' Å³, LLM-Prop ile '+style.tr(m('LLM_Prop','RMSE'),2)
          +' Å³ ve kontrol ile '+style.tr(m('matched_no_rag_control','RMSE'),2)+' Å³ RMSE ölçtüm. '
          'Ortalama mutlak hatadaki kazanım, büyük hatalara duyarlı bu ölçüte aynı biçimde yansımadı.',lambda:chart(e,'mp','volume','RMSE')),
        P('MP’de hata azalması rejime göre değişti','R² boyutsuzdur; yüksek değer daha iyi uyumu gösterir.',
          'OOD ve stres kümelerinde R² yükseldi. Standard kümede ise RMSE’nin artışıyla birlikte R² '
          'düştü. Modelin katkısını tek bir hata ölçütüne indirgemeden değerlendirdim.',lambda:chart(e,'mp','volume','R2')),
        P('JARVIS’te hacim MAE’sini kontrole göre %'+style.tr(min(j_gains),1)+' - %'+style.tr(max(j_gains),1)+' azalttım',
          'Üç JARVIS kohortunda da daha düşük hacim MAE’si elde ettim.',
          'Standard, OOD ve stres kümelerinde kontrole göre sırasıyla %'+style.tr(j_gains[0],2)+', %'+style.tr(j_gains[1],2)
          +' ve %'+style.tr(j_gains[2],2)+' kazanım ölçtüm. Her kohortta aynı satırlar üzerinde karşılaştırma yaptım.',lambda:chart(e,'jarvis','volume','MAE')),
        P('JARVIS’te büyük hatalar da azaldı','RMSE karşılaştırması, Å³.',
          'JARVIS’in üç kümesinde de router RMSE’sini hem LLM-Prop’un hem eş-girdili kontrolün altında '
          'ölçtüm. Bu kaynakta MAE azalmasına RMSE azalması da eşlik etti.',lambda:chart(e,'jarvis','volume','RMSE')),
        P('JARVIS stresinde R² sıfırın altında kaldı','Göreli hata azalması, mutlak uyum sorununu bütünüyle çözmedi.',
          'Stres kümesinde R² = '+style.tr(metric(e,'jarvis_structural_stress','volume','V7_Router','R2'),4)
          +' ölçtüm. LLM-Prop’a göre iyileşme olsa da, R²’nin referansı olan küme ortalamasına göre '
          'karesel hata daha yüksekti.',lambda:chart(e,'jarvis','volume','R2')),
        P('Hacimde altı kontrol karşılaştırması da anlamlı','Noktalar MAE kazanımını, çizgiler noktasal %95 güven aralığını gösterir.',
          'Bileşim gruplarını esas alan bootstrap aralıkları altı kümede de pozitifti. Holm-düzeltilmiş '
          'Wilcoxon ve paired-t sonuçları da kontrole göre MAE azalmasını destekledi.',lambda:volume_forest(e)),
        P('Band-gap’teki kazanım küçük kaldı','Band-gap MAE, eV; küçük farklar altı ondalıkla etiketlendi.',
          'Standard MAE’si 0,659400’den 0,658401 eV’e, stres MAE’si 1,395810’dan 1,394263 eV’e indi. '
          'OOD’de değişim olmadı. Holm testleri bu farkları anlamlı bir üstünlük olarak desteklemedi.',lambda:chart(e,'mp','band_gap','MAE')),
        P('Band-gap RMSE’sinde belirgin bir değişim bulamadım','Band-gap RMSE, eV.',
          'RMSE’de Standard ve stres kümelerinde çok küçük azalmalar ölçtüm. OOD’de band-gap kapısı '
          'hiç kayıt yönlendirmediği için sonuç LLM-Prop ile aynı kaldı.',lambda:chart(e,'mp','band_gap','RMSE')),
        P('Direct/indirect ayrımında kontrol daha iyi sonuç verdi','ROC-AUC nokta tahminlerini aynı kohortlarda karşılaştırdım.',
          'Üç MP kümesinde en yüksek AUC’yi eş-girdili kontrolde ölçtüm. Router, Standard ve OOD’de '
          'LLM-Prop’u az farkla aşarken stres kümesinde onun da altında kaldı.',lambda:chart(e,'mp','is_gap_direct','ROC_AUC')),
        P('Elektronik hedeflerde anlamlı üstünlük bulamadım','Kontrole göre etki ve kayıtlı %95 güven aralıkları.',
          'Band-gap için Holm p-değerleri 1’di. AUC farkları kontrol lehineydi, ancak Holm-permutation '
          'testinde anlamlı değildi. Aralıklar noktasaldır; p-değerleri '+str(e['holm_family_size'])+' testlik aile için düzeltilmiştir.',lambda:electronic_intervals(e)),
        P('Band-gap’te yalnız '+str(bg)+' kristali yönlendirdim','Band-gap kapsamı %'+style.tr(100*bg/mp_total,2)+'; politika seçimi ile gerçek kapsam farklıdır.',
          'Band-gap düzeltmeleri Standard’da 82, streste 23 kristalle sınırlı kaldı. OOD’de hiç band-gap '
          'düzeltmesi yapılmadı; bu nedenle o kümenin sonuçları LLM-Prop ile aynıydı.',lambda:routing_chart(e)),
        P('Büyük hatalara duyarlılığı üç metrikle karşılaştırdım','Router hacim hataları ve boyutsuz hata oranları.',
          'RMSE/MAE ve MAE/MedAE oranlarını özet hata ölçütleri olarak karşılaştırdım. Bu göstergeler '
          'P95/P99 hesabı veya bireysel kristallerin kuyruk hatası analizi değildir.',lambda:tail_sensitivity(e)),
        P('Hacimde güçlü, elektronik hedeflerde sınırlı sonuç aldım','Ana katkıyı ve çözülmeyen hata türlerini birlikte değerlendirdim.',
          'Eş-girdili kontrol karşısındaki hacim MAE azalması çalışmanın en güçlü sonucu oldu. '
          'Standard hacim RMSE’si ve elektronik hedeflerdeki sınırlı etki, sonraki çalışmanın önceliklerini belirledi.',lambda:findings(e)),
        P('Sonraki çalışmayı beş adımda planladım','Mevcut sonuçları değiştirmeden ilerlemek için bir çalışma sırası belirledim.',
          'Önce mevcut politikayı ve sonuçları arşivlemeyi, ardından yeni doğrulama protokolünü önceden '
          'belirlemeyi planladım. Hacim uç hataları ve elektronik kapsama ilişkin yeni denemeleri ayrı sürümlerde ele alacağım.',future_timeline)]
    if len(plan)!=27:
        raise ValueError('Expanded report must contain exactly 27 pages.')
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results/real_research/final_complete_v7')
    parser.add_argument('--output', type=Path, help='PDF destination; defaults to the project report.')
    parser.add_argument('--dpi', type=int, default=400)
    parser.add_argument('--preview-dpi', type=int, default=90)
    args = parser.parse_args()
    if args.dpi < 300 or not 0 <= args.preview_dpi <= 300:
        raise ValueError('Publication figures require at least 300 DPI.')
    directory = args.results.resolve()
    evaluation = style.read(directory / 'evaluation.json')
    evaluation_sha = style.sha(directory / 'evaluation.json')
    if evaluation.get('version') != 'target-specific-cache-only-v7.0':
        raise ValueError('This report requires the completed target-specific V7 evaluation schema.')
    if evaluation.get('status') != 'completed_retrospective_comparison':
        raise ValueError('A completed V7 evaluation is required.')
    plan = expanded_pages(evaluation)
    fonts, family = style.register_fonts()
    style.configure_plots(family)
    assets = directory / 'pdf_expanded'
    figures = assets / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    definition = {'version': PDF_VERSION, 'evaluation': evaluation_sha, 'pages': len(plan),
        'script': style.sha(__file__), 'style': style.sha(ROOT / 'generate_final_pdf_report.py'),
        'dpi': args.dpi, 'fonts': {str(p): style.sha(p) for p in fonts}}
    signature = hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()
    images = [style.export_figure(page, i, figures, signature, args.dpi) for i, page in enumerate(plan, 1)]
    destination = (args.output or ROOT / 'Kristal_LLMProp_Router_Raporu.pdf').resolve()
    if destination.suffix.lower() != '.pdf':
        raise ValueError('Report destination must be a PDF file.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = assets / 'Kristal_LLMProp_Router_Raporu.tmp.pdf'
    pdf = canvas.Canvas(str(temporary), pagesize=(style.W, style.H), pageCompression=1)
    pdf.setTitle('Fizik Bilgili Seçici RAG-Router: Kristal Özellik Tahmini')
    pdf.setAuthor('Akif Emre Çakıcı')
    for i, (page, image) in enumerate(zip(plan, images), 1):
        pdf.setFillColor(HexColor(style.WHITE))
        pdf.rect(0, 0, style.W, style.H, fill=1, stroke=0)
        style.draw_text(pdf, page.title, 40, 505, style.W - 80, 52, font_size=22 if page.cover else 21, bold=True)
        if page.kpis:
            style.draw_text(pdf,page.narrative,44,444,style.W-88,65,font_size=11.5)
            pdf.drawImage(str(image),40,183,width=style.W-80,height=180,preserveAspectRatio=True,anchor='c',mask='auto')
            style.draw_text(pdf,page.caption,40,160,style.W-80,40,font_size=10.2,align=1)
            style.draw_cards(pdf,page.kpis)
        else:
            pdf.drawImage(str(image),40,215,width=style.W-80,height=255,preserveAspectRatio=True,anchor='c',mask='auto')
            style.draw_text(pdf,page.caption,40,196,style.W-80,31,font_size=10.2,align=1)
            style.draw_text(pdf,page.narrative,44,151,style.W-88,113,font_size=11.5)
        pdf.showPage()
        print('[PDF page]', i, '/', len(plan), flush=True)
    pdf.save()
    qa = style.verify_and_preview(temporary, assets / 'previews', len(plan), args.preview_dpi)
    if style.sha(directory / 'evaluation.json') != evaluation_sha:
        raise ValueError('Source evaluation changed during rendering; existing PDF preserved.')
    if destination.exists():
        backup = assets / ('previous_report_' + style.sha(destination)[:12] + '.pdf')
        if not backup.exists():
            shutil.copyfile(destination, backup)
    temporary.replace(destination)
    style.save(assets / 'manifest.json', {'evaluation_sha256': evaluation_sha,
        'output': str(destination),
        'definition': definition,
        'signature': signature, 'pdf_sha256': style.sha(destination), 'pages': len(plan), 'qa': qa,
        'matte_colors': list(COLORS), 'text_color': '#111111', 'headers_footers_page_numbers': False,
        'data_inputs': [str(directory / 'evaluation.json')],
        'independent_confirmation_claimed': evaluation.get('independent_confirmation_claimed', False),
        'source_status': evaluation['status'], 'new_model_or_statistics_runs': False,
        'tail_analysis': 'saved aggregate MAE/MedAE/RMSE and labelled arithmetic ratios only; no P95/P99'})
    print('[PDF complete]', destination, flush=True)


if __name__ == '__main__':
    main()
