"""Generate a Turkish 16:9 technical PDF from already frozen research results.

No project inference module is imported. No Qwen/embedding/model fit, test,
retrieval or bootstrap is performed. Only saved metrics and locked prediction
rows are read. This program runs only when the user invokes its launcher.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import textwrap
import xml.sax.saxutils as xml

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.text import Text
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph


ROOT = Path(__file__).resolve().parent
W, H = 960., 540.
BLACK, DARK, WHITE, CARD, LINE = '#111111', '#222222', '#FFFFFF', '#F7F7F7', '#D6D6D6'
BLUE, ORANGE, GREEN, PURPLE, ROSE, SLATE = '#2E6B8E', '#D9824F', '#2A8C68', '#705E8C', '#B35962', '#7D8085'
COHORTS = ('standard', 'composition_ood', 'structural_stress')
LABELS = {'standard': 'Standart', 'composition_ood': 'Bileşim-OOD', 'structural_stress': 'Yapısal stres'}
METHODS = ('LLM_Prop', 'llmprop_physics_control', 'V3', 'V4')
NAMES = {'LLM_Prop': 'LLM-Prop', 'llmprop_physics_control': 'No-RAG fizik', 'V3': 'V3 Router', 'V4': 'V4 Router'}
COLORS = {'LLM_Prop': BLUE, 'llmprop_physics_control': SLATE, 'V3': ORANGE, 'V4': BLACK}
CONTRASTS = ('V4_vs_LLM_Prop', 'V4_vs_V3', 'llmprop_physics_control_vs_LLM_Prop', 'V4_vs_llmprop_physics_control')
VERSION = 'final-technical-pdf-1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def tr(value, digits=2):
    if value is None or not math.isfinite(float(value)):
        return 'Tanımsız'
    return f'{float(value):,.{digits}f}'.replace(',', '@').replace('.', ',').replace('@', '.')


def pct(value, digits=2):
    return ('-' if float(value) < 0 else '') + '%' + tr(abs(float(value)), digits)


def ptext(value):
    if value is None:
        return 'Tanımsız'
    if value >= .001:
        return tr(value, 4)
    mantissa, exponent = f'{value:.2e}'.split('e')
    superscript = str(int(exponent)).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))
    return mantissa.replace('.', ',') + ' × 10' + superscript


def ci_text(interval, percent=False):
    if not interval:
        return 'Tanımsız'
    return ('%' if percent else '') + tr(interval[0]) + ' - ' + ('%' if percent else '') + tr(interval[1])


def input_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    ids = [r['material_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Yinelenen kayıt kimliği: ' + str(path))
    return rows


class FrozenResults:
    def __init__(self, root):
        self.root = Path(root)
        self.mp_dir = self.root / 'results/real_research/physics_v4'
        self.control_dir = self.root / 'results/real_research/final_advisor'
        self.j_dir = self.root / 'results/real_research/jarvis_lockbox_600'
        self.sources = {}
        def load(path):
            if not path.is_file():
                raise FileNotFoundError('Tamamlanmış donmuş sonuç dosyası bulunamadı: ' + str(path))
            self.sources[str(path.resolve())] = sha(path)
            return read(path)
        self.mp = load(self.mp_dir / 'evaluation_full_statistics.json')
        self.control = load(self.control_dir / 'evaluation_full_statistics.json')
        self.jarvis = load(self.j_dir / 'evaluation_full_statistics.json')
        self.policy = load(self.mp_dir / 'router_policy_frozen.json')
        for directory, result in ((self.control_dir, self.control), (self.j_dir, self.jarvis)):
            commit_path = directory / ('score_commit.json' if directory == self.j_dir else 'evaluation_full_statistics.json.sha256.json')
            commit = load(commit_path)
            if commit['sha256'] != sha(directory / 'evaluation_full_statistics.json'):
                raise ValueError('Donmuş sonuç checksum uyuşmazlığı: ' + str(directory))
        if self.mp['policy_sha256'] != sha(self.mp_dir / 'router_policy_frozen.json'):
            raise ValueError('V4 politikası sonuç kaydıyla uyuşmuyor.')
        if self.mp['prediction_lock_sha256'] != sha(self.mp_dir / 'all_predictions_frozen.json'):
            raise ValueError('MP tahmin kilidi sonuç kaydıyla uyuşmuyor.')
        self.j_lock = load(self.j_dir / 'all_predictions_frozen.json')
        if self.jarvis['provenance']['prediction_lock_sha256'] != sha(self.j_dir / 'all_predictions_frozen.json'):
            raise ValueError('JARVIS tahmin kilidi sonuç kaydıyla uyuşmuyor.')
        if not self.jarvis['lockbox']['independent_lockbox_completed']:
            raise ValueError('Bağımsız lockbox tamamlanmadan sonuç raporu üretilemez.')
        self.train_count = int(load(self.mp_dir / 'train_physics.npz.json')['rows'])
        self.count_mp = sum(int(self.mp['cohorts'][c]['rows']) for c in COHORTS)
        self.count_j = sum(int(self.jarvis['cohorts'][c]['rows']) for c in COHORTS)
        if self.count_mp != 2000 or self.count_j != 600 or any(
                self.jarvis['cohorts'][c]['rows'] != 200 for c in COHORTS):
            raise ValueError('Bu rapor donmuş 2.000 MP ve 200/200/200 JARVIS deneyine özeldir; farklı örneklem sessizce aynı başlıkla sunulmaz.')
        self.predictions = {}
        label_path = self.j_dir / 'labels.csv'
        if sha(label_path) != self.jarvis['provenance']['labels_sha256']:
            raise ValueError('Donmuş JARVIS referans hacimleri değişmiş.')
        self.sources[str(label_path.resolve())] = sha(label_path)
        labels = {row['material_id']: float(row['volume']) for row in input_rows(label_path)}
        for cohort in COHORTS:
            path = self.j_dir / 'cohorts' / cohort / 'predictions.csv'
            actual = sha(path)
            expected = self.j_lock['artifacts'].get(str(path.resolve()))
            if expected != actual:
                raise ValueError('Kilitli tahmin dosyası değişmiş: ' + str(path))
            self.sources[str(path.resolve())] = actual
            rows = input_rows(path)
            if len(rows) != self.jarvis['cohorts'][cohort]['rows']:
                raise ValueError('JARVIS örneklem sayısı uyuşmuyor.')
            y = np.array([labels[row['material_id']] for row in rows], float)
            methods = {m: np.array([float(row[m + '::volume']) for row in rows], float) for m in METHODS}
            if not np.isfinite(y).all() or any(not np.isfinite(v).all() for v in methods.values()):
                raise ValueError('Grafik için eksik veya sonlu olmayan tahmin var; satır atlanmaz.')
            changed = sum(str(r.get('v4_changed_vs_v3', '')).lower() in ('true', '1') for r in rows)
            self.predictions[cohort] = {'truth': y, 'methods': methods, 'changed': changed, 'rows': len(rows)}
        self.signature = hashlib.sha256(json.dumps(self.sources, sort_keys=True).encode()).hexdigest()

    def metrics(self, dataset, cohort, method, prop='volume'):
        if dataset == 'mp' and prop != 'volume':
            return self.mp['cohorts'][cohort]['properties'][prop][method]
        owner = self.control if dataset == 'mp' else self.jarvis
        return owner['cohorts'][cohort]['properties'][prop][method]

    def stat(self, dataset, cohort, contrast='V4_vs_LLM_Prop'):
        owner = self.control if dataset == 'mp' else self.jarvis
        return owner['cohorts'][cohort]['statistics'][contrast]

    def gain(self, dataset, cohort, method='V4'):
        if method == 'V4':
            return self.stat(dataset, cohort)['gain_percent']
        base = self.metrics(dataset, cohort, 'LLM_Prop')['MAE']
        return 100 * (base - self.metrics(dataset, cohort, method)['MAE']) / base


def register_fonts():
    candidates = [
        (Path('C:/Windows/Fonts'), ('segoeui.ttf', 'segoeuib.ttf', 'segoeuii.ttf', 'segoeuiz.ttf')),
        (Path('C:/Windows/Fonts'), ('arial.ttf', 'arialbd.ttf', 'ariali.ttf', 'arialbi.ttf')),
        (Path(matplotlib.get_data_path()) / 'fonts/ttf',
         ('DejaVuSans.ttf', 'DejaVuSans-Bold.ttf', 'DejaVuSans-Oblique.ttf', 'DejaVuSans-BoldOblique.ttf'))]
    for directory, names in candidates:
        paths = [directory / n for n in names]
        if all(p.is_file() for p in paths):
            for name, path in zip(('ReportSans', 'ReportSans-Bold', 'ReportSans-Italic', 'ReportSans-BoldItalic'), paths):
                pdfmetrics.registerFont(TTFont(name, str(path)))
                font_manager.fontManager.addfont(str(path))
            pdfmetrics.registerFontFamily('ReportSans', normal='ReportSans', bold='ReportSans-Bold',
                                         italic='ReportSans-Italic', boldItalic='ReportSans-BoldItalic')
            family = font_manager.FontProperties(fname=str(paths[0])).get_name()
            return paths, family
    raise FileNotFoundError('Türkçe destekleyen Segoe UI, Arial veya DejaVu Sans fontları bulunamadı.')


def configure_plots(family):
    plt.rcParams.update({'font.family': family, 'font.size': 10.5, 'text.color': BLACK,
        'axes.labelcolor': BLACK, 'axes.titlecolor': BLACK, 'xtick.color': BLACK, 'ytick.color': BLACK,
        'figure.facecolor': WHITE, 'axes.facecolor': WHITE, 'savefig.facecolor': WHITE,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': LINE,
        'axes.linewidth': .7, 'axes.titleweight': 'bold', 'legend.frameon': False,
        'legend.labelcolor': BLACK, 'svg.fonttype': 'path', 'pdf.fonttype': 42,
        'axes.unicode_minus': False})


def axes(n=1):
    fig, ax = plt.subplots(1, n, figsize=(12.2, 3.55), squeeze=False)
    fig.subplots_adjust(left=.065, right=.985, bottom=.21, top=.84, wspace=.35)
    return fig, list(ax[0])


def style_axis(ax, unit=None):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', color=LINE, linewidth=.55, alpha=.7)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: tr(x, 1)))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    if unit:
        ax.set_ylabel(unit)


def label_bars(ax, bars, formatter=lambda x: tr(x, 1), size=10):
    for bar in bars:
        value = float(bar.get_height())
        ax.annotate(formatter(value), (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 5 if value >= 0 else -5), textcoords='offset points',
            ha='center', va='bottom' if value >= 0 else 'top', color=BLACK, fontsize=size, fontweight='bold')
    # Inspect every bar already drawn. A prior set_ylim disables autoscaling;
    # reading the old limits here would clip a later, much larger V4 series.
    values = [float(item.get_height()) for container in ax.containers for item in container
              if hasattr(item, 'get_height')]
    lo, hi = min([0., *values]), max([0., *values])
    span = max(hi - lo, .05)
    ax.set_ylim(lo - (span * .20 if lo < 0 else 0), hi + span * .26)


def bars_metrics(d, dataset, metric='MAE', methods=METHODS):
    fig, axs = axes(3)
    for ax, cohort in zip(axs, COHORTS):
        values = [d.metrics(dataset, cohort, m)[metric] for m in methods]
        bars = ax.bar(np.arange(len(methods)), values, color=[COLORS[m] for m in methods], width=.62)
        ax.set_xticks(np.arange(len(methods)), [NAMES[m].replace(' Router', '') for m in methods], fontsize=8.8)
        ax.set_title(LABELS[cohort], pad=15)
        style_axis(ax, metric + (' (Å³)' if metric != 'R2' else ''))
        if metric == 'R2':
            ax.axhline(0, color=SLATE, linewidth=.9)
        label_bars(ax, bars, lambda x: tr(x, 3 if metric == 'R2' else 1), size=9.4)
    return fig


def gain_chart(d, dataset, methods=('V3', 'V4')):
    fig, (ax,) = axes()
    x = np.arange(3)
    width = .7 / len(methods)
    for i, method in enumerate(methods):
        values = [d.gain(dataset, c, method) for c in COHORTS]
        color = COLORS[method]
        fills = [ROSE if method == 'llmprop_physics_control' and v < 0 else color for v in values]
        bars = ax.bar(x + (i - (len(methods)-1)/2)*width, values, width, label=NAMES[method], color=fills)
        label_bars(ax, bars, lambda v: pct(v, 2 if abs(v) < 1 else 1))
    ax.axhline(0, color=SLATE, linewidth=.8)
    ax.set_xticks(x, [LABELS[c] for c in COHORTS])
    style_axis(ax, 'LLM-Prop’a göre MAE kazanımı')
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: pct(v, 0)))
    ax.legend(ncol=len(methods), loc='upper center', bbox_to_anchor=(.5, 1.20))
    return fig


def ci_chart(d, dataset, contrast='V4_vs_LLM_Prop'):
    fig, (ax,) = axes()
    fig.subplots_adjust(left=.19, bottom=.20, top=.93)
    for i, cohort in enumerate(COHORTS):
        stat = d.stat(dataset, cohort, contrast)
        v, interval = stat['gain_percent'], stat['gain_percent_ci95']
        ax.errorbar(v, 2-i, xerr=np.array([[v-interval[0]], [interval[1]-v]]), fmt='o',
                    color=BLACK, ecolor=BLACK, markersize=7, capsize=6, linewidth=2)
        ax.annotate(pct(v) + '  [' + tr(interval[0]) + '; ' + tr(interval[1]) + ']',
            (interval[1], 2-i), xytext=(10, 8), textcoords='offset points',
            ha='left', va='bottom', fontsize=11, fontweight='bold', color=BLACK)
    ax.set_yticks([2, 1, 0], [LABELS[c] for c in COHORTS])
    ax.set_ylim(-.55, 2.7)
    upper = max(d.stat(dataset, c, contrast)['gain_percent_ci95'][1] for c in COHORTS)
    ax.set_xlim(min(0, min(d.stat(dataset, c, contrast)['gain_percent_ci95'][0] for c in COHORTS))-1, upper*1.65)
    ax.axvline(0, color=SLATE, linewidth=.8)
    ax.grid(axis='x', color=LINE, linewidth=.6)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: pct(x, 0)))
    ax.set_xlabel('MAE kazanımı ve noktasal %95 bootstrap güven aralığı')
    return fig


def flow(labels, colors=None, sublabels=None):
    fig, (ax,) = axes()
    ax.set_axis_off()
    n = len(labels)
    colors = colors or [BLUE, ORANGE, GREEN, PURPLE, BLACK][:n]
    colors = (colors * n)[:n]
    gap, left, right = .035, .015, .985
    width = (right-left-gap*(n-1))/n
    for i, label in enumerate(labels):
        x = left+i*(width+gap)
        box = FancyBboxPatch((x, .29), width, .43, boxstyle='round,pad=.008,rounding_size=.02',
            transform=ax.transAxes, facecolor=CARD, edgecolor=colors[i], linewidth=1.4)
        ax.add_patch(box)
        ax.text(x+width/2, .54, textwrap.fill(label, 18 if n < 6 else 16), transform=ax.transAxes,
                ha='center', va='center', fontsize=11.8 if n < 6 else 10.4, fontweight='bold', color=BLACK)
        if sublabels:
            ax.text(x+width/2, .34, sublabels[i], transform=ax.transAxes,
                    ha='center', va='center', fontsize=9.1, color=BLACK)
        if i < n-1:
            ax.add_patch(FancyArrowPatch((x+width+.006, .51), (x+width+gap-.006, .51),
                arrowstyle='-|>', mutation_scale=15, transform=ax.transAxes, color=SLATE, linewidth=1))
    return fig


def table_figure(headers, rows, widths=None, last_bold=False):
    fig, (ax,) = axes()
    ax.set_axis_off()
    fig.subplots_adjust(left=.015, right=.985, bottom=.03, top=.97)
    wrapped = [[textwrap.fill(str(v), 32 if j == 0 else 24) for j, v in enumerate(row)] for row in rows]
    t = ax.table(cellText=wrapped, colLabels=headers, cellLoc='center', colWidths=widths,
                 bbox=[0, .02, 1, .96])
    t.auto_set_font_size(False)
    t.set_fontsize(10 if len(rows) <= 7 else 9)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(LINE)
        cell.set_linewidth(.65)
        cell.set_facecolor(CARD if r == 0 or r % 2 == 0 else WHITE)
        cell.get_text().set_color(BLACK)
        if r == 0 or (last_bold and r == len(rows)):
            cell.get_text().set_fontweight('bold')
    return fig


def coverage(d):
    fig, axs = axes(2)
    for ax, owner, title in ((axs[0], d.mp, 'Materials Project - keşifsel'),
                              (axs[1], d.jarvis, 'JARVIS-DFT - dış doğrulama')):
        values = [int(owner['cohorts'][c]['rows']) for c in COHORTS]
        wedges, _, autotexts = ax.pie(values, colors=[BLUE, PURPLE, ROSE], startangle=90,
            wedgeprops={'width': .30, 'edgecolor': WHITE}, autopct=lambda p: pct(p, 0),
            pctdistance=1.12, textprops={'color': BLACK, 'fontsize': 11, 'fontweight': 'bold'})
        ax.text(0, 0, tr(sum(values), 0) + '\nkristal', ha='center', va='center', fontweight='bold', fontsize=17)
        ax.set_title(title, fontsize=12)
        ax.legend(wedges, [LABELS[c] for c in COHORTS], loc='upper center', bbox_to_anchor=(.5, -.03), ncol=3, fontsize=8.5)
    return fig


def matrix(d):
    rows = [[d.metrics('mp', c, m)['MAE'] for c in COHORTS] for m in METHODS]
    values = np.asarray(rows)
    relative = values / values.max(axis=0)
    cmap = mcolors.ListedColormap([CARD, ORANGE, GREEN])
    fig, (ax,) = axes()
    fig.subplots_adjust(left=.17, bottom=.17, top=.94)
    # Column-relative shading supports comparison despite different volume scales.
    shade = np.digitize(1-relative, [.025, .10])
    ax.imshow(shade, cmap=cmap, vmin=0, vmax=2, aspect='auto')
    ax.set_xticks(range(3), [LABELS[c] for c in COHORTS])
    ax.set_yticks(range(4), [NAMES[m] for m in METHODS])
    for i in range(4):
        for j in range(3):
            ax.text(j, i, tr(values[i,j]) + ' Å³', ha='center', va='center', color=BLACK,
                    fontweight='bold' if i == 3 else 'normal', fontsize=13)
    ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 4, 1), minor=True)
    ax.grid(which='minor', color=WHITE, linewidth=3)
    ax.tick_params(which='minor', bottom=False, left=False)
    ax.plot([-.48, 2.48, 2.48, -.48, -.48], [2.52,2.52,3.48,3.48,2.52], color=BLACK, lw=2)
    ax.scatter(np.arange(3)-.37, [3,3,3], s=24, color=BLACK, zorder=4)
    fig.text(.5,.025,'Sütundaki en yüksek MAE’ye göre azalma: açık < %2,5; turuncu %2,5-%10; yeşil ≥ %10.',
             ha='center',fontsize=9,color=BLACK)
    return fig


def target_chart(d, classification=False):
    fig, (ax,) = axes()
    x = np.arange(3)
    prop, metric = ('is_gap_direct', 'ROC_AUC') if classification else ('band_gap', 'MAE')
    for i, method in enumerate(('LLM_Prop', 'V4')):
        values = [d.metrics('mp', c, method, prop)[metric] for c in COHORTS]
        bars = ax.bar(x+(i-.5)*.3, values, .3, color=COLORS[method], label=NAMES[method])
        label_bars(ax, bars, lambda v: tr(v, 5 if classification else 3))
    ax.set_xticks(x, [LABELS[c] for c in COHORTS])
    style_axis(ax, 'ROC-AUC' if classification else 'Band-gap MAE (eV)')
    if classification:
        ax.set_ylim(0, 1.)
    ax.legend(ncol=2, loc='upper center', bbox_to_anchor=(.5,1.22))
    return fig


def gating(d):
    fig, axs = axes(2)
    mp_changed = [int(d.mp['cohorts'][c]['changed_v4_vs_v3']) for c in COHORTS]
    j_changed = [d.predictions[c]['changed'] for c in COHORTS]
    for ax, changed, owner, title in ((axs[0], mp_changed, d.mp, 'MP: V4 ile değişen tahmin'),
                                      (axs[1], j_changed, d.jarvis, 'JARVIS: V4 ile değişen tahmin')):
        totals = [int(owner['cohorts'][c]['rows']) for c in COHORTS]
        bars = ax.bar(range(3), changed, color=BLACK, label='V4 değişikliği')
        ax.bar(range(3), np.array(totals)-changed, bottom=changed, color=CARD, edgecolor=LINE, label='V3 ile aynı kaldı')
        for i, n in enumerate(changed):
            ax.text(i, totals[i]+max(totals)*.04, str(n)+' / '+str(totals[i]), ha='center', fontweight='bold', fontsize=10)
        ax.set_xticks(range(3), [LABELS[c].replace(' ', '\n') for c in COHORTS], fontsize=9)
        ax.set_ylim(0, max(totals)*1.26)
        ax.set_title(title, fontsize=11.5)
        style_axis(ax, 'Kristal sayısı')
    return fig


def stats_table(d, dataset):
    rows = []
    for c in COHORTS:
        for key, label in (('V4_vs_LLM_Prop', 'V4 / LLM-Prop'), ('V4_vs_llmprop_physics_control', 'V4 / fizik kontrolü')):
            s = d.stat(dataset, c, key)
            t = s['primary_cluster_paired_tests']
            rows.append([LABELS[c]+'\n'+label, pct(s['gain_percent']),
                         ci_text(s['gain_percent_ci95'], True),
                         ptext(t.get('wilcoxon_p_holm')), ptext(t.get('paired_t_p_holm'))])
    return table_figure(['Küme ve karşılaştırma', 'Kazanım', 'Kazanım CI95', 'Wilcoxon p (Holm)', 'Eşleştirilmiş t p (Holm)'],
                        rows, [.25,.11,.25,.195,.195])


def paired_tail(d):
    r = d.predictions['composition_ood']
    base = np.abs(r['truth']-r['methods']['LLM_Prop'])
    v4 = np.abs(r['truth']-r['methods']['V4'])
    order = np.argsort(base, kind='stable')
    delta = (base-v4)[order]
    fig, axs = axes(2)
    rank = np.arange(1, len(delta)+1)
    axs[0].bar(rank, delta, color=np.where(delta >= 0, GREEN, ROSE), width=1)
    axs[0].axhline(0, color=SLATE, lw=.8)
    axs[0].set_title('Aynı kristalde mutlak hata farkı', fontsize=12)
    axs[0].set_xlabel('LLM-Prop hatasına göre sıralanmış kristal')
    style_axis(axs[0], '|hata LLM-Prop| - |hata V4| (Å³)')
    axs[1].plot(rank, np.cumsum(delta), color=BLACK, lw=2)
    axs[1].axhline(0, color=SLATE, lw=.8)
    axs[1].set_title('Birikimli eşleştirilmiş hata azalması', fontsize=12)
    axs[1].set_xlabel('Aynı sıralamadaki kristal')
    style_axis(axs[1], 'Birikimli fark (Å³)')
    return fig


def scatter(d):
    fig, axs = axes(3)
    fig.subplots_adjust(left=.065, right=.985, bottom=.22, top=.86, wspace=.43)
    for ax, c in zip(axs, COHORTS):
        r = d.predictions[c]
        y = r['truth']
        ax.scatter(y, r['methods']['LLM_Prop'], color=BLUE, s=12, alpha=.65, label='LLM-Prop')
        ax.scatter(y, r['methods']['V4'], color=BLACK, s=12, alpha=.8, label='V4')
        upper = max(float(np.max(y)), float(np.max(r['methods']['V4'])), float(np.max(r['methods']['LLM_Prop'])))
        ax.plot([0, upper], [0, upper], color=SLATE, lw=.8, linestyle='--')
        ax.set_title(LABELS[c], fontsize=12)
        ax.set_xlabel('Kaynak hücre hacmi (Å³)')
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:tr(v,0)))
        style_axis(ax, 'Tahmin (Å³)')
    axs[0].legend(fontsize=9)
    return fig


def physic_diagram():
    return flow(['Atom başına\nhacim', 'Yarıçap-küp\npaketlenme tabanı', 'Göreli hata\nve log-uzayı', 'Rejim kapısı', 'V4 tahmini'],
        [GREEN, PURPLE, ORANGE, BLUE, BLACK],
        ['V / N', 'Σ(n × r³)', 'log(V / temel tahmin)', 'Donmuş eşikler', 'Göreli harmanlama'])


@dataclass
class Page:
    title: str
    caption: str
    narrative: str
    figure: object
    kpis: tuple = ()
    cover: bool = False


def build_pages(d):
    nmp, nj = d.count_mp, d.count_j
    gm = [d.gain('mp', c) for c in COHORTS]
    gj = [d.gain('jarvis', c) for c in COHORTS]
    ctrl = [d.stat('jarvis', c, 'V4_vs_llmprop_physics_control')['gain_percent'] for c in COHORTS]
    gap = [d.metrics('mp', c, 'V4', 'band_gap')['MAE'] for c in COHORTS]
    auc = [d.metrics('mp', c, 'V4', 'is_gap_direct')['ROC_AUC'] for c in COHORTS]
    rule = d.policy['rule']
    mp_changed = sum(d.mp['cohorts'][c]['changed_v4_vs_v3'] for c in COHORTS)
    j_changed = sum(d.predictions[c]['changed'] for c in COHORTS)
    s_ood = d.stat('jarvis', 'composition_ood')
    ood_tests = s_ood['primary_cluster_paired_tests']
    pages = []
    def add(title, caption, narrative, figure, kpis=()):
        pages.append(Page(str(len(pages)) + '. ' + title, caption, narrative, figure, tuple(kpis)))
    pages.append(Page('Kristal Özellik Tahmininde RAG-Router Mimarisi ve LLM-Prop Karşılaştırma Deneyi',
        'Kristal girdisinden kilitli dış doğrulamaya uzanan deney akışını kurdum.',
        'Kristal hacmini yalnızca LLM-Prop ile tahmin etmenin sınırlarını test ettim. Eğitim komşularını, fizik ölçeklemesini ve donmuş yönlendirmeyi birleştirerek yöntemi önce MP, ardından ayrı JARVIS-DFT kaynağında sınadım.',
        lambda: flow(['Kristal girdisi', 'LLM-Prop', 'RAG + fizik', 'Donmuş router', 'Dış doğrulama'], [BLUE,BLUE,GREEN,BLACK,PURPLE]),
        ((tr(d.train_count,0),'Eğitim kristali'),(tr(nmp,0),'MP değerlendirmesi'),(tr(nj,0),'JARVIS dış lockbox'),('4','Donmuş yöntem')), True))
    add('Deneyden çıkardığım ana sonuç',
        'V4’ün iki veri kaynağındaki hacim MAE kazanımlarını ayrı ayrı karşılaştırdım.',
        f'MP kümesinde {pct(gm[0])}, {pct(gm[1])} ve {pct(gm[2])} hacim kazanımı ölçtüm. Donmuş V4’ü JARVIS’e taşıdığımda aynı sırayla {pct(gj[0])}, {pct(gj[1])} ve {pct(gj[2])} gördüm; OOD’deki test ayrımını ve negatif R² değerlerini ayrıca inceledim.',
        lambda: overview(d), ((pct(gj[0]),'JARVIS standart'),(pct(gj[1]),'JARVIS OOD'),(pct(gj[2]),'JARVIS stres')))
    add('Araştırma sorularını deney adımlarına çevirdim',
        'Model gelişimini ve kontrol deneylerini birbirinden ayırdım.',
        'Önce LLM-Prop’a komşu bilgisinin katkısını sordum. OOD’de duraksayınca ölçek duyarlılığını araştırdım; fizik kontrolünü ekleyip son modelleri yeni dış örneklemden önce dondurdum.',
        lambda: flow(['İlk benchmark', 'V3 OOD sorusu', 'Fizik-bilgili V4', 'No-RAG kontrol', 'JARVIS lockbox'], [BLUE,ROSE,GREEN,SLATE,BLACK]))
    add('Veri kapsamını iki ayrı deney olarak tuttum',
        'MP ve JARVIS kohortlarının sayısını ve payını gösterdim.',
        f'{tr(nmp,0)} MP kristalini keşifsel analizde kullandım. Ayrı JARVIS kaynağından {tr(nj,0)} yapı denetimli kristal seçtim; bu iki kaynağın kazanımlarını tek bir örneklemmiş gibi birleştirmedim.',
        lambda: coverage(d), ((tr(d.train_count,0),'Sabit eğitim havuzu'),(tr(nmp,0),'Keşifsel MP'),(tr(nj,0),'JARVIS dış test')))
    add('Üç zorluk rejimini girdilerden tanımladım',
        'Kohort tanımlarını gerçek hedef veya tahmin hatası kullanmadan kaydettim.',
        'Standart ve OOD ayrımını eğitim/geliştirme bileşimlerine göre yaptım. Stres için önceki kabul edilmiş girdileri koruyup kalan kotayı atom sayısı yüksek, yapı denetiminden geçen adaylarla tamamladım; sabit 64 atom deneyini tekrarladığımı iddia etmedim.',
        lambda: table_figure(['Rejim','MP girdi tanımı','JARVIS girdi tanımı','N: MP / JARVIS'],[
            ['Standart','Eğitimde bilinen bileşim','Eğitimde bilinen bileşim','1.000 / 200'],
            ['Bileşim-OOD','Eğitim / geliştirmede olmayan bileşim','Eğitim / geliştirmede olmayan bileşim','500 / 200'],
            ['Yapısal stres','Sabit eğitim vekili / metin uzunluğu','Kabul öneki + yüksek atom sayısı sırası','500 / 200']],[.16,.32,.34,.18]))
    add('Uzmanların görevlerini ayrı kurdum',
        'Kristal tahminindeki uzman ailelerini donmuş router’a bağladım.',
        'Vector kolunda yoğun semantik komşuları, ElementGraph kolunda element bileşimini kullandım. Qwen3:4b ile metin tutarlılığı ve gerçek HyDE hipotezlerini ürettim; bu yanıtları gerçek özellik etiketi olarak kullanmadım.',
        lambda: flow(['LLM-Prop', 'Vector RAG', 'ElementGraph', 'Qwen + HyDE', 'V4 Router'], [BLUE,BLUE,PURPLE,GREEN,BLACK],
            ['Temel tahmin','Yoğun komşular','Element grafiği','Hipotez / doğrulama','Donmuş birleşim']))
    add('Etiket erişimini tahmin kilidinden sonra açtım',
        'Girdi seçimi, tahmin kilidi ve hedef puanlamasını ayrı aşamalara ayırdım.',
        'Toplu JARVIS arşivi başka özellikler de içerdiği için seçiciye yalnızca kimlik ve geometri projeksiyonunu verdim. Bütün dört modelin tahminlerini SHA256 ile kilitledikten sonra kaynak hücre hacmini hesapladım; bilinmeyen ön eğitim maruziyetini bu yerel denetimle dışlayamadım.',
        lambda: flow(['Girdi projeksiyonu','Yapı / kimlik denetimi','Donmuş 4 model','SHA256 kilidi','Hedef hesabı','İstatistik'],
            [BLUE,PURPLE,BLACK,SLATE,GREEN,ORANGE]))
    add('V3’ün OOD duraksamasını görünür tuttum',
        'V3 ve V4’ün MP hacim kazanımlarını aynı temel modele göre ölçtüm.',
        'V3 ile standartta kazanç alırken OOD ve stres kazanımının sıfıra yakın kaldığını gördüm. Kayıtlarda V3’ün tüm MP satırlarını değiştirdiğini doğruladım; sorunu yalnızca kapının kapalı kalmasıyla açıklayamadım.',
        lambda: gain_chart(d, 'mp'), ((pct(d.gain('mp','standard','V3')),'V3 standart'),
            (pct(d.gain('mp','composition_ood','V3')),'V3 OOD'),(pct(d.gain('mp','structural_stress','V3')),'V3 stres')))
    add('Ölçek sorununu bir mimari hipotez olarak sınadım',
        'Ham hacim aktarımının olası kırılma noktalarını ölçekten bağımsız girdilere çevirdim.',
        'Farklı hücre atom sayıları arasında ham hacim veya ham residual taşımayı fiziksel açıdan sorguladım. Atom başına hacim, element yarıçap tabanı ve log-göreli düzeltme ekledim; tek bir kontrolün bütün RAG kanallarını nedensel olarak ayıramayacağını not ettim.',
        lambda: flow(['Farklı hücre ölçeği','Ham hacim / residual','Bileşim ve paketlenme','Girdi rejimi'],
            [ROSE,ROSE,PURPLE,BLUE], ['N değişiyor','Aktarım duyarlı','Temsil sınırlı','Kapı + uzman']))
    add('Fizik-bilgili V4 uzmanını kurdum',
        'Atom başına hacim, yarıçap tabanı ve log-uzayı düzeltmesini birleştirdim.',
        'Komşu hacmini hedef hücreye atom sayısı veya yarıçap-küp tabanı üzerinden ölçekledim. Sorgu kristalinin gerçek hacmini ve kafes determinantını öznitelik yapmadım; iyonik tabanı yalnızca kaynak oksidasyon ve yarıçap bilgisi desteklediğinde kullandım.',
        physic_diagram, (('V / N','Atom başına hacim'),('Σ(n × r³)','Yarıçap tabanı'),('log-oran','Göreli düzeltme'),('V4','Donmuş birleşim')))
    add('Öğrenme ve yönlendirme seçimini ayırdım',
        'Uzmanı validation’da, karışım ve rejim seçimini guard’da dondurdum.',
        f'Log-hacim uzmanını {tr(d.policy["fit_rows"],0)} validation örneğiyle, bileşime göre ayrılmış çapraz doğrulama kullanarak eğittim. Guard’ı geliştirme seçimi olarak kullandım; bağımsız test saymadım. V4 mimarisini önceki MP sonuçlarını gördükten sonra geliştirdiğim için MP’yi keşifsel bıraktım.',
        lambda: flow(['Validation','Grup çapraz doğrulama','Guard seçimi','Donmuş politika','Dış lockbox'],
            [BLUE,PURPLE,ORANGE,BLACK,GREEN]), ((tr(d.policy['fit_rows'],0),'Uzman fit satırı'),
            (tr(d.policy['fit_composition_groups'],0),'Bileşim grubu'),(tr(rule['weight']),'Log-karışım ağırlığı')))
    add('MP’de dört yöntemin hacim hatasını karşılaştırdım',
        'Aynı MP satırlarında LLM-Prop, kontrol, V3 ve V4 hacim MAE’sini gösterdim.',
        f'V4 ile standart MAE’yi {tr(d.metrics("mp","standard","LLM_Prop")["MAE"])} Å³’ten {tr(d.metrics("mp","standard","V4")["MAE"])} Å³’e indirdim. OOD ve stres sonuçlarını da aynı yöntemlerle birlikte gösterdim; farklı kohort ölçeklerini ayrı eksenlerde tuttum.',
        lambda: bars_metrics(d, 'mp'), tuple((pct(gm[i]),'V4 '+LABELS[c]) for i,c in enumerate(COHORTS)))
    add('Küme ve yöntem etkisini birlikte inceledim',
        'Hücrelerde gerçek MAE’yi, gölgelemede kohort içi göreli azalmayı gösterdim.',
        'MP hacim hatasını yöntem ve kohort matrisiyle yeniden okudum. V4’ün aynı satırlarda daha düşük MAE verdiğini gördüm; koyu çerçeveyi nihai yöntem için kullandım ve ısı haritasındaki renkleri mutlak hacim ölçeği gibi yorumlamadım.',
        lambda: matrix(d))
    add('Ek fizik bilgisini No-RAG kontrolüyle sınadım',
        'MP’de komşusuz fizik kontrolü ile tam V4’ü aynı temel modele göre karşılaştırdım.',
        'No-RAG kontrolüne yalnızca temel tahmin, atom/bileşim, yarıçap ve simetri verdim. Bu kontrol MP OOD ve streste gerilerken V4’ün kazanımını koruduğunu gördüm; bunu kurduğum kontrolün ötesinde katkı olarak yorumladım, tek bir kanalın ispatı olarak sunmadım.',
        lambda: gain_chart(d, 'mp', ('llmprop_physics_control','V4')))
    add('MP kazanımının belirsizliğini de gösterdim',
        'Keşifsel MP örneklemindeki V4 kazanımlarını kaydedilmiş CI95 aralıklarıyla gösterdim.',
        'MP nokta kazanımlarının yanında bileşim-grubu bootstrap aralıklarını da kullandım. Aralıklar pozitif olsa da mimariyi bu sonuçları gördükten sonra geliştirdiğimi açık tuttum; dar bir güven aralığını bağımsız kör doğrulama yerine koymadım.',
        lambda: ci_chart(d, 'mp'))
    add('MP kontrol karşılaştırmasını tüm testleriyle sundum',
        'Eski ve yeni kontrol karşılaştırmalarını aynı 24-test Holm ailesinde okudum.',
        'Kontrol modeli eklendikten sonraki genişletilmiş MP kaydını kullandım; önceki 12-test ailesinin p-değerlerini yeni tabloya taşımadım. Bütün bu karşılaştırmaları keşifsel olarak raporladım ve ayrı dış kaynağı sonraki doğrulama adımı yaptım.',
        lambda: stats_table(d, 'mp'))
    add('Band-gap sonucunu hacimden ayrı değerlendirdim',
        'MP’de band-gap MAE’sini gösterdim; V4 bu hedefin tahminlerini değiştirmedi.',
        'Hacimde kazanç gördüğüm için band-gap’te de yeni başarı iddia etmedim. MP’deki band-gap tahminleri temel modelle aynı kaldı; eski küçük örneklemin değerlerini bu geniş kohortun sonucu gibi kullanmadım.',
        lambda: target_chart(d), tuple((tr(gap[i],3)+' eV',LABELS[c]+' MAE') for i,c in enumerate(COHORTS)))
    add('Direct/Indirect ayrımında ROC-AUC’yi izledim',
        'MP’deki nokta ROC-AUC değerlerini gösterdim; yeni JARVIS sınıflandırması yapmadım.',
        'Donmuş sınıflandırma birleşiminin MP’deki ROC-AUC nokta değerlerini temel modelle karşılaştırdım. Hacim için hesapladığım p-değerlerini AUC’nin kanıtı saymadım; JARVIS lockbox’ını yalnızca hacim hedefinde değerlendirdim.',
        lambda: target_chart(d, True), tuple((tr(auc[i],5),LABELS[c]+' ROC-AUC') for i,c in enumerate(COHORTS)))
    add('Kapının gerçekten değiştirdiği tahminleri saydım',
        'Kapıya uygunluk yerine V3’e göre fiilen değişen V4 tahminlerini gösterdim.',
        f'V4’ün MP’de {tr(mp_changed,0)} ve JARVIS’te {tr(j_changed,0)} tahmini değiştirdiğini saydım. Bu dağılımı hata veya başarı etiketi olarak kullanmadım; yönlendirmenin kapsama alanını ayrı bir uygulama kaydı olarak tuttum.',
        lambda: gating(d), ((tr(mp_changed,0)+' / '+tr(nmp,0),'MP değişen tahmin'),
            (tr(j_changed,0)+' / '+tr(nj,0),'JARVIS değişen tahmin'),(tr(rule['protect_similarity_min'],4),'Korunan benzerlik eşiği')))
    add('600 kristallik dış örneklemi kilitledim',
        'JARVIS hazırlığından hedef puanlamasına kadar bağımsız doğrulama sırasını izledim.',
        'MP dışındaki gerçek JARVIS-DFT yapılarını kullandım; geçmiş kimlik ve eşdeğer yapı örtüşmelerini dışladım. Girdi tabanlı kohort genişletmesini tahminlerden önce kaydettim; kotayı doldurunca aramayı durdurup dört modeli yeniden eğitmeden çalıştırdım.',
        lambda: flow(['JARVIS girdileri','Örtüşme denetimi','200 + 200 + 200','4 model tahmini','Kilit + puanlama'],
            [BLUE,PURPLE,ORANGE,BLACK,GREEN]), ((tr(nj,0),'Gerçek dış örneklem'),('0','Kayıtlı eski kimlik örtüşmesi'),('4','Donmuş hacim yöntemi')))
    add('JARVIS’te dört modelin mutlak hatasını ölçtüm',
        'Dış kaynaktaki hacim MAE’sini her rejimin kendi ölçeğinde karşılaştırdım.',
        f'V4’ün JARVIS MAE’sini standartta {tr(d.metrics("jarvis","standard","V4")["MAE"])} Å³, OOD’de {tr(d.metrics("jarvis","composition_ood","V4")["MAE"])} Å³ ve streste {tr(d.metrics("jarvis","structural_stress","V4")["MAE"])} Å³ ölçtüm. Göreli kazanımları olumlu buldum; mutlak hatanın özellikle streste yüksek kaldığını da kaydettim.',
        lambda: bars_metrics(d, 'jarvis'))
    add('Dış kazanımı güven aralığıyla birlikte okudum',
        'JARVIS’te V4 / LLM-Prop hacim kazanımlarının noktasal %95 bootstrap aralıklarını gösterdim.',
        f'Üç dış kohortta sırasıyla {pct(gj[0])}, {pct(gj[1])} ve {pct(gj[2])} MAE kazanımı ölçtüm. Kayıtlı 2.000 tekrarlı bileşim-grubu bootstrap aralıklarını doğrudan kullandım; rapor için yeniden örnekleme veya model seçimi yapmadım.',
        lambda: ci_chart(d, 'jarvis'), tuple((pct(gj[i]),LABELS[c]+' kazanımı') for i,c in enumerate(COHORTS)))
    add('Dış veride fizik kontrolünün ötesini sınadım',
        'V4’ün donmuş No-RAG fizik kontrolüne göre ek MAE kazanımını karşılaştırdım.',
        f'V4’ü komşusuz fizik kontrolüyle kıyasladığımda standartta {pct(ctrl[0])}, OOD’de {pct(ctrl[1])}, streste {pct(ctrl[2])} nokta kazanımı gördüm. Standart ve stres kanıtını güçlü buldum; OOD’deki rank testi ayrımını ayrı tuttum.',
        lambda: ci_chart(d, 'jarvis', 'V4_vs_llmprop_physics_control'))
    add('İstatistiksel kanıtı tek p-değerine indirgemedim',
        'JARVIS’te aynı bileşim grupları üzerindeki iki birincil testi ve CI95’i birlikte gösterdim.',
        'Yirmi dört testlik Holm ailesini korudum ve sadece anlamlı görünen testi seçmedim. Standart ve streste iki test de V4 lehine destek verirken OOD’de Wilcoxon ile ortalama hataya dayalı kanıtın ayrıştığını gördüm.',
        lambda: stats_table(d, 'jarvis'))
    add('OOD’de ortalama ile tipik hatayı ayırdım',
        'JARVIS OOD’de eşleştirilmiş hata farklarını yalnızca betimleyici olarak çizdim.',
        f'OOD’de MAE düşerken MedAE’nin {tr(d.metrics("jarvis","composition_ood","LLM_Prop")["MedAE"])} Å³’ten {tr(d.metrics("jarvis","composition_ood","V4")["MedAE"])} Å³’e çıktığını gördüm. Büyük hatalardaki bazı düzeltmelerin ortalamayı iyileştirmesiyle uyumlu bu ayrımı, Wilcoxon p={ptext(ood_tests["wilcoxon_p_holm"])} ve t p={ptext(ood_tests["paired_t_p_holm"])} ile birlikte raporladım.',
        lambda: paired_tail(d), ((pct(gj[1]),'OOD MAE kazanımı'),
            (ptext(ood_tests['wilcoxon_p_holm']),'Holm-Wilcoxon p'),(ptext(ood_tests['paired_t_p_holm']),'Holm-eşleştirilmiş t p')))
    add('Negatif R² sınırını saklamadım',
        'JARVIS rejimlerinde R² değerlerini sıfır referansıyla birlikte gösterdim.',
        f'V4’ün OOD R²’sini {tr(d.metrics("jarvis","composition_ood","V4")["R2"],3)}, stres R²’sini {tr(d.metrics("jarvis","structural_stress","V4")["R2"],3)} ölçtüm. Bu rejimlerde test kümesinin kendi ortalamasını kullanan sabit referansın gerisinde kaldığımı gördüm; LLM-Prop’ı geçmeyi mutlak yeterlilik olarak yorumlamadım.',
        lambda: bars_metrics(d, 'jarvis', 'R2'))
    add('Tahminleri gerçek hücre hacmiyle yüzleştirdim',
        'Kilitli JARVIS satırlarında temel model ve V4 tahminlerini aynı referansa karşı çizdim.',
        'Her nokta için aynı kristalin iki tahminini, değiştirilmemiş kaynak hücre hacmiyle karşılaştırdım. Diyagonalden sapmayı ve büyük hücrelerde kalan hatayı görünür tuttum; bu referansın DFT yapısından türetildiğini, deneysel hacim olmadığını belirttim.',
        lambda: scatter(d))
    add('Deneyi kapatıp yeni soruları ayrı tuttum',
        'Mevcut lockbox’ı yeniden ayar için kullanmadan sonraki deney sırasını planladım.',
        'Donmuş V4 ile ayrı bir kaynakta hacim kazanımı ölçtüm; OOD kanıtının sınırını ve stres hatasını açık bıraktım. Bundan sonraki çalışmada kaynak/fonksiyonel farkını ve eş-girdili kanal ablationlarını ayrı veriyle sınamayı planladım; bu 600 kristali son doğrulama olarak korudum.',
        lambda: flow(['Mevcut deneyi kapattım','DFT kaynak farkı','Eş-girdili kanal testi','Yeni kör örneklem','Yeni donmuş sürüm'],
            [BLACK,BLUE,PURPLE,ORANGE,GREEN]))
    add('Sonuçları bu kayıtlarla izlenebilir tuttum',
        'Raporun dayandığı sonuç dosyalarını ve yorum sınırlarını kaydettim.',
        'MP sonuçlarını keşifsel, JARVIS sonuçlarını yerel kayıtlarla denetlenmiş dış doğrulama olarak sundum. Bilinmeyen ön eğitim maruziyetini, farklı DFT kaynağını ve No-RAG kontrolünün tek başına nedensel kanal ayrımı yapamadığını sınır olarak yazdım.',
        lambda: table_figure(['Kayıt','Kapsam','İddia sınırı'],[
            ['physics_v4','2.000 MP: donmuş V3 / V4','Mimari geliştirilirken sonuçlar görüldü'],
            ['final_advisor','No-RAG fizik kontrolü ve 24-test ailesi','Belirli kontrolün ötesinde karşılaştırma'],
            ['jarvis_lockbox_600','200 + 200 + 200 dış kristal','Yerel kimlik/yapı ayrıklığı; ön eğitim bilinmiyor'],
            ['Kaynak hedef','JARVIS gevşetilmiş hücre hacmi','Deneysel ölçüm veya formül-only görev değil']],[.21,.38,.41]))
    return pages


def overview(d):
    fig, axs = axes(2)
    for ax, dataset, title in ((axs[0], 'mp', 'MP - keşifsel'), (axs[1], 'jarvis', 'JARVIS - dış doğrulama')):
        values = [d.gain(dataset,c) for c in COHORTS]
        bars = ax.bar(range(3), values, color=BLACK, width=.58)
        label_bars(ax, bars, lambda v: pct(v,1))
        ax.set_xticks(range(3), [LABELS[c].replace(' ', '\n') for c in COHORTS], fontsize=9)
        ax.set_title(title)
        style_axis(ax, 'LLM-Prop’a göre MAE kazanımı')
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:pct(v,0)))
    return fig


def draw_text(c, text, x, top, width, max_height, font_size=12.0, bold=False, align=0):
    style = ParagraphStyle('body', fontName='ReportSans-Bold' if bold else 'ReportSans',
        fontSize=font_size, leading=font_size*1.43, textColor=HexColor(BLACK), alignment=align,
        spaceBefore=0, spaceAfter=0, splitLongWords=False)
    paragraph = Paragraph(xml.escape(text).replace('\n','<br/>'), style)
    actual_w, actual_h = paragraph.wrap(width, max_height)
    if actual_h > max_height + .1:
        raise ValueError('Metin ayrılan alana sığmıyor; sessiz küçültme/kırpma yapılmadı: ' + text[:90])
    paragraph.drawOn(c, x, top-actual_h)
    return actual_h


def draw_cards(c, cards):
    if not cards:
        return
    count = len(cards)
    if count not in (3,4):
        raise ValueError('KPI sırası 3 veya 4 kart olmalıdır.')
    gap, left, total = 14., 40., W-80.
    width = (total-gap*(count-1))/count
    for i,(value,label) in enumerate(cards):
        x = left+i*(width+gap)
        c.setFillColor(HexColor(CARD))
        c.setStrokeColor(HexColor(LINE))
        c.setLineWidth(.65)
        c.roundRect(x,24,width,62,7,fill=1,stroke=1)
        c.setFillColor(HexColor(BLACK))
        c.setFont('ReportSans-Bold',19)
        if pdfmetrics.stringWidth(str(value),'ReportSans-Bold',19) > width-18:
            raise ValueError('KPI değeri kart genişliğini aşıyor: ' + str(value))
        c.drawCentredString(x+width/2,57,str(value))
        c.setFont('ReportSans',9.8)
        c.drawCentredString(x+width/2,37,str(label))


def export_figure(page, index, directory, signature, dpi):
    base = directory / f'figure_{index:02d}'
    manifest = base.with_suffix('.json')
    definition = {'signature': signature, 'figure': index, 'title': page.title, 'dpi': dpi, 'version': VERSION}
    paths = {suffix: base.with_suffix('.'+suffix) for suffix in ('png','pdf','svg')}
    if manifest.exists():
        old = read(manifest)
        if old.get('definition') == definition and all(p.is_file() and sha(p)==old.get('files',{}).get(s) for s,p in paths.items()):
            print(f'[figure cache] {index:02d} {page.title}',flush=True)
            return paths['png']
    fig = page.figure()
    if page.cover:
        fig.set_size_inches(12.2, 2.5)
    # All titles, annotations, legends, tick labels and diagram text are black.
    for item in fig.findobj(match=Text):
        item.set_color(BLACK)
    for ax in fig.axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    fig.patch.set_facecolor(WHITE)
    try:
        for suffix,path in paths.items():
            temporary = path.with_name(path.name+'.tmp')
            fig.savefig(temporary, format=suffix, dpi=dpi, facecolor=WHITE,
                        metadata={'Creator':'Frozen research results report'} if suffix=='pdf' else None)
            temporary.replace(path)
    finally:
        plt.close(fig)
    save(manifest, {'definition':definition,'files':{s:sha(p) for s,p in paths.items()}})
    print(f'[figure saved] {index:02d} {page.title}',flush=True)
    return paths['png']


def verify_and_preview(pdf, directory, expected_pages, preview_dpi):
    import fitz
    directory.mkdir(parents=True,exist_ok=True)
    with fitz.open(pdf) as document:
        if len(document) != expected_pages:
            raise ValueError('PDF sayfa sayısı içerik planıyla uyuşmuyor.')
        for i,page in enumerate(document):
            if abs(page.rect.width-W)>.2 or abs(page.rect.height-H)>.2:
                raise ValueError('16:9 sayfa boyutu doğrulanamadı.')
            for block in page.get_text('dict')['blocks']:
                for line in block.get('lines',[]):
                    for span in line.get('spans',[]):
                        if not span.get('text','').strip():
                            continue
                        if span['color'] not in (0x111111,0x222222):
                            raise ValueError('PDF metninde renkli yazı bulundu.')
                        x0,y0,x1,y1=span['bbox']
                        if x0<25 or x1>W-25 or y0<15 or y1>H-15:
                            raise ValueError('Sayfa sınırına taşan metin: '+span['text'])
                        if '\ufffd' in span['text'] or '\u25a0' in span['text']:
                            raise ValueError('Font / Unicode karakter sorunu bulundu.')
            if preview_dpi:
                page.get_pixmap(dpi=preview_dpi,alpha=False).save(directory/f'page_{i+1:02d}.png')
    return {'pages':expected_pages,'page_points':[W,H],'text_colors':['#111111','#222222'],
        'headers_footers_page_numbers':False,'preview_dpi':preview_dpi,
        'visual_review':'PNG previews generated for user inspection; automated checks do not replace visual review'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--output',type=Path)
    p.add_argument('--dpi',type=int,default=400)
    p.add_argument('--preview-dpi',type=int,default=110)
    p.add_argument('--check-dependencies',action='store_true')
    args=p.parse_args()
    fonts,family=register_fonts()
    configure_plots(family)
    if args.check_dependencies:
        import fitz
        print(json.dumps({'font':family,'packages':{n:importlib.metadata.version(n)
            for n in ('reportlab','matplotlib','numpy','pymupdf')}},ensure_ascii=False),flush=True)
        return
    if args.dpi<300 or not 0<=args.preview_dpi<=300:
        raise ValueError('Şekil çözünürlüğü en az 300 DPI; önizleme 0..300 DPI olmalıdır.')
    result=FrozenResults(args.root)
    assets=args.root/'results/real_research/final_pdf_report'
    figures=assets/'figures'
    figures.mkdir(parents=True,exist_ok=True)
    output=(args.output or args.root/'Kristal_LLMProp_Router_Raporu.pdf').resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    pages=build_pages(result)
    definition={'version':VERSION,'script_sha256':sha(__file__),'sources':result.sources,
        'fonts':{str(f):sha(f) for f in fonts},'dpi':args.dpi,'page_points':[W,H],
        'palette':[BLUE,ORANGE,GREEN,PURPLE,ROSE,SLATE,BLACK],
        'text_colors':[BLACK,DARK],'headers_footers_watermarks':False,
        'first_person_turkish':True,'new_model_or_statistics_runs':False,
        'pages':len(pages),'packages':{n:importlib.metadata.version(n) for n in ('reportlab','matplotlib','numpy','pymupdf')}}
    signature=hashlib.sha256(json.dumps(definition,sort_keys=True).encode()).hexdigest()
    image_paths=[]
    for i,page in enumerate(pages,1):
        image_paths.append(export_figure(page,i,figures,signature,args.dpi))
    temporary=output.with_name(output.name+'.tmp')
    pdf=canvas.Canvas(str(temporary),pagesize=(W,H),pageCompression=1)
    pdf.setTitle('Kristal Özellik Tahmininde RAG-Router Mimarisi ve LLM-Prop Karşılaştırma Deneyi')
    pdf.setAuthor('Akif Emre Çakıcı')
    pdf.setSubject('Donmuş MP ve JARVIS sonuçlarıyla teknik karşılaştırma')
    for i,(page,image_path) in enumerate(zip(pages,image_paths),1):
        pdf.setFillColor(HexColor(WHITE))
        pdf.rect(0,0,W,H,fill=1,stroke=0)
        if page.cover:
            draw_text(pdf,page.title,40,505,W-80,90,font_size=25,bold=True)
            draw_text(pdf,'Deneysel Teknik Rapor | Akif Emre Çakıcı | Ekim 2026',40,405,W-80,25,font_size=12)
            pdf.drawImage(str(image_path),40,210,width=W-80,height=172,preserveAspectRatio=True,anchor='c',mask='auto')
        else:
            draw_text(pdf,page.title,40,510,W-80,51,font_size=21.5,bold=True)
            pdf.drawImage(str(image_path),40,210,width=W-80,height=250,preserveAspectRatio=True,anchor='c',mask='auto')
        caption='Şekil '+str(i)+'. '+page.caption
        pdf.setFillColor(HexColor(BLACK))
        pdf.setFont('ReportSans-Italic',10.5)
        if pdfmetrics.stringWidth(caption,'ReportSans-Italic',10.5)>W-80:
            raise ValueError('Şekil açıklaması tek satıra sığmıyor: '+caption)
        pdf.drawCentredString(W/2,192,caption)
        draw_text(pdf,page.narrative,44,174,W-88,77,font_size=11.8)
        draw_cards(pdf,page.kpis)
        pdf.showPage()
        print(f'[PDF page] {i}/{len(pages)} {page.title}',flush=True)
    pdf.save()
    qa=verify_and_preview(temporary,assets/'previews',len(pages),args.preview_dpi)
    if output.exists():
        backup=assets/('previous_report.'+sha(output)[:12]+'.pdf')
        if not backup.exists():
            shutil.copyfile(output,backup)
    temporary.replace(output)
    save(assets/'report_manifest.json',{'definition':definition,'signature':signature,
        'output':str(output),'pdf_sha256':sha(output),'qa':qa,
        'figure_files':[str(path) for path in image_paths]})
    print('[complete]',output,flush=True)
    print('[figures]',figures,flush=True)
    print('[previews]',assets/'previews',flush=True)


if __name__=='__main__':
    main()
