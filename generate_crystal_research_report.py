"""A4 technical report from saved scores and predictions. No model or API calls."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parent
MAIN = ROOT/'v10_final_internship_router/volume_fix/artifacts'
AF = ROOT/'safe_router_followup/aflow_rest_study/llmprop_router_confirmation'
TITLE = 'Kristal Özellik Tahmininde Çok Uzmanlı RAG-Router ve LLM-Prop Karşılaştırması'
AUTHOR = 'Akif Emre Çakıcı'
INK, BODY, WHITE, CARD, GRID = '#111111','#222222','#FFFFFF','#F7F7F7','#DADDE0'
BLUE, ORANGE, GREEN, PURPLE, RED, GRAY = '#2E6B8E','#D9824F','#2A8C68','#705E8C','#B35962','#7D8085'
PALE = ('#E4EEF3','#FAEDE4','#E8F3ED','#EFEAF3','#F4E9EB','#EEEEEF')
ARM = ('llmprop','vector','hybrid','graph','hyde','structured')
ARM_NAMES = ('LLM-Prop','Vector','Hybrid','Graph','HyDE','Structured')
ARM_COLORS = (GRAY,BLUE,ORANGE,GREEN,PURPLE,RED)
KEYS = tuple(a+'_'+b for a in ('mp','jarvis') for b in ('standard','composition_ood','structural_stress'))
SHORT = ('MP Standart','MP OOD','MP Stres','JARVIS Standart','JARVIS OOD','JARVIS Stres')
PROPS = {'band_gap':('Bant aralığı','MAE','eV'),'volume':('Birim hücre hacmi','MAE','Å³'),
         'is_gap_direct':('Bant aralığı türü','Brier','')}
W,H = A4
M = 45
CW = W-2*M
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.2,'text.color':INK,
    'axes.labelcolor':INK,'axes.edgecolor':GRID,'axes.titlecolor':INK,'xtick.color':INK,'ytick.color':INK,
    'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,
    'grid.color':GRID,'grid.alpha':.65,'figure.facecolor':WHITE,'savefig.facecolor':WHITE,
    'axes.axisbelow':True,'legend.labelcolor':INK})


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def require(path, expected):
    if sha(path)!=expected:
        raise ValueError('Kayıtlı dosyanın özeti uyuşmuyor: '+str(path))


def num(x,d=2):
    if x is None: return '—'
    return f'{x:,.{d}f}'.replace(',','_').replace('.',',').replace('_','.')


def perc(x,d=1): return '%'+num(x,d)


def pvalue(x):
    if x is None: return '—'
    if x>=.001: return num(x,4)
    a,b=f'{x:.2e}'.split('e')
    return a.replace('.',',')+' × 10^'+str(int(b))


def roc(y,p):
    order=np.argsort(-p,kind='stable')
    y,s=y[order],p[order]
    ends=np.r_[np.flatnonzero(np.diff(s)!=0),len(s)-1]
    t=np.r_[0,np.cumsum(y)[ends]]
    f=np.r_[0,(np.arange(1,len(s)+1)-np.cumsum(y))[ends]]
    return f/f[-1],t/t[-1]


def ap_curve(y,p):
    order=np.argsort(-p,kind='stable')
    a,s=y[order],p[order]
    ends=np.r_[np.flatnonzero(np.diff(s)!=0),len(s)-1]
    t=np.cumsum(a)[ends]
    return np.r_[0,t/a.sum()],np.r_[1,t/(ends+1)]


class Data:
    def __init__(self):
        e=MAIN/'evaluation.json'; lock=MAIN/'all_predictions_frozen.json'
        receipt=read(MAIN/'score_commit.json')
        require(e,receipt['artifacts'][str(e)])
        require(lock,receipt['prediction_lock_sha256'])
        self.e,self.lock=read(e),read(lock)
        if self.e['prediction_lock_sha256']!=sha(lock): raise ValueError('Evaluation lock changed.')
        self.train=read(ROOT/'v9_pure_equal_router/artifacts/inputs/manifest.json')['datasets']['train']['rows']
        self.hist=read(ROOT/'crystal_report_electronic_audit.json')
        if self.hist['evaluation_sha256']!=sha(e): raise ValueError('Sensitivity audit mismatch.')
        self.band_rule=read(ROOT/'v10_final_internship_router/regime_router/artifacts/policy_frozen.json')['targets']['band_gap']
        self.af=read(AF/'evaluation.json')
        self.af_v10=read(AF/'frozen_v10_band_gap_audit.json')
        require(AF/'evaluation.json',self.af_v10['aflow_evaluation_sha256'])
        require(AF/'final_prediction_lock.json',self.af['prediction_lock_sha256'])
        require(ROOT/'v10_final_internship_router/regime_router/artifacts/policy_frozen.json',self.af_v10['policy_sha256'])
        audit=(AF/'independent_audit.log').read_bytes()
        audit_text=audit.decode('utf-16') if audit.startswith((b'\xff\xfe',b'\xfe\xff')) else audit.decode('utf-8-sig')
        if 'Verified: immutable protocol' not in audit_text: raise ValueError('Independent AFLOW audit not found.')
        labels={}
        self.pred,self.truth={},{}
        for name in KEYS:
            spec=self.lock['cohorts'][name]; path=Path(spec['labels'])
            if path not in labels:
                require(path,spec['label_sha256'])
                with path.open(encoding='utf-8-sig',newline='') as f:
                    labels[path]={r['material_id']:r for r in csv.DictReader(f)}
            pathp=MAIN/'predictions'/(name+'.npz')
            require(pathp,self.lock['artifacts'][str(pathp)])
            with np.load(pathp,allow_pickle=False) as z: b={k:z[k] for k in z.files}
            ids=b['ids'].tolist()
            if len(ids)!=spec['rows'] or len(set(ids))!=len(ids): raise ValueError('Invalid saved cohort IDs.')
            self.pred[name]=b;self.truth[name]={}
            for target in spec['properties']:
                raw=[labels[path][i][target] for i in ids]
                y=np.array([float({'true':'1','false':'0'}.get(str(x).strip().lower(),x)) for x in raw])
                self.truth[name][target]=y
                for method,p in [('llmprop',b[target+'_experts'][:,0]),('v10_router',b[target+'_router'])]:
                    m=PROPS[target][1]
                    loss=np.mean((y-p)**2 if m=='Brier' else np.abs(y-p))
                    np.testing.assert_allclose(loss,self.prop(name,target)['metrics'][method][m],atol=1e-10,rtol=0)
        if sum(self.prop(k,'volume')['n'] for k in KEYS)!=2599: raise ValueError('Unexpected historical cohort size.')
        scaled=read(ROOT/'v8_true_router/artifacts/evaluation_scores/evaluation.json')['cohorts']
        self.scaled=[]
        for k in KEYS:
            if scaled[k]['n']!=self.prop(k,'volume')['n']:raise ValueError('Scaled cohort size differs.')
            m=scaled[k]['properties']['volume']['metrics']
            self.scaled.append(100*(1-m['selected_policy']['MAE']/m['llmprop']['MAE']))
        aflock=read(AF/'final_prediction_lock.json')
        predfile=AF/'final_predictions.npz'
        require(predfile,aflock['artifacts'][str(predfile)])
        with np.load(predfile,allow_pickle=False) as z:self.af_pred={k:z[k] for k in z.files}
        self.af_y=[]
        for i in self.af_pred['ids']:
            lab=AF/'sealed_targets/final'/(i.split(':')[1]+'.json')
            require(lab,self.af['target_checkpoints'][str(lab)])
            self.af_y.append(read(lab)['targets']['band_gap'])
        self.af_y=np.asarray(self.af_y)

    def prop(self,k,t): return self.e['cohorts'][k]['properties'][t]
    def metric(self,k,t,m,a='v10_router'):return self.prop(k,t)['metrics'][a][m]
    def contrast(self,k,t):return self.prop(k,t)['contrasts_v10']['llmprop']
    def values(self,t,m,keys,methods=('llmprop','v10_router')):
        return [[self.metric(k,t,m,a) for k in keys] for a in methods]
    def arrays(self,k,t):
        b=self.pred[k]
        return self.truth[k][t],b[t+'_experts'][:,0],b[t+'_router']


class Book:
    def __init__(self,path):
        fonts=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
        for name,file in [('Regular','segoeui.ttf'),('Bold','segoeuib.ttf'),('Italic','segoeuii.ttf')]:
            pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
        self.c=Canvas(str(path),pagesize=A4,pageCompression=1)
        self.c.setTitle(TITLE);self.c.setAuthor(AUTHOR)
        self.c.setSubject('MP/JARVIS RAG-Router karşılaştırması ve AFLOW yöntem denetimi')
        self.pages=0;self.figures=0;self.y=0
        self.last_part=None

    def para(self,s,x,y,w,sz=11,face='Regular',align=0,leading=None,draw=True):
        style=ParagraphStyle('x',fontName=face,fontSize=sz,leading=leading or sz*1.36,
                             textColor=HexColor(INK if face=='Bold' else BODY),alignment=align)
        p=Paragraph(escape(str(s)),style);_,h=p.wrap(w,H)
        if draw:
            if y+h>H-35:raise ValueError(f'Page {self.pages}, text overflow: {s}')
            p.drawOn(self.c,x,H-y-h)
        return h

    def rect(self,x,y,w,h,fill=CARD,stroke=None):
        self.c.setFillColor(HexColor(fill))
        if stroke:self.c.setStrokeColor(HexColor(stroke))
        self.c.rect(x,H-y-h,w,h,fill=1,stroke=int(stroke is not None))

    def rule(self,x,y,w,color=GRID,thickness=.6):
        self.c.setStrokeColor(HexColor(color));self.c.setLineWidth(thickness)
        self.c.line(x,H-y,x+w,H-y)

    def start(self,part,title,lead=None):
        if self.pages:self.c.showPage()
        self.pages+=1;self.y=45
        self.rect(0,0,W,H,WHITE)
        if part!=self.last_part:
            self.y+=self.para(part.upper(),M,self.y,CW,9,'Bold')+10
        else:
            self.y+=6
        self.last_part=part
        title=title if self.pages==1 else f'{self.pages-1:02d}. {title}'
        self.y+=self.para(title,M,self.y,CW,24 if self.pages==1 else 21,'Bold',leading=27)+12
        self.rule(M,self.y,CW)
        self.y+=15
        if lead:self.p(lead,11.6,'Bold')

    def p(self,s,sz=11,face='Regular'):
        self.y+=self.para(s,M,self.y,CW,sz,face)+10

    def paras(self,*texts):
        for t in texts:self.p(t)

    def caption(self,s):
        self.figures+=1
        self.y+=self.para(f'Şekil {self.figures}. {s}',M,self.y+4,CW,9.1,'Italic',align=1)+13

    def note(self,title,s):
        w=CW-24; y=self.y+8
        h=self.para(s,M+12,y+25,w,10,draw=False)+37
        if y+h>H-35:raise ValueError(f'Page {self.pages}: note overflow')
        self.rect(M,y,CW,h,CARD)
        self.para(title,M+12,y+8,w,9.7,'Bold')
        self.para(s,M+12,y+25,w,10)
        self.y=y+h+10

    def tiles(self,items):
        gap=7; w=(CW-gap*(len(items)-1))/len(items);y=self.y+4
        for i,(a,b) in enumerate(items):
            x=M+i*(w+gap)
            self.rect(x,y,w,66,PALE[i%len(PALE)],GRID)
            self.para(a,x+5,y+9,w-10,16,'Bold',align=1)
            self.para(b,x+5,y+35,w-10,9.3,align=1)
        self.y+=84

    def table(self,heads,rows,widths=None,sz=9.4):
        widths=[CW/len(heads)]*len(heads) if widths is None else [x*CW/sum(widths) for x in widths]
        self.y+=5
        for i,row in enumerate([heads,*rows]):
            face='Bold' if i==0 else 'Regular'
            h=13+max(self.para(v,0,0,w-13,sz,face,draw=False) for v,w in zip(row,widths))
            if self.y+h>H-40:raise ValueError(f'Page {self.pages}: table overflow')
            if i==0 or i%2==1:self.rect(M,self.y,CW,h,PALE[0] if i==0 else CARD)
            x=M
            for v,w in zip(row,widths):
                self.para(v,x+6,self.y+6,w-13,sz,face)
                x+=w
            self.rule(M,self.y+h,CW)
            self.y+=h
        self.y+=10

    def flow(self,items,caption):
        for i,(name,desc) in enumerate(items):
            y=self.y; h=max(42,self.para(desc,M+152,y+8,CW-163,9.8,draw=False)+16)
            self.rect(M,y,CW,h,PALE[i%len(PALE)],GRID)
            self.para(f'{i+1:02d}  {name}',M+10,y+8,137,10.3,'Bold')
            self.para(desc,M+152,y+8,CW-163,9.8)
            self.y+=h
            if i+1<len(items):
                self.para('↓',M,self.y,CW,9,align=1)
                self.y+=14
        self.caption(caption)

    def plot(self,fig,caption,height=260):
        y=self.y+4
        if y+height>H-61:raise ValueError(f'Page {self.pages}: plot overflow')
        raw=io.BytesIO()
        fig.savefig(raw,format='png',dpi=175)
        plt.close(fig)
        raw.seek(0)
        self.c.drawImage(ImageReader(raw),M,H-y-height,width=CW,height=height,
                         preserveAspectRatio=True,anchor='c')
        self.y=y+height
        self.caption(caption)

    def finish(self): self.c.showPage();self.c.save()


def figax():
    return plt.subplots(figsize=(7.4,3.75),layout='constrained')


def grouped(labels,values,names=('LLM-Prop','RAG-Router'),colors=(GRAY,INK),d=3,ylabel=None):
    fig,ax=figax(); x=np.arange(len(labels)); w=.77/len(values)
    for j,(name,v) in enumerate(zip(names,values)):
        bars=ax.bar(x+(j-(len(values)-1)/2)*w,v,w*.9,label=name,color=colors[j])
        if len(values)<=3:ax.bar_label(bars,labels=[num(a,d) for a in v],padding=3,fontsize=8,color=INK)
    ax.set_xticks(x,labels)
    ax.margins(y=.20);ax.grid(axis='y');ax.legend(loc='upper left',ncol=min(len(values),3))
    if ylabel:ax.set_ylabel(ylabel)
    return fig


def forest(labels,points,intervals,unit):
    f,a=figax()
    for i,(x,(lo,hi)) in enumerate(zip(points,intervals)):
        a.plot([lo,hi],[i,i],lw=2,color=BLUE)
        a.scatter([x],[i],color=INK,zorder=3,s=23)
    a.axvline(0,color=GRAY,ls='--',lw=1);a.grid(axis='x')
    a.set_yticks(range(len(labels)),labels);a.invert_yaxis();a.set_xlabel(unit)
    return f


def errdist(y,b,r,unit,kind='ecdf'):
    f,a=figax();e1,e2=np.abs(y-b),np.abs(y-r)
    if kind=='ecdf':
        for c,n,e in [(GRAY,'LLM-Prop',e1),(INK,'RAG-Router',e2)]:
            x=np.sort(e);a.step(np.log10(1+x),np.arange(1,len(e)+1)/len(e),where='post',color=c,label=n,lw=1.6)
        a.set_xlabel(f'log₁₀(1 + mutlak hata / {unit})');a.set_ylabel('Kümülatif pay')
    elif kind=='scatter':
        u,v=np.log10(1+e1),np.log10(1+e2)
        mx=max(u.max(),v.max())
        a.plot([0,mx],[0,mx],ls='--',color=GRAY,label='Eşit hata')
        changed=np.abs(b-r)>1e-10
        a.scatter(u[~changed],v[~changed],s=8,color=GRAY,alpha=.30,label='Tahmin aynı')
        a.scatter(u[changed],v[changed],s=9,color=BLUE,alpha=.48,label='Tahmin değişti')
        a.set_xlabel(f'LLM-Prop, log₁₀(1 + hata / {unit})');a.set_ylabel('RAG-Router, aynı ölçek')
    else:
        z=e1-e2
        cap=max(1e-6,np.quantile(abs(z),.98))
        a.hist(np.clip(z,-cap,cap),bins=32,color=BLUE,edgecolor=WHITE)
        a.axvline(0,ls='--',color=INK,label='Sıfır fark')
        a.set_xlabel(f'LLM-Prop hatası − Router hatası ({unit})');a.set_ylabel('Kristal sayısı')
    a.grid(alpha=.3);a.legend(loc='best')
    return f


def routing_plot(labels,vals,weight=False):
    f,a=figax();vals=np.asarray(vals);left=np.zeros(len(labels))
    for j,(n,col) in enumerate(zip(ARM_NAMES,ARM_COLORS)):
        z=vals[:,j]
        a.barh(labels,z,left=left,color=col,label=n,height=.52)
        for i,v in enumerate(z):
            if v>=((.075 if weight else max(vals.sum(axis=1))*.075)):
                a.text(left[i]+v/2,i,perc(100*v,0) if weight else num(v,0),
                       va='center',ha='center',fontsize=8,color=INK,
                       bbox=dict(facecolor=CARD,edgecolor='none',pad=1.2))
        left+=z
    a.invert_yaxis();a.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=3,fontsize=8)
    if weight:
        ticks=np.linspace(0,1,6);a.set_xticks(ticks,[perc(100*t,0) for t in ticks])
    else:a.set_xlabel('Baskın uzman sayısı')
    return f


def donut_pair(train,sizes):
    f,axs=plt.subplots(1,2,figsize=(7.4,3.35),layout='constrained')
    for a,vals,labels,cols in zip(axs,[(train,sum(sizes)),(sum(sizes[:3]),sum(sizes[3:]))],
            [('Eğitim','Değerlendirme'),('MP','JARVIS')],[(BLUE,GRAY),(GREEN,ORANGE)]):
        a.pie(vals,colors=cols,startangle=90,wedgeprops={'width':.29,'edgecolor':WHITE})
        a.text(0,0,num(sum(vals),0),ha='center',va='center',fontweight='bold',fontsize=14,color=INK)
        a.legend([f'{l}: {num(v,0)} ({perc(100*v/sum(vals))})' for l,v in zip(labels,vals)],
                 loc='lower center',bbox_to_anchor=(.5,-.11),fontsize=8.7)
    return f


def loss_heat(d,t,keys):
    m=PROPS[t][1]
    methods=(*ARM,'v10_router')
    table=np.array(d.values(t,m,keys,methods)).T
    f,a=figax()
    scale=(table-table.min(axis=1)[:,None])/np.maximum(np.ptp(table,axis=1)[:,None],1e-12)
    from matplotlib.colors import LinearSegmentedColormap
    a.imshow(scale,cmap=LinearSegmentedColormap.from_list('rank',['#B9D8CF','#FFFFFF','#EED7C8']),aspect='auto')
    a.set_yticks(range(len(keys)),[SHORT[KEYS.index(k)] for k in keys])
    a.set_xticks(range(len(methods)),[*ARM_NAMES,'Router'],rotation=25,ha='right')
    for i in range(len(keys)):
        for j in range(len(methods)): a.text(j,i,num(table[i,j],3 if t!='volume' else 1),ha='center',va='center',fontsize=8)
    return f


def method_pages(r,d):
    sizes=[d.prop(k,'volume')['n'] for k in KEYS]
    gain=lambda k,t:d.contrast(k,t)['gain_percent']
    r.start('Teknik araştırma raporu',TITLE)
    r.p(AUTHOR,12,'Bold')
    r.p('Aynı maskeli kristal betimiyle çalışan iki tahmin düzeni karşılaştırılmıştır: tek başına LLM-Prop ve LLM-Prop’u metin, bileşim ve komşuluk kanıtıyla destekleyen RAG-Router. İnceleme, bant aralığı, doğrudan/dolaylı bant aralığı türü ve birim hücre hacmini ayrı ölçütlerle ele alır.')
    r.tiles([(num(sum(sizes),0),'MP/JARVIS kristali'),(num(d.train,0),'Eğitim komşusu'),
             (perc(gain(KEYS[2],'band_gap'),2),'MP Stres · bant aralığı MAE düşüşü')])
    gs=[gain(k,t) for t,ks in [('band_gap',KEYS[:3]),('is_gap_direct',KEYS[:3]),('volume',KEYS)] for k in ks]
    f,a=figax()
    tags=['Bant aralığı\nMAE','Direct/Indirect\nBrier','Hacim\nMAE']
    z=np.array([gs[:3],gs[3:6],[min(gs[6:]),np.median(gs[6:]),max(gs[6:])]])
    for i,vs in enumerate(z):
        a.plot([min(vs),max(vs)],[i,i],lw=3,color=BLUE)
        a.scatter(vs,[i]*len(vs),color=INK,s=28,zorder=3)
    a.set_yticks(range(3),tags);a.invert_yaxis();a.set_xlabel('LLM-Prop’a göre hata azalması (%)');a.grid(axis='x')
    r.plot(f,'Üç hedefte göreli hata azalması. Hacimde altı kümenin alt sınırı, medyanı ve üst sınırı gösterilir.',205)
    r.p(f'LLM-Prop’a göre MP bant aralığı MAE’si {perc(min(gs[:3]),2)}–{perc(max(gs[:3]),2)}, '
        f'Direct/Indirect Brier hatası {perc(min(gs[3:6]),2)}–{perc(max(gs[3:6]),2)} düştü. '
        f'Saf metinle hacimde en büyük MAE düşüşü {perc(max(gs[6:]),2)} oldu.')
    r.note('Sonuçların kapsamı','Ana MP/JARVIS karşılaştırması geriye dönüktür. AFLOW sonuçları ayrı bölümde ele alınır. RAG-Router’ın LLM-Prop’a göre üstünlüğü ile dinamik uzman seçiminin kendi başına katkısı aynı iddia değildir.')

    r.start('A / Araştırma tasarımı','Araştırma sorusu ve okuma sırası')
    r.paras('Temel soru, tek başına LLM-Prop’a kıyasla, aynı sorgu metninden yararlanan birden çok uzmanı hedefe göre birleştirmenin hatayı azaltıp azaltmadığıdır. Modelin her kristalde tahmin değiştirmesi bir amaç değildir. Özellikle hacimde yeterli destek bulunmadığında başlangıç tahmininin korunması, yöntemin tanımlı bir parçasıdır.',
            'Üç hedef farklı sonuçlar doğurabilir. Hacimde hücre boyutu, bant aralığında elektronik yapı ve sınıflandırmada pozitif/negatif sınıf tanımı önem taşır. Bu nedenle ortalama hata, ayrım gücü ve olasılık hatası tek bir başarı yüzdesinde toplanmamıştır.')
    r.table(['Bölüm','İçerik','Okuma amacı'],[
        ('A · Tasarım','Veri, girdi sınırı, uzman kanalları ve karar kuralları','Yöntemin sınanabilir tanımı'),
        ('B · Ana sonuçlar','MP elektronik hedefleri; MP/JARVIS hacim; hata ve karar dağılımları','Sonuç, belirsizlik ve davranış'),
        ('C · AFLOW','Kilitli karşılaştırma ve donmuş rejim kuralının yeniden uygulanması','Dış kaynakta aktarım sınırları'),
        ('D · Sonuç','İddia sınırları ve yeniden üretim dosyaları','Danışman ve hakem incelemesi')],[20,48,32],10)
    r.caption('Raporun teknik okuma haritası.')
    r.note('Karşılaştırma birimi','İki yöntemin hataları aynı kristallerde eşleştirilmiştir. Alt gruplar ve kontrol modelleri ana sonucun neye dayanıp neye dayanmadığını açıklamak için kullanılır.')

    r.start('A / Araştırma tasarımı','Başlangıç modeli ve eklenen katmanlar')
    r.paras('LLM-Prop, kristalin doğal dil betiminden doğrudan bir özellik tahmini veya sınıf skoru üretir. Bu çalışmada resmî ağırlıklar yeniden eğitilmemiştir. Tabanın her örnek için ürettiği değer, hem karşılaştırma kolu hem de bazı güvenli düzeltmelerin başlangıç noktasıdır.',
            'RAG-Router, aynı sorgu üzerinden çalışan uzmanları bir karar katmanıyla birleştirir. Retrieval uzmanları eğitim komşularının etiketlerinden yararlanır; bu etiketler test kristalinin etiketi değildir. Structured uzman komşu aramak yerine eğitimde fit edilen ayrı bir tahmin modeli kullanır.')
    r.flow([('Maskeli betim','Ölçüler kapatılır; görünür kimyasal ve yapısal metin korunur.'),
            ('LLM-Prop','Donmuş metin modeli tekil referans tahmini üretir.'),
            ('Beş uzman','Vector, Hybrid, Element-Motif Graph, HyDE ve Structured tamamlayıcı tahminler verir.'),
            ('Hedefe göre karar','Uzman güveni, bileşim ve rejime göre seçim veya birleştirme yapılır.')],
           'Başlangıç modelinden çok uzmanlı sisteme geçiş.')

    r.start('A / Araştırma tasarımı','Eğitim ve değerlendirme kapsamı')
    r.paras(f'Komşu kütüphanesi {num(d.train,0)} MP/TextEdge eğitim kristalinden oluşur. Ana değerlendirmede {num(sum(sizes[:3]),0)} Materials Project ve {num(sum(sizes[3:]),0)} JARVIS kristali yer alır. MP’de üç hedef, JARVIS’te yalnız hacim değerlendirilmiştir.',
            'Toplam kayıt sayısı birleştirilmiş hata hesabı değildir. Kaynaklar ve rejimler farklı hedef dağılımlarına sahip olduğundan, sonuçlar altı küme bazında verilir. AFLOW, ana örneklem toplamına dahil edilmemiştir.')
    r.plot(donut_pair(d.train,sizes),'Eğitim, değerlendirme ve değerlendirme kaynaklarının sayısal dağılımı.',220)
    r.table(['Rejim','MP','JARVIS','Amaç'],[(n,num(sizes[i],0),num(sizes[i+3],0),desc) for i,(n,desc) in
        enumerate([('Standart','Olağan dağılım'),('Bileşim-OOD','Bileşim değişimi'),('Yapısal stres','Karmaşık betim ve yapılar')])],[29,14,15,42])
    r.caption('Ana deneyin altı değerlendirme kümesi.')

    r.start('A / Araştırma tasarımı','Geliştirme, kilitleme ve değerlendirme')
    r.paras('Geliştirme etiketleri uzman başlıklarını ve karar eşiklerini belirlemek için kullanılır. Ana hazırlık kaydında validation ve guard ayrı tutulur. MP/JARVIS ölçümleri, yöntem geliştirme sürecinde daha önce incelenen örneklemleri içerdiğinden, bunlar yeni ve hiç görülmemiş bir dış test gibi sunulmaz.',
            'Tahmin ile puanlama ayrı dosyalardadır. Puanlama sırasında kimlikler eşlenir; değerlendirme dosyasına sonradan model uydurulmaz. Bu sıra doğrudan etiket kullanımını engeller, fakat geçmiş sonuçların mimari tercihlere etkisini ortadan kaldırmaz.')
    prep=d.e['preparation_audit']
    r.tiles([(num(sum(prep['validation']['regimes'].values()),0),'Validation'),
             (num(sum(prep['guard']['regimes'].values()),0),'Guard'),
             (num(sum(sizes),0),'Ana değerlendirme')])
    r.flow([('Geliştirme','Etiketler yalnız geliştirme kararlarında kullanılır.'),
            ('Tahmin kilidi','Kristal kimlikleri, tahminler ve yönlendirme ağırlıkları kaydedilir.'),
            ('Puanlama','Kilitli tahminler gerçek etiketlerle eşleştirilir.'),
            ('Yorum','Ana MP/JARVIS bulguları ve AFLOW deneyi ayrı kanıt düzeyleridir.')],
            'Geliştirme ve puanlamanın ayrılması.')

    r.start('A / Araştırma tasarımı','Robocrys betimi ve ortak bilgi sınırı')
    r.paras('Kristal yapı Robocrys ile doğal dil betimine dönüştürülür. Saf metin deneyinde açık bağ uzunlukları [NUM], açılar [ANG] ile maskelenir. İndirgenmiş bileşim yalnız görünür metinden çıkarılır. Ayrı CIF atom sayısı, açık hücre parametreleri ve komşu hacmini atom sayısıyla ölçekleme bu ana koşunun girdisi değildir.',
            'Yapı eşleştirme ve kaynak doğrulaması için kullanılan geometri dosyaları, tahmin modeline verilen özelliklerle karıştırılmamalıdır. Eğitim komşusunun hedefini kullanmak retrieval yönteminin tanımlı farkıdır; eşitlik, sorgu kristali hakkında yöntemlerin gördüğü bilgiye uygulanır.')
    r.flow([('Yapıdan metne','Koordinasyon, simetri ve motif açıklamaları.'),
            ('Sayı ve açı maskesi','Ölçü değerleri ortak model girişinden çıkarılır.'),
            ('Ortak paket','Maskeli betim ve yalnız bu betimden çıkarılan bileşim.'),
            ('Hedefin ayrılması','Sorgu kristalinin etiketleri tahmin paketinde bulunmaz.')],
           'Saf metin koşulunda veri ve model sınırı.')

    r.start('A / Araştırma tasarımı','Uzman havuzu: hangi kanıt nereden gelir?')
    r.paras('Uzmanların farklı komşuluk ölçüleri, aynı sorgu için farklı eğitim örnekleri getirebilir. Aralarındaki fark, yalnız farklı bir ağırlık katsayısı değildir: sözcük eşleşmesi, yoğun temsil, özellik düğümleri veya varsayımsal belge gibi ayrı sinyaller kullanılır.',
            'LLM-Prop tekil referanstır. Aşağıdaki beş kanalın hiçbirine sorgunun hedef değeri verilmez. Hacimde raporlanan oran başlıkları ayrıca LLM-Prop’a bağlı düzeltmeler içerebilir; bunlar her koşulda bağımsız tahminci olarak yorumlanmaz.')
    r.table(['Kanal','Başlıca kanıt','Ürün'],[
        ('Vector','MiniLM yoğun vektörü ve kosinüs yakınlığı','Eğitim komşuları'),
        ('Hybrid','BM25 ile yoğun sıralamanın RRF birleşimi','Tamamlayıcı aday sırası'),
        ('Element-Motif Graph','Element, kristal sistemi, uzay grubu ve motif düğümleri','Graf yakınlığı'),
        ('HyDE','Maskeli sorgudan Qwen3:4b varsayımı','Sorgu ve hipotez yakınlığı'),
        ('Structured','Maskeli metin vektörü ve metinsel bileşim öznitelikleri','Doğrudan tahmin')],[24,47,29],10)
    r.caption('Beş uzman kanalının bilgi kaynakları.')

    r.start('A / Araştırma tasarımı','Vector ve Hybrid: aday bulma ve sıra birleştirme')
    r.paras('Vector kanalı, MiniLM ile temsil edilen sorguyu eğitim vektörleriyle karşılaştırır. Normalleştirilmiş vektörlerde iç çarpım kosinüs benzerliğine karşılık gelir. Yüksek benzerlik, yapısal eşdeğerlik kanıtı olarak değil, aday sıralama sinyali olarak kullanılır.',
            'Hybrid, BM25 sözcük sıralamasını yoğun vektör sıralamasıyla birleştirir. Reciprocal Rank Fusion her sıraya 1 / (60 + sıra) katkısı verir. Formül veya graf benzerliği RRF’nin içine eklenmez; komşu etiketlerini toplama aşamasındaki kimyasal ağırlık ayrı bir işlemdir.')
    r.flow([('Yoğun arama','Maskeli metnin MiniLM temsili üzerinden aday sırası.'),
            ('Sözcük araması','BM25: k₁ = 1,5; b = 0,75. Yalnız pozitif sözcük kanıtı sıralamaya katılır.'),
            ('Sıra birleşimi','İki arama listesinin katkıları RRF ile toplanır.'),
            ('Hedef başlığı','Geçerli etiketli ilk sekiz eğitim komşusu değerlendirilir.')],
           'Hybrid kanalında aday üretimi ile hedef hesabının ayrılması.')

    r.start('A / Araştırma tasarımı','Element-Motif Graph: düğümler ve komşuluk')
    r.paras('Graf, eğitim malzemeleri ile görünür özellik düğümleri arasındaki iki parçalı bir gösterimdir. Element, kristal sistemi, uzay grubu ve yapısal motifler düğüm olarak kodlanır. Seyrek özellikler ters sıklık ağırlığıyla daha ayırt edici olabilir.',
            'Sorgu, ortak düğümleri taşıyan eğitim malzemeleri üzerinden karşılaştırılır. Bu düzen, atom bağlarından inşa edilen geometrik graf veya topluluk özetleri üreten bir GraphRAG hizmeti değildir. Kimyasal veya metinsel benzerliği ölçen açık bir komşuluk yöntemidir.')
    r.flow([('Sorgu özellikleri','Maskeli betimden element, sistem, uzay grubu ve motif çıkarımı.'),
            ('Özellik düğümleri','Eğitimde ayırt ediciliğe göre ters sıklık ağırlığı.'),
            ('Komşu malzemeler','Ortak düğümlü gerçek eğitim kristallerinin sıralanması.'),
            ('Etiket hesabı','Geçerli eğitim etiketleriyle sayısal tahmin.')],
           'Element-Motif Graph kanalında sorgudan eğitim komşusuna geçiş.')

    r.start('A / Araştırma tasarımı','HyDE ve Structured: iki farklı tamamlayıcı kanal')
    r.paras('HyDE, Qwen3:4b ile maskeli sorguya dayanarak kısa bir varsayımsal belge üretir. Bu metin gözlem, hedef etiketi veya kristal yapısının doğrulanmış kaydı değildir. Orijinal sorgu ve varsayımsal metnin yoğun benzerlikleri eşit payla birleştirilir.',
            'Structured, retrieval yapmadan aynı bilgi sınırında çalışır. Maskeli metin vektörü ve görünür bileşim öznitelikleri standardize edilir. Regresyonda Ridge, doğrudan/dolaylı sınıflandırmada lojistik regresyon kullanılır. Bu ayrım, komşuluk kanıtı zayıf olduğunda farklı bir hata davranışı üretir.')
    r.table(['Özellik','HyDE','Structured'],[
        ('Girdi','Maskeli sorgu ve türetilen kısa hipotez','Maskeli metin vektörü ve metinsel bileşim'),
        ('Temel işlem','Orijinal ve hipotez benzerliklerinin ortalaması','Eğitim etiketlerinden düzenlileştirilmiş fit'),
        ('Çıktı','Eğitim komşusu üzerinden tahmin','Doğrudan sayısal tahmin veya olasılık'),
        ('Yorum sınırı','Üretilen hipotez fiziksel kanıt değildir','Açık CIF geometrisi girdi değildir')],[22,39,39],10)
    r.caption('HyDE ve Structured kanallarının işlevsel ayrımı.')

    r.start('A / Araştırma tasarımı','Komşu etiketleri nasıl tahmine dönüşür?')
    r.paras('Elektronik hedeflerde, bir kanalın bulduğu eğitim komşularının hedef değerleri, sıra ve kimyasal uyumla ağırlıklandırılır. Sıra cezası yakın adayların katkısını korurken aynı formül, kristal sistemi ve uzay grubu uyumu daha yüksek ağırlık alabilir.',
            'Uyum özellikleri maskeli metinden elde edilir. Bu adımda bir test kristalinin bant aralığı ya da hacmi okunmaz. Kimyasal eşleşme, bir komşunun fiziksel olarak aynı kristal olduğunu kanıtlamaz.')
    r.table(['Terim','Kayıtlı hesap'],[
        ('Bileşim örtüşmesi','İndirgenmiş element paylarında histogram kesişimi'),
        ('Uyum skoru','1,25 × örtüşme + 0,75 × aynı formül + 0,35 × aynı sistem + 0,55 × aynı uzay grubu'),
        ('Sıra cezası','Uyum skorundan 0,75 × ln(sıra) çıkarılır'),
        ('Tahmin','Üstel ve toplamı 1 olan komşu ağırlıklarıyla eğitim hedeflerinin ortalaması')],[29,71],10)
    r.caption('Matched-neighbor başlığında sayısal tahminin bileşenleri.')

    r.start('A / Araştırma tasarımı','Elektronik hedeflerde rejim ve uzman seçimi')
    q=d.band_rule
    r.paras('Bant aralığı rejimi, kümenin adından değil, girdiden türetilen yapısal stres ve komşu bileşim örtüşmesinden belirlenir. Kanal güveni, kosinüs benzerliğinin %55’i ile bileşim örtüşmesinin %45’inin toplamıdır.',
            f'Donmuş bant aralığı kuralında en güvenilir {q["k"]} aday birleştirilir. Ağırlık dağılımının sıcaklığı {num(q["temp"],2)}, örtüşme sınırı {num(q["overlap_cut"],2)} ve standart rejimde geri dönüş eşiği {num(q["cut"],4)} değerindedir. Komşu hedef yayılımı bu elektronik kuralın ayrı bir girdisi değildir.')
    r.table(['Hedef / rejim','Aday havuzu','Karar'],[
        ('Bant aralığı · standart','Hybrid, HyDE, Vector','En yüksek güvenli iki uzman; zayıf kanıtta LLM-Prop'),
        ('Bant aralığı · kayma','Graph, Hybrid, HyDE','Güven puanıyla iki uzman'),
        ('Tür · standart','HyDE, Hybrid, Vector, Graph','Olasılıkların ağırlıklı birleşimi'),
        ('Tür · kayma','Structured, Graph, HyDE','Olasılıkların ağırlıklı birleşimi')],[29,35,36],10)
    r.caption('Bant aralığı ve tür tahmini için uzman havuzları.')

    r.start('A / Araştırma tasarımı','Hacimde oran düzeltmesi ve güven kapısı')
    n=d.e['train_volume_calibration']['usable_positive_pairs']
    full=d.lock['volume_full_index_routes']
    r.paras(f'Hacim kanallarında, resmî LLM-Prop çıktısı ve gerçek eğitim hacmi birlikte mevcut olan {num(n,0)} uyumlu pozitif çift kullanılmıştır. Komşu oranı log uzayında aktarılır. Uygun kalibrasyon komşusu bulunmadığında gürültülü bir oranın zorlanması önlenir.',
            'Kaymış rejimde tam eğitim kütüphanesinden gelen çok güçlü destek, LLM-Prop tahminini ağırlıklı komşu hacmine doğru sınırlı biçimde yaklaştırabilir. Bunun için benzerlik, bileşim örtüşmesi ve komşu hedef yayılımı birlikte değerlendirilir; bu yol için tam kütüphanede uydurma LLM-Prop residual değeri kullanılmaz.')
    r.flow([('Yakın kalibrasyon','Eğitim log-oranı, yüksek güven koşulunda taban tahminine uygulanır.'),
            ('Tam kütüphane','Kaymış rejimde yüksek uyum ve düşük göreli yayılım aranır.'),
            ('Sınırlı müdahale','Komşuya doğru adım sınırlandırılır; destek yoksa LLM-Prop korunur.')],
           'Saf metin hacim tahmini için iki kanıt yolu.')
    r.note('Tam kütüphane düzeltmesinin kapsamı',f'Altı kümede toplam {num(sum(full.values()),0)} kayıt. Bu sayı, kalibrasyon oranı kullanılan bütün kayıtları kapsamaz.')

    r.start('A / Araştırma tasarımı','Ölçütler ve istatistiksel yorum')
    r.paras('MAE, mutlak hataların ortalamasıdır; RMSE büyük hatalara daha fazla ağırlık verir. MedAE tipik mutlak hatayı, R² ise sabit ortalamaya göre açıklama gücünü gösterir. MAE düşerken RMSE aynı yönde hareket etmek zorunda değildir.',
            'Direct/Indirect için Brier, olasılık tahmininin karesel hatasıdır. ROC-AUC sınıfların sıralanma gücünü ölçer. İyi sıralama tek başına iyi olasılık kalibrasyonu anlamına gelmez. Ana MP/JARVIS istatistikleri eşleştirilmiş kayıpların bileşim gruplarına göre yeniden örneklenmesine dayanır.')
    r.table(['Ölçüt','İstenen yön','Sorduğu soru'],[
        ('MAE / MedAE','Düşük','Tahminler ortalama / tipik olarak ne kadar uzakta?'),
        ('RMSE','Düşük','Büyük hatalar ne ölçüde etkili?'),
        ('R²','Yüksek','Sabit ortalamaya göre ne kadar açıklama sağlanıyor?'),
        ('Brier','Düşük','Olasılık tahmini gerçek sınıfa ne kadar yakın?'),
        ('ROC-AUC','Yüksek','İki sınıf ne kadar iyi sıralanıyor?')],[24,20,56],10)
    r.caption('Regresyon ve sınıflandırma ölçütlerinin okuma kılavuzu.')


def result_pages(r,d):
    mp=KEYS[:3];mpn=SHORT[:3]
    g=lambda k,t:d.contrast(k,t)['gain_percent']
    ga=lambda k,t:d.contrast(k,t)['cluster_bootstrap_ci95_loss_reduction']
    delta=lambda k,t:d.contrast(k,t)['primary_loss_reduction']
    def main_rows(keys,t):
        m=PROPS[t][1]
        return [(SHORT[KEYS.index(k)],num(d.prop(k,t)['n'],0),num(d.metric(k,t,m,'llmprop'),4),
                 num(d.metric(k,t,m),4),perc(g(k,t),2)) for k in keys]
    def result_chart(t,keys,metric=None):
        return grouped([SHORT[KEYS.index(k)] for k in keys],d.values(t,metric or PROPS[t][1],keys),
                       d=2 if t=='volume' else 3,ylabel=(metric or PROPS[t][1])+(' ('+PROPS[t][2]+')' if PROPS[t][2] else ''))
    def pairtext(k,t,m,digits=3):
        return f'{num(d.metric(k,t,m,"llmprop"),digits)} → {num(d.metric(k,t,m),digits)}'
    h='B / Ana deney · bant aralığı'
    r.start(h,'Bant aralığında ana karşılaştırma')
    r.paras('Üç Materials Project kümesinde aynı değerlendirme kristalleri için iki modelin mutlak hataları karşılaştırılmıştır. En büyük göreli düşüş yapısal stres grubundadır; standart grupta da MAE daha düşüktür. Bu sonuçlar MP/JARVIS ana deneyinin parçasıdır, yeni bir dış doğrulama olarak yorumlanmaz.')
    r.plot(result_chart('band_gap',mp),'MP kümelerinde LLM-Prop ve RAG-Router bant aralığı MAE’si.')
    r.table(['Küme','N','LLM-Prop','Router','MAE düşüşü'],main_rows(mp,'band_gap'),[28,12,20,20,20])
    r.caption('Bant aralığı ana sonuçları; MAE birimi eV.')
    r.note('Ana bulgu','Bant aralığı başarısı üç rejimde de LLM-Prop’a göredir. Uzmanlara karşı kazanım, ayrıca tekil ve sabit karşılaştırmalarla incelenir.')

    r.start(h,'Bant aralığı: tekil uzmanlar ve Router')
    r.paras('Tekil uzmanlar aynı kristallerde puanlanmıştır. Bu karşılaştırma, güçlü bir uzmanın zaten sağladığı kazanımı dinamik karar katmanına yanlışlıkla atfetmemek için gereklidir. Hücre rengi yalnız kendi satırındaki göreli konumu gösterir.')
    r.plot(loss_heat(d,'band_gap',mp),'Bant aralığında uzman–rejim ısı haritası; değerler eV cinsinden MAE.',237)
    r.table(['MP kümesi','En düşük tekil MAE','Router MAE','Eşit ortalama'],[
        (SHORT[i],f'{ARM_NAMES[min(range(1,6),key=lambda j:d.metric(k,"band_gap","MAE",ARM[j]))]} · '
         f'{num(min(d.metric(k,"band_gap","MAE",a) for a in ARM[1:]),4)}',
         num(d.metric(k,'band_gap','MAE'),4),num(d.metric(k,'band_gap','MAE','static_ensemble'),4))
         for i,k in enumerate(mp)],[25,32,20,23])
    r.caption('Tekil uzmanlar, Router ve eşit karışım; tekil minimum betimsel olarak verilmiştir.')

    r.start(h,'Ortalama, medyan ve büyük hatalar')
    r.paras('Bant aralığında ortalama hatanın yanı sıra medyan ve büyük hatalara duyarlı RMSE incelenmiştir. Yüzdeliklerin ayrı gösterilmesi, ortalama kazanımın dağılımın hangi bölgesinde ortaya çıktığını görmeye yardımcı olur.')
    k=mp[2]
    r.plot(errdist(*d.arrays(k,'band_gap'),'eV'),'MP yapısal stres kümesinde bant aralığı mutlak hata dağılımı.')
    r.table(['Küme','MedAE: taban → Router','RMSE: taban → Router','R²: taban → Router'],[
        (SHORT[i],*(pairtext(k,'band_gap',m) for m in ('MedAE','RMSE','R2'))) for i,k in enumerate(mp)
        ],[23,26,26,25])
    r.caption('Bant aralığında ek regresyon ölçütleri.')

    r.start(h,'Bant aralığı farkı ne kadar belirsiz?')
    r.paras('Grafikte pozitif değer, LLM-Prop’a kıyasla daha düşük RAG-Router hatası demektir. Nokta eşleştirilmiş ortalama farktır; çizgi, bileşim gruplarına göre hesaplanan %95 bootstrap aralığıdır. Aralıklar noktasal, p-değerleri ise kayıtlı çoklu test düzeltmesine tabidir.')
    r.plot(forest(mpn,[delta(k,'band_gap') for k in mp],[ga(k,'band_gap') for k in mp],'MAE azalması (eV)'),
           'MP kümelerinde bant aralığı farkı ve %95 güven aralıkları.',223)
    r.table(['MP kümesi','Ortalama fark','Wilcoxon düzeltilmiş p','Eşleştirilmiş t düzeltilmiş p'],[
        (SHORT[i],num(delta(k,'band_gap'),4),pvalue(d.contrast(k,'band_gap')['cluster_paired_tests']['wilcoxon_p_holm']),
         pvalue(d.contrast(k,'band_gap')['cluster_paired_tests']['paired_t_p_holm'])) for i,k in enumerate(mp)
        ],[25,18,28,29])
    r.caption('Bant aralığında kayıtlı Holm düzeltilmiş testler.')
    r.note('Yorum','Testler farklı dağılım özelliklerine duyarlıdır. Bir kümede iki test farklı karar veriyorsa bulgu, “bütün testlerde anlamlı” diye sunulmamalıdır.')

    h='B / Ana deney · Direct/Indirect'
    r.start(h,'Sınıf olasılıklarında Brier hatası')
    r.paras('Brier hatası, doğru sınıfa verilen olasılık kadar, yanlış yüksek güveni de cezalandırır. Üç MP kümesinde RAG-Router, LLM-Prop’a göre daha düşük Brier hatası verdi. Bu, kullanılan veri ve sınıf tanımı altında olasılık tahmininin ortalama karesel hatasında iyileşme demektir.')
    r.plot(result_chart('is_gap_direct',mp),'Direct/Indirect Brier hatasının üç MP kümesinde karşılaştırması.')
    r.table(['Küme','N','LLM-Prop','Router','Brier düşüşü'],main_rows(mp,'is_gap_direct'),[28,12,20,20,20])
    r.caption('Direct/Indirect için ana olasılık kaybı.')

    r.start(h,'ROC eğrileri ve sıralama gücü')
    r.paras('ROC eğrisi, olasılık eşiği değiştirilirken doğru pozitif oranı ile yanlış pozitif oranı arasındaki dengeyi gösterir. Brier birincil olasılık kaybıdır; ROC-AUC farklı bir özelliği, sıralamayı ölçer.')
    f,axs=plt.subplots(1,3,figsize=(8.7,3.5),layout='constrained',sharex=True,sharey=True)
    for i,(a,k) in enumerate(zip(axs,mp)):
        y,b,p=d.arrays(k,'is_gap_direct')
        a.plot([0,1],[0,1],ls='--',lw=.8,color=GRAY)
        for z,n,c in [(b,'LLM-Prop',GRAY),(p,'Router',INK)]:
            x,t=roc(y,z);a.plot(x,t,lw=1.7,color=c,label=n)
        a.set_title(mpn[i],fontsize=9);a.set_xlabel('Yanlış pozitif oranı')
        a.grid(alpha=.4)
    axs[0].set_ylabel('Doğru pozitif oranı');axs[-1].legend(loc='lower right',fontsize=7)
    r.plot(f,'Kayıtlı MP olasılıklarından yeniden çizilen üç ROC eğrisi.',224)
    r.table(['Küme','LLM-Prop AUC','Router AUC','Eşit ortalama AUC'],[
        (SHORT[i],num(d.metric(k,'is_gap_direct','ROC_AUC','llmprop'),4),
         num(d.metric(k,'is_gap_direct','ROC_AUC'),4),num(d.metric(k,'is_gap_direct','ROC_AUC','static_ensemble'),4))
         for i,k in enumerate(mp)],[29,24,22,25])
    r.caption('Tam MP kümelerinde sıralama ölçütü ve sabit karşılaştırma.')
    r.note('Ayrım','Router üç kümede LLM-Prop’un ROC-AUC değerinin üzerindedir. Eşit ortalamanın AUC’si daha yüksektir; bu bulgu Brier sonucuyla çelişmez.')

    r.start(h,'Pozitif bant aralığı alt kümesi')
    r.paras('Doğrudan ve dolaylı ayrımı fiziksel olarak pozitif bant aralığı olan kristallerde daha doğrudan yorumlanır. Bu duyarlılık incelemesi, tahminlerden sonra yalnız gerçek bant aralığı sıfırdan büyük olan satırları seçer; Router kararını veya ana değerlendirme kümesini değiştirmez.')
    a=d.hist['cohorts'];f,ax=figax()
    for i,k in enumerate(mp):
        z=a[k];u,v=z['llmprop_auc'],z['router_auc']
        ax.plot([u,v],[i,i],color=BLUE,lw=2)
        ax.scatter(u,i,color=GRAY,s=36,label='LLM-Prop' if i==0 else None)
        ax.scatter(v,i,color=INK,s=36,label='RAG-Router' if i==0 else None)
    ax.set_yticks(range(3),mpn);ax.invert_yaxis();ax.set_xlabel('ROC-AUC · gerçek bant aralığı > 0')
    ax.grid(axis='x');ax.legend()
    r.plot(f,'Pozitif bant aralıklı MP kristallerinde AUC duyarlılık analizi.',216)
    r.table(['Küme','N','Direct','LLM-Prop AUC','Router AUC'],[
        (SHORT[i],num(a[k]['rows'],0),num(a[k]['direct_rows'],0),num(a[k]['llmprop_auc'],4),num(a[k]['router_auc'],4))
        for i,k in enumerate(mp)],[26,12,14,24,24])
    r.caption('Pozitif aralık filtresinden sonra sınıflandırma örneklemi.')
    r.note('Sınır','Bileşim-OOD kümesinde, pozitif bant aralığı filtresi uygulandığında AUC farkının yönü tersine dönmektedir. Tam küme ve bu alt küme ayrı raporlanmalıdır.')

    r.start(h,'Kesinlik–duyarlılık ve olasılık kalibrasyonu')
    r.paras('Sınıf oranı değiştiğinde ROC eğrisine ek olarak kesinlik–duyarlılık ve kalibrasyon eğrileri yararlıdır. Burada örnek olarak MP Standart kullanılmıştır. Kalibrasyon noktaları eşit genişlikteki olasılık kutularının ortalamasıdır; az örnekli kutular çizilmez.')
    y,b,p=d.arrays(mp[0],'is_gap_direct')
    f,axs=plt.subplots(1,2,figsize=(7.8,3.8),layout='constrained')
    for z,n,c in [(b,'LLM-Prop',GRAY),(p,'RAG-Router',INK)]:
        x,pr=ap_curve(y,z);axs[0].step(x,pr,where='post',color=c,lw=1.4,label=n)
        q=np.minimum(np.floor(np.clip(z,0,1)*10).astype(int),9)
        coords=[(z[q==i].mean(),y[q==i].mean(),int((q==i).sum())) for i in range(10) if (q==i).sum()>=10]
        x1,y1,_=zip(*coords)
        axs[1].plot(x1,y1,'o-',color=c,lw=1.4,ms=4,label=n)
    axs[0].axhline(y.mean(),ls='--',color=BLUE,lw=1,label='Pozitif sınıf oranı')
    axs[0].set(xlabel='Duyarlılık',ylabel='Kesinlik',ylim=(0,1.03))
    axs[1].plot([0,1],[0,1],ls='--',color=BLUE,lw=1,label='İdeal kalibrasyon')
    axs[1].set(xlabel='Ortalama tahmin',ylabel='Gözlenen doğrudan sınıf payı',xlim=(0,1),ylim=(0,1))
    for a in axs:a.grid(alpha=.4);a.legend(fontsize=7)
    r.plot(f,'MP Standart: kesinlik–duyarlılık (sol) ve güvenilirlik eğrisi (sağ).',255)
    r.note('Yorum','Kalibrasyon çizgisi tanısaldır; bu grafiğe bakılarak yeniden ölçekleme, olasılık eşiği seçimi veya model ayarı yapılmamıştır.')

    r.start(h,'Brier farkının belirsizliği')
    r.paras('Sınıf olasılıklarına ilişkin çıkarım, ROC-AUC üzerinden değil birincil ölçüt olan Brier kaybı üzerinden yapılmıştır. Eşleştirme kristal bazındadır; yeniden örnekleme birimi bileşim grubudur.')
    r.plot(forest(mpn,[delta(k,'is_gap_direct') for k in mp],[ga(k,'is_gap_direct') for k in mp],'Brier hatasındaki azalma'),
           'Brier kaybı farkları ve noktasal %95 bileşim bootstrap aralıkları.',223)
    r.table(['Küme','Fark','%95 aralık','Wilcoxon düzeltilmiş p'],[
        (SHORT[i],num(delta(k,'is_gap_direct'),4),' / '.join(num(x,4) for x in ga(k,'is_gap_direct')),
         pvalue(d.contrast(k,'is_gap_direct')['cluster_paired_tests']['wilcoxon_p_holm'])) for i,k in enumerate(mp)
        ],[24,18,29,29])
    r.caption('Sınıf olasılığı karşılaştırmasının istatistik özeti.')

    h='B / Ana deney · hacim'
    for j,src in [(0,'Materials Project'),(3,'JARVIS')]:
        ks=KEYS[j:j+3]
        r.start(h,f'{src} kümelerinde hacim MAE’si')
        note=('Standart kümede düşüş belirgindir. Bileşim-OOD ve yapısal stres kümelerinde nokta farkları pozitif olsa da etki daha küçüktür.'
              if j==0 else 'JARVIS karşılaştırması yalnız birim hücre hacmi içindir. Bant aralığı ve sınıflandırma hakkında JARVIS sonucu çıkarılmaz.')
        r.paras('Hacim karşılaştırmasında iki model aynı maskeli sorguyu kullanır. Ayrı CIF atom sayısı verilmemiştir. '+note)
        r.plot(result_chart('volume',ks),f'{src} kümelerinde saf metin hacim MAE’si.')
        r.table(['Küme','N','LLM-Prop','Router','MAE düşüşü'],main_rows(ks,'volume'),[28,12,20,20,20])
        r.caption('Hacim ana sonuçları; değerler Å³ cinsindedir.')

    r.start(h,'Hacim farkı ve istatistiksel güven')
    r.paras('Altı kümede MAE’nin nokta tahmini daha düşük çıkmıştır. Bu tek başına bütün kümelerde istatistiksel güvence sağlamaz. Özellikle küçük veya belirsizlik aralığı sıfırı kesen farklar, kesin üstünlük olarak okunmamalıdır.')
    r.plot(forest(SHORT,[delta(k,'volume') for k in KEYS],[ga(k,'volume') for k in KEYS],'MAE azalması (Å³)'),
           'Altı kümede hacim MAE farkı ve noktasal %95 güven aralığı.',241)
    r.table(['Küme','Fark (Å³)','Wilcoxon düzeltilmiş p','Eşleştirilmiş t düzeltilmiş p'],[
        (SHORT[i],num(delta(k,'volume'),3),pvalue(d.contrast(k,'volume')['cluster_paired_tests']['wilcoxon_p_holm']),
         pvalue(d.contrast(k,'volume')['cluster_paired_tests']['paired_t_p_holm'])) for i,k in enumerate(KEYS)
        ],[27,17,28,28])
    r.caption('Hacimde kayıtlı eşleştirilmiş testler ve düzeltilmiş p-değerleri.')

    r.start(h,'Hacim hata dağılımı ve kuyruk davranışı')
    r.paras('Hacimde ortalama hata ile tipik hata farklı yönlerde hareket edebilir. Kuyruk davranışı için MP Standart ve JARVIS Stres kümeleri gösterilmiştir. Yüzdelikler, test örneklerinin mutlak hatalarından doğrudan hesaplanmıştır.')
    f,axs=plt.subplots(1,2,figsize=(7.9,3.7),layout='constrained')
    for a,k in zip(axs,(KEYS[0],KEYS[-1])):
        y,b,p=d.arrays(k,'volume')
        for z,n,c in [(b,'LLM-Prop',GRAY),(p,'RAG-Router',INK)]:
            e=np.sort(np.abs(y-z));a.step(np.log10(1+e),np.arange(1,len(e)+1)/len(e),where='post',color=c,label=n)
        a.set_title(SHORT[KEYS.index(k)],fontsize=10);a.set_xlabel('log₁₀(1 + hata / Å³)')
        a.grid(alpha=.4);a.legend(loc='lower right',fontsize=8)
    axs[0].set_ylabel('Kümülatif pay')
    r.plot(f,'İki hacim kümesinde mutlak hataların kümülatif dağılımı.',244)
    rows=[]
    for k in (KEYS[0],KEYS[-1]):
        y,b,p=d.arrays(k,'volume')
        rows.append((SHORT[KEYS.index(k)],*(f'{num(u,1)} → {num(v,1)}' for u,v in zip(
            np.quantile(abs(y-b),[.5,.9,.95]),np.quantile(abs(y-p),[.5,.9,.95])))))
    r.table(['Küme','Medyan','90. yüzdelik','95. yüzdelik'],rows,[29,23,24,24])
    r.caption('Mutlak hata yüzdelikleri; LLM-Prop → Router (Å³).')

    r.start(h,'Kristal başına eşleştirilmiş hacim hatası')
    r.paras('Her nokta bir MP Standart kristalidir. Eşitlik çizgisinin altındaki noktalar, Router tahmininin aynı kristalde daha düşük mutlak hataya sahip olduğunu gösterir. Tahmini korunan örnekler çizgi üzerinde kalır.')
    y,b,p=d.arrays(KEYS[0],'volume');changed=abs(b-p)>1e-10;gap=abs(y-b)-abs(y-p)
    r.plot(errdist(y,b,p,'Å³','scatter'),'MP Standart: her kristalin iki yöntemle elde edilen mutlak hatası.',287)
    r.tiles([(num(changed.sum(),0),'Tahmini değişen'),(num(np.count_nonzero(gap>1e-10),0),'Hatası düşen'),
             (num(np.count_nonzero(gap< -1e-10),0),'Hatası artan')])
    r.note('Okuma','Değişmeyen satırlar performans hesabından çıkarılmamıştır. Etki, sadece Router’ın müdahale ettiği satırlara göre raporlanmamıştır.')

    r.start(h,'Hacim müdahalelerinin hata bilançosu')
    r.paras('Ortalama MAE farkı, bazı kristallerdeki belirgin düzeltmeler ile başka kristallerdeki küçük veya büyük kötüleşmelerin toplamıdır. Bu fark dağılımı Router’ın yalnızca başarılı örneklerde müdahale ettiği izlenimini engeller.')
    r.plot(errdist(*d.arrays(KEYS[-1],'volume'),'Å³','hist'),'JARVIS Stres: kristal başına hata farkı. Uç %2 çizimde sınıra taşınmıştır; istatistikler kesilmemiştir.',248)
    rows=[]
    for i,k in enumerate(KEYS):
        y,b,p=d.arrays(k,'volume');z=abs(y-b)-abs(y-p)
        rows.append((SHORT[i],num(np.count_nonzero(abs(b-p)>1e-10),0),
                     num(np.count_nonzero(z>1e-10),0),num(np.count_nonzero(z< -1e-10),0),
                     num(np.count_nonzero(abs(z)<=1e-10),0)))
    r.table(['Küme','Değişen','İyileşen','Kötüleşen','Eşit hata'],rows,[34,16,16,17,17])
    r.caption('Altı hacim kümesinde tahmin ve hata değişimi sayıları.')

    r.start(h,'Hacimde RMSE, MedAE ve açıklama gücü')
    r.paras('Negatif R², sabit ortalama referansından daha kötü karesel hata anlamına gelir. Bazı JARVIS kümelerinde MAE düşse de R² negatif kalır. Bu sonuç, daha düşük ortalama mutlak hatanın tek başına güçlü bir genel uyum kanıtı olmadığını gösterir.')
    f,a=figax();v=np.array(d.values('volume','R2',KEYS));ix=np.arange(6)
    for i in range(6):a.plot(v[:,i],[i,i],lw=1.5,color=BLUE)
    a.scatter(v[0],ix,color=GRAY,label='LLM-Prop');a.scatter(v[1],ix,color=INK,label='RAG-Router')
    a.axvline(0,ls='--',color=GRAY,lw=.9);a.set_yticks(ix,SHORT);a.invert_yaxis();a.set_xlabel('R²')
    a.legend(loc='lower center');a.grid(axis='x')
    r.plot(f,'Altı hacim kümesinde R² farkı.',224)
    r.table(['Küme','RMSE: taban → Router','MedAE: taban → Router'],[
        (SHORT[i],pairtext(k,'volume','RMSE',2),pairtext(k,'volume','MedAE',2)) for i,k in enumerate(KEYS)
        ],[31,36,33])
    r.caption('Ek hacim hata ölçütleri (Å³).')

    r.start(h,'Ayrı deney: birim hücre atom sayısı')
    r.paras('Toplam hücre hacmi kapsamlı bir özelliktir; atom sayısı, aynı bileşimin farklı hücre gösterimlerinde ölçeği etkiler. Ayrı ölçekli deneyde komşunun atom başına hacmi, sorgu hücresinin atom sayısıyla birlikte kullanılmıştır. Bu bilgi saf metin karşılaştırmasına dahil edilmemiştir.')
    f,a=figax();x=np.arange(6);w=.33
    for i,(label,vals,col) in enumerate([('Saf metin',[g(k,'volume') for k in KEYS],GRAY),
                                        ('Atom ölçekli ayrı deney',d.scaled,BLUE)]):
        p=a.barh(x+(i-.5)*w,vals,w,color=col,label=label)
        a.bar_label(p,labels=[perc(v,1) for v in vals],padding=3,fontsize=8,color=INK)
    a.set_yticks(x,SHORT);a.invert_yaxis();a.set_xlim(0,max(d.scaled)*1.25);a.grid(axis='x')
    a.set_xlabel('Kendi LLM-Prop tabanına göre MAE düşüşü');a.legend()
    r.plot(f,'Saf metin ile atom ölçekli ayrı koşunun hacim kazanımları.',270)
    r.note('Karşılaştırma sınırı','İki koşu hem girdiler hem uzman başlıkları açısından farklıdır. Aradaki farkın tamamı tek başına atom sayısının nedensel etkisi olarak yorumlanamaz.')

    h='B / Ana deney · yönlendirme davranışı'
    r.start(h,'Hacimde baskın uzman ve geri dönüş sayıları')
    r.paras('Hacimde karar her kristale bir baskın uzman atar. LLM-Prop satırları, destek yetersiz olduğunda tabanın korunduğu örneklerdir. Grafikte yer alan geniş dilimlerin değerleri gösterilmiş; küçük dilimlerin kesin sayıları aşağıdaki tabloda verilmiştir.')
    vals=[[d.prop(k,'volume')['routing']['top_expert_count'][a] for a in ARM] for k in KEYS]
    r.plot(routing_plot(SHORT,vals),'Hacim için baskın uzman sayıları; toplamlar küme büyüklüğüne eşittir.',226)
    r.table(['Küme',*ARM_NAMES],[(SHORT[i],*(num(v,0) for v in z)) for i,z in enumerate(vals)],
            [27,15,11,12,11,11,13],9)
    r.caption('Altı küme için tam uzman sayım tablosu.')

    for t,heading in [('band_gap','Bant aralığında uzman ağırlıkları'),
                       ('is_gap_direct','Direct/Indirect için uzman ağırlıkları')]:
        r.start(h,heading)
        desc=('Bant aralığında iki uzman ağırlık alabilir; gerektiğinde standart rejim LLM-Prop’a döner.'
              if t=='band_gap' else 'Direct/Indirect rejime göre birkaç olasılığı birleştirir; baskın uzman ile katkı yapan bütün uzmanlar aynı kavram değildir.')
        r.paras(desc+' Grafik, her MP kümesinde uzman başına ortalama ağırlığı verir. Değerler tahmin sayısını değil, toplam tahmin katkısındaki payı gösterir.')
        vals=[[d.prop(k,t)['routing']['mean_weight'][a] for a in ARM] for k in mp]
        r.plot(routing_plot(mpn,vals,True),'MP kümelerinde ortalama uzman ağırlıkları.',215)
        r.table(['Küme',*ARM_NAMES],[(SHORT[i],*(perc(100*v,1) for v in z)) for i,z in enumerate(vals)],
                [26,14,11,12,11,11,15],9)
        r.caption('Küme bazında tam ağırlık tablosu.')
        r.note('Kapsam','Ağırlık dağılımı yöntem davranışını gösterir. Bir uzman sık kullanıldı diye o uzmanın tek başına en düşük hatayı verdiği sonucuna varılmaz.')

    r.start(h,'Uzman davranışı ve sabit referanslar')
    r.paras('LLM-Prop’a karşı ana kıyas, uygulama düzeyindeki kazanımı ölçer. Uzman ortalaması veya geliştirmede seçilen tek bir uzmanla kıyas ise kazanımın ne kadarının dinamik karara bağlı olduğunu sınar. Bu ikinci soru birinciyle eşdeğer değildir.')
    r.plot(loss_heat(d,'is_gap_direct',mp),'Direct/Indirect uzmanlarının MP kümelerinde Brier hata ısı haritası.',217)
    r.table(['Küme','Sabit uzman Brier','Eşit ortalama Brier','Router Brier'],[
        (SHORT[i],*(num(d.metric(k,'is_gap_direct','Brier',a),4) for a in ('best_fixed','static_ensemble','v10_router')))
        for i,k in enumerate(mp)],[28,25,25,22])
    r.caption('Sınıflandırmada sabit karşılaştırmalar ve dinamik sistem.')


def aflow_pages(r,d):
    af=d.af['targets']; replay=d.af_v10; s=replay['slices']; b=replay['baseline']
    h='C / Ek dış kaynak · AFLOW'
    r.start(h,'AFLOW deneyi: kaynak ve kanıt düzeyi')
    r.paras('AFLOW ICSD, MP/JARVIS ana deneyinden ayrı bir elektronik yapı kaynağıdır. Arşiv kayıtlarından önce yalnız aday kimliği ve yapı bilgisi alındı. Adayların formülü ve yapısı, kayıtlı MP ve JARVIS referanslarına karşı denetlendi; tahmin paketi ortak maskeli betimden oluşturuldu.',
            'AFLOW’da 60 validation ve 60 guard kaydı geliştirmeye ayrıldı. Son 180 kristalde LLM-Prop ve RAG-Router tahminleri etiketlerden önce kilitlendi. Bu karşılaştırma, geliştirme bulguları incelendikten sonra ayrı olarak kayda alındı. MP/JARVIS kuralının aynen uygulandığı elektronik tekrar hesabı ise daha sonra yapıldı.')
    r.flow([('Arşiv girdi kaydı','Kimlik, formül ve yapı; hedef etiketi bu aşamada alınmaz.'),
            ('Ayrıklık kontrolü','Kimlik, metin ve kayıtlı referans yapıların karşılaştırılması.'),
            ('Tahmin kilidi','180 kristalde iki yöntemin çıktısı ve sıra bilgisi diske yazılır.'),
            ('Hedef ve puanlama','Etiketler tahmin kilidi doğrulandıktan sonra alınır.'),
            ('Ayrı V10 hesabı','Puanlanmış AFLOW paketinde donmuş V10 kuralı, tanı amacıyla yeniden uygulanır.')],
           'AFLOW örneklemesinden kayıtlı tahmin ve sonradan yapılan denetime kadar akış.')

    r.start(h,'Kilitli karşılaştırmanın sonucu')
    r.paras('Bu tablo, AFLOW için önceden kilitlenen iki sistemin sonucunu verir. Hacim ve bant aralığında AFLOW geliştirme kayıtlarıyla fit edilen seçici, Direct/Indirect için ise donmuş tarihsel elektronik kural kullanılmıştır. Aşağıdaki bant aralığı değeri, donmuş V10’un sonradan hesaplanan değerinden farklıdır.')
    rows=[]
    for t in ('volume','band_gap','is_gap_direct'):
        q=af[t];m=q['metric'];dig=2 if t=='volume' else 4
        ci=q['interval']['ci95']
        rows.append((PROPS[t][0],num(q['n'],0),num(q['llmprop'][m],dig),num(q['router'][m],dig),
                     ' / '.join(num(x,dig) for x in ci),
                     'Desteklendi' if q['superiority_supported'] else 'Doğrulanmadı'))
    r.table(['Hedef','N','LLM-Prop','Router','Fark %95 GA','Üstünlük'],rows,[26,8,16,16,20,14],9.1)
    r.caption('AFLOW kilitli karşılaştırması. Hacim ve bant aralığı MAE; tür sonucu ROC-AUC.')
    r.tiles([(perc(af['volume']['gain_percent'],2),'Hacim MAE düşüşü'),
             (perc(af['band_gap']['gain_percent'],2),'Bant aralığı MAE düşüşü'),
             ('+'+num(af['is_gap_direct']['difference'],3),'ROC-AUC nokta farkı')])
    r.note('Çıkarım','Fark, Router lehine olacak yönde tanımlanmıştır. Üstünlük kararı üç hedef için düzeltilmiş tek taraflı alt sınıra dayanır. Tablodaki %95 aralıklar noktasaldır.')

    r.start(h,'Donmuş V10’un AFLOW’da yeniden uygulanması')
    r.paras('MP’de kullanılan bant aralığı kuralı, kaydedilmiş AFLOW uzman çıktılarına yeni eğitim veya eşik değişikliği olmadan uygulanmıştır. Bu, önceden puanlanmış kümede sonradan yapılan bir denetimdir; ikinci bir kör AFLOW testi değildir.',
            'Structured bu kuralın havuzunda yoktur. Standart rejimde zayıf kanıtta LLM-Prop’a dönüş mümkündür; AFLOW yeniden hesabında bu durum hiç tetiklenmemiştir. Tek başına Hybrid, 180 kaydın tamamı birlikte değerlendirildiğinde donmuş V10’dan ve AFLOW seçicisinden daha düşük MAE vermiştir.')
    methods=('llmprop','hybrid','v10_router','aflow_selective_blend')
    names=('LLM-Prop','Sabit Hybrid','Donmuş V10','AFLOW seçicisi')
    r.table(['Alt küme','N',*names],[
        (label,num(s[k]['n'],0),*(num(s[k]['mae'][m],4) for m in methods))
        for k,label in [('all','Tüm kayıtlar'),('zero','Sıfır aralık'),('positive','Pozitif aralık'),
                        ('formula_absent','Eğitimde formülü yok'),('formula_absent_positive','Formülü yok + pozitif')]
        ],[31,8,15,15,15,16],9)
    r.caption('Aynı AFLOW kayıtlarında bant aralığı MAE’si (eV).')
    f,a=figax()
    w=[replay['routing']['mean_weight'][m] for m in ARM]
    bars=a.barh(ARM_NAMES,w,color=ARM_COLORS)
    a.bar_label(bars,labels=[perc(100*x,1) for x in w],padding=3,color=INK,fontsize=8)
    a.set_xlim(0,max(w)*1.22);a.invert_yaxis();a.set_xlabel('Donmuş V10’da ortalama ağırlık');a.grid(axis='x')
    a.set_xticks([0,.1,.2,.3],['%0','%10','%20','%30'])
    r.plot(f,'Donmuş V10’un AFLOW üzerinde bant aralığı uzman ağırlıkları.',206)

    r.start(h,'AFLOW: bileşim örtüşmesi ve yapısal ayrıklık')
    n=s['all']['n']; missing=s['formula_absent']['n']
    r.paras(f'Tam MP eğitim referansına göre {num(n-missing,0)} AFLOW kristalinin indirgenmiş formülü eğitimde bulunur; {num(missing,0)} kristalin formülü bulunmaz. Bu sayım, maskeli betimden türetilen “görünür bileşim” rejiminden farklıdır. Aynı formül, aynı kristal anlamına gelmez.',
            'Önceki yapısal denetimde aynı formüllü MP aday çiftlerinde eşdeğerlik bulunmamıştır. Bu ifade kayıtlı arşivler ve StructureMatcher toleranslarıyla sınırlıdır. Yakın prototiplerin veya benzer koordinasyon çevrelerinin bulunmadığı sonucuna varılmaz.')
    f,a=figax()
    x=[s['formula_absent_positive']['mae'][m] for m in ('llmprop','graph','hybrid','v10_router','aflow_selective_blend')]
    tags=['LLM-Prop','Graph','Hybrid','Donmuş V10','AFLOW seçicisi']
    bars=a.barh(tags,x,color=[GRAY,GREEN,ORANGE,INK,PURPLE])
    a.bar_label(bars,labels=[num(v,4) for v in x],padding=3,color=INK,fontsize=8)
    a.set_xlim(0,max(x)*1.18);a.set_xlabel('Bant aralığı MAE’si (eV)');a.invert_yaxis();a.grid(axis='x')
    r.plot(f,f'Formülü eğitimde olmayan ve bant aralığı pozitif {s["formula_absent_positive"]["n"]} AFLOW kristali.',262)
    r.note('Alt grup yorumu','Bu küçük alt küme tanısaldır. İki Router sürümünün LLM-Prop’a göre daha düşük MAE vermesi, donmuş seçicinin bütün tekil uzmanlardan üstün olduğu anlamına gelmez.')

    r.start(h,'AFLOW: LLM-Prop çıktısının sıfıra yığılması')
    r.paras(f'Pozitif bant aralığı olan {num(s["positive"]["n"],0)} kristalin {num(b["positive_below_point_two"],0)}’inde LLM-Prop tahmini 0,2 eV’nin altındadır. Bu grupta gerçek ortalama {num(b["positive_true_mean"],3)} eV, taban tahmin ortalaması {num(b["positive_pred_mean"],3)} eV’dir.',
            f'Ham model çıktısı {num(b["scale"],4)} ile çarpıldığında kayıtlı taban tahmini birebir elde edilir. Sıfıra yığılma ham çıktıda da vardır; basit bir ölçekleme hesabı hatası tespit edilmemiştir. Ortak maske ve veri kaynağı etkileri mevcut tahminlerle nedensel olarak ayrıştırılamaz.')
    f,axs=plt.subplots(1,2,figsize=(8,3.8),layout='constrained',sharex=True,sharey=True)
    y=d.af_y
    limit=max(y.max(),d.af_pred['band_gap_router'].max(),d.af_pred['band_gap_llmprop'].max())
    for a,key,name,col in zip(axs,('band_gap_llmprop','band_gap_router'),('LLM-Prop','AFLOW seçicisi'),(GRAY,BLUE)):
        a.scatter(y,d.af_pred[key],s=13,color=col,alpha=.58)
        a.plot([0,limit],[0,limit],ls='--',lw=.9,color=INK)
        a.set(xlabel='Gerçek bant aralığı (eV)',title=name,xlim=(-.15,limit+.3),ylim=(-.15,limit+.3))
        a.grid(alpha=.35)
    axs[0].set_ylabel('Tahmin (eV)')
    r.plot(f,'AFLOW bant aralığı: gerçek değer ve kilitli tahminlerin saçılımı.',244)
    r.note('Sonuca etkisi','0 eV kayıtlarında LLM-Prop’un hatası daha düşüktür. Büyük toplam kazanım pozitif bant aralıklarındaki taban hatasından gelir. Bu nedenle göreli yüzde tek başına sunulmamalıdır.')

    r.start(h,'AFLOW: sınıflandırma kapsamı')
    q=af['is_gap_direct']; c=q['class_counts']; others=n-q['n']
    r.paras(f'Direct/Indirect ölçümüne yalnız pozitif bant aralığı ve açık tür etiketi bulunan {num(q["n"],0)} kristal dahil edilmiştir. Bunların {num(c["direct"],0)}’si direct, {num(c["indirect"],0)}’ü indirect etiketlidir. Dışarıda kalan {num(others,0)} kaydın tamamı metal değildir; pozitif aralığı olan bazı spin-polarize etiketler de ikili kurala alınmamıştır.',
            'AUC nokta farkı pozitiftir, fakat farkın güven aralığı sıfırı içerir. Brier düşüşü ikincil bir gözlemdir ve birincil AUC üstünlüğünün doğrulandığı anlamına gelmez.')
    f,a=figax()
    vals=(c['direct'],c['indirect'],others)
    a.pie(vals,startangle=90,colors=[BLUE,ORANGE,GRAY],wedgeprops={'width':.31,'edgecolor':WHITE})
    a.text(0,0,num(n,0),ha='center',va='center',fontsize=15,fontweight='bold')
    a.legend([f'{l}: {v} ({perc(100*v/n)})' for l,v in zip(('Direct','Indirect','İkili ölçüm dışında'),vals)],
             loc='center left',bbox_to_anchor=(.88,.5))
    r.plot(f,'AFLOW Direct/Indirect ölçüm kapsamı ve sınıf dağılımı.',220)
    r.table(['Ölçüt','LLM-Prop','RAG-Router','Yorum'],[
        ('ROC-AUC',num(q['llmprop']['roc_auc'],4),num(q['router']['roc_auc'],4),'Üstünlük doğrulanmadı'),
        ('Brier',num(q['llmprop']['brier'],4),num(q['router']['brier'],4),'İkincil hata ölçütü')],[23,22,22,33])
    r.caption('AFLOW’da sınıflandırma için birincil ve ikincil ölçütler.')


def closing_pages(r,d):
    h='D / Sonuç ve yeniden üretim'
    r.start(h,'Ne gösterildi, ne gösterilmedi?')
    r.paras('Ana MP/JARVIS karşılaştırmasında bant aralığı ve Brier hatası üç MP kümesinde, hacim MAE’si altı kümede LLM-Prop’a göre daha düşüktür. Hacimde etki her kümede aynı büyüklükte değildir; küçük OOD farkları ve negatif R² değerleri genel iddiayı sınırlar.',
            'AFLOW kilitli karşılaştırması, hacim ve bant aralığında LLM-Prop’a göre hata düşüşünü destekler. Direct/Indirect için AUC nokta artışı istatistiksel üstünlük kanıtı değildir. AFLOW’da bant aralığı kazanımının büyüklüğü, kullanılan LLM-Prop tabanının pozitif aralıklarda çok düşük tahminleriyle birlikte yorumlanır.')
    r.table(['İddia','Değerlendirme','Doğru kapsam'],[
        ('LLM-Prop’a göre sistem kazancı','Ana MP/JARVIS ölçümlerinde daha düşük nokta hataları','Geriye dönük, küme bazında'),
        ('AFLOW’da aktarım','Hacim ve bant aralığında düzeltilmiş sonuç destekli','Kilitli AFLOW sistemi ve kullanılan taban'),
        ('Her hedefte üstünlük','Desteklenmedi','Direct/Indirect belirsiz'),
        ('Dinamik seçimin tek başına katkısı','AFLOW bant aralığında desteklenmedi','Sabit Hybrid daha düşük MAE verdi'),
        ('Saf metin ve atom ölçeği','Ayrı iki deney','Atom sayısı ana deney girdisi değildir')],[32,33,35],9.7)
    r.caption('Sonuçların makalede kullanılabilecek kapsamı.')
    r.note('Ana mesaj','Çok uzmanlı sistem, aynı sorgu bilgisiyle LLM-Prop’un hatasını azaltabilir. Uzmanların toplam katkısı ile kristal başına seçimin katkısını ayırmak gerekir.')

    r.start(h,'Geçerlilik sınırları')
    r.paras('MP, JARVIS ve AFLOW farklı hesaplama iş akışları ve örneklem seçimleriyle oluşmuştur. Bir veri kaynağında elde edilen göreli hata düşüşü, diğer kaynaklara aynı büyüklükte taşınacak bir fiziksel sabit değildir.',
            'Ortak maskeli girdi, geometriye dayalı asimetrik sorgu bilgisini kısıtlar; modellerin ön eğitim geçmişi hakkında mutlak ayrıklık kanıtı vermez. Benzer formül ve prototipler retrieval için meşru destek olabilir, ancak yapı eşdeğerliği kontrolü ayrıca gerekir. AFLOW tam formül ve görünür formül kapsamları bu nedenle ayrılmıştır.')
    r.table(['Risk','Ele alınan kontrol','Kalan sınır'],[
        ('Geliştirme etkisi','Politika ve tahmin ayrımı; ayrı AFLOW karşılaştırması','MP/JARVIS ana sonuçları geriye dönük'),
        ('Örneklem bileşimi','Küme ve hedef bazında ayrı N','Alt grup farkları genellenemez'),
        ('Taban modelin aktarımı','AFLOW’da sıfır ve pozitif bant aralığı ayrımı','Kaynak ve ön işleme etkisi ayrıştırılamadı'),
        ('Sabit uzman etkisi','Tekil uzman ve eşit karışım karşılaştırmaları','Toplam kazanç seçiciye atfedilemez'),
        ('İstatistik','Bileşim gruplu belirsizlik; Holm veya AFLOW düzeltmesi','Küçük alt kümelerde geniş aralık')],[26,40,34],9.7)
    r.caption('Başlıca geçerlilik riskleri ve kullanılan denetimler.')

    r.start(h,'Yeniden üretim ve sonraki bilimsel kontrol')
    r.paras('Grafikler mevcut tahmin paketleri ve değerlendirme kayıtlarından üretilmiştir. Ana MAE ve Brier değerleri, rapor üretilirken kristal kimliği üzerinden yeniden eşleştirilip kayıtlı skorlarla karşılaştırılır. Yeni eğitim, LLM çağrısı veya dış veri indirme gerekmez.',
            'Bir sonraki bağımsız deney için AFLOW ve MP arasındaki ön işleme etkisi ayrıştırılmalıdır. Bant aralığı tabanının ham çıktıları, ortak maske ve kaynak farkının ayrı kontrol edildiği bir protokolle yeniden sınanabilir. Dinamik seçicinin katkısı için aynı uzman havuzu üzerinde sabit karışım karşılaştırması korunmalıdır.')
    r.table(['Dosya / dizin','Rol'],[
        ('volume_fix/artifacts/evaluation.json','MP/JARVIS metrikleri, yönlendirme ve belirsizlik'),
        ('volume_fix/artifacts/predictions/','Altı kümenin satır düzeyinde tahminleri'),
        ('llmprop_router_confirmation/evaluation.json','Kilitli AFLOW sonuçları'),
        ('frozen_v10_band_gap_audit.json','Donmuş V10’un AFLOW tekrar hesabı'),
        ('run_generate_final_pdf.ps1','Yalnız rapor üretimi')],[53,47],9.3)
    r.caption('Sonuçların izlenebileceği kayıtlar.')
    r.note('Raporlama ilkesi','Sonuç tablosu, girdi ve politika değişmeden yeniden üretilir. Doğrulanmayan bir bulgu olumlu sonuç olarak yeniden adlandırılmaz.')


def render(path):
    d=Data();r=Book(path)
    method_pages(r,d)
    result_pages(r,d)
    aflow_pages(r,d)
    closing_pages(r,d)
    r.finish()
    return r.pages,r.figures


def verify_pdf(path,pages,figures,preview=None):
    import pymupdf
    with pymupdf.open(path) as d:
        if len(d)!=pages or pages<40: raise ValueError(f'Unexpected page count: {len(d)} / {pages}')
        text=[]
        for i,page in enumerate(d,1):
            if abs(page.rect.width-W)>.1 or abs(page.rect.height-H)>.1:raise ValueError('PDF is not portrait A4.')
            spans=[span for b in page.get_text('dict')['blocks'] if 'lines' in b
                   for l in b['lines'] for span in l['spans']]
            if any(s['color'] not in (0x111111,0x222222)
                   or not page.rect.contains(pymupdf.Rect(s['bbox'])) for s in spans):
                raise ValueError(f'Text color/bounds on page {i}.')
            text.append(page.get_text())
            if preview:
                page.get_pixmap(matrix=pymupdf.Matrix(.52,.52),alpha=False).save(preview/f'page-{i:02d}.png')
        all_text='\n'.join(text)
        if [int(s) for s in re.findall(r'Şekil\s+(\d+)\.',all_text)]!=list(range(1,figures+1)):
            raise ValueError('Missing or non-consecutive captions.')
        if AUTHOR not in text[0] or '2.599' not in text[0] or 'AFLOW' not in all_text:
            raise ValueError('Title/summary or AFLOW appendix missing.')
        if re.search(r'\b(?:ettim|kurdum|ölçtüm|sınadım|inceledim|karşılaştırdım|buldum|kullandım)\b',all_text,re.I):
            raise ValueError('Unexpected first person wording.')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'output/pdf/Kristal_LLMProp_Router_Raporu.pdf')
    p.add_argument('--preview-dir',type=Path)
    q=p.parse_args()
    target=q.output.resolve()
    target.parent.mkdir(parents=True,exist_ok=True)
    if q.preview_dir:q.preview_dir.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.crystal-research-',dir=target.parent) as tmp:
        staged=Path(tmp)/target.name
        pages,figures=render(staged)
        verify_pdf(staged,pages,figures,q.preview_dir)
        staged.replace(target)
    print(f'PDF: {target} ({pages} sayfa, {figures} şekil/tablo)',flush=True)


if __name__=='__main__':
    main()
