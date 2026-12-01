"""Render the frozen crystal results. Reads JSON only; never runs experiments."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape

from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parent
FINAL = ROOT / 'v10_final_internship_router/volume_fix/artifacts/evaluation.json'
SCALED = ROOT / 'v8_true_router/artifacts/evaluation_scores/evaluation.json'
INPUTS = ROOT / 'v9_pure_equal_router/artifacts/inputs/manifest.json'
ELECTRONIC_AUDIT = ROOT / 'crystal_report_electronic_audit.json'
EARLIER_CONTROL = ROOT / 'results/real_research/final_complete_v7/evaluation.json'
AFLOW = ROOT / 'safe_router_followup/aflow_rest_study/llmprop_router_confirmation'
AFLOW_POLICY = ROOT / 'v10_final_internship_router/regime_router/artifacts/policy_frozen.json'
TITLE = 'Kristal Özellik Tahmininde Çok Uzmanlı RAG-Router ve LLM-Prop Karşılaştırması — Akif Emre Çakıcı'
PAGE_COUNT, FIGURE_COUNT = 25, 26
W,H = 960,540
INK, BODY, WHITE, CARD = '#111111','#222222','#FFFFFF','#F7F7F7'
BLUE, ORANGE, GREEN, PURPLE, RED, GRAY = '#2E6B8E','#D9824F','#2A8C68','#705E8C','#B35962','#7D8085'
ARM = ('llmprop','vector','hybrid','graph','hyde','structured','v10_router')
NAME = ('LLM-Prop','Vector','Hybrid','Graph','HyDE','Structured','Router')
COLORS = (GRAY,BLUE,ORANGE,GREEN,PURPLE,RED,INK)
SUFFIX = ('standard','composition_ood','structural_stress')
REG = ('Standart','Bileşim-OOD','Yapısal stres')
KEYS = tuple(src+'_'+s for src in ('mp','jarvis') for s in SUFFIX)
NAMES = tuple(src+' '+s for src in ('MP','JARVIS') for s in REG)
SHORT = ('MP Std.','MP OOD','MP Stres','JARVIS Std.','JARVIS OOD','JARVIS Stres')

def tr(x,d=2):
    return f'{x:,.{d}f}'.replace(',', '_').replace('.', ',').replace('_','.')

def pct(x,d=2,sign=False):
    return ('+' if sign and x>0 else '')+'%'+tr(x,d)

def compare(a,b):
    return 100*(a-b)/a

class Report:
    def __init__(self,path):
        fonts = Path(os.environ.get('WINDIR','C:/Windows')) / 'Fonts'
        for name,file in (('Regular','segoeui.ttf'),('Bold','segoeuib.ttf'),('Italic','segoeuii.ttf')):
            pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
        self.c = Canvas(str(path), pagesize=(W,H), pageCompression=1)
        self.c.setTitle(TITLE)
        self.c.setAuthor('Akif Emre Çakıcı')
        self.c.setSubject('LLM-Prop ile eşit girdili karşılaştırma ve birim hücre ölçekleme deneyi')
        self.pages = 0
        self.figures = 0

    def rect(self,x,y,w,h,fill=CARD,r=0):
        self.c.setFillColor(HexColor(fill))
        if r: self.c.roundRect(x,H-y-h,w,h,r,fill=1,stroke=0)
        else: self.c.rect(x,H-y-h,w,h,fill=1,stroke=0)

    def text(self,s,x,y,w,size=16,bold=False,align=0,max_h=None,italic=False):
        style = ParagraphStyle('txt',fontName='Italic' if italic else 'Bold' if bold else 'Regular',fontSize=size,
                               leading=size*1.25,textColor=HexColor(INK if bold else BODY),alignment=align)
        p = Paragraph(escape(str(s)),style)
        _, height = p.wrap(w,H)
        if y+height>H-15 or (max_h is not None and height>max_h):
            raise ValueError(f'Page {self.pages}: text exceeds space: {s}')
        p.drawOn(self.c,x,H-y-height)
        return height

    def line(self,x,y,a,b,color=GRAY,width=.55):
        self.c.setStrokeColor(HexColor(color));self.c.setLineWidth(width)
        self.c.line(x,H-y,a,H-b)

    def start(self,title=None,subtitle=''):
        self.pages+=1
        self.rect(0,0,W,H,WHITE)
        if title:
            label = f'{self.pages-1}. {title}' if self.pages > 1 else title
            self.text(label,42,44,876,29,True,max_h=40)
        if subtitle: self.text(subtitle,42,97,876,15,max_h=40)

    def end(self): self.c.showPage()

    def caption(self,s,y,x=42,w=876):
        self.figures+=1
        self.text(f'Şekil {self.figures}. {s}',x,y,w,12,align=1,max_h=31,italic=True)

    def card(self,x,y,w,h,title,body,color=None):
        self.rect(x,y,w,h,CARD,8)
        if color: self.rect(x+13,y+14,5,18,color,2)
        left=29 if color else 15
        th=self.text(title,x+left,y+11,w-left-13,17,True,max_h=h-29)
        self.text(body,x+15,y+17+th,w-30,14,max_h=h-23-th)

    def grid(self,items,cols=2,y=155,h=106,gap=14):
        w=(876-gap*(cols-1))/cols
        for i,(title,body,*color) in enumerate(items):
            self.card(42+(i%cols)*(w+gap),y+(i//cols)*(h+gap),w,h,title,body,color[0] if color else None)

    def flow(self,items,y=193,h=124):
        gap=24; w=(876-gap*(len(items)-1))/len(items)
        for i,(title,body) in enumerate(items):
            x=42+i*(w+gap)
            self.card(x,y,w,h,title,body)
            if i+1<len(items):
                x+=w; cy=y+h/2
                self.line(x+4,cy,x+gap-4,cy,INK,1.1)
                self.line(x+gap-9,cy-4,x+gap-4,cy,INK,1.1)
                self.line(x+gap-9,cy+4,x+gap-4,cy,INK,1.1)

    def note(self,s,y=464):
        self.rect(42,y,876,55,CARD,7)
        self.text(s,56,y+10,848,13,max_h=35)

    def legend(self,items,y=150):
        x=42
        for label,color in items:
            self.rect(x,y+4,11,11,color,2)
            self.text(label,x+16,y,180,12)
            x+=24+pdfmetrics.stringWidth(label,'Regular',12)

    def table(self,heads,rows,widths,y=164,height=39):
        for i,row in enumerate([heads,*rows]):
            yy=y+i*height
            if i==0 or i%2: self.rect(42,yy,sum(widths),height,CARD)
            x=42
            for j,(v,w) in enumerate(zip(row,widths)):
                self.text(v,x+8,yy+9,w-16,13,i==0,max_h=height-10)
                x+=w
            self.line(42,yy+height,42+sum(widths),yy+height,'#DDDDDD')

    def bars(self,labels,series,colors,limit,d=2,y=184,h=223,bar_names=None):
        # Zero-based bars, with values printed in black.
        left,right = 49,911
        base=y+h; plot=right-left
        groups=len(labels); n=len(series)
        g=plot/groups; bw=min(65,g*.82/n)
        for step in range(5):
            yy=base-h*step/4
            self.line(left,yy,right,yy,'#E3E3E3')
        for i,label in enumerate(labels):
            mid=left+g*(i+.5)
            self.text(label,mid-g/2+2,base+(60 if bar_names else 12),g-4,13,True,1)
            for j,values in enumerate(series):
                v=values[i]
                bar=h*v/limit
                xx=mid+(j-n/2)*bw
                self.rect(xx+2,base-bar,bw-4,bar,colors[j])
                self.text(tr(v,d),xx-4,base-bar-19,bw+8,11,True,1)
                if bar_names:
                    self.c.saveState()
                    self.c.translate(xx+bw/2+3,H-base-8)
                    self.c.rotate(49)
                    self.c.setFillColor(HexColor(INK))
                    self.c.setFont('Regular',10)
                    self.c.drawRightString(0,0,bar_names[j])
                    self.c.restoreState()

    def horizontal(self,labels,series,colors,limit,d=2,y=183,step=40):
        left=228; width=570; n=len(series)
        for i,label in enumerate(labels):
            yy=y+i*step
            self.text(label,42,yy+1,176,13,True)
            for j,values in enumerate(series):
                v=values[i]; bar=width*v/limit; by=yy+j*15
                self.rect(left,by,bar,11,colors[j],2)
                self.text(tr(v,d),left+bar+7,by-2,93,11,True)

    def donut(self,cx,cy,r,parts,colors,center):
        total=sum(parts); angle=90
        for val,col in zip(parts,colors):
            size=360*val/total
            self.c.setFillColor(HexColor(col))
            self.c.wedge(cx-r,H-cy-r,cx+r,H-cy+r,angle,size,fill=1,stroke=0)
            angle+=size
        self.c.setFillColor(HexColor(WHITE))
        self.c.circle(cx,H-cy,r*.64,fill=1,stroke=0)
        self.text(center,cx-r,cy-14,2*r,20,True,1)

    def donut_labels(self,x,y,w,parts,labels,colors):
        for i,(count,label,color) in enumerate(zip(parts,labels,colors)):
            yy=y+24*i
            self.rect(x,yy+4,12,12,color,2)
            self.text(f'{tr(count,0)} {label} ({pct(100*count/sum(parts),1)})',
                      x+22,yy,w-22,14,max_h=19)

    def heat(self,headers,rows,y=161,step=42):
        width=(876-190)/len(headers)
        for j,l in enumerate(headers): self.text(l,232+j*width,y,width,12,True,1)
        for i,(label,values,d,better_high) in enumerate(rows):
            yy=y+37+i*step
            self.text(label,48,yy+7,180,13,True)
            low,high=min(values),max(values)
            for j,v in enumerate(values):
                ratio=(v-low)/(high-low) if high>low else .5
                strength=.08+.41*(ratio if better_high else 1-ratio)
                source=HexColor(COLORS[j])
                color='#'+''.join(f'{round(255*(1-strength*(1-u))):02x}' for u in (source.red,source.green,source.blue))
                x=232+j*width
                self.rect(x+2,yy,width-4,step-5,color,4)
                self.text(tr(v,d),x,yy+7,width,13,True,1)

    def stacks(self,labels,counts,y=183,step=38):
        for i,(label,values) in enumerate(zip(labels,counts)):
            yy=y+i*step
            self.text(label,42,yy+2,170,13,True)
            x=221
            total=sum(values)
            for v,col in zip(values,COLORS):
                width=625*v/total
                if v: self.rect(x,yy,width,19,col)
                x+=width
            self.text(tr(total,0),856,yy+1,55,12,True)
            detail='  |  '.join(f'{arm}: {tr(v,0)}' for arm,v in zip(NAME,values) if v)
            self.text(detail,221,yy+22,690,11,max_h=15)

    def percentage_label(self,x,y,width,fraction):
        label=pct(100*fraction,0)
        pill=pdfmetrics.stringWidth(label,'Bold',11)+12
        if width < pill+6:
            return
        left=x+(width-pill)/2
        self.rect(left,y+2,pill,17,CARD,3)
        self.text(label,left,y+3,pill,11,True,1,max_h=15)


def render(path):
    with FINAL.open(encoding='utf-8-sig') as stream:
        final=json.load(stream)['cohorts']
    with SCALED.open(encoding='utf-8-sig') as stream:
        scaled=json.load(stream)['cohorts']
    with INPUTS.open(encoding='utf-8-sig') as stream:
        train_rows=json.load(stream)['datasets']['train']['rows']
    with ELECTRONIC_AUDIT.open(encoding='utf-8-sig') as stream:
        audit=json.load(stream)
    if audit['evaluation_sha256'] != hashlib.sha256(FINAL.read_bytes()).hexdigest():
        raise ValueError('The electronic audit belongs to a different frozen evaluation.')
    with EARLIER_CONTROL.open(encoding='utf-8-sig') as stream:
        earlier=json.load(stream)['cohorts']
    with (AFLOW/'frozen_v10_band_gap_audit.json').open(encoding='utf-8-sig') as stream:
        aflow=json.load(stream)
    with (AFLOW/'evaluation.json').open(encoding='utf-8-sig') as stream:
        aflow_registered=json.load(stream)
    if (aflow['aflow_evaluation_sha256']!=hashlib.sha256((AFLOW/'evaluation.json').read_bytes()).hexdigest()
            or aflow['prediction_lock_sha256']!=aflow_registered['prediction_lock_sha256']
            or aflow['policy_sha256']!=hashlib.sha256(AFLOW_POLICY.read_bytes()).hexdigest()):
        raise ValueError('AFLOW audit does not match the saved evaluation and original V10 policy.')

    def prop(i,t): return final[KEYS[i]]['properties'][t]
    def metrics(t,m,method,count):
        return [prop(i,t)['metrics'][method][m] for i in range(count)]
    def pair(t,m,count):
        return [metrics(t,m,a,count) for a in ('llmprop','v10_router')]
    def gains(t,m,count):
        return [compare(a,b) for a,b in zip(*pair(t,m,count))]

    gap=gains('band_gap','MAE',3)
    brier=gains('is_gap_direct','Brier',3)
    vol=gains('volume','MAE',6)
    auc=pair('is_gap_direct','ROC_AUC',3)
    n=[final[k]['rows'] for k in KEYS]
    if n!=[scaled[k]['n'] for k in KEYS]:
        raise ValueError('Scaled and text-only cohort counts differ.')
    scale=[compare(m['llmprop']['MAE'],m['selected_policy']['MAE']) for m in
           (scaled[k]['properties']['volume']['metrics'] for k in KEYS)]
    all_gains=(*gap,*brier,*vol)
    positive=sum(x>0 for x in all_gains)
    r=Report(path)
    legend=[('LLM-Prop',GRAY),('RAG-Router',INK)]
    arm_legend=list(zip(NAME[:6],COLORS[:6]))

    r.start()
    r.text(TITLE,42,27,876,25,True,max_h=65)
    r.text('Deney özeti · Bant aralığı, bant aralığı türü ve birim hücre hacmi',42,98,876,15)
    r.grid([
        ('1  Bant aralığı','Üç MP kümesinde MAE düşüşü: '+', '.join(pct(x) for x in gap)+'.',BLUE),
        ('2  Bant aralığı türü','Üç MP kümesinde Brier hatası '+', '.join(pct(x) for x in brier)+' düştü; ROC-AUC yükseldi.',GREEN),
        ('3  Saf metinle hacim',f'{len(vol)} kümenin {sum(x>0 for x in vol)}’sında daha düşük ortalama hata; en büyük düşüş {pct(max(vol))}.',ORANGE),
        ('4  Hücre ölçeği',f'Atom sayısını kullanan ayrı hacim deneyinde MAE düşüşü {pct(min(scale),1)} ile {pct(max(scale),1)} arasında.',PURPLE),
        ('5  OOD’de hacim','Saf metinle OOD hacim farkları sınırlı kaldı. Atom sayısını kullanan ayrı deneyde daha büyük düşüşler görüldü.',RED),
        ('Kapsam',f'{tr(sum(n),0)} MP/JARVIS kristali, 3 hedef, {len(n)} küme. AFLOW dış kaynak analizi sonda ayrı verilir.',GRAY)
    ],y=129,h=110,gap=12)
    r.caption('Hedefler, değerlendirme kapsamı ve temel bulgular.',492)
    r.end()

    r.start('Araştırma soruları')
    r.grid([
        ('01  Ortak girdi','Aynı maskeli metinle çalışan bir RAG-Router, LLM-Prop’tan daha düşük hata verebilir mi?'),
        ('02  Uzman seçimi','Bileşim ve yapısal karmaşıklık değiştiğinde hangi uzmanlar öne çıkıyor?'),
        ('03  Olasılık tahmini','Doğrudan ve dolaylı bant aralıkları daha iyi ayrılırken olasılık hatası da düşüyor mu?'),
        ('04  Hücre boyutu','Saf metinle elde edilen hacim kazanımı, atom sayısı kullanıldığında nasıl değişiyor?')
    ],y=145,h=131)
    r.caption('Deneyi yönlendiren dört soru.',434)
    r.end()

    r.start('Deney akışı',
            'Uzman tahminleri ile bu tahminleri kullanan yönlendirme kuralları ayrı adımlarda ele alındı.')
    r.flow([('Ortak girdi','Kristal betimlerindeki ölçüler maskelendi.'),
            ('Uzman kanalları','Metin, motif ve komşuluk kanıtı ayrı kanallarda toplandı.'),
            ('Yönlendirme','Sayısal eşikler geliştirme kümelerinde seçildi.'),
            ('Değerlendirme','Sabit karar kurallarıyla MP ve JARVIS sonuçları karşılaştırıldı.')],h=143)
    r.caption('Maskeli girdiden değerlendirmeye uzanan işlem akışı.',355)
    r.note('Sayısal eşikler geliştirme kümelerinde seçildi. Önceki MP ve JARVIS sonuçları uzman havuzlarının tasarımına yön verdi; sonuçlar yeni bir kör testin kanıtı olarak yorumlanmamalıdır.',423)
    r.end()

    r.start('Eğitim ve değerlendirme kapsamı',
            'Komşu havuzu eğitim kristallerinden oluşur. Değerlendirme kayıtları bu havuzun dışındadır.')
    left=[train_rows,sum(n)]
    right=[sum(n[:3]),sum(n[3:])]
    r.donut(254,249,90,left,[BLUE,GRAY],tr(sum(left),0))
    r.donut(704,249,90,right,[GREEN,ORANGE],tr(sum(right),0))
    r.text('Eğitim ve değerlendirme',54,353,400,17,True,1)
    r.text('Değerlendirme kaynakları',504,353,400,17,True,1)
    r.donut_labels(142,391,300,left,['Eğitim','Değerlendirme'],[BLUE,GRAY])
    r.donut_labels(608,391,278,right,['MP','JARVIS'],[GREEN,ORANGE])
    r.caption('Eğitim havuzu ve değerlendirme kayıtları.',456,52,404)
    r.caption('MP ve JARVIS kayıtlarının dağılımı.',456,502,404)
    r.end()

    r.start('Değerlendirme rejimleri',
            'Küme adları sonuçları gruplamak için kullanıldı; seçiciye girdi olarak verilmedi.')
    r.table(('Rejim','MP','JARVIS','Değerlendirme amacı'),[
        ('Standart',tr(n[0],0),tr(n[3],0),'Olağan dağılımda tahmin hatası'),
        ('Bileşim-OOD',tr(n[1],0),tr(n[4],0),'Farklı bileşimlere aktarım'),
        ('Yapısal stres',tr(n[2],0),tr(n[5],0),'Yapısal olarak zor örneklerde tahmin hatası')],
        (188,80,85,523),height=51)
    r.caption('Üç zorluk rejimindeki değerlendirme kayıtları.',382)
    r.note('MP’de üç hedef de ölçüldü. JARVIS karşılaştırması yalnızca hacmi kapsıyor.',433)
    r.end()

    r.start('Uzmanlar ve referans model')
    r.grid([
        ('LLM-Prop','Ortak maskeli metinden referans tahmini üretir.',GRAY),
        ('Vector RAG','Yoğun metin vektörleriyle benzer eğitim kristallerini bulur.',BLUE),
        ('Hybrid RAG','BM25 ve yoğun vektör sıralarını birleştirir.',ORANGE),
        ('Element-Motif Graph','Element, simetri ve motif ortaklığıyla komşuları sıralar.',GREEN),
        ('Qwen3:4b HyDE','Maskeli sorgudan kısa bir hipotez üretir ve aramada kullanır.',PURPLE),
        ('Structured','Maskeli metin ve metinden türetilen bileşim özellikleriyle doğrudan tahmin yapar.',RED)
    ],cols=3,y=139,h=155)
    r.caption('Beş uzman kanalı ve LLM-Prop referansı.',475)
    r.end()

    r.start('Ortak girdi ve maskeleme',
            'Saf metin deneyinde hücre atom sayısı, CIF geometrisi ve açık bağ uzunlukları kullanılmadı.')
    r.flow([('Ham betim','Kristal betimindeki ölçü ifadeleri belirlenir.'),
            ('Maskeleme','Uzunluklar [NUM], açılar [ANG] ile değiştirilir.'),
            ('Ortak metin','LLM-Prop ve uzmanlar aynı görünür sorguyu alır.'),
            ('Ayrı etiketler','Sorgunun hedef değeri yalnızca puanlama sırasında açılır.')],h=138)
    r.caption('Saf metin deneyinde girdinin hazırlanması ve hedeflerin ayrılması.',355)
    r.note('RAG yöntemleri, ortak sorgunun yanı sıra eğitim komşularının etiketlerinden yararlanır.',423)
    r.end()

    r.start('Hedefe göre yönlendirme')
    r.grid([
        ('Bant aralığı','Uzman seçimi metin ve bileşim uyumuna bağlıdır. Standart rejimde kanıt zayıfsa LLM-Prop kullanılır.',BLUE),
        ('Doğrudan / dolaylı','Sınıf olasılığı, rejime göre farklı uzmanların tahminlerinden birleştirilir.',GREEN),
        ('Hacim','Yakın kalibrasyon komşusu oran düzeltmesine, güçlü tam kütüphane kanıtı sınırlı düzeltmeye izin verir.',ORANGE),
        ('Güven yetersizse','İki kanıt koşulu da sağlanmadığında LLM-Prop hacim tahmini değiştirilmez.',GRAY)
    ],h=142)
    r.caption('Üç hedef için kullanılan karar kuralları.',470)
    r.end()

    r.start('Bant aralığı tahmin hatası',
            'MAE, eV cinsinden ortalama mutlak hatadır. Daha düşük değer daha iyidir.')
    r.legend(legend)
    r.bars(REG,pair('band_gap','MAE',3),[GRAY,INK],1.65,3)
    r.caption('MP kümelerinde LLM-Prop ve RAG-Router bant aralığı MAE’si.',441)
    r.note('MAE düşüşü: '+ '  |  '.join(f'{label}: {pct(x)}' for label,x in zip(REG,gap)),466)
    r.end()

    r.start('Bant aralığında tekil uzmanlar',
            'Her rejimde aynı eV ölçeği kullanılmıştır.')
    series=[metrics('band_gap','MAE',a,3) for a in ARM]
    r.bars(REG,series,COLORS,1.65,3,y=177,h=174,bar_names=NAME)
    r.caption('Referans model, tekil uzmanlar ve RAG-Router için bant aralığı MAE’si.',438)
    best_arms=[min(range(1,6),key=lambda j: series[j][i]) for i in range(3)]
    earlier_routed=sum(earlier[k]['decisions']['V7_Router::band_gap']['routed'] for k in KEYS[:3])
    r.note('En düşük tekil uzman hatası: '+ '  |  '.join(f'{label}: {NAME[j]}' for label,j in zip(REG,best_arms))+
           f'. Önceki yaklaşım, {tr(sum(n[:3]),0)} kaydın yalnızca {earlier_routed}’inde LLM-Prop tahminini değiştirmişti.',466)
    r.end()

    r.start('Sınıf olasılıklarında Brier hatası',
            'Brier, tahmin edilen olasılıkla gerçek sınıf arasındaki ortalama karesel hatadır.')
    r.legend(legend)
    r.bars(REG,pair('is_gap_direct','Brier',3),[GRAY,INK],.32,3)
    r.caption('Doğrudan ve dolaylı bant aralığı tahminlerinde Brier hatası.',441)
    r.note('Brier düşüşü: '+ '  |  '.join(f'{label}: {pct(x,1)}' for label,x in zip(REG,brier)),466)
    r.end()

    r.start('Doğrudan ve dolaylı sınıfların ayrımı',
            'ROC-AUC, modelin iki sınıfı ne kadar iyi sıraladığını ölçer. Daha yüksek değer daha iyidir.')
    r.legend(legend)
    r.bars(REG,auc,[GRAY,INK],1.,3)
    r.caption('Üç MP kümesinde doğrudan ve dolaylı bant aralığı ROC-AUC değerleri.',441)
    r.note('ROC-AUC: '+ '  |  '.join(f'{label}: {tr(a,3)} → {tr(b,3)}' for label,a,b in zip(REG,*auc)),466)
    r.end()

    r.start('Sınıflandırma: referanslar ve alt küme',
            'ROC-AUC değerleri. İlk dört değer tüm kayıtları, son iki değer gerçek bant aralığı sıfırdan büyük kayıtları kapsar.')
    static_auc=metrics('is_gap_direct','ROC_AUC','static_ensemble',3)
    old_control_auc=[earlier[k]['properties']['is_gap_direct']['point_metrics']['matched_no_rag_control']['ROC_AUC']
                     for k in KEYS[:3]]
    audit_auc=[audit['cohorts'][k] for k in KEYS[:3]]
    r.table(('MP rejimi','LLM-Prop','RAG-Router','Sabit ortalama','Önceki kontrol','LLM-Prop (Eg > 0)','RAG-Router (Eg > 0)'),[
        (name,tr(a,3),tr(b,3),tr(c,3),tr(d,3),tr(f['llmprop_auc'],3),tr(f['router_auc'],3))
        for name,a,b,c,d,f in zip(REG,*auc,static_auc,old_control_auc,audit_auc)],
        (138,115,110,118,120,137,138),y=160,height=53)
    r.caption('Tüm kayıtlar ve pozitif bant aralığı alt kümesinde sıralama performansı.',383)
    r.note('Sabit uzman ortalaması üç kümede de daha yüksek AUC verdi. Bileşim-OOD’de yalnız pozitif bant aralığı olan kayıtlar alındığında RAG-Router’ın LLM-Prop’a göre AUC artışı kayboldu ve yön değiştirdi.',431)
    r.end()

    va,vb=pair('volume','MAE',6)
    for start,src in [(0,'MP'),(3,'JARVIS')]:
        r.start(src+' kümelerinde saf metinle hacim tahmini',
                'Hacim MAE’si Å³ cinsindendir. İki yöntem de aynı maskeli sorguyu kullanır.')
        r.legend(legend)
        r.bars(REG,[va[start:start+3],vb[start:start+3]],[GRAY,INK],max(va[start:start+3])*1.18,2)
        r.caption(src+' kümelerinde saf metin hacim MAE’si.',441)
        r.note('MAE düşüşü: '+ '  |  '.join(f'{label}: {pct(g)}' for label,g in zip(REG,vol[start:start+3])),466)
        r.end()

    r.start('Birim hücre ölçekleme analizi',
            'Hacim hücrenin boyutuna bağlıdır. Ölçekli RAG deneyi bu bilgiyi atom sayısı üzerinden kullanır.')
    r.legend([('Saf metin',GRAY),('Atom sayısıyla ölçekli RAG-Router',INK)])
    r.horizontal(NAMES,[vol,scale],[GRAY,INK],55.,2,y=181,step=41)
    r.caption('Her koşunun kendi LLM-Prop referansına göre hacim MAE düşüşü (%).',426)
    r.note('Saf metin koşulunda hücre atom sayısı yoktur. Ölçekli koşuda hem girdi hem uzman kuralları farklıdır.',455)
    r.end()

    r.start('Atom başına hacim aktarımı',
            'Komşu hücrenin toplam hacmi doğrudan kopyalanmak yerine, sorgu hücresinin atom sayısına göre ölçeklenir.')
    r.flow([('Komşu hacmi','Başlangıç değeri, komşunun birim hücre hacmidir.'),
            ('Atom başına','Komşu hacmi, kendi hücresindeki atom sayısına bölünür (V/N).'),
            ('Sorgu hücresi','Atom başına hacim, sorgu hücresindeki atom sayısıyla çarpılır.'),
            ('Uzman seçimi','Ölçekli uzman tahmini ayrı deneyde değerlendirilir.')],y=154,h=116)
    r.grid([
        ('Ölçekli deneyin sonucu',f'Altı kümede hacim MAE düşüşü {pct(min(scale),1)} ile {pct(max(scale),1)} arasında. JARVIS Bileşim-OOD sonucu {pct(scale[4],1)}.'),
        ('İki deney arasındaki fark','Saf metin deneyinde hücredeki atom sayısı (N) girdi olarak verilmez. Ölçekli deneyde komşunun atom başına hacmi (V/N), hücre boyutu farkını hesaba katmak için sorgunun atom sayısıyla çarpılır.')
    ],y=308,h=156)
    r.caption('Ölçekli deneyde komşu hacminin sorgu hücresine aktarımı.',478)
    r.end()

    r.start('Hacim kazanımları ve belirsizlik',
            'Pozitif fark daha düşük MAE demektir. %95 güven aralıkları bileşime göre gruplanarak hesaplanmıştır.')
    data=[]
    significant=[]
    short_names=('MP Standart','MP OOD','MP Stres','JARVIS Standart','JARVIS OOD','JARVIS Stres')
    for i,nm in enumerate(NAMES):
        c=prop(i,'volume')['contrasts_v10']['llmprop']
        ci=c['cluster_bootstrap_ci95_loss_reduction']
        data.append((nm,tr(va[i]-vb[i],3), ' / '.join(tr(x,3) for x in ci) if ci else 'Hesaplanmadı',pct(vol[i])))
        tests=c['cluster_paired_tests']
        ps=[tests.get(k) for k in ('wilcoxon_p_holm','paired_t_p_holm')]
        if vol[i]>0 and all(p is not None and p<.05 for p in ps):
            significant.append(f'{short_names[i]} ({pct(vol[i])})')
    r.table(('Küme','MAE farkı (Å³)','%95 güven aralığı (Å³)','MAE düşüşü'),data,(232,173,250,221),y=147,height=42)
    r.caption('Saf metinle hacim MAE farkı ve %95 güven aralığı.',446)
    summary=('İstatistiksel olarak anlamlı MAE düşüşü: '+ ' ve '.join(significant)+'. ' if significant else '')
    r.note(summary+'OOD’de ortalama fark sınırlı kaldı; komşu güveni düşük olduğunda LLM-Prop tahmini korundu.',466)
    r.end()

    r.start('Rejime göre uzman performansı',
            'Koyu ton satır içindeki daha iyi sonucu gösterir: bant aralığında düşük MAE, sınıflandırmada yüksek ROC-AUC.')
    headers=('LLM-Prop','Vector','Hybrid','Graph','HyDE','Structured','RAG-Router')
    heat=[]
    for t,m,label,hi in [('band_gap','MAE','MAE',False),('is_gap_direct','ROC_AUC','AUC',True)]:
        for i,label2 in enumerate(REG):
            heat.append((label+' / '+label2,[prop(i,t)['metrics'][a][m] for a in ARM],3,hi))
    r.heat(headers,heat,y=153,step=47)
    r.caption('Bant aralığı ve sınıflandırmada uzman-rejim karşılaştırması.',481)
    r.end()

    r.start('Hacim tahmininde uzman seçimi',
            'Her kristal, en yüksek ağırlıklı uzmana bir kez yazıldı. Sağdaki sayı, küme büyüklüğüdür.')
    r.legend(arm_legend,145)
    counts=[[prop(i,'volume')['routing']['top_expert_count'][a] for a in ARM[:6]] for i in range(6)]
    r.stacks(NAMES,counts,y=181,step=43)
    r.caption('Hacim kararlarının uzmanlara göre sayısı; sıfır seçimler satırlarda gösterilmez.',451)
    r.end()

    r.start('Elektronik hedeflerde uzman ağırlıkları',
            'Çubuklar küme ortalamasını gösterir. Etiket sığmayan küçük dilimler çubukta korunur.')
    r.legend(arm_legend,148)
    for top,t,label in [(190,'band_gap','Bant aralığı'),(332,'is_gap_direct','Doğrudan / dolaylı')]:
        r.text(label,42,top-13,876,15,True)
        for i in range(3):
            yy=top+15+i*33
            r.text(REG[i],42,yy,170,13)
            x=221
            for arm,color in zip(ARM[:6],COLORS):
                w=prop(i,t)['routing']['mean_weight'][arm]
                width=665*w
                if w>0:
                    r.rect(x,yy,width,21,color)
                    r.percentage_label(x,yy,width,w)
                x+=width
    r.caption('Bant aralığı ve sınıflandırma tahminlerine giren ortalama uzman ağırlıkları.',452)
    r.end()

    r.start('Sonuç',
            f'RAG-Router, {positive}/{len(all_gains)} karşılaştırmada LLM-Prop’tan daha düşük ortalama hata verdi.')
    r.grid([
        ('Bant aralığı',f'En büyük MAE düşüşü {pct(max(gap))} ile {NAMES[gap.index(max(gap))]} kümesinde görüldü.',BLUE),
        ('Doğrudan / dolaylı','Tam MP kümelerinde Brier ve AUC, LLM-Prop’a göre iyileşti. AUC’de sabit uzman ortalaması daha yüksek sonuç verdi.',GREEN),
        ('Saf metin hacmi',f'En büyük MAE düşüşü {pct(max(vol))} ile {NAMES[vol.index(max(vol))]} kümesinde. OOD hacim farkları daha küçük.',ORANGE),
        ('Hücre ölçeği','Atom sayısı kullanan ayrı deneyde hacim kazanımları daha büyük. Bu koşu, eşit girdili karşılaştırmadan ayrı değerlendirilir.',PURPLE)
    ],h=143)
    r.caption('Hedefler bazında sonuçların özeti.',472)
    r.end()

    r.start('Sonraki deneyler',
            'Bir sonraki değerlendirmede karar kuralları önceden sabitlenerek yeni veriler üzerinde sınanabilir.')
    r.flow([('01  Veri','Yöntem geliştirmede kullanılmamış kristallerin ayrılması.'),
            ('02  Güven','Komşu güveninin farklı verilerde sınanması.'),
            ('03  Ölçek','Yalnız atom sayısı değiştirilerek katkısının ölçülmesi.'),
            ('04  Uzmanlar','Her kanal çıkarılarak sonuca katkısının ölçülmesi.'),
            ('05  Rapor','Sonuçların belirsizlikleriyle birlikte sunulması.')],y=190,h=140)
    r.caption('Yeni veri, ölçekleme ve uzman katkısı için çalışma planı.',348)
    r.note('Hacimde öncelik, güvenli yönlendirmeyi korurken düzeltme yapılabilen kristal sayısını artırmak.',423)
    r.end()

    r.start('Ek Dış Kaynak (AFLOW) Doğrulaması',
            'Bant aralığı MAE’si (eV). Donmuş V10 kuralı, önceden puanlanmış AFLOW uzman çıktılarında aynen yeniden uygulandı.')
    slices=aflow['slices']
    af_names=(('all','Tüm AFLOW'),('zero','Sıfır bant aralığı'),('positive','Pozitif bant aralığı'),
              ('formula_absent','MP eğitiminde formülü yok'),('formula_absent_positive','Formülü yok ve bant aralığı pozitif'))
    af_methods=('llmprop','hybrid','v10_router','aflow_selective_blend')
    r.table(('AFLOW alt kümesi','N','LLM-Prop','Sabit Hybrid','Donmuş V10','AFLOW seçicisi'),[
        (label,tr(slices[k]['n'],0),*(tr(slices[k]['mae'][m],4) for m in af_methods)) for k,label in af_names
    ],(287,53,120,130,130,156),y=151,height=40)
    r.caption('Aynı AFLOW kayıtlarında sabit Hybrid, donmuş V10 ve ayrı AFLOW seçicisi.',405)
    r.note('Bu V10 karşılaştırması sonradan hesaplanmıştır; yeni bir kör koşu değildir. 180 kaydın tamamı '
           'birlikte değerlendirildiğinde sabit Hybrid daha düşük MAE verdi. AFLOW seçicisi ayrı bir koşudur.',448)
    r.end()

    r.start('AFLOW: taban tahmini ve uzman dağılımı',
            'Büyük bant aralığı farkı, taban modelin pozitif aralıklarda çok düşük tahminler vermesiyle birlikte değerlendirilmelidir.')
    b=aflow['baseline']
    rt=aflow['routing']
    dominant=' · '.join(f'{label}: {tr(rt["dominant"][arm],0)}'
                        for arm,label in zip(ARM[:6],NAME[:6]) if rt['dominant'][arm])
    direct=aflow_registered['targets']['is_gap_direct']
    d0,d1=direct['llmprop']['roc_auc'],direct['router']['roc_auc']
    r.grid([
        ('Pozitif aralıklar',
         f'{tr(slices["positive"]["n"],0)} kristalin {tr(b["positive_below_point_two"],0)}’inde LLM-Prop 0,2 eV altında kaldı. '
         f'Gerçek ortalama {tr(b["positive_true_mean"])} eV, tahmin ortalaması {tr(b["positive_pred_mean"],3)} eV.',GRAY),
        ('Ölçek ve girdi',
         f'Kayıtlı ham çıktı × {tr(b["scale"],4)} dönüşümü doğrulandı. Sıfıra yığılma ham çıktıda da var; '
         'ön işleme ile veri kaynağı etkisi mevcut kayıtlarla ayrıştırılamıyor.',ORANGE),
        ('Donmuş V10 kararları',
         f'En yüksek ağırlıklı uzman: {dominant}. Structured ağırlığı sıfır; LLM-Prop’a geri dönüş '
         f'{tr(rt["llmprop_fallback"],0)} kayıtta gerçekleşti.',BLUE),
        ('Direct/Indirect',
         f'Açık tür etiketli {tr(direct["n"],0)} kristalde ROC-AUC {tr(d0,3)} → {tr(d1,3)}. '
         'Farkın güven aralığı sıfırı içerdi; üstünlük doğrulanmadı.',GREEN)
    ],y=139,h=133,gap=14)
    r.caption('AFLOW bant aralığı tabanının davranışı ve uzman kararlarının kapsamı.',437)
    r.note('V10, kosinüs benzerliği ve bileşim örtüşmesinden komşu güveni hesaplar. Komşu hedeflerinin yayılımı '
           'bu donmuş bant aralığı kuralının ayrı bir bileşeni değildir.',465)
    r.end()

    if r.pages!=PAGE_COUNT or r.figures!=FIGURE_COUNT:
        raise ValueError(f'Unexpected page/figure count: {r.pages}/{r.figures}')
    r.c.save()

def verify_pdf(path, preview=None):
    import pymupdf as fitz
    with fitz.open(path) as doc:
        if len(doc)!=PAGE_COUNT: raise ValueError('PDF page count differs.')
        for i,page in enumerate(doc,1):
            if tuple(page.rect)[2:] != (W,H):
                raise ValueError('Page is not the intended 16:9 size.')
            spans=[span for block in page.get_text('dict')['blocks'] if 'lines' in block
                   for line in block['lines'] for span in line['spans']]
            if not spans or any(s['color'] not in (0x111111,0x222222) or not page.rect.contains(fitz.Rect(s['bbox'])) for s in spans):
                raise ValueError(f'Invalid text color/bounds on page {i}.')
            if preview:
                page.get_pixmap(matrix=fitz.Matrix(.5,.5),alpha=False).save(preview / f'page-{i:02d}.png')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'output/pdf/Kristal_LLMProp_Router_Raporu.pdf')
    p.add_argument('--preview-dir',type=Path)
    args=p.parse_args()
    output=args.output.resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    if args.preview_dir: args.preview_dir.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.crystal-pdf-',dir=output.parent) as tmp:
        candidate=Path(tmp)/output.name
        render(candidate)
        verify_pdf(candidate,args.preview_dir)
        candidate.replace(output)
    print(f'PDF: {output}')

if __name__=='__main__': main()
