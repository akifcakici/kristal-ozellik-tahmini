"""Local read-only panel; provenance is visible before every synthetic metric."""
import html
import json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import webbrowser
from .common import ROOT,read_json


def page(root=ROOT):
    root=Path(root)
    if (root/'results/real_research/semantic_v2/test_evaluation.json').exists():
        return semantic_page(root)
    if (root/'results/real_research/textedge_public/evaluation.json').exists():
        return real_page(root)
    summary=root/'results/demo/summary.json'
    style='body{font:17px Segoe UI,Arial;margin:40px auto;max-width:1000px;padding:0 24px;color:#17212b;background:#f4f7fa}h1,h2{color:#111}.notice{background:#fff1d9;border-left:6px solid #ba7100;padding:18px}section{background:white;padding:24px;margin-top:24px;border-radius:12px}table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:12px;border-bottom:1px solid #ddd}.ok{color:#096b47}pre{white-space:pre-wrap}'
    head=f'<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Kristal Router · Yerel Örnek</title><style>{style}</style><h1>Kristal tahmin routerı</h1><div class="notice"><b>SENTETİK ÖRNEK ÇALIŞMA</b><p>Veriler ve LLM-Prop/HyDE çıktıları simülasyondur. Bu panel eski deneyleri veya bilimsel başarıyı göstermiyor.</p></div>'
    if not summary.exists():return head+'<section><h2>Henüz çalıştırılmadı</h2><p>Yerel örnek deney hazırlandığında sonuçlar burada görünür.</p></section></html>'
    report=read_json(summary);policy=read_json(root/'results/demo/router_policy.json');cards=''
    def fmt(value):return 'ölçülemedi' if value is None else f'{value:.5f}'
    for prop,values in report['evaluation']['properties'].items():
        method=policy['routes'][prop]['selected']
        cards+=f'<tr><td>{html.escape(prop)}</td><td>{html.escape(values.get("metric","—"))}</td><td>{fmt(values["safe_baseline"])}</td><td>{fmt(values["five_expert_router"])}</td><td>{html.escape(method)}</td></tr>'
    return head+f'<section><h2>Çalışan hat</h2><p>50 eğitim, 10 validation, 10 test kaydı. Uzmanlar yalnız eğitim kayıtlarını kullanır. Yönlendirme politikası test tahminlerinden önce dondurulur.</p><p>TF-IDF Vector · lexical · Hybrid RRF · element ilişki grafı · Structured ExtraTrees · koşullu HyDE simülasyonu · LLM-Prop simülasyonu</p></section><section><h2>Örnek test metrikleri</h2><table><tr><th>Özellik</th><th>Metrik</th><th>Temel model</th><th>Router</th><th>Seçim</th></tr>{cards}</table><p>Küçük sentetik veri yalnız yazılımın çalışmasını doğrular.</p></section><section><h2>Veri ayrımı denetimi</h2><pre>{html.escape(json.dumps(report["audit"],indent=2,ensure_ascii=False))}</pre></section></html>'


def semantic_page(root):
    directory=Path(root)/'results/real_research/semantic_v2'
    policy=read_json(directory/'router_policy_frozen.json');sections=''
    for split,title in [('test','Önceden görülen 300 örnek: karşılaştırma'),('confirmation','Yeni bağımsız 300 örnek'),('composition_ood','Eğitimde görülmeyen bileşimler: 300 örnek')]:
        path=directory/f'{split}_evaluation.json'
        if not path.exists():continue
        report=read_json(path);rows=''
        for prop,values in report['properties'].items():
            ci=values['improvement_ci95'];interval='—' if ci is None else f'[{ci[0]:.5f}, {ci[1]:.5f}]'
            rows+=f'<tr><td>{html.escape(prop)}</td><td>{values["safe_baseline"]:.5f}</td><td>{values["router"]:.5f}</td><td>{interval}</td></tr>'
        gain=report['properties']['volume']['gain_percent']
        sections+=f'<section><h2>{title}</h2><table><tr><th>Hedef</th><th>LLM-Prop</th><th>Router</th><th>İyileşme %95 aralığı</th></tr>{rows}</table><p>Hacim hata azalması: <b>%{gain:.2f}</b>. Tarihsel hedef: %6,87.</p></section>'
    expert=html.escape(policy['rule']['expert'])
    return f'''<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Semantik Router Deneyi</title><style>body{{font:17px Segoe UI,Arial;max-width:1100px;margin:40px auto;padding:24px;background:#f5f7fa;color:#17212b}}section{{background:white;border-radius:12px;margin-top:20px;padding:24px}}table{{border-collapse:collapse;width:100%}}td,th{{padding:12px;text-align:left;border-bottom:1px solid #ddd}}.note{{border-left:5px solid #b67717}}</style>
<h1>Gerçek semantik vektörlerle kristal router</h1><p>MiniLM-L6 · Tam metin parçalama · Resmî LLM-Prop · Gerçek Qwen HyDE</p>
<section class="note"><h2>Deney kapsamı</h2><p>125.098 eğitim kristali; 600 ayarlama ve 300 ayrı validation kontrolü. Hiperparametreler test sonuçlarından önce sabitlendi. Önceden görülen test, yeni bağımsız test ve görülmeyen bileşimler ayrı gösterilir. Bunlar tarihsel MP 300 örnekleminin aynısı değildir.</p><p>Seçilen hacim adayı: {expert}. Validation kontrolünde etkinleştirildi: {policy['active']}. Diğer iki hedefin önceki kuralları korundu.</p></section>{sections}</html>'''


def real_page(root):
    directory=Path(root)/'results/real_research/textedge_public'
    report=read_json(directory/'evaluation.json');policy=read_json(directory/'router_policy_frozen.json')
    protocol=read_json(directory/'protocol.json');rows=''
    for prop,values in report['properties'].items():
        rule=policy['routes'][prop]['rule']
        rows+=f'<tr><td>{html.escape(prop)}</td><td>{values["metric"]}</td><td>{values["safe_baseline"]:.5f}</td><td>{values["five_expert_router"]:.5f}</td><td>{values["routed_rows"]}</td><td>{html.escape(rule["method"])}</td></tr>'
    comparison=report['historical_report_comparison']
    return f'''<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Gerçek Veri · Kristal Router</title><style>body{{font:17px Segoe UI,Arial;background:#f5f7fa;color:#19252e;max-width:1100px;margin:40px auto;padding:20px}}h1,h2{{color:#111}}section{{background:white;padding:24px;margin-top:20px;border-radius:12px}}table{{width:100%;border-collapse:collapse}}th,td{{text-align:left;padding:12px;border-bottom:1px solid #dce2e7}}.note{{border-left:5px solid #d58a23}}.badge{{color:#146c50;font-weight:bold}}</style>
<h1>Gerçek veriyle kristal tahmin routerı</h1><p class="badge">Resmî TextEdge verisi · Gerçek LLM-Prop checkpointleri · Yerel Qwen3:4b</p>
<section class="note"><h2>Bu deneyin kapsamı</h2><p>125.098 eğitim, {protocol['validation_rows']} validation ve {protocol['test_rows']} bağımsız test kristali. Bu koşu kamuya açık TextEdge üzerinde yapılmıştır. Tarihsel raporun Materials Project dış testindeki aynı 300 kristali ve kayıp politikasını yeniden ürettiğini iddia etmez.</p><p>Vektörler CPU üzerinde TF-IDF/SVD ile öğrenildi. Test etiketleri politika ve tahminler sabitlendikten sonra değerlendirildi.</p></section>
<section><h2>Ölçülen sonuçlar</h2><table><tr><th>Özellik</th><th>Ölçüt</th><th>LLM-Prop</th><th>Router</th><th>Yönlendirilen</th><th>Uzman</th></tr>{rows}</table></section>
<section><h2>Hacimde raporla karşılaştırma</h2><p>Yeni deneyde hata azalması: <b>%{comparison['current_volume_gain_percent']:.2f}</b>. Tarihsel raporda: <b>%6,87</b>.</p><p>Fark: {comparison['difference_percentage_points']:.2f} yüzde puanı. Örneklem, embedding ve politika farklı olduğu için bu iki oran doğrudan tekrar üretim eşdeğeri değildir.</p></section>
<section><h2>Yazılım ve kaynak denetimi</h2><p>Gerçek MOF grafı 20.523 MOF ve 108.151 ilişki içerir; 51.158 MOF/ad vektörü oluşturuldu. Test sonuçlarının ayrıntısı proje içindeki results/real_research/all-tests.xml dosyasındadır.</p></section></html>'''


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path!='/':self.send_error(404);return
        payload=page().encode('utf-8');self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8')
        self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8770);p.add_argument('--no-browser',action='store_true');a=p.parse_args()
    server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler)
    if not a.no_browser:webbrowser.open(f'http://127.0.0.1:{a.port}')
    print(f'Kristal router paneli: http://127.0.0.1:{a.port}',flush=True)
    server.serve_forever()


if __name__=='__main__':main()
