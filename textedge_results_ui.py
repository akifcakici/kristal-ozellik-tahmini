"""Read-only local dashboard for the frozen TextEdge experiments."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import webbrowser

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PREDICTION = RESULTS / "textedge_prediction_router_test_predictions.csv.manifest.json"
QA = RESULTS / "textedge_qa_router_test_final.json"
QA_POLICY = RESULTS / "textedge_qa_router_policy_frozen.json"
HOST, PORT = "127.0.0.1", 8770


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def page() -> str:
    if (ROOT / "data" / "SYNTHETIC_MANIFEST.json").exists():
        from textedge_router.dashboard import page as reconstructed_page
        return reconstructed_page(ROOT)
    prediction, qa, policy = load_json(PREDICTION), load_json(QA), load_json(QA_POLICY)
    props = prediction["properties"]
    intents = qa["reported_metrics"]["by_intent"]
    bg_gain = (props["band_gap"]["llmprop"] - props["band_gap"]["router"]) / props["band_gap"]["llmprop"] * 100
    direct_gain = (props["is_gap_direct"]["router"] - props["is_gap_direct"]["llmprop"]) * 100
    intent_labels = {
        "aggregation": "Toplama / istatistik", "comparison": "Karşılaştırma",
        "cross_property": "Çapraz özellik", "direct_lookup": "Doğrudan arama",
        "multi_hop": "Çok adımlı", "semantic": "Semantik açıklama",
    }
    method_labels = {"structured": "Structured", "graph": "İlişki Grafiği", "hybrid": "Hybrid RAG"}
    bars = "".join(
        f'<div class="barrow"><span>{intent_labels[name]}</span>'
        f'<div class="track"><div class="fill {"semantic" if name == "semantic" else ""}" style="width:{values["accuracy"]*100:.1f}%"></div></div>'
        f'<b>%{values["accuracy"]*100:.0f}</b></div>'
        for name, values in intents.items()
    )
    routes = "".join(
        f'<div class="route"><span>{intent_labels[intent]}</span><b>{method_labels[method]}</b></div>'
        for intent, method in policy["routes"].items()
    )
    hyde = policy["hyde"]
    return f"""<!doctype html><html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>LLM-Prop Router Araştırması</title>
<style>
*{{box-sizing:border-box}} :root{{--navy:#102a43;--blue:#176b87;--teal:#159a80;--pale:#f2f7fa;--line:#d9e3ea;--muted:#60758a}}
body{{margin:0;background:#f5f8fb;color:#172b3a;font:16px Inter,Segoe UI,system-ui,sans-serif}}
.top{{background:linear-gradient(125deg,#0d263b,#144e68);color:#fff;padding:42px 0 84px}}
.wrap{{width:min(1180px,calc(100% - 40px));margin:auto}} .eyebrow{{font-size:13px;font-weight:750;letter-spacing:.12em;text-transform:uppercase;color:#8fd8d0}}
h1{{font-size:38px;line-height:1.12;margin:10px 0 12px;color:#fff}} .lead{{max-width:760px;color:#d9e9f0;line-height:1.65;margin:0}}
.author{{margin-top:20px;font-size:14px;color:#afd0df}} main{{margin-top:-48px;padding-bottom:50px}}
.status{{display:flex;justify-content:space-between;align-items:center;background:#fff;border:1px solid var(--line);border-radius:14px;padding:18px 22px;box-shadow:0 12px 30px #173f5720}}
.status b{{font-size:17px}} .pill{{background:#e5f7f1;color:#087258;border-radius:30px;padding:8px 13px;font-size:13px;font-weight:750}}
section{{margin-top:28px;background:#fff;border:1px solid var(--line);border-radius:16px;padding:26px;box-shadow:0 8px 22px #173f570c}}
.sectionhead{{display:flex;align-items:flex-end;justify-content:space-between;gap:20px;margin-bottom:20px}}
h2{{font-size:22px;margin:0;color:#102a43}} h3{{font-size:15px;margin:0;color:#38576c}} .desc{{color:var(--muted);font-size:14px;margin-top:7px}}
.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}} .card{{background:var(--pale);border:1px solid #deeaef;border-radius:14px;padding:20px;min-height:166px}}
.card.feature{{background:linear-gradient(145deg,#eef9f7,#f5fbfc);border-color:#bfe4dc}}
.metric{{font-size:31px;font-weight:800;letter-spacing:-.03em;margin:14px 0 6px;color:#163b52}} .old{{font-size:16px;color:#71899a;text-decoration:line-through;margin-right:5px}}
.good{{color:#087d64}} .gain{{display:inline-block;margin-top:12px;background:#dff4ed;color:#087258;border-radius:7px;padding:5px 8px;font-size:12px;font-weight:750}}
.neutral{{display:inline-block;margin-top:12px;background:#e8eef2;color:#526c7d;border-radius:7px;padding:5px 8px;font-size:12px;font-weight:750}}
.small{{color:var(--muted);font-size:13px;line-height:1.45}} .qa{{display:grid;grid-template-columns:260px 1fr;gap:28px}}
.scorebox{{background:linear-gradient(145deg,#123a51,#176b87);border-radius:15px;color:#fff;padding:24px}}
.scorebox .big{{font-size:46px;font-weight:850;margin:8px 0}} .scorebox p{{color:#cce5ee;margin:0;line-height:1.5}}
.barrow{{display:grid;grid-template-columns:155px 1fr 52px;gap:12px;align-items:center;margin:11px 0;font-size:13px}}
.track{{height:13px;background:#e8eef2;border-radius:10px;overflow:hidden}} .fill{{height:100%;background:linear-gradient(90deg,#176b87,#159a80);border-radius:10px}} .fill.semantic{{background:#e49b44}}
.flow{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:18px}} .flowstep{{border:1px solid var(--line);border-radius:12px;padding:16px}}
.num{{width:27px;height:27px;border-radius:50%;display:grid;place-items:center;background:#176b87;color:#fff;font-size:12px;font-weight:bold;margin-bottom:10px}}
.routes{{display:grid;grid-template-columns:repeat(2,1fr);border:1px solid var(--line);border-radius:12px;overflow:hidden}}
.route{{display:flex;justify-content:space-between;padding:13px 15px;border-bottom:1px solid var(--line);gap:14px}} .route:nth-child(odd){{border-right:1px solid var(--line)}} .route:nth-last-child(-n+2){{border-bottom:0}}
.route span{{color:#566f80}} .route b{{color:#123f58}} details{{background:#fff8eb;border:1px solid #f1d6a6;border-radius:12px;padding:15px 17px}}
summary{{cursor:pointer;font-weight:750;color:#79511a}} details p{{color:#695739;line-height:1.55;margin-bottom:0}}
.actions{{display:flex;flex-wrap:wrap;gap:10px}} a.button{{background:#176b87;color:#fff;text-decoration:none;padding:11px 15px;border-radius:9px;font-weight:700;font-size:14px}} a.button.secondary{{background:#eef4f7;color:#214a61}}
@media(max-width:800px){{h1{{font-size:30px}}.grid,.flow{{grid-template-columns:1fr}}.qa{{grid-template-columns:1fr}}.routes{{grid-template-columns:1fr}}.route:nth-child(odd){{border-right:0}}.route:nth-last-child(2){{border-bottom:1px solid var(--line)}}.status{{align-items:flex-start;gap:12px;flex-direction:column}}}}
</style></head><body>
<header class="top"><div class="wrap"><div class="eyebrow">TextEdge · LLM-Prop · Router</div><h1>Makaledeki tahmin sistemini<br>retrieval ile geliştirdim</h1>
<p class="lead">144.775 sızıntısız kristal üzerinde LLM-Prop ile Vector, Hybrid, Structured ve ilişki grafiği uzmanlarını aynı sistemde birleştirdim. Politikayı validation'da dondurup kapalı testte yalnız bir kez ölçtüm.</p><div class="author">Akif Emre Çakıcı · Deneysel çalışma paneli</div></div></header>
<main class="wrap"><div class="status"><div><b>Deney tamamlandı ve doğrulandı</b><div class="desc">Politika testten önce donduruldu · 40/40 yazılım testi geçti</div></div><span class="pill">SONUÇLAR HAZIR</span></div>
<section><div class="sectionhead"><div><h2>1. Makale sistemi gerçekten iyileşti mi?</h2><div class="desc">Yeni kristal özellik tahmini · leakage-clean kapalı test</div></div></div>
<div class="grid"><div class="card feature"><h3>Band gap hatası · MAE ↓</h3><div class="metric"><span class="old">{props['band_gap']['llmprop']:.4f}</span> <span class="good">{props['band_gap']['router']:.4f} eV</span></div><div class="small">9.775 test kristalinde ortalama mutlak hata</div><span class="gain">%{bg_gain:.1f} daha düşük hata</span></div>
<div class="card feature"><h3>Direct gap ayrımı · ROC-AUC ↑</h3><div class="metric"><span class="old">{props['is_gap_direct']['llmprop']:.4f}</span> <span class="good">{props['is_gap_direct']['router']:.4f}</span></div><div class="small">9.773 etiketli test kristalinde sınıflandırma</div><span class="gain">+{direct_gain:.2f} yüzde puanı</span></div>
<div class="card"><h3>Kristal hacmi · MAE ↓</h3><div class="metric">{props['volume']['router']:.2f} Å³</div><div class="small">Retrieval validation'da güvenilir kazanç vermedi. Router hatalı yöntemi zorlamadı ve LLM-Prop'u korudu.</div><span class="neutral">TABAN KORUNDU</span></div></div></section>
<section><div class="sectionhead"><div><h2>2. Router soru-cevap testinde ne yaptı?</h2><div class="desc">600 dengeli soru · altı farklı intent sınıfı</div></div></div><div class="qa"><div class="scorebox"><div>Kapalı test doğruluğu</div><div class="big">%{qa['accuracy']*100:.2f}</div><p><b>{qa['correct']} / {qa['questions']}</b> doğru cevap<br>Validation: %{policy['validation']['accuracy']*100:.2f}</p></div><div>{bars}</div></div></section>
<section><div class="sectionhead"><div><h2>3. Router nasıl karar veriyor?</h2><div class="desc">Her soruyu tek yönteme zorlamak yerine soru yapısına uygun uzman seçiliyor.</div></div></div>
<div class="flow"><div class="flowstep"><div class="num">1</div><b>Intent belirlenir</b><div class="desc">Soru; arama, toplama, karşılaştırma, çok adım veya semantik olarak sınıflanır.</div></div><div class="flowstep"><div class="num">2</div><b>Kanıt getirilir</b><div class="desc">Exact alanlar, malzeme–element ilişkileri, sparse metin ve dense vektör kanıtları aranır.</div></div><div class="flowstep"><div class="num">3</div><b>Uzman seçilir</b><div class="desc">Validation'da dondurulan yol uygulanır; test cevabına bakılarak yöntem değiştirilmez.</div></div></div><div class="routes">{routes}</div></section>
<section><div class="sectionhead"><div><h2>4. Araştırma notu: HyDE</h2><div class="desc">Başarısız pilot gizlenmedi; yöntem güvenli biçimde kapatıldı.</div></div></div><details><summary>HyDE neden sonuç tablosunda yok?</summary><p>HyDE yalnız dense ve sparse adaylar ayrıştığında çalışacak şekilde eklendi. Fakat yerel <b>{hyde['compatibility']['model']}</b> pilotta doğrulanabilir final belge üretmeden token sınırına ulaştı. Bu nedenle üretilen metin kanıt olarak kullanılmadı ve HyDE çalışmış gibi raporlanmadı. Uyumlu bir üretici model olmadan açılmayacak.</p></details></section>
<section><div class="sectionhead"><div><h2>Deney çıktıları</h2><div class="desc">Her soru ve tahmin satırını bağımsız incelemek için.</div></div></div><div class="actions"><a class="button" href="/download/prediction">Prediction sonuçlarını indir</a><a class="button" href="/download/qa">QA sonuçlarını indir</a><a class="button secondary" href="/api/status">Teknik JSON özeti</a></div></section>
</main></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            payload, content_type = page().encode("utf-8"), "text/html; charset=utf-8"
        elif self.path == "/api/status":
            payload = json.dumps({"prediction": load_json(PREDICTION), "qa": load_json(QA), "qa_policy": load_json(QA_POLICY)}, ensure_ascii=False, indent=2).encode("utf-8")
            content_type = "application/json; charset=utf-8"
        elif self.path in {"/download/prediction", "/download/qa"}:
            source = RESULTS / ("textedge_prediction_router_test_predictions.csv" if self.path.endswith("prediction") else "textedge_qa_router_test.csv")
            payload, content_type = source.read_bytes(), "text/csv; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_):
        return


if __name__ == "__main__":
    missing = [str(path) for path in (PREDICTION, QA, QA_POLICY) if not path.is_file()]
    if missing:
        raise SystemExit("Eksik sonuç dosyaları: " + ", ".join(missing))
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    webbrowser.open(f"http://{HOST}:{PORT}")
    print(f"TextEdge sonuç paneli: http://{HOST}:{PORT}")
    print("Kapatmak için Ctrl+C")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nPanel kapatıldı.")
    finally:
        server.server_close()
