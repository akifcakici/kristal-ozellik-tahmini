from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import webbrowser

from textedge_router.hyde_predictor import trigger_ids


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DATA = ROOT / "data" / "textedge_protocols" / "leakage_clean"
HOST, PORT = "127.0.0.1", 8770


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl_count(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _totals() -> tuple[int, int]:
    policy = RESULTS / "hyde_trigger_policy.json"
    if not policy.is_file():
        return 0, 0
    validation = trigger_ids(
        RESULTS / "vector_knn_validation_full_k4.csv",
        RESULTS / "lexical_knn_validation_full.csv", policy,
    )
    test = trigger_ids(
        RESULTS / "vector_knn_test_full_k4.csv",
        RESULTS / "lexical_knn_test_full.csv", policy,
    )
    return len(validation), len(test)


HYDE_VALIDATION_TOTAL, HYDE_TEST_TOTAL = _totals()


def status() -> dict[str, object]:
    final_path = RESULTS / "five_expert_router_test.csv.manifest.json"
    policy_path = RESULTS / "five_expert_router_policy.json"
    policy = _json(policy_path) if policy_path.is_file() else None
    hyde_activated = False
    if policy:
        for route in policy.get("routes", {}).values():
            hyde_activated = hyde_activated or (
                bool(route.get("activated"))
                and "hyde" in route.get("available_error_models", [])
                and float(route.get("expert_llmprop_baseline_weights", {}).get("hyde", 1.0)) < 0.999999
            )
    ood = {}
    for strategy in ("composition_ood", "prototype_ood"):
        frozen_path = RESULTS / f"five_expert_router_{strategy}_test.json"
        calibrated_path = RESULTS / "ood_router" / strategy / "router_test.csv.manifest.json"
        ood[strategy] = {
            "frozen_original_policy": _json(frozen_path) if frozen_path.is_file() else None,
            "ood_validation_policy": _json(calibrated_path) if calibrated_path.is_file() else None,
        }
    research_path = RESULTS / "textedge_ood_research_summary.json"
    composition_hyde_path = RESULTS / "ood_router" / "composition_ood" / "hyde_test_conditional.jsonl"
    external_path = ROOT / "data" / "textedge_protocols" / "mp_current_external_strict_lockbox_500" / "manifest.json"
    return {
        "structured_validation": (RESULTS / "structured_validation_full.csv").is_file(),
        "structured_test": (RESULTS / "structured_test_full.csv").is_file(),
        "graph_validation": (RESULTS / "graph_knn_validation_full.csv").is_file(),
        "graph_test": (RESULTS / "graph_knn_test_full.csv").is_file(),
        "hyde_validation": [_jsonl_count(RESULTS / "hyde_validation_conditional.jsonl"), HYDE_VALIDATION_TOTAL],
        "hyde_test": [_jsonl_count(RESULTS / "hyde_test_conditional.jsonl"), HYDE_TEST_TOTAL],
        "hyde_activated": hyde_activated,
        "policy_frozen": policy_path.is_file(),
        "complete": final_path.is_file(),
        "result": _json(final_path) if final_path.is_file() else None,
        "ood": ood,
        "research": _json(research_path) if research_path.is_file() else None,
        "composition_hyde_rows": _jsonl_count(composition_hyde_path),
        "external_lockbox": _json(external_path) if external_path.is_file() else None,
    }


def _done(value: bool) -> str:
    return "Tamamlandı" if value else "Bekliyor / çalışıyor"


def page() -> str:
    if (ROOT / "data" / "SYNTHETIC_MANIFEST.json").exists():
        from textedge_router.dashboard import page as reconstructed_page
        return reconstructed_page(ROOT)
    state = status()
    validation_done, validation_total = state["hyde_validation"]
    test_done, test_total = state["hyde_test"]
    refresh = "" if state["complete"] else '<meta http-equiv="refresh" content="5">'
    final = ""
    if state["complete"]:
        cards = []
        for prop, values in state["result"]["properties"].items():
            metric = values["metric"]
            cards.append(
                f'<div class="metric"><h3>{prop}</h3><p>Güvenli taban: <b>{values["safe_baseline"]:.5f}</b></p>'
                f'<p>Beş uzmanlı router: <b>{values["five_expert_router"]:.5f}</b></p>'
                f'<small>{metric} · validation kararı: {"aktif" if values["activated_from_validation"] else "taban korundu"}</small></div>'
            )
        final = '<section><h2>Kapalı test sonucu</h2><div class="metrics">' + "".join(cards) + "</div></section>"
    ood_html = ""
    if state["ood"]:
        labels = {"composition_ood": "Yeni bileşimler", "prototype_ood": "Yeni prototip aileleri"}
        blocks = []
        for strategy, reports in state["ood"].items():
            report = reports.get("ood_validation_policy")
            if not report:
                continue
            prop = report["properties"]
            volume = prop["volume"]
            before = volume["safe_baseline"]
            after = volume["five_expert_router"]
            gain = 100.0 * (before - after) / before if before else 0.0
            ci = volume.get("bootstrap_improvement", {})
            significant = ci.get("ci95_low", 0.0) > 0.0
            policy_note = (
                "OOD validation kararıyla aktif"
                if volume.get("activated_from_validation")
                else "OOD validation fayda göstermedi; taban korundu"
            )
            blocks.append(
                f'<div class="metric"><h3>{labels[strategy]}</h3>'
                f'<p>Test kristali: <b>{volume["test_rows"]}</b></p>'
                f'<p>Volume MAE: <b>{before:.2f} → {after:.2f}</b></p>'
                f'<p>Hata azalması: <b>%{gain:.2f}</b></p>'
                f'<small>{policy_note} · {"istatistiksel olarak destekli" if significant else "anlamlı iyileşme yok"}</small></div>'
            )
        research_note = ""
        research = state.get("research")
        if research:
            comp = research["scenarios"]["composition_ood"]["properties"]["volume"]
            hyde = comp.get("selection_performance", {}).get("hyde")
            if hyde:
                research_note = (
                    '<p class="lead"><b>HyDE bulgusu:</b> Tek başına genel performansı zayıf; router yalnız '
                    f'<b>{hyde["rows"]}</b> uygun kristalde kullandı. Bu satırlarda ortalama mutlak hata '
                    f'{hyde["mean_baseline_loss"]:.2f}\'den {hyde["mean_router_loss"]:.2f}\'ye indi.</p>'
                )
        ood_html = (
            '<section><h2>Sızıntıya dayanıklı zor testler</h2>'
            '<p class="lead">Ana sonuçlar yalnız OOD validation kümesinde dondurulan kararlarla hesaplandı. '
            'Test etiketleri router seçimine verilmedi. Eski router\'\u0131n sonradan incelenen alt-grup sonucu ana sonuç olarak kullanılmadı.</p>'
            '<div class="metrics">' + "".join(blocks) + '</div>' + research_note + '</section>'
        )
    hyde_test_label = (
        f'<span>{test_done} / {test_total}</span><progress value="{test_done}" max="{max(1, test_total)}"></progress>'
        if state["hyde_activated"] else
        '<span class="ok">Validation fayda göstermedi; test çağrısı bilinçli olarak atlandı</span>'
    )
    external = state.get("external_lockbox")
    if external:
        external_html = (
            '<section><h2>Bağımsız dış test</h2>'
            f'<p class="ok"><b>Kilitlendi:</b> {external["selected_rows"]} yeni Materials Project kimliği · '
            f'veri tabanı sürümü {external.get("database_version") or "kayıtlı değil"}</p>'
            '<p class="lead">Router tahminleri kaydedilmeden mühürlü etiket dosyası açılmayacak.</p></section>'
        )
    else:
        external_html = (
            '<section><h2>Sıradaki deney: bağımsız dış test</h2>'
            '<p class="lead">Güncel Materials Project sürümünden TextEdge kimlikleri tamamen çıkarılacak. '
            'Kod ve sızıntı kuralları hazır; ilk veri indirmesi için Materials Project API anahtarı bekleniyor.</p></section>'
        )
    return f"""<!doctype html><html lang="tr"><head><meta charset="utf-8">{refresh}
<meta name="viewport" content="width=device-width,initial-scale=1"><title>TextEdge Beş Uzmanlı Router</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#f5f7f9;color:#182631;font:16px Segoe UI,Arial,sans-serif}}main{{width:min(1050px,calc(100% - 36px));margin:40px auto}}h1,h2,h3{{color:#111}}.lead{{color:#52636f;line-height:1.55;max-width:820px}}section{{background:white;border:1px solid #dce3e8;border-radius:14px;padding:24px;margin-top:22px}}.grid,.metrics{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}}.step,.metric{{border:1px solid #dce3e8;border-radius:11px;padding:17px}}.step b{{display:block;margin-bottom:7px}}.ok{{color:#08785f}}.wait{{color:#9b641c}}progress{{width:100%;height:13px;margin-top:10px}}.warning{{border-left:5px solid #cf7a28;background:#fff9ef}}small{{color:#647581}}@media(max-width:760px){{.grid,.metrics{{grid-template-columns:1fr}}}}</style></head><body><main>
<h1>TextEdge · Beş Uzmanlı Tahmin Router’ı</h1><p class="lead">Vector RAG, Hybrid RAG, HyDE RAG, Relation-Graph RAG ve Structured uzman aynı görülmemiş kristal tahmininde değerlendirilir. Seçim yalnız validation verisinde öğrenilir; test etiketleri karar mekanizmasına verilmez.</p>
<section class="warning"><h2>Veri kapsamı</h2><p>Makale altı hedef tanımlıyor; yayımlanan TextEdge CSV ve resmî checkpointler yalnız <b>band gap, volume ve direct/indirect gap</b> hedeflerini içeriyor. Eksik üç hedef sonuçlara uydurma veriyle eklenmedi.</p></section>
<section><h2>Deney ilerlemesi</h2><div class="grid">
<div class="step"><b>Structured · validation</b><span class="{'ok' if state['structured_validation'] else 'wait'}">{_done(state['structured_validation'])}</span></div>
<div class="step"><b>Structured · test</b><span class="{'ok' if state['structured_test'] else 'wait'}">{_done(state['structured_test'])}</span></div>
<div class="step"><b>Graph · validation</b><span class="{'ok' if state['graph_validation'] else 'wait'}">{_done(state['graph_validation'])}</span></div>
<div class="step"><b>Graph · test</b><span class="{'ok' if state['graph_test'] else 'wait'}">{_done(state['graph_test'])}</span></div>
<div class="step"><b>HyDE · validation</b><span>{validation_done} / {validation_total}</span><progress value="{validation_done}" max="{max(1, validation_total)}"></progress></div>
<div class="step"><b>HyDE · test</b>{hyde_test_label}</div>
</div></section>
<section class="warning"><h2>Eski %94,83 neden burada yok?</h2><p>O değer, cevapları veritabanında bulunan ayrı indexed-QA deneyine aitti. Makaledeki görülmemiş kristal özellik tahminiyle aynı metrik değildi. Bu panel yalnız gerçek prediction sonuçlarını gösterir.</p></section>
{final}{ood_html}{external_html}</main></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            payload, content_type = page().encode("utf-8"), "text/html; charset=utf-8"
        elif self.path == "/api/status":
            payload = json.dumps(status(), ensure_ascii=False, indent=2).encode("utf-8")
            content_type = "application/json; charset=utf-8"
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
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    webbrowser.open(f"http://{HOST}:{PORT}")
    print(f"Beş uzmanlı router paneli: http://{HOST}:{PORT}")
    print("Kapatmak için Ctrl+C")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
