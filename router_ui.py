"""Dependency-free local web interface for the MOF router benchmark."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
STATE = RESULTS / "mof_1100_router_v5_worker_state.json"
LOG = RESULTS / "mof_1100_router_v5_worker.log"
ANALYSIS = RESULTS / "mof_1100_router_v5_analysis.json"
CSV_RESULT = RESULTS / "mof_1100_router_v5_all_methods.csv"
RESEARCH = RESULTS / "mof_1100_router_v5_research_diagnostics.json"
PID_FILE = RESULTS / "mof_1100_router_v5_worker.pid"
HOST, PORT = "127.0.0.1", 8765
START_LOCK = threading.Lock()

FILES = {
    "vector": RESULTS / "mof_1100_router_v1_vector_context_qwen.jsonl",
    "hybrid": RESULTS / "mof_1100_router_v2_hybrid_context_qwen.jsonl",
    "hyde": RESULTS / "mof_1100_router_v4_hyde_v2_context_qwen.jsonl",
    "graph": RESULTS / "mof_1100_diversity_v1_1100_graphrag_context_qwen.jsonl",
    "structured": RESULTS / "mof_1100_diversity_v1_1100_structured_context_qwen.jsonl",
}


def row_count(path: Path) -> int:
    if not path.exists():
        return 0
    ids: set[str] = set()
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    ids.add(str(json.loads(line)["id"]))
                except (json.JSONDecodeError, KeyError):
                    continue
    except PermissionError:
        return 0
    return len(ids)


def worker_running() -> bool:
    if not PID_FILE.exists():
        return False
    try:
        pid = int(PID_FILE.read_text().strip())
    except ValueError:
        return False
    if os.name == "nt":
        check = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        return check.returncode == 0 and f'"{pid}"' in check.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def status_payload() -> dict:
    state = {"status": "idle", "stage": "waiting", "message": "Başlatılmayı bekliyor"}
    if STATE.exists():
        try:
            state.update(json.loads(STATE.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            pass
    counts = {name: row_count(path) for name, path in FILES.items()}
    if state.get("status") in {"running", "checking"} and not worker_running():
        state.update(status="interrupted", message="İşçi çalışmıyor; Devam Et düğmesiyle checkpointten sürdürebilirsiniz")
    summary = None
    if ANALYSIS.exists():
        try:
            payload = json.loads(ANALYSIS.read_text(encoding="utf-8"))
            summary = {
                "overall": payload.get("overall"),
                "by_split": payload.get("by_split"),
                "by_intent": payload.get("by_intent"),
                "checkpoint_audits": payload.get("checkpoint_audits"),
            }
        except json.JSONDecodeError:
            pass
    research = None
    if RESEARCH.exists():
        try:
            research = json.loads(RESEARCH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    tail = ""
    if LOG.exists():
        try:
            tail = "".join(LOG.read_text(encoding="utf-8", errors="replace").splitlines(True)[-18:])
        except PermissionError:
            pass
    return {**state, "running": worker_running(), "counts": counts, "total": 1100,
            "summary": summary, "research": research, "log_tail": tail, "csv_ready": CSV_RESULT.exists()}


def start_worker() -> tuple[bool, str]:
    # The HTTP server is threaded. Two near-simultaneous button requests used
    # to pass worker_running() before either had written the PID file.
    with START_LOCK:
        if worker_running():
            return False, "Benchmark zaten çalışıyor."
        RESULTS.mkdir(exist_ok=True)
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        process = subprocess.Popen(
            [sys.executable, str(ROOT / "router_worker.py")], cwd=ROOT,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        PID_FILE.write_text(str(process.pid), encoding="ascii")
        STATE.write_text(json.dumps({"status": "checking", "stage": "preflight",
                                     "message": "Benchmark başlatılıyor"}, ensure_ascii=False), encoding="utf-8")
        return True, "Bütünlük kontrolü ve beş yöntemli analiz başlatıldı."


HTML = r'''<!doctype html><html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MOF RAG Router Benchmark v5</title><style>
:root{--bg:#f4f7f8;--card:#fff;--ink:#18333c;--muted:#60777f;--line:#dbe5e8;--blue:#1b7188;--green:#23836f;--orange:#d07a35;--red:#bc4a4a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 Segoe UI,Arial,sans-serif}.wrap{max-width:1120px;margin:36px auto;padding:0 18px}
header{display:flex;justify-content:space-between;gap:20px;align-items:center;margin-bottom:24px}h1{margin:0;font-size:28px}h2{font-size:18px;margin:0 0 12px}.muted{color:var(--muted)}
button,a.button{border:0;border-radius:8px;padding:11px 17px;background:var(--blue);color:white;font-weight:650;cursor:pointer;text-decoration:none;display:inline-block}button:disabled{opacity:.45;cursor:not-allowed}
.status{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px;margin-bottom:18px;display:flex;justify-content:space-between;align-items:center;gap:16px}.badge{padding:5px 10px;border-radius:20px;background:#e3f1f4;font-weight:650}
.grid{display:grid;grid-template-columns:repeat(5,1fr);gap:14px}.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:17px}.number{font-size:27px;font-weight:750}.bar{height:9px;background:#e7eef0;border-radius:9px;overflow:hidden;margin:10px 0 5px}.fill{height:100%;background:linear-gradient(90deg,var(--blue),var(--green));transition:width .5s}
.panel{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px;margin-top:18px}pre{background:#17282e;color:#dcebee;padding:14px;border-radius:8px;max-height:250px;overflow:auto;white-space:pre-wrap;font:12px/1.45 Consolas,monospace}
table{width:100%;border-collapse:collapse}th,td{text-align:left;border-bottom:1px solid var(--line);padding:9px}th{color:var(--muted)}.error{color:var(--red)}.ok{color:var(--green)}
@media(max-width:800px){.grid{grid-template-columns:1fr 1fr}header,.status{align-items:flex-start;flex-direction:column}}@media(max-width:480px){.grid{grid-template-columns:1fr}}
</style></head><body><div class="wrap"><header><div><h1>MOF RAG Router Benchmark v5</h1><div class="muted">1100 soru · Vector · Hybrid · HyDE · GraphRAG · Structured · güvenli beş yöntemli router</div></div><button id="start" onclick="startRun()">Bütünlük Kontrolünü ve Analizi Çalıştır</button></header>
<section class="status"><div><b id="message">Durum yükleniyor…</b><div class="muted" id="updated"></div><div class="muted">Donmuş gerçek sonuçlar doğrulanır; yöntemler yeniden saatlerce çalıştırılmaz.</div></div><span class="badge" id="stage">—</span></section>
<section class="grid" id="cards"></section><section class="panel" id="result" hidden><h2>Sonuç özeti</h2><div id="summary"></div><p><a class="button" href="/download/csv">Tek tabloyu indir (CSV)</a></p></section>
<section class="panel" id="research" hidden><h2>Araştırma bulguları</h2><div id="researchBody"></div></section>
<section class="panel"><h2>Teknik günlük</h2><div class="muted">Yalnızca son satırlar gösterilir; AWS/botocore uyarıları benchmark hatası değildir.</div><pre id="log">Henüz günlük yok.</pre></section></div>
<script>
const labels={vector:'Vector RAG (v1)',hybrid:'Hybrid RAG (v2)',hyde:'HyDE RAG (v2)',graph:'GraphRAG',graphrag:'GraphRAG',structured:'Structured',vector_context_qwen:'Vector RAG (v1)',hybrid_context_qwen:'Hybrid RAG (v2)',hyde_v2_context_qwen:'HyDE RAG (v2)',graphrag_context_qwen:'GraphRAG',structured_context_qwen:'Structured'};
const cardKeys=['vector','hybrid','hyde','graph','structured'];
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function pct(n,t){return Math.round(1000*n/t)/10}function accuracy(v){return v==null?'—':(100*v).toFixed(1)+'%'}
async function refresh(){try{const s=await fetch('/api/status').then(r=>r.json());
 document.getElementById('message').textContent=s.message||s.status;document.getElementById('message').className=s.status==='failed'?'error':s.status==='completed'?'ok':'';
 document.getElementById('stage').textContent=s.stage;document.getElementById('updated').textContent=s.updated_at?'Son güncelleme: '+s.updated_at:'';document.getElementById('start').disabled=s.running;
 document.getElementById('cards').innerHTML=cardKeys.map(k=>{const l=labels[k],n=s.counts[k]||0,p=pct(n,s.total);return `<article class="card"><div class="muted">${l}</div><div class="number">${n} / ${s.total}</div><div class="bar"><div class="fill" style="width:${p}%"></div></div><div class="muted">%${p} tamamlandı</div></article>`}).join('');
 document.getElementById('log').textContent=s.log_tail||'Henüz günlük yok.';
 if(s.summary){const o=s.summary.overall,choices=o.router_choices||{};document.getElementById('result').hidden=false;document.getElementById('summary').innerHTML=`<table><tr><th>Sistem</th><th>Accuracy</th><th>Router seçimi</th></tr>${Object.entries(o.systems).map(([k,v])=>`<tr><td>${labels[k]||k}</td><td>${accuracy(v.accuracy)}</td><td>${choices[k]||0}</td></tr>`).join('')}<tr><td>Eski güvenli router</td><td>${accuracy(o.baseline_v4_policy.accuracy)}</td><td>Graph/Structured</td></tr><tr><td><b>Beş yöntemli Router v5</b></td><td><b>${accuracy(o.router_v5.accuracy)}</b></td><td>${o.non_regression?'Doğruluk korundu':'DİKKAT'}</td></tr><tr><td>Oracle üst sınırı</td><td>${accuracy(o.oracle.accuracy)}</td><td>—</td></tr></table>`}
 if(s.research){const a=s.research.router_ablations.test,e=s.research.graphrag_error_atlas,v=s.research.v1_v2_comparison;document.getElementById('research').hidden=false;document.getElementById('researchBody').innerHTML=`<p><b>GraphRAG hata atlası:</b> ${e.total_failures} hata sınıflandırıldı.</p><table><tr><th>Test ablation</th><th>Accuracy</th></tr><tr><td>Yalnız GraphRAG</td><td>${accuracy(a.graph_only.accuracy)}</td></tr><tr><td>Intent: aggregation → Structured</td><td>${accuracy(a.intent_aggregation_router.accuracy)}</td></tr><tr><td>Eksik Graph cevabında fallback</td><td>${accuracy(a.graph_completeness_fallback.accuracy)}</td></tr><tr><td><b>Güvenli Graph-first router</b></td><td><b>${accuracy(a.safe_graph_first_router.accuracy)}</b></td></tr><tr><td>Oracle üst sınırı</td><td>${accuracy(a.oracle_upper_bound.accuracy)}</td></tr></table><p><b>Hybrid v1-v2:</b> ${v.status==='completed' ? accuracy(v.hybrid_v1.accuracy)+' → '+accuracy(v.hybrid_v2.accuracy)+' · '+v.improved_questions+' iyileşen, '+v.regressed_questions+' gerileyen soru' : v.completed+'/'+v.total+' v2 sorusu tamamlandı'}</p>`}
 }catch(e){document.getElementById('message').textContent='Arayüz bağlantı hatası: '+e.message}setTimeout(refresh,2000)}
async function startRun(){const b=document.getElementById('start');b.disabled=true;const r=await fetch('/api/start',{method:'POST'}).then(r=>r.json());document.getElementById('message').textContent=r.message;setTimeout(refresh,800)}refresh();
</script></body></html>'''


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, body: bytes, content_type: str, status: int = 200, disposition: str | None = None) -> None:
        self.send_response(status); self.send_header("Content-Type", content_type); self.send_header("Content-Length", str(len(body)))
        if disposition: self.send_header("Content-Disposition", disposition)
        self.end_headers(); self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/": self.send_bytes(HTML.encode(), "text/html; charset=utf-8")
        elif path == "/api/status": self.send_bytes(json.dumps(status_payload(), ensure_ascii=False).encode(), "application/json; charset=utf-8")
        elif path == "/download/csv" and CSV_RESULT.exists(): self.send_bytes(CSV_RESULT.read_bytes(), "text/csv; charset=utf-8", disposition='attachment; filename="mof_1100_all_methods.csv"')
        else: self.send_bytes(b"Not found", "text/plain", 404)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/start": self.send_bytes(b"Not found", "text/plain", 404); return
        ok, message = start_worker(); self.send_bytes(json.dumps({"ok": ok, "message": message}, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def log_message(self, *_: object) -> None: pass


if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    threading.Timer(1.0, lambda: webbrowser.open(f"http://{HOST}:{PORT}")).start()
    print(f"MOF benchmark paneli: http://{HOST}:{PORT}")
    print("Paneli kapatmak için bu pencerede Ctrl+C kullanın.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nPanel kapatıldı.")
    finally:
        server.server_close()
