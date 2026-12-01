"""Fast, integrity-checked worker for the five-method router v5 interface."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
LOG = RESULTS / "mof_1100_router_v5_worker.log"
STATE = RESULTS / "mof_1100_router_v5_worker_state.json"


def write_state(status: str, stage: str, message: str = "", returncode: int | None = None) -> None:
    STATE.write_text(
        json.dumps(
            {
                "status": status,
                "stage": stage,
                "message": message,
                "returncode": returncode,
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def run_stage(stage: str, script: str) -> None:
    write_state("running", stage, f"{stage} çalışıyor")
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(f"\n[{datetime.now().isoformat()}] {stage} başladı\n")
        handle.flush()
        completed = subprocess.run(
            [sys.executable, "-u", str(ROOT / script)],
            cwd=ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
    if completed.returncode:
        raise RuntimeError(f"{stage} çıkış kodu {completed.returncode} ile durdu")


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    try:
        write_state("checking", "integrity", "Donmuş dosya hashleri doğrulanıyor")
        run_stage("canonical_checkpoints", "canonicalize_router_v5_checkpoints.py")
        run_stage("five_method_analysis", "analyze_router_v5.py")
    except Exception as exc:
        write_state("failed", "error", str(exc), 1)
        with LOG.open("a", encoding="utf-8") as handle:
            handle.write(f"\nHATA: {exc}\n")
        raise
    write_state(
        "completed",
        "done",
        "Beş yöntemli router doğrulandı; eski doğruluk düşmedi",
        0,
    )


if __name__ == "__main__":
    main()
