from __future__ import annotations

import json
from pathlib import Path

from textedge_router.protocol import freeze_research_lockbox


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def main() -> None:
    artifact = freeze_research_lockbox(
        RESULTS / "textedge_research_lockbox_protocol_v3.json",
        {
            "random_split_router": RESULTS / "five_expert_router_test.csv.manifest.json",
            "composition_ood_router": RESULTS / "ood_router" / "composition_ood" / "router_test.csv.manifest.json",
            "prototype_ood_router": RESULTS / "ood_router" / "prototype_ood" / "router_test.csv.manifest.json",
            "ood_research_analysis": RESULTS / "textedge_ood_research_summary.json",
        },
    )
    print(json.dumps(artifact, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
