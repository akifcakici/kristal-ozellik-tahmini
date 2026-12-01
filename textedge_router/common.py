from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

PROPERTIES = ("band_gap", "volume", "is_gap_direct")
TARGETS = (*PROPERTIES, "formation_energy_per_atom", "energy_per_atom", "energy_above_hull")
ROOT = Path(__file__).resolve().parent.parent


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
                               default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding="utf-8")
    return value


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_rows(path):
    df = pd.read_csv(path, keep_default_na=False)
    if "material_id" not in df:
        raise ValueError(f"material_id missing: {path}")
    if df.material_id.eq("").any() or df.material_id.duplicated().any():
        raise ValueError(f"Empty or duplicate material_id: {path}")
    if "description" not in df:
        df["description"] = df.get("cif_structure", df.get("structure", ""))
    if "formula" not in df:
        df["formula"] = df.get("formula_pretty", "")
    return df


def write_csv(df, path, **metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    if 'synthetic' not in metadata:
        metadata['synthetic'] = bool('synthetic' in df and df.synthetic.astype(str).str.lower().eq('true').any())
    write_json(str(path) + ".manifest.json", {
        "schema_version": "reconstructed-1", "rows": len(df),
        "sha256": sha256(path), **metadata,
    })


def texts(df):
    return (df.formula.fillna("").astype(str) + " " + df.description.fillna("").astype(str)).tolist()


def blind_features(df):
    """Allow only model inputs, never label-like or expected columns."""
    allowed = ("material_id", "formula", "description", "structure", "cif_structure")
    return df[[c for c in allowed if c in df]].copy()


def numeric(values):
    return pd.to_numeric(values.replace({True: 1, False: 0, "True": 1, "False": 0,
                                        "true": 1, "false": 0}), errors="coerce")
