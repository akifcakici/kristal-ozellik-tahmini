import pandas as pd
from pathlib import Path
from .common import read_rows, write_csv, write_json


def canonicalize_splits(paths, output):
    report = {}; seen_ids = set(); seen_text = set()
    for strategy in ("paper_compatible", "leakage_clean"):
        report[strategy] = {}; seen_ids.clear(); seen_text.clear()
        for split in ("train", "validation", "test"):
            # The public test CSV may contain duplicate IDs; canonicalize before strict reading.
            df = pd.read_csv(paths[split], keep_default_na=False).drop_duplicates('material_id')
            if 'description' not in df: df['description'] = df.get('cif_structure', df.get('structure', ''))
            if 'formula' not in df: df['formula'] = df.get('formula_pretty', '')
            normalized = df.description.map(lambda v: ' '.join(str(v).lower().split()))
            if strategy == 'leakage_clean':
                df = df.loc[~df.material_id.isin(seen_ids) & ~normalized.isin(seen_text)].copy()
            seen_ids.update(df.material_id); seen_text.update(' '.join(str(v).lower().split()) for v in df.description if v)
            write_csv(df, Path(output)/strategy/f'{split}.csv')
            report[strategy][split] = {'written_rows':len(df)}
    report['audit_scope']={'id_and_normalized_description_only':True,'crystallographic_equivalence_checked':False,
                           'note':'leakage_clean is not a structure-disjoint guarantee; use publication_integrity.'}
    return write_json(Path(output)/'manifest.json', report)
