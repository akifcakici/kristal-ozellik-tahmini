"""Checkpointed input-only audit of selected V6 structures, not the source pool."""
from pathlib import Path
from contextlib import closing
import json
import sqlite3
import pandas as pd
from tqdm import tqdm
from jarvis_quota_selection import QuotaRegistry, MATCH
from publication_integrity import INPUT_COLUMNS
from textedge_router.common import sha256


def audit(out, protocol, save):
    path = out / 'structure_audit.json'
    context = sha256(out / 'protocol.json')
    if path.exists():
        result = json.loads(path.read_text(encoding='utf-8'))
        if result['protocol_sha256'] != context:
            raise ValueError('Structural audit/protocol mismatch.')
        return result
    print('[structure audit] Selected 900 development + 2600 evaluation rows only; '
          'cached comparisons resume; no outcome-based exclusion.', flush=True)
    registry = QuotaRegistry(out / 'selected_structure_audit.sqlite3')
    try:
        registry.db.execute('create table if not exists v6_decisions '
                            '(mid text primary key,dataset text,context text,accepted integer,reason text,other_mid text)')
        registry.db.commit()
        registry.add_source(Path(protocol['train_source']), 'v6_train')
        prior = Path(protocol['prior_structure_cache'])
        marker = out / 'structure_cache_import.json'
        if prior.is_file() and not marker.exists():
            print('[cache] Import existing structural comparisons read-only; no matcher calls in this stage.', flush=True)
            with closing(sqlite3.connect(prior.resolve().as_uri() + '?mode=ro', uri=True)) as old:
                cursor = old.execute('select a,b,settings,result from comparisons where settings=?', (registry.settings,))
                imported = 0
                while True:
                    block = cursor.fetchmany(5000)
                    if not block:
                        break
                    registry.db.executemany('insert or ignore into comparisons values (?,?,?,?)', block)
                    registry.db.commit()
                    imported += len(block)
                    print('[cache] Structural pair checkpoints imported:', imported, flush=True)
                parsed_rows = old.execute('select cif_hash,min(parsed) from structures '
                                          'where parsed is not null and error is null group by cif_hash')
                for ch, parsed in tqdm(parsed_rows, desc='Reuse parsed reference structures', unit='structure'):
                    registry.db.execute('update structures set parsed=? where cif_hash=? and parsed is null', (parsed, ch))
                registry.db.commit()
            save(marker, {'source': str(prior), 'imported_exact_setting_pairs': imported,
                          'source_main_file_sha256': sha256(prior),
                          'matcher': MATCH, 'old_database_modified': False})
        result = {'protocol_sha256': context, 'matcher': MATCH,
                  'selection_uses_targets_or_predictions': False, 'datasets': {}}
        sources = {}
        for key, spec in protocol['datasets'].items():
            inputs = pd.read_csv(spec['inputs'], dtype=str, keep_default_na=False,
                                 usecols=['material_id', 'formula', 'description'])
            source = spec['structures']
            if source not in sources:
                frame = pd.read_csv(source, dtype=str, keep_default_na=False, usecols=INPUT_COLUMNS)
                if frame.material_id.duplicated().any():
                    raise ValueError('Duplicate structural source ID: ' + source)
                sources[source] = frame.set_index('material_id')
            selected = sources[source].loc[inputs.material_id].reset_index()
            if any(selected[f].tolist() != inputs[f].tolist() for f in ('material_id', 'formula', 'description')):
                raise ValueError('Structure/query mismatch: ' + key)
            kept, excluded = [], []
            for row in tqdm(selected[INPUT_COLUMNS].itertuples(index=False), total=len(selected),
                            desc='Selected structure audit ' + key):
                cached = registry.db.execute('select dataset,context,accepted,reason,other_mid '
                                             'from v6_decisions where mid=?', (row.material_id,)).fetchone()
                if cached:
                    dataset, old_context, accepted, reason, other = cached
                    if dataset != key or old_context != context:
                        raise ValueError('Repeated ID or incompatible structural checkpoint.')
                else:
                    accepted, reason, other = registry.accept(row)
                    if accepted:
                        registry.add_row(row, 'v6_accepted:' + key)
                    registry.db.execute('insert into v6_decisions values (?,?,?,?,?,?)',
                        (row.material_id, key, context, int(accepted), reason, other))
                    registry.db.commit()
                if accepted:
                    kept.append(str(row.material_id))
                else:
                    excluded.append({'material_id': str(row.material_id), 'reason': reason, 'reference': other})
            result['datasets'][key] = {'source_rows': len(inputs), 'retained_rows': len(kept),
                                      'kept_ids': kept, 'excluded': excluded}
            save(out / 'structure_audit_progress.json', result)
            minimum = 100 if key == 'validation' else 50 if key == 'guard' else 30
            if len(kept) < minimum:
                raise ValueError(f'{key}: only {len(kept)} independent rows; exclusions will not be weakened.')
        save(path, result)
        return result
    finally:
        registry.close()
