"""Read existing expert packets only; never invoke model inference."""
import numpy as np

import router_transfer_benchmark as historical
from safe_router_followup import run
from v9_pure_equal_router.common import TARGETS, checked_npz, read, sha, verify


def load():
    datasets, registry, packet, pins = run.source_inputs()
    audit_groups = historical.grouped_reference()
    result = {t: [] for t in TARGETS}
    label_pins = {s['labels']: s['label_sha256'] for s in registry['cohorts'].values()}
    label_pins.update({datasets[r]['labels']: sha(datasets[r]['labels'])
                       for r in ('validation', 'guard')})
    verify(label_pins)

    def append(b, target, y, groups, source, cohort):
        keep = np.isfinite(y)
        # Raw predictions from the common masked-text packet: no volume correction.
        z = {'ids': b['ids'], 'groups': np.asarray(groups), 'p': b[target+'_raw'],
             'f': b['features'], 'conf': b[target+'_confidence'][:, 1:5, :],
             'support': b[target+'_support'].reshape(len(y), 4, 2),
             'regimes': b['regimes'], 'y': y, 'domain': np.full(len(y), source),
             'cohort': np.full(len(y), cohort)}
        result[target].append({k: v[keep] for k, v in z.items()})

    for name in ('validation', 'guard', *registry['cohorts']):
        b = packet(name)
        spec = registry['cohorts'].get(name)
        if spec is None:
            spec = {'labels': datasets[name]['labels'], 'properties': TARGETS}
        labels = run.targets(spec['labels'], b['ids'], spec['properties'])
        for target, y in labels.items():
            append(b, target, y, [audit_groups[i] for i in b['ids']],
                   'jarvis' if name.startswith('jarvis_') else 'mp', name)

    af = historical.AF
    evaluation = read(af/'evaluation.json')
    if evaluation['prediction_lock_sha256'] != sha(af/'final_prediction_lock.json'):
        raise ValueError('Historical AFLOW evaluation receipt mismatch.')
    verify(read(af/'final_prediction_lock.json')['artifacts'])
    verify(evaluation['target_checkpoints'])
    f = af/'inference/final.npz'
    b = checked_npz(f, read(str(f)+'.json')['context'])
    rows = read(af/'cohorts_blind.json')['cohorts']['final']
    if b['ids'].tolist() != [r['packet']['material_id'] for r in rows]:
        raise ValueError('Historical AFLOW ID alignment failure.')
    y = [read(af/'sealed_targets/final'/(i.split(':')[1]+'.json'))['targets'] for i in b['ids']]
    for target in TARGETS:
        append(b, target, np.array([r[target] for r in y], float),
               [r['source_group'] for r in rows], 'aflow', 'aflow')
    all_data = {t: {k: np.concatenate([z[k] for z in blocks]) for k in blocks[0]}
                for t, blocks in result.items()}
    for t, b in all_data.items():
        if len(set(b['ids'])) != len(b['ids']) or not np.isfinite(b['p']).all():
            raise ValueError('Duplicate IDs or invalid real expert outputs: '+t)
    pins.update(label_pins)
    pins.update(evaluation['target_checkpoints'])
    for f in (historical.AUDIT, af/'evaluation.json', af/'final_prediction_lock.json',
              af/'cohorts_blind.json', af/'inference/final.npz',
              run.BASE/'prepared/complete.json'):
        pins[str(f)] = sha(f)
    # Explicit transitive source pins for the raw arrays and their metadata.
    pins.update(read(run.BASE/'prepared/complete.json')['artifacts'])
    return all_data, pins
