"""Development-only pairwise gain learning with separate calibration and guard.

The previously opened 400 rows are development data here, never a blind test.
No model-server calls, downloads, embedding, or new target access.
"""
from collections import Counter
from pathlib import Path
import argparse
import importlib.metadata
import json

from filelock import FileLock
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from expert_selection import data, policy as shared
from competence_selection.policy import baseline_weights
from competence_selection.scoring import score
from expert_selection.experiment import outer_splits
from aflow_router_mixture_study import fit_weights
from v9_pure_equal_router.common import ROOT, read, save, sha, verify, key, commit_npz, checked_npz

OUT = ROOT/'results/real_research/gain_calibration_development'
EXPOSED = ROOT/'results/real_research/prospective_expert_comparison'
PACKETS = ROOT/'results/real_research/router_prospective_bandgap'
MOVES = (.25, .5)
TEMPERATURES = (.1, .5, 1.)
METHODS = (*shared.EXPERTS, 'best_single', 'row_static', 'source_static', 'equal_mean', 'previous_selected', 'selected')


def split_three(b):
    folds = list(GroupKFold(5).split(b['y'], groups=b['groups']))
    calibration, guard = folds[0][1], folds[1][1]
    fit = np.setdiff1d(np.arange(len(b['y'])), np.r_[calibration, guard])
    groups = [set(b['groups'][i]) for i in (fit, calibration, guard)]
    if any(groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError('Fit/calibration/guard composition overlap.')
    if min(map(len, (fit, calibration, guard))) < 15:
        raise ValueError('Insufficient support for the three-way training split.')
    return fit, calibration, guard


def options(p, anchor):
    # Each option remains a convex combination of genuine expert outputs.
    return np.column_stack([anchor+move*(p[:, arm]-anchor) for move in MOVES for arm in range(6)])


def gain_basis(p, anchor, gain, scale):
    alternatives = options(p, anchor)
    winner = gain.argmax(axis=1)
    hard = np.where(gain.max(axis=1) > 0, alternatives[np.arange(len(p)), winner], anchor)
    columns = [*p.T, anchor, hard]
    for temperature in TEMPERATURES:
        values = np.column_stack((np.zeros(len(p)), gain))/max(scale*temperature, 1e-6)
        values -= values.max(axis=1, keepdims=True)
        weight = np.exp(values); weight /= weight.sum(axis=1, keepdims=True)
        columns.append(np.sum(weight*np.column_stack((anchor, alternatives)), axis=1))
    return np.column_stack(columns)


class CalibratedGain:
    def __init__(self, anchor_weights, learner, scale, mixing, fallback_weights, enabled):
        self.anchor_weights, self.learner, self.scale = anchor_weights, learner, scale
        self.mixing, self.fallback_weights, self.enabled = mixing, fallback_weights, enabled

    def predict(self, inputs):
        x, _ = shared.features(inputs)  # rejects labels, source and identity
        p = inputs['p']; fallback = p@self.fallback_weights
        if not self.enabled:
            return fallback
        gain = self.learner.predict(x)
        basis = gain_basis(p, p@self.anchor_weights, gain, self.scale)
        output = basis@self.mixing
        if not np.isfinite(output).all():
            raise ValueError('Nonfinite calibrated-gain predictions.')
        return output


def train(b):
    fit, cal, guard = split_three(b)
    bf, bc, bg = (shared.take(b, i) for i in (fit, cal, guard))
    anchors = baseline_weights(bf, 'band_gap')
    anchor_weights = anchors['best_single']
    p, y = bf['p'], bf['y']; anchor = p@anchor_weights
    gain = abs(y-anchor)[:, None]-abs(y[:, None]-options(p, anchor))
    x, _ = shared.features(shared.inputs(bf))
    learner = ExtraTreesRegressor(n_estimators=128, max_depth=6, min_samples_leaf=30,
                                   max_features=.8, random_state=shared.SEED, n_jobs=1)
    learner.fit(x, gain, sample_weight=shared.training_weights(bf)*len(fit))
    scale = max(float(np.median(abs(gain))), .02)
    xc, _ = shared.features(shared.inputs(bc))
    pc = gain_basis(bc['p'], bc['p']@anchor_weights, learner.predict(xc), scale)
    # Calibration labels only learn a convex mixture of the fixed gain functions.
    mixing = fit_weights(pc, np.ones((len(cal), 1)), bc['y'], np.full(len(cal), 1/len(cal)), 'band_gap')[0]
    before_guard = shared.take(b, np.r_[fit, cal])
    fallback = baseline_weights(before_guard, 'band_gap')
    errors = {k: float(np.mean(abs(bg['y']-bg['p']@w))) for k, w in fallback.items()}
    best = min(errors, key=lambda k: (errors[k], k))
    provisional = CalibratedGain(anchor_weights, learner, scale, mixing, fallback[best], True)
    candidate = provisional.predict(shared.inputs(bg))
    guard_mae = float(np.mean(abs(bg['y']-candidate)))
    enabled = guard_mae < errors[best]-1e-10 and float(mixing[7:].sum()) > 1e-10
    provisional.enabled = enabled
    metadata = {'fit_rows': len(fit), 'calibration_rows': len(cal), 'guard_rows': len(guard),
                'composition_overlap': 0, 'guard_mae': guard_mae, 'guard_baseline_mae': errors,
                'fallback': best, 'dynamic_enabled': bool(enabled), 'calibration_weights': mixing.tolist(),
                'dynamic_basis_weight': float(mixing[7:].sum()), 'outer_labels_used': False,
                'guard_rule': 'Strict pointwise MAE improvement over every guard comparator; not a statistical guarantee.'}
    return provisional, metadata


def load_development():
    blocks, pins = data.load(); b = blocks['band_gap']
    receipt = read(EXPOSED/'score_commit.json')
    verify(receipt['artifacts']); verify(receipt['target_checkpoints'])
    if read(EXPOSED/'evaluation.json')['status'] != 'completed_prospective':
        raise ValueError('The old 400-row evaluation must be complete before conversion to development.')
    f = PACKETS/'inference/final.npz'
    packet = checked_npz(f, read(str(f)+'.json')['context'])
    rows = read(PACKETS/'cohorts_blind.json')['cohorts']['final']
    if packet['ids'].tolist() != [r['mid'] for r in rows]:
        raise ValueError('Exposed cohort packet alignment failure.')
    y = np.array([read(PACKETS/'sealed_targets'/(r['mid'].split(':', 1)[1]+'.json'))['band_gap'] for r in rows])
    extra = {'ids': packet['ids'], 'groups': np.array([r['source_group'] for r in rows]),
             'p': packet['band_gap_raw'], 'f': packet['features'], 'conf': packet['band_gap_confidence'][:, 1:5, :],
             'support': packet['band_gap_support'].reshape(len(rows), 4, 2), 'regimes': packet['regimes'],
             'y': y, 'domain': np.full(len(rows), 'aflow'), 'cohort': np.full(len(rows), 'exposed_external')}
    joined = {k: np.concatenate((b[k], extra[k])) for k in b}
    if len(set(joined['ids'])) != len(joined['ids']) or not np.isfinite(joined['p']).all() or not np.isfinite(joined['y']).all():
        raise ValueError('Duplicate development identity or invalid real arrays.')
    files = [Path(__file__).resolve(), Path(data.__file__), Path(shared.__file__),
             EXPOSED/'score_commit.json', f, Path(str(f)+'.json'), PACKETS/'cohorts_blind.json']
    import competence_selection.policy, competence_selection.scoring, aflow_router_mixture_study
    files += [Path(m.__file__) for m in (competence_selection.policy, competence_selection.scoring, aflow_router_mixture_study)]
    files += list(Path(shared.__file__).parent.glob('*.py'))
    import v9_pure_equal_router.common
    files.append(Path(v9_pure_equal_router.common.__file__))
    pins.update(receipt['target_checkpoints']); pins.update({str(p): sha(p) for p in files})
    return joined, pins


def diagnose():
    d = read(EXPOSED/'post_score_audit.json'); verify(read(EXPOSED/'post_score_audit_commit.json')['artifacts'])
    print(json.dumps({'previous_primary_success': d['primary_success'], 'previous_routes': d['route_audit'],
                      'next_experiment': 'Learn pairwise MAE gain; fit/calibrate/guard on disjoint composition groups.',
                      'data_role': 'The opened 400 rows are now development data. No independent claim from this run.',
                      'new_model_inference_required': False}, indent=2))


def develop():
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT/'run.lock'), timeout=0), threadpool_limits(limits=4):
        b, pins = load_development()
        protocol = {'evaluation_design': 'retrospective development; includes the previously opened 400 AFLOW rows',
                    'target': 'band_gap', 'rows': len(b['y']), 'sources': dict(Counter(b['domain'].tolist())),
                    'mechanism': 'Pairwise expert gain -> held calibration simplex -> independent training guard -> outer evaluation.',
                    'split': 'Five grouped outer folds plus source holdouts; internally fit60/calibration20/guard20 by composition.',
                    'moves': list(MOVES), 'temperatures': list(TEMPERATURES),
                    'learner': {'trees': 128, 'max_depth': 6, 'min_leaf': 30, 'max_features': .8, 'seed': shared.SEED},
                    'previous_selected_control': 'Fixed linear-soft algorithm refitted on each current OUTER TRAIN partition.',
                    'selection': 'All model/mixture/guard decisions use outer training rows only.',
                    'environment': {n: importlib.metadata.version(n) for n in ('numpy','scipy','scikit-learn','joblib')},
                    'confirmatory_external_claim_allowed': False, 'pins': pins}
        registration = OUT/'protocol.json'
        if registration.exists() and read(registration) != protocol:
            raise ValueError('Registered experiment changed. Previous outputs preserved.')
        if not registration.exists(): save(registration, protocol)
        context = key(protocol)
        commit = OUT/'score_commit.json'
        if commit.exists():
            if read(commit)['context'] != context: raise ValueError('Completed study context changed.')
            verify(read(commit)['artifacts'])
            for lock in OUT.glob('folds/*/prediction_lock.json'): verify(read(lock)['artifacts'])
            print('[complete]', OUT/'report.md', flush=True); return
        folds = {}; artifacts = [registration]
        for name, fit, held in outer_splits(b):
            folder = OUT/'folds'/name; lock_path = folder/'prediction_lock.json'
            if lock_path.exists():
                lock = read(lock_path)
                if lock['context'] != context: raise ValueError('Fold context changed.')
                verify(lock['artifacts']); z = checked_npz(folder/'predictions.npz', context)
            else:
                if set(b['groups'][fit]) & set(b['groups'][held]): raise ValueError('Outer composition leakage.')
                print('[train]', name, 'fit', len(fit), 'held', len(held), flush=True)
                bt, bh = shared.take(b, fit), shared.take(b, held)
                model, metadata = train(bt)
                base = baseline_weights(bt, 'band_gap')
                prior = shared.train(bt, 'band_gap'); old, _ = prior.predict(shared.inputs(bh))
                forecasts = {**dict(zip(shared.EXPERTS, bh['p'].T)), **{k: bh['p']@w for k, w in base.items()},
                             'equal_mean': bh['p'].mean(axis=1), 'previous_selected': old['linear_soft'],
                             'selected': model.predict(shared.inputs(bh))}
                folder.mkdir(parents=True, exist_ok=True)
                model_path = folder/'model.joblib'; joblib.dump(model, model_path, compress=3)
                path = folder/'predictions.npz'
                commit_npz(path, context, ids=bh['ids'], groups=bh['groups'], held_indices=held,
                           predictions=np.column_stack([forecasts[k] for k in METHODS]))
                lock = {'context': context, 'metadata': metadata, 'outer_labels_used': False,
                        'artifacts': {str(p): sha(p) for p in (path, Path(str(path)+'.json'), model_path)}}
                save(lock_path, lock); z = checked_npz(path, context)
            if z['held_indices'].tolist() != held.tolist(): raise ValueError('Held row alignment changed.')
            folds[name] = z; artifacts.append(lock_path)
        all_lock = OUT/'all_predictions_frozen.json'
        state = {'context': context, 'artifacts': {str(p): sha(p) for p in artifacts[1:]}}
        if all_lock.exists() and read(all_lock) != state: raise ValueError('Prediction locks changed.')
        if not all_lock.exists(): save(all_lock, state)
        for path in state['artifacts']: verify(read(path)['artifacts'])
        panels = {'pooled_group_oof': [z for n, z in folds.items() if n.startswith('group_')]}
        panels.update({n: [z] for n, z in folds.items() if n.startswith('source_')})
        results = {}
        for name, parts in panels.items():
            checkpoint = OUT/(name+'.json')
            if checkpoint.exists():
                cached = read(checkpoint)
                if cached['prediction_lock_sha256'] != sha(all_lock): raise ValueError('Score provenance changed.')
                results[name] = cached['result']; artifacts.append(checkpoint); continue
            idx = np.concatenate([z['held_indices'] for z in parts])
            if name == 'pooled_group_oof' and sorted(idx.tolist()) != list(range(len(b['y']))): raise ValueError('Incomplete OOF coverage.')
            prediction = np.concatenate([z['predictions'] for z in parts])
            print('[score]', name, flush=True)
            results[name] = score(b['y'][idx], dict(zip(METHODS, prediction.T)), b['groups'][idx], 'band_gap')
            save(checkpoint, {'prediction_lock_sha256': sha(all_lock), 'result': results[name]}); artifacts.append(checkpoint)
        verify(pins)
        final = OUT/'evaluation.json'; save(final, {'status': 'completed_retrospective', 'protocol_sha256': sha(registration),
                                                    'confirmatory_external_claim_allowed': False, 'panels': results})
        lines = ['# Kazanç kalibrasyonu: geliştirme karşılaştırması', '',
                 'Etiketi açılmış 400 kayıt dahil geliştirme analizidir. Yeni bağımsız test değildir.', '',
                 '| Panel | N | Hybrid | Satır sabiti | Kaynak sabiti | Doğrusal dinamik kontrol | Yeni sistem MAE |',
                 '|---|---:|---:|---:|---:|---:|---:|']
        for name, r in results.items():
            m = r['metrics']; lines.append(f"| {name} | {r['rows']} | {m['hybrid']['MAE']:.6f} | {m['row_static']['MAE']:.6f} | "
                                           f"{m['source_static']['MAE']:.6f} | {m['previous_selected']['MAE']:.6f} | {m['selected']['MAE']:.6f} |")
        lines += ['', 'Bütün tekil uzmanlar, güven aralıkları ve düzeltilmiş eşleştirilmiş testler evaluation.json içindedir. '
                  'Olumlu geliştirme sonucu yeni bir görülmemiş kohortta doğrulanmadan bağımsız başarı sayılmaz.', '']
        report = OUT/'report.md'; report.write_text('\n'.join(lines), encoding='utf-8')
        save(commit, {'context': context, 'artifacts': {str(p): sha(p) for p in [*artifacts, all_lock, final, report]}})
        print('[complete]', report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('diagnose', 'develop'))
    phase = parser.parse_args().phase
    diagnose() if phase == 'diagnose' else develop()
