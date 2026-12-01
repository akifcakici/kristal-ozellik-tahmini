"""Matched-fold AFLOW development: isolate source mixing without new inference."""
from collections import Counter
from pathlib import Path
import argparse
from unittest.mock import patch

from filelock import FileLock
import joblib
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

import gain_calibration_research as gain
from expert_selection import policy as shared
from competence_selection.policy import baseline_weights
from competence_selection.scoring import score
from v9_pure_equal_router.common import ROOT, read, save, sha, verify, key, checked_npz, commit_npz

OUT = ROOT/'results/real_research/target_domain_gain_development'
METHODS = gain.METHODS


def matched_splits(b):
    af = np.flatnonzero(b['domain'] == 'aflow')
    if len(af) < 100:
        raise ValueError('Insufficient target-domain development support.')
    for i, (tr, va) in enumerate(GroupKFold(5).split(af, groups=b['groups'][af])):
        fit, held = af[tr], af[va]
        pooled = np.flatnonzero(~np.isin(b['groups'], b['groups'][held]))
        if set(b['groups'][fit]) & set(b['groups'][held]) or set(b['groups'][pooled]) & set(b['groups'][held]):
            raise ValueError('Composition overlap in matched target-domain folds.')
        yield f'aflow_group_{i}', fit, pooled, held


def paired_training_partitions(target, pooled):
    target_parts = gain.split_three(target)
    roles = {g: role for role, idx in enumerate(target_parts) for g in target['groups'][idx]}
    assigned = np.array([roles.get(g, -1) for g in pooled['groups']])
    unknown = np.flatnonzero(assigned < 0)
    if len(set(pooled['groups'][unknown])) >= 5:
        extra = list(GroupKFold(5).split(unknown, groups=pooled['groups'][unknown]))
        assigned[unknown] = 0
        assigned[unknown[extra[0][1]]] = 1
        assigned[unknown[extra[1][1]]] = 2
    else:
        assigned[unknown] = 0
    pooled_parts = tuple(np.flatnonzero(assigned == role) for role in range(3))
    groups = [set(pooled['groups'][idx]) for idx in pooled_parts]
    if any(groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError('Pooled fit/calibration/guard overlap.')
    return target_parts, pooled_parts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('phase', choices=('check', 'develop'))
    phase = ap.parse_args().phase
    b, pins = gain.load_development()
    splits = list(matched_splits(b))
    af = np.flatnonzero(b['domain'] == 'aflow')
    if sorted(np.concatenate([h for _, _, _, h in splits]).tolist()) != af.tolist():
        raise ValueError('Each target-domain development row must be evaluated once.')
    print('[data]', len(b['y']), 'development rows;', len(af), 'AFLOW rows; no sealed test.', flush=True)
    if phase == 'check':
        print('[check] Five composition-disjoint matched folds; no training, inference or downloads.', flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT/'run.lock'), timeout=0), threadpool_limits(limits=4):
        files = [Path(__file__).resolve(), Path(gain.__file__).resolve()]
        protocol = {'evaluation_design': 'retrospective AFLOW-target development; previously opened 400 rows included',
                    'hypothesis': 'Does target-domain calibration improve routing relative to the same learner fitted to pooled sources?',
                    'target': 'band_gap', 'population': 'All 580 exposed AFLOW rows, with composition-disjoint outer folds.',
                    'rows': len(af), 'full_development_sources': dict(Counter(b['domain'].tolist())),
                    'learner_unchanged': 'Same pairwise gain learner, fit/calibration/guard split, hyperparameters and fallback.',
                    'inner_AFLOW_roles_matched': True,
                    'extra_MP_roles': 'Additional composition groups split 60/20/20; groups shared with AFLOW inherit its training role.',
                    'previous_selected_control': 'Same gain learner fitted to pooled outer training sources; not the earlier linear algorithm.',
                    'selected': 'Same gain learner fitted to AFLOW outer training rows only.',
                    'fairness': 'Static baselines fitted on all AFLOW outer training rows. No source name enters prediction features.',
                    'confirmatory_external_claim_allowed': False, 'seed': shared.SEED,
                    'pins': {**pins, **{str(p): sha(p) for p in files}}}
        registration = OUT/'protocol.json'
        if registration.exists() and read(registration) != protocol:
            raise ValueError('Protocol changed; old experiment preserved.')
        if not registration.exists(): save(registration, protocol)
        context = key(protocol); commit = OUT/'score_commit.json'
        if commit.exists():
            if read(commit)['context'] != context: raise ValueError('Completed context changed.')
            verify(read(commit)['artifacts'])
            for p in OUT.glob('folds/*/prediction_lock.json'): verify(read(p)['artifacts'])
            print('[complete]', OUT/'report.md', flush=True); return
        predictions = []; paths = [registration]
        for name, fit, pooled, held in splits:
            folder = OUT/'folds'/name; lock_path = folder/'prediction_lock.json'
            if lock_path.exists():
                lock = read(lock_path)
                if lock['context'] != context: raise ValueError('Fold context changed.')
                verify(lock['artifacts']); z = checked_npz(folder/'predictions.npz', context)
            else:
                print('[train]', name, 'AFLOW fit', len(fit), 'pooled fit', len(pooled), 'held', len(held), flush=True)
                target_train, pooled_train = shared.take(b, fit), shared.take(b, pooled)
                _, pooled_parts = paired_training_partitions(target_train, pooled_train)
                model, metadata = gain.train(target_train)
                with patch.object(gain, 'split_three', lambda _: pooled_parts):
                    control, control_metadata = gain.train(pooled_train)
                baselines = baseline_weights(shared.take(b, fit), 'band_gap')
                bh = shared.take(b, held); inputs = shared.inputs(bh)
                pred = {**dict(zip(shared.EXPERTS, bh['p'].T)), **{k: bh['p']@w for k, w in baselines.items()},
                        'equal_mean': bh['p'].mean(axis=1), 'previous_selected': control.predict(inputs),
                        'selected': model.predict(inputs)}
                folder.mkdir(parents=True, exist_ok=True)
                model_file = folder/'models.joblib'
                joblib.dump({'target_domain': model, 'pooled_control': control}, model_file, compress=3)
                path = folder/'predictions.npz'
                commit_npz(path, context, ids=bh['ids'], groups=bh['groups'], held_indices=held,
                           predictions=np.column_stack([pred[k] for k in METHODS]))
                save(lock_path, {'context': context, 'target_domain_metadata': metadata,
                                 'pooled_metadata': control_metadata, 'outer_labels_used': False,
                                 'artifacts': {str(p): sha(p) for p in (path, Path(str(path)+'.json'), model_file)}})
                z = checked_npz(path, context)
            if z['held_indices'].tolist() != held.tolist(): raise ValueError('Held rows changed.')
            predictions.append(z); paths.append(lock_path)
        all_lock = OUT/'all_predictions_frozen.json'
        state = {'context': context, 'artifacts': {str(p): sha(p) for p in paths[1:]}}
        if all_lock.exists() and read(all_lock) != state: raise ValueError('Prediction locks changed.')
        if not all_lock.exists(): save(all_lock, state)
        for p in state['artifacts']: verify(read(p)['artifacts'])
        idx = np.concatenate([z['held_indices'] for z in predictions])
        p = np.concatenate([z['predictions'] for z in predictions])
        print('[score] Matched target-domain comparison; development only.', flush=True)
        result = score(b['y'][idx], dict(zip(METHODS, p.T)), b['groups'][idx], 'band_gap')
        verify(protocol['pins'])
        final = OUT/'evaluation.json'
        save(final, {'status': 'completed_retrospective', 'protocol_sha256': sha(registration),
                     'confirmatory_external_claim_allowed': False, 'result': result})
        m = result['metrics']
        lines = ['# Hedef kaynak kalibrasyonu — geliştirme deneyi', '',
                 'Aynı AFLOW bileşim katları ve aynı algoritma; yalnız meta-modelin eğitim kaynakları değişiyor. '
                 '580 kayıt etiketleri açık geliştirme verisidir. Bağımsız doğrulama değildir.', '',
                 '| Yöntem | MAE |', '|---|---:|']
        names = {'hybrid': 'Hybrid', 'row_static': 'AFLOW satır sabiti', 'source_static': 'AFLOW grup ağırlıklı sabit',
                 'previous_selected': 'Karma kaynak kazanç seçicisi', 'selected': 'AFLOW kalibrasyonlu kazanç seçicisi'}
        for k, title in names.items(): lines.append(f"| {title} | {m[k]['MAE']:.6f} |")
        lines += ['', '| Karşılaştırma | MAE kazanımı [CI %95] | Holm p |', '|---|---|---:|']
        for k in ('hybrid', 'row_static', 'previous_selected'):
            q = result['comparisons'][k]; lo, hi = q['ci95']
            lines.append(f"| {names[k]} | {q['primary_gain']:.6f} [{lo:.6f}, {hi:.6f}] | {q['holm_adjusted_p']:.6f} |")
        lines += ['', 'Pozitif kazanç hedef kaynak seçicisi lehinedir. Tüm uzmanlar, düzeltilmiş alt sınırlar ve '
                  'ikincil ölçütler evaluation.json içindedir. Sonraki bağımsız değerlendirme yeni, görülmemiş girdiler gerektirir.', '']
        report = OUT/'report.md'; report.write_text('\n'.join(lines), encoding='utf-8')
        save(commit, {'context': context, 'artifacts': {str(p): sha(p) for p in [*paths, all_lock, final, report]}})
        print('[complete]', report, flush=True)


if __name__ == '__main__': main()
