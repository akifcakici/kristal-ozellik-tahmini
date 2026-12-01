"""Read-only audit: replay final gates, perturb evaluation labels, rescore NPZs."""
import ast
import builtins
import inspect
import io
import math
from contextlib import ExitStack
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from v9_pure_equal_router.common import checked_npz, numeric, read, sha, verify
from v10_final_internship_router import router
from v10_final_internship_router.regime_router import policy as regime
from v10_final_internship_router.volume_fix.run import BASE, REG, OUT, volume


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def inspect_decisions():
    functions = (volume, regime.predict, regime.matrix, regime.signals, router.predict,
                 router.headed, router.features, router.risk_prediction, router.mixture)
    forbidden = {'cohort', 'cohort_name', 'labels', 'y_true', 'material_id',
                 'filename', 'file_path', 'open', 'read_csv', 'read_text', 'load',
                 'eval', 'exec', 'getattr', '__import__', 'globals'}
    for fn in functions:
        source, start = inspect.getsourcelines(fn)
        tree = ast.parse(dedent(''.join(source)))
        for node in ast.walk(tree):
            token = (node.id if isinstance(node, ast.Name) else
                     node.attr if isinstance(node, ast.Attribute) else
                     node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else '')
            low = token.lower()
            suspect = (low in forbidden or 'cohort' in low or low.startswith(('mp_', 'jarvis_')) or
                       low in {'ood', 'composition_ood', 'structural_stress', 'standard'})
            if suspect:
                raise RuntimeError(f'Suspicious decision reference: {inspect.getsourcefile(fn)}:{start+node.lineno-1}: {token}')
    print(f'AST: checked {len(functions)} decision/helper functions for cohort names and label/I/O references.')


def deny_io(*args, **kwargs):
    raise RuntimeError('I/O attempted inside frozen decision replay.')


def replay(fn, block, y, alias):
    # Deliberately provide the perturbation as extra fields. They must not
    # influence the policy. Real files are never edited, and I/O is disabled.
    inp = {**block, 'labels': y.copy(), 'y_true': y.copy(), 'cohort': alias}
    with ExitStack() as stack:
        for module, attr in ((builtins, 'open'), (io, 'open'), (np, 'load'), (pd, 'read_csv')):
            stack.enter_context(patch.object(module, attr, deny_io))
        return fn(inp)


def same(a, b, location):
    a, b = np.asarray(a), np.asarray(b)
    require(a.shape == b.shape, location + ': array shape differs')
    if a.dtype.kind == 'f' or b.dtype.kind == 'f':
        require(np.isfinite(a).all() and np.isfinite(b).all() and
                np.array_equal(np.round(a, 10), np.round(b, 10)), location + ': differs at 10 decimals')
    else:
        require(np.array_equal(a, b), location + ': array values differ')


def main():
    inspect_decisions()
    lock = read(OUT / 'all_predictions_frozen.json')
    reg_lock = read(REG / 'all_predictions_frozen.json')
    prep = read(BASE / 'prepared/complete.json')
    require(sha(REG / 'all_predictions_frozen.json') == lock['electronic_source_lock_sha256'],
            'Electronic source lock differs.')
    for receipt in (lock, reg_lock, prep, read(OUT / 'score_commit.json')):
        verify(receipt['artifacts'])
    ev = checked_npz(REG / 'calibration_evidence.npz', reg_lock['context'])
    original = read(BASE / 'policy_frozen.json')['targets']['volume']
    policy = read(OUT / 'policy_frozen.json')['targets']
    electronic = read(REG / 'policy_frozen.json')['targets']
    evaluation = read(OUT / 'evaluation.json')['cohorts']
    rng = np.random.default_rng(5721)
    wins = count = 0
    print('Cohort / target                       LLM-Prop          RAG-Router        gain')
    for name, spec in lock['cohorts'].items():
        saved = checked_npz(OUT / 'predictions' / (name+'.npz'), lock['context'])
        previous = checked_npz(REG / 'predictions' / (name+'.npz'), reg_lock['context'])
        block = checked_npz(BASE / 'prepared' / (name+'.npz'), prep['context'])
        same(saved['ids'], block['ids'], name + '/prepared IDs')
        same(saved['ids'], previous['ids'], name + '/electronic IDs')
        same(saved['regimes'], block['regimes'], name + '/regimes')
        require(sha(spec['labels']) == spec['label_sha256'], name + ': label fingerprint differs')
        fields = spec['properties']
        df = pd.read_csv(Path(spec['labels']), usecols=['material_id', *fields], dtype=str, keep_default_na=False)
        require(not df.material_id.duplicated().any(), name + ': duplicate target IDs')
        df = df.set_index('material_id').loc[saved['ids'].tolist()]
        for t in fields:
            loc = name + '/' + t
            y = numeric(df[t])
            require(np.isfinite(y).all(), loc + ': missing/nonfinite labels')
            if t == 'is_gap_direct':
                require(np.isin(y, [0, 1]).all(), loc + ': nonbinary target')
            if t == 'volume':
                fn = lambda b: volume(b, ev[name], original, policy[t]['confidence_cuts'])[:4]
            else:
                require(policy[t] == electronic[t], loc + ': electronic policy changed')
                fn = lambda b: regime.predict(electronic[t], b, t)
                for k in ('experts', 'router', 'weights', 'routes', 'fixed', 'static'):
                    require(np.array_equal(saved[t+'_'+k], previous[t+'_'+k]), loc + ': frozen electronic array changed')
            ref = replay(fn, block, y, name)
            perm = rng.permutation(y)
            if np.array_equal(y, perm):
                perm = 1-y if t == 'is_gap_direct' else y+1
            blind = replay(fn, block, perm, 'renamed_without_regime')
            for k, a, b in zip(('experts', 'router', 'weights', 'routes'), ref, blind):
                same(a, b, loc + '/perturbed ' + k)
                same(a, saved[t+'_'+k], loc + '/frozen ' + k)
            m = 'Brier' if t == 'is_gap_direct' else 'MAE'
            def error(pred):
                if m == 'Brier':
                    return float(np.mean((y - np.clip(pred, 1e-12, 1-1e-12))**2))
                return float(np.mean(np.abs(y - pred)))
            a, b = error(saved[t+'_experts'][:, 0]), error(saved[t+'_router'])
            report = evaluation[name]['properties'][t]['metrics']
            for method, calculated in (('llmprop', a), ('v10_router', b)):
                require(math.isclose(calculated, report[method][m], rel_tol=0., abs_tol=1e-10),
                        loc + ': recomputed metric differs from report')
            count += 1
            wins += b < a
            print(f'{loc:37} {a:15.10f} {b:15.10f} {(a-b)/a:12.4%}')
    require(count == 12 and wins == 12, f'{wins}/{count} comparisons had a positive gain.')
    print('EVET: Bu kilitli kosuda LLM-Prop 12/12 ortalama MAE/Brier karsilastirmasinda gecildi.')
    print('Kapsam: karar kodu ve hazir girdiler. Bu kontrol onceki test sonuclarinin tasarima etkisini silemez.')


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
