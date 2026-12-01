"""Hard expert selection, trained on development rows only.

Not an experiment CLI: the next stage's verified artifact builder supplies
arrays. Test labels are not a parameter of predict(). No residual adjustment.
"""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from .experts import EXPERTS

# Fixed names, never auto-select columns from a dataframe containing labels.
DIAGNOSTICS = ('semantic_similarity', 'composition_similarity', 'donor_spread', 'donor_count')


def features(predictions, diagnostics):
    p, d = np.asarray(predictions, float), np.asarray(diagnostics, float)
    if p.ndim != 2 or p.shape[1] != len(EXPERTS) or d.shape != (len(p), len(EXPERTS), len(DIAGNOSTICS)):
        raise ValueError('Expert/diagnostic contract mismatch.')
    x = np.column_stack((p, d.reshape(len(p), -1)))
    if not np.isfinite(x).all():
        raise ValueError('Unavailable expert/diagnostics; no silent fallback.')
    return x


def errors(p, y, target):
    if target == 'is_gap_direct':
        if not np.isin(y, [0, 1]).all() or np.any((p < 0) | (p > 1)):
            raise ValueError('Expected genuine binary labels and probability outputs.')
        return (p - y[:, None]) ** 2
    return np.abs(p - y[:, None])


class HardRouter:
    def fit(self, validation, guard, target):
        """Bundles: ids, groups, predictions, diagnostics, labels, role.

        Validation fits per-expert conditional loss models using group CV.
        Guard selects one predeclared strategy; it is NOT a test set.
        """
        if target not in ('volume', 'band_gap', 'is_gap_direct'):
            raise ValueError('Unknown target.')
        if validation['role'] != 'validation' or guard['role'] != 'guard':
            raise ValueError('Only designated development sets can fit policies.')
        if set(validation['ids']) & set(guard['ids']):
            raise ValueError('Development identities overlap.')
        for bundle in (validation, guard):
            if len(set(bundle['ids'])) != len(bundle['ids']):
                raise ValueError('Duplicate development identities.')
        self.dev_ids = set(validation['ids']) | set(guard['ids'])
        x = features(validation['predictions'], validation['diagnostics'])
        g = features(guard['predictions'], guard['diagnostics'])
        p, gp = np.asarray(validation['predictions']), np.asarray(guard['predictions'])
        y, gy = np.asarray(validation['labels'], float), np.asarray(guard['labels'], float)
        if len(validation['ids']) != len(x) or len(guard['ids']) != len(g):
            raise ValueError('Development identity/row alignment mismatch.')
        if y.shape != (len(x),) or gy.shape != (len(g),) or not np.isfinite(y).all() or not np.isfinite(gy).all():
            raise ValueError('Incomplete real development labels; no row cherry picking.')
        losses = errors(p, y, target)
        groups = np.asarray(validation['groups'])
        if groups.shape != (len(x),):
            raise ValueError('Composition-group row alignment mismatch.')
        folds = min(5, len(set(groups)))
        if folds < 2:
            raise ValueError('Grouped validation requires at least two composition groups.')
        choices = []
        for leaf in (8, 24):
            oof = np.empty_like(losses)
            for train, hold in GroupKFold(folds).split(x, y, groups):
                m = ExtraTreesRegressor(n_estimators=96, min_samples_leaf=leaf, random_state=82026, n_jobs=1)
                m.fit(x[train], losses[train])
                oof[hold] = m.predict(x[hold])
            route = oof.argmin(axis=1)
            choices.append((float(losses[np.arange(len(y)), route].mean()), leaf))
        _, leaf = min(choices)
        self.model = ExtraTreesRegressor(n_estimators=96, min_samples_leaf=leaf, random_state=82026, n_jobs=1)
        self.model.fit(x, losses)
        self.fixed = int(losses.mean(axis=0).argmin())  # validation only
        routes = self.model.predict(g).argmin(axis=1)
        candidates = {'best_fixed': gp[:, self.fixed], 'uniform_mixture': gp.mean(axis=1),
                      'hard_router': gp[np.arange(len(gp)), routes]}
        scored = {name: float(errors(v[:, None], gy, target).mean()) for name, v in candidates.items()}
        # Tie prioritizes simpler fixed expert. No minimum gain forced.
        self.strategy = min(scored, key=lambda name: (scored[name], list(candidates).index(name)))
        self.receipt = {'target': target, 'experts': list(EXPERTS), 'strategy': self.strategy,
                        'fixed_expert': EXPERTS[self.fixed], 'leaf': leaf, 'guard_losses': scored,
                        'selection_metric': 'Brier' if target == 'is_gap_direct' else 'MAE',
                        'test_labels_used': False, 'result_is_development_only': True}
        return self

    def predict(self, ids, predictions, diagnostics):
        if set(ids) & self.dev_ids:
            raise ValueError('Evaluation IDs overlap development data.')
        x = features(predictions, diagnostics)
        p = np.asarray(predictions)
        if len(ids) != len(p) or len(set(ids)) != len(ids):
            raise ValueError('Invalid evaluation identities.')
        if self.strategy == 'uniform_mixture':
            return p.mean(axis=1), ['uniform_mixture'] * len(p)
        routes = (np.full(len(p), self.fixed) if self.strategy == 'best_fixed'
                  else self.model.predict(x).argmin(axis=1))
        return p[np.arange(len(p)), routes], [EXPERTS[i] for i in routes]
