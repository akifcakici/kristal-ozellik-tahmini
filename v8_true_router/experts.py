"""Independent expert implementations; no imports from historical engines.

Caller supplies verified train-only arrays and already cached real embeddings.
No prediction in retrieval experts depends on the query's LLM-Prop prediction.
Full source/structure identity verification is the responsibility of the future
artifact builder, not something that an array can certify on its own.
"""
import numpy as np

EXPERTS = ('llmprop', 'vector', 'graph', 'hyde', 'hybrid', 'structured')
TARGETS = ('volume', 'band_gap', 'is_gap_direct')


def unit(x):
    x = np.asarray(x, float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('Expected finite real dense embeddings.')
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError('Empty embedding; no fallback vector.')
    return x / norms


class CachedLLMProp:
    """Exact cached predictions from the genuine model; missing IDs stop."""
    def __init__(self, ids, predictions):
        self.values = dict(zip(map(str, ids), map(float, predictions)))
        if len(self.values) != len(ids) or not np.isfinite(list(self.values.values())).all():
            raise ValueError('Duplicate IDs or invalid real LLM-Prop cache.')

    def predict(self, ids):
        return np.array([self.values[str(i)] for i in ids])


class RetrievalExperts:
    def __init__(self, ids, dense, fractions, targets, *, split, atom_counts=None):
        if split != 'train':
            raise ValueError('Only train is allowed as retrieval corpus.')
        self.ids = np.asarray(ids).astype(str)
        self.dense = unit(dense)
        self.fractions = np.asarray(fractions, float)
        self.targets = {p: np.asarray(targets[p], float) for p in TARGETS}
        self.atoms = None if atom_counts is None else np.asarray(atom_counts, float)
        n = len(self.ids)
        if len(set(self.ids)) != n or len(self.dense) != n or len(self.fractions) != n:
            raise ValueError('Train identity/feature alignment failure.')
        if (self.fractions.ndim != 2 or not np.isfinite(self.fractions).all()
                or np.any(self.fractions < 0) or not np.allclose(self.fractions.sum(axis=1), 1)):
            raise ValueError('Expected normalized element fractions.')
        if any(v.shape != (n,) for v in self.targets.values()):
            raise ValueError('Target row mismatch.')
        if self.atoms is not None and (self.atoms.shape != (n,) or not np.isfinite(self.atoms).all() or np.any(self.atoms <= 0)):
            raise ValueError('Invalid real training cell atom counts.')

    def predict_one(self, material_id, dense, fractions, target, method, *, k=8,
                    hyde_dense=None, atom_count=None):
        if str(material_id) in set(self.ids):
            raise ValueError('Query ID overlaps retrieval train corpus.')
        if method not in ('vector', 'graph', 'hyde', 'hybrid') or k < 1:
            raise ValueError('Invalid retrieval expert or top_k.')
        q = unit(np.asarray(dense).reshape(1, -1))[0]
        sim = self.dense @ q
        f = np.asarray(fractions, float)
        if f.shape != self.fractions.shape[1:] or not np.isfinite(f).all() or np.any(f < 0) or not np.isclose(f.sum(), 1):
            raise ValueError('Invalid query element fractions.')
        graph = np.minimum(self.fractions, f).sum(axis=1) / np.maximum(self.fractions, f).sum(axis=1)
        if method == 'graph':
            score = graph
        elif method == 'hyde':
            if hyde_dense is None:
                raise ValueError('Real cached Qwen HyDE embedding required; no invented hypothesis.')
            score = self.dense @ unit(np.asarray(hyde_dense).reshape(1, -1))[0]
        elif method == 'hybrid':
            # This is explicitly vector+composition reciprocal-rank fusion.
            score = np.zeros(len(sim))
            for values in (sim, graph):
                order = np.lexsort((self.ids, -values))
                score[order] += 1 / (60 + np.arange(1, len(order) + 1))
        else:
            score = sim
        y = self.targets[target]
        order = np.lexsort((self.ids, -score))
        donors = order[np.isfinite(y[order])][:k]
        if method == 'graph':
            donors = donors[graph[donors] > 0]
        if not len(donors):
            raise ValueError('No labelled train donor; no baseline substitution.')
        values = y[donors].copy()
        if target == 'is_gap_direct' and not np.isin(values, [0, 1]).all():
            raise ValueError('Train classifier labels must be genuine binary values.')
        if target == 'volume':
            if self.atoms is None or atom_count is None or not np.isfinite(atom_count) or atom_count <= 0:
                raise ValueError('Volume expert requires real cell atom counts, not reduced formula counts.')
            values = values / self.atoms[donors] * atom_count
        weights = np.exp((score[donors] - score[donors[0]]) / .1)
        prediction = float(np.average(values, weights=weights))
        return {'prediction': prediction, 'neighbor_ids': self.ids[donors].tolist(),
                'diagnostics': [float(sim[donors].mean()), float(graph[donors].mean()),
                                float(np.std(values)), float(len(donors))]}


class StructuredExpert:
    """Separate train-fitted tabular predictor, not an indexed answer lookup.

    The caller must enforce a declared, target-specific input allowlist. In
    particular lattice volume/determinant and electronic cell-size scaling are
    not permitted. The next artifact builder will encode that allowlist.
    """
    def fit(self, features, values, target):
        from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
        x, y = np.asarray(features, float), np.asarray(values, float)
        valid = np.isfinite(y)
        if not np.isfinite(x).all() or not valid.any():
            raise ValueError('Missing real structured training inputs/targets.')
        self.classification = target == 'is_gap_direct'
        cls = ExtraTreesClassifier if self.classification else ExtraTreesRegressor
        if self.classification and set(np.unique(y[valid])) != {0., 1.}:
            raise ValueError('Both genuine classes required.')
        self.model = cls(n_estimators=128, min_samples_leaf=4, random_state=82026, n_jobs=1)
        self.model.fit(x[valid], y[valid])
        return self

    def predict(self, features):
        if self.classification:
            return self.model.predict_proba(features)[:, list(self.model.classes_).index(1)]
        return self.model.predict(features)
