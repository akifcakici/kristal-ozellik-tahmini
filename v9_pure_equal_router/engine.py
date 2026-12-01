"""Pure text experts and query-aware per-crystal routing.

There is no physical metadata API. Predictions are in the original target
units. Models receive only canonical packets, masked embeddings and TRAIN y.
"""
from collections import Counter
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from sklearn.exceptions import ConvergenceWarning
import warnings
from .common import EXPERTS, TARGETS
from .inputs import graph_nodes, tabular, assert_packet


def top(values, limit=128):
    limit = min(limit, len(values))
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite retrieval scores.')
    chosen = np.argpartition(-values, limit - 1)[:limit]
    return chosen[np.lexsort((chosen, -values[chosen]))]


class PureExperts:
    def fit(self, packets, vectors, targets):
        self.ids = np.array([r['material_id'] for r in packets])
        self.id_set = set(self.ids)
        if len(self.id_set) != len(packets):
            raise ValueError('Duplicate training identities.')
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.targets = targets
        texts = [r['masked_description'] for r in packets]
        for r in packets:
            assert_packet(r)
        print('[index] Build genuine token BM25, k1=1.5 b=0.75.', flush=True)
        self.lexical = CountVectorizer(max_features=80000, token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z0-9_/-]*\b', dtype=np.float32)
        counts = self.lexical.fit_transform(texts).tocsr()
        length = np.asarray(counts.sum(axis=1)).ravel()
        df = np.asarray((counts > 0).sum(axis=0)).ravel()
        self.idf = np.log1p((len(texts) - df + .5) / (df + .5))
        matrix = counts.copy()
        row_norm = 1.5 * (1 - .75 + .75 * length / max(float(length.mean()), 1e-8))
        repeats = np.repeat(row_norm, np.diff(matrix.indptr))
        matrix.data = matrix.data * 2.5 / (matrix.data + repeats) * self.idf[matrix.indices]
        self.bm25 = matrix.astype(np.float32)
        print('[index] Build explicit TRAIN material -> Element/System/SpaceGroup/Motif bipartite graph.', flush=True)
        self.graph_encoder = CountVectorizer(analyzer=graph_nodes, binary=True, dtype=np.float32)
        incidence = self.graph_encoder.fit_transform(texts).tocsr()
        degree = np.asarray(incidence.sum(axis=0)).ravel()
        self.graph_idf = np.log1p(len(texts) / (1 + degree)).astype(np.float32)
        self.graph = normalize(incidence.multiply(self.graph_idf).tocsr()).astype(np.float32)
        self.graph_receipt = {'material_nodes': len(texts), 'feature_nodes': len(degree), 'edges': int(incidence.nnz),
                              'traversal': 'query-feature nodes -> incident TRAIN material nodes; IDF cosine weighting',
                              'label': 'Element-Motif Graph', 'not_claimed': 'community GraphRAG or bond geometry graph'}
        x = tabular(packets, vectors)
        self.structured = {}
        for prop in TARGETS:
            y = np.asarray(targets[prop], float)
            if y.shape != (len(packets),):
                raise ValueError('Training targets and input identities differ.')
            valid = np.isfinite(y)
            if not valid.any() or (prop == 'volume' and np.any(y[valid] <= 0)) or (prop == 'band_gap' and np.any(y[valid] < 0)):
                raise ValueError('Invalid genuine TRAIN target values: ' + prop)
            if prop == 'is_gap_direct' and set(np.unique(y[valid])) != {0., 1.}:
                raise ValueError('Both genuine binary training classes are required.')
            estimator = (LogisticRegression(C=1., solver='lbfgs', max_iter=2000, random_state=92026)
                         if prop == 'is_gap_direct' else Ridge(alpha=100., solver='lsqr', tol=1e-5))
            model = make_pipeline(StandardScaler(), estimator)
            print(f'[Structured TRAIN] {prop}: {valid.sum()} real labels, direct target units.', flush=True)
            with warnings.catch_warnings():
                warnings.simplefilter('error', ConvergenceWarning)
                model.fit(x[valid], y[valid])
            self.structured[prop] = model
        return self

    def batch(self, packets, vectors, hypothesis_vectors, baseline, properties):
        for r in packets:
            assert_packet(r)
            if r['material_id'] in self.id_set:
                raise ValueError('Query identity in TRAIN index.')
        texts = [r['masked_description'] for r in packets]
        q = np.asarray(vectors, dtype=np.float32)
        h = np.asarray(hypothesis_vectors, dtype=np.float32)
        semantic = self.vectors @ q.T
        hyde_score = .5 * semantic + .5 * (self.vectors @ h.T)
        lexical_query = self.lexical.transform(texts)
        lexical_query.data[:] = 1.
        lexical = (self.bm25 @ lexical_query.T).toarray()
        graph_query = normalize(self.graph_encoder.transform(texts).multiply(self.graph_idf).tocsr())
        if np.any(np.asarray(graph_query.getnnz(axis=1)).ravel() == 0):
            raise ValueError('No shared Element-Motif Graph evidence for a query; no fake Graph fallback.')
        graph_score = (self.graph @ graph_query.T).toarray()
        x = tabular(packets, q)
        structured = {p: (self.structured[p].predict_proba(x)[:, 1] if p == 'is_gap_direct'
                          else np.maximum(0., self.structured[p].predict(x))) for p in properties}
        output = []
        for j, r in enumerate(packets):
            sv, sl, sg, sh = semantic[:, j], lexical[:, j], graph_score[:, j], hyde_score[:, j]
            rv, rl, rg, rh = top(sv), top(sl), top(sg), top(sh)
            fused = np.zeros(len(sv), dtype=np.float32)
            fused[rv] += 1 / (60 + np.arange(1, len(rv) + 1))
            lexical_available = float(np.max(sl)) > 0
            if lexical_available:
                positive = rl[sl[rl] > 0]
                fused[positive] += 1 / (60 + np.arange(1, len(positive) + 1))
            # RRF contains ONLY actual BM25 and dense ranks; no graph/composition.
            orders = {'vector': (top(sv, len(sv)), sv), 'hybrid': (top(fused, len(fused)), fused),
                      'graph': (top(sg, len(sg)), sg), 'hyde': (top(sh, len(sh)), sh)}
            result = {}
            for prop in properties:
                result[prop] = {}
                for method, (order, score) in orders.items():
                    valid = np.isfinite(self.targets[prop][order])
                    if method == 'graph':
                        valid &= sg[order] > 0
                    if method == 'hybrid':
                        valid &= score[order] > 0
                    donor = order[valid][:8]
                    if not len(donor):
                        raise ValueError('No real TRAIN evidence: ' + method + '/' + prop)
                    values = self.targets[prop][donor]  # DIRECT labels; no scaling or residual
                    w = np.exp((score[donor] - score[donor[0]]) / .1)
                    prediction = float(np.average(values, weights=w))
                    result[prop][method] = {'prediction': prediction,
                        'confidence': [float(sv[donor].mean()), float(score[donor].mean()),
                                       float(values.std()), float(len(donor)), float(lexical_available)],
                        'neighbor_ids': self.ids[donor].tolist()}
                for name, value in (('llmprop', baseline[prop][j]), ('structured', structured[prop][j])):
                    result[prop][name] = {'prediction': float(value), 'confidence': [0., 0., 0., 0., 0.], 'neighbor_ids': []}
            output.append(result)
        return output


def gate_features(packet, query):
    p, d = packet['predictions'], packet['confidence']
    if p.ndim != 2 or p.shape[1] != 6 or d.shape != (len(p), 6, 5):
        raise ValueError('Expert contract mismatch.')
    # All query features are deterministic functions of common masked input.
    x = np.column_stack((query, p, d.reshape(len(p), -1), p.std(axis=1), np.ptp(p, axis=1)))
    if not np.isfinite(x).all():
        raise ValueError('Missing expert or nonfinite gate input, no baseline substitution.')
    return x


class CrystalRouter:
    def fit(self, validation, guard, prop):
        # Main model ALWAYS per-crystal selection; static variants remain controls.
        xv, xg = gate_features(validation, validation['query']), gate_features(guard, guard['query'])
        p, y = validation['predictions'], validation['labels']
        loss = (p - y[:, None]) ** 2 if prop == 'is_gap_direct' else np.abs(p - y[:, None])
        self.fixed = int(loss.mean(axis=0).argmin())
        groups = validation['groups']
        n_splits = min(5, len(set(groups)))
        if n_splits < 2:
            raise ValueError('Not enough visible composition groups for group CV.')
        candidates = []
        for leaf in (8, 24):
            oof = np.empty_like(loss)
            for train, hold in GroupKFold(n_splits).split(xv, y, groups):
                model = ExtraTreesRegressor(n_estimators=96, min_samples_leaf=leaf, n_jobs=1, random_state=92026)
                model.fit(xv[train], loss[train])
                oof[hold] = model.predict(xv[hold])
            validation_loss = float(loss[np.arange(len(y)), oof.argmin(axis=1)].mean())
            model = ExtraTreesRegressor(n_estimators=96, min_samples_leaf=leaf, n_jobs=1, random_state=92026)
            model.fit(xv, loss)
            route = model.predict(xg).argmin(axis=1)
            pred = guard['predictions'][np.arange(len(route)), route]
            gy = guard['labels']
            guard_loss = float(np.mean((pred - gy) ** 2 if prop == 'is_gap_direct' else np.abs(pred - gy)))
            candidates.append((guard_loss, validation_loss, leaf, model))
        guard_loss, val_loss, leaf, self.model = min(candidates, key=lambda c: c[:3])
        self.development_ids = set(validation['ids']) | set(guard['ids'])
        self.receipt = {'target': prop, 'leaf': leaf, 'validation_group_oof_loss': val_loss,
                        'guard_loss': guard_loss, 'main_model': 'per_crystal_hard_selection',
                        'best_fixed_control': EXPERTS[self.fixed], 'static_control': 'uniform_six_experts',
                        'selection_metric': 'Brier' if prop == 'is_gap_direct' else 'MAE',
                        'global_best_fixed_or_static_replacement': False}
        return self

    def predict(self, packet, query, ids, development=False):
        if not development and self.development_ids.intersection(ids):
            raise ValueError('Evaluation identity overlaps development.')
        route = self.model.predict(gate_features(packet, query)).argmin(axis=1)
        return packet['predictions'][np.arange(len(route)), route], np.array([EXPERTS[i] for i in route])
