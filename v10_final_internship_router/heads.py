"""Train-only neighbor heads; all matching metadata comes from masked text."""
from dataclasses import dataclass
import re

import numpy as np
from sklearn.preprocessing import normalize

from v9_pure_equal_router.inputs import MOTIFS, SYSTEMS

ARMS = ('vector', 'hybrid', 'graph', 'hyde')
VOLUME_HEADS = ('v9_direct', 'matched_direct', 'neighbor_additive', 'neighbor_log_ratio',
                'log_ratio_plus_direct', 'damped_log_ratio')
OTHER_HEADS = ('v9_direct', 'matched_direct', 'half_matched_half_llmprop', 'three_quarters_matched')
SPACE = re.compile(r'([^\s,.;]{1,24})\s+space\s+group\b', re.I)
MOTIF = re.compile('|'.join(map(re.escape, MOTIFS)), re.I)


def fractions(group):
    if group == 'unknown_formula':
        return {}
    counts = {e: int(n) for e, n in (s.split(':') for s in group.split('|'))}
    total = sum(counts.values())
    return {e: n / total for e, n in counts.items()}


def element_set(group):
    return '' if group == 'unknown_formula' else '|'.join(s.split(':')[0] for s in group.split('|'))


@dataclass
class TextMeta:
    group: str
    frac: dict
    system: str
    space: str


def metadata(row):
    text = row['masked_description']
    low = text.lower()
    match = SPACE.search(text)
    return TextMeta(row['composition_group'], fractions(row['composition_group']),
                    next((s for s in SYSTEMS if re.search(r'\b' + s + r'\b', low)), ''),
                    match.group(1).lower() if match else '')


def matching(q, donors):
    overlaps = []
    boosts = []
    for d in donors:
        # Histogram intersection of reduced elemental fractions, in [0,1].
        overlap = sum(min(v, d.frac.get(e, 0.)) for e, v in q.frac.items())
        same_formula = bool(q.frac and q.group == d.group)
        same_system = bool(q.system and q.system == d.system)
        same_space = bool(q.space and q.space == d.space)
        overlaps.append(overlap)
        boosts.append(1.25 * overlap + .75 * same_formula + .35 * same_system + .55 * same_space)
    return np.asarray(overlaps), np.asarray(boosts)


def weights(q, donors):
    overlap, boost = matching(q, donors)
    # Original channel ranking remains part of each weight. No inter-channel
    # mixing here, and chemical matching is not part of Hybrid's RRF.
    log_w = boost - .75 * np.log(np.arange(1, len(donors) + 1))
    w = np.exp(log_w - log_w.max())
    return w / w.sum(), float(overlap.max())


def ranks(values, k, positive=False):
    k = min(k, len(values))
    if k == 0:
        return np.empty(0, dtype=int)
    # Stable TRAIN index tie-break, including ties straddling the cut-off.
    cutoff = np.partition(values, len(values) - k)[len(values) - k]
    above = np.flatnonzero(values > cutoff)
    tied = np.flatnonzero(values == cutoff)[:k - len(above)]
    result = np.r_[above, tied]
    result = result[np.lexsort((result, -values[result]))]
    return result[values[result] > 0] if positive else result


class VolumeCalibration:
    def __init__(self, model, indices, targets, official, meta):
        self.indices = np.asarray(indices, int)
        self.dense = np.asarray(model.vectors[self.indices], dtype=np.float32, order='C')
        self.lexical = model.lexical
        self.bm25 = model.bm25[self.indices]
        self.graph_encoder, self.graph_idf = model.graph_encoder, model.graph_idf
        self.graph = model.graph[self.indices]
        self.meta = [meta[str(model.ids[i])] for i in self.indices]
        log = np.log(targets / official)
        residual = targets - official
        self.log = np.clip(log, *np.quantile(log, [.02, .98]))
        self.residual = np.clip(residual, *np.quantile(residual, [.02, .98]))
        self.global_log = float(np.median(self.log))

    def retrieve(self, texts, qvec, hvec):
        """Reretrieve only within genuine token-compatible calibration donors."""
        semantic = self.dense @ qvec.T
        hyde = .5 * semantic + .5 * (self.dense @ hvec.T)
        tokens = self.lexical.transform(texts)
        tokens.data[:] = 1.
        bm25 = (self.bm25 @ tokens.T).toarray()
        graph_nodes = normalize(self.graph_encoder.transform(texts).multiply(self.graph_idf).tocsr())
        graph = (self.graph @ graph_nodes.T).toarray()
        for i in range(len(texts)):
            vector = ranks(semantic[:, i], 128)
            lexical = ranks(bm25[:, i], 128, positive=True)
            fusion = np.zeros(len(self.indices))
            for ix in (vector, lexical):
                fusion[ix] += 1 / (60 + np.arange(1, len(ix) + 1))
            yield (vector[:24], ranks(fusion, 24, positive=True),
                   ranks(graph[:, i], 24, positive=True), ranks(hyde[:, i], 24))

    def corrections(self, base, q, selected, direct):
        if not len(selected):
            # Explicit no-residual-evidence case: keep this arm's real direct
            # prediction, with ESS=0 in the gate and the coverage report.
            return (direct, direct, direct, direct), 0.
        w, _ = weights(q, [self.meta[i] for i in selected])
        ess = float(1 / (w @ w))
        strength = ess / (ess + 4.)
        b = max(float(base), 1.)
        add = max(1., b + strength * (w @ self.residual[selected]))
        ratio = b * np.exp(strength * (w @ self.log[selected]))
        return (add, ratio, .8 * ratio + .2 * direct, .5 * b + .5 * ratio), ess
