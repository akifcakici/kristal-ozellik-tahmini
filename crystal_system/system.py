from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import normalize

from expert_selection import policy
from v9_pure_equal_router.inputs import assert_packet


def graph_predictions(index, packets):
    """Exact frozen Element-Motif Graph arm; no dense or HyDE inputs required."""
    for packet in packets:
        assert_packet(packet)
        if packet['material_id'] in index.id_set: raise ValueError('Query identity belongs to TRAIN.')
    query = normalize(index.graph_encoder.transform([p['masked_description'] for p in packets]).multiply(index.graph_idf).tocsr())
    if np.any(np.asarray(query.getnnz(axis=1)).ravel() == 0): raise ValueError('No shared graph evidence.')
    score = (index.graph@query.T).toarray()
    result = []
    truth = index.targets['is_gap_direct']
    for j in range(len(packets)):
        values = score[:, j]
        eligible = np.flatnonzero(np.isfinite(truth) & (values > 0))
        donor = eligible[np.lexsort((eligible, -values[eligible]))][:8]
        if not len(donor): raise ValueError('No real TRAIN graph donors.')
        weight = np.exp((values[donor]-values[donor[0]])/.1)
        result.append(float(np.average(truth[donor], weights=weight)))
    return np.array(result)


@dataclass
class CrystalSystem:
    volume_model: object
    volume_method: str
    band_gap_model: object
    direct_calibration: object
    direct_threshold: float

    def predict_direct(self, graph_probability):
        p = np.asarray(graph_probability, float)
        if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError('Expected finite graph probabilities in [0, 1].')
        probability = self.direct_calibration.predict(p)
        return probability, probability >= self.direct_threshold

    def predict(self, inputs):
        if set(inputs) != {'volume', 'band_gap', 'is_gap_direct'}: raise ValueError('All three property inputs are required.')
        for value in inputs.values(): policy.validate_inputs(value)
        if len({len(value['p']) for value in inputs.values()}) != 1: raise ValueError('Property batch sizes differ.')
        volume, _ = self.volume_model.predict(inputs['volume'])
        direct, decision = self.predict_direct(inputs['is_gap_direct']['p'][:, policy.EXPERTS.index('graph')])
        return {'volume': volume[self.volume_method], 'band_gap': self.band_gap_model.predict(inputs['band_gap']),
                'is_gap_direct_probability': direct, 'is_gap_direct': decision}
