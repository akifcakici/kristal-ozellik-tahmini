"""Synthetic unit fixtures only, not research measurements."""
import numpy as np
import pytest

import gain_calibration_research as study
from expert_selection.test_policy import fixture
from expert_selection import policy


def test_fit_calibration_guard_are_disjoint_in_composition():
    b = fixture(); partitions = study.split_three(b)
    assert sorted(np.concatenate(partitions).tolist()) == list(range(len(b['y'])))
    sets = [set(b['groups'][p]) for p in partitions]
    assert all(not sets[i] & sets[j] for i, j in ((0, 1), (0, 2), (1, 2)))


def test_gain_basis_remains_within_genuine_expert_prediction_range():
    rng = np.random.default_rng(8)
    p = rng.uniform(0, 5, (20, 6)); anchor = p[:, 2]
    basis = study.gain_basis(p, anchor, rng.normal(size=(20, 12)), .2)
    assert np.isfinite(basis).all()
    assert np.all(basis >= p.min(axis=1)[:, None]-1e-12)
    assert np.all(basis <= p.max(axis=1)[:, None]+1e-12)


def test_even_disabled_model_rejects_label_or_source_payload():
    b = fixture()
    q = study.CalibratedGain(np.eye(6)[0], None, .2, None, np.eye(6)[0], False)
    for k in ('y','domain','ids','groups'):
        with pytest.raises(ValueError, match='label-free'):
            q.predict({**policy.inputs(b), k:b[k]})
    np.testing.assert_array_equal(q.predict(policy.inputs(b)), b['p'][:, 0])
