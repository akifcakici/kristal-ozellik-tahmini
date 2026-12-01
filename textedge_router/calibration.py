from dataclasses import dataclass
from math import comb
from .policy import Intent, Method


@dataclass(frozen=True)
class CalibrationCase:
    material_id: str
    intent: Intent
    correct: dict[Method, bool]


@dataclass(frozen=True)
class CalibrationDecision:
    selected: Method
    activated: bool
    wins: int = 0
    losses: int = 0
    p_value: float = 1.0


def exact_one_sided_sign_test(wins, losses):
    n = wins + losses
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2 ** n if n else 1.0


def fit_intent_policy(cases, *, baseline_by_intent, candidates_by_intent, alpha=0.05):
    decisions = {}
    comparisons = max(1, sum(len(v) for v in candidates_by_intent.values()))
    for intent, baseline in baseline_by_intent.items():
        group = [c for c in cases if c.intent == intent]
        best = CalibrationDecision(baseline, False)
        for candidate in candidates_by_intent.get(intent, ()):
            wins = sum(c.correct.get(candidate, False) and not c.correct.get(baseline, False) for c in group)
            losses = sum(c.correct.get(baseline, False) and not c.correct.get(candidate, False) for c in group)
            p = exact_one_sided_sign_test(wins, losses)
            if wins > losses and p < alpha / comparisons and wins - losses > best.wins - best.losses:
                best = CalibrationDecision(candidate, True, wins, losses, p)
        decisions[intent] = best
    return decisions


def assert_validation_non_regression(decisions):
    if any(d.activated and (d.wins <= d.losses or d.p_value >= 0.05) for d in decisions.values()):
        raise ValueError('Unsupported challenger')
