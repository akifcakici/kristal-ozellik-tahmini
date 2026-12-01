from collections import defaultdict


def property_from_question(question):
    text = question.lower().replace(' ', '_').replace('-', '_')
    for prop in ('is_gap_direct', 'volume', 'band_gap'):
        if prop in text: return prop
    return 'band_gap'


def weighted_reciprocal_rank_fusion(rankings, weights, k=60):
    if len(rankings) != len(weights) or any(w < 0 for w in weights): raise ValueError('Invalid RRF weights')
    scores = defaultdict(float)
    for ranking, weight in zip(rankings, weights):
        for position, key in enumerate(dict.fromkeys(ranking),1): scores[key] += weight / (k + position)
    return sorted(scores, key=lambda key:(-scores[key],key))


def reciprocal_rank_fusion(*rankings, k=60):
    return weighted_reciprocal_rank_fusion(rankings, [1.] * len(rankings), k)
