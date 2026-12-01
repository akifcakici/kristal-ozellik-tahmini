"""Paired metrics; missing labels and single-class AUC are explicit."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error,roc_auc_score
from .common import PROPERTIES,numeric


def metric(y,pred,prop):
    return float(roc_auc_score(y,pred)) if prop=='is_gap_direct' else float(mean_absolute_error(y,pred))


def improvement(y,baseline,challenger,prop):
    a,b=metric(y,baseline,prop),metric(y,challenger,prop)
    return b-a if prop=='is_gap_direct' else a-b


def paired_report(y,baseline,challenger,prop,iterations=400,seed=17):
    y=np.asarray(y,dtype=float);a=np.asarray(baseline,dtype=float);b=np.asarray(challenger,dtype=float)
    mask=np.isfinite(y)&np.isfinite(a)&np.isfinite(b);y,a,b=y[mask],a[mask],b[mask]
    if not len(y) or (prop=='is_gap_direct' and len(np.unique(y))<2):
        return {'rows':len(y),'safe_baseline':None,'five_expert_router':None,'improvement':None,
                'improvement_ci95':None,'status':'insufficient_labels_or_classes'}
    rng=np.random.default_rng(seed);gains=[]
    for _ in range(iterations):
        ix=rng.integers(0,len(y),len(y))
        if prop=='is_gap_direct' and len(np.unique(y[ix]))<2:continue
        gains.append(improvement(y[ix],a[ix],b[ix],prop))
    ci=np.quantile(gains,[.025,.975]).tolist() if gains else None
    return {'rows':len(y),'safe_baseline':metric(y,a,prop),'five_expert_router':metric(y,b,prop),
            'improvement':improvement(y,a,b,prop),'improvement_ci95':ci,
            'metric':'roc_auc' if prop=='is_gap_direct' else 'mae',
            'llmprop':metric(y,a,prop),'router':metric(y,b,prop),'status':'complete'}


def evaluate_frame(df):
    return {prop:paired_report(numeric(df[f'expected_{prop}']),numeric(df[f'safe_baseline_{prop}']),
                              numeric(df[f'router_{prop}']),prop) for prop in PROPERTIES}
