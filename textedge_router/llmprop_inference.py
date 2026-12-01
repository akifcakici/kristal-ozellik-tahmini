"""Explicit mock or external adapter. Never silently replace a real checkpoint."""
import argparse
import hashlib
import importlib
import os
import numpy as np
import pandas as pd
from .common import PROPERTIES,read_rows,write_csv,blind_features
from .composition import fractional_composition


def mock_value(formula,description,property_name):
    c=fractional_composition(formula)
    stable=int(hashlib.sha256((formula+'|'+description).encode()).hexdigest()[:8],16)/0xffffffff
    if property_name=='band_gap': return 0.2+3*c.get('O',0)+2*c.get('F',0)+0.3*stable
    if property_name=='volume': return 40+110*len(c)+70*stable
    if property_name=='is_gap_direct': return 0.15+0.65*stable
    raise ValueError(property_name)


def predict_rows(rows,property_name,*,backend,adapter=None,checkpoint=None):
    if os.environ.get('TEXTEDGE_PUBLICATION_MODE')=='1':
        raise ValueError('Use the verified official_llmprop loader in publication mode, not this demo/adapter entry point')
    inputs=blind_features(rows)
    if backend=='mock': values=[mock_value(r.formula,r.description,property_name) for r in inputs.itertuples()]
    elif backend=='adapter':
        if not adapter or ':' not in adapter: raise ValueError('Use --adapter module:function for the real backend')
        module,function=adapter.split(':',1)
        values=getattr(importlib.import_module(module),function)(inputs.to_dict('records'),property_name,checkpoint)
    else: raise ValueError('Explicit --backend mock or adapter required; official weights are unavailable')
    values=np.asarray(values,dtype=float)
    if values.shape!=(len(rows),) or not np.isfinite(values).all(): raise ValueError('Invalid model adapter output')
    if property_name=='is_gap_direct' and ((values<0)|(values>1)).any(): raise ValueError('Classification predictions must be probabilities')
    return pd.DataFrame({'material_id':rows.material_id,f'prediction_{property_name}':values})


def main():
    p=argparse.ArgumentParser();p.add_argument('--evaluation',required=True);p.add_argument('--output',required=True)
    p.add_argument('--property',choices=PROPERTIES,required=True);p.add_argument('--backend',choices=('mock','adapter'),required=True)
    p.add_argument('--adapter');p.add_argument('--checkpoint');p.add_argument('--llmprop-root');p.add_argument('--train')
    p.add_argument('--normalization');p.add_argument('--batch-size',type=int,default=16);p.add_argument('--evaluation-split');a=p.parse_args()
    write_csv(predict_rows(read_rows(a.evaluation),a.property,backend=a.backend,adapter=a.adapter,checkpoint=a.checkpoint),
              a.output,backend=a.backend,synthetic=a.backend=='mock',official_checkpoint_verified=False)


if __name__=='__main__':main()
