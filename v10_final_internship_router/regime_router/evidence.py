"""Recover actual volume calibration neighbors from frozen vectors and indexes."""
import sqlite3
from pathlib import Path
import json
import joblib
import numpy as np
from .. import pipeline as v
from ..heads import metadata, matching

def evidence(out, ctx, prep):
    path = out / 'calibration_evidence.npz'
    if path.exists() and Path(str(path)+'.json').exists():
        return v.checked_npz(path, ctx)
    protocol, vctx, data, _, _ = v.sources()
    print('[volume evidence] Recover actual calibration neighbors from existing indexes and vectors.', flush=True)
    blind, raw, sig = v.calibration_inputs()
    ids = set(blind.material_id)
    mp = v.V9 / 'models/pure_train_experts.joblib'
    receipt = v.read(str(mp)+'.json')
    v.require_hash(mp, receipt['sha256'])
    model = joblib.load(mp, mmap_mode='r')
    index, meta, text, *_ = v.load_train(data['train'], model, ids, ids, set())
    pool, audit = v.compatible_donors(model, blind, raw, text, index, meta)
    if audit != prep['train_volume_calibration']:
        raise ValueError('Calibration donor pool differs from frozen V10.')
    outmap = {}
    db = sqlite3.connect((v.V9 / 'masked_hyde.sqlite3').as_uri()+'?mode=ro', uri=True)
    try:
        for name in prep['cohorts']:
            spec = data[name]
            v.verify_baseline_checkpoint(name, sig)
            v.require_hash(spec['packet_path'], spec['packet_sha256'])
            rows = [json.loads(line) for line in Path(spec['packet_path']).read_text(encoding='utf8').splitlines()]
            b = v.checked_npz(v.OUT / 'prepared' / (name+'.npz'), prep['context'])
            if [r['material_id'] for r in rows] != b['ids'].tolist():
                raise ValueError('Calibration evidence row order differs.')
            texts = [r['masked_description'] for r in rows]
            q = v.vectors(name+'_query', texts, vctx, receipt)
            h = v.vectors(name+'_STRICT_hyde', v.cached_hypotheses(db, rows, protocol['qwen_digest']), vctx, receipt)
            ev = np.zeros((len(rows),4))
            for j in range(0,len(rows),64):
                end = j+64
                sims = pool.dense @ q[j:end].T
                for k, arms in enumerate(pool.retrieve(texts[j:end],q[j:end],h[j:end])):
                    qm = metadata(rows[j+k])
                    for a, ix in enumerate(arms):
                        if len(ix):
                            ds = [pool.meta[i] for i in ix]
                            overlap,_ = matching(qm,ds)
                            exact = np.array([bool(qm.frac and qm.space and qm.group==r.group and qm.space==r.space) for r in ds])
                            # Same donor must provide both similarity and chemical match.
                            ev[j+k,a] = np.max(np.clip(sims[ix,k],0,1)*np.where(exact,1.,.7*overlap))
            outmap[name] = ev
    finally:
        db.close()
    v.commit_npz(path,ctx,**outmap)
    return outmap
