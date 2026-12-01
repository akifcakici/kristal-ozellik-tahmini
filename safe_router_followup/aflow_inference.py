"""Make AFLOW blind expert packets with the existing V9/V10 models only."""
from pathlib import Path
from unittest.mock import patch
import gc

import joblib
import numpy as np
from scipy.special import expit

from v9_pure_equal_router.common import ROOT, TARGETS, EXPERTS, checked_npz, commit_npz, key, read, save, sha, verify
from v9_pure_equal_router import baseline_refresh, embedding, hyde
from v9_pure_equal_router.inputs import Canonicalizer
from v10_final_internship_router import pipeline as v
from v10_final_internship_router.heads import metadata, matching
from .aflow_acquire import OUT

MODEL=v.V9/'models/pure_train_experts.joblib'
PUBLIC=ROOT/'results/real_research/textedge_public'


def checkpoints():
    result={}
    for t in TARGETS:
        path=PUBLIC/f'llmprop_validation_{t}_raw.csv'
        meta=read(str(path)+'.manifest.json')
        signature=read(str(path)+'.jsonl.manifest.json')
        if meta['checkpoint_sha256']!=signature['checkpoint_sha256'] or meta.get('synthetic') is not False:
            raise ValueError('Official checkpoint provenance differs: '+t)
        result[t]=meta
    return result


def pins():
    from v9_pure_equal_router.pipeline import config
    config()  # validate official shared tokenizer, stopwords and approved V9 repair
    model_receipt=read(str(MODEL)+'.json')
    expected={str(MODEL):model_receipt['sha256']}
    expected.update({m['checkpoint']:m['checkpoint_sha256'] for m in checkpoints().values()})
    verify(expected)
    files=[*Path(__file__).parent.glob('*.py'),v.V9/'protocol.json',Path(str(MODEL)+'.json'),
           Path(v.__file__),ROOT/'v10_final_internship_router/heads.py',v.NORMALIZER,
           v.RAW,v.BLIND,Path(str(v.RAW)+'.manifest.json'),Path(str(v.RAW)+'.jsonl.manifest.json'),
           v.OUT/'prepared/complete.json',ROOT/'final_v7_statistics.py',ROOT/'publication_metrics.py',
           ROOT/'publication_integrity.py',ROOT/'jarvis_quota_selection.py']
    expected.update({str(p):sha(p) for p in sorted(files)})
    return expected


def pool_evidence(rows,pool,q,h):
    out=np.zeros((len(rows),4))
    for start in range(0,len(rows),64):
        stop=start+64
        sim=pool.dense @ q[start:stop].T
        texts=[r['masked_description'] for r in rows[start:stop]]
        for j,arms in enumerate(pool.retrieve(texts,q[start:stop],h[start:stop])):
            query=metadata(rows[start+j])
            for a,ix in enumerate(arms):
                if len(ix):
                    donors=[pool.meta[i] for i in ix]
                    overlap,_=matching(query,donors)
                    exact=np.array([bool(query.frac and query.space and query.group==d.group and query.space==d.space)
                                    for d in donors])
                    out[start+j,a]=np.max(np.clip(sim[ix,j],0,1)*np.where(exact,1.,.7*overlap))
    return out


def make_packet(role, plan, expected_pins):
    dir=OUT/'inference'
    path=dir/f'{role}.npz'
    context=key({'input_lock':sha(OUT/'cohorts_blind.json'),'role':role,'pins':expected_pins})
    if path.exists():
        checked_npz(path,context)
        print('[cache] AFLOW expert packet:',role,flush=True)
        return
    rows=[r['packet'] for r in plan['cohorts'][role]]
    ids=np.asarray([r['material_id'] for r in rows])
    texts=[r['masked_description'] for r in rows]
    canonical=Canonicalizer()
    protocol=read(v.V9/'protocol.json')
    if hyde.digest()!=protocol['qwen_digest']:
        raise ValueError('Local Qwen model differs from frozen V9.')
    # Redirect only cache destinations, never expert algorithms or inputs.
    with patch.object(hyde,'OUT',dir):
        hypotheses=hyde.generate(rows,canonical,protocol['qwen_digest'],protocol['hyde_batch'])
    embed=embedding.Embedder(protocol['embedding_batch'])
    if embed.sources!=read(str(MODEL)+'.json')['embedding_sources']:
        raise ValueError('MiniLM weights differ from the original index.')
    with patch.object(embedding,'OUT',dir):
        dense=embed.cached(role+'_query',texts,context)
        hdense=embed.cached(role+'_hyde',hypotheses,context)
    del embed
    gc.collect()
    norm=read(v.NORMALIZER)['normalizers']
    base={}
    for t,m in checkpoints().items():
        with patch.object(baseline_refresh,'OUT',dir):
            raw=baseline_refresh.refresh(role,t,rows,m,m['checkpoint_sha256'],{})
        x=np.array([raw[i] for i in ids],float)
        base[t]=expit(x) if t=='is_gap_direct' else x*norm[t]['scale']+norm[t]['offset']
    model=joblib.load(MODEL,mmap_mode='r')
    records=[]
    for start in range(0,len(rows),32):
        part=dir/'rows'/role/f'{start:06d}.json'
        stop=start+32
        if part.exists():
            old=read(part)
            if old['context']!=context or old['record_key']!=key(old['records']):
                raise ValueError('Expert checkpoint changed.')
            records.extend(old['records'])
            continue
        z=model.batch(rows[start:stop],dense[start:stop],hdense[start:stop],
                      {t:a[start:stop] for t,a in base.items()},TARGETS)
        save(part,{'context':context,'records':z,'record_key':key(z)})
        records.extend(z)
        print('[AFLOW experts]',role,min(stop,len(rows)),len(rows),flush=True)
    if len(records)!=len(rows):
        raise ValueError('AFLOW expert record count differs.')
    b={'ids':ids,'groups':np.array([r['composition_group'] for r in rows])}
    donors={}
    wanted=set()
    for t in TARGETS:
        b[t+'_predictions']=np.array([[r[t][e]['prediction'] for e in EXPERTS] for r in records])
        b[t+'_confidence']=np.array([[r[t][e]['confidence'] for e in EXPERTS] for r in records])
        donors[t]=[[r[t][e]['neighbor_ids'] for e in EXPERTS[1:5]] for r in records]
        wanted.update(i for z in donors[t] for arm in z for i in arm)
    blind,raw,_=v.calibration_inputs()
    cal_ids=set(blind.material_id)
    train=read(v.V9/'inputs/manifest.json')['datasets']['train']
    index,meta,text,groups,elements,stress=v.load_train(train,model,wanted|cal_ids,cal_ids,set(ids))
    pool,coverage=v.compatible_donors(model,blind,raw,text,index,meta)
    if coverage!=read(v.OUT/'prepared/complete.json')['train_volume_calibration']:
        raise ValueError('AFLOW calibration donor pool differs from V10.')
    packet=v.prepare_block((b,rows,donors,None),pool,model,meta,index,groups,elements,stress,dense,hdense)
    packet['calibration_evidence']=pool_evidence(rows,pool,dense,hdense)
    packet['groups']=np.array([item['source_group'] for item in plan['cohorts'][role]])
    verify(expected_pins)
    commit_npz(path,context,**packet)
    print('[lock] Expert packet saved:',path,flush=True)


def load_packet(role,expected_pins):
    ctx=key({'input_lock':sha(OUT/'cohorts_blind.json'),'role':role,'pins':expected_pins})
    return checked_npz(OUT/'inference'/f'{role}.npz',ctx)
