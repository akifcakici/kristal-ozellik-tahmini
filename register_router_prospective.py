"""Freeze one pre-declared band-gap challenger, before collecting a new test set."""
from pathlib import Path
import sqlite3
from contextlib import closing

from filelock import FileLock
import joblib
import numpy as np
from threadpoolctl import threadpool_limits

import router_transfer_benchmark as tr
import aflow_rest_safe_router as rest
from safe_router_followup import run
from v9_pure_equal_router.common import ROOT, read, save, sha, verify, key

OUT = ROOT/'results/real_research/router_prospective_bandgap'
SEED = 'frozen-band-gap-prospective-01'
QUOTA = {'train_formula_seen':200,'train_formula_unseen':200}


def prior_exposures():
    catalog_file=tr.AFROOT/'archive_inventory.json'
    catalog=read(catalog_file)
    if key(catalog['entries'])!=catalog['catalog_key']:
        raise ValueError('Archive inventory snapshot changed.')
    decisions=tr.AFROOT/'input_checkpoints.sqlite3'
    with closing(sqlite3.connect(decisions.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        rest_paths={p for (p,) in db.execute('select entry from decisions')}
    old=rest.PRIOR
    pages=sorted((old/'pages').glob('*.json'))
    legacy_ids,legacy_paths,_=rest.prior_exposure(pages,old/'input_checkpoints.sqlite3')
    excluded=rest_paths|legacy_paths
    if not excluded <= set(catalog['entries']):
        # Keep aliases excluded by identity; they need not occur in the snapshot.
        print('[register] Some legacy paths are aliases outside the current inventory.',flush=True)
    ordered=sorted(set(catalog['entries'])-excluded,key=lambda x:(key([SEED,x]),x))
    if len(ordered)<sum(QUOTA.values()):
        raise ValueError('Too few paths left in registered inventory.')
    return {'ordered_paths':ordered,'excluded_paths':sorted(excluded),
            'legacy_ids':sorted(legacy_ids),'catalog_key':catalog['catalog_key'],
            'source':catalog['source'],'inventory_sha256':sha(catalog_file),
            'rest_decisions_sha256':sha(decisions)}


def write_status(state):
    out=OUT/'registration_status.json'
    if out.exists() and read(out)!=state:
        raise ValueError('Prospective registration status already exists.')
    if not out.exists():save(out,state)
    print(out,flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (FileLock(str(OUT/'run.lock'),timeout=0),
          FileLock(str(rest.PRIOR/'study.lock'),timeout=0),
          FileLock(str(tr.AFROOT/'study.lock'),timeout=0),threadpool_limits(limits=4)):
        evaluation=tr.OUT/'evaluation.json'
        source_protocol=tr.OUT/'protocol.json'
        dev=read(evaluation)
        if dev['protocol_sha256']!=sha(source_protocol):raise ValueError('Development receipt mismatch.')
        verify(read(source_protocol)['pins'])
        if (OUT/'registration_status.json').exists():
            state=read(OUT/'registration_status.json')
            verify(state['artifacts'])
            print('[cache]',state['status'],OUT,flush=True)
            return
        dataset,reg,load,pins=run.source_inputs()
        afe=read(tr.AF/'evaluation.json')
        b=tr.build(dataset,reg,load,afe)['band_gap']
        selected,preferred,guard=tr.guard_choice(b,'band_gap')
        protocol={'scope':'New AFLOW structures from a fixed archive inventory. No final labels have been requested.',
                  'question':'Can crystal-dependent routing reduce band-gap MAE relative to both frozen LLM-Prop and the same experts combined statically?',
                  'target':'band_gap','test_quota':QUOTA,'max_paths':16000,'order_seed':SEED,
                  'eligibility':[
                      'Exclude all prior AFLUX and REST paths and IDs, including exposure probes.',
                      'Exclude known MP/JARVIS/AFLOW structures and all development composition groups.',
                      'Determine seen/unseen using the true reduced composition and full 125098 TRAIN registry.',
                      'Inspect no band-gap values or positive/zero class for cohort selection.',
                      'Lock both comparison outputs and router outputs before any band-gap value request.',
                      'If a quota cannot be reached, report that the registered design was not completed.'],
                  'comparators':['LLM-Prop','trained static mixture of the same experts'],
                  'primary':'Paired band-gap MAE, aggregate over the two balanced strata. Require positive lower bounds against both comparators.',
                  'statistics':'10,000 composition-cluster bootstrap draws; one-sided Bonferroni .025 lower bound per comparator. Two strata descriptive.',
                  'development_n':len(b['ids']),'development_source_counts':{
                      str(n):int((b['domain']==n).sum()) for n in np.unique(b['domain'])},
                  'development_receipt_sha256':sha(source_protocol),'development_evaluation_sha256':sha(evaluation),
                  'code_pins':{**pins,**{str(Path(m.__file__)):sha(m.__file__) for m in
                             (tr,rest,tr.static_fit)},str(Path(__file__)):sha(__file__)},
                  'selected_gate':selected,'unvetted_guard_option':preferred,'development_guard':guard}
        protocol['selected_gate']=list(selected) if selected is not None else None
        protocol['unvetted_guard_option']=list(preferred)
        f=OUT/'protocol.json'
        if f.exists() and read(f)!=protocol:raise ValueError('Prospective protocol changed.')
        if not f.exists():save(f,protocol)
        if selected is None:
            write_status({'status':'blocked_by_development_guard','artifacts':{str(f):sha(f)},
                          'test_inputs_requested':False,'test_labels_opened':False})
            return
        model=tr.train(b,'band_gap')
        p=OUT/'frozen_router.joblib';tmp=p.with_suffix('.tmp')
        joblib.dump({'policy':model,'selection':selected,'target':'band_gap','protocol_sha256':sha(f)},tmp,compress=3)
        tmp.replace(p)
        inv=prior_exposures()
        # Source ID and reduced composition lists are for screening, not model inputs.
        inv['development_compositions']=sorted(set(b['groups'].tolist()))
        inv['development_ids']=sorted(set(b['ids'].tolist()))
        inventory=OUT/'candidate_plan.json'
        save(inventory,inv)
        write_status({'status':'policy_and_candidate_order_frozen','artifacts':{
            str(x):sha(x) for x in (f,p,inventory)},'test_inputs_requested':False,'test_labels_opened':False,
            'registered_candidate_paths':len(inv['ordered_paths']),'excluded_paths':len(inv['excluded_paths'])})


if __name__=='__main__':
    main()
