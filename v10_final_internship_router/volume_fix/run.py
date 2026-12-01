from pathlib import Path
from filelock import FileLock
from threadpoolctl import threadpool_limits
import numpy as np
from v9_pure_equal_router.common import checked_npz, commit_npz, key, read, save, sha, verify
from ..pipeline import V9, targets
from ..router import predict, balanced_risk
from .scoring import score

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'artifacts'
REG = ROOT / 'regime_router/artifacts'
OUT = Path(__file__).resolve().parent / 'artifacts'

def volume(b, ev, original, cuts):
    experts, legacy, _, routes = predict(original,b,'volume')
    base = experts[:,0]
    rows = np.arange(len(base))
    # Frozen full-index top-8 confidence and the existing composition/symmetry-
    # weighted direct heads. No synthetic full-index LLM-Prop residual.
    sim = b['volume_confidence'][:,1:5,0]
    spread = b['volume_confidence'][:,1:5,2]
    overlap = b['volume_support'][:,::2]
    high = np.clip(sim,0,1)*overlap/(1+spread/np.maximum(abs(base[:,None]),1.))
    arm = high.argmax(axis=1)
    direct = b['volume_heads'][rows,arm,1]
    shifted = np.isin(b['regimes'],[1,2,3,4,5])
    near = ev[rows,np.maximum(routes-1,0)]
    allow = (routes>0) & (near>0) & (near >= np.where(shifted,cuts[1],cuts[0]))
    use_full = ~allow & shifted & (high[rows,arm]>0) & (high[rows,arm]>=cuts[2])
    # Full-index correction is a bounded step toward a genuine matched target.
    full = base + .25*np.clip(direct-base,-.5*np.maximum(abs(base),1.),.5*np.maximum(abs(base),1.))
    y = np.where(allow,legacy,np.where(use_full,full,base))
    selected = np.where(allow,routes,np.where(use_full,arm+1,0))
    return experts,y,np.eye(6)[selected],selected,use_full

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with FileLock(str(OUT/'run.lock'),timeout=0), threadpool_limits(limits=4):
        original = read(BASE/'policy_frozen.json')['targets']['volume']
        policy = read(REG/'policy_frozen.json')
        prep = read(BASE/'prepared/complete.json')
        source_lock = read(REG/'all_predictions_frozen.json')
        oldscore = read(REG/'score_commit.json')
        verify(source_lock['artifacts'])
        verify(oldscore['artifacts'])
        verify(prep['artifacts'])
        ev = checked_npz(REG/'calibration_evidence.npz',source_lock['context'])
        manifest_path = V9/'inputs/manifest.json'
        datasets = read(manifest_path)['datasets']
        dev = {datasets[n]['labels']:sha(datasets[n]['labels']) for n in ('validation','guard')}
        ctx = key({str(f):sha(f) for f in [Path(__file__),Path(__file__).with_name('scoring.py'),
            ROOT/'router.py', BASE/'policy_frozen.json', BASE/'prepared/complete.json',
            REG/'all_predictions_frozen.json',REG/'score_commit.json',manifest_path]} | dev)
        complete = OUT/'score_commit.json'
        if complete.exists():
            cached = read(complete)
            if cached['context']!=ctx:
                raise ValueError('Volume fix context changed.')
            verify(cached['artifacts'])
            print((OUT/'terminal_table.txt').read_text(encoding='utf8'))
            return
        def block(n):
            return checked_npz(BASE/'prepared'/(n+'.npz'),prep['context'])
        lock = OUT/'all_predictions_frozen.json'
        if not lock.exists():
            if (OUT/'evaluation_labels_opened.json').exists():
                raise ValueError('Cannot rebuild predictions after scoring.')
            val,guard = block('validation'),block('guard')
            yg = targets(datasets['guard']['labels'],guard['ids'],['volume'])['volume']
            sim = val['volume_confidence'][:,1:5,0]
            spread = val['volume_confidence'][:,1:5,2]
            overlap = val['volume_support'][:,::2]
            base = val['volume_raw'][:,0]
            h = (np.clip(sim,0,1)*overlap/(1+spread/np.maximum(abs(base[:,None]),1.))).max(axis=1)
            candidates = [(float(a),float(b),float(c))
                          for a in np.quantile(ev['validation'].max(axis=1),[0,.25,.5])
                          for b in [*np.quantile(ev['validation'].max(axis=1),[.75,.9,.97]),1.01]
                          for c in [*np.quantile(h,[.9,.97,.99]),1.01]]
            def criterion(c):
                pred = volume(guard,ev['guard'],original,c)[1]
                return balanced_risk(abs(yg-pred),abs(yg-guard['volume_raw'][:,0]),guard['regimes'])
            cuts = min(candidates,key=criterion)
            policy['targets']['volume'] = {**original,'top_k':1,'confidence_cuts':cuts}
            save(OUT/'policy_frozen.json',policy)
            save(OUT/'prepared/complete.json',prep)
            pins = {str(OUT/'policy_frozen.json'):sha(OUT/'policy_frozen.json')}
            counts = {}
            for n,spec in source_lock['cohorts'].items():
                frozen = checked_npz(REG/'predictions'/(n+'.npz'),source_lock['context'])
                b = block(n)
                if not np.array_equal(frozen['ids'],b['ids']):
                    raise ValueError('Electronic and volume input order mismatch.')
                m,y,w,r,full = volume(b,ev[n],original,cuts)
                frozen.update(volume_experts=m,volume_router=y,volume_weights=w,volume_routes=r,
                              volume_fixed=m[:,original['fixed_index']],volume_static=m[:,:5].mean(axis=1))
                path = OUT/'predictions'/(n+'.npz')
                commit_npz(path,ctx,**frozen)
                pins[str(path)] = sha(path)
                counts[n] = int(full.sum())
            save(lock,{**source_lock,'context':ctx,'artifacts':pins,'volume_full_index_routes':counts,
                       'electronic_source_lock_sha256':sha(REG/'all_predictions_frozen.json'),
                       'design':'retrospective; only volume changed, electronic arrays copied unchanged'})
        frozen = read(lock)
        if frozen['context']!=ctx:
            raise ValueError('Frozen volume policy context changed.')
        print('[volume] Full-index correction counts:',frozen['volume_full_index_routes'],flush=True)
        score(OUT,ctx,frozen,targets,read(REG/'evaluation.json'))

if __name__=='__main__':
    main()
