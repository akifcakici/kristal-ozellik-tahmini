"""Finish the pinned AFLOW REST study without treating a scientific veto as a crash."""
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys

from filelock import FileLock
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import aflow_rest_safe_router as archive
from safe_router_followup import aflow_inference as inference
from safe_router_followup.policy import apply, limits, loss, matrix, signals
from v9_pure_equal_router.common import EXPERTS, ROOT, TARGETS, checked_npz, key, read, save, sha, verify

OUT = archive.OUT
PHASES = ('prepare', 'dev-predict', 'dev-freeze')
FINAL_MARKERS = ('final_prediction_lock.json', 'final_labels_opened.json',
                 'final_evaluation.json', 'inference/final.npz', 'sealed_targets/final')


def run_phase(phase):
    env = {**os.environ, 'HF_HUB_OFFLINE':'1', 'TRANSFORMERS_OFFLINE':'1',
           'PYTHONUTF8':'1', 'PYTHONUNBUFFERED':'1', 'PYTHONDONTWRITEBYTECODE':'1'}
    subprocess.run([sys.executable, '-X', 'utf8', '-B', str(Path(archive.__file__)), phase],
                   cwd=ROOT, env=env, check=True)


def sealed_development(role, plan, pins):
    cohort = plan['cohorts'][role]
    ctx = key({'input_lock':sha(OUT/'cohorts_blind.json'), 'role':role, 'pins':pins})
    block = checked_npz(OUT/'inference'/f'{role}.npz', ctx)
    if block['ids'].tolist() != [x['packet']['material_id'] for x in cohort]:
        raise ValueError('Saved development predictions have a different input order.')
    marker = OUT/'development_labels_opened.json'
    mark_sha = sha(marker)
    y = {t: [] for t in TARGETS}
    for row, mid in zip(cohort, block['ids']):
        path = OUT/'sealed_targets'/role/(mid.split(':',1)[1]+'.json')
        record = read(path)
        if (record['context'] != key([mark_sha,row['entry'],mid,row['geometry_key']])
                or record['target_key'] != key(record['targets'])):
            raise ValueError('Saved development label failed its integrity check.')
        for t in TARGETS:
            y[t].append(record['targets'][t])
    return block, {t:np.asarray(values,dtype=float) for t,values in y.items()}


def comparison(y, base, pred, groups, target):
    a,b = loss(y,base,target),loss(y,pred,target)
    delta = a-b
    return {'reference_mae':float(a.mean()), 'candidate_mae':float(b.mean()),
            'reference_minus_candidate_mae':float(delta.mean()),
            'descriptive_paired_cluster_ci95':limits(delta,groups)}


def grouped_diagnostic(dev):
    """One separate exploratory router. Test-set membership and targets are unused."""
    v,g = (dev[r][0] for r in ('validation','guard'))
    shared = set(v['groups']) & set(g['groups'])
    if shared:
        raise ValueError('Development composition splits overlap.')
    b = {k:np.concatenate([v[k],g[k]]) for k in v if k in g and v[k].ndim
         and len(v[k])==len(v['ids']) and len(g[k])==len(g['ids'])}
    report = {}
    for t in ('volume','band_gap'):
        y = np.concatenate([dev[r][1][t] for r in ('validation','guard')])
        if not np.isfinite(y).all():
            raise ValueError('Incomplete regression targets in development.')
        routes = np.full(len(y),-1)
        pred = np.full((len(y),4),np.nan)
        for train,test in GroupKFold(5).split(y,groups=b['groups']):
            cols = [3]*4 if t=='volume' else [
                min((0,1),key=lambda j:float(loss(y[train],b[t+'_heads'][train,i,j],t).mean()))
                for i in range(4)]
            p = matrix(b,t,cols)
            actual_train_loss = loss(y[train,None],p[train],t)
            fixed = int(np.argmin(actual_train_loss.mean(axis=0)))
            relative = actual_train_loss-actual_train_loss[:,fixed,None]
            spread = np.median(np.abs(p-np.median(p,axis=1)[:,None]),axis=1)
            risk = np.full((len(test),len(EXPERTS)),np.inf)
            risk[:,fixed] = 0.
            for arm in range(len(EXPERTS)):
                if arm==fixed:
                    continue
                if arm==0:
                    d,s = np.abs(p[:,fixed]-p[:,0]),np.ones(len(p))
                else:
                    d,s = signals(b,t,p,arm)
                features = np.column_stack((np.log1p(d),s,np.log1p(spread),
                                            np.log1p(np.abs(p[:,arm]-p[:,fixed]))))
                reg = make_pipeline(StandardScaler(), Ridge(alpha=20.))
                reg.fit(features[train],relative[:,arm])
                eligible = s[test]>0.
                if eligible.any():
                    risk[eligible,arm] = reg.predict(features[test][eligible])
            chosen = np.argmin(risk,axis=1)
            routes[test] = chosen
            pred[test] = np.column_stack((p[test,0],p[test,fixed],p[test].mean(axis=1),p[test,chosen]))
        if (routes<0).any() or not np.isfinite(pred).all():
            raise ValueError('Development diagnostic did not score every held-out row.')
        maes = {name:float(a) for name,a in zip(
            ('llmprop','fold_selected_fixed','equal_mean','exploratory_router'),
            np.abs(y[:,None]-pred).mean(axis=0))}
        report[t] = {'n':len(y),'mae':maes,
                     'routes':{EXPERTS[i]:int((routes==i).sum()) for i in range(len(EXPERTS))},
                     'router_beats_both_llmprop_and_fixed':bool(maes['exploratory_router'] <
                         min(maes['llmprop'],maes['fold_selected_fixed']))}
    return report


def terminal_outcome():
    """Return True only for a verified, planned all-target veto."""
    with FileLock(str(archive.PRIOR/'study.lock'),timeout=0), FileLock(str(OUT/'study.lock'),timeout=0):
        policy_path = OUT/'new_development_policy.json'
        policy = read(policy_path)
        pins = {**inference.pins(), **{str(p):sha(p) for p in
                (Path(archive.__file__).resolve(),ROOT/'run_aflow_rest_safe_router.ps1')}}
        plan = archive.read_plan(pins)
        verify(policy['input_pins'])
        expected = {str(p):sha(p) for p in (OUT/'cohorts_blind.json',OUT/'inference/validation.npz',
                                           OUT/'inference/guard.npz')}
        if (policy['input_pins'] != expected or policy['final_targets_used'] is not False
                or set(policy['targets']) != set(TARGETS)):
            raise ValueError('The saved policy does not match the pinned development inputs.')
        if any(x['effective']['expert_index'] != 0 for x in policy['targets'].values()):
            return False
        if (any((OUT/x).exists() for x in FINAL_MARKERS)
                or any(not x['veto'] or x['effective']['kind']!='fallback' for x in policy['targets'].values())):
            raise ValueError('Inconsistent scientific stop: final artifacts exist or a veto is missing.')
        marker = read(OUT/'development_labels_opened.json')
        if marker != {'input_pins':expected,'final_targets_allowed':False}:
            raise ValueError('Development label-access marker differs.')
        dev = {role:sealed_development(role,plan,pins) for role in ('validation','guard')}
        block, labels = dev['guard']
        band = policy['targets']['band_gap']
        nomination = band['nominated'] or band['effective']
        p,routed,_ = apply(block,'band_gap',nomination)
        fixed = nomination['expert_index'] or nomination['fixed_index'] or 0
        y = labels['band_gap']
        groups = block['groups']
        evidence = {
            'expert':EXPERTS[fixed],
            'router_candidate_vs_llmprop':comparison(y,p[:,0],routed,groups,'band_gap'),
            'fixed_expert_vs_llmprop':comparison(y,p[:,0],p[:,fixed],groups,'band_gap'),
            'router_candidate_vs_fixed_expert':comparison(y,p[:,fixed],routed,groups,'band_gap'),
            'interventions':(band['guard'] or {}).get('changed',0),
        }
        class_counts = {}
        for role,(_,target) in dev.items():
            c = Counter(int(n) for n in target['is_gap_direct'] if np.isfinite(n))
            class_counts[role] = {'direct':c[1],'indirect':c[0]}
        diagnostic = grouped_diagnostic(dev)
        result = {'status':'completed_no_route_passed_development',
                  'is_blind_test_result':False,'final_targets_opened':False,
                  'frozen_policy_sha256':sha(policy_path),
                  'cohorts':{r:len(rows) for r,rows in plan['cohorts'].items()},
                  'vetoes':{t:r['veto'] for t,r in policy['targets'].items()},
                  'guard_band_gap_development_evidence':evidence,
                  'development_direct_counts':class_counts,
                  'posthoc_grouped_development_diagnostic':diagnostic,
                  'diagnostic_scope':'Exploratory grouped out-of-fold development estimates; '
                     'no confirmatory claim or policy update. Not used to open the final set.'}
        save(OUT/'study_outcome.json',result)
        base = evidence['router_candidate_vs_llmprop']
        vs_fixed = evidence['router_candidate_vs_fixed_expert']
        ci = vs_fixed['descriptive_paired_cluster_ci95']
        ci_text = f'%95 GA: [{ci[0]:.5f}, {ci[1]:.5f}]' if ci is not None else 'GA hesaplanamadı'
        lines = [
            '# AFLOW REST: geliştirme sonucu ve kör test kararı','',
            f"Önceden belirlenen veto uygulandı. {result['cohorts']['final']} son test kristalinin etiketi "
            'açılmadı. Donmuş politika üç hedefte LLM-Prop’a döndü.','',
            '| Bant aralığı, guard (N=60) | MAE (eV) |','|---|---:|',
            f"| LLM-Prop | {base['reference_mae']:.5f} |",
            f"| Seçici aday | {base['candidate_mae']:.5f} |",
            f"| Sabit {evidence['expert']} | {vs_fixed['reference_mae']:.5f} |",'',
            f"Sabit uzman MAE − seçici aday MAE: {vs_fixed['reference_minus_candidate_mae']:.5f} eV "
            f"(betimsel eşleştirilmiş bileşim bootstrap {ci_text}). "
            'Pozitif fark seçici lehine olurdu. Guard, bağımsız son test değildir.','',
            f"Direct örneği: validation {class_counts['validation']['direct']}, guard "
            f"{class_counts['guard']['direct']}; kural her iki kümede sınıf başına 10 örnek ister.",'',
            'Sonradan yapılan ayrı tanı: aynı 120 geliştirme örneğinde, bileşim grupları ayrık '
            'beş katlı değerlendirme. Her katın uzman ve risk seçimi yalnız eğitim bölümünde yapıldı. '
            'Bu tablo yeni bir kör doğrulama veya politika dondurma değildir.','',
            '| Hedef | LLM-Prop | Kat içinde seçilen sabit uzman | Eşit ortalama | Deneme seçicisi |',
            '|---|---:|---:|---:|---:|']
        for t,d in diagnostic.items():
            m = d['mae']
            lines.append(f"| {t} | {m['llmprop']:.5f} | {m['fold_selected_fixed']:.5f} | "
                         f"{m['equal_mean']:.5f} | {m['exploratory_router']:.5f} |")
        dest = OUT/'study_outcome.md'
        temp = dest.with_suffix('.md.tmp')
        temp.write_text('\n'.join([*lines,'']),encoding='utf8')
        temp.replace(dest)
        print(f"[AFLOW complete] Development veto; {result['cohorts']['final']} final targets remain sealed.")
        print(dest)
        return True


def main():
    if not (OUT/'new_development_policy.json').is_file():
        for phase in PHASES:
            run_phase(phase)
    if not terminal_outcome():
        for phase in ('final-predict','final-score'):
            run_phase(phase)


if __name__ == '__main__':
    main()
