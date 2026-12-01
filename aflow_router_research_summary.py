"""Summarize contextual development and quantify non-deployable oracle headroom."""
from pathlib import Path

from filelock import FileLock
import numpy as np
from scipy.stats import binom

import aflow_rest_outcome as out
import aflow_rest_safe_router as archive
import aflow_router_mixture_study as mixture
import aflow_router_selective_blend as blend
from safe_router_followup import aflow_inference as inference
from safe_router_followup.policy import matrix
from v9_pure_equal_router.common import EXPERTS, ROOT, read, save, sha, verify


def verified_report(directory):
    protocol = directory/'protocol.json'
    result = read(directory/'development_evaluation.json')
    if result['protocol_sha256']!=sha(protocol) or result['final_targets_opened'] is not False:
        raise ValueError('Development result is not tied to its protocol.')
    verify(read(protocol)['pins'])
    return result


def oracle_headroom(a,y,t):
    # Labels are intentionally used for the lower bound. It is never a model
    # or input to any model, and never applied to the blind test.
    p = matrix(a,t,[3]*4 if t=='volume' else [1]*4)
    e = np.abs(y[:,None]-p)
    best = int(e.mean(axis=0).argmin())
    return {'fixed_expert_selected_posthoc':EXPERTS[best],
            'fixed_expert_mae':float(e[:,best].mean()),
            'oracle_mae':float(e.min(axis=1).mean()),
            'rows_with_a_better_expert':int(np.count_nonzero(e[:,best]>e.min(axis=1)+1e-10))}


def min_samples(p,m=10):
    return next(n for n in range(m,10000) if binom.sf(m-1,n,p)>=.95)


def main():
    with (FileLock(str(archive.PRIOR/'study.lock'),timeout=0),
          FileLock(str(archive.OUT/'study.lock'),timeout=0)):
        if any((archive.OUT/x).exists() for x in out.FINAL_MARKERS):
            raise ValueError('Unexpected final artifacts in this development-only study.')
        receipts = [verified_report(d) for d in (mixture.OUT,blend.OUT)]
        pins = {**inference.pins(), **{str(p):sha(p) for p in
                (Path(archive.__file__).resolve(),ROOT/'run_aflow_rest_safe_router.ps1')}}
        plan = archive.read_plan(pins)
        roles = ('validation','guard')
        dev = {r:out.sealed_development(r,plan,pins) for r in roles}
        a = mixture.join([mixture.take(dev[r][0],slice(None)) for r in roles])
        y = {t:np.concatenate([dev[r][1][t] for r in roles]) for t in ('volume','band_gap')}
        oracles = {t:oracle_headroom(a,y[t],t) for t in y}
        direct = sum(np.count_nonzero(dev[r][1]['is_gap_direct']==1) for r in roles)
        n = len(a['ids'])
        sample_plan = {'observed_development_direct':int(direct),'development_n':n,
                       'n_per_role_for_95_percent_chance_at_observed_rate':min_samples(direct/n),
                       'n_per_role_for_95_percent_chance_at_5_percent_rate':min_samples(.05),
                       'scope':'IID planning illustration for ten direct examples, not power for ROC-AUC or an AFLOW prevalence estimate'}
        elig = {t:[name for name,r in zip(('contextual_mixture','selective_blend'),receipts)
                   if r['targets'].get(t,{}).get('eligible_to_plan_new_confirmation',False)]
                for t in ('volume','band_gap','is_gap_direct')}
        result = {'scope':'development only; frozen original policy and untouched final preserved',
                  'data_reuse':'historical MP/JARVIS used as development, never as independent confirmation',
                  'protocol_results':[str(d/'development_evaluation.json') for d in (mixture.OUT,blend.OUT)],
                  'eligible_candidates':elig,'oracle_upper_bound_not_a_deployable_model':oracles,
                  'classification_sampling_diagnostic':sample_plan,'final_targets_opened':False}
        save(archive.OUT/'router_research_summary.json',result)
        lines = ['# AFLOW: kristal başına yönlendirmenin geliştirme sınaması','',
                 'Önceden kayıtlı seçicinin kör testi açılmadı. Aşağıdaki iki yeni yaklaşım, '
                 'bileşim grupları ayrık geliştirme katlarında, aynı maskeli sorgu ve uzman çıktılarıyla sınandı. '
                 'Önceki MP/JARVIS sonuçları bu çalışmada yalnız geliştirme kaynağıdır.','',
                 '| Hedef | Yöntem | LLM-Prop | Sabit uzman | Eşit ortalama | Öğrenilmiş sabit karışım | Router |',
                 '|---|---|---:|---:|---:|---:|---:|']
        for method,r in zip(('Bağlama göre karışım','Seçici düzeltme'),receipts):
            for t in ('volume','band_gap'):
                vals = r['targets'][t]['loss']
                lines.append(f"| {t} MAE | {method} | "+" | ".join(
                    f'{vals[k]:.5f}' for k in (*mixture.CONTRASTS,'router'))+' |')
        lines.extend(('', 'En iyi uzmanın gerçek etikete bakılarak seçildiği oracle yalnız tanı içindir; '
                       'sorgu başında kullanılabilecek bir model değildir.'))
        for t,q in oracles.items():
            lines.append(f"- {t}: Oracle MAE {q['oracle_mae']:.5f}; en iyi sabit uzman "
                         f"{q['fixed_expert_selected_posthoc']} {q['fixed_expert_mae']:.5f}. "
                         f"{q['rows_with_a_better_expert']}/{n} kristalde başka bir uzman daha iyi.")
        lines.extend(('', f"Doğrudan sınıfı {direct}/{n}. Örnekleme hesabı: doğrudan sınıf oranı %5 "
                       f"kabul edilirse, en az 10 doğrudan örneği %95 olasılıkla bulmak için yaklaşık "
                       f"{sample_plan['n_per_role_for_95_percent_chance_at_5_percent_rate']} kayıt/bölüm gerekir. "
                       'Bu, AUC için güç hesabı değildir.','',
                       'Geliştirme ön elemesini geçen adaylar: '+', '.join(
                           t+': '+(', '.join(m) if m else 'yok') for t,m in elig.items())+'.',''))
        path = archive.OUT/'router_research_summary.md'
        tmp = path.with_suffix('.md.tmp')
        tmp.write_text('\n'.join(lines),encoding='utf8')
        tmp.replace(path)
        print(path,flush=True)


if __name__=='__main__':
    main()
