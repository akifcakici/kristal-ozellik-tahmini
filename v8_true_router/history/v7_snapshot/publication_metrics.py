"""Predeclared paired, composition-cluster-aware publication statistics."""
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

def measures(y,pred,classification=False):
    y=np.asarray(y,float);p=np.asarray(pred,float)
    if classification:
        p=np.clip(p,1e-12,1-1e-12)
        return {'ROC_AUC':float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
                'Brier':float(np.mean((y-p)**2)),
                'LogLoss':float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p)))}
    errors=y-p;denominator=float(np.sum((y-y.mean())**2))
    return {'MAE':float(np.mean(np.abs(errors))),'RMSE':float(np.sqrt(np.mean(errors**2))),
            'R2':float(1-np.sum(errors**2)/denominator) if denominator>0 else None,
            'MedAE':float(np.median(np.abs(errors)))}

def _finite(value):return None if value is None or not np.isfinite(value) else float(value)

def _paired_tests(differences):
    d=np.round(np.asarray(differences,float),10)
    if len(d)<2:return {'n':len(d),'wilcoxon_p':None,'paired_t_p':None}
    if np.all(d==0):return {'n':len(d),'wilcoxon_p':1.,'paired_t_p':1.}
    w=stats.wilcoxon(d,zero_method='pratt',alternative='two-sided',method='auto')
    if np.std(d,ddof=1)==0:t=None # no finite-variance t statistic
    else:t=float(stats.ttest_1samp(d,0.,alternative='two-sided').pvalue)
    return {'n':len(d),'wilcoxon_p':_finite(w.pvalue),'paired_t_p':_finite(t),
            't_test_zero_variance':bool(np.std(d,ddof=1)==0)}

def paired_statistics(y,baseline,challenger,clusters,*,classification=False,bootstrap=2000,permutations=2000,seed=731):
    y=np.asarray(y,float);base=np.asarray(baseline,float);candidate=np.asarray(challenger,float)
    mask=np.isfinite(y)&np.isfinite(base)&np.isfinite(candidate)
    y=y[mask];base=base[mask];candidate=candidate[mask];groups=np.asarray(clusters,dtype=str)[mask]
    if not len(y):return {'status':'no_common_labels','n':0}
    if classification and not set(np.unique(y)).issubset({0.,1.}):raise ValueError('Nonbinary classification labels')
    unique=np.unique(groups);indices=[np.flatnonzero(groups==g) for g in unique]
    b=measures(y,base,classification);p=measures(y,candidate,classification)
    rng=np.random.default_rng(seed);draws={k:[] for k in p};base_draws={k:[] for k in p};deltas={k:[] for k in p};gains=[]
    primary='ROC_AUC' if classification else 'MAE'
    identical=np.array_equal(base,candidate)
    for _ in range(bootstrap):
        sample=np.concatenate([indices[i] for i in rng.integers(0,len(indices),len(indices))])
        bs=measures(y[sample],base[sample],classification)
        cs=bs if identical else measures(y[sample],candidate[sample],classification)
        for metric in p:
            if bs[metric] is None or cs[metric] is None:continue
            draws[metric].append(cs[metric])
            base_draws[metric].append(bs[metric])
            deltas[metric].append(cs[metric]-bs[metric] if metric in ('ROC_AUC','R2') else bs[metric]-cs[metric])
        if not classification and bs['MAE']>0:gains.append(100*(bs['MAE']-cs['MAE'])/bs['MAE'])
    def ci(values):return np.quantile(values,[.025,.975]).tolist() if len(values)>=max(100,bootstrap//2) else None
    loss_base=(y-base)**2 if classification else np.abs(y-base)
    loss_candidate=(y-candidate)**2 if classification else np.abs(y-candidate)
    difference=loss_base-loss_candidate
    group_difference=[float(np.mean(difference[ix])) for ix in indices]
    result={'status':'complete','n':len(y),'clusters':len(unique),'bootstrap_unit':'reduced composition',
        'bootstrap_replicates':bootstrap,'baseline':b,'challenger':p,
        'valid_bootstrap_replicates':{k:len(v) for k,v in draws.items()},
        'metric_ci95':{k:ci(v) for k,v in draws.items()},'improvement_ci95':{k:ci(v) for k,v in deltas.items()},
        'baseline_metric_ci95':{k:ci(v) for k,v in base_draws.items()},
        'gain_percent':None if classification or b['MAE']==0 else 100*(b['MAE']-p['MAE'])/b['MAE'],
        'gain_percent_ci95':ci(gains),'paired_loss':'Brier loss' if classification else 'absolute error',
        'mean_paired_loss_improvement':float(np.mean(difference)),
        'primary_cluster_paired_tests':_paired_tests(group_difference),
        'exploratory_per_crystal_tests':_paired_tests(difference),
        'statistical_note':'Wilcoxon assumes symmetric independent cluster loss differences; t-test concerns their mean. Neither is a test of RMSE/R2 or AUC.'}
    if classification:
        if b['ROC_AUC'] is None or p['ROC_AUC'] is None:
            result['auc_paired_cluster_permutation_p']=None
        elif identical:result['auc_paired_cluster_permutation_p']=1.
        else:
            observed=abs(p['ROC_AUC']-b['ROC_AUC']);extreme=0
            for _ in range(permutations):
                swap=rng.integers(0,2,len(indices));choose=np.zeros(len(y),bool)
                for flag,ix in zip(swap,indices):
                    if flag:choose[ix]=True
                a=np.where(choose,candidate,base);c=np.where(choose,base,candidate)
                delta=abs(roc_auc_score(y,c)-roc_auc_score(y,a))
                extreme+=delta>=observed-1e-12
            result['auc_paired_cluster_permutation_p']=(extreme+1)/(permutations+1)
    return result

def holm_adjust(results):
    """One conservative family across every declared cohort/target/contrast/test."""
    entries=[]
    for report in results.values():
        collections=[*report['properties'].values(),*report.get('ablation_contrasts',{}).values()]
        for methods in collections:
            for method,values in methods.items():
                if method=='LLM_Prop':continue
                tests=values.get('primary_cluster_paired_tests',{})
                for field in ('wilcoxon_p','paired_t_p'):
                    if tests.get(field) is not None:entries.append((tests[field],tests,field+'_holm'))
                p=values.get('auc_paired_cluster_permutation_p')
                if p is not None:entries.append((p,values,'auc_paired_cluster_permutation_p_holm'))
    entries.sort(key=lambda row:row[0]);previous=0.
    for rank,(p,target,field) in enumerate(entries):
        previous=max(previous,min(1.,p*(len(entries)-rank)));target[field]=previous
    return len(entries)
