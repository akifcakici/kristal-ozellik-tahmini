"""Export research selectors without opening any prospective target labels."""
from pathlib import Path

from filelock import FileLock
import joblib
from threadpoolctl import threadpool_limits

from expert_selection import data, policy
from expert_selection.experiment import OUT as STUDY
from v9_pure_equal_router.common import ROOT, key, read, save, sha, verify

OUT = ROOT/'results/real_research/expert_selection_models'
CONTROL = ROOT/'results/real_research/dynamic_expert_controls'
BLIND = ROOT/'results/real_research/router_prospective_bandgap'


def main():
    # This export is a preregistration boundary, not permission to score targets.
    if any((BLIND/p).exists() for p in ('final_labels_opened.json', 'sealed_targets', 'evaluation.json')):
        raise ValueError('Prospective label access already occurred; cannot claim a new blind model freeze.')
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT/'run.lock'), timeout=0), threadpool_limits(limits=4):
        for study in (STUDY, CONTROL):
            verify(read(study/'protocol.json')['pins'])
            verify(read(study/'score_commit.json')['artifacts'])
        blocks, pins = data.load()
        pins.update({str(p): sha(p) for p in (Path(__file__).resolve(), STUDY/'score_commit.json',
                                             CONTROL/'score_commit.json', BLIND/'cohorts_blind.json')})
        pins.update({str(p): sha(p) for p in Path(policy.__file__).parent.glob('*.py')})
        protocol = {'purpose': 'Frozen research candidates, not independently validated production models.',
                    'selection': 'Same three-fold grouped inner selection rule; all previously exposed development labels.',
                    'input_contract': sorted(policy.INFERENCE_KEYS), 'expert_order': list(policy.EXPERTS),
                    'prospective_cohort_bound_before_target_access': True, 'pins': pins}
        receipt = OUT/'protocol.json'
        if receipt.exists() and read(receipt) != protocol:
            raise ValueError('Frozen model registration changed; prior models preserved.')
        if not receipt.exists():
            save(receipt, protocol)
        context = key(protocol)
        lock_file = OUT/'model_lock.json'
        if lock_file.exists():
            lock = read(lock_file)
            if lock['context'] != context:
                raise ValueError('Frozen model context changed.')
            verify(lock['artifacts'])
            print('[models locked]', lock_file, flush=True)
            return
        summaries = {}
        paths = [receipt]
        for target, b in blocks.items():
            model_file = OUT/(target+'.joblib')
            summary_file = OUT/(target+'.json')
            if summary_file.exists():
                summary = read(summary_file)
                if summary['context'] != context or sha(model_file) != summary['model_sha256']:
                    raise ValueError('Partial frozen candidate changed.')
            else:
                print('[freeze]', target, len(b['y']), flush=True)
                selected, selection = policy.choose(b, target)
                model = policy.train(b, target)
                tmp = model_file.with_suffix('.tmp')
                joblib.dump({'context': context, 'target': target, 'selected': selected,
                             'model': model, 'input_contract': sorted(policy.INFERENCE_KEYS),
                             'expert_order': list(policy.EXPERTS)}, tmp, compress=3)
                tmp.replace(model_file)
                summary = {'context': context, 'target': target, 'fit_rows': len(b['y']),
                           'selection': selection, 'model_sha256': sha(model_file),
                           'validation_status': 'retrospective evidence only; source transfer limitations remain'}
                save(summary_file, summary)
            summaries[target] = summary
            paths += [model_file, summary_file]
        verify(pins)
        save(lock_file, {'context': context, 'artifacts': {str(p): sha(p) for p in paths},
                         'prospective_targets_accessed': False,
                         'claim': 'Research candidate freeze; not an external evaluation.',
                         'selected_methods': {t: r['selection']['selected'] for t, r in summaries.items()}})
        print('[models locked]', lock_file, flush=True)


if __name__ == '__main__':
    main()
