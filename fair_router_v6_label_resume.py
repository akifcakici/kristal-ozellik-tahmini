"""Resume the frozen V6 run using a documented complete-case development view.

Original V6 code/protocol, structural decisions, feature caches and model
inference outputs remain unchanged. Evaluation cohorts/label checks are unchanged.
"""
from pathlib import Path
import argparse

import numpy as np
from filelock import FileLock
from threadpoolctl import threadpool_limits
import fair_router_v6 as v6

VERSION = 'v6-development-complete-case-repair-1'
ORIGINAL_SHA256 = '2286ecb23b772f68ec2a40eaf5c790923dbf07c11dd0553d2ef60c88e55cf6fb'
ORIGINAL_FEATURE_SET = v6.feature_set


def availability(out, split, spec):
    source = out / 'features' / f'{split}.npz'
    receipt = Path(str(source) + '.json')
    if v6.sha256(source) != v6.read_json(receipt)['sha256']:
        raise ValueError('Existing development features changed: ' + split)
    ids = v6.array(source)['ids'].astype(str)
    raw = v6.csv(spec['labels'], ['material_id', *v6.PROPS]).set_index('material_id').loc[ids]
    keep = np.ones(len(ids), bool)
    missing = {}
    for prop in v6.PROPS:
        blank = raw[prop].str.strip().eq('').to_numpy()
        y = v6.numeric(raw[prop]).to_numpy(float)
        invalid = ~blank & ~np.isfinite(y)
        if prop == 'volume':
            invalid |= ~blank & (y <= 0)
        if prop == 'is_gap_direct':
            invalid |= ~blank & ~np.isin(y, [0., 1.])
        if invalid.any():
            raise ValueError('Nonempty invalid targets require source investigation, not exclusion: '
                             + split + '/' + prop + '/' + ','.join(ids[invalid]))
        missing[prop] = blank
        keep &= ~blank
    excluded = [{'material_id': str(mid), 'missing_targets':
                 [p for p in v6.PROPS if missing[p][i]]}
                for i, mid in enumerate(ids) if not keep[i]]
    if int(keep.sum()) < (100 if split == 'validation' else 50):
        raise ValueError('Insufficient complete-case development records.')
    return {'structurally_accepted_rows': len(ids), 'complete_case_rows': int(keep.sum()),
            'kept_ids': ids[keep].tolist(), 'excluded': excluded,
            'source_feature_sha256': v6.sha256(source),
            'source_labels_sha256': v6.sha256(spec['labels'])}


def register(out, protocol):
    if v6.sha256(v6.__file__) != ORIGINAL_SHA256:
        raise ValueError('This adapter requires the original frozen V6 source; no hash checks are bypassed.')
    path = out / 'development_label_repair.json'
    declaration = {'version': VERSION, 'protocol_sha256': v6.sha256(out / 'protocol.json'),
        'original_source_sha256': ORIGINAL_SHA256,
        'adapter_sha256': v6.sha256(__file__),
        'launcher_sha256': v6.sha256(v6.ROOT / 'run_fair_router_v6_resume.ps1'),
        'structure_audit_sha256': v6.sha256(out / 'structure_audit.json'),
        'rule': 'one common development complete-case cohort across all targets and model variants; '
                'only genuinely empty development labels excluded, never predictions or error magnitudes',
        'target_imputation': False, 'evaluation_rows_or_labels_modified': False,
        'development': {s: availability(out, s, protocol['datasets'][s]) for s in ('validation', 'guard')}}
    if path.exists():
        if v6.read_json(path) != declaration:
            raise ValueError('Registered label-repair inputs/code changed; preserve the completed run.')
    else:
        forbidden = ('policy_frozen.json', 'all_predictions_frozen.json', 'labels_opened.json', 'evaluation.json')
        if any((out / name).exists() for name in forbidden) or any(
                p.is_file() for folder in ('models', 'cv') for p in (out / folder).rglob('*')):
            raise ValueError('This repair may be registered only before any V6 fitting/scoring checkpoint.')
        v6.save(path, declaration)
    for split, info in declaration['development'].items():
        print('[development labels]', split, info['structurally_accepted_rows'], '->',
              info['complete_case_rows'], '; missing labels excluded:', info['excluded'], flush=True)
    return declaration


def install_feature_view(out, declaration):
    def feature_view(output, key, spec, train):
        data = ORIGINAL_FEATURE_SET(output, key, spec, train)
        if key not in declaration['development']:
            return data
        allowed = declaration['development'][key]['kept_ids']
        mask = np.isin(data['ids'].astype(str), allowed)
        row_keys = {'ids', 'formula', 'common', *['base_' + p for p in spec['properties']],
                    *[p + '__' + a for p in spec['properties'] for a in v6.ARMS]}
        result = {name: value[mask] if name in row_keys else value for name, value in data.items()}
        if result['ids'].astype(str).tolist() != allowed:
            raise ValueError('Complete-case feature/target order differs.')
        path = out / 'label_repair_features' / f'{key}.npz'
        receipt = Path(str(path) + '.json')
        identity = {'repair_sha256': v6.sha256(out / 'development_label_repair.json'),
                    'rows': len(allowed)}
        if path.exists() and receipt.exists():
            previous = v6.read_json(receipt)
            if previous['identity'] != identity or previous['sha256'] != v6.sha256(path):
                raise ValueError('Repaired development feature cache changed.')
        else:
            v6.npz(path, **result)
            v6.save(receipt, {'identity': identity, 'sha256': v6.sha256(path)})
        return result
    v6.feature_set = feature_view


def bind_policy(out, declaration):
    path = out / 'policy_frozen.json'
    policy = v6.read_json(path)
    binding = {'version': VERSION, 'declaration_sha256': v6.sha256(out / 'development_label_repair.json'),
        'development_rows': {s: r['complete_case_rows'] for s, r in declaration['development'].items()}}
    for record in policy['policies'].values():
        if (record['validation_rows'] != binding['development_rows']['validation'] or
                record['guard_rows'] != binding['development_rows']['guard']):
            raise ValueError('A model was fitted with an incompatible development cohort.')
    if 'development_label_repair' in policy:
        if policy['development_label_repair'] != binding:
            raise ValueError('Frozen policy repair binding differs.')
        v6.verify(policy['artifacts'])
        return
    if any((out / f).exists() for f in ('all_predictions_frozen.json', 'labels_opened.json')):
        raise ValueError('Do not add a policy amendment after prediction/target access.')
    files = [Path(__file__), v6.ROOT / 'run_fair_router_v6_resume.ps1',
             out / 'development_label_repair.json', *sorted((out / 'label_repair_features').glob('*'))]
    policy['artifacts'].update({str(p.resolve()): v6.sha256(p) for p in files if p.is_file()})
    policy['development_label_repair'] = binding
    v6.save(path, policy)


def annotate_score(out, declaration):
    path = out / 'evaluation.json'
    evaluation = v6.read_json(path)
    evaluation['development_label_repair'] = declaration
    v6.save(path, evaluation)
    commit = v6.read_json(out / 'score_commit.json')
    commit['evaluation_sha256'] = v6.sha256(path)
    commit['development_label_repair_sha256'] = v6.sha256(out / 'development_label_repair.json')
    v6.save(out / 'score_commit.json', commit)


def annotate_report(out, declaration):
    text = '\n\n## Geliştirme etiketlerinin eksikliği için kayıtlı düzeltme\n\n'
    text += ('Eksik etiketler tahmin edilmedi veya doldurulmadı. Test kümeleri değiştirilmedi. '
             'Bütün modeller ve hedefler aynı complete-case geliştirme satırlarıyla eğitildi. '
             'Dışlama yalnız boş geliştirme etiketi nedeniyle yapıldı; hedef büyüklüğü veya model hatası kullanılmadı.\n\n')
    for split, info in declaration['development'].items():
        text += f'- {split}: yapı denetimi sonrası {info["structurally_accepted_rows"]}, eğitimde {info["complete_case_rows"]}.\n'
        for record in info['excluded']:
            text += '- ' + record['material_id'] + ': eksik ' + ', '.join(record['missing_targets']) + '.\n'
    for path in (out / 'ACADEMIC_CORRECTIONS_V6.md', v6.ROOT / 'ACADEMIC_CORRECTIONS_V6.md'):
        path.write_text(path.read_text(encoding='utf-8') + text, encoding='utf-8')
    advisor = v6.ROOT / 'FRIDAY_ADVISOR_REPORT.md'
    if advisor.exists():
        body = advisor.read_text(encoding='utf-8')
        marker = '<!-- FAIR_V6_END -->'
        if marker not in body:
            raise ValueError('Expected V6 report section is missing.')
        advisor.write_text(body.replace(marker, text + '\n' + marker, 1), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('prepare', 'fit', 'predict', 'score', 'report'), required=True)
    parser.add_argument('--output', type=Path, default=v6.RESEARCH / 'fair_router_v6')
    parser.add_argument('--bootstrap', type=int, default=2000)
    args = parser.parse_args()
    out = args.output.resolve()
    if not (out / 'protocol.json').exists():
        raise ValueError('This launcher resumes the existing prepared V6 run only.')
    with FileLock(str(out / 'run.lock'), timeout=1), threadpool_limits(limits=4):
        protocol = v6.prepare(out, args.bootstrap)
        declaration = register(out, protocol)
        install_feature_view(out, declaration)
        if args.phase == 'fit':
            v6.fit(out, protocol)
            bind_policy(out, declaration)
        elif args.phase in ('predict', 'score', 'report'):
            bind_policy(out, declaration)
            if args.phase == 'predict':
                v6.predict(out, protocol)
            elif args.phase == 'score':
                v6.score(out, protocol)
                annotate_score(out, declaration)
            else:
                v6.report(out, protocol)
                annotate_report(out, declaration)


if __name__ == '__main__':
    main()
