"""Publish only measured results after the complete zero-skip test run."""
import json,sqlite3,xml.etree.ElementTree as ET
from semantic_volume_experiment import OUT,ROOT,read_json,write_json,sha256

def finalize():
    if (ROOT/'results/real_research/semantic_v3/router_policy_frozen.json').exists():
        from stacked_volume_router import write_report
        write_report(require_tests=True)
        return
    suites=ET.parse(ROOT/'results/real_research/all-tests.xml').getroot()
    tests=sum(int(s.get('tests',0)) for s in suites.iter('testsuite'))
    failed=sum(int(s.get('failures',0))+int(s.get('errors',0)) for s in suites.iter('testsuite'))
    skipped=sum(int(s.get('skipped',0)) for s in suites.iter('testsuite'))
    if tests<129 or failed or skipped:raise RuntimeError(f'Incomplete checks: {tests=}, {failed=}, {skipped=}')
    reports={s:read_json(OUT/f'{s}_evaluation.json') for s in ('test','confirmation','composition_ood')}
    with sqlite3.connect(ROOT/'results/real_research/qwen_responses.sqlite3') as db:
        count=db.execute('select count(*) from crystals').fetchone()[0]
        calls=db.execute('select count(*) from responses').fetchone()[0]
    report={'synthetic':False,'primary':reports['test'],'independent_confirmation':reports['confirmation'],
        'composition_ood_proxy':reports['composition_ood'],'tests':{'passed':tests,'failed':failed,'skipped':skipped},
        'qwen':{'model':'qwen3:4b','cached_crystal_decisions':count,'cached_raw_responses':calls},
        'mof_index':read_json(OUT/'mof_vector_verification.json'),'policy':read_json(OUT/'router_policy_frozen.json'),
        'same_historical_report_sample':False,'test_tuned':False}
    measured=reports['test']['properties']
    report['target_comparison']={
        'target_volume_gain_percent':6.87,
        'reference_volume_mae':58.08559,
        'approximate_target_volume_mae':58.08559*(1-6.87/100),
        'measured_volume_mae':measured['volume']['router'],
        'measured_volume_gain_percent':measured['volume']['gain_percent'],
        'volume_target_achieved':measured['volume']['gain_percent']>=6.87,
        'band_gap_reference_preserved':measured['band_gap']['router']<=0.3076113060758146+1e-8,
        'direct_auc_reference_preserved':measured['is_gap_direct']['router']>=0.8421926910299002-1e-8,
        'interpretation':'Measured result, not a guaranteed or forced score.'}
    write_json(OUT/'evaluation.json',report)
    rows=['| Örneklem | Hacim: LLM-Prop | Hacim: Router | Hata azalması | Band-gap MAE | Direct ROC-AUC |',
          '|---|---:|---:|---:|---:|---:|']
    for split,item in reports.items():
        p=item['properties'];v=p['volume']
        rows.append(f"| {split} | {v['safe_baseline']:.5f} | {v['router']:.5f} | %{v['gain_percent']:.2f} | {p['band_gap']['router']:.5f} | {p['is_gap_direct']['router']:.5f} |")
    (OUT/'RESULTS.md').write_text('\n'.join(rows)+f'\n\n{tests} passed, {skipped} skipped, {failed} failed.\n\n'
        'test daha önce görülmüş karşılaştırma kümesidir. confirmation yeni bağımsız testtir. '
        'composition_ood eğitimde görülmeyen bileşimlerden seçilmiştir. Hiçbiri tarihsel MP 300 kimliklerinin aynısı değildir.\n',encoding='utf-8')
    print('\n'.join(rows),flush=True)

if __name__=='__main__':finalize()
