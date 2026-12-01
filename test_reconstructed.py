"""Behavioral checks of the reconstructed workflow, including adversarial leakage cases."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from textedge_router.bootstrap import bootstrap
from textedge_router.common import PROPERTIES,read_json,read_rows,write_csv
from textedge_router.demo import run_demo
from textedge_router.retrieval import build_dense_index
from textedge_router.prediction_router_v2 import predict,freeze,EXPERT_FILES
from textedge_router.confirmation_audit import audit_confirmation_input
from textedge_router.external_lockbox_evaluate import evaluate
from textedge_router.llmprop_inference import predict_rows


@pytest.fixture(scope='module')
def experiment(tmp_path_factory):
    root=tmp_path_factory.mktemp('reconstructed-e2e')
    summary=run_demo(root)
    return root,summary


def test_end_to_end_experiment_has_real_predictions_and_sealed_label_evaluation(experiment):
    root,summary=experiment
    assert summary['synthetic'] is True
    assert summary['evaluation']['prediction_rows']==10
    path=root/'results/demo/router_test_blind_predictions.csv'
    frame=read_rows(path)
    assert not any(c.startswith('expected') or c in PROPERTIES for c in frame)
    assert all(np.isfinite(frame['router_'+p]).all() for p in PROPERTIES)
    assert set(summary['evaluation']['properties'])==set(PROPERTIES)
    assert summary['audit']['cross_split']['leakage_free_ids']
    assert read_json(root/'results/demo/router_policy.json')['test_labels_used'] is False


def test_test_labels_cannot_change_routing(experiment,tmp_path):
    root,_=experiment;results=root/'results/demo';policy=results/'router_policy.json'
    before=predict(results,policy,tmp_path/'first.csv')
    # Expert CSVs may contain injected gold/error-like fields; loader allowlists predictions only.
    path=results/EXPERT_FILES['vector'].format(split='test');original=path.read_bytes()
    try:
        rows=read_rows(path);rows['expected_band_gap']=99999;rows['gold_correct']=True;rows.to_csv(path,index=False)
        after=predict(results,policy,tmp_path/'second.csv')
        pd.testing.assert_frame_equal(before,after)
    finally:path.write_bytes(original)


def test_retrieval_neighbors_are_train_only_and_target_blind(experiment):
    root,_=experiment;data=root/'data/textedge_protocols/leakage_clean'
    index=build_dense_index(data/'train.csv',root/'data/test_index')
    evaluation=read_rows(data/'test.csv');changed=evaluation.copy()
    for prop in PROPERTIES:changed[prop]=9999
    train_ids=set(index.train.material_id)
    for method in ('vector','graph','lexical','hybrid'):
        a=index.predict(evaluation,method);b=index.predict(changed,method)
        pd.testing.assert_frame_equal(a,b)
        assert all(set(ids.split('|'))<=train_ids for ids in a.neighbor_ids)


def test_frozen_prediction_tampering_is_rejected(experiment,tmp_path):
    root,_=experiment;source=root/'results/demo/router_test_blind_predictions.csv';target=tmp_path/'pred.csv'
    target.write_bytes(source.read_bytes());Path(str(target)+'.manifest.json').write_bytes(Path(str(source)+'.manifest.json').read_bytes())
    target.write_text(target.read_text()+'\n',encoding='utf-8')
    with pytest.raises(ValueError,match='changed'):
        evaluate(target,root/'data/textedge_protocols/leakage_clean/test.csv',tmp_path/'evaluation.json')


def test_blind_audit_rejects_overlap_and_labels(experiment,tmp_path):
    root,_=experiment;source=root/'data/textedge_protocols/leakage_clean/test.csv'
    with pytest.raises(ValueError,match='not blind'):
        audit_confirmation_input(source,[],tmp_path/'audit.json',expected_rows=10)
    blind=read_rows(root/'results/demo/test_blind.csv');path=tmp_path/'blind.csv';blind.to_csv(path,index=False)
    with pytest.raises(ValueError,match='not blind'):
        audit_confirmation_input(path,[path],tmp_path/'overlap.json',expected_rows=10)


def test_real_model_request_never_silently_uses_mock(experiment):
    root,_=experiment;frame=read_rows(root/'results/demo/test_blind.csv')
    with pytest.raises(ValueError,match='adapter'):
        predict_rows(frame,'band_gap',backend='adapter')


def test_bootstrap_preserves_existing_files(tmp_path):
    target=tmp_path/'data/textedge_protocols/leakage_clean/train.csv';target.parent.mkdir(parents=True)
    target.write_text('important original',encoding='utf-8')
    with pytest.raises(FileExistsError):bootstrap(tmp_path)
    assert target.read_text()=='important original'


def test_panel_displays_synthetic_provenance(experiment):
    from textedge_router.dashboard import page
    root,_=experiment;html=page(root)
    assert 'SENTETİK' in html and 'bilimsel başarıyı göstermiyor' in html


def test_cli_entrypoints_have_working_help():
    import subprocess,sys
    modules=['audit','index','dense_retriever','vector_predictor','lexical_predictor','hybrid_predictor',
        'graph_predictor','structured_predictor','hyde_predictor','llmprop_inference','prediction_router_v2',
        'conservative_router','confirmation_router','confirmation_audit','blind_external','external_lockbox_evaluate',
        'robust_split','ood_holdout','ood_evaluate','subset_predictions','mp_enrichment','mp_external_lockbox',
        'mp_robocrys_enrichment','research_analysis','bootstrap','demo','dashboard','predict_new']
    for module in modules:
        result=subprocess.run([sys.executable,'-m','textedge_router.'+module,'--help'],capture_output=True,text=True,timeout=45)
        assert result.returncode==0,(module,result.stderr)


def test_validation_gate_activates_only_supported_challenger(tmp_path):
    directory=tmp_path/'predictions';directory.mkdir()
    ids=[f'validation-{i}' for i in range(80)]
    labels=pd.DataFrame({'material_id':ids,'band_gap':[float(i%7) for i in range(80)],
                         'volume':[float(50+i) for i in range(80)],'is_gap_direct':[i%2 for i in range(80)]})
    path=tmp_path/'validation.csv';labels.to_csv(path,index=False)
    for method in ('llm_prop','structured','vector'):
        frame=labels[['material_id']].copy()
        for prop in PROPERTIES:
            values=labels[prop].to_numpy(dtype=float)
            if method=='structured':pred=values
            elif method=='vector':pred=(1-values) if prop=='is_gap_direct' else values+1000
            else:pred=np.full(len(values),.5) if prop=='is_gap_direct' else values+10
            frame['prediction_'+prop]=pred
        write_csv(frame,directory/EXPERT_FILES[method].format(split='validation'),synthetic=True)
    policy=freeze(directory,path,directory/'policy.json',synthetic=True)
    assert all(route['selected']=='structured' for route in policy['routes'].values())
    # Removing the genuinely stronger expert cannot activate the consistently harmful vector.
    (directory/EXPERT_FILES['structured'].format(split='validation')).unlink()
    fallback=freeze(directory,path,directory/'fallback.json',synthetic=True)
    assert all(route['selected']=='safe_baseline' for route in fallback['routes'].values())


def test_synthetic_mof_graph_has_referential_integrity(experiment):
    root,_=experiment;output=root/'mof_graphrag_expanded/demo/output'
    entities=pd.read_parquet(output/'entities.parquet');edges=pd.read_parquet(output/'relationships.parquet')
    assert set(edges.source)|set(edges.target)<=set(entities.title)
    assert read_json(output/'manifest.json')['synthetic'] is True


def test_new_crystal_prediction_has_all_experts_and_no_labels(experiment):
    from textedge_router.predict_new import predict_new
    root,_=experiment
    result=predict_new('NaCl','NaCl crystallizes in the cubic Fm-3m space group.',backend='mock',root=root)
    assert result['synthetic'] is True
    assert len(result['expert_predictions'])==6
    assert set(result['properties'])==set(PROPERTIES)
    assert all(np.isfinite(v['prediction']) for v in result['properties'].values())


def test_conservative_router_uses_explicit_expert_values_and_disagreement(tmp_path):
    from textedge_router.conservative_router import apply
    from textedge_router.common import write_json
    frame=pd.DataFrame({'material_id':['a','b']})
    for prop in PROPERTIES:
        frame['safe_baseline_'+prop]=[1.,1.]
        frame['router_'+prop]=[999.,999.]
        frame['selected_method_'+prop]=['vector','vector']
        frame['prediction_structured_'+prop]=[1.1,100.]
    source=tmp_path/'source.csv';frame.to_csv(source,index=False)
    policy=tmp_path/'policy.json';write_json(policy,{'synthetic':True,'routes':{
        'band_gap':{'selected':'safe_baseline'},'volume':{'selected':'structured','disagreement_threshold':80},
        'is_gap_direct':{'selected':'safe_baseline'}}})
    result=apply(source,policy,tmp_path/'out.csv')
    assert result.router_band_gap.tolist()==[1.,1.]
    assert result.router_volume.tolist()==[1.,100.]
    assert result.selected_method_volume.tolist()==['safe_baseline','structured']
