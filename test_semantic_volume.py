"""Leakage and routing regressions for the real semantic experiment."""
import numpy as np
import pandas as pd
import pytest
from semantic_volume_experiment import choose, structural, apply
from semantic_encoder import cached_encode
from semantic_sample_audit import composition_key

def test_composition_proxy_excludes_scaled_training_formula():
    assert composition_key('Ti2O4')==composition_key('TiO2')
    assert composition_key('TiO')!=composition_key('TiO2')

def test_selection_is_independent_of_labels():
    data=pd.DataFrame({'material_id':['a','b','c','d'],'volume':[1,2,3,4]})
    selected=choose(data,2,'fixed:',exclude=['a']).material_id.tolist()
    data['volume']=[9999,-3,0,1]
    assert choose(data,2,'fixed:',exclude=['a']).material_id.tolist()==selected
    assert 'a' not in selected

def test_structural_features_do_not_read_cif_or_targets():
    data=pd.DataFrame({'formula':['SiO2'],'description':['SiO2 is cubic. Si-O bonds are 1.62 Å.'],
                       'cif_structure':['_cell_volume 123'],'volume':[123]})
    before=structural(data,[100])
    data['cif_structure']='_cell_volume 987654';data['volume']=987654
    np.testing.assert_array_equal(before,structural(data,[100]))

def test_router_requires_similarity_and_disagreement():
    rule={'weight':.5,'similarity_min':.8,'disagreement_min':40}
    pred,mask=apply(np.array([100.,100.,100.]),np.array([200.,200.,120.]),np.array([.9,.7,.9]),rule)
    np.testing.assert_array_equal(mask,[True,False,False])
    np.testing.assert_array_equal(pred,[150,100,100])

def test_semantic_cache_rejects_changed_text(tmp_path,monkeypatch):
    monkeypatch.setattr('semantic_encoder.encode',lambda texts:np.ones((len(texts),384),dtype=np.float32))
    path=tmp_path/'vectors.npy'
    cached_encode(['silicon crystal'],path)
    with pytest.raises(ValueError,match='input mismatch'):cached_encode(['different material'],path)

def test_semantic_cache_rejects_corruption(tmp_path,monkeypatch):
    monkeypatch.setattr('semantic_encoder.encode',lambda texts:np.ones((len(texts),384),dtype=np.float32))
    path=tmp_path/'vectors.npy';cached_encode(['silicon'],path)
    np.save(path,np.zeros((1,384),dtype=np.float32))
    with pytest.raises(ValueError,match='Corrupt'):cached_encode(['silicon'],path)
