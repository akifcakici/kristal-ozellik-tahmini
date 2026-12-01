"""Transport-only tests: production never substitutes a model response."""
import json,sqlite3
import pytest
import qwen_research_cache as q

def fixture(monkeypatch,tmp_path,content):
    monkeypatch.setattr(q,'DB',tmp_path/'qwen.sqlite3')
    monkeypatch.setattr(q,'model_digest',lambda:'fixed-real-model-digest')
    calls=[]
    class Response:
        def json(self):return {'message':{'content':content}}
        def raise_for_status(self):pass
    def post(*args,**kwargs):calls.append(kwargs['json']);return Response()
    monkeypatch.setattr(q.requests,'post',post)
    return calls

def test_completed_crystal_never_requests_qwen_twice(monkeypatch,tmp_path):
    calls=fixture(monkeypatch,tmp_path,json.dumps({'0':[True,True,'']}))
    record={'material_id':'unit-test-id','formula':'Si','description':'cubic','needs_hyde':False}
    first=q.decide([record]);second=q.decide([record])
    assert first==second and len(calls)==1
    assert calls[0]['model']=='qwen3:4b'

def test_malformed_response_is_preserved_and_never_faked(monkeypatch,tmp_path):
    calls=fixture(monkeypatch,tmp_path,'invalid JSON')
    record={'material_id':'unit-test-id','formula':'Si','description':'cubic','needs_hyde':True}
    for _ in range(2):
        with pytest.raises(RuntimeError,match='valid final JSON'):q.decide([record])
    assert len(calls)==1
    with sqlite3.connect(q.DB) as db:
        assert db.execute('select count(*) from responses').fetchone()[0]==1
        assert db.execute('select count(*) from crystals').fetchone()[0]==0
