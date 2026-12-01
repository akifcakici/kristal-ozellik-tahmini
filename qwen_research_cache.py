"""Mandatory local Qwen inference, durable raw-response and per-crystal SQLite cache.

No heuristic replacement, other-model substitution or fabricated response.
Missing HyDE fields are repaired with individually cached real Qwen calls.
"""
import hashlib,json,re,sqlite3,time
from pathlib import Path
import requests
from tqdm import tqdm
from filelock import FileLock
from textedge_router.common import ROOT

MODEL='qwen3:4b'
URL='http://localhost:11434'
DB=ROOT/'results/real_research/qwen_responses.sqlite3'
VERSION='structure-router-hyde-v1'

def connect():
    DB.parent.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(DB,timeout=60)
    db.execute('pragma journal_mode=WAL');db.execute('pragma synchronous=FULL')
    db.execute('create table if not exists responses (key text primary key, request text, response text, created real)')
    db.execute('create table if not exists crystals (key text primary key, material_id text, result text, response_key text)')
    db.execute('create table if not exists invalid_crystals (key text, result text, response_key text, reason text, invalidated real)')
    return db

def model_digest():
    response=requests.get(URL+'/api/tags',timeout=15);response.raise_for_status()
    matches=[m for m in response.json()['models'] if m['name'] in (MODEL,MODEL+':latest')]
    if not matches:raise RuntimeError('Required real qwen3:4b model is not installed')
    return matches[0]['digest']

def key(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def _clean_text(value):
    if not isinstance(value,str):return ''
    value=re.sub(r'<think\b[^>]*>.*?</think\s*>','',value,flags=re.I|re.S)
    value=re.sub(r'<think\b[^>]*>.*$','',value,flags=re.I|re.S)
    return re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$','',value,flags=re.I).strip()


def _decode(content):
    if isinstance(content,(dict,list)):return content
    text=_clean_text(content)
    try:return json.loads(text)
    except ValueError:
        decoder=json.JSONDecoder()
        for match in re.finditer(r'[\[{]',text):
            try:return decoder.raw_decode(text[match.start():])[0]
            except ValueError:continue
        raise ValueError('No final JSON object in Qwen response')


def _hypothesis(value):
    if isinstance(value,dict):value=value.get('hypothesis',value.get('text',value.get('content','')))
    text=_clean_text(value)
    if text.startswith('{'):
        try:return _hypothesis(json.loads(text))
        except ValueError:return ''
    if text.lower() in ('null','none','n/a','""'):return ''
    return ' '.join(text.split())


def _tuple(value):
    if isinstance(value,dict):
        value=[value.get('valid',value.get('v',value.get('structure_valid'))),
               value.get('correct',value.get('r',value.get('permit_volume_correction'))),
               value.get('hypothesis',value.get('h',''))]
    if not isinstance(value,(list,tuple)) or len(value)<2:return None
    if type(value[0]) is not bool or type(value[1]) is not bool:return None
    return [value[0],value[1],_hypothesis(value[2] if len(value)>2 else '')]


def _request(db,digest,request,legacy_request=None):
    request_key=key({'digest':digest,'request':request})
    saved=db.execute('select response from responses where key=?',(request_key,)).fetchone()
    if not saved and legacy_request is not None:
        legacy_key=key({'digest':digest,'request':legacy_request})
        saved=db.execute('select response from responses where key=?',(legacy_key,)).fetchone()
        if saved:request_key=legacy_key
    if saved:
        try:response=json.loads(saved[0])
        except ValueError:return {'error':'Malformed cached transport response'},request_key
    else:
        http=requests.post(URL+'/api/chat',json=request,timeout=600)
        try:response=http.json()
        except ValueError:response={'error':http.text,'status_code':http.status_code}
        db.execute('insert or replace into responses values (?,?,?,?)',
                   (request_key,json.dumps(request),json.dumps(response),time.time()))
        db.commit();http.raise_for_status()
    return response,request_key


def _repair(db,digest,record,value):
    """Retain valid routing booleans; ask Qwen only for the missing hypothesis."""
    hypothesis_only=value is not None
    for attempt,budget in enumerate((512,1024,2048),start=1):
        if hypothesis_only:
            schema={'type':'object','properties':{'hypothesis':{'type':'string','minLength':1}},
                    'required':['hypothesis'],'additionalProperties':False}
            task='Return a nonempty hypothesis: an English structural retrieval phrase of 12 to 20 words.'
        else:
            schema={'type':'object','properties':{'valid':{'type':'boolean'},'correct':{'type':'boolean'},
                    'hypothesis':{'type':'string','minLength':1 if record['needs_hyde'] else 0}},
                    'required':['valid','correct','hypothesis'],'additionalProperties':False}
            task=('Return valid (formula/structure consistency), correct (permit a validation-trained volume '
                  'correction), and hypothesis. If needs_hyde is true, hypothesis must be a nonempty '
                  'English structural retrieval phrase of 12 to 20 words; otherwise it may be empty.')
        prompt=(task+' Use the supplied structural evidence. Do not predict numerical properties or '
                'include material IDs. Return JSON only. /no_think\nCrystal: '
                +json.dumps(record,ensure_ascii=False,separators=(',',':')))
        request={'model':MODEL,'stream':False,'think':False,'format':schema,'keep_alive':'30m',
            'messages':[{'role':'system','content':'Respond with final JSON only. /no_think'},
                        {'role':'user','content':prompt}],
            'options':{'temperature':0,'seed':2718+attempt,'num_predict':budget,'num_ctx':4096,'num_thread':8}}
        print(f"[Qwen repair {attempt}/3] {record['material_id']}: single-crystal {'HyDE' if hypothesis_only else 'decision'}",flush=True)
        response,response_key=_request(db,digest,request)
        if response.get('error'):continue
        try:decoded=_decode(response.get('message',{}).get('content',''))
        except (ValueError,TypeError):continue
        if hypothesis_only:
            text=_hypothesis(decoded)
            repaired=[value[0],value[1],text] if text else None
        else:repaired=_tuple(decoded)
        if repaired is not None and (not record['needs_hyde'] or repaired[2]):return repaired,response_key
    raise RuntimeError('Real Qwen repair failed after 3 cached attempts for '+record['material_id']+
                       '; raw responses retained. No synthetic hypothesis was substituted.')


def _save(db,identity,record,value,digest,response_key,repair_key=None):
    result={'material_id':record['material_id'],'valid':value[0],'correct':value[1],
            'hypothesis':value[2],'model':MODEL,'model_digest':digest,
            'response_key':response_key,'synthetic':False}
    if repair_key:result['repair_response_key']=repair_key
    db.execute('insert or replace into crystals values (?,?,?,?)',
               (identity,record['material_id'],json.dumps(result),repair_key or response_key))
    db.commit()
    return result

def decide(records):
    digest=model_digest();output={};pending=[];repairs=[]
    with FileLock(str(DB)+'.lock',timeout=14400),connect() as db:
        for record in records:
            identity=key({'version':VERSION,'model_digest':digest,'record':record})
            cached=db.execute('select result,response_key from crystals where key=?',(identity,)).fetchone()
            if not cached:
                pending.append((identity,record));continue
            try:
                result=json.loads(cached[0]);value=_tuple(result)
                usable=(isinstance(result,dict) and result.get('model')==MODEL and
                        result.get('model_digest')==digest and result.get('synthetic') is False and
                        result.get('material_id')==record['material_id'] and value is not None)
            except (ValueError,TypeError):result=None;value=None;usable=False
            if usable and (not record['needs_hyde'] or value[2]):
                result['hypothesis']=value[2];output[record['material_id']]=result
                if json.dumps(result)!=cached[0]:
                    db.execute('update crystals set result=? where key=?',(json.dumps(result),identity));db.commit()
                continue
            db.execute('insert into invalid_crystals values (?,?,?,?,?)',
                       (identity,cached[0],cached[1],'Incomplete/invalid crystal decision or required HyDE',time.time()))
            db.execute('delete from crystals where key=?',(identity,));db.commit()
            repairs.append((identity,record,value if usable else None,cached[1]))
        for identity,record,value,original_key in repairs:
            value,repair_key=_repair(db,digest,record,value)
            output[record['material_id']]=_save(db,identity,record,value,digest,original_key,repair_key)
        for offset in tqdm(range(0,len(pending),12),desc='Real qwen3:4b batches',unit='batch'):
            batch=pending[offset:offset+12]
            compact=[[i,record['formula'],record['description'],record.get('element_graph',[]),
                      record.get('dense_neighbors',[]),record['needs_hyde']] for i,(_,record) in enumerate(batch)]
            prompt=('You are a crystal-structure retrieval router. For each indexed record return a tuple '
                '[structure_valid, permit_volume_correction, hypothesis]. structure_valid means its formula and '
                'structural description are plausible and consistent. permit_volume_correction is your decision '
                'whether semantic/element-graph evidence and a validation-trained residual expert may refine LLM-Prop; '
                'use false for contradictory or insufficient structural evidence. Do not predict a numerical target. '
                'If needs_hyde=true, hypothesis must be an English structural retrieval phrase of 12 to 20 words; '
                'otherwise hypothesis must be empty. Do not copy neighbor identities into the hypothesis. '
                'Return compact JSON with no indentation or newlines, keyed by i. '
                'Each input tuple is [i, formula, description, element_graph, dense_neighbors, needs_hyde]. Records: '
                +json.dumps(compact,ensure_ascii=False,separators=(',',':')))
            tuple_schema={'type':'array','prefixItems':[{'type':'boolean'},{'type':'boolean'},{'type':'string'}],
                          'minItems':3,'maxItems':3}
            schema={'type':'object','properties':{str(i):tuple_schema for i in range(len(batch))},
                    'required':[str(i) for i in range(len(batch))],'additionalProperties':False}
            legacy_request={'model':MODEL,'stream':False,'think':False,'format':schema,'keep_alive':'30m',
                'messages':[{'role':'user','content':prompt}],
                'options':{'temperature':0,'seed':2718,'num_predict':1024,'num_ctx':4096,'num_thread':8}}
            request={**legacy_request,
                'messages':[{'role':'system','content':'Return final JSON only, without thinking blocks. /no_think'},
                            {'role':'user','content':prompt}],
                'options':{**legacy_request['options'],'num_predict':2048}}
            response,request_key=_request(db,digest,request,legacy_request)
            if response.get('error'):raise RuntimeError('Cached Qwen failure: '+str(response['error']))
            try:decoded=_decode(response['message']['content'])
            except (KeyError,ValueError,TypeError) as exc:raise RuntimeError('Qwen did not produce valid final JSON; raw response retained') from exc
            row_repairs=[]
            for i,(identity,record) in enumerate(batch):
                if isinstance(decoded,dict):raw_value=decoded.get(str(i),decoded.get(record['material_id']))
                elif isinstance(decoded,list) and i<len(decoded):raw_value=decoded[i]
                else:raw_value=None
                value=_tuple(raw_value)
                if value is None or (record['needs_hyde'] and not value[2]):
                    row_repairs.append((identity,record,value));continue
                output[record['material_id']]=_save(db,identity,record,value,digest,request_key)
            # Save every good row before retrying any incomplete row.
            for identity,record,value in row_repairs:
                value,repair_key=_repair(db,digest,record,value)
                output[record['material_id']]=_save(db,identity,record,value,digest,request_key,repair_key)
    return output
