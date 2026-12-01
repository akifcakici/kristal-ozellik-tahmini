"""Pinned MiniLM semantic embeddings, full-text chunk pooling and resumable caches."""
from functools import lru_cache
from pathlib import Path
import hashlib, json, time
import numpy as np
from textedge_router.common import ROOT, write_json, sha256

MODEL_ID = 'sentence-transformers/all-MiniLM-L6-v2'
REVISION = 'c9745ed1d9f207416be6d2e6f8de32d1f16199bf'
MODEL_PATH = ROOT / 'external/semantic_models/all-MiniLM-L6-v2'
NAME = 'minilm_l6_chunked384'
DIM = 384

@lru_cache(maxsize=1)
def encoder():
    import torch
    from sentence_transformers import SentenceTransformer
    from huggingface_hub import snapshot_download
    torch.set_num_threads(4)
    if not (MODEL_PATH/'model.safetensors').exists():
        snapshot_download(MODEL_ID, revision=REVISION, local_dir=MODEL_PATH,
            allow_patterns=['*.json','*.txt','model.safetensors','1_Pooling/*'])
    import onnxruntime as ort
    options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
    options.add_session_config_entry('session.intra_op.allow_spinning','0')
    if not (MODEL_PATH/'onnx/model_O3.onnx').exists():
        from sentence_transformers import export_optimized_onnx_model
        original=SentenceTransformer(str(MODEL_PATH),backend='onnx',model_kwargs={'session_options':options,'export':True})
        export_optimized_onnx_model(original,'O3',str(MODEL_PATH))
    model = SentenceTransformer(str(MODEL_PATH),backend='onnx',model_kwargs={
        'file_name':'onnx/model_O3.onnx','session_options':options,'export':False})
    model.max_seq_length = 256
    model.eval()
    return model

def encode(texts,max_tokens=None):
    model = encoder()
    chunks, owners, weights = [], [], []
    for i, text in enumerate(texts):
        tokens = model.tokenizer.encode(str(text), add_special_tokens=False, verbose=False)
        if max_tokens is not None:tokens=tokens[:max_tokens]
        chunk_size=max_tokens or 224
        for start in range(0, max(1, len(tokens)), chunk_size):
            part = tokens[start:start+chunk_size]
            chunks.append(model.tokenizer.decode(part)); owners.append(i); weights.append(max(1,len(part)))
    if not chunks: return np.empty((0,DIM), dtype=np.float32)
    vectors = model.encode(chunks, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    out = np.zeros((len(texts),DIM), dtype=np.float32)
    np.add.at(out,owners,vectors*np.asarray(weights,dtype=np.float32)[:,None])
    out /= np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-12)
    return out

def cached_encode(texts, path, max_tokens=None):
    from filelock import FileLock
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(path)+'.lock',timeout=14400):
        return _cached_encode(texts,path,max_tokens)

def _cached_encode(texts,path,max_tokens):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    pooling='token-weighted full-text 224-token chunks' if max_tokens is None else f'mean pooling first {max_tokens} content tokens'
    signature={'model':MODEL_ID,'revision':REVISION,'backend':'onnx_O3_fp32','pooling':pooling,
               'text_sha256':hashlib.sha256(json.dumps(list(texts),ensure_ascii=False).encode()).hexdigest(),'rows':len(texts)}
    meta=Path(str(path)+'.json'); parts=Path(str(path)+'.parts'); parts.mkdir(exist_ok=True)
    if meta.exists():
        old=json.loads(meta.read_text())
        if any(old.get(k)!=v for k,v in signature.items()): raise ValueError('Semantic cache input mismatch: '+str(path))
        if path.exists() and old.get('complete'):
            if sha256(path)!=old['sha256']: raise ValueError('Corrupt embedding cache')
            print('[cache]',path.name,'loaded;',old['rows'],'semantic vectors',flush=True)
            return np.load(path,mmap_mode='r')
    write_json(meta,{**signature,'complete':False})
    start_time=time.monotonic(); all_parts=[]
    from tqdm import tqdm
    for start in tqdm(range(0,len(texts),256),desc=path.name,unit='chunk'):
        target=parts/f'{start:08d}.npy'
        if not target.exists():
            vectors=encode(texts[start:start+256],max_tokens=max_tokens) if max_tokens else encode(texts[start:start+256])
            temporary=Path(str(target)+'.tmp')
            with temporary.open('wb') as stream:np.save(stream,vectors)
            temporary.replace(target)
        all_parts.append(target)
        if start%2048==0: print(path.name,start,'/',len(texts),'seconds',round(time.monotonic()-start_time),flush=True)
    out=np.concatenate([np.load(p) for p in all_parts])
    temporary=Path(str(path)+'.tmp')
    with temporary.open('wb') as stream:np.save(stream,out)
    temporary.replace(path)
    write_json(meta,{**signature,'complete':True,'sha256':sha256(path),'synthetic':False})
    return out

if __name__=='__main__':
    print(encode(['A cubic crystal of silicon.', 'A monoclinic titanium germanide.']).shape,flush=True)
