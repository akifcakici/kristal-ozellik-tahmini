"""Real published LLM-Prop weights, strict active-key validation, CPU inference.

Architecture and preprocessing follow vertaix/LLM-Prop (MIT). Only the unused
legacy FC/RNN/CNN keys shipped in the official state dict are ignored.
"""
from pathlib import Path
import argparse,importlib.util,json,re,time
import numpy as np
import pandas as pd
from .common import ROOT,PROPERTIES,read_rows,write_csv,write_json,sha256


def stopwords():
    words=set()
    for path in (ROOT/'external/LLM-Prop/upstream/stopwords/en').glob('*.txt'):
        words.update(path.read_text(encoding='utf-8').splitlines())
    return {w.strip() for w in words if w.strip() and not w.isdigit()}-{'one','two','three','four','five','six','seven','eight','nine'}


def preprocess(text,words):
    text=' '.join(w for w in str(text).split() if w.lower() not in words)
    text=re.sub(r'\d+(\.\d+)?(?:–\d+(\.\d+)?)?\s*Å','[NUM]',text)
    text=re.sub(r'\d+(\.\d+)?(?:–\d+(\.\d+)?)?\s*(?:°|degrees)','[ANG]',text)
    return '[CLS] '+text.strip()


def load_model(property_name,checkpoint=None,threads=4):
    import torch
    from transformers import AutoTokenizer,T5Config,T5EncoderModel
    torch.set_num_threads(threads)
    path=Path(checkpoint) if checkpoint else ROOT/f'external/LLM-Prop/official_artifacts/paper_release/checkpoints/llmprop_{property_name}_prediction_best_checkpoint.pt'
    state=torch.load(path,map_location='cpu',weights_only=True)
    state={k.removeprefix('module.'):v for k,v in state.items()}
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'external/LLM-Prop/upstream/tokenizers/t5_tokenizer_trained_on_modified_part_of_C4_and_textedge',local_files_only=True)
    tokenizer.add_tokens(['[CLS]']);tokenizer.add_tokens(['[NUM]','[ANG]'])
    config=T5Config(vocab_size=state['model.shared.weight'].shape[0],d_model=512,d_kv=64,d_ff=1024,
                    num_layers=8,num_decoder_layers=8,num_heads=6,feed_forward_proj='gated-gelu',dropout_rate=.1)
    source=ROOT/'external/LLM-Prop/upstream/llmprop_model.py'
    spec=importlib.util.spec_from_file_location('official_llmprop_architecture',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    model=module.T5Predictor(T5EncoderModel(config),512,pooling='cls')
    active={k:v for k,v in state.items() if k.startswith(('model.','linear_regressor.'))}
    ignored=[k for k in state if k not in active]
    if any(not k.startswith(('fc_','rnn.','rnn_fc.','convs.','cnn_fc.')) for k in ignored):raise ValueError('Unexpected unused weights')
    model.load_state_dict(active,strict=True);model.eval()
    if len(tokenizer)!=config.vocab_size:raise ValueError(f'Tokenizer {len(tokenizer)} != checkpoint vocabulary {config.vocab_size}')
    return model,tokenizer,{'checkpoint':str(path),'checkpoint_sha256':sha256(path),
                          'ignored_legacy_keys':ignored,'active_keys_loaded_strictly':True,'synthetic':False}


def infer(path,property_name,output,*,batch_size=8,max_length=888,threads=4,checkpoint=None):
    import torch
    inputs=read_rows(path);output=Path(output);cache=Path(str(output)+'.jsonl');signature_path=Path(str(cache)+'.manifest.json')
    model,tokenizer,metadata=load_model(property_name,checkpoint,threads)
    signature={'input_sha256':sha256(path),'checkpoint_sha256':metadata['checkpoint_sha256'],'max_length':max_length,'preprocessing':'official_all'}
    if cache.exists() and (not signature_path.exists() or json.loads(signature_path.read_text())!=signature):
        raise ValueError('Inference resume inputs changed')
    write_json(signature_path,signature);cached={}
    if cache.exists():
        for line in cache.read_text(encoding='utf-8').splitlines():
            row=json.loads(line);cached[row['material_id']]=row
    pending=inputs.loc[~inputs.material_id.isin(cached)];words=stopwords();started=time.monotonic()
    output.parent.mkdir(parents=True,exist_ok=True)
    with cache.open('a',encoding='utf-8') as stream,torch.inference_mode():
        for offset in range(0,len(pending),batch_size):
            batch=pending.iloc[offset:offset+batch_size]
            encoded=tokenizer([preprocess(t,words) for t in batch.description],padding=True,truncation=True,
                              max_length=max_length,return_tensors='pt')
            _,raw=model(encoded.input_ids,encoded.attention_mask)
            values=raw.flatten().cpu().numpy()
            for material_id,value in zip(batch.material_id,values):
                row={'material_id':material_id,'raw_prediction_'+property_name:float(value)}
                cached[material_id]=row;stream.write(json.dumps(row)+'\n')
            stream.flush()
            if offset%32==0:print(property_name,min(offset+len(batch),len(pending)),'/',len(pending),'seconds',round(time.monotonic()-started,1),flush=True)
    result=pd.DataFrame([cached[mid] for mid in inputs.material_id]);write_csv(result,output,**metadata,max_length=max_length,normalization='raw')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--property',choices=PROPERTIES,required=True);p.add_argument('--output',required=True)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--max-length',type=int,default=888);p.add_argument('--threads',type=int,default=4);p.add_argument('--checkpoint');a=p.parse_args()
    infer(a.input,a.property,a.output,batch_size=a.batch_size,max_length=a.max_length,threads=a.threads,checkpoint=a.checkpoint)


if __name__=='__main__':main()
