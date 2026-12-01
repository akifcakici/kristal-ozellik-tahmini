"""Minimal genuine LLM-Prop re-inference for changed common-mask input IDs.

Published weights/normalization stay frozen. No fitting, target reads, raw
geometry or old-feature arrays. Compatible historical predictions are reused.
"""
import json
import os
from pathlib import Path
import numpy as np
from tqdm import tqdm
from .common import OUT, read, save, sha, key
from .inputs import assert_packet


def refresh(role, prop, packets, metadata, expected_checkpoint_sha, source_hashes):
    checkpoint = Path(metadata['checkpoint'])
    if metadata['checkpoint_sha256'] != expected_checkpoint_sha or sha(checkpoint) != expected_checkpoint_sha:
        raise ValueError('Frozen official LLM-Prop checkpoint changed.')
    source_hashes[str(checkpoint)] = expected_checkpoint_sha
    directory = OUT / 'baseline_refresh' / role
    directory.mkdir(parents=True, exist_ok=True)
    cache = directory / (prop + '.jsonl')
    signature_path = directory / (prop + '.signature.json')
    signature = {'checkpoint_sha256':expected_checkpoint_sha,'property':prop,'max_length':888,
                 'packets':[[r['material_id'],r['payload_sha256']] for r in packets],
                 'input':'exact V9 common masked_description; no second historical preprocessing',
                 'code_sha256':sha(__file__),'device':'cpu','normalization':'raw'}
    if signature_path.exists() and read(signature_path) != signature:
        raise ValueError('Partial common-mask baseline inference context changed.')
    if not signature_path.exists():
        save(signature_path, signature)
    allowed = {r['material_id']:r for r in packets}
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding='utf-8').splitlines():
            record = json.loads(line)
            mid = record['material_id']
            if mid not in allowed or record['payload_sha256'] != allowed[mid]['payload_sha256'] or mid in done:
                raise ValueError('Changed/duplicate common-mask baseline checkpoint.')
            value = float(record['raw_prediction'])
            if not np.isfinite(value):
                raise ValueError('Nonfinite real baseline checkpoint.')
            done[mid] = value
    pending = [r for r in packets if r['material_id'] not in done]
    if pending:
        import torch
        from textedge_router.official_llmprop import load_model
        print(f'[LLM-Prop equal-mask refresh] {role}/{prop}: {len(pending)} changed rows; frozen official weights, NO training.',flush=True)
        model, tokenizer, loaded = load_model(prop, checkpoint=checkpoint, threads=4)
        if loaded['checkpoint_sha256'] != expected_checkpoint_sha:
            raise ValueError('Loaded checkpoint differs from the genuine cached model.')
        with cache.open('a',encoding='utf-8') as stream, torch.inference_mode():
            for begin in tqdm(range(0,len(pending),8),desc=role+' '+prop+' common-mask baseline',unit='batch'):
                rows = pending[begin:begin+8]
                for row in rows:
                    assert_packet(row)
                # Already canonical/masked: calling the old preprocess here
                # would prepend CLS again and break input equality.
                encoded = tokenizer([r['masked_description'] for r in rows],padding=True,truncation=True,
                                    max_length=888,return_tensors='pt')
                _, prediction = model(encoded.input_ids,encoded.attention_mask)
                values = prediction.flatten().cpu().numpy()
                for row,value in zip(rows,values):
                    value = float(value)
                    if not np.isfinite(value):
                        raise ValueError('Official common-mask baseline returned nonfinite output.')
                    entry = {'material_id':row['material_id'],'payload_sha256':row['payload_sha256'],
                             'raw_prediction':value,'official_checkpoint_sha256':expected_checkpoint_sha}
                    stream.write(json.dumps(entry,ensure_ascii=False)+'\n')
                    done[row['material_id']] = value
                stream.flush()
                os.fsync(stream.fileno())
        del model
    for path in (cache,signature_path):
        source_hashes[str(path)] = sha(path)
    return done
