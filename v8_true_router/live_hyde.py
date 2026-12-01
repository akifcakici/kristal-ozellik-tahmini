"""Real local Qwen + pinned local MiniLM; writes ONLY a new V8 SQLite cache."""
import hashlib
import json
import re
import sqlite3
from pathlib import Path
import numpy as np
import requests

MODEL = 'qwen3:4b'
ENDPOINT = 'http://localhost:11434'


def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def model_digest():
    response = requests.get(ENDPOINT + '/api/tags', timeout=30)
    response.raise_for_status()
    matches = [m for m in response.json().get('models', []) if m.get('name') == MODEL or m.get('model') == MODEL]
    if len(matches) != 1 or not matches[0].get('digest'):
        raise ValueError('Real local qwen3:4b identity unavailable; no substitute model.')
    return matches[0]['digest']


class HyDECache:
    def __init__(self, directory, config):
        self.directory, self.config = Path(directory), config
        self.db = sqlite3.connect(self.directory / 'hyde_v8.sqlite3')
        self.db.execute('pragma journal_mode=DELETE')
        self.db.execute('create table if not exists hypothesis (key text primary key, payload text not null)')
        self.db.execute('create table if not exists embedding (key text primary key, vector blob not null, sha text not null)')
        self.db.commit()
        self.encoder = None

    def close(self):
        self.db.close()

    def hypothesis(self, mid, formula, description):
        prompt = ('Create a short hypothetical crystallographic description to retrieve similar materials. '
                  'Describe composition, bonding and plausible symmetry. Do not predict numerical volume, '
                  'band gap or direct/indirect labels. A hypothesis is not measured evidence. '
                  'Return JSON with one nonempty string field hypothesis. /no_think\n'
                  + json.dumps({'material_id': mid, 'formula': formula, 'description': description[:1800]}, ensure_ascii=False))
        signature = {'prompt': prompt, 'model_digest': self.config['qwen_digest'], 'think': False,
                     'temperature': 0, 'seed': 82026, 'num_predict': 1024}
        cache_key = key(signature)
        row = self.db.execute('select payload from hypothesis where key=?', (cache_key,)).fetchone()
        if row:
            payload = json.loads(row[0])
            if payload['signature'] != signature or not payload['hypothesis'].strip():
                raise ValueError('Invalid V8 hypothesis checkpoint.')
            return payload['hypothesis']
        error = None
        for attempt in range(3):
            try:
                response = requests.post(ENDPOINT + '/api/chat', json={
                    'model': MODEL, 'stream': False, 'think': False, 'keep_alive': '10m',
                    'messages': [{'role': 'user', 'content': prompt}],
                    'format': {'type': 'object', 'properties': {'hypothesis': {'type': 'string'}},
                               'required': ['hypothesis'], 'additionalProperties': False},
                    'options': {'temperature': 0, 'seed': 82026, 'num_predict': 1024, 'num_ctx': 4096}}, timeout=300)
                response.raise_for_status()
                body = response.json()
                if body.get('model') != MODEL:
                    raise ValueError('Ollama returned a different model.')
                raw = body.get('message', {}).get('content', '')
                clean = re.sub(r'<think>.*?</think>', '', raw, flags=re.S).strip()
                clean = re.sub(r'^```(?:json)?\s*|\s*```$', '', clean).strip()
                parsed = json.loads(clean)
                text = parsed.get('hypothesis')
                if not isinstance(text, str) or len(text.strip()) < 20 or not body.get('done'):
                    raise ValueError('Empty/incomplete genuine Qwen hypothesis.')
                if body.get('done_reason') == 'length':
                    raise ValueError('Qwen token limit reached; no truncated hypothesis accepted.')
                payload = {'signature': signature, 'hypothesis': text.strip(), 'raw_response': body}
                self.db.execute('insert into hypothesis values (?,?)', (cache_key, json.dumps(payload, ensure_ascii=False)))
                self.db.commit()  # each actual response is durable immediately
                return text.strip()
            except (requests.RequestException, ValueError, KeyError) as exc:
                error = exc
                print(f'[Qwen retry {attempt + 1}/3] {mid}: {exc}', flush=True)
        raise RuntimeError('Real HyDE generation failed; cache retained; no rule-based replacement: ' + mid) from error

    def encode_one(self, text):
        signature = {'text': text, 'local_embedding_sources': self.config['embedding_sources'],
                     'pooling': 'token-weighted full-text 224-token chunks'}
        cache_key = key(signature)
        row = self.db.execute('select vector,sha from embedding where key=?', (cache_key,)).fetchone()
        if row:
            if hashlib.sha256(row[0]).hexdigest() != row[1]:
                raise ValueError('V8 HyDE vector checksum mismatch.')
            vector = np.frombuffer(row[0], dtype=np.float32).copy()
        else:
            if self.encoder is None:
                import os
                os.environ['HF_HUB_OFFLINE'] = '1'
                os.environ['TRANSFORMERS_OFFLINE'] = '1'
                import torch
                import onnxruntime as ort
                from sentence_transformers import SentenceTransformer
                torch.set_num_threads(4)
                options = ort.SessionOptions()
                options.intra_op_num_threads, options.inter_op_num_threads = 4, 1
                options.add_session_config_entry('session.intra_op.allow_spinning', '0')
                self.encoder = SentenceTransformer(self.config['embedding_path'], backend='onnx',
                    local_files_only=True, model_kwargs={'file_name': 'onnx/model_O3.onnx',
                                                         'session_options': options, 'export': False})
                self.encoder.max_seq_length = 256
                self.encoder.eval()
            tokens = self.encoder.tokenizer.encode(text, add_special_tokens=False, verbose=False)
            chunks = [tokens[i:i + 224] for i in range(0, max(1, len(tokens)), 224)]
            pieces = [self.encoder.tokenizer.decode(c) for c in chunks]
            vectors = self.encoder.encode(pieces, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
            vector = np.sum(vectors * np.array([max(1, len(c)) for c in chunks])[:, None], axis=0)
            vector = (vector / np.linalg.norm(vector)).astype(np.float32)
            blob = vector.tobytes()
            self.db.execute('insert into embedding values (?,?,?)', (cache_key, blob, hashlib.sha256(blob).hexdigest()))
            self.db.commit()
        if vector.shape != (384,) or not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector), 1, atol=.01):
            raise ValueError('Invalid real HyDE embedding.')
        return vector
