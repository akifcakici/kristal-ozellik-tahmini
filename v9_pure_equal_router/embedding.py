"""New masked-only dense vectors. Never load an old raw-text vector index."""
import time
from pathlib import Path
import numpy as np
from tqdm import tqdm
from .common import ROOT, OUT, key, sha, read, save


class Embedder:
    def __init__(self, batch_size=128):
        self.batch_size = batch_size
        self.model = None
        self.path = ROOT / 'external/semantic_models/all-MiniLM-L6-v2'
        files = ('model.safetensors', 'onnx/model_O3.onnx', 'tokenizer.json', 'tokenizer_config.json',
                 'config.json', 'modules.json', '1_Pooling/config.json', 'sentence_bert_config.json')
        self.sources = {name: sha(self.path / name) for name in files}

    def start(self):
        if self.model is not None:
            return
        import os
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(4)
        if torch.cuda.is_available():
            self.model = SentenceTransformer(str(self.path), device='cuda', local_files_only=True)
            print('[embedding] Local MiniLM, CUDA, batch=' + str(self.batch_size), flush=True)
        else:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads, options.inter_op_num_threads = 4, 1
            options.add_session_config_entry('session.intra_op.allow_spinning', '0')
            self.model = SentenceTransformer(str(self.path), backend='onnx', local_files_only=True,
                model_kwargs={'file_name': 'onnx/model_O3.onnx', 'session_options': options, 'export': False})
            print('[embedding] Local MiniLM, CPU ONNX, batch=' + str(self.batch_size), flush=True)
        self.model.max_seq_length = 256
        self.model.eval()

    def encode(self, texts):
        self.start()
        chunks, owners, lengths = [], [], []
        for i, text in enumerate(texts):
            tokens = self.model.tokenizer.encode(text, add_special_tokens=False, verbose=False)
            for begin in range(0, max(1, len(tokens)), 224):
                part = tokens[begin:begin + 224]
                chunks.append(self.model.tokenizer.decode(part))
                owners.append(i)
                lengths.append(max(1, len(part)))
        # A CUDA OOM retries this unfinished chunk at a smaller execution batch;
        # completed disk chunks are preserved and no model is substituted.
        while True:
            try:
                values = self.model.encode(chunks, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False)
                break
            except RuntimeError as exc:
                if 'out of memory' not in str(exc).lower() or self.batch_size <= 1:
                    raise
                self.batch_size = max(1, self.batch_size // 2)
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print('[embedding] OOM: retry same unfinished chunk, batch='+str(self.batch_size),flush=True)
        result = np.zeros((len(texts), 384), dtype=np.float32)
        np.add.at(result, owners, values * np.array(lengths, dtype=np.float32)[:, None])
        norm = np.linalg.norm(result, axis=1, keepdims=True)
        if np.any(norm <= 0):
            raise ValueError('Empty genuine embedding, no replacement vector.')
        return result / norm

    def cached(self, name, texts, context):
        directory = OUT / 'masked_vectors' / name
        directory.mkdir(parents=True, exist_ok=True)
        stamp = key({'texts': texts, 'sources': self.sources, 'pooling': 'token-weighted224', 'context': context})
        manifest = directory / 'complete.json'
        path = directory / 'vectors.npy'
        if manifest.exists():
            meta = read(manifest)
            if meta['stamp'] != stamp or meta['sha256'] != sha(path):
                raise ValueError('Masked dense checkpoint changed: ' + name)
            return np.load(path, mmap_mode='r', allow_pickle=False)
        signature_path = directory / 'signature.json'
        if signature_path.exists() and read(signature_path)['stamp'] != stamp:
            raise ValueError('Partial masked embedding inputs changed; preserve checkpoint.')
        save(signature_path, {'stamp': stamp, 'rows': len(texts)})
        # Exact-string memoization only: no similarity approximation, no row or
        # donor removal. Every original material retains its ID and TRAIN label.
        unique_texts = list(dict.fromkeys(texts))
        text_index = {t:i for i,t in enumerate(unique_texts)}
        inverse = np.array([text_index[t] for t in texts], dtype=int)
        print(f'[embedding] {name}: {len(texts)} rows, {len(unique_texts)} unique MASKED strings.',flush=True)
        parts = []
        for begin in tqdm(range(0, len(unique_texts), 256), desc=name + ' MASKED vectors', unit='batch'):
            part = directory / f'{begin:08d}.npy'
            receipt = Path(str(part) + '.json')
            batch_stamp = key({'parent': stamp, 'begin': begin, 'texts': unique_texts[begin:begin + 256]})
            if part.exists() and receipt.exists():
                old = read(receipt)
                if old['stamp'] != batch_stamp or sha(part) != old['sha256']:
                    raise ValueError('Masked embedding part checksum failed.')
            else:
                values = self.encode(unique_texts[begin:begin + 256])
                tmp = part.with_suffix('.tmp')
                with tmp.open('wb') as f:
                    np.save(f, values)
                tmp.replace(part)
                save(receipt, {'stamp': batch_stamp, 'sha256': sha(part)})
            parts.append(part)
        # Concatenate only genuine completed chunks; matrix is modest (~192 MB for train).
        unique_values = np.concatenate([np.load(p, allow_pickle=False) for p in parts])
        values = unique_values[inverse]
        tmp = path.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.save(f, values)
        tmp.replace(path)
        save(manifest, {'stamp': stamp, 'sha256': sha(path), 'rows': len(texts), 'unique_strings':len(unique_texts),
                        'exact_string_memoization_only':True,'masked_only': True})
        return np.load(path, mmap_mode='r', allow_pickle=False)
