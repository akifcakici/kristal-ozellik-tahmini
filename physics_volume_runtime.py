"""Cache-only data preparation for the v4 volume experts.

No LLM, embedding, download, CIF geometry, or cell-volume calculation is called.
The one missing guard neighbor-ID table is computed from existing vectors.
"""
from pathlib import Path
from collections import Counter
import hashlib
import importlib.metadata
import json
import sqlite3

import numpy as np
import pandas as pd
from tqdm import tqdm

from textedge_router.common import ROOT, read_json, write_json, sha256
from textedge_router.composition import fractional_composition
from physics_volume_features import (SCHEMA, ELEMENTS, cell_metadata,
    composition_fractions, symmetry_features, radius_snapshot)

DEV = ROOT / 'results/real_research/semantic_v2'
V3 = ROOT / 'results/real_research/semantic_v3'
TRAIN = ROOT / 'data/textedge_real/leakage_clean/train.csv'
ARMS = ('Vector_augmented', 'ElementGraph_augmented', 'HyDE_augmented')
COHORTS = ('standard', 'composition_ood', 'structural_stress')
VERSION = 'physics-volume-v4.1'
INPUTS = ('material_id', 'formula', 'description', 'cif_structure')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save(path, value):
    path = Path(path)
    temporary = Path(str(path) + '.tmp')
    write_json(temporary, value)
    temporary.replace(path)
    return value


def npz(path, **values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **values)
    temporary.replace(path)


def frozen(path, value):
    if Path(path).exists():
        if read_json(path) != value:
            raise ValueError('Frozen v4 source/definition changed: ' + str(path))
    else:
        save(path, value)


def verify(files):
    for path, expected in files.items():
        if sha256(path) != expected:
            raise ValueError('Frozen input changed: ' + path)


def frame(path, columns):
    return pd.read_csv(path, usecols=list(columns), dtype=str, keep_default_na=False)


def graph_fractions(formula):
    # Match the original publication graph arithmetic/dtype exactly; avoid
    # changing pure-Graph ties through float32 rounding or a new graph formula.
    values = fractional_composition(formula)
    if not set(values).issubset(ELEMENTS):
        raise ValueError('Element outside the original graph feature schema.')
    return np.array([values.get(element, 0.) for element in ELEMENTS], dtype=float)


def weighted_median(values, weights):
    finite = np.isfinite(values)
    w = np.where(finite, weights, 0.)
    mass = w.sum(axis=1)
    order = np.argsort(np.where(finite, values, np.inf), axis=1, kind='stable')
    sorted_values = np.take_along_axis(values, order, axis=1)
    cumulative = np.cumsum(np.take_along_axis(w, order, axis=1), axis=1)
    index = np.argmax(cumulative >= mass[:, None] / 2., axis=1)
    result = sorted_values[np.arange(len(values)), index]
    # Zero is the identity log correction, with a separate unavailable flag.
    return np.where(mass > 0, result, 0.), mass


class Sources:
    def __init__(self, publication, output):
        self.publication, self.output = Path(publication).resolve(), Path(output).resolve()
        self.base_protocol = read_json(self.publication / 'protocol.json')
        self.prediction_lock = read_json(self.publication / 'all_predictions_frozen.json')
        verify(self.prediction_lock['artifacts'])
        self.candidates = Path(self.base_protocol['candidate_source'])
        self.output.mkdir(parents=True, exist_ok=True)
        paths = [self.publication / 'protocol.json', self.publication / 'all_predictions_frozen.json',
                 self.candidates, TRAIN, DEV / 'train_dense.npy', DEV / 'train_dense.npy.json',
                 DEV / 'llmprop_residual_train.csv', V3 / 'router_policy_frozen.json', V3 / 'stacked_model.joblib']
        for split in ('validation', 'guard'):
            paths += [DEV / f'{split}_blind.csv', DEV / f'{split}_labels.csv', DEV / f'llmprop_{split}.csv',
                      DEV / f'{split}_retrieval_dense.npy', DEV / f'{split}_retrieval_dense.npy.json',
                      DEV / f'{split}_hyde_dense.npy', DEV / f'qwen_{split}_decisions.json',
                      DEV / f'{split}_retrieval.npz', V3 / f'{split}_meta.npz']
        paths.append(self.publication / 'validation_controls/publication_neighbor_arms.npz')
        for split in COHORTS:
            directory = self.publication / 'cohorts' / split
            paths += [directory / f'{split}_blind.csv', directory / 'predictions.csv',
                      directory / 'publication_neighbor_arms.npz', directory / f'{split}_retrieval_dense.npy',
                      directory / f'{split}_retrieval_dense.npy.json', directory / f'{split}_hyde_dense.npy',
                      directory / f'qwen_{split}_decisions.json', directory / f'{split}_retrieval.npz']
        paths += [ROOT / name for name in ('physics_volume_features.py', 'physics_volume_runtime.py',
            'physics_volume_router.py', 'publication_metrics.py', 'textedge_router/composition.py',
            'textedge_router/split_keys.py', 'textedge_router/structured_predictor.py')]
        files = {}
        print('[1/5] Verify existing source/cache files; no language-model or embedding calls.', flush=True)
        for path in tqdm(paths, desc='v4 source fingerprints'):
            if not path.is_file():
                raise FileNotFoundError('Required real cache is absent; v4 will not regenerate it: ' + str(path))
            actual = sha256(path)
            expected = self.base_protocol['frozen_files'].get(str(path.resolve()))
            if expected is not None and actual != expected:
                raise ValueError('Original publication source changed: ' + str(path))
            files[str(path.resolve())] = actual
        self.config = {'version': VERSION, 'feature_schema': SCHEMA, 'sources': files,
            'packages': {p: importlib.metadata.version(p) for p in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'pymatgen', 'pymatgen-core')},
            'radii': radius_snapshot(), 'fit_labels': 'validation only',
            'selection_labels': 'guard is development data for regime selection, not an independent test',
            'validation_model_selection': 'composition-grouped cross-validation; original-unit volume MAE',
            'evaluation_status': 'exploratory: architecture revised after the 2000 cohort outcomes were inspected',
            'target_lattice_or_volume_used_in_input_features': False,
            'atom_count': 'verified occupancy-weighted atoms of the input cell, not reduced formula atom count',
            'donor_targets': 'train-only true volume; sparse train log residual only where a genuine baseline exists',
            'radii_interpretation': 'elemental size/packing proxy, not an exact Vegard law/equation of state',
            'source_v3_gate': read_json(V3 / 'router_policy_frozen.json')['rule'],
            'llm_embedding_or_download_steps': False}
        frozen(self.output / 'source_manifest.json', self.config)
        self.signature = digest(self.config)
        self._train = None
        self._candidate_frame = None

    def metadata(self, rows, owner):
        database = self.output / 'cell_metadata.sqlite3'
        result = []
        with sqlite3.connect(database, timeout=60) as db:
            db.executescript('''PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;
                CREATE TABLE IF NOT EXISTS materials(owner TEXT,mid TEXT,input_hash TEXT,data TEXT,
                    PRIMARY KEY(owner,mid));''')
            for i, row in enumerate(tqdm(rows.itertuples(index=False), total=len(rows), desc='Cell atoms/radii ' + owner)):
                key = digest([row.formula, row.cif_structure, row.description])
                old = db.execute('select input_hash,data from materials where owner=? and mid=?', (owner, row.material_id)).fetchone()
                if old:
                    if old[0] != key:
                        raise ValueError('Input changed in occupied-atom cache: ' + row.material_id)
                    value = json.loads(old[1])
                else:
                    value = cell_metadata(row.formula, row.cif_structure, row.description)
                    db.execute('insert into materials values (?,?,?,?)',
                               (owner, row.material_id, key, json.dumps(value, ensure_ascii=False, allow_nan=False)))
                result.append(value)
                if (i + 1) % 1000 == 0:
                    db.commit()
            db.commit()
        return result

    def corpus(self):
        if self._train is not None:
            return self._train
        path = self.output / 'train_physics.npz'
        manifest = Path(str(path) + '.json')
        if path.exists() and manifest.exists():
            saved = read_json(manifest)
            if saved['signature'] != self.signature or sha256(path) != saved['sha256']:
                raise ValueError('Train physics checkpoint changed.')
            with np.load(path) as cache:
                data = {key: cache[key] for key in cache.files}
            print('[cache] Train cell-size/radius metadata restored.', flush=True)
        else:
            train = frame(TRAIN, (*INPUTS, 'volume'))
            meta = self.metadata(train, 'retrieval_train')
            radii = np.array([[r.get(k) if r.get(k) is not None else np.nan
                              for k in ('n_atoms', 'covalent_basis', 'ionic_basis')] for r in meta], float)
            fractions = np.vstack([graph_fractions(f) for f in train.formula])
            data = {'ids': train.material_id.to_numpy(dtype=str), 'volume': pd.to_numeric(train.volume, errors='coerce').to_numpy(float),
                    'n_atoms': radii[:, 0], 'covalent': radii[:, 1], 'ionic': radii[:, 2], 'fractions': fractions,
                    'space_group': np.array([r.get('space_group', 'unknown') for r in meta], dtype=str),
                    'formula': train.formula.to_numpy(dtype=str)}
            npz(path, **data)
            save(manifest, {'signature': self.signature, 'sha256': sha256(path), 'rows': len(train),
                'metadata_reasons': dict(Counter(str(r.get('reason', '')) for r in meta))})
        self.train_index = {mid: i for i, mid in enumerate(data['ids'])}
        self.embeddings = np.load(DEV / 'train_dense.npy', mmap_mode='r')
        if self.embeddings.shape != (len(data['ids']), 384):
            raise ValueError('Train vector/physics row alignment is invalid.')
        emb_manifest = read_json(DEV / 'train_dense.npy.json')
        if not emb_manifest['complete'] or emb_manifest['sha256'] != self.config['sources'][str((DEV / 'train_dense.npy').resolve())]:
            raise ValueError('Dense corpus manifest does not certify the cached vector file.')
        donor = frame(DEV / 'llmprop_residual_train.csv', ('material_id', 'prediction_volume'))
        if not set(donor.material_id).issubset(self.train_index):
            raise ValueError('Sparse residual donor is not in the training corpus.')
        sparse = np.full(len(data['ids']), np.nan)
        for mid, value in zip(donor.material_id, pd.to_numeric(donor.prediction_volume, errors='coerce')):
            i = self.train_index[mid]
            if np.isfinite(value) and value > 0 and np.isfinite(data['volume'][i]) and data['volume'][i] > 0:
                sparse[i] = np.log(data['volume'][i] / value)
        data['donor_log_residual'] = sparse
        self._train = data
        return data

    def query(self, split):
        directory = DEV if split in ('validation', 'guard') else self.publication / 'cohorts' / split
        rows = frame(directory / f'{split}_blind.csv', INPUTS if split in ('validation', 'guard') else INPUTS[:3])
        if rows.material_id.duplicated().any() or set(rows.material_id) & set(self.corpus()['ids']):
            raise ValueError('Duplicate query ID or train/query contamination.')
        if split not in ('validation', 'guard'):
            if self._candidate_frame is None:
                self._candidate_frame = frame(self.candidates, INPUTS).set_index('material_id')
            audited = self._candidate_frame.loc[rows.material_id]
            if audited.formula.tolist() != rows.formula.tolist() or audited.description.tolist() != rows.description.tolist():
                raise ValueError('CIF audit source does not match frozen query text.')
            rows['cif_structure'] = audited.cif_structure.to_numpy()
        qwen = read_json(directory / f'qwen_{split}_decisions.json')
        if any(qwen[mid].get('synthetic') is not False or qwen[mid].get('model') != 'qwen3:4b' or
               qwen[mid].get('model_digest') != self.base_protocol['qwen_model_digest'] for mid in rows.material_id):
            raise ValueError('Existing genuine Qwen decision cache is required.')
        query = np.load(directory / f'{split}_retrieval_dense.npy')
        query_manifest = read_json(directory / f'{split}_retrieval_dense.npy.json')
        text_hash = hashlib.sha256(json.dumps((rows.formula + ' ' + rows.description).tolist(), ensure_ascii=False).encode()).hexdigest()
        query_file = str((directory / f'{split}_retrieval_dense.npy').resolve())
        if (not query_manifest['complete'] or query_manifest['sha256'] != self.config['sources'][query_file] or
                query_manifest['text_sha256'] != text_hash):
            raise ValueError('Cached dense query manifest does not match the frozen text/order.')
        hyde = np.array(query, copy=True)
        active = [i for i, mid in enumerate(rows.material_id) if qwen[mid].get('hypothesis', '').strip()]
        saved = np.load(directory / f'{split}_hyde_dense.npy')
        if len(saved) != len(active) or len(query) != len(rows):
            raise ValueError('Cached HyDE/query ID order is invalid.')
        if active:
            hyde[active] = saved
        return rows, directory, qwen, query, hyde

    def neighbors(self, split, rows, directory, query, hyde):
        path = (self.publication / 'validation_controls/publication_neighbor_arms.npz' if split == 'validation'
                else directory / 'publication_neighbor_arms.npz')
        if split != 'guard':
            with np.load(path) as data:
                result = {arm: data[arm + '_neighbor_ids'].astype(str) for arm in ARMS}
        else:
            path = self.output / 'guard_neighbor_ids.npz'
            state = self.output / 'guard_neighbor_ids.checkpoint.npz'
            if path.exists() and Path(str(path) + '.json').exists():
                sidecar = read_json(Path(str(path) + '.json'))
                if sidecar['signature'] != self.signature or sidecar['sha256'] != sha256(path):
                    raise ValueError('Guard neighbor file checksum changed.')
                with np.load(path) as data:
                    if str(data['signature'].item()) != self.signature:
                        raise ValueError('Guard neighbor checkpoint sources changed.')
                    result = {arm: data[arm].astype(str) for arm in ARMS}
                print('[cache] Guard neighbor IDs restored.', flush=True)
            else:
                print('[prepare] Guard IDs were not saved in v3; one lookup uses cached vectors only.', flush=True)
                train = self.corpus()
                start = 0
                result = {arm: np.full((len(rows), 32), '', dtype='<U80') for arm in ARMS}
                if state.exists():
                    with np.load(state) as old:
                        if str(old['signature'].item()) != self.signature:
                            raise ValueError('Guard neighbor source changed.')
                        start = int(old['completed'].item())
                        result = {arm: old[arm].astype(str) for arm in ARMS}
                for i in tqdm(range(start, len(rows)), desc='Guard IDs from existing vectors'):
                    dense = self.embeddings @ query[i]
                    hs = dense if np.array_equal(query[i], hyde[i]) else self.embeddings @ hyde[i]
                    comp = graph_fractions(rows.iloc[i].formula)
                    intersection = np.minimum(train['fractions'], comp).sum(axis=1)
                    denominator = np.maximum(train['fractions'], comp).sum(axis=1)
                    graph = intersection / np.maximum(denominator, 1e-12)
                    for arm, scores in zip(ARMS, (dense, graph, .5 * dense + .5 * hs)):
                        order = np.lexsort((train['ids'], -scores))[:32]
                        result[arm][i] = train['ids'][order]
                    if (i + 1) % 10 == 0:
                        npz(state, **result, completed=i + 1, signature=self.signature)
                npz(path, **result, signature=self.signature)
                save(Path(str(path) + '.json'), {'signature': self.signature, 'sha256': sha256(path)})
        for arm, values in result.items():
            if values.shape != (len(rows), 32) or not set(values.ravel()).issubset(self.train_index):
                raise ValueError('Neighbor IDs/order do not match the train-only cache: ' + arm)
        return result

    def features(self, split):
        path = self.output / 'features' / (split + '.npz')
        if path.exists() and Path(str(path) + '.json').exists():
            manifest = read_json(Path(str(path) + '.json'))
            if manifest['signature'] != self.signature or manifest['sha256'] != sha256(path):
                raise ValueError('v4 feature file checksum changed: ' + split)
            with np.load(path) as cache:
                if str(cache['signature'].item()) != self.signature:
                    raise ValueError('v4 feature cache definition/source changed.')
                print('[cache] v4 features: ' + split, flush=True)
                return {key: cache[key] for key in cache.files}
        rows, directory, qwen, query, hyde = self.query(split)
        ids = rows.material_id.to_numpy(dtype=str)
        if split in ('validation', 'guard'):
            baseframe = frame(DEV / f'llmprop_{split}.csv', ('material_id', 'prediction_volume')).set_index('material_id').loc[ids]
            base = pd.to_numeric(baseframe.prediction_volume, errors='raise').to_numpy(float)
        else:
            baseframe = pd.read_csv(directory / 'predictions.csv').set_index('material_id').loc[ids]
            base = baseframe['LLM_Prop::volume'].to_numpy(float)
        meta = self.metadata(rows, split)
        sizes = np.array([[r.get(k) if r.get(k) is not None else np.nan
                           for k in ('n_atoms', 'covalent_basis', 'ionic_basis')] for r in meta], float)
        valid_query = np.array([bool(r['valid']) for r in meta]) & np.isfinite(base) & (base > 0)
        sym = [symmetry_features(d) for d in rows.description]
        space_groups = np.array([item[1] for item in sym], dtype=str)
        fractions = np.vstack([graph_fractions(f) for f in rows.formula])
        train = self.corpus()
        neighbors = self.neighbors(split, rows, directory, query, hyde)
        parts, names, per_atom_ratios, donor_support = [], [], [], []

        def add(name, values):
            values = np.asarray(values, float)
            parts.append(values[:, None] if values.ndim == 1 else values)
            names.extend([name] if values.ndim == 1 else [name + '_' + str(i) for i in range(values.shape[1])])

        safe_base = np.where(base > 0, base, 1.)
        n_atoms = sizes[:, 0]
        with np.errstate(invalid='ignore', divide='ignore'):
            add('log_baseline_per_occupied_atom', np.where(valid_query, np.log(safe_base / n_atoms), 0.))
            add('log_covalent_basis_per_atom', np.where(np.isfinite(sizes[:, 1]), np.log(sizes[:, 1] / n_atoms), 0.))
        add('ionic_basis_available', np.isfinite(sizes[:, 2]))
        add('symmetry', np.vstack([item[0] for item in sym]))
        for flag in ('valid', 'correct'):
            add('qwen_' + flag, [bool(qwen[mid][flag]) for mid in ids])
        add('cached_hyde_present', [bool(qwen[mid].get('hypothesis', '').strip()) for mid in ids])
        for arm in ARMS:
            index = np.array([[self.train_index[mid] for mid in line] for line in neighbors[arm]], dtype=int)
            vectors = np.asarray(self.embeddings[index], dtype=np.float32)
            dense_scores = np.einsum('nkd,nd->nk', vectors, query)
            hyde_scores = np.einsum('nkd,nd->nk', vectors, hyde)
            intersection = np.minimum(train['fractions'][index], fractions[:, None, :]).sum(axis=2)
            denominator = np.maximum(train['fractions'][index], fractions[:, None, :]).sum(axis=2)
            graph_scores = intersection / np.maximum(denominator, 1e-12)
            scores = dense_scores if arm == ARMS[0] else graph_scores if arm == ARMS[1] else .5 * dense_scores + .5 * hyde_scores
            sg_match = (train['space_group'][index] == space_groups[:, None]) & (space_groups[:, None] != 'unknown')
            # Geometry-free symmetry compatibility within the already saved 32 candidates.
            scores = scores + .05 * sg_match
            order = np.argsort(-scores, axis=1, kind='stable')
            scores = np.take_along_axis(scores, order, axis=1)
            index = np.take_along_axis(index, order, axis=1)
            add(arm + '_mean_graph_affinity', graph_scores.mean(axis=1))
            add(arm + '_space_group_match_fraction', sg_match.mean(axis=1))
            for k in (4, 8, 16, 32):
                selected = index[:, :k]
                for temperature in (.05, .15):
                    weights = np.exp((scores[:, :k] - scores[:, :1]) / temperature)
                    for j, norm in enumerate(('n_atoms', 'covalent', 'ionic')):
                        basis = train[norm][selected]
                        volume = train['volume'][selected]
                        real = np.isfinite(basis) & (basis > 0) & np.isfinite(volume) & (volume > 0)
                        with np.errstate(divide='ignore', invalid='ignore'):
                            log_values = np.where(real, np.log(volume / basis), np.nan)
                        location, mass = weighted_median(log_values, weights)
                        supported = (mass > 0) & valid_query & np.isfinite(sizes[:, j]) & (sizes[:, j] > 0)
                        ratio = np.zeros(len(rows))
                        ratio[supported] = location[supported] + np.log(sizes[supported, j] / safe_base[supported])
                        prefix = f'{arm}_k{k}_t{temperature}_{norm}'
                        add(prefix + '_log_ratio', np.clip(ratio, -4., 4.))
                        add(prefix + '_available', supported)
                        if norm == 'n_atoms':
                            per_atom_ratios.append(np.abs(ratio))
                            donor_support.append(supported)
                    log_residual, mass = weighted_median(train['donor_log_residual'][selected], weights)
                    add(f'{arm}_k{k}_t{temperature}_real_train_log_residual', np.clip(log_residual, -4., 4.))
                    add(f'{arm}_k{k}_t{temperature}_residual_coverage', np.isfinite(train['donor_log_residual'][selected]).mean(axis=1))
        with np.load(directory / f'{split}_retrieval.npz') as old:
            nearest = np.asarray(old['nearest'], float)
        add('semantic_similarity', nearest)
        X = np.column_stack(parts)
        if not np.isfinite(X).all():
            raise ValueError('Nonfinite physical features; no dummy scientific values will be substituted.')
        data = {'X': X, 'names': np.array(names), 'ids': ids, 'base': base,
                'n_atoms': n_atoms, 'nearest': nearest,
                'density_disagreement': np.median(np.column_stack(per_atom_ratios), axis=1),
                'physics_valid': valid_query & np.any(np.column_stack(donor_support), axis=1),
                'formula': rows.formula.to_numpy(dtype=str), 'signature': np.array(self.signature)}
        npz(path, **data)
        save(Path(str(path) + '.json'), {'signature': self.signature, 'sha256': sha256(path),
             'rows': len(rows), 'physics_available': int(data['physics_valid'].sum()),
             'metadata_reasons': dict(Counter(str(r.get('reason', '')) for r in meta)),
             'new_llm_or_embedding_calls': 0})
        return data
