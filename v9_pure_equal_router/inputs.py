"""Input boundary. Experts receive only the resulting canonical packets.

No geometry file or physical-feature NPZ is opened. Historical JSON supplies
audited identities; raw source CSV reads explicitly select ID/description.
"""
import json
import re
from pathlib import Path
from fractions import Fraction
from functools import reduce
from math import gcd, lcm
import numpy as np
import pandas as pd
from tqdm import tqdm
from .common import ROOT, HOME, OUT, TARGETS, read, save, sha, key, numeric

ELEMENTS = ('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se '
            'Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb '
            'Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm '
            'Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og').split()
SYSTEMS = ('cubic', 'monoclinic', 'orthorhombic', 'tetragonal', 'trigonal', 'triclinic', 'hexagonal')
MOTIFS = ('tetrahedral', 'octahedral', 'trigonal planar', 'square planar', 'linear', 'layered',
          'corner-sharing', 'edge-sharing', 'face-sharing', 'coordination', 'bond', 'framework')
QUERY_KEYS = {'material_id', 'masked_description', 'reduced_formula', 'composition_group', 'payload_sha256'}


def strict_preprocess(text, words):
    """Protect measurements BEFORE stopwords can delete standalone unit tokens.

    Historical official code is unchanged. Its exact numeric/angle patterns
    are applied first, then the official function handles all other processing.
    Old predictions are reusable ONLY after exact tokenizer-ID equivalence.
    """
    from textedge_router.official_llmprop import preprocess
    text = re.sub(r'\d+(\.\d+)?(?:–\d+(\.\d+)?)?\s*Å', '[NUM]', str(text))
    text = re.sub(r'\d+(\.\d+)?(?:–\d+(\.\d+)?)?\s*(?:°|degrees)', '[ANG]', text)
    return preprocess(text, words)


def chemistry(text):
    # No external formula column: derive only from text actually visible to LLM-Prop.
    from textedge_router.composition import parse_formula
    # Decode may insert whitespace between chemical tokens. Recover only the
    # visible formula preceding Robocrys' verb, never from a separate column.
    head = re.match(r'^\s*(?:\[CLS\]\s*)?(.{1,140}?)\s+crystallizes\b', text)
    match = re.match(r'^\s*(?:\[CLS\]\s*)?([A-Z][A-Za-z0-9().]*)\s+', text)
    if not head and not match:
        return '', {}, ''
    try:
        candidate = re.sub(r'\s+', '', head.group(1)) if head else match.group(1)
        counts = parse_formula(candidate)
        if not set(counts).issubset(set(ELEMENTS)):
            return '', {}, ''
        ratios = {e: Fraction(str(v)).limit_denominator(10000) for e, v in counts.items()}
        factor = lcm(*(v.denominator for v in ratios.values()))
        integers = {e: int(v * factor) for e, v in ratios.items()}
        divisor = reduce(gcd, integers.values())
        reduced = {e: v // divisor for e, v in integers.items()}
        formula = ''.join(e + (str(n) if n != 1 else '') for e, n in sorted(reduced.items()))
        total = sum(reduced.values())
        fractions = {e: n / total for e, n in reduced.items()}
        group = '|'.join(e + ':' + str(n) for e, n in sorted(reduced.items()))
        return formula, fractions, group
    except (ValueError, ZeroDivisionError):
        return '', {}, ''


def graph_nodes(text):
    _, fractions, _ = chemistry(text)
    nodes = ['element:' + e for e in fractions]
    lower = text.lower()
    nodes += ['system:' + s for s in SYSTEMS if s in lower]
    nodes += ['motif:' + s for s in MOTIFS if s in lower]
    match = re.search(r'\b([PIFRABC][A-Za-z0-9_/()\-]*)\s+space\s+group', text)
    if match:
        nodes.append('space_group:' + match.group(1))
    return sorted(set(nodes))


def tabular(packets, vectors):
    # Every feature is a deterministic transformation of the same visible text.
    out = []
    for record in packets:
        assert_packet(record)
        _, fractions, _ = chemistry(record['masked_description'])
        lower = record['masked_description'].lower()
        out.append([fractions.get(e, 0.) for e in ELEMENTS]
                   + [float(s in lower) for s in SYSTEMS] + [float(bool(fractions))])
    return np.column_stack((vectors, np.array(out, dtype=float)))


def assert_packet(record):
    if set(record) != QUERY_KEYS:
        raise ValueError('Unexpected field at the expert boundary: ' + str(set(record) - QUERY_KEYS))
    text = record['masked_description']
    if re.search(r'\d[\d.,eE+\-–]*\s*(?:Å|°|degrees|angstrom)', text, re.I):
        raise ValueError('Unmasked geometric measurement remains; no asymmetric sanitization.')
    if re.search(r'\b(?:volume|density|band[_ -]?gap|is_gap_direct)\b.{0,12}\d', text, re.I):
        raise ValueError('Possible target value in canonical query text.')
    if re.search(r'\bis_gap_direct\b.{0,12}\b(?:true|false)\b|\b(?:direct|indirect)\s+band[ -]?gap\b', text, re.I):
        raise ValueError('Possible direct/indirect ground truth in source query text.')
    if record['payload_sha256'] != key({'masked_description': text, 'reduced_formula': record['reduced_formula']}):
        raise ValueError('Canonical packet checksum mismatch.')


class Canonicalizer:
    def __init__(self):
        from transformers import AutoTokenizer
        from textedge_router.official_llmprop import preprocess, stopwords
        path = ROOT / 'external/LLM-Prop/upstream/tokenizers/t5_tokenizer_trained_on_modified_part_of_C4_and_textedge'
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.tokenizer.add_tokens(['[CLS]'])
        self.tokenizer.add_tokens(['[NUM]', '[ANG]'])
        self.official_preprocess = preprocess
        self.preprocess, self.words = strict_preprocess, stopwords()
        self.mask_tests()

    def visible(self, description):
        masked = self.preprocess(description, self.words)
        ids = self.tokenizer(masked, truncation=True, max_length=888, add_special_tokens=True)['input_ids']
        drop = {v for v in (self.tokenizer.pad_token_id, self.tokenizer.eos_token_id,
                            self.tokenizer.bos_token_id) if v is not None}
        return self.tokenizer.decode([i for i in ids if i not in drop], skip_special_tokens=False,
                                     clean_up_tokenization_spaces=False).strip()

    def baseline_compatible(self, description):
        old = self.tokenizer(self.official_preprocess(description, self.words), truncation=True,
                             max_length=888, add_special_tokens=True)['input_ids']
        new = self.tokenizer(self.visible(description), truncation=True,
                             max_length=888, add_special_tokens=True)['input_ids']
        return old == new

    def packet(self, mid, description):
        text = self.visible(description)
        formula, _, group = chemistry(text)
        if not group:
            # Input-only conservative cluster if formula cannot be recovered.
            # This is not an imputed material property.
            group = 'unknown_formula'
        r = {'material_id': str(mid), 'masked_description': text, 'reduced_formula': formula,
             'composition_group': group, 'payload_sha256': key({'masked_description': text, 'reduced_formula': formula})}
        assert_packet(r)
        return r

    def mask_tests(self):
        # Both standalone and punctuated units: the standalone case exposes
        # the official stopword-order bug and MUST remain in this check.
        for length_unit, angle_unit in (('Å', 'degrees.'), ('Å.', '°'), ('Å)', '°.')):
            a = f'NaCl crystallizes cubic. bond length 2.35 {length_unit} angle 90 {angle_unit}'
            b = f'NaCl crystallizes cubic. bond length 8.76 {length_unit} angle 45 {angle_unit}'
            protected = self.preprocess(a, self.words)
            if '[NUM]' not in protected or '[ANG]' not in protected or self.visible(a) != self.visible(b):
                raise AssertionError('Common geometric masking invariance failed; no measurement shortcut allowed.')


def prepare(config):
    directory = OUT / 'inputs'
    directory.mkdir(parents=True, exist_ok=True)
    canonical = Canonicalizer()
    v8 = ROOT / 'v8_true_router/artifacts'
    archive = ROOT / 'v8_true_router/history/v7_snapshot/results/real_research/final_complete_v7/protocol.json'
    historical = read(archive)
    audit = read(ROOT / 'results/real_research/fair_router_v6/structure_audit.json')
    repair = read(ROOT / 'results/real_research/fair_router_v6/development_label_repair.json')
    v8_binding = read(v8 / 'cache_bindings/bindings.json')
    definitions = {'train': {'inputs': v8_binding['train']['train_csv'], 'properties': list(TARGETS), 'role': 'train'}}
    for name, spec in historical['datasets'].items():
        ids = (repair['development'][name]['kept_ids'] if name in ('validation', 'guard')
               else audit['datasets'][name]['kept_ids'])
        definitions[name] = {'inputs': spec['inputs'], 'ids': ids, 'properties': spec['properties'],
                             'labels': spec['labels'], 'baseline': spec['baseline'],
                             'cohort': spec['cohort'], 'role': 'development' if name in ('validation', 'guard') else 'evaluation'}
    sources, records, seen, manifest = {}, {}, set(), {}
    context = key({'config': config, 'definitions': definitions})
    for name, spec in tqdm(definitions.items(), desc='Official masked input packets'):
        source = str(Path(spec['inputs']).resolve())
        sources[source] = sha(source)
        target = directory / (name + '.jsonl')
        meta_path = Path(str(target) + '.json')
        stamp = key({'source': sources[source], 'ids': spec.get('ids'), 'context': context})
        compatibility_path = directory / (name + '.baseline_compatibility.json')
        if target.exists() and meta_path.exists():
            meta = read(meta_path)
            if meta['context'] != stamp or meta['sha256'] != sha(target):
                raise ValueError('Canonical input checkpoint changed: ' + name)
            rows = [json.loads(line) for line in target.read_text(encoding='utf-8').splitlines()]
            if name != 'train':
                compatibility = read(compatibility_path)['compatible']
        else:
            # Intentionally never load formula, CIF or any physical column.
            frame = pd.read_csv(source, usecols=['material_id', 'description'], dtype=str, keep_default_na=False)
            if frame.material_id.duplicated().any():
                raise ValueError('Duplicate source identity: ' + name)
            if 'ids' in spec:
                frame = frame.set_index('material_id').loc[spec['ids']].reset_index()
            selected = frame[['material_id', 'description']]
            part_dir = directory / (name + '.parts')
            part_dir.mkdir(parents=True, exist_ok=True)
            rows = []
            compatibility = []
            for begin in tqdm(range(0, len(selected), 512), desc=name+' common mask', unit='batch', leave=False):
                part_path = part_dir / f'{begin:08d}.json'
                part_stamp = key({'parent': stamp, 'begin': begin})
                if part_path.exists():
                    part = read(part_path)
                    if part['stamp'] != part_stamp or part['sha256'] != key({'records':part['records'],'baseline_compatible':part['baseline_compatible']}):
                        raise ValueError('Canonical masking part changed.')
                    batch = part['records']
                    compatible = part['baseline_compatible']
                else:
                    entries = list(selected.iloc[begin:begin+512].itertuples(index=False, name=None))
                    batch = [canonical.packet(mid, description) for mid, description in entries]
                    compatible = ([canonical.baseline_compatible(description) for _, description in entries]
                                  if name != 'train' else [None]*len(entries))
                    save(part_path, {'stamp':part_stamp,'records':batch,
                         'sha256':key({'records':batch,'baseline_compatible':compatible}),'baseline_compatible':compatible})
                rows.extend(batch)
                compatibility.extend(compatible)
            tmp = target.with_suffix('.tmp')
            with tmp.open('w', encoding='utf-8') as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
            tmp.replace(target)
            if name != 'train':
                save(compatibility_path, {'context':stamp,'ids':[r['material_id'] for r in rows],
                     'compatible':compatibility,'comparison':'exact full T5 input-ID equality including 888-token truncation'})
            save(meta_path, {'context': stamp, 'sha256': sha(target), 'rows': len(rows)})
        for row in rows:
            assert_packet(row)
        ids = [r['material_id'] for r in rows]
        if len(ids) != len(set(ids)) or seen.intersection(ids):
            raise ValueError('Train/development/evaluation identity overlap: ' + name)
        seen.update(ids)
        records[name] = rows
        manifest[name] = {**spec, 'packet_path': str(target), 'packet_sha256': sha(target), 'rows': len(rows),
                          'visible_formula_rows': sum(bool(r['reduced_formula']) for r in rows)}
        if name != 'train':
            comp = read(compatibility_path)
            if (comp['context'] != stamp or comp['ids'] != ids or len(comp['compatible']) != len(ids)
                    or not all(isinstance(v,bool) for v in comp['compatible'])):
                raise ValueError('Baseline token-compatibility identity/context mismatch.')
            manifest[name].update({'baseline_compatibility_path':str(compatibility_path),
                                  'baseline_compatibility_sha256':sha(compatibility_path),
                                  'legacy_token_identical_rows':sum(comp['compatible']),
                                  'llmprop_refresh_required_rows':len(ids)-sum(comp['compatible'])})
            print(f'[mask compatibility] {name}: reuse {sum(comp["compatible"])}/{len(ids)} old predictions; refresh {len(ids)-sum(comp["compatible"])} changed inputs.',flush=True)
    train_dense_text_hash = key([r['payload_sha256'] for r in records['train']])
    save(directory / 'manifest.json', {'context': context, 'datasets': manifest, 'source_sha256': sources,
         'train_text_identity': train_dense_text_hash, 'no_geometry_columns_loaded': True,
         'LLM_visible_window': 'official measurement patterns protected BEFORE stopwords + actual T5 888-token window; old cache exact-ID-compatibility checked',
         'formula': 'reduced ratio derived ONLY from visible text; external formula column not read'})
    return records, manifest, canonical


def train_targets(spec, ids):
    frame = pd.read_csv(spec['inputs'], usecols=['material_id', *TARGETS], dtype=str, keep_default_na=False)
    if frame.material_id.tolist() != ids:
        raise ValueError('TRAIN target identity alignment failure.')
    return {p: numeric(frame[p]) for p in TARGETS}


def baseline(name, spec, ids, source_hashes, canonical_packets):
    # Reuse raw OFFICIAL predictions, not V7/V8 scaled feature matrices.
    directory = Path(spec['baseline']).parent
    if name == 'validation':
        directory = ROOT / 'results/real_research/textedge_public'
    normalizer_path = ROOT / 'results/real_research/textedge_public/normalization_frozen.json'
    normalizers = read(normalizer_path)['normalizers']
    source_hashes[str(normalizer_path)] = sha(normalizer_path)
    result = {}
    compatibility_path = Path(spec['baseline_compatibility_path'])
    if sha(compatibility_path) != spec['baseline_compatibility_sha256']:
        raise ValueError('Input-token compatibility record changed.')
    compatibility = read(compatibility_path)
    if compatibility['ids'] != ids:
        raise ValueError('Baseline token compatibility IDs differ.')
    changed = [i for i, same in enumerate(compatibility['compatible']) if not same]
    source_hashes[str(compatibility_path)] = sha(compatibility_path)
    for prop in spec['properties']:
        stem = 'llmprop_' + spec['cohort'] + '_' + prop + '_raw.csv'
        path = directory / stem
        if name == 'guard' and prop != 'volume':
            path = ROOT / 'results/real_research/fair_router_v6/new_development_baselines' / ('guard_' + prop + '_raw.csv')
        signature = Path(str(path) + '.jsonl.manifest.json')
        metadata = read(signature)
        if metadata.get('preprocessing') != 'official_all' or metadata.get('max_length') != 888:
            raise ValueError('Cached LLM-Prop does not certify official equal visible window: ' + str(path))
        if metadata['input_sha256'] != sha(spec['inputs']):
            raise ValueError('Cached LLM-Prop input source differs: ' + name + '/' + prop)
        checksum = read(str(path) + '.manifest.json')
        if checksum['sha256'] != sha(path):
            raise ValueError('Genuine raw prediction checksum mismatch.')
        frame = pd.read_csv(path, usecols=['material_id', 'raw_prediction_' + prop], dtype={'material_id': str}, keep_default_na=False)
        if frame.material_id.duplicated().any():
            raise ValueError('Duplicate LLM-Prop identity.')
        raw = numeric(frame.set_index('material_id').loc[ids]['raw_prediction_' + prop])
        if not np.isfinite(raw).all():
            raise ValueError('Missing genuine LLM-Prop output; no inference substitution.')
        if changed:
            from .baseline_refresh import refresh
            actual = refresh(name, prop, [canonical_packets[i] for i in changed], checksum,
                             metadata['checkpoint_sha256'], source_hashes)
            raw = raw.copy()
            for i in changed:
                raw[i] = actual[ids[i]]
        n = normalizers[prop]
        if prop == 'is_gap_direct':
            from scipy.special import expit
            result[prop] = expit(raw)
        else:
            result[prop] = raw * n['scale'] + n['offset']
        for p in (path, signature, Path(str(path) + '.manifest.json')):
            source_hashes[str(p)] = sha(p)
    return result
