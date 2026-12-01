"""Stage 1: archive V7, register inputs and write a protocol; no model calls."""
import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
V7 = ROOT / 'results/real_research/final_complete_v7'
OUT = HERE / 'artifacts'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lock = OUT / 'prepare.running'
    # Exclusive creation: an interrupted run may leave this file. Never auto-delete
    # another process's lock. Check that process first, then remove the stale lock.
    with lock.open('x', encoding='utf-8') as handle:
        import os
        handle.write(str(os.getpid()))
    try:
        registration = json.loads((HERE / 'v7_registration.json').read_text(encoding='utf-8'))
        print('[1/4] Verify V7 registration; never modify historical sources.', flush=True)
        for relative, expected in registration['sha256'].items():
            if digest(ROOT / relative) != expected:
                raise ValueError('Registered V7 file changed: ' + relative)
        archive = HERE / 'history/v7_snapshot'
        receipt_path = OUT / 'v7_archive.json'
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
            for relative, expected in receipt['sha256'].items():
                if digest(ROOT / relative) != expected or digest(archive / relative) != expected:
                    raise ValueError('Historical source/archive changed: ' + relative)
            print('[cache] Complete V7 snapshot verified.', flush=True)
        else:
            print('[2/4] Snapshot all V7 result files and registered code; resumable per file.', flush=True)
            files = sorted(p for p in V7.rglob('*') if p.is_file())
            files += [ROOT / p for p in registration['sha256'] if not (ROOT / p).is_relative_to(V7)]
            hashes = {}
            for n, source in enumerate(files, 1):
                relative = source.relative_to(ROOT).as_posix()
                destination = archive / relative
                expected = digest(source)
                if not destination.exists():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    tmp = destination.with_suffix(destination.suffix + '.copy.tmp')
                    shutil.copy2(source, tmp)
                    if digest(tmp) != expected:
                        raise ValueError('Source changed during snapshot: ' + relative)
                    tmp.replace(destination)
                elif digest(destination) != expected:
                    raise ValueError('Snapshot conflict; no overwrite: ' + relative)
                hashes[relative] = expected
                if n % 25 == 0 or n == len(files):
                    print(f'  V7 snapshot {n}/{len(files)}', flush=True)
            save(receipt_path, {'created_utc': datetime.now(timezone.utc).isoformat(),
                                'sha256': hashes, 'source_read_only_by_design': True})
        print('[3/4] Register old inputs by path only; no target values opened.', flush=True)
        prior = json.loads((V7 / 'protocol.json').read_text(encoding='utf-8'))
        protocol = {
            'schema': 'v8-stage1.0', 'seed': 82026,
            'status': 'prepared_only_not_an_experiment_result',
            'experts': ['llmprop', 'vector', 'graph', 'hyde', 'hybrid', 'structured'],
            'selection': 'hard selection of one independent expert per row and target',
            'development_roles': {'validation': 'grouped cross-validation and error-model fitting',
                                  'guard': 'choose learned selector versus best fixed versus uniform mixture'},
            'targets': {'volume': 'MAE', 'band_gap': 'MAE', 'is_gap_direct': 'Brier'},
            'classification_reporting': ['ROC-AUC', 'Brier', 'log-loss'],
            'old_datasets_retrospective_only': prior['datasets'],
            'old_features_not_automatically_imported': True,
            'independent_confirmation_claimed': False,
            'no_expected_gain_or_test_threshold': True,
            'graph_scope': 'element-material incidence / weighted composition Jaccard, not community GraphRAG',
            'volume_scope': 'provided-structure/text property estimation, not unknown-geometry discovery',
            'train_only_retrieval_required': True,
            'structural_audit': 'reuse and validate previous audit provenance; no new matching in stage 1',
            'missing_expert_policy': 'stop; never silently substitute LLM-Prop',
            'cache_policy': 'existing caches read-only; isolated V8 outputs only',
            'stage1_sources': {p.name: digest(p) for p in sorted(HERE.iterdir())
                               if p.is_file() and p.suffix in ('.py', '.ps1', '.json')},
            'next_stage': 'build real per-expert predictions with auditable neighbor IDs; not implemented by prepare',
        }
        protocol_path = OUT / 'protocol.json'
        if protocol_path.exists():
            if json.loads(protocol_path.read_text(encoding='utf-8')) != protocol:
                raise ValueError('Registered V8 protocol differs; do not overwrite it.')
        else:
            save(protocol_path, protocol)
        print('[4/4] Stage 1 ready. No training, target scoring, Qwen, embedding or download calls.', flush=True)
        print(protocol_path, flush=True)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
