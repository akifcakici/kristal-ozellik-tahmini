"""Resume ONLY frozen publication scoring, preserving literal chemical formulas.

The original benchmark/protocol/predictions remain unchanged and their checks
still run. A module-local pandas adapter changes CSV parsing only for the three
frozen blind-input files. Missing numeric labels retain their original handling.
This module never calls prepare(), controls(), predict(), Ollama or an encoder.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import csv
import os
import sys
import warnings

from filelock import FileLock
from threadpoolctl import threadpool_limits
from sklearn.exceptions import InconsistentVersionWarning

import publication_benchmark as benchmark

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / 'results/real_research/publication_benchmark_mp_fresh'
ORIGINAL_BENCHMARK_SHA256 = '178cda4f689545e8c302e3f27122285780f33cf589a8eb82b8a344c6a162799f'
REPAIR_VERSION = 'literal-formula-csv-reader-v1'


class FrozenInputReader:
    """Forward pandas unchanged except reads of exactly the frozen input CSVs."""
    def __init__(self, pandas_module, input_paths):
        self._pandas = pandas_module
        self._paths = frozenset(path.resolve() for path in input_paths)

    def __getattr__(self, name):
        return getattr(self._pandas, name)

    def read_csv(self, path, *args, **kwargs):
        target = Path(path).resolve() if isinstance(path, (str, os.PathLike)) else None
        if target in self._paths:
            # NaN is a real Na/N composition here, not a missing observation.
            # Empty/invalid formulas are retained and rejected, never filled.
            options = {**kwargs, 'dtype': str, 'keep_default_na': False, 'na_filter': False}
            frame = self._pandas.read_csv(path, *args, **options)
            if not {'material_id', 'formula'}.issubset(frame.columns):
                raise ValueError('Frozen blind input is missing ID/formula columns: ' + str(target))
            if frame.material_id.eq('').any() or frame.formula.eq('').any():
                raise ValueError('Empty ID/formula in frozen inputs; no row will be dropped or invented.')
            return frame
        # Labels and prediction files use the ORIGINAL reader/NA semantics.
        return self._pandas.read_csv(path, *args, **kwargs)


def repair_record(output, input_paths):
    """Append provenance without changing the frozen experiment or checkpoints."""
    protocol_path = output / 'protocol.json'
    protocol = benchmark.read_json(protocol_path)
    freeze_path = output / 'all_predictions_frozen.json'
    freeze = benchmark.read_json(freeze_path)
    source_path = ROOT / 'publication_benchmark.py'
    if benchmark.sha256(source_path) != ORIGINAL_BENCHMARK_SHA256:
        raise ValueError('This reader repair requires the original frozen publication benchmark version.')
    if protocol['frozen_files'].get(str(source_path.resolve())) != ORIGINAL_BENCHMARK_SHA256:
        raise ValueError('The protocol does not freeze the supported benchmark implementation.')
    inputs = {}
    for path in input_paths:
        key = str(path.resolve())
        expected = protocol['frozen_files'].get(key)
        if expected is None or benchmark.sha256(path) != expected:
            raise ValueError('Frozen blind-input checksum changed or is absent from the protocol: ' + key)
        inputs[key] = expected
    # This is the original verifier; no hash checks are suppressed or replaced.
    benchmark.verify_files(freeze['artifacts'])
    literal_examples = []
    for path in input_paths:
        with path.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                if row['formula'] == 'NaN':
                    literal_examples.append({'input': str(path), 'material_id': row['material_id'],
                                             'literal_formula': row['formula']})
    identity = {'repair_version': REPAIR_VERSION,
        'reason': 'Default pandas NA parsing interpreted the valid literal formula NaN as a missing float.',
        'launcher': str(Path(__file__).resolve()), 'launcher_sha256': benchmark.sha256(__file__),
        'original_benchmark_sha256': ORIGINAL_BENCHMARK_SHA256,
        'protocol_sha256': benchmark.sha256(protocol_path),
        'prediction_lock_sha256': benchmark.sha256(freeze_path),
        'prediction_lock_artifacts': freeze['artifacts'], 'frozen_input_csvs': inputs,
        'label_source_sha256_from_protocol': protocol['sealed_labels_sha256'],
        'reader_override': {'scope': 'exact frozen blind-input CSV paths only',
                            'dtype': 'str', 'keep_default_na': False, 'na_filter': False},
        'literal_formula_examples': literal_examples,
        'labels_and_predictions_reader_changed': False, 'numeric_metric_algorithms_changed': False,
        'bootstrap_seed_replicates_and_cluster_definition_changed': False,
        'models_policies_cohorts_predictions_refit_or_reselected': False,
        'missing_or_invalid_rows_filled_or_dropped': False}
    record_path = output / 'scoring_reader_repair.json'
    if record_path.exists():
        record = benchmark.read_json(record_path)
        if record['identity'] != identity:
            raise ValueError('Scoring reader repair/source changed; the original repair record was preserved.')
        benchmark.verify_files(record['existing_statistics_before_repair'])
        print('[cache] Scoring-reader repair and pre-existing statistics verified.', flush=True)
    else:
        statistics = sorted(path for path in (output / 'cohorts').rglob('*_statistics.json'))
        record = {'identity': identity, 'recorded_utc': datetime.now(timezone.utc).isoformat(),
                  'purpose': 'Records a scoring-reader repair; successful completion is evidenced by evaluation.json provenance.',
                  'existing_statistics_before_repair': benchmark.freeze_files(statistics)}
        benchmark.save(record_path, record)
        print(f'[repair] Literal formula reader recorded; {len(statistics)} completed statistics preserved.', flush=True)
    return record_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.set_defaults(labels=None)  # score() must use the protocol's sealed label source.
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT) or not (output / 'protocol.json').is_file():
        raise ValueError('An existing frozen publication output inside the project is required.')
    if not (output / 'all_predictions_frozen.json').is_file():
        raise ValueError('ALL blind predictions must already be frozen. This entry point cannot generate predictions.')
    os.environ['TEXTEDGE_PUBLICATION_MODE'] = '1'
    warnings.filterwarnings('error', category=InconsistentVersionWarning)
    benchmark.OUT = output
    input_paths = [output / 'cohorts' / cohort / (cohort + '_blind.csv') for cohort in benchmark.COHORTS]
    with FileLock(str(output / 'run.lock'), timeout=1), threadpool_limits(limits=4):
        record_path = repair_record(output, input_paths)
        original_pandas = benchmark.pd
        benchmark.pd = FrozenInputReader(original_pandas, input_paths)
        try:
            print('[score only] Reuse frozen predictions/statistics; preserve literal formulas including NaN.', flush=True)
            # The unchanged score() performs its original protocol/package,
            # controls, prediction and sealed-label checksum checks itself.
            benchmark.score(args)
        finally:
            benchmark.pd = original_pandas
        record = benchmark.read_json(record_path)
        benchmark.verify_files(record['existing_statistics_before_repair'])
        report_path = output / 'evaluation.json'
        report = benchmark.read_json(report_path)
        report['scoring_reader_repair'] = {'version': REPAIR_VERSION,
            'manifest_path': str(record_path), 'manifest_sha256': benchmark.sha256(record_path),
            'original_protocol_preserved': True, 'all_prediction_values_preserved': True}
        benchmark.save(report_path, report)
        print('[complete] Scoring provenance added: ' + str(report_path), flush=True)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError) as error:
        print('[score stopped] ' + str(error), file=sys.stderr, flush=True)
        sys.exit(2)
