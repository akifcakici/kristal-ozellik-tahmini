"""Declare unavailable historical integration assets instead of fabricating them.

Pure unit checks and the reconstructed end-to-end tests always run. Historical
checks automatically reactivate when their original inputs are restored.
"""
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parent


def pytest_collection_modifyitems(config,items):
    for item in items:
        filename=Path(str(item.path)).name;name=item.originalname or item.name
        required=[]
        if filename in ('test_benchmark_mof_150.py','test_benchmark_mof_600.py','test_benchmark_mof_1100.py'):
            if name!='test_questions_only_file_does_not_expose_gold_answers':
                required=[ROOT/'data/mof_benchmark_150_v4.json',ROOT/'data/mof_chemunity/computational_properties.csv']
        elif filename=='test_expanded_pipeline.py' and name not in (
            'test_stable_graph_ids_and_frames_do_not_depend_on_input_order',
            'test_case_only_alias_variants_cannot_create_uuid_collisions'):
            required=[ROOT/'data/mof_chemunity/computational_properties.csv']
        elif filename=='test_graphrag_app.py' and name in (
            'test_expanded_runtime_artifacts_are_ready','test_verified_global_reduce_uses_all_16_graphrag_reports',
            'test_report_reducer_reproduces_every_report_answerable_benchmark_query'):
            required=[ROOT/'mof_graphrag_expanded/output/community_reports.parquet']
        elif filename=='test_compare_mof_150_fair.py' and name in (
            'test_structured_context_executes_source_query_and_never_reads_gold',
            'test_all_structured_query_specs_reproduce_gold_without_using_gold'):
            required=[ROOT/'data/mof_benchmark_150_v4.json',ROOT/'mof_graphrag_expanded/output/normalized/mofs.parquet']
        missing=[str(p.relative_to(ROOT)) for p in required if not p.exists()]
        if missing:
            item.add_marker(pytest.mark.skip(reason='Original research assets unavailable (not replaced by mock): '+', '.join(missing)))
