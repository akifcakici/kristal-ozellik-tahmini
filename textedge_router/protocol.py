from dataclasses import asdict, dataclass
from .common import sha256, write_json


@dataclass(frozen=True)
class ExperimentProtocol:
    retrieval_task: str = 'indexed_qa'
    prediction_task: str = 'unseen_crystal_prediction'
    test_labels_available_to_router: bool = False
    prediction_retrieval_corpus_splits: tuple = ('train',)
    no_claim_before_validation: bool = True


def freeze_protocol(output, sources):
    return write_json(output, {**asdict(ExperimentProtocol()),
        'input_sha256': {name:sha256(path) for name,path in sources.items()}})


def freeze_research_lockbox(output, sources):
    return write_json(output, {'development_phase_closed':True,
        'lockbox_labels_hidden_until_policy_frozen':True,
        'allowed_future_use_of_seen_tests':'diagnostics_only',
        'input_sha256':{k:sha256(v) for k,v in sources.items()}})
