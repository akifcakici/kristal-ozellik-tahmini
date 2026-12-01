"""Independent CPU work while the full corpus is being embedded; no test scoring."""
from threadpoolctl import threadpool_limits
from semantic_volume_experiment import OUT, baseline, residual_candidates, read_rows, texts
from semantic_encoder import cached_encode

if __name__=='__main__':
    with threadpool_limits(limits=4):
        for split in ('residual_train','validation','guard','test','confirmation','composition_ood'):
            baseline(split,all_properties=split in ('test','confirmation','composition_ood'))
            cached_encode(texts(read_rows(OUT/f'{split}_blind.csv')),OUT/f'{split}_dense.npy',max_tokens=254)
        for split in ('validation','guard','test','confirmation','composition_ood'):
            residual_candidates(split)
            print('Training-only residual experts ready:',split,flush=True)
