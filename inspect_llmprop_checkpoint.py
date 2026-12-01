from pathlib import Path
import torch
from textedge_router.common import ROOT,write_json

if __name__=='__main__':
    root=ROOT/'external/LLM-Prop/official_artifacts/paper_release/checkpoints';report={}
    for path in root.glob('*.pt'):
        state=torch.load(path,map_location='cpu',weights_only=True)
        print(path.name,len(state),flush=True)
        print([(k,tuple(v.shape)) for k,v in state.items() if 'shared' in k or 'linear_regressor' in k or 'relative_attention_bias' in k],flush=True)
        print('Legacy:',[k for k in state if not k.startswith(('model.','linear_regressor.'))],flush=True)
        report[path.name]={k:list(v.shape) for k,v in state.items()}
    write_json(ROOT/'results/real_research/checkpoint_shapes.json',report)
