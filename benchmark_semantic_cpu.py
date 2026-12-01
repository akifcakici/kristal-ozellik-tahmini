"""Label-free FP32 runtime benchmark; does not alter experiment predictions."""
import time, numpy as np, torch, onnxruntime as ort
from sentence_transformers import SentenceTransformer, export_optimized_onnx_model
from semantic_encoder import MODEL_PATH
from textedge_router.common import ROOT, read_rows, write_json
torch.set_num_threads(4)
options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
if not (MODEL_PATH/'onnx/model_O3.onnx').exists():
    model=SentenceTransformer(str(MODEL_PATH),backend='onnx',model_kwargs={'session_options':options,'file_name':'model.onnx','export':True})
    export_optimized_onnx_model(model,'O3',str(MODEL_PATH))
texts=read_rows(ROOT/'results/real_research/semantic_v2/residual_train_blind.csv').description.iloc[:64].str.slice(0,800).tolist()
fp=SentenceTransformer(str(MODEL_PATH),device='cpu')
start=time.monotonic();a=fp.encode(texts,batch_size=32,normalize_embeddings=True);fp_time=time.monotonic()-start
optimized=SentenceTransformer(str(MODEL_PATH),backend='onnx',model_kwargs={'session_options':options,'file_name':'onnx/model_O3.onnx','export':False})
start=time.monotonic();b=optimized.encode(texts,batch_size=32,normalize_embeddings=True);ort_time=time.monotonic()-start
report={'fp32_torch_seconds':fp_time,'fp32_onnx_seconds':ort_time,'mean_cosine':float(np.mean(np.sum(a*b,axis=1))),'min_cosine':float(np.min(np.sum(a*b,axis=1)))}
write_json(ROOT/'results/real_research/semantic_v2/fp32_backend_comparison.json',report);print(report,flush=True)
