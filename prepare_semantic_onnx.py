"""Convert pinned transformer to CPU int8; check agreement without any labels."""
import time, numpy as np
from sentence_transformers import SentenceTransformer, export_dynamic_quantized_onnx_model
from semantic_encoder import MODEL_PATH, MODEL_ID, REVISION
from textedge_router.common import ROOT, read_rows, write_json, sha256
import onnxruntime as ort
import torch
torch.set_num_threads(4)
options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
if not (MODEL_PATH/'onnx/model_quint8_avx2.onnx').exists():
    model=SentenceTransformer(str(MODEL_PATH),backend='onnx',model_kwargs={'session_options':options})
    export_dynamic_quantized_onnx_model(model,'avx2',str(MODEL_PATH))
fp=SentenceTransformer(str(MODEL_PATH),device='cpu')
quant=SentenceTransformer(str(MODEL_PATH),backend='onnx',model_kwargs={'file_name':'onnx/model_quint8_avx2.onnx','session_options':options,'export':False})
data=read_rows(ROOT/'results/real_research/semantic_v2/residual_train_blind.csv').description.iloc[:64].str.slice(0,800).tolist()
start=time.monotonic();a=fp.encode(data,normalize_embeddings=True,batch_size=32);fp_seconds=time.monotonic()-start
start=time.monotonic();b=quant.encode(data,normalize_embeddings=True,batch_size=32);quant_seconds=time.monotonic()-start
agreement=np.sum(a*b,axis=1)
report={'model':MODEL_ID,'revision':REVISION,'backend':'onnx_dynamic_int8_avx2','model_sha256':sha256(MODEL_PATH/'onnx/model_quint8_avx2.onnx'),
        'label_free_documents':64,'mean_cosine_agreement':float(agreement.mean()),'minimum_cosine_agreement':float(agreement.min()),
        'fp32_seconds':fp_seconds,'int8_seconds':quant_seconds}
write_json(ROOT/'results/real_research/semantic_v2/encoder_precision_check.json',report)
print(report,flush=True)
if agreement.mean()<.99:raise RuntimeError('Quantized encoder agreement check failed')
