"""AVX2 reduced-range quantization avoids saturation; label-free benchmark."""
import time, numpy as np, onnxruntime as ort, torch
from optimum.onnxruntime import ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig
from sentence_transformers import SentenceTransformer
from semantic_encoder import MODEL_PATH
from textedge_router.common import ROOT, read_rows, write_json
torch.set_num_threads(4)
options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
options.add_session_config_entry('session.intra_op.allow_spinning','0')
quantized=MODEL_PATH/'onnx/model_O3_reduced.onnx'
if not quantized.exists():
    import onnx
    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantize_dynamic(str(MODEL_PATH/'onnx/model_O3.onnx'),str(quantized),
        per_channel=True,reduce_range=True,weight_type=QuantType.QInt8,
        extra_options={'DefaultTensorType':onnx.TensorProto.FLOAT})
texts=read_rows(ROOT/'results/real_research/semantic_v2/residual_train_blind.csv').description.iloc[:64].str.slice(0,800).tolist()
report={};vectors={}
for name,filename in [('fp32','onnx/model_O3.onnx'),('int8_reduced','onnx/model_O3_reduced.onnx')]:
    model=SentenceTransformer(str(MODEL_PATH),backend='onnx',model_kwargs={'session_options':options,'file_name':filename,'export':False})
    start=time.monotonic();vectors[name]=model.encode(texts,batch_size=32,normalize_embeddings=True);report[name+'_seconds']=time.monotonic()-start
agreement=np.sum(vectors['fp32']*vectors['int8_reduced'],axis=1)
report.update(mean_cosine=float(agreement.mean()),min_cosine=float(agreement.min()))
write_json(ROOT/'results/real_research/semantic_v2/reduced_int8_backend_comparison.json',report);print(report,flush=True)
