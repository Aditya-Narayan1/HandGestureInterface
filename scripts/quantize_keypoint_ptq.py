"""Static INT8 PTQ for the 42-feature landmark MLP with held-out comparison."""
import json,os,time
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader,QuantFormat,QuantType,quantize_static
from onnxruntime.quantization.calibrate import CalibrationMethod

ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)

class Reader(CalibrationDataReader):
    def __init__(self,X): self.X=X; self.i=0
    def get_next(self):
        if self.i>=len(self.X): return None
        item={'features':self.X[self.i:self.i+1].astype(np.float32)}; self.i+=1; return item
    def rewind(self): self.i=0

def main():
    data=np.load('data/numero_keypoints.npz',allow_pickle=False); X=data['X']; y=data['y']; labels=data['labels'].tolist()
    rng=np.random.default_rng(42); tr=[]; te=[]
    for cls in np.unique(y):
        idx=np.where(y==cls)[0]; rng.shuffle(idx); n=max(1,round(.2*len(idx))); te.extend(idx[:n]); tr.extend(idx[n:])
    tr=np.asarray(tr); te=np.asarray(te); fp='models/numero_keypoint_mlp.onnx'; q='models/numero_keypoint_mlp_int8.onnx'
    reader=Reader(X[tr][:512])
    quantize_static(fp,q,reader,quant_format=QuantFormat.QDQ,activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,per_channel=True,calibrate_method=CalibrationMethod.MinMax)
    report={'method':'ONNX Runtime static INT8 PTQ, QDQ, MinMax','classes':labels,'calibration_samples':min(512,len(tr)),
      'image_test_accuracy_fp32':None,'image_test_accuracy_int8':None}
    for name,path in [('fp32',fp),('int8',q)]:
        session=ort.InferenceSession(path,providers=['CPUExecutionProvider'])
        preds=[int(session.run(None,{'features':X[i:i+1].astype(np.float32)})[0][0].argmax()) for i in te]
        report['image_test_accuracy_'+name]=float(np.mean(np.asarray(preds)==y[te]))
        report[name+'_model_bytes']=os.path.getsize(path)
    report['accuracy_delta_percentage_points']=(report['image_test_accuracy_int8']-report['image_test_accuracy_fp32'])*100
    os.makedirs('reports/generated',exist_ok=True)
    with open('reports/generated/numero_ptq_comparison.json','w',encoding='utf-8') as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
