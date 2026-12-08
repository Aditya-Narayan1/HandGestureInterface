"""Static post-training INT8 quantization and accuracy/size comparison."""
import json, os, sys, time
import numpy as np
import cv2
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.calibrate import CalibrationMethod

ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)

class GestureCalibrationReader(CalibrationDataReader):
    def __init__(self, folder, limit=512):
        self.samples=[]
        classes=sorted(d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder,d)))
        paths=[os.path.join(folder,c,f) for c in classes for f in os.listdir(os.path.join(folder,c)) if f.lower().endswith(('.jpg','.png','.jpeg'))]
        self.samples=[]
        step=max(1,len(paths)//limit)
        for p in paths[::step][:limit]:
            image=cv2.imread(p,cv2.IMREAD_GRAYSCALE)
            image=cv2.resize(image,(50,50)).astype(np.float32)/255.
            self.samples.append({"image":image[None,None,:,:]})
            if len(self.samples)>=limit: break
        self.index=0
    def get_next(self):
        if self.index>=len(self.samples): return None
        x=self.samples[self.index]; self.index+=1; return x
    def rewind(self): self.index=0

def evaluate(path, folder):
    session=ort.InferenceSession(path,providers=["CPUExecutionProvider"])
    classes=sorted(d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder,d)))
    paths=[(os.path.join(folder,c,f),classes.index(c)) for c in classes for f in os.listdir(os.path.join(folder,c)) if f.lower().endswith(('.jpg','.png','.jpeg'))]
    correct=0; latency=[]
    for p,label in paths:
        image=cv2.imread(p,cv2.IMREAD_GRAYSCALE); x=cv2.resize(image,(50,50)).astype(np.float32)[None,None,:,:]/255.
        t=time.perf_counter(); logits=session.run(None,{"image":x})[0][0]; latency.append((time.perf_counter()-t)*1000)
        correct+=int(int(logits.argmax())==label)
    return correct/len(paths),float(np.percentile(latency,95))

def main():
    fp="models/gesture_cnn.onnx"; out="models/gesture_cnn_int8.onnx"
    if not os.path.isfile(fp): raise SystemExit("Run scripts/train_model.py first")
    reader=GestureCalibrationReader("data/public/train/train")
    quantize_static(fp,out,reader,quant_format=QuantFormat.QDQ,activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,per_channel=True,calibrate_method=CalibrationMethod.MinMax)
    fp_acc,fp_p95=evaluate(fp,"data/public/test/test")
    int8_acc,int8_p95=evaluate(out,"data/public/test/test")
    report={"method":"ONNX Runtime static post-training quantization (INT8, QDQ, MinMax calibration)",
      "calibration_images":len(reader.samples),"fp32_test_accuracy":fp_acc,"int8_test_accuracy":int8_acc,
      "accuracy_delta_percentage_points":(int8_acc-fp_acc)*100,"fp32_file_mb":os.path.getsize(fp)/1e6,
      "int8_file_mb":os.path.getsize(out)/1e6,"fp32_cpu_inference_p95_ms":fp_p95,"int8_cpu_inference_p95_ms":int8_p95,
      "note":"Timing is per image on this CPU; it is not camera-in-loop latency. Test split has no verified subject IDs."}
    os.makedirs("reports/generated",exist_ok=True)
    with open("reports/generated/ptq_comparison.json","w",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
