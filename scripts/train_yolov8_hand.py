"""Fine-tune YOLOv8n hand detection from boxes derived from Desktop keypoint labels."""
import os,shutil
from ultralytics import YOLO

ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    data=os.path.join(ROOT,'data','numero_yolo','dataset.yaml')
    model=YOLO('yolov8n.pt')  # COCO pretrained initialization
    result=model.train(data=data,epochs=45,imgsz=416,batch=16,device=0,workers=0,
        project=os.path.join(ROOT,'models','yolo_training'),name='numero_hand',exist_ok=True,
        patience=10,seed=42,plots=False,verbose=False,cache=True)
    best=os.path.join(str(result.save_dir),'weights','best.pt')
    if not os.path.isfile(best): raise RuntimeError('YOLOv8 training did not produce best.pt')
    target=os.path.join(ROOT,'models','numero_yolov8_hand.pt'); shutil.copy2(best,target)
    detector=YOLO(target)
    detector.export(format='onnx',imgsz=320,dynamic=False,simplify=False,opset=12,device='cpu')
    print('Saved YOLOv8 PyTorch and ONNX hand detectors in models/.')

if __name__=='__main__': main()
