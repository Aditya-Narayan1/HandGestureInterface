"""Re-evaluate the held-out Numero images through MediaPipe and the INT8 classifier."""
import json,os,sys
import cv2,mediapipe as mp,numpy as np,onnxruntime as ort
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0,ROOT)
from app import landmark_features

def main():
    data=np.load('data/numero_keypoints.npz',allow_pickle=False); y=data['y']; files=data['filenames']; labels=data['labels'].tolist()
    rng=np.random.default_rng(42); test=[]
    for cls in np.unique(y):
        idx=np.where(y==cls)[0]; rng.shuffle(idx); test.extend(idx[:max(1,round(.2*len(idx)))])
    session=ort.InferenceSession('models/numero_keypoint_mlp_int8.onnx',providers=['CPUExecutionProvider'])
    seen=correct=0; per_class={}
    with mp.solutions.hands.Hands(static_image_mode=True,max_num_hands=1,model_complexity=0,min_detection_confidence=.50) as hands:
        for i in test:
            frame=cv2.imread(str(files[i])); result=hands.process(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            if not result.multi_hand_landmarks: continue
            logits=session.run(None,{'features':landmark_features(result.multi_hand_landmarks[0])})[0][0]
            pred=labels[int(logits.argmax())]; truth=labels[int(y[i])]
            row=per_class.setdefault(truth,{'detected':0,'correct':0}); row['detected']+=1; row['correct']+=int(pred==truth)
            seen+=1; correct+=int(pred==truth)
    report={'dataset':'Hand Gesture Dataset Numero','holdout_images':len(test),'mediapipe_detected':seen,
      'hand_detection_coverage':seen/len(test),'correct_among_detected':correct,
      'accuracy_among_detected':correct/seen if seen else 0,'per_class':per_class,
      'split':'stratified image holdout, seed=42; no subject IDs are supplied',
      'coordinate_correction':'Reflected x coordinates to align MediaPipe output with the workbook annotation convention.'}
    os.makedirs('reports/generated',exist_ok=True)
    with open('reports/generated/numero_live_landmark_holdout.json','w',encoding='utf-8') as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
