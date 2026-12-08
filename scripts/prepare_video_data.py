"""Sample hand crops from D:\\Gesture Recog Dataset.zip using its video class and subject IDs."""
import csv, os, re, sys, zipfile
import cv2
import mediapipe as mp
import numpy as np

ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
ARCHIVE=r"D:\Gesture Recog Dataset.zip"
VIDEO_DIR="data/video_clips"; SAMPLE_DIR="data/video_samples"

def normalized_hand_box(hand,w,h):
    xs=[p.x*w for p in hand.landmark]; ys=[p.y*h for p in hand.landmark]
    x1,x2=min(xs),max(xs); y1,y2=min(ys),max(ys)
    pad=max(6,(x2-x1)*.22); pad_y=max(6,(y2-y1)*.22)
    return [max(0,int(x1-pad)),max(0,int(y1-pad_y)),min(w,int(x2+pad))-max(0,int(x1-pad)),min(h,int(y2+pad_y))-max(0,int(y1-pad_y))]

def preprocess(frame,box):
    x,y,bw,bh=box; side=max(bw,bh); cx=x+bw//2; cy=y+bh//2; h,w=frame.shape[:2]
    x1=max(0,cx-side//2); y1=max(0,cy-side//2); x2=min(w,cx+(side+1)//2); y2=min(h,cy+(side+1)//2)
    crop=frame[y1:y2,x1:x2]
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY); gray=cv2.GaussianBlur(gray,(5,5),0)
    _,mask=cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    if np.mean(mask)>127.5: mask=cv2.bitwise_not(mask)
    return cv2.resize(mask,(50,50),interpolation=cv2.INTER_AREA)

def main():
    if not os.path.isfile(ARCHIVE): raise SystemExit("Archive not found: {}".format(ARCHIVE))
    os.makedirs(VIDEO_DIR,exist_ok=True); os.makedirs(SAMPLE_DIR,exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as zf:
        videos=[n for n in zf.namelist() if re.fullmatch(r"files/\d+/[A-Za-z_]+\.mp4",n)]
        for name in videos:
            target=os.path.join(VIDEO_DIR,*name.split("/"))
            os.makedirs(os.path.dirname(target),exist_ok=True)
            if not os.path.exists(target):
                with zf.open(name) as src, open(target,"wb") as dst: dst.write(src.read())
    hands=mp.solutions.hands.Hands(static_image_mode=False,max_num_hands=1,model_complexity=0,
        min_detection_confidence=.60,min_tracking_confidence=.50)
    counts={}; manifest=[]
    try:
        for root,_,files in os.walk(VIDEO_DIR):
            for filename in sorted(files):
                if not filename.lower().endswith('.mp4'): continue
                path=os.path.join(root,filename); subject=os.path.basename(root); label=os.path.splitext(filename)[0]
                cap=cv2.VideoCapture(path); fps=cap.get(cv2.CAP_PROP_FPS) or 30.; stride=max(1,round(fps/5)); frame_i=0; kept=0
                while True:
                    ok,frame=cap.read()
                    if not ok: break
                    frame_i+=1
                    if frame_i%stride: continue
                    result=hands.process(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                    if not result.multi_hand_landmarks: continue
                    box=normalized_hand_box(result.multi_hand_landmarks[0],frame.shape[1],frame.shape[0])
                    image=preprocess(frame,box)
                    out_dir=os.path.join(SAMPLE_DIR,label,subject); os.makedirs(out_dir,exist_ok=True)
                    out_path=os.path.join(out_dir,"{}_f{:06d}.png".format(subject,frame_i))
                    cv2.imwrite(out_path,image); kept+=1
                cap.release(); counts[label]=counts.get(label,0)+kept
                manifest.append({"subject":subject,"gesture":label,"video":os.path.relpath(path,ROOT),"sampled_hand_frames":kept})
                print("{} / {}: {} hand frames".format(subject,label,kept),flush=True)
    finally: hands.close()
    with open("reports/video_dataset_manifest.csv","w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=["subject","gesture","video","sampled_hand_frames"]); writer.writeheader(); writer.writerows(manifest)
    print("Total sampled frames:",sum(counts.values()),"| classes:",counts)
    print("Subjects/classes in this ZIP are incomplete; review reports/video_dataset_manifest.csv before making an accuracy claim.")

if __name__=="__main__": main()
