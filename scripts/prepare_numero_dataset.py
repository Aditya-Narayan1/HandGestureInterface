"""Prepare A-Z images and 21 annotated hand points from the Desktop workbook."""
import os, random
import cv2, numpy as np, pandas as pd

ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE=os.path.join(os.path.expanduser('~'),'Desktop','Hand Gesture Dataset Numero')
OUT=os.path.join(ROOT,'data','numero_yolo')

def parse_points(row):
    points=[]
    for i in range(21):
        value=str(row[i]).replace(' ','')
        x,y=value.split(',')
        points.append([float(x),float(y)])
    return np.asarray(points,dtype=np.float32)

def main():
    workbook=os.path.join(SOURCE,'coordinate_dataset_with_filename.xlsx')
    image_root=os.path.join(SOURCE,'Image')
    if not os.path.isfile(workbook) or not os.path.isdir(image_root):
        raise SystemExit('Expected Desktop folder Hand Gesture Dataset Numero with Image/ and coordinate_dataset_with_filename.xlsx')
    table=pd.read_excel(workbook)
    rows=[]; missing=[]
    for _,row in table.iterrows():
        label=str(row['label']).strip().upper(); filename=str(row['filename']).strip()
        path=os.path.join(image_root,label,filename)
        image=cv2.imread(path)
        if image is None: missing.append(path); continue
        h,w=image.shape[:2]; points=parse_points(row)
        if points[:,0].max()>=w or points[:,1].max()>=h: continue
        rows.append((label,filename,path,image,points))
    rng=random.Random(42); splits={"train":[],"val":[]}
    labels=sorted(set(r[0] for r in rows))
    for label in labels:
        group=[r for r in rows if r[0]==label]; rng.shuffle(group)
        n_val=max(1,round(.2*len(group)))
        splits['val'].extend(group[:n_val]); splits['train'].extend(group[n_val:])
    for split,group in splits.items():
        for label,filename,path,image,pts in group:
            stem='{}_{}'.format(label,os.path.splitext(filename)[0].replace(' ','_').replace('(','').replace(')',''))
            image_dir=os.path.join(OUT,'images',split); label_dir=os.path.join(OUT,'labels',split)
            os.makedirs(image_dir,exist_ok=True); os.makedirs(label_dir,exist_ok=True)
            h,w=image.shape[:2]; x1,y1=pts.min(axis=0); x2,y2=pts.max(axis=0)
            pw=max(8.,(x2-x1)*.18); ph=max(8.,(y2-y1)*.18)
            x1=max(0.,x1-pw); y1=max(0.,y1-ph); x2=min(w-1.,x2+pw); y2=min(h-1.,y2+ph)
            cx=(x1+x2)/2/w; cy=(y1+y2)/2/h; bw=(x2-x1)/w; bh=(y2-y1)/h
            cv2.imwrite(os.path.join(image_dir,stem+'.jpg'),image,[cv2.IMWRITE_JPEG_QUALITY,92])
            with open(os.path.join(label_dir,stem+'.txt'),'w',encoding='utf-8') as f:
                f.write('0 {:.6f} {:.6f} {:.6f} {:.6f}\n'.format(cx,cy,bw,bh))
    # Use a forward-slash absolute path so Ultralytics reads it on Windows.
    yolo_root=os.path.abspath(OUT).replace('\\','/')
    names='\n'.join('  {}: {}'.format(i,label) for i,label in enumerate(['hand']))
    with open(os.path.join(OUT,'dataset.yaml'),'w',encoding='utf-8') as f:
        f.write('path: {}\ntrain: images/train\nval: images/val\nnc: 1\nnames:\n{}\n'.format(yolo_root,names))
    # Classifier feature archive from the same annotated points, wrist-relative and scale-normalized.
    features=[]; targets=[]; filenames=[]
    for label,filename,path,image,pts in rows:
        p=pts-pts[0]; scale=np.linalg.norm(p,axis=1).max(); p=p/max(float(scale),1e-6)
        features.append(p.reshape(-1)); targets.append(labels.index(label)); filenames.append(path)
    np.savez_compressed(os.path.join(ROOT,'data','numero_keypoints.npz'),X=np.asarray(features,dtype=np.float32),
        y=np.asarray(targets,dtype=np.int64),labels=np.asarray(labels),filenames=np.asarray(filenames))
    print('Images with valid 21-point annotations:',len(rows),'| classes:',labels)
    print('YOLO train/validation:',len(splits['train']),len(splits['val']),'| unmatched workbook rows:',len(missing))
    print('Prepared local copies under',OUT)

if __name__=='__main__': main()
