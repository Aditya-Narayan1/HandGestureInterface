"""Train and evaluate A-Z landmark classification; export FP32 ONNX."""
import json,os,random,sys
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0,ROOT)
from src.keypoint_classifier import KeypointClassifier

def main():
    torch.set_num_threads(4); torch.set_num_interop_threads(2)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    data=np.load('data/numero_keypoints.npz',allow_pickle=False); X=data['X']; y=data['y']; labels=data['labels'].tolist()
    rng=np.random.default_rng(42); train_idx=[]; test_idx=[]
    for cls in np.unique(y):
        idx=np.where(y==cls)[0]; rng.shuffle(idx); n=max(1,round(.2*len(idx)))
        test_idx.extend(idx[:n]); train_idx.extend(idx[n:])
    train_idx=np.asarray(train_idx); test_idx=np.asarray(test_idx)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cuda': torch.backends.cudnn.benchmark=True
    model=KeypointClassifier(len(labels)).to(device)
    train_ds=TensorDataset(torch.from_numpy(X[train_idx]),torch.from_numpy(y[train_idx]))
    loader=DataLoader(train_ds,batch_size=64,shuffle=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=1e-3)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=120)
    criterion=nn.CrossEntropyLoss(); history=[]; epochs=120
    if device.type=='cuda': print('Training on',torch.cuda.get_device_name(0),flush=True)
    for epoch in range(epochs):
        model.train(); total=0.; correct=0
        for xb,yb in loader:
            xb=xb.to(device); yb=yb.to(device)
            # Small landmark noise adds tolerance to webcam keypoint jitter.
            xb=xb+torch.randn_like(xb)*.008
            optimizer.zero_grad(set_to_none=True); out=model(xb); loss=criterion(out,yb); loss.backward(); optimizer.step()
            total+=loss.item()*len(yb); correct+=(out.argmax(1)==yb).sum().item()
        scheduler.step(); history.append({'epoch':epoch+1,'loss':total/len(train_ds),'accuracy':correct/len(train_ds)})
        if (epoch+1)%20==0: print('epoch {}/{} loss {:.4f} train {:.1%}'.format(epoch+1,epochs,total/len(train_ds),correct/len(train_ds)),flush=True)
    model.eval();
    with torch.inference_mode(): logits=model(torch.from_numpy(X[test_idx]).to(device)).cpu().numpy()
    pred=logits.argmax(1); yt=y[test_idx]; nclass=len(labels)
    matrix=np.zeros((nclass,nclass),dtype=np.int64); np.add.at(matrix,(yt,pred),1)
    class_report={}
    for i,label in enumerate(labels):
        tp=int(matrix[i,i]); support=int(matrix[i].sum()); predicted=int(matrix[:,i].sum())
        precision=tp/predicted if predicted else 0.; recall=tp/support if support else 0.
        class_report[label]={'precision':precision,'recall':recall,'f1':2*precision*recall/(precision+recall) if precision+recall else 0.,'support':support}
    os.makedirs('models',exist_ok=True); os.makedirs('reports/generated',exist_ok=True)
    cpu_model=model.cpu().eval()
    torch.save({'state_dict':cpu_model.state_dict(),'labels':labels,'input_features':42},'models/numero_keypoint_mlp.pth')
    torch.onnx.export(cpu_model,torch.zeros(1,42),'models/numero_keypoint_mlp.onnx',input_names=['features'],output_names=['logits'],opset_version=17,dynamo=False)
    report={'dataset':'Hand Gesture Dataset Numero (Desktop)','samples':int(len(X)),'classes':labels,
      'train_samples':int(len(train_idx)),'test_samples':int(len(test_idx)),'split':'stratified random image split, seed=42',
      'device':torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU','test_accuracy':float(np.mean(pred==yt)),
      'test_accuracy_percent':round(float(np.mean(pred==yt))*100,2),'classification_report':class_report,
      'confusion_matrix':matrix.tolist(),'training_history':history,
      'limitation':'No subject IDs are present; this is image-level, not subject-independent accuracy. J and Z require motion and are not represented by a single still hand pose.'}
    with open('reports/generated/numero_keypoint_evaluation.json','w',encoding='utf-8') as f: json.dump(report,f,indent=2)
    print('Held-out image accuracy: {:.2f}% ({}/{})'.format(report['test_accuracy_percent'],int(np.sum(pred==yt)),len(yt)))
    print('Saved FP32 checkpoint and ONNX model.')

if __name__=='__main__': main()
