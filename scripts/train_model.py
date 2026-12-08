"""Train/evaluate the CNN on the archive's existing train/test folders; export ONNX."""
import json, os, random, sys, time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from src.cnn import GestureCNN

def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(42)
    train_dir, test_dir = "data/public/train/train", "data/public/test/test"
    if not os.path.isdir(train_dir): raise SystemExit("Run scripts/prepare_dataset.py first")
    train_tf = transforms.Compose([transforms.Grayscale(), transforms.Resize((50,50)),
        transforms.RandomAffine(degrees=8, translate=(.06,.06), scale=(.92,1.08)),
        transforms.ToTensor()])
    eval_tf = transforms.Compose([transforms.Grayscale(), transforms.Resize((50,50)), transforms.ToTensor()])
    train_data, test_data = datasets.ImageFolder(train_dir, transform=train_tf), datasets.ImageFolder(test_dir, transform=eval_tf)
    if train_data.classes != test_data.classes: raise RuntimeError("Train/test class folders differ")
    workers = 0  # Windows-friendly and deterministic
    train_loader = DataLoader(train_data, batch_size=256, shuffle=True, num_workers=workers, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_data, batch_size=256, shuffle=False, num_workers=workers, pin_memory=torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda": torch.backends.cudnn.benchmark = True
    model = GestureCNN(len(train_data.classes)).to(device)
    if device.type == "cuda":
        print("Training on", torch.cuda.get_device_name(0), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 6
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()
    history=[]
    for epoch in range(epochs):
        model.train(); sum_loss=0.; correct=0; seen=0
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits=model(images); loss=loss_fn(logits,labels); loss.backward(); optimizer.step()
            sum_loss += loss.item()*len(labels); correct += (logits.argmax(1)==labels).sum().item(); seen += len(labels)
        scheduler.step()
        row={"epoch":epoch+1,"train_loss":sum_loss/seen,"train_accuracy":correct/seen}
        history.append(row); print("Epoch {}/{} | loss {:.4f} | train accuracy {:.2%}".format(epoch+1,epochs,row['train_loss'],row['train_accuracy']),flush=True)
    model.eval(); ys=[]; ps=[]; latency=[]
    with torch.inference_mode():
        for images, labels in test_loader:
            images=images.to(device); labels=labels.numpy()
            if device.type == "cuda": torch.cuda.synchronize()
            t0=time.perf_counter(); logits=model(images)
            if device.type == "cuda": torch.cuda.synchronize()
            latency.append((time.perf_counter()-t0)*1000/len(labels))
            ys.extend(labels.tolist()); ps.extend(logits.argmax(1).cpu().tolist())
    ys=np.asarray(ys,dtype=np.int64); ps=np.asarray(ps,dtype=np.int64)
    test_acc=float(np.mean(ys==ps)); matrix=np.zeros((len(train_data.classes),len(train_data.classes)),dtype=np.int64)
    np.add.at(matrix,(ys,ps),1)
    class_report={}
    for i,name in enumerate(train_data.classes):
        tp=int(matrix[i,i]); support=int(matrix[i,:].sum()); predicted=int(matrix[:,i].sum())
        precision=tp/predicted if predicted else 0.; recall=tp/support if support else 0.
        class_report[name]={"precision":precision,"recall":recall,"f1-score":2*precision*recall/(precision+recall) if precision+recall else 0.,"support":support}
    os.makedirs("models",exist_ok=True); os.makedirs("reports/generated",exist_ok=True)
    cpu_model=model.to("cpu").eval()
    torch.save({"state_dict":cpu_model.state_dict(),"classes":train_data.classes,"image_size":50},"models/gesture_cnn.pth")
    torch.onnx.export(cpu_model,torch.zeros(1,1,50,50),"models/gesture_cnn.onnx",input_names=["image"],output_names=["logits"],opset_version=17,dynamo=False)
    report={"model":"Compact CNN, 50x50 grayscale hand silhouettes","classes":train_data.classes,
      "train_images":len(train_data),"test_images":len(test_data),"epochs":epochs,
      "device":torch.cuda.get_device_name(0) if device.type=="cuda" else "CPU",
      "seed":42,"test_accuracy":float(test_acc),"test_accuracy_percent":round(test_acc*100,2),
      "test_inference_ms_per_image_p50":float(np.percentile(latency,50)),
      "classification_report":class_report,
      "confusion_matrix":matrix.tolist(),"training_history":history,
      "evaluation_split":"Provided train/test folders; split provenance and subject identities are not supplied.",
      "limitation":"This score is not subject-independent accuracy. Webcam camera data has domain shift from the isolated silhouette images."}
    with open("reports/generated/model_evaluation.json","w",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print("\nTest accuracy: {:.2f}% | per-image inference p50: {:.3f} ms".format(test_acc*100,np.percentile(latency,50)))
    print("Saved model, ONNX, and report under models/ and reports/generated/")

if __name__=="__main__": main()
