"""Export the saved PyTorch checkpoint at an opset compatible with INT8 QDQ."""
import os, sys, torch
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0,ROOT)
from src.cnn import GestureCNN

def main():
    ckpt=torch.load("models/gesture_cnn.pth",map_location="cpu",weights_only=False)
    model=GestureCNN(len(ckpt["classes"])); model.load_state_dict(ckpt["state_dict"]); model.eval()
    torch.onnx.export(model,torch.zeros(1,1,50,50),"models/gesture_cnn.onnx",input_names=["image"],
        output_names=["logits"],opset_version=17,dynamo=False)
    print("Exported models/gesture_cnn.onnx (opset 17)")

if __name__=="__main__": main()
