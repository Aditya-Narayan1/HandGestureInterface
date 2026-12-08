"""Small landmark MLP trained from the 21 annotated points in Hand Gesture Dataset Numero."""
import torch.nn as nn

class KeypointClassifier(nn.Module):
    def __init__(self, classes=26):
        super().__init__()
        self.net=nn.Sequential(
            nn.Linear(42,128),nn.BatchNorm1d(128),nn.ReLU(inplace=True),nn.Dropout(.2),
            nn.Linear(128,64),nn.BatchNorm1d(64),nn.ReLU(inplace=True),nn.Dropout(.15),
            nn.Linear(64,classes))
    def forward(self,x): return self.net(x)
