import torch
import torchvision

def load_segmentation_model():
    model = torchvision.models.segmentation.deeplabv3_resnet50(pretrained=True)
    return model

def load_weight_model(path='../../model/weight_predictor_example.pt'):
    class MLP(torch.nn.Module):
        def __init__(self, in_dim=4):
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Linear(in_dim,64),
                torch.nn.ReLU(),
                torch.nn.Linear(64,32),
                torch.nn.ReLU(),
                torch.nn.Linear(32,1)
            )
        def forward(self,x):
            return self.net(x)
    m = MLP()
    try:
        m.load_state_dict(torch.load(path, map_location='cpu'))
    except Exception:
        pass
    return m
