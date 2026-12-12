"""Independent models sharing the same residual architecture."""
import numpy as np
import torch
from torch import nn

AZ_CONTEXT = "az_global_context_v1"

class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.ReLU(),
                                  nn.Conv2d(width,width,3,padding=1))

    def forward(self,x):
        return torch.relu(x+self.body(x))


class Network(nn.Module):
    def __init__(self, kind, width=64, blocks=4, size=15, *, global_context=False, architecture=None):
        super().__init__()
        if kind not in ("ddqn","az"):
            raise ValueError("Unknown network type")
        self.kind=kind
        self.architecture = architecture or ("global_context_v1" if global_context else "local_v1")
        supported = {"ddqn": ("local_v1", "global_context_v1"), "az": ("local_v1", AZ_CONTEXT)}
        if self.architecture not in supported[kind]:
            raise ValueError("Unsupported architecture for model type")
        self.global_context = self.architecture != "local_v1"
        self.backbone=nn.Sequential(nn.Conv2d(2,width,3,padding=1),nn.ReLU(),
                                    *(Residual(width) for _ in range(blocks)))
        self.actions=(nn.Sequential(nn.Conv2d(3*width,width,1),nn.ReLU(),
                                    nn.Conv2d(width,1,1),nn.Flatten()) if self.global_context
                      else nn.Sequential(nn.Conv2d(width,1,1),nn.Flatten()))
        if self.architecture == AZ_CONTEXT:
            self.value = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, 1), nn.Tanh())
        elif kind=="az":
            self.value=nn.Sequential(nn.Conv2d(width,1,1),nn.ReLU(),nn.Flatten(),
                                     nn.Linear(size*size,1),nn.Tanh())

    def forward(self,x):
        x=self.backbone(x)
        features=x
        if self.global_context:
            average=x.mean(dim=(2,3),keepdim=True)
            maximum=x.amax(dim=(2,3),keepdim=True)
            features=torch.cat((x,average.expand_as(x),maximum.expand_as(x)),dim=1)
        policy=self.actions(features)
        if self.architecture == AZ_CONTEXT:
            value = self.value(torch.cat((average.flatten(1), maximum.flatten(1)), dim=1))
            return policy, value.squeeze(-1)
        return policy if self.kind=="ddqn" else (policy,self.value(x).squeeze(-1))


def planes(boards,device):
    array=np.asarray(boards)
    x=torch.as_tensor(array if array.flags.writeable else array.copy(),device=device)
    return torch.stack((x==1,x==-1),dim=1).float()


def device_for(name):
    if name=="auto":
        name="cuda" if torch.cuda.is_available() else "cpu"
    device=torch.device(name)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return device
