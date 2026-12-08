from abc import ABC, abstractmethod
from pathlib import Path
import numpy as np, torch

ACTIONS=["1","2","3","4"]

def vec(obs):
    return np.asarray([min(obs.get(k,0)/scale,1) for k,scale in [('latency_ms',2000),('p95_ms',2000),('batch_ms',3000),('throughput',200),('failure_rate',1),('requests',64),('replicas',4)]],dtype=np.float32)

class TrainableAgent(ABC):
    def __init__(self,name,cfg):
        self.name=name; self.cfg=cfg; self.training=True
    def reset(self,seed):
        np.random.seed(seed); torch.manual_seed(seed)
    def set_training(self,v): self.training=bool(v)
    @abstractmethod
    def predict(self,obs): ...
    @abstractmethod
    def update(self,obs,action,reward,next_obs,done): ...
    def save(self,path):
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        torch.save(self.state_dict(),path)
    def load(self,path):
        self.load_state_dict(torch.load(path,map_location="cpu",weights_only=False))
    @abstractmethod
    def state_dict(self): ...
    @abstractmethod
    def load_state_dict(self,s): ...
