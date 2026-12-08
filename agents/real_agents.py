import numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
from .base import TrainableAgent, ACTIONS, vec

NOBS=7; NACT=4

class MLP(nn.Module):
    def __init__(self,out,h=128):
        super().__init__(); self.net=nn.Sequential(nn.Linear(NOBS,h),nn.Tanh(),nn.Linear(h,h),nn.Tanh(),nn.Linear(h,out))
    def forward(self,x): return self.net(x)

class HydraAgent(TrainableAgent):
    """Trainable multi-head actor-critic adapter for the paper's Hydra controller."""
    def __init__(self,cfg):
        super().__init__("hydra",cfg); self.actor=MLP(NACT); self.value=MLP(1)
        self.opt=torch.optim.Adam(list(self.actor.parameters())+list(self.value.parameters()),lr=cfg["learning_rate"])
        self.gamma=cfg["gamma"]; self.ent=cfg["entropy_coeff"]
    def predict(self,obs):
        x=torch.tensor(vec(obs)).unsqueeze(0); logits=self.actor(x)
        if self.training: return ACTIONS[torch.distributions.Categorical(logits=logits).sample().item()]
        return ACTIONS[logits.argmax(-1).item()]
    def update(self,o,a,r,n,d):
        x=torch.tensor(vec(o)).unsqueeze(0); nx=torch.tensor(vec(n)).unsqueeze(0)
        ai=torch.tensor([ACTIONS.index(a)]); dist=torch.distributions.Categorical(logits=self.actor(x))
        v=self.value(x).squeeze(); nv=self.value(nx).squeeze().detach()
        target=torch.tensor(float(r))+(0 if d else self.gamma*nv); adv=target-v
        loss=-(dist.log_prob(ai)*adv.detach()).mean()+.5*adv.pow(2)-self.ent*dist.entropy().mean()
        self.opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(self.actor.parameters())+list(self.value.parameters()),1); self.opt.step()
    def state_dict(self): return {"actor":self.actor.state_dict(),"value":self.value.state_dict(),"opt":self.opt.state_dict()}
    def load_state_dict(self,s): self.actor.load_state_dict(s["actor"]); self.value.load_state_dict(s["value"]); self.opt.load_state_dict(s["opt"])

class CoSTARAgent(HydraAgent):
    """Conservative actor-critic adapter: same learned policy family plus action-change/resource penalty."""
    def __init__(self,cfg):
        super().__init__(cfg); self.name="costar"; self.prev="noop"
    def reset(self,seed): super().reset(seed); self.prev="noop"
    def predict(self,obs):
        a=super().predict(obs); self.prev=a; return a
    def update(self,o,a,r,n,d):
        penalty=0.0
        if int(a)!=int(o.get("replicas",1)): penalty=.02
        elif int(a)>int(o.get("replicas",1)) and float(o.get("latency_ms",0))<40 and float(o.get("failure_rate",0))==0: penalty=.05
        super().update(o,a,float(r)-penalty,n,d)

class Replay:
    def __init__(self,n=100000): self.d=deque(maxlen=n)
    def add(self,*x): self.d.append(x)
    def sample(self,n):
        idx=np.random.choice(len(self.d),min(n,len(self.d)),replace=False)
        return [self.d[i] for i in idx]

class TDModel(nn.Module):
    def __init__(self):
        super().__init__(); self.enc=nn.Sequential(nn.Linear(NOBS,128),nn.ELU(),nn.Linear(128,64))
        self.dyn=nn.Sequential(nn.Linear(64+NACT,128),nn.ELU(),nn.Linear(128,64))
        self.rew=nn.Sequential(nn.Linear(64+NACT,128),nn.ELU(),nn.Linear(128,1))
        self.q=nn.Sequential(nn.Linear(64+NACT,128),nn.ELU(),nn.Linear(128,1))
    def z(self,x): return self.enc(x)

class TDMPC2Agent(TrainableAgent):
    """Discrete-action adaptation of TD-MPC2 concepts: learned latent dynamics, reward/Q heads, short-horizon planning."""
    def __init__(self,cfg):
        super().__init__("tdmpc2",cfg); self.m=TDModel(); self.opt=torch.optim.Adam(self.m.parameters(),lr=cfg["learning_rate"])
        self.gamma=cfg["gamma"]; self.batch=cfg["batch_size"]; self.replay=Replay()
    def _onehot(self,a):
        return F.one_hot(torch.as_tensor(a),NACT).float()
    def predict(self,obs):
        x=torch.tensor(vec(obs)).unsqueeze(0)
        with torch.no_grad():
            z=self.m.z(x); scores=[]
            for a in range(NACT):
                ah=self._onehot([a]); za=torch.cat([z,ah],-1)
                scores.append((self.m.rew(za)+self.m.q(za)).item())
        if self.training and np.random.rand()<.08: return ACTIONS[np.random.randint(NACT)]
        return ACTIONS[int(np.argmax(scores))]
    def update(self,o,a,r,n,d):
        self.replay.add(vec(o),ACTIONS.index(a),float(r),vec(n),float(d))
        if len(self.replay.d)<32:return
        b=self.replay.sample(self.batch)
        s=torch.tensor(np.stack([x[0] for x in b])); ai=torch.tensor([x[1] for x in b]); rr=torch.tensor([x[2] for x in b]).float()
        ns=torch.tensor(np.stack([x[3] for x in b])); dd=torch.tensor([x[4] for x in b]).float()
        z=self.m.z(s); nz=self.m.z(ns).detach(); ah=self._onehot(ai); za=torch.cat([z,ah],-1)
        predz=self.m.dyn(za); predr=self.m.rew(za).squeeze(); q=self.m.q(za).squeeze()
        with torch.no_grad():
            qn=[]
            for j in range(NACT):
                aa=self._onehot(torch.full((len(b),),j)); qn.append(self.m.q(torch.cat([nz,aa],-1)).squeeze())
            target=rr+(1-dd)*self.gamma*torch.stack(qn,1).max(1).values
        loss=F.mse_loss(predz,nz)+F.mse_loss(predr,rr)+F.mse_loss(q,target)
        self.opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(self.m.parameters(),10); self.opt.step()
    def state_dict(self): return {"model":self.m.state_dict(),"opt":self.opt.state_dict()}
    def load_state_dict(self,s): self.m.load_state_dict(s["model"]); self.opt.load_state_dict(s["opt"])

class DreamerNet(nn.Module):
    def __init__(self):
        super().__init__(); self.gru=nn.GRUCell(NOBS+NACT,128); self.actor=nn.Linear(128,NACT); self.value=nn.Linear(128,1); self.reward=nn.Linear(128,1)
class DreamerV3Agent(TrainableAgent):
    """Recurrent world-model actor-critic adapter inspired by DreamerV3's learn-model/actor/value separation."""
    def __init__(self,cfg):
        super().__init__("dreamerv3",cfg); self.m=DreamerNet(); self.opt=torch.optim.Adam(self.m.parameters(),lr=cfg["learning_rate"])
        self.gamma=cfg["gamma"]; self.ent=cfg["entropy_coeff"]; self.h=torch.zeros(1,128); self.last_action=3
    def reset(self,seed): super().reset(seed); self.h=torch.zeros(1,128); self.last_action=3
    def _advance(self,obs):
        x=torch.tensor(vec(obs)).unsqueeze(0); ah=F.one_hot(torch.tensor([self.last_action]),NACT).float()
        self.h=self.m.gru(torch.cat([x,ah],-1),self.h.detach()); return self.h
    def predict(self,obs):
        h=self._advance(obs); logits=self.m.actor(h)
        if self.training: ai=torch.distributions.Categorical(logits=logits).sample().item()
        else: ai=logits.argmax(-1).item()
        self.last_action=ai; return ACTIONS[ai]
    def update(self,o,a,r,n,d):
        # Update current latent actor/value/reward heads; recurrent latent is learned through this transition.
        h=self.h; dist=torch.distributions.Categorical(logits=self.m.actor(h)); ai=torch.tensor([ACTIONS.index(a)])
        v=self.m.value(h).squeeze(); rp=self.m.reward(h).squeeze()
        with torch.no_grad():
            x=torch.tensor(vec(n)).unsqueeze(0); ah=F.one_hot(ai,NACT).float()
            nh=self.m.gru(torch.cat([x,ah],-1),h.detach()); nv=self.m.value(nh).squeeze()
            target=torch.tensor(float(r))+(0 if d else self.gamma*nv)
        adv=target-v
        loss=F.mse_loss(rp,torch.tensor(float(r)))+.5*adv.pow(2)-(dist.log_prob(ai)*adv.detach()).mean()-self.ent*dist.entropy().mean()
        self.opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(self.m.parameters(),10); self.opt.step()
        self.h=self.h.detach()
    def state_dict(self): return {"model":self.m.state_dict(),"opt":self.opt.state_dict()}
    def load_state_dict(self,s): self.m.load_state_dict(s["model"]); self.opt.load_state_dict(s["opt"])

class BaselineAgent:
    def __init__(self,cfg=None): self.training=False
    def reset(self,seed): pass
    def set_training(self,v): pass
    def predict(self,o):
        if float(o.get("backlog",0))>50 or float(o.get("cpu_percent",0))>75:return "scale_up"
        if float(o.get("cpu_percent",0))<30 and int(o.get("replicas",1))>1:return "scale_down"
        return "noop"
    def update(self,*a): pass
