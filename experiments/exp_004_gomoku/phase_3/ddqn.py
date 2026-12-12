"""Double DQN with the successor expressed in the opponent's view."""
from copy import deepcopy
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ..core.policy import Decision
from ..learning.neural import Network, planes
from ..learning.storage import encode


@torch.no_grad()
def targets(online,target,successors,mask,rewards,done,*,clip=False):
    result=rewards.clone()
    active=~done
    if active.any():
        moves=online(successors[active]).masked_fill(~mask[active],-torch.inf).argmax(1)
        bootstrap=-target(successors[active]).gather(1,moves[:,None]).squeeze(1)
        result[active]=bootstrap.clamp(-1,1) if clip else bootstrap
    return result


class Learner:
    def __init__(self,config,device):
        self.config=config
        self.device=device
        self.model=Network("ddqn",config.width,config.blocks,
                           global_context=getattr(config,"global_context",False)).to(device)
        self.target=deepcopy(self.model).requires_grad_(False)
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=config.lr)
        self.updates=0

    def update(self,batch):
        d=self.device
        x,nxt=[np.stack([np.frombuffer(getattr(s,key),np.int8).reshape(15,15) for s in batch])
               for key in ("board","next_board")]
        actions=torch.tensor([s.action for s in batch],device=d)
        rewards=torch.tensor([s.reward for s in batch],device=d,dtype=torch.float32)
        done=torch.tensor([s.done for s in batch],device=d)
        y=targets(self.model,self.target,planes(nxt,d),torch.as_tensor(nxt.reshape(-1,225)==0,device=d),rewards,done,
                  clip=getattr(self.config,"clip_target",False))
        loss=F.smooth_l1_loss(self.model(planes(x,d)).gather(1,actions[:,None]).squeeze(1),y)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.updates+=1
        if self.updates%self.config.target_every==0:
            self.target.load_state_dict(self.model.state_dict())
        return float(loss.detach())


def policy(model,state,legal,rng,epsilon=0):
    if epsilon and rng.random()<epsilon:
        return Decision(int(rng.choice(legal)))
    started=perf_counter()
    board=np.frombuffer(encode(state),np.int8).reshape(1,state.size,state.size)
    with torch.inference_mode():
        q=model(planes(board,next(model.parameters()).device))[0].cpu().numpy()
    values=q[list(legal)]
    action=int(rng.choice(np.asarray(legal)[values==values.max()]))
    return Decision(action,dict(q_values={a:float(q[a]) for a in legal},inference_seconds=perf_counter()-started))
