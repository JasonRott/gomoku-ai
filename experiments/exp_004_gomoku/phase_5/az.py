"""Policy/value inference and the AlphaZero-style learner."""
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ..core.policy import Decision
from ..learning.neural import AZ_CONTEXT, Network,planes
from ..learning.storage import encode
from ..phase_4.mcts import search


@torch.inference_mode()
def predict(model,state,legal):
    if getattr(model, "architecture", None) == AZ_CONTEXT:
        from .batched import BatchInference
        return BatchInference(model)([(state, legal)])[0]
    x=np.frombuffer(encode(state),np.int8).reshape(1,state.size,state.size)
    logits, value=model(planes(x,next(model.parameters()).device))
    probs=logits[0,list(legal)].softmax(0).cpu().numpy()
    return probs,float(value[0])


def policy(model,state,legal,rng):
    t=perf_counter()
    priors,value=predict(model,state,legal)
    action=int(rng.choice(np.asarray(legal)[priors==priors.max()]))
    return Decision(action,dict(evaluation=value,probabilities=dict(zip(legal,map(float,priors))),
                                inference_seconds=perf_counter()-t))


def puct(model,state,rng,**options):
    if getattr(model, "architecture", None) == AZ_CONTEXT:
        from .batched import BatchInference, drive, puct_requests
        return drive(puct_requests(state,rng,**options), BatchInference(model))
    if options.get("enhanced"):
        raise ValueError("Enhanced PUCT requires an az_global_context_v1 checkpoint")
    return search(state,rng,evaluator=lambda s,legal:predict(model,s,legal),**options)


def policy_loss(logits,legal,pi):
    # Avoid 0 * -inf on illegal actions.
    logs=logits.masked_fill(~legal,-torch.inf).log_softmax(1).masked_fill(~legal,0.)
    return -(pi*logs).sum(1).mean()


class Learner:
    def __init__(self,config,device):
        self.config=config
        self.device=device
        self.model=Network("az",config.width,config.blocks).to(device)
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=config.lr)
        self.updates=0

    def update(self,batch):
        d=self.device
        x=np.stack([np.frombuffer(s.board,np.int8).reshape(15,15) for s in batch])
        pi=torch.as_tensor(np.stack([np.frombuffer(s.policy,np.float32) for s in batch]),device=d)
        z=torch.tensor([s.outcome for s in batch],dtype=torch.float32,device=d)
        logits,value=self.model(planes(x,d))
        ce=policy_loss(logits,torch.as_tensor(x.reshape(-1,225)==0,device=d),pi)
        l2=sum(p.square().sum() for p in self.model.parameters())
        loss=ce+F.mse_loss(value,z)+self.config.l2*l2
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.updates+=1
        return float(loss.detach())
