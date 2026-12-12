"""One-step Double DQN with evidence-gated visit distillation."""
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from ..learning.neural import planes
from ..learning.storage import Transition, augment, permutation
from ..phase_3.ddqn import targets
from ..phase_4c.filtering import FORCED_LOSS, MUST_BLOCK, WIN_NOW


@dataclass(frozen=True)
class Sample:
    transition: Transition
    candidates: bytes = b""
    weights: tuple = ()


def label(diag, legal, planning):
    """Only current P0 search or independently exact root actions can teach the policy."""
    reason=diag.get("root_tactic")
    if reason in (WIN_NOW,MUST_BLOCK):
        moves=diag["candidates"]
        return bytes(legal),tuple((a,1/len(moves)) for a in moves),reason
    if reason==FORCED_LOSS:
        return b"",(),reason
    if planning and diag.get("nonzero_returns",0):
        count=diag["simulations"]
        visits=diag["visits"]
        if count<=0 or sum(visits.values())!=count:
            raise ValueError("Incomplete search target")
        return bytes(diag["candidates"]),tuple((a,n/count) for a,n in visits.items() if n),"search_evidence"
    return b"",(),"no_evidence" if planning else "external_td"


def transform(sample,sym):
    transition=augment(sample.transition,sym)
    mapping,_=permutation(15,sym)
    return Sample(transition,bytes(mapping[a] for a in sample.candidates),
                  tuple((mapping[a],p) for a,p in sample.weights))


def policy_loss(q,mask,pi,valid):
    # Give invalid rows a benign normalizer, then exclude them from the reduction.
    active=mask | ~valid[:,None]
    logp=(q/.2).masked_fill(~active,-torch.inf).log_softmax(1).masked_fill(~active,0.)
    return (-(pi*logp).sum(1)*valid).sum()/valid.sum().clamp_min(1)


def update_credit(old,new,warmup,remainder):
    eligible=max(0,new-warmup)-max(0,old-warmup)
    return divmod(eligible+remainder,4)


class Learner:
    def __init__(self, model, config):
        self.model=model
        self.device=next(model.parameters()).device
        self.target=deepcopy(model).eval().requires_grad_(False)
        self.optimizer=torch.optim.Adam(model.parameters(),lr=config.lr)
        self.updates=0
        self.target_every=config.target_every

    def update(self,batch):
        transitions=[s.transition for s in batch]
        x,nxt=[np.stack([np.frombuffer(getattr(t,key),np.int8).reshape(15,15) for t in transitions])
               for key in ("board","next_board")]
        mask=np.zeros((len(batch),225),bool)
        pi=np.zeros(mask.shape,np.float32)
        for i,sample in enumerate(batch):
            mask[i,list(sample.candidates)]=True
            for a,p in sample.weights:
                pi[i,a]=p
        d=self.device
        legal=torch.as_tensor(nxt.reshape(-1,225)==0,device=d)
        actions=torch.as_tensor([t.action for t in transitions],device=d)
        rewards=torch.as_tensor([t.reward for t in transitions],dtype=torch.float32,device=d)
        done=torch.as_tensor([t.done for t in transitions],device=d)
        active=torch.as_tensor(mask,device=d)
        valid=active.any(1)
        y=targets(self.model,self.target,planes(nxt,d),legal,rewards,done,clip=True)
        q=self.model(planes(x,d))
        td=F.smooth_l1_loss(q.gather(1,actions[:,None]).squeeze(1),y)
        policy=policy_loss(q,active,torch.as_tensor(pi,device=d),valid)
        loss=td+.1*policy
        if not torch.isfinite(loss) or not torch.isfinite(q).all():
            raise FloatingPointError("Nonfinite training loss or Q")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Infinite clipping threshold measures the norm without clipping finite gradients.
        norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),float("inf"),error_if_nonfinite=True)
        self.optimizer.step()
        self.updates+=1
        if self.updates%self.target_every==0:
            self.target.load_state_dict(self.model.state_dict())
        return (float(td.detach()),float(policy.detach()),float(valid.float().mean()),
                float(norm),float(q.detach().min()),float(q.detach().max()))
