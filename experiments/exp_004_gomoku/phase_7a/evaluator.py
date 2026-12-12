"""Frozen DDQN-backed evaluations for the existing batched PUCT engine."""
from time import perf_counter

import numpy as np
import torch

from ..learning.neural import planes
from ..phase_5.batched import BatchInference


VARIANTS=("AZ-PV","DDQN-P","DDQN-PV","DDQN-P0","DDQN-PVQ")


def ddqn_outputs(q, candidates, legal, temperature, *, seed_q=False):
    values=np.asarray(q,dtype=np.float64)
    if not np.isfinite(temperature) or temperature<=0 or not np.all(np.isfinite(values[list(legal)])):
        raise ValueError("DDQN evaluation requires finite legal Q and positive temperature")
    selected=values[list(candidates)]
    exps=np.exp((selected-selected.max())/temperature)
    p=exps/exps.sum()
    v=float(np.clip(values[list(legal)].max(),-1,1))
    return (p,v,np.clip(selected,-1,1)) if seed_q else (p,v)


class DDQNInference(BatchInference):
    def __init__(self, model, variant="DDQN-PV", temperature=.2, value_model=None):
        super().__init__(model)
        if variant not in VARIANTS[1:] or (variant=="DDQN-P")!=(value_model is not None):
            raise ValueError("Invalid DDQN evaluator")
        self.variant,self.temperature,self.value_model=variant,temperature,value_model

    @torch.inference_mode()
    def raw(self, states):
        start=perf_counter()
        packed=np.asarray([s.cells for s in states],dtype=np.int8)
        packed*=np.asarray([s.player for s in states],dtype=np.int8)[:,None]
        packed=packed.reshape(len(states),states[0].size,states[0].size)
        encoded=perf_counter()
        x=planes(packed,self.device)
        if self.device.type=="cuda":
            torch.cuda.synchronize(self.device)
        transferred=perf_counter()
        q=self.model(x)
        v=self.value_model(x)[1] if self.value_model is not None else None
        if self.device.type=="cuda":
            torch.cuda.synchronize(self.device)
        computed=perf_counter()
        result=(q.cpu().numpy(),v.cpu().numpy() if v is not None else None)
        stats=self.stats
        stats.calls+=1
        stats.evaluations+=len(states)
        stats.histogram[len(states)]=stats.histogram.get(len(states),0)+1
        stats.encode+=encoded-start
        stats.forward+=computed-transferred
        stats.transfer+=transferred-encoded+perf_counter()-computed
        return result

    def __call__(self, requests):
        q,az=self.raw([s for s,_ in requests])
        started=perf_counter()
        rows=[]
        for i,(state,candidates) in enumerate(requests):
            result=ddqn_outputs(q[i],candidates,state.legal_actions(),self.temperature,seed_q=self.variant=="DDQN-PVQ")
            if self.variant=="DDQN-P":
                result=(result[0],float(az[i]))
            elif self.variant=="DDQN-P0":
                result=(result[0],0.)
            rows.append(result)
        self.stats.encode+=perf_counter()-started
        return rows
