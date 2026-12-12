"""Frozen Neural AB-P/PV adapters over the existing iterative-deepening search."""
from time import perf_counter

from ..phase_2.search import WIN, alpha_beta
from ..phase_4.candidates import radius_masks
from ..phase_5.batched import enhanced_candidates, root_geometry


TACTICAL_AB = "AB-Tactical"
AB_P = "Neural AB-P"
AB_PV = "Neural AB-PV"


def decide(name, state, config, rng, inference=None):
    if name not in (TACTICAL_AB,AB_P,AB_PV) or name!=TACTICAL_AB and inference is None:
        raise ValueError("Invalid neural alpha-beta configuration")
    masks=radius_masks(state.size)
    cache={}
    seconds=0.

    def tactical(board):
        return enhanced_candidates(board,root_geometry(board.snapshot(),masks))

    def evaluate(s):
        nonlocal seconds
        if s not in cache:
            started=perf_counter()
            legal=s.legal_actions()
            (probs,value),=inference([(s,legal)])
            cache[s]=(dict(zip(legal,map(float,probs),strict=True)),value)
            seconds+=perf_counter()-started
        return cache[s]

    def order(s,moves):
        priors,_=evaluate(s)
        return sorted(moves,key=lambda a:-priors[a])

    def neural_leaf(s):
        _,value=evaluate(s)
        return round((WIN-1)*max(-1,min(1,float(value))))

    result=alpha_beta(state,state.legal_actions(),config,rng,
                      ordering=None if name==TACTICAL_AB else order,
                      evaluator=neural_leaf if name==AB_PV else None,tactics=tactical)
    result.diagnostics.update(inference_calls=len(cache),inference_seconds=seconds)
    return result
