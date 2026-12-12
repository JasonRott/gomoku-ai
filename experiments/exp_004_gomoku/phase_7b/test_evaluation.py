import numpy as np

from ..core.symmetry import mappings
from .cases import ARCHIVE, audit_case, key, openings
from .experiment import raw_pick, read
from .matches import choose, specs, strata
from .report import cluster_scores, interval


def test_legal_raw_pick_masks_highest_illegal_q_and_seeds_ties():
    q=np.array([8.,1.,1.,-3.])
    first=raw_pick(q,(1,2,3),np.random.default_rng(25))
    assert first in (1,2)
    assert raw_pick(q,(1,2,3),np.random.default_rng(25))==first


def test_d4_key_and_holdout_openings_are_disjoint():
    prefix=[112,96,129,97,45,39,15,22]
    assert len({key([p[a] for a in prefix]) for p in mappings(15)})==1
    cfg=openings({})
    holdout=strata(cfg,20)
    assert len(holdout)==20 and len({key(cfg[n]["moves"]) for n in cfg})==22
    assert {cfg[n]["family"] for n in holdout}=={"Empty","Concentrated","Distributed","Middle"}
    assert all(not n.startswith("screen") for n in holdout)
    assert all(a[:-1]==b[:-1] and a[-1] is False and b[-1] is True
               for a,b in zip(specs("x","y",holdout)[::2],specs("x","y",holdout)[1::2],strict=True))


def test_only_proved_roots_get_exact_values():
    cases=read(ARCHIVE/"cases.json")["cases"]
    for goal in ("immediate_win","immediate_defense","forced_win","necessary_defense"):
        r=next(c for c in cases.values() if c["goal"]==goal)
        val=audit_case(r["moves"],goal,r["horizon"],r["correct"])
        assert val==(1 if goal in ("immediate_win","forced_win") else None)


def test_cluster_resampling_merges_duplicate_trajectories_across_openings():
    a=dict(opening="o1",seed=1,trajectory="same",score=1)
    b=dict(opening="o2",seed=2,trajectory="same",score=-1)
    c=dict(opening="o3",seed=3,trajectory="other",score=1)
    assert sorted(cluster_scores([a,b,c]))==[.5,1.]
    assert interval([.5])==(None,None)


def test_selection_keeps_independent_role_nominees_and_latest():
    points=[dict(name=k,alias=k,transitions=n) for n,k in enumerate(("initial","a","b","latest"))]
    games=[dict(subject=f"{m}:{p}",score=int((m,p) in (("raw","a"),("p0","b"))))
           for m in ("raw","p0") for p in ("a","b","latest")]
    selected=choose(points,games,[])
    assert selected["cohort"]==["a","b","latest"]
