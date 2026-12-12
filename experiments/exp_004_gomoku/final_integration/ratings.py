"""Anchored Bradley–Terry fits and uncertainty by whole opening clusters."""

from collections import Counter, defaultdict
from math import log

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

SCALE = 400 / log(10)
RIDGE = 1 / 16


def connected(rows, anchor):
    links = defaultdict(set)
    for r in rows:
        links[r["black"]].add(r["white"])
        links[r["white"]].add(r["black"])
    seen = {anchor}
    queue = [anchor]
    while queue:
        rivals = links[queue.pop()] - seen
        seen.update(rivals)
        queue.extend(rivals)
    return seen == set(links)


def deduplicate(rows):
    unique = {}
    trajectories = {}
    opening_groups = {}

    def root(k):
        while opening_groups[k] != k:
            k = opening_groups[k]
        return k

    for r in rows:
        opening = (r["opening"], int(r["seed"]))
        opening_groups.setdefault(opening, opening)
        identity = r["black"], r["white"], r["trajectory"]
        unique.setdefault(identity,r)
        original = trajectories.setdefault(r["trajectory"],opening)
        opening_groups[root(opening)] = root(original)
    return [(r, root((r["opening"], int(r["seed"])))) for r in unique.values()]


def design(rows, anchor):
    if not rows or not connected(rows, anchor):
        raise ValueError("A rating cohort requires a connected comparison graph containing its anchor")
    players = sorted({r[k] for r in rows for k in ("black", "white")} - {anchor})
    index = {p:i for i,p in enumerate(players)}
    x = np.zeros((len(rows), len(players) + 1))
    x[:, -1] = 1  # Add the black-seat intercept to every comparison.
    for i, r in enumerate(rows):
        if r["black"] != anchor:
            x[i,index[r["black"]]] += 1
        if r["white"] != anchor:
            x[i,index[r["white"]]] -= 1
    y = np.asarray([(1 + int(r["winner"])) / 2 for r in rows])
    return players, x, y


def solve(x, y, ridge, weights=None):
    if weights is None:
        weights = np.ones(len(y))

    def loss(beta):
        z = x @ beta
        return (weights @ (np.logaddexp(0, z) - y*z) + .5*ridge*(beta @ beta),
                x.T @ (weights * (expit(z) - y)) + ridge*beta)

    result = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                      options={"ftol": 1e-10, "maxiter": 300})
    if not result.success:
        raise ValueError(f"Bradley–Terry estimation failed: {result.message}")
    return result.x


def fit(rows, anchor):
    rows = [r for r,_ in deduplicate(rows)]
    players, x, y = design(rows, anchor)
    beta = solve(x, y, RIDGE)
    return {anchor:1000., **{name:1000+beta[i]*SCALE for i,name in enumerate(players)}}


def leaderboard(rows, anchor, *, replications=600, seed=851119):
    clean, clusters = map(list, zip(*deduplicate(rows), strict=True))
    players, x, y = design(clean, anchor)
    b = solve(x,y,RIDGE)
    b_low = solve(x,y,RIDGE/4)
    b_high = solve(x,y,RIDGE*4)
    ids = {name:idx for idx,name in enumerate(sorted(set(clusters)))}
    membership = np.asarray([ids[k] for k in clusters])
    rng = np.random.default_rng(seed)
    samples = []
    if len(ids) >= 2:
        for _ in range(replications):
            weights = np.bincount(rng.integers(len(ids),size=len(ids)),minlength=len(ids))[membership]
            included = [r for r,w in zip(clean,weights,strict=True) if w]
            if not connected(included,anchor) or {r[k] for r in included for k in ("black","white")} != set(players+[anchor]):
                continue
            samples.append(solve(x,y,RIDGE,weights))
    ratings = np.r_[1000+SCALE*b[:-1],1000.]
    order = sorted(range(len(ratings)),key=lambda i:-ratings[i])
    if len(samples) >= 30:
        ratings_boot = np.c_[1000+SCALE*np.asarray(samples)[:,:-1],np.full(len(samples),1000.)]
        ranks_boot = 1+(ratings_boot[:,:,None] < ratings_boot[:,None,:]).sum(axis=2)
    else:
        ratings_boot = ranks_boot = None
    for rank,i in enumerate(order,1):
        player = (players+[anchor])[i]
        raw = [r for r in rows if player in (r["black"],r["white"])]
        subset = [r for r in clean if player in (r["black"],r["white"])]
        wdl = Counter(int(r["winner"]) * (1 if r["black"] == player else -1) for r in subset)
        lo = hi = rank_lo = rank_hi = above = None
        nearest = order[rank] if rank < len(order) else None
        separated = bool(subset and (wdl[1] == len(subset) or wdl[-1] == len(subset)))
        if ratings_boot is not None:
            lo,hi = np.quantile(ratings_boot[:,i],[.025,.975])
            rank_lo,rank_hi = np.quantile(ranks_boot[:,i],[.025,.975],method="nearest")
            if nearest is not None:
                distance = ratings_boot[:,i] - ratings_boot[:,nearest]
                above = float((distance>0).mean() + .5*(distance==0).mean())
        degenerate = lo is not None and np.isclose(lo,hi) and player != anchor
        uncertainty = ("insufficient cluster resamples" if lo is None else "bootstrap degenerate" if degenerate
                       else "regularized separation" if separated else "order unresolved" if above is not None and above < .95
                       else "descriptive bootstrap")
        yield dict(order=rank, strategy=player, elo=ratings[i], lo=lo, hi=hi, rank_lo=rank_lo, rank_hi=rank_hi,
                   above_next=above, uncertainty=uncertainty, regularization=RIDGE,
                   elo_weaker_ridge=1000+SCALE*b_low[i] if player!=anchor else 1000.,
                   elo_stronger_ridge=1000+SCALE*b_high[i] if player!=anchor else 1000.,
                   w=wdl[1], d=wdl[0], l=wdl[-1], raw_games=len(raw), deduplicated=len(subset),
                   unique_games=len({r["trajectory"] for r in subset}), opening_coverage=len({r["opening"] for r in subset}),
                   effective_opening_clusters=len({cluster for r,cluster in zip(clean,clusters,strict=True)
                                                   if player in (r["black"],r["white"])}),
                   cohort_clusters=len(ids), bootstrap_requested=replications, bootstrap_accepted=len(samples),
                   black_elo=float(b[-1]*SCALE))
