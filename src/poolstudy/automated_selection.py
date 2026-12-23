"""Single-slide comparisons. Inputs are field measurements and frozen scores."""
import numpy as np
from .sampling import sample_random,sample_maximin,serpentine_order,exact_circular_systematic

def assess(coords, values, scores, reference, reference_scores, budget=32,
           threshold=.5, repeats=200, controls=20, seed=42):
    xy,y,q,r,t=map(lambda a:np.asarray(a,float),
                   (coords,values,scores,reference,reference_scores))
    if xy.shape!=(y.size,2) or y.ndim!=1 or q.shape!=y.shape or r.ndim!=1 or t.shape!=r.shape:
        raise ValueError("Incompatible field arrays")
    if not all(isinstance(k,(int,np.integer)) and k>0 for k in (budget,repeats,controls)):
        raise ValueError("Counts must be positive integers")
    if not np.isfinite(xy).all() or not 0<=threshold<=1 or not all(((v>=0)&(v<=1)).all() for v in (q,t)):
        raise ValueError("Invalid coordinates or scores")
    if np.isinf(y).any() or np.isinf(r).any():
        raise ValueError("Infinite measurements")
    pos=np.flatnonzero(q>=threshold)
    rp=r[(t>=threshold)&np.isfinite(r)]
    if len(pos)<2*budget or len(rp)<8*budget:
        raise ValueError("Insufficient candidate or reference support")
    rng=np.random.default_rng(seed)
    targets=np.array([np.nanmedian(r),np.median(rp)])
    def errors(idx,systematic=False):
        pts=xy[idx]
        samplers=[[sample_random(len(idx),budget,rng) for _ in range(repeats)],
                  [sample_maximin(pts,budget,rng) for _ in range(repeats)]]
        if systematic:
            order=serpentine_order(*pts.T,patch_id=idx)
            sel,err=exact_circular_systematic(order,budget)
            if err: raise ArithmeticError("Unequal inclusion")
            samplers.append(sel)
        rows=[]
        for draw in samplers:
            med=np.nanmedian(y[idx][np.asarray(draw)],axis=1)
            if not np.isfinite(med).all(): raise ValueError("Draw without valid nuclei")
            rows.append(np.abs(med[:,None]-targets).mean(axis=0))
        return np.array(rows)
    full=errors(np.arange(len(y)),True)
    sub=errors(pos,True)
    c=float(np.mean([np.diff(errors(rng.choice(len(y),len(pos),replace=False))[:,0])[0] for _ in range(controls)]))
    base=full[1,0]-full[0,0]
    broad,matched=sub[1]-sub[0]
    return dict(n_candidates=len(pos),n_reference=len(rp),
                max_R0=float(broad),max_Rplus=float(matched),
                sys_Rplus=float(sub[2,1]-sub[0,1]),sys_minus_max_Rplus=float(sub[2,1]-sub[1,1]),
                capacity=float(c-base),selection=float(broad-c),
                reference_shift=float(matched-broad),net=float(matched-base),
                sys_net=float(sub[2,1]-sub[0,1]-full[2,0]+full[0,0]))

def example():
    rng=np.random.default_rng(131)
    q=rng.random(150);t=rng.random(360)
    return assess(rng.random((150,2)),.6+.2*q+rng.normal(0,.05,len(q)),q,
                  .6+.2*t+rng.normal(0,.05,len(t)),t,budget=8,repeats=10,controls=3)

