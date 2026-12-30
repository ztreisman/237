# Parity lemma (theory/parity_lemma.md): python parity.py Q max|sum|maxgraph|sumgraph TRIES
# star of q unit triangles: link = closed chain of q steps of 60deg on sphere; t=z.
# minimise max|n_i.t| and sum|n_i.t|; also the graph case (n_i.t>=0, one turn)
import numpy as np, sys
from scipy.optimize import minimize
rng=np.random.default_rng(0)
def nz(x):
    n=np.cross(x,np.roll(x,-1,0)); return n[:,2]/np.sin(np.pi/3)
def con(y,q):
    x=y[:3*q].reshape(q,3); return np.r_[(x*x).sum(1)-1,(x*np.roll(x,-1,0)).sum(1)-.5]
def run(q,mode,N):
    best=9;bx=None
    for _ in range(N):
        x=rng.normal(size=(q,3)); x/=np.linalg.norm(x,axis=1)[:,None]
        if 'graph' in mode:
            a=np.sort(rng.uniform(0,2*np.pi,q)); x=np.c_[np.cos(a),np.sin(a),rng.normal(size=q)*1.5]; x/=np.linalg.norm(x,axis=1)[:,None]
        k=1 if 'max' in mode else q
        y0=np.r_[x.ravel(),np.ones(k)]
        cs=[dict(type='eq',fun=con,args=(q,))]
        cs.append(dict(type='ineq',fun=lambda y:y[3*q:]-nz(y[:3*q].reshape(q,3))))
        if 'graph' in mode: cs.append(dict(type='ineq',fun=lambda y:nz(y[:3*q].reshape(q,3))))
        else: cs.append(dict(type='ineq',fun=lambda y:y[3*q:]+nz(y[:3*q].reshape(q,3))))
        r=minimize(lambda y:y[3*q:].sum(),y0,constraints=cs,method='SLSQP',options=dict(maxiter=300,ftol=1e-10))
        X=r.x[:3*q].reshape(q,3)
        if abs(con(r.x,q)).max()>1e-7: continue
        if 'graph' in mode:
            if nz(X).min()<-1e-7: continue
            a=np.arctan2(X[:,1],X[:,0]); d=(np.roll(a,-1)-a)%(2*np.pi)
            if abs(d.sum()-2*np.pi)>1e-3: continue
        v=abs(nz(X)); v=v.max() if 'max' in mode else v.sum()
        if v<best: best=v;bx=X
    return best,bx
q,mode,N=int(sys.argv[1]),sys.argv[2],int(sys.argv[3])
b,x=run(q,mode,N); print(q,mode,round(b,5), None if x is None else np.round(nz(x),4), flush=True)
