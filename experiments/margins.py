"""Margins of the lone-star and one-edge patterns, and the tightest hinges (theory/parity_lemma.md): python margins.py"""
import sys; sys.path.insert(0,'.')
import numpy as np
from forces import load,inner
from stack import normals
rng=np.random.default_rng(0)
def rays(N):
    i,j=np.triu_indices(len(N),1); R=np.cross(N[i],N[j]); R=np.vstack([R,-R]); l=np.linalg.norm(R,axis=1); R=R[l>1e-9]/l[l>1e-9,None]
    return R[(R@N.T).min(1)>-1e-9]
W=rng.normal(size=(4000,3)); W/=np.linalg.norm(W,axis=1)[:,None]
for r in (5,6,7):
    X,D,F,E,at,nb,ring,_=load(f'data/vertex_r{r}.npy'); N=normals(X,F); inn=np.nonzero(ring<r)[0]
    free={v:inner(N[at[v]])[1]>1e-9 for v in inn}
    # lone star: every unit w has n.w <= -c for some triangle. c = distance from 0 to the boundary of the hull-like support
    pc={}
    for v in inn:
        if not free[v]:
            A=N[at[v]]; w=W
            m=(w@A.T).min(1); b=w[np.argsort(-m)[:5]].copy(); best=m.max()
            for u in b:
                s=.05
                for _ in range(60):
                    t=u+s*rng.normal(size=(40,3)); t/=np.linalg.norm(t,axis=1)[:,None]; q=(t@A.T).min(1); k=q.argmax()
                    if q[k]>best: best=q[k]; u=t[k]
                    else: s*=.8
            pc[v]=-best
    R={v:rays(N[at[v]]) for v in inn if free[v]}
    ec={}
    for a,b in E:
        if a in R and b in R:
            e=X[b]-X[a]; p,q=R[a]@e,R[b]@e
            # on the cone w.e/|w| is smallest at a ray when it is positive there (cone inside an open half space)
            c=max(min(p.min(),-q.max()),min(-p.max(),q.min()))
            if c>1e-9: ec[(a,b)]=c
    print('rings',r,'lone stars',len(pc),'margin quartiles',np.percentile(list(pc.values()),[0,25,50,75,100]).round(4),'edges',len(ec),np.percentile(list(ec.values()),[0,25,50,75,100]).round(4))
    for k in (3,4,5):
        out=[]
        for v in np.nonzero(ring<=r-k)[0]:
            Q={v}
            for _ in range(k-1): Q|=set().union(*(nb[u] for u in Q))
            out.append(max([pc.get(u,0) for u in Q]+[c for (a,b),c in ec.items() if a in Q and b in Q]))
        if out: print('  ',k,'ring patches',len(out),'best margin: min, median',round(min(out),4),round(float(np.median(out)),4),'share >.05',np.mean(np.array(out)>.05).round(3),'>.01',np.mean(np.array(out)>.01).round(3))
    # smallest angle between non-adjacent-or-adjacent triangles of a star: how shut the tightest fold is
    g=[]
    for a,b in E:
        c=sorted(set(at[a])&set(at[b]))
        if len(c)==2: g.append(180-np.degrees(np.arccos(np.clip(N[c[0]]@N[c[1]],-1,1))))
    print('   tightest hinge openings (deg)',np.sort(g)[:4].round(2),'share under 10 deg',np.mean(np.array(g)<10).round(3))
