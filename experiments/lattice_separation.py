"""Disk wrapped on the periodic icosahedron-octahedron surface: can the sheets separate?

Tests, over all stacking orders, whether some first-order motion keeps every edge rigid and
pulls apart every pair of coincident triangles by >= tmin (motions bounded by 1). Infeasible
from ring 4 on. This is numerical, first-order, and local to this one configuration.

  python lattice_separation.py ring tmin time_limit"""
import itertools, sys, time
from collections import defaultdict
import numpy as np
from scipy import sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds
from tiling import Disk

phi=(1+5**.5)/2
def lattice(R):
    ico=np.array([p for s in(1,-1) for t in(phi,-phi) for p in((0,s,t),(s,t,0),(t,0,s))])/2.
    fs=[f for f in itertools.combinations(range(12),3) if all(abs(np.linalg.norm(ico[a]-ico[b])-1)<1e-9 for a,b in itertools.combinations(f,2))]
    assert len(fs)==20
    # 4 vertex-disjoint faces with tetrahedral normals
    def n(f): c=ico[list(f)].mean(0); return c/np.linalg.norm(c)
    for q in itertools.combinations(fs,4):
        if all(abs(n(a)@n(b)+1/3)<1e-9 for a,b in itertools.combinations(q,2)): break
    else: raise Exception
    assert len(set(sum(q,())))==12
    r_in=np.linalg.norm(ico[list(q[0])].mean(0)); h=np.sqrt(2/3)
    T=[(2*r_in+h)*n(f) for f in q]
    A=[np.zeros(3)]; 
    a=[T[i]-T[0] for i in(1,2,3)]
    pts=[];tris=[]
    K=8
    for ijk in itertools.product(range(-K,K+1),repeat=3):
        o=sum(k*x for k,x in zip(ijk,a))
        if np.linalg.norm(o)<R+3:
            for f in fs:
                if f not in q: tris.append(o+ico[list(f)])
            for f in q:  # octahedron side faces: ico face and opposite face
                c=ico[list(f)].mean(0); m=c+n(f)*h/2
                up=ico[list(f)]; dn=2*m-up
                O=np.vstack([up,dn])
                for g in itertools.combinations(range(6),3):
                    if set(g) in({0,1,2},{3,4,5}): continue
                    if all(abs(np.linalg.norm(O[x]-O[y])-1)<1e-9 for x,y in itertools.combinations(g,2)): tris.append(o+O[list(g)])
            o2=o+T[0]  # inverted ico
            for f in fs:
                if f not in q: tris.append(o2-ico[list(f)])
    P=np.concatenate(tris); key=np.round(P,5)+0.; u,inv=np.unique(key,axis=0,return_inverse=True); inv=inv.ravel()
    X=np.zeros((len(u),3)); X[inv]=P
    F=inv.reshape(-1,3)
    return X,F
def orient_link(X,F):
    link=defaultdict(dict)
    # orient by BFS over faces
    ef=defaultdict(list)
    for i,f in enumerate(F):
        for x,y in((0,1),(1,2),(2,0)): ef[frozenset((f[x],f[y]))].append(i)
    assert max(map(len,ef.values()))==2
    F=[tuple(f) for f in F]; done={0}; st=[0]
    while st:
        i=st.pop(); f=F[i]
        for x,y in((0,1),(1,2),(2,0)):
            for j in ef[frozenset((f[x],f[y]))]:
                if j in done: continue
                g=F[j]
                if (f[x],f[y]) in((g[0],g[1]),(g[1],g[2]),(g[2],g[0])): F[j]=(g[0],g[2],g[1])
                done.add(j); st.append(j)
    for i in done:
        f=F[i]
        for k in range(3): link[f[k]][f[(k+1)%3]]=f[(k+2)%3]
    return [F[i] for i in sorted(done)],link
def develop(r,X,link,v0):
    D=Disk(r); faces=D.faces; vr=D.ring
    # orient disk faces consistently
    F,dl=orient_link(None,faces)
    n=len(vr); im=-np.ones(n,int); im[0]=v0
    nb=next(iter(link[v0])); im[1]=nb
    # propagate over faces: directed edge a->b image known gives third vertex
    st=[(0,1),(1,0)]; seen=set()
    while st:
        a,b=st.pop()
        if (a,b) in seen: continue
        seen.add((a,b))
        c=dl[a].get(b)
        if c is None: continue
        ic=link[im[a]][im[b]]
        assert im[c] in(-1,ic); im[c]=ic
        for e in((b,c),(c,a),(c,b),(a,c),(b,a)): st.append(e)
    assert (im>=0).all()
    return F,im
def rig(DF,P):
    E=sorted({tuple(sorted((f[k],f[(k+1)%3]))) for f in DF for k in range(3)}); E=np.array(E)
    m=len(E); D=P[E[:,0]]-P[E[:,1]]; r=np.repeat(np.arange(m),3)
    A=sp.csr_matrix((np.r_[D.ravel(),-D.ravel()],(np.r_[r,r],np.r_[(3*E[:,:1]+np.arange(3)).ravel(),(3*E[:,1:]+np.arange(3)).ravel()])),shape=(m,3*len(P)))
    return E,A
r=int(sys.argv[1]); tmin=float(sys.argv[2]); T=float(sys.argv[3])
X,F=lattice(9); F,link=orient_link(X,F); v0=np.argmin(np.linalg.norm(X,axis=1))
DF,im=develop(r,X,link,v0); P=X[im]; n=len(P); E,A=rig(DF,P)
byimg=defaultdict(list)
for f in DF: byimg[tuple(sorted(im[list(f)]))].append(f)
par={}
def find(x):
    while par.setdefault(x,x)!=x: par[x]=par[par[x]]; x=par[x]
    return x
cons=[]
for key,l in byimg.items():
    for i in range(len(l)):
        for j in range(i):
            a={im[v]:v for v in l[i]}; b={im[v]:v for v in l[j]}; x,y,z=l[i]; m=np.cross(P[y]-P[x],P[z]-P[x])
            ks=[tuple(sorted((a[q],b[q]))) for q in key]
            cons+=[(lo,hi,m) for lo,hi in ks]
            for k in ks[1:]: par[find(k)]=find(ks[0])
comp=sorted({find((lo,hi)) for lo,hi,_ in cons}); ci={c:i for i,c in enumerate(comp)}; nb=len(comp); N=3*n+nb; big=4.
R=[];C=[];V=[];ub=[];k=0
for lo,hi,m in cons:
    z=3*n+ci[find((lo,hi))]
    for s in (1,-1):
        R+=[k]*7; C+=[3*hi,3*hi+1,3*hi+2,3*lo,3*lo+1,3*lo+2,z]; V+=list(-s*m)+list(s*m)+[s*big]; ub.append((big if s>0 else 0)-tmin); k+=1
G=sp.csr_matrix((V,(R,C)),shape=(k,N)); Aeq=sp.hstack([A,sp.csr_matrix((A.shape[0],nb))]).tocsr()
print('r',r,'faces pairs constraints',len(cons),'sign components',nb,flush=True); t=time.time()
s=milp(np.zeros(N),integrality=np.r_[np.zeros(3*n),np.ones(nb)],bounds=Bounds(np.r_[-np.ones(3*n),np.zeros(nb)],np.ones(N)),constraints=[LinearConstraint(G,-np.inf,ub),LinearConstraint(Aeq,0,0)],options=dict(time_limit=T))
print('r',r,'first-order separation >=',tmin,':',s.message[:90],'time %.0f'%(time.time()-t),flush=True)
