
"""Simulation minimale de la regle de Tero (Physarum) : le residu accelere-t-il la reactivation ?
Grille 10x10, source en (0,0). A chaque pas, un flux suit le chemin de conductance maximale
(produit des D sur le chemin) vers la ressource. D monte vers 1 sur le chemin (D += eta*(1-D)),
decroit vers un plancher residuel (D += eta*(floor - D)) ailleurs. On compare la reactivation
apres disparition : (a) avec residu (plancher 0.15), (b) sans memoire (effacement, plancher 0)."""
import math, random
random.seed(0)
N=10
def nbrs(n):
    out=[]
    for dr,dc in ((1,0),(-1,0),(0,1),(0,-1)):
        r,c=divmod(n,N); rr,cc=r+dr,c+dc
        if 0<=rr<N and 0<=cc<N: out.append(rr*N+cc)
    return out
NB=[nbrs(i) for i in range(N*N)]
D=[[0.05]*4 for _ in range(N*N)]
def idx(n,m): return NB[n].index(m)
def best_path(src,dst):
    # Dijkstra sur -log(D)
    dist=[1e9]*(N*N); prev=[-1]*(N*N); dist[src]=0; done=[False]*(N*N)
    for _ in range(N*N):
        u=min((i for i in range(N*N) if not done[i]), key=lambda i:dist[i], default=None)
        if u is None or dist[u]==1e9: break
        done[u]=True
        if u==dst: break
        for k,m in enumerate(NB[u]):
            w=-math.log(max(D[u][k],1e-9)); nd=dist[u]+w
            if nd<dist[m]: dist[m]=nd; prev[m]=u
    p=[]; u=dst
    while u!=-1 and u!=src: p.append(u); u=prev[u]
    return [src]+p[::-1] if prev[dst]!=-1 or dst==src else None
def step(dst, eta=0.08, floor=0.15):
    p=best_path(0,dst)
    on=set(zip(p[:-1],p[1:]))
    for u in range(N*N):
        for k,m in enumerate(NB[u]):
            if (u,m) in on: D[u][k]+=eta*(1.0-D[u][k])
            else: D[u][k]+=eta*(floor-D[u][k])
def run(floor, eta=0.08, phase=60, gap=60):
    global D
    D=[[0.05]*4 for _ in range(N*N)]
    target=44  # (4,4)
    for _ in range(phase): step(target, eta, floor)
    # ressource disparait : plus de flux -> decroissance
    for _ in range(gap):
        for u in range(N*N):
            for k in range(4): D[u][k]+=eta*(floor-D[u][k])
    # ressource revient : combien de pas pour que le chemin redevienne conducteur (moyenne de D sur chemin >= 0.8)
    for t in range(1,200):
        step(target, eta, floor)
        p=best_path(0,target)
        m=sum(D[a][idx(a,b)] for a,b in zip(p[:-1],p[1:]))/max(1,len(p)-1)
        if m>=0.8: return t
    return None
for floor in (0.0, 0.15, 0.3):
    ts=[run(floor) for _ in range(5)]
    print(f"plancher residuel {floor:.2f} : reactivation apres 60 pas d'absence = {sum(t for t in ts if t)/len(ts):.1f} pas (essais {ts})")
