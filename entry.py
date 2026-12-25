"""Budgeted loops, small corridor bends and projected spurs."""
import json,sys
import numpy as np
import networkx as nx
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree,floyd_warshall

def build(c,bends=True):
    nodes=c['peaks'][:]
    n=len(nodes)
    x=np.array(c['people'])
    p=x[:,:2]
    w=x[:,2]/x[:,2].sum()
    pop=x[:,2].sum()/1e6
    compact=np.sort(w)[-500:].sum()
    # Heuristic budgets derived from population size and concentration.
    # They estimate unknown service requirements, not the actual rail statistics.
    small=np.clip((4.2-pop)/1.35,0,1)
    target=np.clip(.41+.055*pop+max(0,compact-.55)-.035*small*np.clip((.67-compact)/.12,0,1),.53,.742)
    cut=.025+(.24+.10*np.clip((.68-compact)/.14,0,1))*small+.092*np.clip((compact-.45)/.12,0,1)*(1-small)
    limit=1.38+.12*small
    d=cdist(nodes,nodes)
    m=minimum_spanning_tree(d).tocoo()
    g=nx.Graph([(int(i),int(j)) for i,j in zip(m.row,m.col)])
    def metrics():
        a=nx.to_numpy_array(g,nodelist=range(n))*d
        dist=floyd_warshall(a)
        stretch=dist/np.maximum(.01,d)
        return a,dist,stretch,stretch.sum()/(n*(n-1))
    while True:
        a,dist,stretch,mean=metrics()
        b=list(nx.bridges(g))
        if sum(d[i,j] for i,j in b)<=cut*a.sum()/2 and mean<limit:break
        benefit=np.zeros_like(d)
        for i,j in b:
            g.remove_edge(i,j)
            side=np.zeros(n,bool)
            side[list(nx.node_connected_component(g,i))]=True
            benefit+=d[i,j]*(side[:,None]!=side)
            g.add_edge(i,j)
        value=(benefit+.4*(dist-d))/np.maximum(.1,d)
        if sum(d[i,j] for i,j in b)<=cut*a.sum()/2:value=stretch
        value[a>0]=-1
        i,j=map(int,np.unravel_index(value.argmax(),d.shape))
        if i==j:break
        g.add_edge(i,j)
    for i,j in sorted(g.edges(),key=lambda e:-d[e]):
        g.remove_edge(i,j)
        a,_,_,mean=metrics()
        if mean>=limit or sum(d[u,v] for u,v in nx.bridges(g))>cut*a.sum()/2:
            g.add_edge(i,j)
    # Try cheaper substitutes for long edges, keeping both constraints.
    for sweep in range(3):
        for i,j in sorted(g.edges(),key=lambda e:-d[e]):
            g.remove_edge(i,j)
            a,dist,_,mean=metrics()
            if mean<limit and sum(d[u,v] for u,v in nx.bridges(g))<=cut*a.sum()/2:
                continue
            nearby=np.where((a==0)&(d<d[i,j]-.01)&(d>0)&(dist>1.22*d))
            candidates=sorted([(int(u),int(v)) for u,v in zip(*nearby) if u<v],
                              key=lambda e:d[e]+.5*min(d[i,e[0]]+d[j,e[1]],d[i,e[1]]+d[j,e[0]]))[:40]
            for u,v in sorted(candidates,key=lambda e:d[e]):
                path=dist[:,u,None]+d[u,v]+dist[v,None,:]
                improved=np.minimum(dist,np.minimum(path,path.T))
                if (improved/np.maximum(.01,d)).sum()>=limit*n*(n-1):continue
                g.add_edge(u,v)
                if sum(d[l,r] for l,r in nx.bridges(g))<=cut*(a.sum()/2+d[u,v]):break
                g.remove_edge(u,v)
            else:g.add_edge(i,j)
    links=[]
    def served(u,v):
        delta=v-u
        t=np.clip(((p-u)*delta).sum(1)/max(1e-9,delta@delta),0,1)
        return np.sum((p-u-t[:,None]*delta)**2,axis=1)<.999
    count=np.zeros(len(p),int)
    for i,j in g.edges():count+=served(np.array(nodes[i]),np.array(nodes[j]))
    # Replace straight sections with a shallow triangle when this adds riders.
    for i,j in sorted(g.edges(),key=lambda e:-d[e]):
        u,v=np.array(nodes[i]),np.array(nodes[j])
        count-=served(u,v)
        best=0
        mid=None
        normal=np.array([u[1]-v[1],v[0]-u[0]])/d[i,j]
        available=w*(count==0)
        straight=served(u,v)
        if bends:
            for t in (.25,.5,.75):
                for h in (-.085,-.045,.045,.085):
                    q=u+t*(v-u)+h*d[i,j]*normal
                    if abs(q).max()>30.4:continue
                    cover=served(u,q)|served(q,v)
                    extra=np.linalg.norm(q-u)+np.linalg.norm(v-q)-d[i,j]
                    gain=available[cover].sum()-available[straight].sum()-.002*extra
                    if gain>best:best,mid= gain,q
        if mid is None:
            links.append([i,j])
            count+=straight
        else:
            links.extend([[i,len(nodes)],[len(nodes),j]])
            nodes.append(mid.tolist())
            count+=served(u,mid)|served(mid,v)
    if bends:
        before=links
        links=[]
        for i,j in before:
            u,v=np.array(nodes[i]),np.array(nodes[j])
            length=np.linalg.norm(v-u)
            straight=served(u,v)
            count-=straight
            available=w*(count==0)
            best=0
            mid=None
            normal=np.array([u[1]-v[1],v[0]-u[0]])/length
            for h in (-.06,-.03,.03,.06):
                q=(u+v)*.5+h*length*normal
                if abs(q).max()>30.4:continue
                cover=served(u,q)|served(q,v)
                extra=length*(np.sqrt(1+4*h*h)-1)
                gain=available[cover].sum()-available[straight].sum()-.002*extra
                if gain>best:best,mid=gain,q
            if mid is None:
                links.append([i,j])
                count+=straight
            else:
                links.extend([[i,len(nodes)],[len(nodes),j]])
                nodes.append(mid.tolist())
                count+=served(u,mid)|served(mid,v)
    hit=count>0
    # Project high population cells onto the nearest point along each segment.
    for _ in range(700):
        if w[hit].sum()>=target:break
        choices=np.argsort(-w*(~hit))[:96]
        q=p[choices]
        u,v=np.array(nodes)[links].transpose(1,0,2)
        delta=v-u
        t=np.clip(((q[:,None]-u)*delta).sum(2)/np.maximum(1e-12,(delta**2).sum(1)),0,1)
        feet=u+t[:,:,None]*delta
        dist=np.linalg.norm(q[:,None]-feet,axis=2)
        nearest=dist.argmin(1)
        lengths=dist.min(1)
        ranking=w[choices]/np.maximum(.05,lengths-.95)
        best=None
        for k in np.argsort(-ranking)[:20]:
            e=int(nearest[k])
            start=feet[k,e]
            if lengths[k]<.999:continue
            end=q[k]-.998*(q[k]-start)/lengths[k]
            gain=served(start,end)&~hit
            value=w[gain].sum()/(lengths[k]-.98)
            if best is None or value>best[0]:best=value,e,start,end,gain
        if best is None:break
        _,e,start,end,gain=best
        hit|=gain
        i,j=links[e]
        if np.linalg.norm(start-nodes[i])<1e-8:a=i
        elif np.linalg.norm(start-nodes[j])<1e-8:a=j
        else:
            a=len(nodes)
            nodes.append(start.tolist())
            links[e]=[i,a]
            links.append([a,j])
        links.append([a,len(nodes)])
        nodes.append(end.tolist())
    return dict(nodes=nodes,links=links,peaks=list(range(n)))

if __name__=='__main__':
    with open(sys.argv[1]) as f:result=build(json.load(f))
    with open(sys.argv[2],'w') as f:json.dump(result,f)
