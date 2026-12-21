"""Readout-only equivalence. Match native identities before numerical comparisons."""
import csv
import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from balance import require

BLOCK=1024
TOL=256*np.finfo(np.float64).eps
AMB=128
DOMAIN=256

def save(name,data):
    Path(name).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")

def write(name,rows):
    with open(name,"w",newline="") as f:
        if rows:
            writer=csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

def plane(path,dtype,n,m):
    require(path.stat().st_size==n*m*np.dtype(dtype).itemsize,path)
    return np.memmap(path,dtype=dtype,mode="r",shape=(n,m))

def stream(folder,name,sep="\t"):
    with (folder/name).open() as f:
        yield from csv.DictReader(f,delimiter=sep)

def flags(t,measure):
    n=t.size
    width=len(t.groups)
    data=np.fromfile(t.path/"flags.u16",dtype="<u2")
    require(len(data)==n*width,t.path)
    rows=iter(stream(t.path,"layout.tsv"))
    order=None
    out=np.empty((width,n),dtype="<u2")
    for a in range(0,n,BLOCK):
        b=min(a+BLOCK,n)
        ids=[]
        for _ in range(width):
            r=next(rows)
            require(int(r["row"])==a,t.path)
            ids.append(r["group"])
        if order is None:
            order=ids
        require(order==ids and set(ids)==set(t.groups),t.path)
        out[:,a:b]=data[a*width:b*width].reshape(width,b-a)
    require(next(rows,None) is None,t.path)
    if measure:
        metrics=iter(stream(t.path,"performance.tsv"," "))
        summary={g:dict(seconds=0.,shortcuts=0,exhaustive=0,first_guard=-1,cause=0,limit=1e-6,clean=0,extended=0) for g in order}
        for a in range(0,n,BLOCK):
            for i,g in enumerate(order):
                row=next(metrics)
                item=summary[g]
                limit=float(row["limit"])
                require(row["group"]==g and np.isfinite(limit) and limit>=1e-6,g)
                item.update(limit=limit,clean=int(row["clean"]))
                if a<(11264 if t.nw==8 else 4096) or item["clean"]<512:
                    require(limit==1e-6,g)
                if item["first_guard"]<0:
                    where=np.flatnonzero(out[i,a:a+BLOCK] & (AMB|DOMAIN))
                    if where.size:
                        j=a+int(where[0])
                        item.update(first_guard=j,cause=int(out[i,j]))
                require(int(row["first_guard"])==item["first_guard"] and int(row["cause"])==item["cause"],
                        ("guard trace",t.path,g,a))
                if a<4096 or 0<=item["first_guard"]<=a:
                    require(int(row["shortcuts"])==0,("unguarded",t.path,g,a))
                item["seconds"]+=float(row["seconds"])
                for k in ("shortcuts","exhaustive","extended"):
                    item[k]+=int(row[k])
        require(next(metrics,None) is None,t.path)
    for i,g in enumerate(order):
        yield g,out[i],summary[g] if measure else None

def hist(f):
    return {str(int(k)):int(v) for k,v in zip(*np.unique(f,return_counts=True))}

def ambiguity_counts(ref,f):
    old=(ref&AMB)!=0
    new=(f&AMB)!=0
    return dict(reference_ambiguous=int(old.sum()),missed=int((old&~new).sum()),
                extra=int((new&~old).sum()),changed=int((ref!=f).sum()))

def difference(a,u,b,v):
    valid=(u==1)&(v==1)
    require(np.all(u<=1) and np.all(v<=1) and np.isfinite(a[u==1]).all()
            and np.isfinite(b[v==1]).all(),"Bad sample mask or nonfinite admitted x")
    dx=np.abs(a[valid]-b[valid])
    outside=dx>TOL*(1+np.abs(a[valid]))
    return dict(common=int(valid.sum()),gained=int((v>u).sum()),lost=int((v<u).sum()),
                changed=int((dx>0).sum()),outside=int(outside.sum()),max_dx=float(dx.max(initial=0.)))
