"""Elapsed cost estimates only. Flag data and science outcomes never set the guard."""
import csv
import math
from collections import defaultdict

def require(test, why):
    if not test:
        raise ValueError(str(why))

def estimates(file, sizes):
    observed=defaultdict(dict)
    with file.open() as f:
        for r in csv.DictReader(f):
            if r["arm"] not in ("strict_opt","full_opt"):
                continue
            key=(int(r["nw"]),r["group"])
            k=(r["arm"],r["half"])
            t=float(r["seconds"])
            require(math.isfinite(t) and t>0 and k not in observed[key],key)
            observed[key][k]=t
    costs={}
    for key,rows in observed.items():
        nw,_=key
        n=22528 if nw==8 else 8192
        require(len(rows)==4 and sizes[nw]>=n,key)
        def rate(arm):
            return (rows[arm,"early"]+rows[arm,"late"])/n
        costs[key]=4096*rate("full_opt")+(sizes[nw]-4096)*rate("strict_opt")
    return costs

def pack(costs, slots=8):
    # Largest indivisible groups first. Keep the original cap on raw-file readers.
    require(costs and slots>0 and all(math.isfinite(t) and t>0 for t in costs.values()),"Bad costs")
    bins=[[] for _ in range(min(slots,len(costs)))]
    loads=[0.]*len(bins)
    for g in sorted(costs,key=lambda g:(-costs[g],g)):
        i=min(range(len(loads)),key=loads.__getitem__)
        bins[i].append(g)
        loads[i]+=costs[g]
    return bins

def simulate(durations,workers=16):
    # Counterfactual scheduling only. No concurrency-dependent I/O in this estimate.
    free=[0.]*workers
    for t in durations:
        i=min(range(workers),key=free.__getitem__)
        free[i]+=t
    return max(free)
