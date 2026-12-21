"""Small full-length known-positive control against the original exhaustive solver."""
import csv
import json
import os
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from readout import Task, m, binary, require, run, solve, streams, difference, flags, AMB, save, plane

import readout as rd
rd.workers=4  # two simultaneous pools share eight reserved CPUs
expected={0:("31",1),2:("200",342),5:("95",13),7:("261",2),9:("108",0)}
saved=Path(os.environ["SAVED"])
models=saved/"fits/models"
parent=m.verify_models(models)
record=json.loads((saved/"readout/receipt.json").read_text())
require(record["obsnum"]==137758 and record["inputs"]["model_manifest_sha256"]==
        m.digest(models/"models.sha256"),"Control observation")
with (models/"detectors.tsv").open() as stream:
    ledger=[{k:int(v) for k,v in r.items()} for r in csv.DictReader(stream,delimiter=" ")]
tasks=[]
info={}
cwd=Path.cwd()
for nw,(g,count) in expected.items():
    network=record["networks"][str(nw)]
    rows,groups,base,meta=m.inspect_network(nw,Path(network["raw"]),models,parent,
                                           [r for r in ledger if r["nw"]==nw])
    require(all(network[k]==v for k,v in meta.items()),nw)
    subset=[r for r in rows if str(r.get("group"))==g]
    require(subset,(nw,g))
    info[nw]=dict(native_rows=meta["native_rows"],packet_columns=len(subset))
    tasks.append(Task(nw,cwd/"test"/f"nw{nw}",base,list(enumerate(subset)),{g:groups[g]},meta["native_rows"],1))
refs=[t._replace(path=cwd/"original"/t.path.name) for t in tasks]
dest=cwd/"merged"
dest.mkdir()
with ThreadPoolExecutor(max_workers=1) as pool:
    original=pool.submit(run,refs,"reference")
    total,_=solve(tasks,dest,info,cwd/"test")
    original.result()
results=[]
for ref,t in zip(refs,tasks):
    nw=t.nw
    g,count=expected[nw]
    detail=info[nw]
    ((key,initial,metrics),)=flags(t,True)
    rewind=metrics["first_guard"]>=0 and metrics["shortcuts"]>0
    final=t._replace(path=cwd/"test"/f"nw{nw}-retro-0") if rewind else t
    ((_,actual,perf),)=flags(final,True)
    ((_,truth,_),)=flags(ref,False)
    must=(truth&AMB)!=0
    require(key==g and (metrics["first_guard"]>=0)==bool(count),(nw,g,"Protection"))
    if count:
        require(perf["shortcuts"]==0,(nw,g,"Incomplete search"))
    else:
        require(metrics["extended"]>0 and np.isclose(metrics["limit"],740118726.7780874,rtol=1e-7,atol=0),
                "NW9 group 108 did not reproduce the measured training limit")
    folder=dest/f"work/nw{nw}"
    planes=[plane(folder/f"0.{s}",dtype,t.size,len(t.entries)) for s,dtype in m.PLANES.items()]
    delta=difference(*streams(ref),*planes)
    original_track=m.tracking_evidence([ref.legacy()],t.size)
    require(original_track["packet_gap_rows"]==detail["tracking"]["packet_gap_rows"] and
            original_track["groups"][g]["nonfinite_iq_resets"]==detail["tracking"]["groups"][g]["nonfinite_iq_resets"],
            (nw,"tracking"))
    row=dict(nw=nw,group=g,first_guard=metrics["first_guard"],reference=int(must.sum()),
             missed_before=int(np.count_nonzero(must & ((initial&AMB)==0))),
             missed_after=int(np.count_nonzero(must & ((actual&AMB)==0))),
             extra=int(np.count_nonzero(~must & ((actual&AMB)!=0))),
             training_limit=metrics["limit"],changed_flags=int(np.count_nonzero(actual!=truth)),**delta)
    print(row,flush=True)
    results.append(row)
    require(row["reference"]==count and not any(row[k] for k in
            ("missed_after","extra","lost","gained")) and not planes[1][must].any() and
            (delta["outside"]==0 if count else delta["max_dx"]<=1e-10),
            (nw,"Ambiguity, support or numerical mismatch",row))
    if nw==5:
        require(len(t.entries)==3 and metrics["shortcuts"]>0 and
                (np.flatnonzero(must)<metrics["first_guard"]).all(),"Did not exercise late trigger")
require(total["final_ambiguous"]==358,"Incomplete known-positive test")
save("qualification.json",dict(obsnum=137758,passed=True,groups=results,totals=total,
                               binary_sha256=m.digest(binary)))
print("All 358 known ambiguous group rows protected, including 39 NW5 detector samples.")
