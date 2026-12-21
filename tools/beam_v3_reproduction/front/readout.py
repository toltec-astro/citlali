"""Continuous V3, with retrospective whole-group replacement before packet publication."""
import argparse
import tempfile
import yaml
from review import flags, hist, difference, AMB, DOMAIN
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import NamedTuple

import numpy as np
from balance import require, pack
from review import write, save, plane

packet=Path(__file__).resolve().parent
sys.path.insert(0, os.environ["V3_PACKET"])
import make_readout as m

binary=Path(os.environ["RETRO_BINARY"]).resolve(strict=True)
workers=int(os.environ["SLURM_CPUS_PER_TASK"])
block=1024

class Task(NamedTuple):
    nw:int
    path:Path
    base:dict
    entries:list
    groups:dict
    size:int
    cost:float

    def legacy(self):
        return (self.nw,m.CONTINUOUS if self.groups else m.SCALAR,self.path,
                self.base,self.entries,self.groups,self.size)

def launch(t,arm):
    start=time.monotonic()
    if not t.groups:
        require(arm=="guarded","Unexpected scalar audit")
        m.export(t.legacy())
    else:
        t.path.mkdir(parents=True)
        req=t.path.with_suffix(".json")
        scans=[dict(scan=j,first=i,last=min(t.size,i+block)-1)
               for j,i in enumerate(range(0,t.size,block))]
        req.write_text(json.dumps(dict(t.base,network=t.nw,groups=t.groups,scans=scans,chunk_rows=block,
            detectors=[r for _,r in t.entries],arm=arm,speed_trial=False),allow_nan=False))
        log=t.path.with_suffix(".log")
        with log.open("w") as stream:
            rc=subprocess.run([binary,req,t.path],stdout=stream,stderr=subprocess.STDOUT).returncode
        require(rc==0,f"{t.path.name} failure, see {log}")
        with (t.path/"columns.tsv").open() as f:
            actual=[(int(r["column"]),int(r["uid"]),int(r["channel"]),r["group"],r["resonator"])
                    for r in csv.DictReader(f,delimiter="\t")]
        require(actual==[(j,r["uid"],r["channel"],str(r["group"]),str(r["resonator"]))
                         for j,(_,r) in enumerate(t.entries)],t.path.name+" columns")
    return start,time.monotonic()

def run(tasks,arm):
    begin=time.monotonic()
    times={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(launch,t,arm):t for t in tasks}
        try:
            for i,f in enumerate(as_completed(pending),1):
                t=pending[f]
                a,b=f.result()
                times[t.path.name]=dict(start=a-begin,finish=b-begin,elapsed=b-a)
                print(f"{arm} {i}/{len(tasks)} {t.path.name} {b-a:.1f}s at {b-begin:.1f}s",flush=True)
        except BaseException:
            for f in pending:
                f.cancel()
            raise
    return time.monotonic()-begin,times


def cost_model():
    from collections import defaultdict
    from statistics import median
    individual={}
    by_shape=defaultdict(list)
    for nw,g,p,r,seconds in json.loads((packet/"cost.json").read_bytes()):
        individual[nw,g,p,r]=seconds
        by_shape[p,r].append(seconds)
    typical={k:median(v) for k,v in by_shape.items()}
    scale=median(v/(p*r*r) for (p,r),v in typical.items())
    def cost(obs,nw,g,model):
        p,r=len(model["channels"]),len(model["resonator_ids"])
        default=typical.get((p,r),scale*p*r*r)
        return individual.get((nw,g,p,r),default) if obs==137758 else default
    return cost

def schedule(nw,folder,base,n,rows,groups,*,tag="joint",costs):
    members={}
    for i,r in rows:
        members.setdefault(str(r["group"]),[]).append((i,r))
    if not members:
        return []
    estimates={k:costs[k] for k in members}
    return [Task(nw,folder/f"nw{nw}-{tag}-{j}",base,
                 [e for k in keys for e in members[k]],{k:groups[k] for k in keys},
                 n,sum(estimates[k] for k in keys)) for j,keys in enumerate(pack(estimates))]

def plan_replays(tasks,folder):
    stats={}
    by_network={}
    for t in tasks:
        if not t.groups:
            continue
        for g,f,item in flags(t,True):
            key=t.nw,g
            require(key not in stats,key)
            item.update(triggered=bool(np.any(f & (AMB|DOMAIN))),
                        first_ambiguous=int(np.count_nonzero(f & AMB)))
            require(item["triggered"]==(item["first_guard"]>=0),key)
            item["replay"]=item["triggered"] and item["shortcuts"]>0
            stats[key]=item
            if item["replay"]:
                by_network.setdefault(t.nw,[]).append((t,g))
    jobs=[]
    for nw,pairs in by_network.items():
        first=pairs[0][0]
        require(all(t.base==first.base and t.size==first.size for t,g in pairs),nw)
        models={g:t.groups[g] for t,g in pairs}
        rows=[e for t,g in pairs for e in t.entries if str(e[1]["group"])==g]
        # Use this acquisition's observed cost; scale for previously skipped work.
        cost={g:max(1e-6,stats[nw,g]["seconds"])*t.size/max(stats[nw,g]["exhaustive"],t.size*.1)
              for t,g in pairs}
        jobs.extend(schedule(nw,folder,first.base,first.size,rows,models,tag="retro",costs=cost))
    require({(t.nw,g) for t in jobs for g in t.groups}=={k for k,i in stats.items() if i["replay"]},
            "Replay omissions")
    return sorted(jobs,key=lambda t:(-t.cost,t.path.name)),stats

def streams(t):
    return tuple(plane(t.path/f"all.{suffix}",dtype,t.size,len(t.entries))
                 for suffix,dtype in m.PLANES.items())

def locate(t,g):
    return [j for j,(_,r) in enumerate(t.entries) if str(r["group"])==g]

def reconcile(nw,first,second,n,stats):
    evidence=m.tracking_evidence([t.legacy() for t in first],n)
    old=evidence["groups"]
    mapping={}
    # Only groups selected here can replace ledger columns.
    if second:
        rerun=m.tracking_evidence([t.legacy() for t in second],n)
        require(evidence["packet_gap_rows"]==rerun["packet_gap_rows"],"Packet reset mismatch")
        for t in second:
            for g,f,perf in flags(t,True):
                detail=rerun["groups"][g]
                require(g not in mapping and g in old and stats[nw,g]["replay"] and
                        old[g]["nonfinite_iq_resets"]==detail["nonfinite_iq_resets"] and
                        perf["shortcuts"]==0 and perf["exhaustive"]+detail["nonfinite_iq_resets"]==n,
                        (nw,g,"Incomplete retrospective search"))
                mapping[g]=(t,f,perf,detail)
    expected={g for (net,g),item in stats.items() if net==nw and item["replay"]}
    require(set(mapping)==expected,"Replacement set mismatch")
    rows=[]
    for t in first:
        if not t.groups:
            continue
        for g,before,_ in flags(t,False):
            item=stats[nw,g]
            require(item["exhaustive"]+item["shortcuts"]+old[g]["nonfinite_iq_resets"]==n,(nw,g,"coverage"))
            after=before
            delta=dict(gained=0,lost=0,outside=0,max_dx=0.)
            seconds=0.
            if g in mapping:
                new,after,perf,detail=mapping[g]
                left,right=locate(t,g),locate(new,g)
                require(t.groups[g]==new.groups[g] and [t.entries[i] for i in left]==
                        [new.entries[i] for i in right] and left,(nw,g,"Identity mismatch"))
                delta=difference(*(a[:,left] for a in streams(t)),*(b[:,right] for b in streams(new)))
                seconds=perf["seconds"]
                old[g]=detail
            require(hist(after)=={str(k):v for k,v in old[g]["native_rows_by_flag"].items()},(nw,g,"flag ledger"))
            final=(after&AMB)!=0
            added=final&((before&AMB)==0)
            start=int(np.argmax(added)) if added.any() else -1
            last=n-1-int(np.argmax(added[::-1])) if start>=0 else -1
            rows.append(dict(nw=nw,group=g,**item,replay_s=seconds,
                             native_rows=n,detectors=len(locate(t,g)),
                             flag_sha256=hashlib.sha256(after.tobytes()).hexdigest(),
                             first_restored_row=start,last_restored_row=last,
                             final_ambiguous=int(final.sum()),restored=int(added.sum()),
                             earlier=int(added[:max(0,item["first_guard"])].sum()),
                             removed=int(np.count_nonzero((~final)&((before&AMB)!=0))),
                             changed_flags=int(np.count_nonzero(before!=after)),
                             gained=delta["gained"],lost=delta["lost"],outside=delta["outside"],
                             max_dx=delta["max_dx"]))
    require({r["group"] for r in rows}==set(old),"Missing group summary")
    return evidence,rows

def assemble(dest,nw,first,second,n,width):
    # Discard replaced columns *before* writing either plane. No patching live files.
    replaced={g for t in second for g in t.groups}
    sources=[]
    for t in first+second:
        pairs=[(j,i) for j,(i,r) in enumerate(t.entries)
               if t in second or not t.groups or str(r["group"]) not in replaced]
        if pairs:
            local,ledger=zip(*pairs)
            sources.append((t,list(local),list(ledger),streams(t) if t.groups else None))
    require(sorted(i for _,_,cols,_ in sources for i in cols)==list(range(width)),f"NW{nw} coverage")
    folder=dest/f"work/nw{nw}"
    folder.mkdir(parents=True)
    good=0
    hashes={s:hashlib.sha256() for s in m.PLANES}
    with (folder/"0.xs.f64").open("xb") as xfile,(folder/"0.ok.u8").open("xb") as ofile:
        for j,start in enumerate(range(0,n,block)):
            count=min(n-start,block)
            x,ok=planes=[np.empty((count,width),dtype=v) for v in m.PLANES.values()]
            for t,local,cols,src in sources:
                for k,(suffix,dtype) in enumerate(m.PLANES.items()):
                    if src is None:
                        a=np.fromfile(t.path/f"{j}.{suffix}",dtype=dtype).reshape(count,len(cols))
                    else:
                        a=src[k][start:start+count,local]
                    planes[k][:,cols]=a
            require(np.all(ok<=1) and np.isfinite(x[ok==1]).all(),(nw,start,"Invalid sample"))
            good+=int(ok.sum())
            for key,mat,f in zip(m.PLANES,planes,(xfile,ofile)):
                buf=memoryview(mat).cast("B") if width else b""
                f.write(buf)
                hashes[key].update(buf)
    return good,{k:h.hexdigest() for k,h in hashes.items()}

def totals(rows):
    return dict(groups=len(rows),**{k:sum(r[k] for r in rows) for k in
                ("triggered","replay","first_ambiguous","final_ambiguous","restored","earlier",
                 "removed","gained","lost","outside","changed_flags","extended")})

def solve(tasks,dest,info_by_nw,scratch):
    require(m.CHUNK==block and list(m.PLANES.items())==[("xs.f64","<f8"),("ok.u8","u1")],"Exporter ABI")
    start=time.monotonic()
    wall,times=run(sorted(tasks,key=lambda t:(-t.cost,t.path.name)),"guarded")
    jobs,stats=plan_replays(tasks,scratch)
    print("Replaying",sum(s["replay"] for s in stats.values()),"groups across",len(jobs),"workers",flush=True)
    extra,times2=run(jobs,"full_opt")
    rows=[]
    for nw,info in sorted(info_by_nw.items()):
        first=[t for t in tasks if t.nw==nw]
        second=[t for t in jobs if t.nw==nw]
        n=info["native_rows"]
        info["tracking"],net=reconcile(nw,first,second,n,stats)
        info["valid_samples"],info["plane_sha256"]=assemble(dest,nw,first,second,n,info["packet_columns"])
        rows.extend(net)
        print("NW",nw,totals(net),flush=True)
    require(len(rows)==len(stats),"Wrong group count")
    summary=dict(**totals(rows),first_wall_s=wall,replay_wall_s=extra,through_assembly_s=time.monotonic()-start,
                 joint_binary_sha256=m.digest(binary),scope="guard-triggered groups only, native group rows and detector samples")
    write(dest/"retro.csv",rows)
    save(dest/"retro.json",summary)
    save(dest/"workers.json",dict(**times,**times2))
    return summary,{k:v["elapsed"] for k,v in {**times,**times2}.items()}

digest=m.digest
verify_models=m.verify_models

def main(args):
    start = time.monotonic()
    models = args.models.resolve(strict=True)
    parent = verify_models(models)
    require(1<=workers==args.workers<=16 and m.digest(m.SCALAR)==m.BINS[m.SCALAR],"Worker budget or scalar")
    binary_hashes={str(b):m.digest(b) for b in (m.SCALAR,binary)}
    cfg = yaml.safe_load(args.config.read_text())
    obs, = cfg["inputs"]
    selected = {int(i["meta"]["interface"][6:]): (args.config.parent / i["filepath"]).resolve(strict=True)
                for i in obs["data_items"] if i["meta"]["interface"].startswith("toltec")}
    require(len(selected) == sum(i["meta"]["interface"].startswith("toltec") for i in obs["data_items"]) and
            {str(nw) for nw in selected} == set(parent["networks"]), "Raw/model network selections differ")
    acq, = [i for i in obs["cal_items"] if i["type"]=="array_prop_table"]
    require(digest(args.config.parent/acq["filepath"]) == parent["inputs"]["apt_sha256"],
            "Raw readout and Citlali must bind the same acquisition APT")
    with (models/"detectors.tsv").open() as f:
        ledger = [{k:int(v) for k,v in r.items()} for r in csv.DictReader(f,delimiter=" ")]
    require(len(ledger) == len({r["uid"] for r in ledger}) and set(selected)=={r["nw"] for r in ledger},
            "Incomplete or duplicate detector inventory")
    out = args.out.resolve()
    require(not out.exists(), f"Preserve existing readout directory {out}")
    require(1<=args.workers<=16,"Use 1 to 16 workers")
    out.parent.mkdir(parents=True,exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=out.parent, prefix="readout.partial-"))
    scratch=work/"pending"
    info_by_nw,jobs={},[]
    estimate=cost_model()
    for nw,raw in sorted(selected.items()):
        rows,groups,base,info=m.inspect_network(nw,raw,models,parent,[r for r in ledger if r["nw"]==nw])
        info_by_nw[nw]=info
        n=info["native_rows"]
        joint=[]
        for exe,tag,entries,models_chosen in m.shards(rows,groups):
            if exe==m.SCALAR:
                jobs.append(Task(nw,scratch/f"nw{nw}-{tag}",base,entries,{},n,len(entries)*n*2.5e-7))
            else:
                require(exe==m.CONTINUOUS and models_chosen,"Route")
                joint.extend(entries)
        costs={g:n*estimate(parent["inputs"]["obsnum"],nw,g,groups[g])
               for g in {str(r["group"]) for _,r in joint}}
        jobs.extend(schedule(nw,scratch,base,n,joint,groups,costs=costs))
    summary,times=solve(jobs,work,info_by_nw,scratch)
    shutil.copyfile(models/"detectors.tsv",work/"detectors.tsv")
    sha_lines = [f"{digest(work/'detectors.tsv')}  detectors.tsv\n"]
    for nw,info in sorted(info_by_nw.items()):
        hashes=info["plane_sha256"]
        sha_lines.extend(f"{h}  work/nw{nw}/0.{ext}\n" for ext,h in hashes.items())
    receipt = dict(schema="v3-native-continuous-1",target=parent["target"],obsnum=parent["inputs"]["obsnum"],
        inputs=dict(model_manifest_sha256=digest(models/"models.sha256"),ledger_sha256=digest(work/"detectors.tsv"),
                    config_sha256=digest(args.config), binaries=binary_hashes),
        quantity="physical optical x", mask="finite x and accepted physical flags", order="native row, ledger column",
        retrospective=summary, joint="continuous through the raw observation; reset at initial tune, packet gaps and nonfinite I/Q per solver",
        independent="per-sample physical solve", workers=args.workers, networks=info_by_nw, worker_seconds=times,
        model_fit_wall_seconds=parent.get("network_fit_wall_seconds"), wall_seconds=time.monotonic()-start)
    (work/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    sha_lines.append(f"{digest(work/'receipt.json')}  receipt.json\n")
    for f in ("retro.csv","retro.json","workers.json"):
        sha_lines.append(f"{digest(work/f)}  {f}\n")
    # Keep logs, but omit the superseded scratch planes from successful runs.
    logs=work/"worker-logs"
    logs.mkdir()
    for path in scratch.glob("*.log"):
        path.rename(logs/path.name)
    if scratch.exists():
        shutil.rmtree(scratch)
    (work/"readout.sha256").write_text("".join(sha_lines))
    work.rename(out)
    print(f"Published {out/'receipt.json'}; retrospective results in {out/'retro.json'}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("models","config","out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--workers",default=16,type=int)
    main(p.parse_args())
