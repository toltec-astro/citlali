"""Local source, group threshold and comparison controls. No observations."""
import ast
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from types import SimpleNamespace
from balance import estimates, pack, require as need, simulate
from review import flags, difference, TOL, ambiguity_counts

def main():
    for p in Path(".").glob("*.py"):
        ast.parse(p.read_bytes(),str(p))
    with tempfile.TemporaryDirectory(dir=".") as scratch:
        root=Path(scratch).resolve()
        src=Path.home()/".codex/visualizations/2026/11/19/01a1f3e6-150c-7470-b500-84ae1020d1f9/point-replication/m5/response-audit/results/v3-152389/sources/kidscpp"
        for name in ("include/kids/model/joint.h","include/kids/reduce/timestream.h"):
            dst=root/"kidscpp"/name
            dst.parent.mkdir(parents=True,exist_ok=True)
            dst.write_bytes(subprocess.check_output(["git","-C",src,"show","1f04c1a1751e6f49f4203dc84f2a2e4e7e601d56:"+name]))
        shutil.copyfile("continuous.cpp",root/"v3_qa_pair_packets.cpp")
        subprocess.run([sys.executable,"-B",Path("prepare.py").resolve()],cwd=root,check=True)
        cpp=(root/"v3_qa_pair_packets.cpp").read_text()
        need('plan->run(raw.i,raw.q,norm,reset,arm=="guarded",metrics)' in cpp and
             "kr::solve_joint_timestream" in cpp and "flags.u16" in cpp,"Exporter preparation")
        need(pack(dict(a=7,b=5,c=3,d=1),2)==[["a","d"],["b","c"]],"Cost balancing")
        need(simulate([7,5,3,1],2)==8,"Dispatch simulation")
        # Terminal partial block, one startup domain issue, one late ambiguity.
        # The two groups deliberately have different latch histories.
        samples=5131
        f=np.zeros((2,samples),dtype="<u2")
        f[0,1982]=256
        f[1,5121]=128
        with (root/"flags.u16").open("wb") as data,(root/"layout.tsv").open("w") as layout, \
                (root/"performance.tsv").open("w") as perf:
            layout.write("row\tgroup\n")
            perf.write("group seconds limit shortcuts exhaustive extended first_guard cause clean\n")
            for a in range(0,samples,1024):
                chunk=f[:,a:a+1024]
                chunk.tofile(data)
                for i,g in enumerate(["200","3"]):
                    layout.write(f"{a}\t{g}\n")
                    row=[1982,5121][i]
                    first,cause=(row,f[i,row]) if row<a+1024 else (-1,0)
                    skip=int(a==4096 and i==1)
                    perf.write(f"{g} 0.5 1e-6 {skip} {chunk.shape[1]-skip} 0 {first} {cause} 0\n")
        t=SimpleNamespace(nw=5,path=root,size=samples,groups={"3":{},"200":{}})
        got=list(flags(t,True))
        need(len(got)==2 and np.array_equal(got[0][1],f[0]) and np.array_equal(got[1][1],f[1])
             and got[1][2]["shortcuts"]==1 and got[0][2]["first_guard"]==1982,"Guard evidence")
        need(ambiguity_counts(np.array([128,256,160]),np.array([256,128,160]))==
             dict(reference_ambiguous=2,missed=1,extra=1,changed=2),"Ambiguity moved between rows")
        d=difference(np.zeros(4),np.array([1,1,0,1]),np.array([TOL/2,TOL*3,0.,0.]),np.array([1,1,1,0]))
        need( (d["outside"],d["changed"],d["lost"],d["gained"])==(1,2,1,1),"Sample counts")
        # Multiple interleaved groups in one worker, only one needs a rewind.
        import os
        os.environ.update(RETRO_BINARY=sys.executable,SLURM_CPUS_PER_TASK="16",
                          V3_PACKET=str(Path(sys.argv[1]).resolve()))
        import readout as rd
        entries=[(2,dict(group="200")),(1,dict(group="3")),(0,dict(group="3"))]
        model=dict(channels=[1,2],resonator_ids=["a","b"])
        first=rd.Task(5,root,{},entries,{"3":model,"200":model},samples,1.)
        jobs,stats=rd.plan_replays([first],root)
        second,=jobs
        need(list(second.groups)==["3"] and not stats[5,"200"]["replay"],"Replay selection")
        second.path.mkdir()
        a=np.tile([4.,5.,6.],(samples,1))
        b=np.tile([8.,9.],(samples,1))
        a.tofile(root/"all.xs.f64")
        b.tofile(second.path/"all.xs.f64")
        np.ones(a.shape,"u1").tofile(root/"all.ok.u8")
        mask=np.ones(b.shape,"u1")
        mask[4110]=0
        mask.tofile(second.path/"all.ok.u8")
        valid,_=rd.assemble(root,5,[first],jobs,samples,3)
        buf=np.fromfile(root/"work/nw5/0.xs.f64").reshape(-1,3)
        ok=np.fromfile(root/"work/nw5/0.ok.u8",dtype="u1").reshape(-1,3)
        need(valid==3*samples-2 and (buf==[9.,8.,4.]).all() and (ok[4110]==[0,0,1]).all(),
             "Replacement failed")
        try:
            rd.assemble(root,5,[first],jobs+jobs,samples,3)
        except ValueError:
            pass
        else:
            raise ValueError("Duplicate replacement accepted")
    print("Source setup, scheduling, partial blocks, guard reporting and tolerance checks passed")
if __name__=="__main__":
    main()
