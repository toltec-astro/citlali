"""Private V3 readout only. No telescope evaluation, pointing, map, or project publication."""
import yaml
import json
from pathlib import Path
import numpy as np
from astropy.table import Table, vstack
from netCDF4 import Dataset
from context import PROJECT, READOUT_ONLY, WORK, INPUTS, TARGET, HERE, ACQUISITION
from inventory import directories
from v3_inputs import require, digest, save

require(READOUT_ONLY,"Will not bypass a registered bracket")
INPUTS.mkdir(parents=True)
v3=WORK/"v3"
v3.mkdir()
tables=[]
items=[]
tunes=[]
identity={}
folders=directories(PROJECT/"data")
def link(pattern):
    candidates={p.resolve(strict=True) for d in folders for p in d.glob(pattern)}
    path,=candidates
    dest=INPUTS/path.name
    dest.symlink_to(path)
    return dest

for r in ACQUISITION:
    nw=r["nw"]
    raw=link(f"toltec{nw}_{TARGET}_000_0002_*.nc")
    tune=link(r["tune"])
    require(tune.name==r["tune"] and tune.stat().st_size==r["tune_bytes"] and
            digest(tune)==r["tune_sha256"],tune)
    for p,scan in ((tune,1),(raw,2)):
        with Dataset(p) as f:
            def val(k):
                return f["Header.Toltec."+k][...].item()
            keys=("ObsNum","SubObsNum","ScanNum")
            require(tuple(val(k) for k in (*keys,"RoachIndex"))==(TARGET,0,scan,nw),p)
            if scan==2:
                require(tuple(val("TargSweep"+k) for k in keys)==(TARGET,0,1),raw)
                n=f["Data.Toltec.Is"].shape[1]
                rate=float(val("SampleFreq"))
                require(np.isfinite(rate) and rate>0,raw)
    kmp=HERE/"reference/kmp"/tune.with_suffix(".txt").name
    seed=Table.read(kmp,format="ascii.ecsv")
    require(len(seed)==n,(nw,n,len(seed)))
    band=0 if nw<7 else 1 if nw<11 else 2
    tables.append(Table(dict(nw=np.full(n,nw),array=np.full(n,band),
           **{"kids_model_"+k:np.asarray(seed[k],dtype=float) for k in ("fr","f_out","Qr","flag")})))
    identity[str(nw)]=dict(raw=str(raw),sha256=digest(raw),tone_count=n,array=band,
          native_rate_hz=rate,tune=str(tune),tune_sha256=r["tune_sha256"],kmp_sha256=digest(kmp))
    tunes.append(str(tune))
    items.append(dict(filepath=str(raw),meta=dict(interface=f"toltec{nw}")))
apt=v3/"acquisition.ecsv"
vstack(tables).write(apt)
cfg=dict(inputs=[dict(meta=dict(name=f"{TARGET}_0_2"),data_items=items,
                      cal_items=[dict(type="array_prop_table",filepath=str(apt))])],
         runtime={},timestream=dict(type="xs",raw_time_chunk=dict(flagging={}),processed_time_chunk=dict(flagging={})))
target=v3/"input.yaml"
target.write_text(yaml.safe_dump(cfg,sort_keys=False))
(v3/"tunes.list").write_text("".join(p+"\n" for p in tunes))
save(v3/"input-receipt.json",dict(networks=identity,acquisition_apt=str(apt),
     acquisition_apt_sha256=digest(apt),config_sha256=digest(target),scope="diagnostic readout only"))
print(apt)
