"""Archive V3 evidence. Admission is exclusively the fitted V3 packet's detector ledger."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
from collections import Counter, defaultdict
from context import WORK, TARGET, NETWORKS, SOURCE

v3 = WORK/"v3"
models = v3/"fits/models"
arm = WORK/"control"
out = arm/"tune-quality"

def check(ok, message):
    if not ok:
        raise ValueError(message)

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def save(p, obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")

def rows(p):
    with p.open() as f:
        return list(csv.DictReader((s for s in f if not s.startswith("#")),delimiter=" ",skipinitialspace=True))

def emit(name, data, columns=None):
    with (out/name).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=columns or list(data[0]))
        w.writeheader()
        w.writerows(data)

def identity(r, channel="channel"):
    return int(r["nw"]),int(r[channel]),int(r["uid"])

def tangent(t):
    try:
        obs,fit = [complex(t[p+"_slope_i_per_hz"],t[p+"_slope_q_per_hz"]) for p in ("measured","predicted")]
        v = abs(fit-obs)/abs(obs)
        return v if math.isfinite(v) else None
    except (KeyError,ValueError,TypeError,ZeroDivisionError,OverflowError):
        return None

def tune():
    out.mkdir(parents=True,exist_ok=True)
    missing = WORK/"nw6-unavailable.json"
    unavailable = []
    if missing.is_file():
        check(6 not in NETWORKS,"Unavailable NW6 still in fit roster")
        unavailable.append(read(missing))
        shutil.copyfile(missing,out/missing.name)
        shutil.copyfile(WORK/"nw6-preflight/fit.log",out/"nw6-fit.log")
    manifest = read(models/"manifest.json")
    src = read(v3/"input-receipt.json")["networks"]
    check(set(map(int,manifest["networks"]))==set(NETWORKS), "Wrong fit roster")
    ledger = rows(models/"detectors.tsv")
    check(len({identity(r) for r in ledger})==len(ledger), "Duplicate ledger key")
    for name in ("manifest.json","detectors.tsv","models.sha256"):
        shutil.copyfile(models/name,out/name)
    det, traces, summary = [],[],[]
    cols="group_id block channel probe_hz status domain review n_samples offset_noise_units slope_angle_deg slope_ratio measured_slope_i_per_hz measured_slope_q_per_hz predicted_slope_i_per_hz predicted_slope_q_per_hz".split()
    for n in NETWORKS:
        site = v3/f"fits/nw{n}"
        rec = site/"fit-receipt.json"
        check(sha(rec)==manifest["networks"][str(n)],rec)
        r = read(rec)
        meta = r["inputs"]
        raw = src[str(n)]
        check(meta["tolteca"]=="77740e04f0892ada6d24b0d307b8f0bddf554240"
              and meta["recipe_sha256"]=="e618b55dfe342253faf91b0dc7371bd3b0aed5d7832a0f411c2c4f2239b3a246"
              and (meta["nw"],meta["obsnum"])==(n,TARGET)
              and all(meta[k]==raw[v] for k,v in (("raw_sha256","sha256"),("tune_sha256","tune_sha256"))), rec)
        rel = Path(r["routes"]).parent
        check(len(rel.parts)==1 and rel.name.startswith("fit-"),rel)
        report = rel/"handoff/tune-qa/report.json"
        check(sha(site/report)==r["products"][str(report)], report)
        dest = out/f"nw{n}"
        dest.mkdir(exist_ok=True)
        for p in (rec,site/report,site/rel/"handoff/channels.ecsv"):
            target = dest/p.name
            if not target.exists():
                try:
                    os.link(p,target)
                except OSError:
                    shutil.copyfile(p,target)
            check(sha(target)==sha(p),target)
        obj = read(dest/"report.json")
        check(obj["target"]["uid"]==f"tcs-{TARGET}-0-2",site)
        labels = {(int(a["nw"]),int(a["channel"]),int(a["apt_uid"])):a for a in obj["detectors"]}
        net = [a for a in ledger if int(a["nw"])==n]
        check(len(net)==raw["tone_count"] and len(labels)==len(obj["detectors"])
              and set(labels)=={identity(a) for a in net}, f"NW{n} QA identity")
        by_ch = defaultdict(list)
        for g in obj["groups"]:
            if not g["selected"] or int(g["block"])!=meta["selected_block"] or int(g["nw"])!=n:
                continue
            for tr in g["traces"]:
                t = tr.get("tone") or {}
                entry = {k:t.get(k) for k in cols}
                c = int(tr["channel"])
                entry.update(obsnum=TARGET,nw=n,group_id=g["group_id"],block=g["block"],channel=c,
                             tangent_relative_error=tangent(t))
                traces.append(entry)
                if t.get("status")=="measured" and t.get("domain")=="in_fit_span":
                    by_ch[c].append(entry)
        for a in net:
            lab = labels[identity(a)]
            q = by_ch[int(a["channel"])]
            detail = q[0] if len(q)==1 else {}
            det.append(dict(obsnum=TARGET,**a,**{k:lab.get(k) for k in
                       ("array","status","apt_flag","model_flag","fit_unusable","eligible","joint_required")},
                       advisory=any(x.get("advisory") for x in (lab.get("groups") or [])),
                       measured_traces=len(q),**{k:detail.get(k) for k in
                       ("group_id","probe_hz","offset_noise_units","slope_angle_deg","tangent_relative_error","review")}))
        admitted = sum(int(a["admitted"]) for a in net)
        summary.append(dict(obsnum=TARGET,nw=n,total=len(net),admitted=admitted,rejected=len(net)-admitted,
                       joint_admitted=sum(int(a["joint"]) for a in net if int(a["admitted"])),
                       status_counts=json.dumps(Counter(a["status"] for a in labels.values()),sort_keys=True)))
    emit("detectors.csv",det)
    emit("traces.csv",traces,["obsnum","nw",*cols,"tangent_relative_error"])
    emit("admission.csv",summary)
    save(out/"tune.json",dict(obsnum=TARGET,source=SOURCE,networks=summary,detectors=len(det),unavailable_before_fit=unavailable,
         admitted=sum(a["admitted"] for a in summary),criteria=manifest["inputs"],admission_authority="detectors.tsv",
         diagnostic_policy="Report only. Single trace values require one measured in-span selected trace. All selected traces in traces.csv."))
    print("Archived V3 tune quality for",len(det),"channels",flush=True)

def finish():
    check(sha(out/"detectors.tsv")==sha(v3/"readout/detectors.tsv"),"Changed readout admission")
    comp=read(arm/"completion.json")
    qc = Path(comp["fit_qc"])
    fits = rows(qc)
    outcomes={identity(r,"kids_tone"):int(r["flag"]) for r in fits}
    det=rows(out/"detectors.tsv")
    check(len(outcomes)==len(fits) and set(outcomes)=={identity(r) for r in det},"BEAM ledger mismatch")
    summary=[]
    for n in NETWORKS:
        net=[a for a in det if int(a["nw"])==n]
        adm=[a for a in net if int(a["admitted"])]
        keep=[a for a in net if outcomes[identity(a)]==0]
        both=sum(outcomes[identity(a)]==0 for a in adm)
        summary.append(dict(obsnum=TARGET,source=SOURCE,nw=n,total=len(net),tune_rejected=len(net)-len(adm),
                       admitted=len(adm),rejected_after_admission=len(adm)-both,beam_accepted=len(keep),
                       accepted_without_admission=len(keep)-both,unavailable_before_fit=0))
    for record in read(out/"tune.json")["unavailable_before_fit"]:
        summary.append(dict(obsnum=TARGET,source=SOURCE,nw=record["nw"],total=record["channels"],
                      tune_rejected=0,admitted=0,rejected_after_admission=0,beam_accepted=0,
                      accepted_without_admission=0,unavailable_before_fit=record["channels"]))
    summary.sort(key=lambda r:r["nw"])
    emit("by-network.csv",summary)
    with (arm/"beammap.log").open(errors="replace") as f:
        evidence = [line.strip() for line in f if "beam_map_work mode=" in line or "BEAM pass=" in line and "source_protection=" in line]
    save(out/"result.json",dict(obsnum=TARGET,source=SOURCE,by_network=summary,passes=comp["map_passes"],
         accepted=comp["accepted_by_band"],job=os.environ["SLURM_JOB_ID"],dispatch=evidence))
    # Seal compact data separately so the Mac can check a partial campaign without pulling maps.
    keep=[p for p in out.rglob("*") if p.is_file() and p.name!="report.json"]
    keep.extend([arm/k for k in ("inputs.json","input.yaml","completion.json","cli-time.json")])
    keep.extend([WORK/k for k in ("point-binding.json","v3/input-receipt.json","v3/complete.json","packet-key")])
    keep.extend([qc, qc.parent.parent/"native-epochs.txt",qc.parents[2]/"beammap_provenance.yaml"])
    keep.extend(p for p in Path(comp["apt"]).parent.rglob("*") if p.is_file())
    for name,files in [("reports.sha256",list(out.glob("nw*/report.json"))),("ready.sha256",keep)]:
        tmp = WORK/(name+".tmp")
        tmp.write_text("".join(f"{sha(p)}  {p.relative_to(WORK)}\n" for p in sorted(files)))
        tmp.replace(WORK/name)
    print("BEAM and tune diagnostics ready for publication",TARGET,flush=True)

if __name__=="__main__":
    {"tune":tune,"finish":finish}[sys.argv[1]]()
