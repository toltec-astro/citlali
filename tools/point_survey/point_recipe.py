"""Input preparation for the frozen 72-pointing survey, before configured POINT.

Call prepare() in a fresh job directory with already matched survey inputs.
Grant runs the launcher. No clock inference for other files or observations.
"""
import csv
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import netCDF4
import numpy as np

TEL = "Data.TelescopeBackend.TelTime"
# Zero-based [first, end) in the original recomputed telescope files.
# A missing end means no second anchor. Never extrapolate this case.
REPAIRS = {
    129686: (78, 1074, "3a133e84e76120a0369ed42445e41a244ac3be3399283eb41355cb8159b43917"),
    129688: (1134, 2180, "f63de0564617a0b816eed28813b0dbeb26254c68fbf921a2c3816b3e3788c3b8"),
    130153: (782, 2484, "4e9e31a42a0194ce1de3166317a1bede6bcedf3c0f0ccaa089277133b037dcd3"),
    131090: (3068, None, "d22ac54762c7bd9377408d726cf737b19efa112c55236e4766173c7f5bfaae1a"),
}


def environment(item, inherited):
    """Use the frozen roster source, never a result of fitting the map."""
    obs = item["obsnum"]
    env = {k: v for k, v in inherited.items() if not k.startswith(
        ("POINT_", "NEPTUNE_", "CITLALI_POINT_", "BEAM_POINTING_"))}
    env.update(POINT_A2000_TRIAL="combined", POINT_CROSS_BAND_AUDIT="0",
               CITLALI_POINT_REENTRY="paired-v1", OMP_NUM_THREADS="6")
    if item["source"].strip().casefold() in {"neptune", "uranus"}:
        env.update(CITLALI_POINT_BRIGHT_TRIAL="optical", CITLALI_POINT_BRIGHT_OBS=str(obs))
    return env


def write(path, value):
    data = json.dumps(value, indent=2, allow_nan=False)
    with path.open("x") as stream:
        stream.write(data + "\n")


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def component(root, role):
    def rows(path):
        with path.open() as f:
            return list(csv.DictReader(line for line in f if not line.startswith("#")))
    desc,=[r for r in rows(root) if r["role"]==role]
    child=root.parent/desc["relative_path"]
    need("sha256:"+sha(child)==desc["transport_sha256"],"APT component digest differs")
    return rows(child)


def prefix(src, dst, key, count):
    """Copy every field, trimming only the shared record dimension, no resampling."""
    axis=src[key].dimensions[0]
    need(0<count<=len(src.dimensions[axis]) and not src.groups and not dst.exists(),"Bad prefix")
    def fields(v):
        return {k:v.getncattr(k) for k in v.ncattrs() if k not in ("_FillValue","_NCProperties")}
    def data(v):
        return v[tuple(slice(count) if d==axis else slice(None) for d in v.dimensions)] if v.ndim else v[...]
    with netCDF4.Dataset(dst,"w",format=src.data_model,clobber=False) as out:
        out.setncatts(fields(src))
        for k,d in src.dimensions.items():
            out.createDimension(k,None if d.isunlimited() else count if k==axis else len(d))
        for k,v in src.variables.items():
            kw={"fill_value":v.getncattr("_FillValue")} if "_FillValue" in v.ncattrs() else {}
            u=out.createVariable(k,v.datatype,v.dimensions,**kw)
            u.setncatts(fields(v))
            u.set_auto_maskandscale(False)
            u.set_auto_chartostring(False)
            if v.ndim:
                u[tuple(slice(0,count if d==axis else len(src.dimensions[d])) for d in v.dimensions)]=data(v)
            else:
                u[...]=data(v)
    with netCDF4.Dataset(dst) as check:
        check.set_auto_maskandscale(False)
        check.set_auto_chartostring(False)
        need(len(check.dimensions[axis])==count and set(check.variables)==set(src.variables),"Copy layout differs")
        for k,v in src.variables.items():
            a,b=np.asarray(data(v)),np.asarray(check[k][...])
            need(a.shape==b.shape and np.array_equal(a,b,equal_nan=a.dtype.kind in "fc"),f"Copy differs: {k}")


def telescope(obs, original, target):
    import shutil
    need(not target.is_symlink() and not target.exists(), "Derived telescope path in use")
    lo,hi,expected=REPAIRS[obs]
    need(sha(original)==expected,"Telescope identity differs")
    with netCDF4.Dataset(original) as src:
        src.set_auto_maskandscale(False)
        src.set_auto_chartostring(False)
        t=np.array(src[TEL][:],float)
        edges=(np.flatnonzero(abs(np.diff(t)-.020)>.010)+1).tolist()
        need(edges==([lo,hi] if hi else [lo]) and np.isfinite(t).all(),"Clock edges differ")
        info=dict(observation=obs,original=str(original),original_sha256=sha(original),
                  field=TEL,rows=len(t),start=lo,exclusive_end=hi or len(t),derived=str(target))
        if hi:
            span=t[hi]-t[lo-1]
            need(abs(span-.020*(hi-lo+1))<.010,"Closure exceeds half a row")
            u=t.copy()
            u[lo:hi]=t[lo-1]+np.arange(1,hi-lo+1)*(span/(hi-lo+1))
            delta=(u[lo:hi]-t[lo:hi])*1000
            info.update(method="two anchors",min_ms=float(delta.min()),max_ms=float(delta.max()))
            need(not target.exists(),"Refusing to replace derived telescope")
            shutil.copyfile(original,target)
            with netCDF4.Dataset(target,"r+") as dst:
                dst.set_auto_maskandscale(False)
                dst[TEL][lo:hi]=u[lo:hi]
        else:
            need(len(t)==3212,"Expected 144 tail rows")
            prefix(src,target,TEL,lo)
            u=t[:lo]
            info.update(method="omit unsupported tail",omitted_rows=len(t)-lo)
    with netCDF4.Dataset(target) as dst:
        need(np.array_equal(dst[TEL][:],u) and np.all(np.diff(u)>0),"Derived TelTime verification failed")
    info.update(derived_sha256=sha(target),start_sec=float(u[0]),end_sec=float(u[-1]))
    write(target.parent/"telescope.json",info)
    return u


def time_axis(nc, obs, nw):
    def header(k):
        return np.asarray(nc["Header.Toltec."+k][...]).item()
    need([header(k) for k in ("ObsNum","SubObsNum","ScanNum","RoachIndex")]==[obs,0,2,nw],"Raw identity differs")
    w=nc["Data.Toltec.Ts"][:].astype(float)
    fpga=float(header("FpgaFreq"))
    need(w.shape==(nc["Data.Toltec.Is"].shape[0],6) and fpga>0,"Timestamp dimensions")
    phase=w[:,2]/fpga-w[:,4]/fpga
    phase[phase<0]+=(2**32-1)/fpga
    t=(int(w[0,0]+w[0,5]*1e-9-.5)+w[:,1])+phase
    need(np.all(np.diff(t)>0),"Native clock is not increasing")
    return t



def bind_prefix(work, bundle, record, raw, reports, seed, parent, cli):
    """Reuse TolProj's realized matches. Only Citlali issues and rereads the new bundle."""
    from datetime import datetime, timezone
    from tolproj.canonical_apt_v2 import issue_matched_manifest
    obs=131090
    req=read(parent)
    need(req['schema']=='tolproj-canonical-apt-match-request-v1' and req['producer']=='tolproj'
         and req['observation']==dict(obsnum='131090',subobsnum='0',scannum='2'),
         'Unexpected TolProj request')
    originals={row['source_uid']:row for row in component(bundle,'sources')}
    for src in req['sources']:
        expected=originals.pop(str(src['source_uid']))
        need(all(str(src[k])==expected[k] for k in ('nw','interface','role','byte_count',
             'channel_count','content_sha256')), 'Source record changed')
        need(all(str(src['header_observation'][k])==expected[k] for k in
                 ('obsnum','subobsnum','scannum')), 'Source acquisition changed')
        key=src['interface']
        path=(raw[key] if src['role']=='raw' else reports/record['kmp'][key]).resolve(strict=True)
        src['locator']=str(path)
        if src['role']=='raw':
            src.update(byte_count=str(path.stat().st_size),content_sha256='sha256:'+sha(path))
        else:
            need(src['role']=='kmp' and src['content_sha256']=='sha256:'+sha(path),'KMP changed')
    need(not originals,'Incomplete target sources')
    evidence=dict(original_request=sha(parent),original_configuration=req['configuration_sha256'],
                  original_revision=req['software_revision'],survey_manifest=sha(bundle),
                  operation='131090-retain-verified-prefix',runner=sha(Path(__file__)),
                  prefixes=sha(work/'network-prefixes.json'))
    details=work/'prefix-binding.json'
    write(details,evidence)
    req.update(configuration_sha256='sha256:'+sha(details),
               software_revision='tolproj-saved-match+point-prefix.'+evidence['runner'],
               event_time_utc=datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00','Z'))
    path=work/'match-request.json'
    path.write_text(json.dumps(req,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n')
    publication=work/'matched.apt-v2/manifest.ecsv'
    publication.parent.mkdir()
    issue_matched_manifest(str(cli),baseline_manifest=seed,match_request=path,
                           match_request_sha256='sha256:'+sha(path),
                           publication_manifest=publication,expected_obsnum=obs)
    def relation(manifest):
        # A new target occurrence is issued for the prefix. Seed identities stay fixed.
        return [{k:v for k,v in r.items() if k!='target_occurrence'}
                for r in component(manifest,'relation')]
    need(relation(bundle)==relation(publication),'Detector relation changed after prefix binding')
    need(component(bundle,'apt')==component(publication,'apt'), 'Detector calibration changed')
    return publication


def prepare(item, cfg, binding, directory, *, seed=None, request=None, cli=None):
    """Return copied YAML and binding objects. Original APT and data stay immutable."""
    obs = item["obsnum"]
    cfg, binding = deepcopy(cfg), deepcopy(binding)
    need(binding["obsnum"] == obs and item["seed"] == binding["seed"], "POINT identity mismatch")
    need(cfg["runtime"]["verbose"] is False and
         cfg["successor"]["products"]["retain_intermediates"] is False and
         cfg["successor"]["rtc"]["window_support"] == "per-band-33-percent-v1" and
         all(v == 0 for row in cfg["interface_sync_offset"] for v in row.values()),
         "Unexpected survey runtime, support or delay")
    entry, = cfg["inputs"]
    files = {d["meta"]["interface"]: d for d in entry["data_items"]}
    need(len(files) == len(entry["data_items"]) and set(files) == {"lmt", *item["kmp"]},
         "POINT acquisition roster mismatch")
    apt, = [c for c in entry["cal_items"] if c["type"] == "array_prop_table"]
    manifest = Path(apt["filepath"])
    need(sha(manifest) == binding["matched_manifest_sha256"], "Survey APT changed")
    original = Path(files["lmt"]["filepath"])
    tel, = [d for d in item["acquisition"]["data_items"] if d["meta"]["interface"] == "lmt"]
    need(original.name == Path(tel["filepath"]).name, "POINT telescope file mismatch")
    directory.mkdir()
    policy = dict(observation=obs, source=item["source"], environment=environment(item, {}),
                  interfaces=sorted(item["kmp"]), telescope_sha256=sha(original), clock="unchanged", recipe_sha256=sha(Path(__file__)))
    if obs in REPAIRS:
        target = directory / original.name
        times = telescope(obs, original, target)
        files["lmt"]["filepath"] = str(target)
        policy.update(clock=read(directory / "telescope.json")["method"], derived_sha256=sha(target))
        if obs == 131090:
            need(request and seed and cli and sha(seed) == binding["seed_manifest_sha256"],
                 "131090 needs the original match request, seed and executable")
            reports = Path(cfg["kids"]["solver"]["fitreportdir"])
            prefixes, paths = {}, {}
            raw = {s["interface"]: s for s in component(manifest, "sources") if s["role"] == "raw"}
            need(set(raw) == set(item["kmp"]) == {f"toltec{i}" for i in (*range(10), 11, 12)},
                 "131090 needs 12 original networks")
            for key, row in raw.items():
                nw = int(row["nw"])
                path = Path(files[key]["filepath"])
                need(key == f"toltec{nw}" and "sha256:" + sha(path) == row["content_sha256"],
                     f"NW{nw} original acquisition changed")
                with netCDF4.Dataset(path) as nc:
                    nc.set_auto_maskandscale(False)
                    nc.set_auto_chartostring(False)
                    t = time_axis(nc, obs, nw)
                    recv = np.asarray(nc["Data.Toltec.RecvTime"][:], float)
                    valid = np.isfinite(recv) & (recv > 0) & (recv < 1e10)
                    need(valid.mean() >= .95 and abs(np.median(recv[valid] - t[valid])) <= .100,
                         f"NW{nw} ambiguous epoch before tail cut")
                    count = int(np.searchsorted(t, times[-1], side="right"))
                    need(count > 0 and t[0] >= times[0], f"NW{nw} detector prefix outside telescope")
                    paths[key] = directory / path.name
                    prefix(nc, paths[key], "Data.Toltec.Ts", count)
                files[key]["filepath"] = str(paths[key])
                prefixes[nw] = dict(original=str(path), original_sha256=row["content_sha256"],
                                    input_rows=len(t), retained_rows=count, omitted_rows=len(t)-count,
                                    first=float(t[0]), last=float(t[count-1]),
                                    sha256=hashlib.sha256(t[:count].astype("<f8").tobytes()).hexdigest())
            write(directory / "network-prefixes.json", prefixes)
            updated = bind_prefix(directory, manifest, item, paths, reports, seed, request, cli)
            binding.update(survey_manifest_sha256=sha(manifest), matched_manifest_sha256=sha(updated),
                           matched_detector_rows_identical=True)
            apt["filepath"] = str(updated)
    write(directory / "recipe.json", policy)
    return cfg, binding


def check_receipts(directory, products):
    """Verify selection on the actual calculated networks, including retained prefixes."""
    import yaml
    policy = read(directory / "recipe.json")
    obs = policy["observation"]
    receipt = yaml.safe_load((products / "observation-receipt.yaml").read_bytes())
    need((receipt["observation"], receipt["subobservation"], receipt["scan"]) == (obs, 0, 2),
         "Wrong observation")
    planet = policy["environment"].get("CITLALI_POINT_BRIGHT_TRIAL")
    expected = read(directory / "network-prefixes.json") if obs == 131090 else {}
    seen = set()
    for net in receipt["networks"]:
        nw = net["network"]
        need(nw not in seen, "Duplicate network")
        seen.add(nw)
        path = products / f"network{nw}/window-support.yaml"
        support = yaml.load(path.read_bytes(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
        need(support["network"] == nw and support["observation"] == obs and
             "paired_reentry_v1" in support, f"NW{nw} missing paired receipt")
        bright = support.get("bright_point_v1")
        if planet:
            need(bright and all(bright[s]["arm"] == planet for s in ("initial", "final")),
                 f"NW{nw} planet arm mismatch")
        else:
            need(bright is None, f"NW{nw} unexpected planet treatment")
        version, *fields = net["native_epoch"].split()
        epoch = dict(f.split("=", 1) for f in fields)
        need(version == "native-epoch-v1" and int(epoch["network"]) == nw and
             float(epoch["interface_sec"]) == 0 and epoch["decision"] in ("aligned", "corrected") and
             net["native_time_sha256"] == support["native_time_sha256"], f"NW{nw} unknown timing")
        if obs == 131090:
            p = expected[str(nw)]
            need(int(epoch["applied_sec"]) == 0 and int(epoch["rows"]) == p["retained_rows"] and
                 net["native_time_sha256"] == p["sha256"], f"NW{nw} unsupported tail")
    need(sorted(f"toltec{i}" for i in seen) == policy["interfaces"], "Network roster changed")
    need(seen and (obs != 131090 or {str(n) for n in seen} == set(expected)), "Incomplete receipt")
