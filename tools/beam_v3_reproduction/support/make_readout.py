"""Read each network's native timeline from raw I/Q, using its newly fitted V3 model."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml
from netCDF4 import Dataset

ROOT = Path("/work/toltec/wilson/citlali")
SCALAR = ROOT / "neptune-157335-v3-benchmark/run-HCFTxuPg/native-build/v3-packets"
CONTINUOUS = ROOT / "neptune-157335-array-tracking/run-mb1wpTua/native-build/v3-packets"
BINS = {SCALAR:"afdfb7905f6dccab5e397fbf7029be7d74373892ed5f834644b067c1a9dd6512",
        CONTINUOUS:"e03fbfcebf70d4da06d594acf7697130d5858fdc56409c08a7faa3751aaa2dc2"}
PLANES = {"xs.f64":"<f8", "ok.u8":"u1"}
CHUNK = 1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_models(path):
    listed = set()
    for line in (path/"models.sha256").read_text().splitlines():
        expected, name = line.split()
        require(Path(name).name == name and name not in listed and digest(path/name)==expected,
                f"Bad or duplicated model file {name}")
        listed.add(name)
    manifest = json.loads((path/"manifest.json").read_text())
    expected = {"manifest.json","detectors.tsv","source-bindings.csv"}
    for nw in manifest["networks"]:
        expected.update([f"nw{nw}.nc", f"nw{nw}.json"])
    require(expected == listed, "Incomplete transferred model products")
    return manifest


def inspect_network(nw, raw, models, parent, ledger):
    binding = json.loads((models/f"nw{nw}.json").read_text())
    require(binding["nw"] == nw and binding["target"] == parent["target"] and
            digest(raw) == binding["raw_sha256"], f"Wrong raw acquisition for NW{nw}")
    rows = binding["detectors"]
    admitted = [r for r in rows if r["apt_flag"] == 0]
    require(len(rows) == len(ledger), "Route and ledger population mismatch")
    col = 0
    for r, entry in zip(rows, ledger):
        eligible = r["apt_flag"] == 0
        require((r["uid"], r["channel"], int(eligible), int("group" in r), col if eligible else -1) ==
                tuple(entry[k] for k in ("uid","channel","admitted","joint","column")),
                "Packet columns do not match the occurrence ledger")
        col += int(eligible)
    with Dataset(raw) as f:
        iq, qq = f["Data.Toltec.Is"], f["Data.Toltec.Qs"]
        require(iq.ndim == 2 and iq.dimensions == qq.dimensions and iq.shape == qq.shape,
                "I/Q axes differ")
        native_rows, raw_width = map(int, iq.shape)
    require(native_rows > 0, "Empty raw timeline")
    # Raw files can contain inactive physical tones. The model maps named
    # channels within the native probe axis; the APT ledger owns export order.
    base = dict(raw=str(raw), stubs=[dict(filepath=str(models/f"nw{nw}.nc"),mode="override")])
    info = dict(raw=str(raw), raw_sha256=binding["raw_sha256"], tune_uid=binding["tune_uid"],
        tune_sha256=binding["tune_sha256"], stub_sha256=digest(models/f"nw{nw}.nc"),
        routes_sha256=digest(models/f"nw{nw}.json"), selected_block=binding["selected_block"],
        native_rows=native_rows, acquisition_width=raw_width, packet_columns=len(admitted))
    return admitted, binding["groups"], base, info


def shards(rows, groups):
    """Keep every participating resonance with its complete group calibration."""
    independent = [(i,r) for i,r in enumerate(rows) if "group" not in r]
    if independent:
        yield SCALAR, "scalar", independent, {}
    by_group = {}
    for i,r in enumerate(rows):
        if "group" in r:
            key = str(r["group"])
            require(key in groups, f"Missing joint model {key}")
            by_group.setdefault(key,[]).append((i,r))
    if not by_group:
        return
    bins = [[] for _ in range(min(8,len(by_group)))]
    loads = [0]*len(bins)
    def cost(k):
        return len(groups[k]["channels"])*len(groups[k]["resonator_ids"])**2
    for k in sorted(by_group, key=lambda k:(-cost(k),k)):
        slot = min(range(len(bins)), key=lambda i:loads[i])
        bins[slot].append(k)
        loads[slot] += cost(k)
    for i,keys in enumerate(bins):
        yield CONTINUOUS, f"joint-{i}", [p for k in keys for p in by_group[k]], {k:groups[k] for k in keys}


def export(job):
    nw, binary, folder, base, entries, groups, size = job
    folder.mkdir(parents=True)
    # Both native tools use the same contiguous output chunks. Continuous
    # joint work is one invocation across EVERY chunk: checkpoints span each
    # boundary, including the native turnarounds and real counter gaps.
    windows = [dict(scan=i,first=start,last=min(start+CHUNK,size)-1)
               for i,start in enumerate(range(0,size,CHUNK))]
    req = dict(base, groups=groups, scans=windows, detectors=[r for _,r in entries])
    if binary == CONTINUOUS:
        req["chunk_rows"] = min(CHUNK,size)
    request = folder.with_suffix(".json")
    request.write_text(json.dumps(req, allow_nan=False))
    start = time.monotonic()
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               BLIS_NUM_THREADS="1", OMP_DYNAMIC="FALSE")
    logpath = folder.with_suffix(".log")
    with logpath.open("w") as log:
        code = subprocess.run([str(binary),str(request),str(folder)], stdout=log, stderr=subprocess.STDOUT, env=env)
    if code.returncode:
        raise RuntimeError(f"NW{nw}/{folder.name} exited {code.returncode}, see {logpath}")
    if binary == CONTINUOUS:
        with (folder/"columns.tsv").open() as f:
            actual = [(int(r["column"]),int(r["uid"]),int(r["channel"]),r["group"],r["resonator"])
                      for r in csv.DictReader(f,delimiter="\t")]
        require(actual == [(j,r["uid"],r["channel"],str(r["group"]),str(r["resonator"]))
                          for j,(_,r) in enumerate(entries)], f"NW{nw}/{folder.name} column mismatch")
    return time.monotonic()-start


def assemble(nw, output, size, width, jobs):
    dest = output/f"work/nw{nw}"
    dest.mkdir(parents=True)
    sources = [(j[2],[i for i,_ in j[4]]) for j in jobs if j[0] == nw]
    require(sorted(i for _,cols in sources for i in cols) == list(range(width)),
            f"Missing/duplicate output column in NW{nw}")
    good_count = 0
    hashes = {ext:hashlib.sha256() for ext in PLANES}
    with (dest/"0.xs.f64").open("xb") as xs_file, (dest/"0.ok.u8").open("xb") as ok_file:
        for scan,start in enumerate(range(0,size,CHUNK)):
            n = min(CHUNK, size-start)
            blocks = {}
            for ext,dtype in PLANES.items():
                result = np.empty((n,width), dtype=dtype)
                for folder,cols in sources:
                    src = folder/f"{scan}.{ext}"
                    require(src.stat().st_size == n * len(cols) * np.dtype(dtype).itemsize,
                            f"Unexpected dimensions in {src}")
                    result[:,cols] = np.fromfile(src, dtype=dtype).reshape(n,len(cols))
                blocks[ext] = result
            valid = blocks["ok.u8"]
            require(np.all(valid <= 1) and np.all(np.isfinite(blocks["xs.f64"][valid.astype(bool)])),
                    f"Invalid admitted sample in NW{nw}")
            good_count += int(valid.sum())
            for ext,f in (("xs.f64",xs_file),("ok.u8",ok_file)):
                data = memoryview(blocks[ext]).cast("B") if width else b""
                f.write(data)
                hashes[ext].update(data)
    return good_count, {ext:h.hexdigest() for ext,h in hashes.items()}


def tracking_evidence(jobs, size):
    """Summarize the exporter's real reset events and flag accounting across every native row."""
    gaps = None
    groups = {}
    for _,binary,folder,_,_,models,_ in jobs:
        if binary != CONTINUOUS:
            continue
        local_gaps = []
        nonfinite = Counter()
        initial = 0
        with (folder/"reset-events.tsv").open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                when, reason = int(row["native_row"]), row["reason"]
                if reason == "initial_tune":
                    require(when == 0 and row["group"]=="*", "Incorrect warm start")
                    initial += 1
                elif reason == "packet_gap":
                    require(0 < when < size and row["group"]=="*", "Invalid real packet gap")
                    local_gaps.append(when)
                elif reason == "nonfinite_iq":
                    require(row["group"] in models and 0 <= when < size, "Invalid nonfinite-I/Q reset")
                    nonfinite[row["group"]] += 1
                else:
                    raise ValueError(f"Unexpected production reset event {reason}")
        require(initial==1 and (gaps is None or gaps==local_gaps), "Inconsistent native resets between workers")
        gaps = local_gaps
        counts = {key:Counter() for key in models}
        with (folder/"tracking.tsv").open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                counts[row["group"]][int(row["sample_flag"])] += int(row["rows"])
        for key, hist in counts.items():
            require(key not in groups and sum(hist.values()) == size, "Incomplete continuous tracking")
            groups[key] = dict(nonfinite_iq_resets=nonfinite[key], native_rows_by_flag=hist)
    return dict(packet_gap_rows=gaps, groups=groups)


def main(args):
    start = time.monotonic()
    models = args.models.resolve(strict=True)
    parent = verify_models(models)
    binary_hashes = {str(b):digest(b) for b in BINS}
    require(all(binary_hashes[str(b)] == h for b,h in BINS.items()), "Native exporter binary has changed")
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
    scratch = Path(tempfile.mkdtemp(dir=out.parent, prefix="native-workers-"))
    work = Path(tempfile.mkdtemp(dir=out.parent, prefix="readout.partial-"))
    info_by_nw, jobs = {}, []
    for nw,raw in sorted(selected.items()):
        rows, groups, base, info = inspect_network(nw, raw, models, parent, [r for r in ledger if r["nw"]==nw])
        info_by_nw[nw] = info
        for binary,tag,entries,models_chosen in shards(rows,groups):
            jobs.append((nw,binary,scratch/f"nw{nw}-{tag}",base,entries,models_chosen,info["native_rows"]))
    times = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(export, j):j for j in jobs}
        for i,f in enumerate(as_completed(futures),1):
            j = futures[f]
            times[j[2].name] = f.result()
            print(f"Finished {i}/{len(jobs)} native workers ({j[2].name})",flush=True)
    shutil.copyfile(models/"detectors.tsv",work/"detectors.tsv")
    sha_lines = [f"{digest(work/'detectors.tsv')}  detectors.tsv\n"]
    for nw,info in sorted(info_by_nw.items()):
        info["tracking"] = tracking_evidence([job for job in jobs if job[0]==nw],info["native_rows"])
        info["valid_samples"], hashes = assemble(nw,work,info["native_rows"],info["packet_columns"],jobs)
        info["plane_sha256"] = hashes
        sha_lines.extend(f"{h}  work/nw{nw}/0.{ext}\n" for ext,h in hashes.items())
    receipt = dict(schema="v3-native-continuous-1",target=parent["target"],obsnum=parent["inputs"]["obsnum"],
        inputs=dict(model_manifest_sha256=digest(models/"models.sha256"),ledger_sha256=digest(work/"detectors.tsv"),
                    config_sha256=digest(args.config), binaries=binary_hashes),
        quantity="physical optical x", mask="finite x and accepted physical flags", order="native row, ledger column",
        joint="continuous through the raw observation; reset at initial tune, packet gaps and nonfinite I/Q per solver",
        independent="per-sample physical solve", workers=args.workers, networks=info_by_nw, worker_seconds=times,
        model_fit_wall_seconds=parent.get("network_fit_wall_seconds"), wall_seconds=time.monotonic()-start)
    (work/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    sha_lines.append(f"{digest(work/'receipt.json')}  receipt.json\n")
    (work/"readout.sha256").write_text("".join(sha_lines))
    work.rename(out)
    print(f"Published {out/'receipt.json'}; native worker logs in {scratch}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("models","config","out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--workers",default=16,type=int)
    main(p.parse_args())
