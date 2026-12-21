"""Bind TolProj's render to the recorded full acquisition and the standard V3 tune fit."""
import csv
import hashlib
import json
from pathlib import Path
import sys

from astropy.table import Table
from netCDF4 import Dataset
import numpy as np
import yaml

from context import ROOT, WORK, INPUTS, TARGET, NETWORKS, HERE, OBS_FILES

def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    data = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists():
        require(path.read_text() == data, f"Attempt already bound to different inputs: {path}")
        return
    partial = path.with_suffix(".partial")
    partial.write_text(data)
    partial.replace(path)


def load(path):
    return json.loads(path.read_bytes())


def bind(config_path):
    cfg = yaml.safe_load(config_path.read_bytes())
    require(Path(cfg["kids"]["solver"]["fitreportdir"]) == INPUTS,
            "The rendered BEAM solver must use the pilot KMP directory")
    record, = cfg["inputs"]
    require(record["meta"]["name"] == f"{TARGET}_0_2", "Unexpected BEAM occurrence")
    raw = {}
    lmt = []
    for item in record["data_items"]:
        label = item["meta"]["interface"]
        path = (config_path.parent / item["filepath"]).resolve(strict=True)
        item["filepath"] = str(path)
        if label == "lmt":
            lmt.append(path)
            continue
        require(label.startswith("toltec"), f"Unexpected interface {label}")
        nw = int(label[6:])
        require(label == f"toltec{nw}" and nw not in raw, f"Unexpected or duplicate {label}")
        staged, = INPUTS.glob(f"{label}_{TARGET}_000_0002_*.nc")
        require(staged.samefile(path), f"Rendered {label} differs from the staged acquisition")
        item["filepath"] = str(staged)
        raw[nw] = staged
    require(tuple(sorted(raw)) == NETWORKS and len(lmt) == 1, "Missing or extra expected network/telescope")
    record["data_items"].sort(key=lambda item: -1 if item["meta"]["interface"] == "lmt"
                              else int(item["meta"]["interface"][6:]))
    apt, = [c for c in record["cal_items"] if c["type"] == "array_prop_table"]
    apt_path = (config_path.parent / apt["filepath"]).resolve(strict=True)
    apt["filepath"] = str(apt_path)
    return cfg, record, raw, apt_path


def observation_binding(cfg, work):
    for path in (work, cfg):
        require(path.resolve().is_relative_to(WORK), f"Outside commissioning project: {path}")
    return bind(cfg)


def prepare_readout(cfg_path, run):
    cfg, record, raw, apt = observation_binding(cfg_path, run)
    rows = [r for r in load(OBS_FILES/"inventory.json") if r["nw"] in NETWORKS]
    require(len(rows) == len(NETWORKS), "Incomplete acquisition inventory")
    seed = Table.read(apt)
    tune_paths = []
    identity = {}
    for row in rows:
        nw = int(row["nw"])
        source = raw[nw]
        if "science_file" in row:
            require(source.name==row["science_file"],f"Science file differs from header survey NW{nw}")
        acquired_sha = digest(source)
        archived = row["archive"]
        if archived:
            require(source.stat().st_size == int(archived["byte_count"])
                    and "sha256:"+acquired_sha == archived["content_sha256"],f"Archived raw digest differs NW{nw}")
        rows_nw = seed[np.asarray(seed["nw"]) == nw]
        if "science_channels" in row:
            require(len(rows_nw)==row["science_channels"],f"Science bank differs from survey NW{nw}")
        band = 0 if nw < 7 else 1 if nw < 11 else 2
        require(len(rows_nw) > 0 and (not archived or len(rows_nw)==int(archived["channel_count"])) and set(rows_nw["array"]) == {band},
                f"Acquisition APT physical counts or band differ on NW{nw}")
        path, = INPUTS.glob(f"toltec{nw}_{TARGET}_000_0001_*_tune.nc")
        require(path.name==row["tune"] and path.stat().st_size==row["tune_bytes"] and digest(path)==row["tune_sha256"],
                f"Wrong survey tune for NW{nw}")
        with Dataset(path) as ds:
            keys = ("RoachIndex","ObsNum","SubObsNum","ScanNum")
            actual = tuple(int(ds["Header.Toltec."+k][...].item()) for k in keys)
            require(actual == (nw,TARGET,0,1), f"Wrong tune header in {path}")
        with Dataset(source) as ds:
            actual = tuple(int(ds["Header.Toltec."+k][...].item()) for k in ("RoachIndex","ObsNum","SubObsNum","ScanNum"))
            linked = tuple(int(ds["Header.Toltec.TargSweep"+k][...].item()) for k in ("ObsNum","SubObsNum","ScanNum"))
            require(linked==(TARGET,0,1),f"Wrong linked sweep NW{nw}")
            cadence = float(ds["Header.Toltec.SampleFreq"][...].item())
            require(np.isclose(cadence,122.0703125,rtol=0,atol=1e-6),
                    f"BEAM's +16.384 ms assignment requires the qualified cadence, NW{nw} has {cadence} Hz")
            require(actual == (nw,TARGET,0,2) and ds["Data.Toltec.Is"].shape[1] == len(rows_nw),
                    f"Wrong raw occurrence in NW{nw} headers")
        tune_paths.append(str(path))
        identity[str(nw)] = dict(raw=str(source), sha256=acquired_sha, archive_hash_checked=bool(archived), tone_count=len(rows_nw),
                                 array=band, native_rate_hz=cadence, tune=str(path.resolve()), tune_sha256=row["tune_sha256"])
    out = run/"v3"
    out.mkdir(exist_ok=True)
    text = yaml.safe_dump(cfg, sort_keys=False)
    target = out/"input.yaml"
    require(not target.exists() or target.read_text() == text, "Incompatible previous V3 input")
    target.write_text(text)
    save(out/"input-receipt.json", dict(networks=identity, acquisition_apt=str(apt),
         acquisition_apt_sha256=digest(apt), rendered_config=str(cfg_path), rendered_sha256=digest(cfg_path),
         config_sha256=digest(target)))
    (out/"tunes.list").write_text("".join(p+"\n" for p in tune_paths))
    print(apt)


def seal_readout(run):
    v3 = run/"v3"
    readout = v3/"readout"
    receipt = load(readout/"receipt.json")
    binding = load(v3/"input-receipt.json")
    models = load(v3/"fits/models/manifest.json")
    require(receipt["obsnum"] == TARGET and receipt["schema"] == "v3-native-continuous-1"
            and receipt["inputs"]["config_sha256"] == binding["config_sha256"]
            and set(receipt["networks"]) == set(binding["networks"]) == set(models["networks"])
            and receipt["inputs"]["model_manifest_sha256"] == digest(v3/"fits/models/models.sha256")
            and models["inputs"]["apt_sha256"] == binding["acquisition_apt_sha256"]
            and models["inputs"]["recipe_sha256"] == "e618b55dfe342253faf91b0dc7371bd3b0aed5d7832a0f411c2c4f2239b3a246",
            "Invalid full-array V3 readout publication")
    for k, nw in receipt["networks"].items():
        src = binding["networks"][k]
        require(nw["raw_sha256"] == src["sha256"] and nw["tune_sha256"] == src["tune_sha256"]
                and nw["acquisition_width"] == src["tone_count"] and nw["native_rows"] > 0,
                f"Wrong native data for NW{k}")
    save(v3/"complete.json", dict(schema=receipt["schema"], binding_sha256=digest(v3/"input-receipt.json"),
        readout_inventory_sha256=digest(readout/"readout.sha256"), model_sha256=digest(v3/"fits/models/models.sha256"),
        networks=sorted(map(int,receipt["networks"])), optical_quantity=receipt["quantity"],
        continuity=receipt["joint"], recipe_sha256=models["inputs"]["recipe_sha256"]))


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare_readout(Path(sys.argv[2]).resolve(strict=True), Path(sys.argv[3]).resolve(strict=True))
    elif sys.argv[1] == "seal" and len(sys.argv) == 3:
        seal_readout(Path(sys.argv[2]).resolve(strict=True))
    else:
        raise ValueError("Use prepare DISCOVERY_YAML RUN or seal RUN")
