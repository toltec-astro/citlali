"""Fit a fresh V3 acquisition binding from raw science headers, its Tune and seed APT (Mac)."""
import argparse
import csv
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from copy import deepcopy
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table
from netCDF4 import Dataset
from tolteca_datamodels.data_prod import Location, build_raw_obs_batch
from tolteca_datamodels.raw_obs_context import RawObsContext, RawObsDataItem
from tolteca_datamodels.toltec import open_toltec_kids

HERE = Path(__file__).resolve().parent
SOURCE = Path.home() / ".codex/visualizations/2026/11/19/01a1f3e6-150c-7470-b500-84ae1020d1f9"
CHECKOUT = SOURCE / "tolteca-tune-qa"
RUNNER = CHECKOUT / "examples/tune_model_comparison/handoff/run_observation.py"
RECIPE = RUNNER.parent.parent / "fit.yaml"
AUDIT = SOURCE / "point-replication/m5/response-audit"
BOUNDS = Path.home() / ".codex/visualizations/2026/11/19/01a1f492-013f-7260-9bc6-8ae48693c26f/neptune-cleaning-checkpoints/tune_bounds.py"
PIN = "77740e04f0892ada6d24b0d307b8f0bddf554240"
RELEASE = os.environ.get("BEAM_V3_RELEASE")
if RELEASE:
    RELEASE = Path(RELEASE).resolve(strict=True)
    CHECKOUT = RELEASE / "tolteca"
    RUNNER = CHECKOUT / "examples/tune_model_comparison/handoff/run_observation.py"
    RECIPE = RUNNER.parent.parent / "fit.yaml"
    AUDIT = RELEASE
    BOUNDS = RELEASE / "tune_bounds.py"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def acquisition_seed(raw, rows, nw, offset):
    """Create Citlali's occurrence-local network/physical-channel UID, before any sky data."""
    kmp = ("fr", "f_out", "Qr", "flag")
    with Dataset(raw) as f:
        shape = f["Data.Toltec.Is"].shape
        require(len(shape) == 2 and shape == f["Data.Toltec.Qs"].shape, "Unexpected I/Q header axes")
        n = shape[1]
        freq = np.asarray(f["Header.Toltec.ToneFreq"][0,:], dtype=float)
        freq += float(np.asarray(f["Header.Toltec.LoCenterFreq"][...]).item())
        require(len(freq) == n and np.all(np.isfinite(freq)), "Invalid acquired absolute probe frequency")
        require(int(np.asarray(f["Header.Toltec.RoachIndex"][...]).item()) == nw, "Wrong network header")
        header = f["Header.Toltec.ModelParamsHeader"]
        header.set_auto_chartostring(False)
        header.set_auto_mask(False)
        names = [row.tobytes().split(b"\x00",1)[0].decode("ascii").strip() for row in header[:]]
        params = f["Header.Toltec.ModelParams"]
        require(len(set(names)) == len(names) and set(kmp) <= set(names)
                and params.ndim==3 and params.shape[1:] == (len(names),n), "Incomplete acquired KMP table")
        raw_values = np.column_stack([np.ma.filled(params[0,names.index(k),:],np.nan) for k in kmp])
    require(len(rows)==n and len(set(map(int,rows["array"])))==1, f"Network {nw} acquisition inventory differs")
    array = int(rows[0]["array"])
    # Legacy commissioning seeds carry the implicitly-Hz model-params-v1
    # fr and f_out. Join that physical tuple to the target embedded model
    # on this network. Repeated tuples or missing matches abstain. Neither
    # the placeholder uid nor an ECSV row number is a cross-observation key.
    columns = []
    for k in kmp:
        col = rows["kids_model_"+k]
        if k in ("fr","f_out") and col.unit is not None:
            values = col.quantity.to_value("Hz")
        else:
            values = np.ma.filled(col,np.nan)
        columns.append(values)
    by_key = defaultdict(list)
    for i,row in enumerate(zip(*columns)):
        if np.all(np.isfinite(row)):
            by_key[tuple(row)].append(i)
    raw_keys = [tuple(row) for row in raw_values]
    counts = Counter(raw_keys)
    matched, binding = [], []
    for ch,key in enumerate(raw_keys):
        candidates = by_key.get(key, [])
        ok = bool(np.all(np.isfinite(key)) and len(candidates)==1 and counts[key]==1)
        matched.append(ok)
        binding.append(dict(uid=offset+ch,nw=nw,channel=ch,acquisition_rf_hz=float(freq[ch]),
            source_network_row=candidates[0] if ok else None,
            evidence="unique_target_kmp" if ok else "absent_or_ambiguous_target_kmp"))
    require(any(matched), f"No independent exact acquisition KMP associations on NW{nw}; check raw and seed")
    table = Table(dict(uid=np.arange(offset,offset+n), nw=np.full(n,nw), array=np.full(n,array),
                       kids_tone=np.arange(n), tone_freq=freq, matched=matched))
    return table, binding


def fit_network(nw, target, expected_tune, block, tune, raw, seed, config, output, input_keys):
    from v3_pole_cost_native import detector_routes
    site = output / f"nw{nw}"
    site.mkdir(exist_ok=True)
    inputs = dict(input_keys, nw=nw, raw_sha256=digest(raw), tune_sha256=digest(tune),
                  target=target, tune=expected_tune, selected_block=block)
    done = site / "fit-receipt.json"
    if done.exists():
        old = json.loads(done.read_text())
        require(old["inputs"] == inputs, f"NW{nw} saved fit belongs to different inputs")
        require(all(digest(site / name) == expected for name, expected in old["products"].items()),
                f"NW{nw} published model or binding changed")
        return old
    attempt = Path(tempfile.mkdtemp(prefix="fit-", dir=site))
    with open_toltec_kids(raw) as raw_file, open_toltec_kids(tune) as tune_file:
        sc, tu = raw_file.toltec_kids, tune_file.toltec_kids
        nblocks = tu.block_index.meta.n_blocks
        require(sc.meta.uid_raw_obs == target and tu.meta.uid_raw_obs == expected_tune and
                sc.meta.interface == tu.meta.interface == f"toltec{nw}" and
                sc.block_index.meta.n_blocks == 1 and 0 <= block < nblocks,
                f"Unexpected raw or recorded Tune block on NW{nw}")
        bank = sc.get_chan_axis_table(0)
        channels = list(map(int, bank["chan"]))
        require(len(channels) == len(set(channels)), "Duplicate science probe")
        science = {ch: (float(freq), bool(on)) for ch, freq, on in
                   zip(channels, bank["f_chan"].to_value("Hz"), bank["tone_mask"], strict=True)}
    ids = seed[np.asarray(seed["nw"]) == nw].copy()
    require(all(freq == rf for freq, rf in zip(ids["tone_freq"], [science[int(c)][0] for c in ids["kids_tone"]])),
            f"Recorded raw absolute probe Hz differ between the native and Tune readers on NW{nw}")
    matched = dict(zip(map(int,ids["kids_tone"]),ids["matched"]))
    ids.remove_column("matched")
    ids.sort("kids_tone")
    tones = list(map(int, ids["kids_tone"]))
    require(len(tones) == len(set(tones)) and set(science) <= set(tones), f"NW{nw} acquisition/APT disagreement")
    ids["flag"] = np.array([int(not matched[int(row["kids_tone"])] or
                                science.get(int(row["kids_tone"])) != (float(row["tone_freq"]), True))
                            for row in ids], dtype=int)
    ids.meta.clear()
    apt = attempt / "acquisition-ids.ecsv"
    ids.write(apt)
    cfg = deepcopy(config)
    obs, = cfg["inputs"]
    obs["data_items"] = [item for item in obs["data_items"] if item["meta"]["interface"] in ("lmt", f"toltec{nw}")]
    acq, = [i for i in obs["cal_items"] if i["type"] == "array_prop_table"]
    acq["filepath"] = str(apt)
    cfg.setdefault("runtime", {})["output_dir"] = str(attempt / "unused-map-output")
    local = attempt / "input.yaml"
    local.write_text(yaml.safe_dump(cfg))
    started = time.monotonic()
    with (attempt / "fit.log").open("x") as log:
        print(f"Fitting NW{nw} from {tune.name}. Log {log.name}", flush=True)
        subprocess.run([sys.executable, str(HERE / "standard_tune_fit.py"), str(tune), str(RECIPE),
                        str(apt), str(attempt), expected_tune, str(nblocks)], stdout=log, stderr=subprocess.STDOUT,
                       check=True, env=dict(os.environ, DASK_SCHEDULER="processes", DASK_NUM_WORKERS="4"))
        fit_seconds = time.monotonic()-started
        result = attempt / "handoff"
        index = json.loads((attempt / "model-index.json").read_text())
        subprocess.run([sys.executable, str(RUNNER), "--prepare-only", "--obsnum", str(inputs["obsnum"]),
                        "--config", str(local), "--apt", str(apt), "--tune", str(tune), "--model-index", index,
                        "--output", str(result), "--workers", "4"], stdout=log, stderr=subprocess.STDOUT, check=True)
    (site/"phases.json").write_text(json.dumps(dict(fit_s=fit_seconds, handoff_s=time.monotonic()-started-fit_seconds)))
    report_path = result / "tune-qa/report.json"
    report = json.loads(report_path.read_text())
    net, = report["networks"]
    require((report["target"]["uid"], net["nw"], net["selected_block"], net["tune"]["uid"]) ==
            (target, nw, block, expected_tune), f"NW{nw} exported fit/calibration lineage differs")
    handoff = Table.read(result / "apt.ecsv")
    binding, = yaml.safe_load(handoff.meta["kids_readout"])["networks"]
    item, = [i for i in yaml.safe_load((result / "citlali.yaml").read_text())["inputs"][0]["data_items"]
             if i["meta"]["interface"] == f"toltec{nw}"]
    stub, = item["stubs"]
    require(stub["mode"] == "override" and Path(item["filepath"]).resolve() == raw, "Wrong V3 override")
    routes = detector_routes(handoff, binding)
    require([r["uid"] for r in routes] == list(map(int, ids["uid"])), "Handoff reordered acquisition UIDs")
    groups = {str(g["group_id"]): g for g in binding["groups"]}
    require(len(groups) == len(binding["groups"]), "Repeated group identity")
    row_path = attempt / "routes.json"
    row_path.write_text(json.dumps(dict(nw=nw, detectors=routes, groups=groups, target=target,
        selected_block=block, raw_sha256=inputs["raw_sha256"], raw_name=raw.name,
        tune_sha256=inputs["tune_sha256"], tune_uid=expected_tune, fit_sha256=digest(report_path)),
        allow_nan=False) + "\n")
    stub_path = Path(stub["filepath"])
    record = dict(inputs=inputs, routes=str(row_path.relative_to(site)), stub=str(stub_path.relative_to(site)),
                  wall_seconds=time.monotonic()-started, products={str(p.relative_to(site)): digest(p)
                    for p in (row_path, stub_path, report_path, result / "apt.ecsv", apt, attempt / "fit.yaml")})
    temporary = done.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(done)
    return record


def run(a):
    sys.path.insert(0, str(AUDIT))
    from v3_pole_cost_native import detector_routes
    source_pin = ((RELEASE/"revision.txt").read_text().strip() if RELEASE else
                  subprocess.check_output(["git", "-C", str(CHECKOUT), "rev-parse", "HEAD"], text=True).strip())
    require(source_pin == PIN, "Unexpected V3 source checkout")
    require(hashlib.sha256(inspect.getsource(detector_routes).encode()).hexdigest() ==
            "a0e952a421010c76b9855bda7a10695abe0d1cdf9daf22d55e9eea0adec21331", "V3 binding function changed")
    pins = {RUNNER: "8da67227808d772dc6027a9810aa133d9a7c9cad01a33dadbac54c18745e8cba",
            RECIPE: "e618b55dfe342253faf91b0dc7371bd3b0aed5d7832a0f411c2c4f2239b3a246",
            BOUNDS: "b2cbf5f0350625940b91f63d10ae10a1d2905512a7c2306d43b11c8c75439632"}
    require(all(digest(p) == h for p,h in pins.items()), "A pinned tune dependency differs")
    config = yaml.safe_load(a.config.read_text())
    entry, = config["inputs"]
    raw = {}
    for i in entry["data_items"]:
        name = i["meta"]["interface"]
        i["filepath"] = str((a.config.parent / i["filepath"]).resolve(strict=True))
        if name.startswith("toltec"):
            nw = int(name[6:])
            require(nw not in raw, f"Duplicate raw NW{nw}")
            raw[nw] = Path(i["filepath"])
    seed = Table.read(a.apt)
    require(raw and set(raw) <= set(map(int, seed["nw"])), "Incomplete selected APT networks")
    require(list(raw) == sorted(raw), "Select networks in native ascending physical order")
    from astropy.table import vstack
    raw_seeds, ledger_rows, offset = [], [], 0
    for nw,path in raw.items():
        block, matches = acquisition_seed(path, seed[np.asarray(seed["nw"])==nw], nw, offset)
        raw_seeds.append(block)
        ledger_rows.extend(matches)
        offset += len(block)
    apt = vstack(raw_seeds)
    by_net = {}
    target_uids = set()
    for path in a.tune:
        with open_toltec_kids(path) as file:
            m = file.toltec_kids.meta
            require(m.obs_type in ("tune","targ"), f"Expected a recorded calibration sweep at {path}")
            nw = int(m.interface.removeprefix("toltec"))
            require(nw not in by_net, f"Duplicate Tune NW{nw}")
            by_net[nw] = path.resolve(strict=True)
    require(set(raw) == set(by_net), "Tune networks differ from target raw networks")
    for nw, path in raw.items():
        with open_toltec_kids(path) as file:
            m = file.toltec_kids.meta
            require(m.obsnum == a.obsnum and m.interface == f"toltec{nw}", f"Raw header disagrees with NW{nw} occurrence")
            target_uids.add(m.uid_raw_obs)
    target, = target_uids
    files = list(map(str, [*raw.values(), *by_net.values()]))
    batch = build_raw_obs_batch(files, locations={"raw": Location(root="/", location_type="local")})
    products = {i.product.uid: i.product for i in batch.items if i.product.meta.data_prod_type == "dp_raw_obs"}
    ctx = RawObsContext.from_product(products[target], data_items=tuple(
        RawObsDataItem(interface=f"toltec{n}",block=0) for n in sorted(raw)), cal_products=products)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    key = dict(obsnum=a.obsnum, apt_sha256=digest(a.apt), config_sha256=digest(a.config),
        tolteca=source_pin, recipe_sha256=digest(RECIPE), adapter_sha256=digest(HERE / "standard_tune_fit.py"),
        bounds_sha256=digest(BOUNDS), binding_helper_sha256=digest(AUDIT / "v3_pole_cost_native.py"),
        packager_sha256=digest(__file__))
    from schedule import fit_all
    plans = {}
    model_root = out / "models"
    for i in ctx.data_items:
        nw = int(i.interface.removeprefix("toltec"))
        sweep, = i.cal_items
        cal, = sweep.data_items
        require(cal.interface == i.interface and nw not in plans, "Ambiguous calibration interface")
        plans[nw] = (nw, target, sweep.raw_obs.uid, cal.block, by_net[nw], raw[nw], apt, config, out, key)
    require(set(plans) == set(raw), "Missing selected network")
    records = fit_all(fit_network, plans, a.network_jobs, out, a.timing_reference)
    if model_root.exists():
        for line in (model_root/"models.sha256").read_text().splitlines():
            h, name = line.split()
            require(digest(model_root/name) == h, f"Changed compact product: {name}")
        old = json.loads((model_root/"manifest.json").read_text())
        require(old["inputs"] == key and old["networks"] == {
            str(n):digest(out/f"nw{n}/fit-receipt.json") for n in records}, "Existing published models differ")
        return
    partial = Path(tempfile.mkdtemp(prefix="models-", dir=out))
    with (partial/"source-bindings.csv").open("x",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(ledger_rows[0]))
        writer.writeheader()
        writer.writerows(ledger_rows)
    with (partial / "detectors.tsv").open("x") as ledger:
        print("uid nw channel admitted joint column", file=ledger)
        for nw, rec in sorted(records.items()):
            site = out / f"nw{nw}"
            shutil.copyfile(site/rec["routes"], partial/f"nw{nw}.json")
            shutil.copyfile(site/rec["stub"], partial/f"nw{nw}.nc")
            routes = json.loads((site/rec["routes"]).read_text())["detectors"]
            column = 0
            for r in routes:
                admitted = int(r["apt_flag"] == 0)
                print(r["uid"], nw, r["channel"], admitted, int("group" in r), column if admitted else -1, file=ledger)
                column += admitted
    (partial/"manifest.json").write_text(json.dumps(dict(target=target, inputs=key, networks={
        str(n):digest(out/f"nw{n}/fit-receipt.json") for n in records}, network_fit_wall_seconds={
        str(n):r["wall_seconds"] for n,r in records.items()}), indent=2) + "\n")
    files = sorted(partial.iterdir())
    (partial/"models.sha256").write_text("".join(f"{digest(p)}  {p.name}\n" for p in files))
    partial.rename(model_root)
    print(f"Published compact V3 models in {model_root}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obsnum", required=True, type=int)
    for key in ("config","apt","out"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--tune", action="append", required=True, type=Path)
    parser.add_argument("--network-jobs", type=int, default=1)
    parser.add_argument("--timing-reference", type=Path)
    run(parser.parse_args())
