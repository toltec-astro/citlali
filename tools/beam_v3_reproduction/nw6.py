"""Recheck two sparse Uranus sweeps before TolProj creates the network selection."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

RECHECK = (143138, 143458)
ERROR = "ValueError: zero-size array to reduction operation minimum which has no identity"
REASON = "no_positive_sweep_baseline_rms"


def known_failure(obs, nw, text):
    # Only the terminal traceback of the pinned adapter, never a caught warning.
    trace = text.rsplit("Traceback (most recent call last):", 1)[-1].strip()
    return (obs in RECHECK and nw == 6 and trace.endswith(ERROR)
            and 'sweep_check.py", line 918, in _compute' in trace
            and "d21_chunk_baseline_rms[m_pos]" in trace)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_unavailable(obs, inventory, work):
    row, = [r for r in inventory if r["nw"] == 6]
    log = work/"nw6-preflight/fit.log"
    rec = json.loads((work/"nw6-unavailable.json").read_bytes())
    if not (rec["obsnum"] == obs and rec["reason"] == REASON and row["archive"] is None
            and rec["tune_sha256"] == row["tune_sha256"] and rec["science_file"] == row["science_file"]
            and rec["channels"] == row["science_channels"] and rec["log_sha256"] == sha(log)
            and known_failure(obs, rec["nw"], log.read_text(errors="replace"))):
        raise ValueError("Invalid NW6 sweep failure evidence")


def run(packet):
    from astropy.table import Table
    from netCDF4 import Dataset
    from tolteca_datamodels.toltec import open_toltec_kids
    from context import ACQUISITION, INPUTS, TARGET, WORK

    row, = [r for r in ACQUISITION if r["nw"] == 6]
    if TARGET not in RECHECK or row["archive"] is not None:
        raise ValueError("Unexpected NW6 preflight target")
    source = INPUTS/row["science_file"]
    tune = INPUTS/row["tune"]
    adapter = packet/"standard_tune_fit.py"
    release = Path(os.environ["BEAM_V3_RELEASE"])
    recipe = release/"tolteca/examples/tune_model_comparison/fit.yaml"
    if (sha(tune) != row["tune_sha256"] or tune.stat().st_size != row["tune_bytes"]
            or sha(adapter) != "2467ad3147d0875fca8e4aef4cc803ba835d91935703cc8a9a56f41345cef56a"
            or sha(recipe) != "e618b55dfe342253faf91b0dc7371bd3b0aed5d7832a0f411c2c4f2239b3a246"
            or (release/"revision.txt").read_text().strip() != "77740e04f0892ada6d24b0d307b8f0bddf554240"):
        raise ValueError("Unexpected NW6 sweep or V3 implementation")
    for path, scan in ((source, 2), (tune, 1)):
        with Dataset(path) as ds:
            keys = ("ObsNum", "SubObsNum", "ScanNum")
            def ids(prefix, fields):
                return tuple(int(ds["Header.Toltec."+prefix+k][...].item()) for k in fields)
            if ids("", (*keys, "RoachIndex")) != (TARGET, 0, scan, 6):
                raise ValueError(f"Wrong raw acquisition {path}")
            if scan == 2 and (ids("TargSweep", keys) != (TARGET, 0, 1)
                              or ds["Data.Toltec.Is"].shape[1] != row["science_channels"]):
                raise ValueError(f"Wrong science bank or tune link {source}")
    with open_toltec_kids(tune) as f:
        blocks = int(f.toltec_kids.block_index.meta.n_blocks)
        uid = f.toltec_kids.meta.uid_raw_obs
        if uid != f"tcs-{TARGET}-0-1" or blocks < 1:
            raise ValueError("Unexpected Tune identity")
    d = WORK/"nw6-preflight"
    d.mkdir()
    # As in the 497-sweep survey, these IDs label the Q-start report only.
    n = row["tune_channels"]
    Table(dict(nw=[6]*n, kids_tone=list(range(n)), uid=list(range(n)))).write(d/"seed.ecsv")
    log = d/"fit.log"
    with log.open("x") as stream:
        result = subprocess.run([sys.executable, "-Bu", str(adapter), str(tune), str(recipe),
                                 str(d/"seed.ecsv"), str(d), uid, str(blocks)],
                                env=dict(os.environ, DASK_SCHEDULER="processes", DASK_NUM_WORKERS="4"),
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode == 0:
        print(f"{TARGET} NW6 preflight succeeded. Keeping NW6 for standard V3.", flush=True)
        return
    if result.returncode != 1 or not known_failure(TARGET, 6, log.read_text(errors="replace")):
        raise ValueError(f"Unexpected NW6 fit failure. See {log}")
    # Only move this fresh attempt's links. No change to shared raw files or the survey.
    dest = WORK/"unavailable-inputs"
    dest.mkdir()
    rec = dict(obsnum=TARGET, nw=6, reason=REASON, channels=row["science_channels"],
               science_file=source.name, raw_sha256=sha(source), tune_sha256=row["tune_sha256"],
               tune=tune.name, log_sha256=sha(log), stage="before_admission")
    for link in (source, tune, tune.with_suffix(".txt")):
        if not link.is_symlink():
            raise ValueError(f"Expected private input link {link}")
        link.rename(dest/link.name)
    (WORK/"nw6-unavailable.json").write_text(json.dumps(rec,indent=2)+"\n")
    verify_unavailable(TARGET, ACQUISITION, WORK)
    print(f"{TARGET} NW6 unavailable before admission ({REASON}), continuing with remaining networks", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
