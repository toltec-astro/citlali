"""Observation-local paths and TolProj roster identity for a single Slurm attempt."""
import csv
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = Path("/work/toltec/commissioning2025-refactor/beammaps")
REFERENCE_PILOT = PROJECT / "pilot-137573"
TARGET = int(os.environ["CAMPAIGN_OBS"])
WORK = Path(os.environ["CAMPAIGN_RUN"]).resolve()
if (WORK.parent.parent.parent != PROJECT / "campaign/beam-batch-33" / ("run-" + HERE.name)
        or WORK.parent.parent.name != "observations" or WORK.parent.name != str(TARGET)
        or not WORK.name.startswith("attempt-")):
    raise ValueError(f"Unexpected observation work directory: {WORK}")
ROOT = WORK / "beammaps"
INPUTS = ROOT / "data"
OBS_FILES = HERE / "observations" / str(TARGET)
with (HERE / "reference/first-pass.csv").open() as stream:
    row, = [r for r in csv.DictReader(stream) if int(r["obsnum"]) == TARGET]
SOURCE = row["source"]
if SOURCE not in ("Neptune", "Uranus", "3c273", "3c279") or (row["source"], row["scan_route"], row["elevation_status"], row["map_occurrences"],
    row["linked_tune_obsnum"]) != (SOURCE, "raster_candidate", "at_or_above_40", f"{TARGET}.0.2", str(TARGET)):
    raise ValueError(f"Unsupported observation or acquisition: {row}")
READOUT_ONLY = str(TARGET) not in (HERE/"targets").read_text().splitlines()
BRACKETS = () if READOUT_ONLY else (int(row["pointing_before"]),int(row["pointing_after"]))
COHORT = row["cohort"]
import json
ACQUISITION = json.loads((OBS_FILES/"inventory.json").read_bytes())
NETWORKS = tuple(sorted(int(r["nw"]) for r in ACQUISITION))
if (WORK/"nw6-unavailable.json").exists():
    from nw6 import verify_unavailable
    verify_unavailable(TARGET, ACQUISITION, WORK)
    NETWORKS = tuple(n for n in NETWORKS if n != 6)
