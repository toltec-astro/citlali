"""Owner-run POINT survey input checks. No reductions or network access."""
import csv
from pathlib import Path

import netCDF4
import numpy as np

from point_recipe import REPAIRS, TEL, environment, need, read, sha, telescope


def check(packet, directory):
    """Check all selections against the original roster and four real clocks."""
    need(sha(packet / "MANIFEST") == "b6781ca51d643fc82fdab8da80203feeb14ae7abd01462a73ec9204d55c11208",
         "Unexpected survey")
    hashes = {name: h for h, name in (line.split(maxsplit=1)
              for line in (packet / "MANIFEST").read_text().splitlines())}

    def checked(name):
        path = packet / name
        need(sha(path) == hashes[name], name)
        return path

    with checked("roster.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    need(len(rows) == len({r["obsnum"] for r in rows}) == 72, "Incomplete survey roster")
    planets, repaired = [], []
    for row in rows:
        obs = int(row["obsnum"])
        item = read(checked(f"observations/{obs}.json"))
        need(item["obsnum"] == obs and item["source"] == row["source"], obs)
        inherited = {"CITLALI_POINT_BRIGHT_OBS": "1", "CITLALI_POINT_BRIGHT_TRIAL": "spatial",
                     "BEAM_POINTING_LOOKUP_OFFSET_US": "16384", "POINT_WINDOW_AUDIT": "stale"}
        env = environment(item, inherited)
        need(env["CITLALI_POINT_REENTRY"] == "paired-v1" and
             "POINT_WINDOW_AUDIT" not in env and "BEAM_POINTING_LOOKUP_OFFSET_US" not in env, obs)
        if row["source"] in ("Uranus", "Neptune"):
            need(env["CITLALI_POINT_BRIGHT_TRIAL"] == "optical" and
                 env["CITLALI_POINT_BRIGHT_OBS"] == str(obs), obs)
            planets.append(obs)
        else:
            need(not any(k.startswith("CITLALI_POINT_BRIGHT") for k in env), obs)
        if obs not in REPAIRS:
            continue
        record, = [x for x in item["acquisition"]["data_items"] if x["meta"]["interface"] == "lmt"]
        original = checked("telescope/" + Path(record["filepath"]).name)
        out = directory / str(obs)
        out.mkdir()
        target = out / original.name
        lo, hi, expected = REPAIRS[obs]
        t = telescope(obs, original, target)
        with netCDF4.Dataset(original) as src:
            u = np.asarray(src[TEL][:])
            need(np.array_equal(t[:lo], u[:lo]), "Clock prefix changed")
            if hi is None:
                need(len(t) == lo == len(u)-144, "Unanchored rows were retained")
            else:
                need(np.array_equal(t[hi:], u[hi:]) and len(t) == len(u), "Clock suffix changed")
                need(np.max(abs(np.diff(t[lo-1:hi+1])-.020)) < .0001, "Wrong cadence inside repair")
        need(sha(original) == expected, "Original telescope changed")
        repaired.append(obs)

    need(len(planets) == 22 and set(repaired) == set(REPAIRS) and 131228 not in planets + repaired,
         "Unexpected treatment assignment")
    other, = (packet / "telescope").glob("*_131228_*.nc")
    try:
        telescope(129686, other, directory / "wrong.nc")
    except ValueError as error:
        need(str(error) == "Telescope identity differs", error)
    else:
        raise ValueError("Wrong telescope file was accepted")
    return dict(observations=len(rows), planets=planets, repaired=repaired, wrong_file_rejected=True)
