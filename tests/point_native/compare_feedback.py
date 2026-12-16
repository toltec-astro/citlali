"""Open-loop comparison with the original, saved per-pass selector products."""
import io
import json
import math
from pathlib import Path
import subprocess
import sys

from astropy.io import fits
import numpy as np
from compare_saved import BANDS, LIMITS, digest, ellipse, read, require

STOPS = {
    "missing_core": "insufficient coverage within half a nominal FWHM of the centroid",
    "missing_quadrant": "insufficient coverage in a quadrant within one nominal FWHM of the centroid",
    "width_floor": "sigma does not strictly exceed 1.5 arcsec or lower width bound is active",
    "empty_candidate": "feedback candidate unavailable: empty candidate",
}


def compare(stream, directory, ref, cycle):
    tokens = stream.readline().decode("ascii").split()
    require(int(tokens[0]) == cycle, directory)
    status = tokens[1]
    half, row, col, boundary, n = map(int, tokens[2:7])
    snr = float(tokens[7])
    p = list(map(float, tokens[8:]))
    guard = ref["guard"]
    out = dict(native=status, original=ref["status"], map_sha=ref["map_sha256"],
               differences=[], cycle=cycle)
    diff = out["differences"]
    if status != "ready":
        if (ref["status"] != "stopped" or status not in STOPS
                or STOPS[status] != ref["cause"] or (status == "empty_candidate") != guard["accepted"]):
            diff.append("stop")
        return out
    side = 2*half+1
    def plane(dtype):
        size = np.dtype(dtype).itemsize
        return np.frombuffer(stream.read(side*side*size), dtype=dtype).reshape(side, side)
    valid = plane(np.uint8)
    admitted = plane(np.uint8)
    signal = plane(np.float64)
    neighbors = np.frombuffer(stream.read(n*16), dtype=np.float64).reshape(n, 2)
    if ref["status"] != "ready":
        diff.append("should_stop")
        return out
    model = directory / "candidate.fits"
    require(digest(model) == ref["model_sha256"], model)
    with fits.open(model, memmap=False) as hdus:
        a = hdus["ADMITTED"].data
        v = hdus["VALID"].data
        b = hdus["CANDIDATE"].data
    out.update(model_sha=ref["model_sha256"], pixels=int(a.sum()), valid=int(v.sum()),
               boundary=boundary, unsupported_neighbors=n)
    expected = ref["candidate_summary"]
    if [row, col] != expected["anchor_row_column"]:
        diff.append("anchor")
    if boundary != expected["boundary_contact"]:
        diff.append("boundary")
    desired = np.array(ref.get("unsupported_neighbor_offsets_arcsec", [])).reshape(-1, 2)
    if not np.array_equal(neighbors, desired):
        diff.append("neighbors")
    if not np.array_equal(admitted, a):
        diff.append("admitted")
    if not np.array_equal(valid, v) or not np.array_equal(np.isnan(signal), np.isnan(b)):
        diff.append("support")
    if np.any(signal[(v != 0) & (a == 0)] != 0):
        diff.append("zero")
    params = guard["accepted_parameters"]
    out["relative_brightness"] = float(np.nanmax(np.abs(signal-b))) / params[0]
    out["relative_snr"] = abs(snr/guard["SNR_A"]-1)
    out["relative_amplitude"] = abs(p[0]/params[0]-1)
    out["relative_noise"] = abs(p[0]/snr/guard["sigma_A"]-1)
    out["width_arcsec"] = math.sqrt(8*math.log(2))*max(
        abs(x-y) for x, y in zip(sorted(p[3:5]), sorted(params[3:5]), strict=True))
    out["position_arcsec"] = math.dist(p[1:3], params[1:3])
    out["relative_shape"] = math.dist(ellipse(p), ellipse(params))/max(params[3:5])
    for k in ["relative_brightness", "relative_snr", "position_arcsec", "relative_shape",
              "relative_amplitude", "relative_noise", "width_arcsec"]:
        if not out[k] <= LIMITS.get(k, 1e-5):
            diff.append(k)
    return out


def main(binary, root, output):
    rows = []
    for suite in ("point_bright_mac", "point_replay_mac"):
        for work in sorted((root/suite).glob("*/results/*/reduced/redu00/.point-work")):
            for band in BANDS:
                refs = sorted(work.glob(f"weighted-*/feedback-{band}/feedback.json"))
                if not refs:
                    continue
                directories = [f.parent.parent/"products"/band for f in refs]
                stream = io.BytesIO(subprocess.check_output([binary.resolve(), *directories]))
                first = read(refs[0])
                for i, (d, f) in enumerate(zip(directories, refs, strict=True)):
                    r = read(f)
                    require(r["threshold"] == 3 and r["gain"] == 1 and r["replacement"] is True
                            and r["feedback_domain_radius_arcsec"] == 40, f)
                    require(digest(d/"map.fits") == r["map_sha256"] and
                            digest(d/"bundle.yaml") == r["input_bundle_sha256"] and
                            r["initial_map_sha256"] == first["map_sha256"] and r["array"] == band
                            and r["observation"] == first["observation"] and
                            r["frozen_health_identity"] == first["frozen_health_identity"], f)
                    row = compare(stream, f.parent, r, i)
                    row.update(arm=str(work.relative_to(root)), band=band, obs=r["observation"])
                    rows.append(row)
                require(not stream.read(), work)
    failed = [r for r in rows if r["differences"]]
    ready = [r for r in rows if r["original"] == "ready"]
    with output.open("x") as f:
        json.dump(dict(binary=digest(binary), rows=rows), f, allow_nan=False, indent=2)
    print(len(rows), "selections", len(set(r["arm"] for r in rows)), "runs",
          len(set(r["obs"] for r in rows)), "observations", len(ready), "ready",
          len(rows)-len(ready), "stops", len(failed), "divergent")
    for k in ("relative_brightness", "relative_snr", "position_arcsec", "relative_shape"):
        print(k, max((r[k] for r in ready if k in r), default=None))
    for k in ("boundary", "unsupported_neighbors", "pixels", "valid"):
        print(k, sum(int(r.get(k, 0) > 0) if k in ("boundary", "unsupported_neighbors")
                     else r.get(k, 0) for r in ready))
    for r in failed[:6]:
        print(r["obs"], r["band"], r["cycle"], r["differences"], r["native"])
    require((len(rows), len(ready)) == (984, 977) and not failed, "incomplete or divergent")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
