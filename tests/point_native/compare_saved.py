"""Read-only verification of final POINT maps against saved reference fits.

Diagnostics only. No pipeline imports. No result can feed a reduction.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

BANDS = ("a1100", "a1400", "a2000")
# Engineering comparisons on fixed input maps, not scientific selection cuts.
LIMITS = dict(position_arcsec=1e-4, width_arcsec=1e-4, relative_amplitude=1e-5,
              relative_noise=1e-5, relative_snr=1e-5, relative_background_to_peak=1e-5,
              relative_shape=1e-5)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def reference_rows(directory, obs):
    table = read(directory / "point-table.json")
    path = directory / f"ppt_successor_pointing_{obs}_citlali.ecsv"
    require(table["observation"] == obs and table["pointing_eligible"] is True
            and table["measurements_are_corrections"] is False
            and path.name == table["table"] and digest(path) == table["sha256"], path)
    lines = [s.split() for s in path.read_text().splitlines() if s and not s.startswith("#")]
    require(lines.pop(0) == "array amp amp_err x_t x_t_err y_t y_t_err".split(), path)
    sources = {s["array"]: s["sha256"] for s in table["source_products"]}
    result = {}
    for i, (band, fields) in enumerate(zip(BANDS, lines, strict=True)):
        index, amp, da, x, dx, y, dy = map(float, fields)
        require(i == index and all(map(math.isnan, [da, dx, dy])), path)
        result[band] = (sources[band], [amp, x, y])
    return result


def inventory(root, replay, original, receipt):
    seen = set()
    for directory in sorted(root.glob("attempts/*/*/review")) + [replay]:
        inputs = list(directory.glob("toltec_point_*_successor.fits"))
        if not inputs:
            require(directory != replay and not list(directory.glob("point-fit-*.json")), directory)
            continue
        require(len(inputs) == 3, directory)
        obs = read(directory / "point-table.json")["observation"]
        rows = reference_rows(directory, obs)
        for band in BANDS:
            fit = read(directory / f"point-fit-{band}.json")
            require(fit["observation"] == obs, directory)
            path = directory / f"toltec_point_{obs}_{band}_successor.fits"
            key = f"{obs}/{band}"
            require(fit["array"] == band and fit["map"] == path.name and key not in seen, key)
            require(digest(path) == fit["map_sha256"] == rows[band][0], path)
            seen.add(key)
            yield key, path, fit["guard"], rows[band][1]
    old = read(receipt)
    require(old["observation"] == 137574 and old["controls_passed"], receipt)
    rows = reference_rows(receipt.parent / "saved-map-table", 137574)
    for item in old["saved_map_table"]["source_products"]:
        band = item["array"]
        path = original / item["map"]
        require(digest(path) == item["sha256"] == rows[band][0], path)
        yield "137574-masked/" + band, path, old["fits"][band], rows[band][1]


def ellipse(p):
    # Invariant to angle wrapping and to interchanging the two sigma axes.
    a, b, t = p[3:6]
    d = (a - b) / 2
    return ((a + b) / 2, d * math.cos(2*t), d * math.sin(2*t))


def compare(key, path, guard, row, line):
    tokens = line.split()
    require(len(tokens) in (30, 33) and key.split("/")[1] == tokens[0], key)
    require(guard["method"] == "POINT-EXPECTED-masked-support-v1" and guard["accepted"], key)
    count, core, rank, evaluations, *quadrants = map(int, tokens[2:14])
    result = dict(key=key, sha256=digest(path), decision=tokens[1], pixels=count,
                  evaluations=evaluations, errors={}, differences=[])
    checks = guard["support_check"]
    if tokens[1] != guard["status"]:
        result["differences"].append("disposition")
        return result
    if [count, core, rank, *quadrants] != [
        guard["fit_pixels"], checks["core_supported"], guard["amplitude_sensitivity"]["rank"],
        *checks["quadrant_pixels"], *checks["quadrant_supported"]
    ]:
        result["differences"].append("support_or_rank")
    seed = list(map(float, tokens[14:21]))
    if not all(math.isclose(x, y, abs_tol=1e-12, rel_tol=1e-13)
               for x, y in zip(seed, guard["diagnostic"]["initial"], strict=True)):
        result["differences"].append("seed")
    p = list(map(float, tokens[21:28]))
    noise, snr = map(float, tokens[28:30])
    ref = guard["accepted_parameters"]
    require(ref[:3] == row and list(map(float, tokens[30:])) == p[:3], key)
    require(all(map(math.isfinite, p + [noise, snr])), key)
    result.update(parameters=p, reference=ref, sigma=noise, snr=snr)
    errors = dict(position_arcsec=math.dist(p[1:3], ref[1:3]),
                  width_arcsec=math.sqrt(8*math.log(2)) * max(abs(x-y) for x, y in
                      zip(sorted(p[3:5]), sorted(ref[3:5]))),
                  relative_amplitude=abs(p[0]/ref[0]-1),
                  relative_noise=abs(noise/guard["sigma_A"]-1),
                  relative_snr=abs(snr/guard["SNR_A"]-1),
                  relative_background_to_peak=abs(p[6]-ref[6])/ref[0],
                  relative_shape=math.dist(ellipse(p), ellipse(ref))/max(ref[3:5]))
    result["errors"] = errors
    result["differences"].extend(k for k, v in errors.items() if v > LIMITS[k])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "survey", "replay", "original", "receipt", "output"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    inputs = list(inventory(a.survey, a.replay, a.original, a.receipt))
    require(len(inputs) == 204 and len({item[0] for item in inputs}) == 204, "incomplete roster")
    command = [str(a.binary.resolve())] + [str(item[1]) for item in inputs]
    output = subprocess.check_output(command, text=True)
    rows = [compare(*item, line) for item, line in zip(inputs, output.splitlines(), strict=True)]
    bad = [r["key"] for r in rows if r["differences"]]
    report = dict(binary=digest(a.binary), limits=LIMITS, failed=bad, rows=rows)
    with a.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(len(rows), "maps,", len(bad), "differences above limits", bad[:10])
    for k in LIMITS:
        print(k, max(((r["errors"][k], r["key"]) for r in rows if r["errors"]), default=None))
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
