"""Owner-run saved-map replay of POINT 137574 and controlled holes on its 2 mm map."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from configured_map_frames import learner_header, validate_frame
from configured_point_table import ARRAYS, publish_pointing_table
from inspect_forward_map import digest, require
from point_additive import NoiseRequest, learn
from point_additive_diagnostics import save_json
from point_empirical import coordinates, patch, source_patch
from point_expected import MASKED_METHOD, measure_expected, source_coverage
from point_fruit_diagnostics import load
from point_reference import measure_forward


# Collected Unity products.sha256, run-0a1368df839eeae6.
RUN_SHA = "23ce55bf894f59effb0ed19031b9faf191a574c6a52ec8bb2e370237c0f4a1a9"
OBS = 137574
CONTROL = "a2000"


def summarize(guard):
    return {key: guard.get(key) for key in (
        "method", "status", "cause", "accepted_centroid_tangent_arcsec", "sigma_A",
        "SNR_A", "optimizer_calls", "support_check",
    )}


def bound_maps(run):
    receipt = run / "receipts/RUN.json"
    require(digest(receipt) == RUN_SHA, "wrong 137574 parent RUN.json")
    record = json.loads(receipt.read_text())
    require(record["inputs"]["observation"] == OBS and record["status"] == "completed"
            and record["final_cycle"] == 0 and len(record["feedback"]["cycles"]) == 1,
            "expected the completed M0-only parent")
    selection = record["feedback"]["cycles"][0]["source_selection"]
    paths = {}
    for product in record["products"]:
        band = product["array"]
        path = run / "map-review" / product["map"]
        require(band not in paths and product["observation"] == OBS
                and product["frame"] == "delta-source-AltAz" and product["native_cycle_index"] == 0
                and digest(path) == product["sha256"] == selection[band]["initial_map_sha256"]
                == selection[band]["map_sha256"], f"wrong input for {band}: {path}")
        paths[band] = path
    require(set(paths) == set(ARRAYS), "three verified final bands are required")
    return record, paths


def strip_control_passed(guard, core_supported_at_reference):
    """A known missing core must yield no pointing from a completed fit attempt."""
    if core_supported_at_reference != 0 or guard["status"] != "failed" or not guard["complete"]:
        return False
    if guard["accepted"] or guard["optimizer_calls"] != 1 or any(
        guard.get(key) is not None
        for key in ("accepted_parameters", "accepted_centroid_tangent_arcsec", "pointing_correction",
                    "sigma_A", "SNR_A")
    ):
        return False
    diagnostic = guard.get("diagnostic") or {}
    radius = diagnostic.get("centroid_radius_arcsec")
    if not (diagnostic.get("converged") and diagnostic.get("finite")
            and radius is not None and np.isfinite(radius) and radius >= 0):
        return False
    if radius > 20.:
        return guard["cause"] == "centroid outside expected-source 20 arcsec disk"
    return guard["cause"] in (
        "insufficient coverage within half a nominal FWHM of the centroid",
        "insufficient coverage in a quadrant within one nominal FWHM of the centroid",
    )


def masked_controls(path, reference):
    """Freeze the unmodified 2 mm map's C0 for each change of pixel support."""
    if not reference["accepted"]:
        return {"baseline": {"outcome": "inconclusive", "cause": reference["cause"]}}
    full, native = load(path)
    validate_frame(native, celestial=False)
    header = learner_header(native)
    data, valid, coverage = full["PRIMARY"], full["SCI_SUPPORT"].astype(bool), full["NORMALIZATION"]
    signal, support, _, stamp, half = source_patch(data, valid, coverage, header)
    cx, cy = reference["accepted_centroid_tangent_arcsec"]
    beam = native["NOMBFWHM"]
    model = learn(data, coverage, valid, header, reference["accepted_parameters"],
                  NoiseRequest(mask_fwhm=4., high_coverage_usable=True),
                  stamp_size=max(49, max(signal.shape)))
    col = int(round(header["CRPIX1"] - 1))
    row = int(round(header["CRPIX2"] - 1))
    scale = patch(model["scale"], row, col, half)
    x, y = coordinates(signal.shape, stamp)
    radius = np.hypot(x, y)
    distance = np.hypot(x-cx, y-cy)
    disk = radius <= 40.
    require(support[disk].all(), "selected a2000 control lacks its original full disk")

    def two_nearest(metric, eligible):
        indices = np.flatnonzero(eligible)
        require(indices.size >= 2, "two control pixels unavailable")
        chosen = indices[np.argsort(metric.flat[indices], kind="stable")[:2]]
        mask = np.zeros(signal.shape, dtype=bool)
        mask.flat[chosen] = True
        return mask

    cases = {
        "two_nearest_source": two_nearest(distance, disk),
        "two_near_disk_edge": two_nearest(np.hypot(x+38., y), disk & (radius >= 36.)),
        "missing_strip": (abs(x-cx) <= 0.65*beam) & (abs(y-cy) <= 2.*beam),
        "missing_positive_az_side": (x >= cx) & (distance <= 2.*beam),
    }
    results = {}
    fixed = SimpleNamespace(header=stamp, beam=beam)
    for name, removed in cases.items():
        use = support & ~removed
        guard = measure_expected(np.where(use, signal, np.nan), use, fixed, scale, model["psd"],
                                 masked_support=True)
        result = summarize(guard)
        result["removed_disk_pixels"] = int((removed & disk & support).sum())
        if guard["accepted"]:
            offset = np.asarray(guard["accepted_centroid_tangent_arcsec"]) - [cx, cy]
            result["centroid_change_arcsec"] = float(np.linalg.norm(offset))
        if name.startswith("two_"):
            # Descriptive replay target: less than half of this map's 2 arcsec pixel.
            passed = guard["accepted"] and result["centroid_change_arcsec"] <= 1.
        elif name == "missing_strip":
            # Use the intact centroid only to verify what the injected strip removed.
            # The masked fit above uses its own seed, geometry and covariance.
            before = reference["support_check"]["core_supported"]
            after = source_coverage(x, y, disk & use, (cx, cy), beam, stamp)["core_supported"]
            result.update(reference_centroid_arcsec=[cx, cy], core_pixels_before=before,
                          core_pixels_after=after, fitted_radius_arcsec=(
                              guard.get("diagnostic") or {}).get("centroid_radius_arcsec"))
            passed = before > 0 and strip_control_passed(guard, after)
        else:
            passed = guard["complete"] and not guard["accepted"] and (
                "support" in str(guard["cause"]).lower() or "coverage" in str(guard["cause"]).lower()
            )
        result["outcome"] = "pass" if passed else "review"
        results[name] = result

    # Preselected off-source locations. Recenter only the test aperture, carry
    # the local C0 scale and original spatial correlation model to each patch.
    for az, el in ((-60., 40.), (60., 40.)):
        name = f"off_source_{az:+g}_{el:+g}"
        local = header.copy()
        local["CRPIX1"] += az/(3600.*header["CDELT1"])
        local["CRPIX2"] += el/(3600.*header["CDELT2"])
        try:
            sky, ok, _, sh, h = source_patch(data, valid, coverage, local)
        except ValueError as exc:
            results[name] = {"outcome": "inconclusive", "cause": str(exc)}
            continue
        sky_scale = patch(model["scale"], int(round(local["CRPIX2"]-1)),
                          int(round(local["CRPIX1"]-1)), h)
        guard = measure_expected(sky, ok, SimpleNamespace(header=sh, beam=beam), sky_scale,
                                 model["psd"], masked_support=True)
        result = summarize(guard)
        cause = str(guard["cause"]).lower()
        if guard["accepted"]:
            result["outcome"] = "review"
        elif not guard["complete"] or "support" in cause or "coverage" in cause:
            result["outcome"] = "inconclusive"
        else:
            result["outcome"] = "pass"
        results[name] = result
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="collected parent run directory")
    parser.add_argument("--output", type=Path, required=True, help="fresh review directory")
    args = parser.parse_args()
    record, paths = bound_maps(args.run)
    args.output.mkdir(parents=True, exist_ok=False)
    selection = record["feedback"]["cycles"][0]["source_selection"]
    guards = {band: measure_forward(paths[band]) for band in ARRAYS}
    require(all(guard["method"] == MASKED_METHOD for guard in guards.values()),
            "final FITS measurements did not use the proposed POINT method")
    controls = {}
    for band in ("a1100", CONTROL):
        original, new = selection[band]["guard"], guards[band]
        # The original M0 and published maps have the same bytes. Compare the
        # guard's measured position and conditional amplitude S/N across hosts.
        same = (original["accepted"] and new["accepted"]
                and np.allclose(original["accepted_centroid_tangent_arcsec"],
                                new["accepted_centroid_tangent_arcsec"], rtol=0, atol=1e-4)
                and np.isclose(original["SNR_A"], new["SNR_A"], rtol=1e-5, atol=1e-6))
        controls["full_disk_"+band] = {"outcome": "pass" if same else "review",
                                       "original": summarize(original), "replay": summarize(new)}
    controls.update(masked_controls(paths[CONTROL], guards[CONTROL]))
    table_dir = args.output / "saved-map-table"
    table_dir.mkdir()
    table = publish_pointing_table(table_dir, OBS, guards, record["products"],
                                   record["inputs"]["pointing_metadata"])
    controls_passed = all(case["outcome"] == "pass" for case in controls.values())
    results = dict(observation=OBS, parent_run_sha256=RUN_SHA, parent_final_cycle=0,
                   saved_map_table=table, controls=controls, controls_passed=controls_passed, fits=guards,
                   scope="Saved-map review only. No native processing, feedback applications or registration.")
    output = args.output / "review.json"
    save_json(output, results)
    for band, guard in guards.items():
        print(f"{band}: {guard['status']}; S/N={guard['SNR_A']}; "
              f"Az/El={guard['accepted_centroid_tangent_arcsec']}; cause={guard['cause']}")
    for name, result in controls.items():
        print(f"control {name}: {result['outcome']}")
        if name == "missing_strip":
            print(f"  core pixels {result['core_pixels_before']} -> {result['core_pixels_after']}; "
                  f"fitted radius (arcsec)={result['fitted_radius_arcsec']}; cause={result['cause']}")
    print(f"Saved-map table: {table['status']}, pointing_eligible={table['pointing_eligible']}, "
          f"reason={table['cause']}. Outputs: {output}")
    print(f"All controls passed: {controls_passed}. The parent bracket remains unregistered.")


if __name__ == "__main__":
    main()
