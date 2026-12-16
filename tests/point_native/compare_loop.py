"""Compare live full-trajectory products independently of either controller."""

from pathlib import Path
import json
import subprocess
import sys
import tempfile

import numpy as np
import yaml
from astropy.io import fits
from astropy.table import Table
from compare_saved import BANDS, digest, read, require, LIMITS


def load(path):
    return yaml.load(path.read_bytes(), Loader=yaml.CSafeLoader)


def networks(work):
    # A fresh reduction embeds its own output directory into the effective
    # config, hence also its processing request, scan generation and plan.
    # Authenticate these links in each arm before comparing the actual inputs.
    inputs = work / "inputs"
    config = inputs / "effective-point.yaml"
    effective = load(config)
    require(effective["runtime"].pop("output_dir") == str(work.parents[1]), config)
    processing = inputs / "processing-request.json"
    request = read(processing)
    require(request.pop("effective_config_sha256") == digest(config), processing)
    rows = load(work / "upstream/products/observation-receipt.yaml")["networks"]
    cohort = []
    for r in rows:
        p = inputs / f"network{r['network']}-input.json"
        data = read(p)
        for obj, k, path in [
            (data, "effective_config", config),
            (data["decision_apply"], "processing_request", processing),
            (data, "ast_acceptance", inputs / "ast-source-binding.json"),
        ]:
            require(obj.pop(k) == {"path": str(path), "sha256": digest(path)}, (p, k))
        cohort.append(
            (r["network"], r["channels"], r["native_time_sha256"], r["original_parent"], data)
        )
    # Each serialized binding is authenticated above. Different JSON writers
    # may vary in whitespace and key order.
    return cohort, effective, request, read(inputs / "ast-source-binding.json")


def discrete(plan):
    fields = (
        "network",
        "scan",
        "rank",
        "converged",
        "stopping_reason",
        "retained_samples",
        "window_support",
        "health_retained_without_map_weight",
    )
    segments = []
    for s in plan["segments"]:
        if "mapped_windows" not in s:
            require(s["retained_samples"] == 0, s["identity"])
        # A nonconverged, excluded segment may have no windows. Keep that
        # distinct from a populated list, and compare individual exclusions.
        details = [
            {
                k: v
                for k, v in d.items()
                if k
                not in (
                    "reference_variance",
                    "remaining_variance",
                    "cleaning_coefficient",
                    "map_coefficient",
                )
            }
            for d in s.get("detector_details", [])
        ]
        segments.append(([s[k] for k in fields], s.get("mapped_windows"), details))
    return [plan["contributing_channels"], segments]


def compare_image(a, b, model=False):
    planes = (
        ("CANDIDATE", "VALID", "ADMITTED")
        if model
        else ("PRIMARY", "NUMERATOR", "NORMALIZATION", "HITS", "NORM_SUPPORT", "SCI_SUPPORT")
    )
    errors = {}
    with fits.open(a, memmap=False) as x, fits.open(b, memmap=False) as y:
        for key in planes:
            m, n = x[key], y[key]
            for k in (
                "CDELT1",
                "CDELT2",
                "CRPIX1",
                "CRPIX2",
                "CRVAL1",
                "CRVAL2",
                "ARRAY",
                "CTYPE1",
                "CTYPE2",
                "CUNIT1",
                "CUNIT2",
                "BUNIT",
                "ASTFRAME",
            ):
                require(m.header[k] == n.header[k], (a, k))
            for h in (m, n):
                require(h.verify_checksum() == 1 and h.verify_datasum() == 1, a)
            u, v = m.data, n.data
            require(u.shape == v.shape and u.dtype == v.dtype, (a, key))
            if u.dtype.kind != "f":
                errors[key] = int(np.count_nonzero(u != v))
                continue
            require(
                np.array_equal(np.isfinite(u), np.isfinite(v))
                and np.array_equal(np.isnan(u), np.isnan(v)),
                (a, key),
            )
            delta = float(np.nanmax(np.abs(u - v)))
            scale = float(np.nanmax(np.abs(u)))
            errors[key] = dict(
                max_abs=delta,
                fraction=delta / (scale or 1.0),
                changed=int(np.count_nonzero(np.isfinite(u) & (u != v))),
            )
    return errors


def table(raw, obs):
    status = read(raw / "point-table.json")
    require(status["pointing_eligible"] and status["status"] == "published", raw)
    p = raw / status["table"]
    require(digest(p) == status["sha256"], p)
    t = Table.read(p)
    products = t.meta.pop("source_products")
    require([row["array"] for row in products] == list(BANDS), p)
    for row in products:
        require(digest(raw / row["map"]) == row["sha256"], row)
    require(len(t) == 3 and t.meta["obsnum"] == int(obs), p)
    return t


def independent_table(binary, out, live, raw, obs, reference):
    # Only the input metadata, measured map and product binding go to
    # the separate native publisher. The launcher fits are never its inputs.
    meta = read(live / "RUN.json")["inputs"]["pointing_metadata"]
    require(meta["status"] == "available" and meta["meta"]["obsnum"] == int(obs), obs)
    tel = meta["telescope"]
    require(digest(Path(tel["path"])) == tel["sha256"], tel)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d = Path(tmp)
        (d / "point.yaml").symlink_to((live.parents[1] / "point.yaml").resolve())
        (d / "recipe.json").write_text(
            json.dumps(dict(observation=int(obs), telescope_sha256=tel["sha256"]))
        )
        (d / "run-summary.json").write_text(json.dumps(dict(inputs=meta["meta"])))
        for band in BANDS:
            for file in [raw / f"point-product-{band}.json", next(raw.glob(f"*{band}*.fits"))]:
                (d / file.name).symlink_to(file.resolve())
        subprocess.run([binary.resolve(), out, d], check=True)
    new = read(out / obs / "point-table.json")
    old = read(raw / "point-table.json")
    path = out / obs / new["table"]
    require(new.pop("sha256") == digest(path), path)
    old.pop("sha256")
    require(old == new, "native decision differs")
    native = Table.read(path)
    published = Table.read(raw / old["table"])
    require(native.meta == published.meta and native.colnames == reference.colnames, obs)
    for k in native.colnames:
        require(native[k].unit == reference[k].unit and native[k].dtype == reference[k].dtype, k)
        if k not in ("amp", "x_t", "y_t"):
            require(np.array_equal(native[k], reference[k], equal_nan=True), k)
    distance = float(
        np.max(np.hypot(native["x_t"] - reference["x_t"], native["y_t"] - reference["y_t"]))
    )
    amplitude = float(np.max(abs(native["amp"] / reference["amp"] - 1)))
    require(
        distance <= LIMITS["position_arcsec"] and amplitude <= LIMITS["relative_amplitude"], obs
    )
    return dict(position_arcsec=distance, relative_amplitude=amplitude, binary=digest(binary))


def main(left, right, out, table_binary, *, prior_driver=None):
    times = [read(r / "timing.json") for r in (left, right)]
    prep_only = (times[0].get("rtc") == "repeat-full" and times[1].get("rtc") == "defaults"
                 and times[1]["controller"] == "reference")
    require(
        times[0]["controller"] == (prior_driver or "reference")
        and (prep_only or times[1]["controller"] != "reference"),
        "expected matched reference and native arms",
    )
    if times[1]["controller"] == "standalone":
        require(times[0]["obs"] == times[1]["obs"], "observation")
        original = (left / "point.yaml").read_text()
        require(original.count(str(left / "reduced")) == 1 and
                original.replace(str(left / "reduced"), str(right / "reduced")) ==
                (right / "point.yaml").read_text(), "requested configuration")
        require(times[1]["config_sha"] == digest(right / "point.yaml"), right)
    else:
        for k in ("obs", "binary", "source", "config_sha", "launcher"):
            require(times[0][k] == times[1][k], k)
    obs = times[0]["obs"]
    reduction = [p / "reduced/redu00" for p in (left, right)]
    work = [p / ".point-work" for p in reduction]
    runs = [read(p / "RUN.json") for p in reduction]
    problems = []

    def match(condition, label):
        if not condition:
            problems.append(label)

    n, m = map(networks, work)
    match(
        n == m and len(n[0]) == {"131228": 12, "143121": 11, "123426": 12}[obs],
        "network inputs / native times"
    )
    health = [read(p / "detector-health.json") for p in reduction]
    match(health[0] == health[1], "detector health")
    require(all(r["status"] == "completed" for r in runs), "unverified execution")
    end = [(r["final_cycle"], r["feedback"]["stopping_reason"]) for r in runs]
    require(end[0] == end[1] == (9, "fixed_budget_completed"), end)
    rows = []
    for cycle in range(10):
        paths = [w / f"weighted-{cycle:02}" for w in work]
        for w, p in zip(work, paths):
            bound = w / f"{p.name}-request.json"
            req = read(bound)
            receipt = load(p / "products/cycle.yaml")
            execution = load(p / "products/execution.yaml")
            require(
                execution["effective_workers"] == 6
                and execution["cal_channel_transport"] == "observation-memory"
                and execution["health_generation_sha256"] == req["health"]["sha256"]
                and receipt["frozen_health_identity"] == "sha256:" + req["health"]["sha256"],
                p,
            )
            require(
                receipt["request_sha256"] == digest(bound) and int(req["cycle_index"]) == cycle, p
            )
            require(set(req["models"]) == (set(BANDS) if cycle else set()), p)
            for band, handles in req["models"].items():
                previous = w / f"weighted-{cycle - 1:02}"
                for k, expected in [
                    ("candidate", previous / f"feedback-{band}/candidate.fits"),
                    ("feedback", previous / f"feedback-{band}/feedback.json"),
                    ("bundle", previous / "products" / band / "bundle.yaml"),
                ]:
                    require(
                        Path(handles[k]["path"]).samefile(expected)
                        and handles[k]["sha256"] == digest(expected),
                        expected,
                    )
        for band in BANDS:
            key = f"M{cycle}/{band}"
            row = dict(key=key)
            maps = [p / "products" / band for p in paths]
            for d in maps:
                bundle = load(d / "bundle.yaml")
                require(
                    bundle["cycle_index"] == cycle
                    and bundle["array"] == band
                    and bundle["observation"] == f"obs:{obs}_0_2"
                    and all(
                        digest(d / name) == bundle["files"][name]
                        for name in ("map.fits", "plan.yaml")
                    ),
                    d,
                )
            plans = [load(d / "plan.yaml") for d in maps]
            match(discrete(plans[0]) == discrete(plans[1]), key + "/detectors or windows")
            row["maps"] = compare_image(*(d / "map.fits" for d in maps))
            if not cycle or prep_only:
                match(
                    all(v["changed"] == 0 for v in row["maps"].values() if isinstance(v, dict)),
                    key + "/different map",
                )
            if cycle < 9:
                dirs = [p / ("feedback-" + band) for p in paths]
                old, new = [read(d / "feedback.json") for d in dirs]
                for k in ("anchor_row_column", "boundary_contact"):
                    match(old["candidate_summary"][k] == new["candidate_summary"][k], key + "/" + k)
                match(
                    old.get("unsupported_neighbor_offsets_arcsec", [])
                    == new.get("unsupported_neighbor_offsets_arcsec", []),
                    key + "/unsupported",
                )
                for d, p, r in zip(dirs, maps, (old, new)):
                    require(
                        r["status"] == "ready"
                        and digest(d / "candidate.fits") == r["model_sha256"]
                        and digest(p / "map.fits") == r["map_sha256"],
                        key,
                    )
                row["model"] = compare_image(*(d / "candidate.fits" for d in dirs), model=True)
                if prep_only:
                    match(all(v["changed"] == 0 for v in row["model"].values()
                              if isinstance(v, dict)), key + "/different feedback")
            for group in ("maps", "model"):
                for k, x in row.get(group, {}).items():
                    match(x["fraction"] <= 1e-5 if isinstance(x, dict) else x == 0, key + "/" + k)
            rows.append(row)
    raw = [d / obs / "raw" for d in reduction]
    a, b = [table(d, obs) for d in raw]
    match(a.meta == b.meta and a.colnames == b.colnames, "table metadata")
    for k in a.colnames:
        match(a[k].unit == b[k].unit, k + " unit")
        if prep_only or k not in ("amp", "x_t", "y_t"):
            match(np.array_equal(a[k], b[k], equal_nan=True), k)
    fit = []
    for i, band in enumerate(BANDS):
        x, y = [read(p / f"point-fit-{band}.json")["guard"] for p in raw]
        match(x["accepted"] and y["accepted"] and x["fit_pixels"] == y["fit_pixels"], band + " fit")
        for p, w in zip(raw, work):
            require(
                digest(next(p.glob(f"*{band}*.fits")))
                == digest(w / "weighted-09/products" / band / "map.fits"),
                band,
            )
        metrics = dict(
            position_arcsec=float(np.hypot(a["x_t"][i] - b["x_t"][i], a["y_t"][i] - b["y_t"][i])),
            relative_amplitude=float(abs(b["amp"][i] / a["amp"][i] - 1)),
            width_arcsec=2.354820045
            * max(
                abs(j - k)
                for j, k in zip(
                    sorted(x["accepted_parameters"][3:5]), sorted(y["accepted_parameters"][3:5])
                )
            ),
            relative_snr=abs(y["SNR_A"] / x["SNR_A"] - 1),
        )
        for k, v in metrics.items():
            match(v <= LIMITS[k], band + "/" + k)
        fit.append(dict(band=band, **metrics))
    native = independent_table(
        table_binary, out.with_suffix(".tables"), reduction[1], raw[1], obs, a
    )
    print("Independent native table", native)
    summary = dict(
        obs=obs,
        timing=times,
        networks=len(n[0]),
        end=end,
        problems=problems,
        fit=fit,
        rows=rows,
        native=native,
    )
    with out.open("x") as stream:
        json.dump(summary, stream, allow_nan=False, indent=2)
    print(obs, "differences outside limits", len(problems), problems[:6])
    for g, k in (("maps", "PRIMARY"), ("maps", "NORMALIZATION"), ("model", "CANDIDATE")):
        print(k, max((r[g][k]["fraction"], r["key"]) for r in rows if g in r))
    print(fit)
    require(not problems, "see comparison")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
