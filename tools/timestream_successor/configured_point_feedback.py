"""Compact-source feedback in declared POINT or celestial SCIENCE map axes.

The source selector is conditional on the initial map's frozen C0 covariance
and BASE scale. These are selection diagnostics, never detector noise weights
or an endpoint uncertainty model. Each returned model replaces its predecessor.
Native timestream processing and exact subtraction/restoration live elsewhere.
"""

from dataclasses import dataclass
from configured_map_frames import (
    frame_spec,
    grid_keys,
    validate_frame,
    learner_header,
    is_celestial,
    guard_frame,
)
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
from astropy.io import fits

from inspect_forward_map import digest, read_yaml, require
from point_additive import NoiseRequest, learn
from point_additive_diagnostics import save_json
from point_empirical import patch, source_patch
from point_empirical_io import exact_header, write_fits
from point_expected import candidate, measure_expected
from point_fruit_trajectory import candidate_guard


FRAME = dict(
    ASTFRAME="delta-source-AltAz",
    CTYPE1="AZOFFSET",
    CTYPE2="ELOFFSET",
    CUNIT1="arcsec",
    CUNIT2="arcsec",
)
GRID_KEYS = tuple(FRAME) + (
    "CRPIX1",
    "CRPIX2",
    "CRVAL1",
    "CRVAL2",
    "CDELT1",
    "CDELT2",
    "NOMBFWHM",
    "ARRAY",
)
METHOD = "configured-point-base-feedback-v1"
SCOPE = (
    "Frozen initial-map C0 and BASE are conditional source-selection "
    "models; not current-pass detector noise weights, endpoint uncertainty, "
    "or a convergence criterion."
)


@dataclass(frozen=True)
class FeedbackContext:
    """Observation/array-local frozen selector, owned by one coordinator run.

    Arrays are read-only. Their pixel axes are the dynamic 40 arcsecond source
    crop; the internal learner header uses degrees only as a unit adapter.
    The full native map frame and grid identity remain explicit and unchanged.
    """

    grid: tuple
    full_shape: tuple
    half: int
    header: tuple
    beam: float
    scale: np.ndarray
    psd: np.ndarray
    base_scale: np.ndarray
    noise_valid: np.ndarray
    initial_map_sha256: str
    observation: str
    frozen_health_identity: object


def _frozen(values):
    result = np.array(values, copy=True)
    result.flags.writeable = False
    return result


def _read_map(path):
    """Validate the inputs used by the selector, without claiming MAP closure."""
    path = Path(path)
    bundle = read_yaml(path.parent / "bundle.yaml")
    require(
        bundle["schema"] == "citlali-forward-map-bundle-v1"
        and bundle["outcome"] == "success"
        and bundle["signal_unit"] == "mJy/beam",
        "feedback MAP bundle differs",
    )
    require(
        isinstance(bundle.get("observation"), str)
        and re.fullmatch(r"obs:\d+_\d+_\d+", bundle["observation"]) is not None
        and bundle["files"].get(path.name) == digest(path),
        "feedback MAP observation or payload identity differs",
    )
    require(
        "frozen_health_identity" not in bundle
        or (
            isinstance(bundle["frozen_health_identity"], str)
            and bool(bundle["frozen_health_identity"])
        ),
        "feedback frozen health identity invalid",
    )
    with fits.open(path, memmap=False) as hdus:
        header = hdus[0].header.copy()
        validate_frame(header)
        keys = grid_keys(header, array=True)
        require(
            all(header.get(key) == value for key, value in frame_spec(header).items()),
            "configured feedback map frame or axis units differ",
        )
        require(
            header.get("ARRAY") in ("a1100", "a1400", "a2000"),
            "configured feedback requires an explicit TolTEC array",
        )
        require(
            header["ARRAY"] == bundle["array"]
            and header["NOMBFWHM"] == bundle["nominal_beam_fwhm_arcsec"]
            and all(
                bundle["WCS"].get(key) == header[key]
                for key in keys
                if key not in ("ARRAY", "NOMBFWHM")
            ),
            "feedback MAP bundle array or grid differs",
        )
        require(
            all(
                np.isfinite(header[key])
                for key in keys
                if key not in frame_spec(header) and key != "ARRAY"
            ),
            "configured feedback requires a finite grid and beam",
        )
        require(
            (is_celestial(header) or header["CRVAL1"] == header["CRVAL2"] == 0.0)
            and header["CDELT1"] < 0.0 < header["CDELT2"]
            and header["NOMBFWHM"] > 0.0,
            "configured feedback grid differs",
        )
        require(
            header.get("BUNIT") == "mJy/beam",
            "configured feedback requires calibrated nominal-beam brightness",
        )
        names = ("PRIMARY", "SCI_SUPPORT", "NORMALIZATION")
        require(
            all(sum(h.name == name for h in hdus) == 1 for name in names),
            "configured feedback requires unique signal/support/normalization planes",
        )
        data = {}
        shape = hdus[0].data.shape
        require(len(shape) == 2 and min(shape) > 0, "configured feedback map shape")
        for name in names:
            hdu = hdus[name]
            require(
                hdu.data.shape == shape and all(hdu.header.get(key) == header[key] for key in keys),
                "configured feedback plane geometry differs",
            )
            require(
                hdu.verify_checksum() == 1 and hdu.verify_datasum() == 1,
                "configured feedback input checksum missing or invalid",
            )
            data[name] = np.array(hdu.data, copy=True)
    support = data["SCI_SUPPORT"]
    require(np.isin(support, (0, 1)).all(), "configured feedback nonbinary support")
    support = support.astype(bool)
    signal, coverage = data["PRIMARY"], data["NORMALIZATION"]
    require(
        np.isfinite(signal[support]).all() and np.isnan(signal[~support]).all(),
        "configured feedback signal missingness differs",
    )
    require(
        np.isfinite(coverage).all() and (coverage >= 0).all() and (coverage[support] > 0).all(),
        "configured feedback invalid normalization",
    )
    # Existing empirical owners use degree increments to express arcsecond
    # offsets. POINT converts units; celestial TAN retains its degree-valued WCS.
    return signal, support, coverage, header, learner_header(header), bundle


def _guard_frame(guard, header=None):
    return guard_frame(guard, FRAME if header is None else header)


def _expected_policy(native):
    from point_expected import POINT_SEARCH_RADIUS_ARCSEC
    horizontal = not is_celestial(native)
    return dict(masked_support=horizontal, search_radius_arcsec=POINT_SEARCH_RADIUS_ARCSEC if horizontal else 20.)


def _unavailable(cause, masked_support):
    from point_expected import MASKED_METHOD, METHOD as point_method

    return dict(
        method=MASKED_METHOD if masked_support else point_method,
        status="unavailable",
        accepted=False,
        complete=False,
        cause=str(cause),
        message=str(cause),
        accepted_parameters=None,
        pointing_correction=None,
        accepted_centroid_tangent_arcsec=None,
        expected_origin_tangent_arcsec=[0.0, 0.0],
        sigma_A=None,
        SNR_A=None,
        diagnostic=None,
        optimizer_calls=0,
    )


def _publish(
    path, destination, native_header, guard, selected, *, verbose, initial_map_sha256, bundle
):
    destination = Path(destination)
    require(not destination.exists(), "feedback destination must be fresh")
    destination.mkdir(parents=True, exist_ok=False)
    record = dict(
        schema="configured-science-compact-feedback-v1" if is_celestial(native_header) else METHOD,
        status="stopped",
        cause=guard.get("cause"),
        guard=_guard_frame(guard, native_header),
        candidate_summary=None,
        model_path=None,
        model_sha256=None,
        map_path=str(Path(path).resolve()),
        map_sha256=digest(path),
        initial_map_sha256=initial_map_sha256,
        observation=bundle["observation"],
        frozen_health_identity=bundle.get("frozen_health_identity"),
        input_bundle_sha256=digest(Path(path).parent / "bundle.yaml"),
        array=native_header["ARRAY"],
        frame=native_header["ASTFRAME"],
        coordinate_units="arcsec",
        signal_units="mJy/nominal beam",
        selection_scope=SCOPE,
        feedback_domain_radius_arcsec=40.0,
        replacement=True,
        gain=1.0,
        threshold=3.0,
        noise_weight_relearning_owned_by="native current-residual PTC",
    )
    if is_celestial(native_header):
        record["expected_origin_sky"] = dict(
            ra_deg=native_header["CRVAL1"],
            dec_deg=native_header["CRVAL2"],
            frame="FK5",
            equinox=2000.0,
        )
        record["fits_axis_units"] = "deg"
    if guard["accepted"] and selected is not None:
        record["candidate_summary"] = selected["summary"]
        if not is_celestial(native_header) and selected["summary"]["boundary_contact"]:
            record["warning"] = "feedback footprint touches 40 arcsec modeling boundary"
        try:
            # In this horizontal POINT trial, a footprint clipped by the analysis
            # disk is recorded. All admitted pixels still require actual support.
            neighbors = candidate_guard(
                {
                    "CANDIDATE": selected["candidate"],
                    "ADMITTED": selected["selected"],
                    "VALID": selected["valid"],
                },
                selected["header"],
                allow_unsupported_neighbors=not is_celestial(native_header),
                allow_domain_edge=not is_celestial(native_header),
            )
        except ValueError as exc:
            record["cause"] = "feedback candidate unavailable: " + str(exc)
        else:
            if neighbors:
                unit = "pixel" if len(neighbors) == 1 else "pixels"
                note = f"feedback footprint borders {len(neighbors)} unsupported {unit}"
                record["warning"] = "; ".join(filter(None, (record.get("warning"), note)))
                record["unsupported_neighbor_offsets_arcsec"] = neighbors
            header = native_header.copy()
            for key in ("CRPIX1", "CRPIX2"):
                header[key] = selected["header"][key]
            header = exact_header(header)
            planes = [
                ("CANDIDATE", selected["candidate"], "mJy/beam"),
                ("ADMITTED", selected["selected"].astype("u1"), "1"),
                ("VALID", selected["valid"].astype("u1"), "1"),
            ]
            if verbose:
                planes.append(("RATIO", selected["z"], "1"))
            model = destination / "candidate.fits"
            write_fits(
                model,
                header,
                planes,
                companion="CONFIGURED-SCIENCE-BASE"
                if is_celestial(native_header)
                else "CONFIGURED-POINT-BASE",
            )
            record.update(
                status="ready",
                cause=None,
                model_path=str(model.resolve()),
                model_sha256=digest(model),
            )
    save_json(destination / "feedback.json", record)
    return record


def initialize(map_path, destination, verbose=False):
    """Learn one initial conditional selector; return ``(context, record)``.

    A failed/unavailable source produces a stopped record and no usable model.
    Software, I/O, frame and identity failures propagate. No reductions run.
    """
    require(not Path(destination).exists(), "feedback destination must be fresh")
    signal, support, coverage, native, header, bundle = _read_map(map_path)
    initial_sha = digest(map_path)
    # Keep only the three first-pass maps for a paired pixel comparison when requested.
    import os
    from shutil import copyfile
    capture = os.environ.get("POINT_TRIAL_FIRST_MAP_DIR")
    if capture:
        copyfile(map_path, Path(capture) / (native["ARRAY"] + ".fits"))
    masked_support = not is_celestial(native)
    try:
        s, valid, _, stamp_header, half = source_patch(signal, support, coverage, header)
    except ValueError as exc:
        record = _publish(
            map_path,
            destination,
            native,
            _unavailable(exc, masked_support),
            None,
            verbose=verbose,
            initial_map_sha256=initial_sha,
            bundle=bundle,
        )
        return None, record
    fixed = SimpleNamespace(header=stamp_header, beam=float(native["NOMBFWHM"]))
    models = {}
    row, column = int(round(header["CRPIX2"] - 1)), int(round(header["CRPIX1"] - 1))

    def covariance(parameters):
        for name, mask, amplitude_only in (("C0", 4.0, False), ("BASE", 3.0, True)):
            models[name] = learn(
                signal,
                coverage,
                support,
                header,
                parameters,
                NoiseRequest(mask_fwhm=mask, high_coverage_usable=True),
                stamp_size=max(49, max(s.shape)),
                amplitude_only=amplitude_only,
            )
        return patch(models["C0"]["scale"], row, column, half), models["C0"]["psd"]

    guard = measure_expected(s, valid, fixed, None, None, initialize_covariance=covariance,
                             **_expected_policy(native))
    context, selected = None, None
    if guard["accepted"]:
        context = FeedbackContext(
            grid=tuple((key, native[key]) for key in grid_keys(native, array=True)),
            full_shape=signal.shape,
            half=half,
            header=tuple((key, stamp_header[key]) for key in grid_keys(native, array=True)),
            beam=fixed.beam,
            scale=_frozen(patch(models["C0"]["scale"], row, column, half)),
            psd=_frozen(models["C0"]["psd"]),
            base_scale=_frozen(patch(models["BASE"]["scale"], row, column, half)),
            noise_valid=_frozen(patch(models["BASE"]["valid"], row, column, half).astype(bool)),
            initial_map_sha256=initial_sha,
            observation=bundle["observation"],
            frozen_health_identity=bundle.get("frozen_health_identity"),
        )
        fixed.scale, fixed.noise_valid = context.base_scale, context.noise_valid
        selected = candidate(s, valid, fixed, guard)
        selected["header"] = stamp_header
    record = _publish(
        map_path,
        destination,
        native,
        guard,
        selected,
        verbose=verbose,
        initial_map_sha256=initial_sha,
        bundle=bundle,
    )
    if verbose:
        for name, model in models.items():
            save_json(Path(destination) / (name + ".json"), model["summary"])
            np.savez_compressed(
                Path(destination) / (name + ".npz"),
                **{
                    key: model[key]
                    for key in (
                        "scale",
                        "valid",
                        "coverage_extrapolated",
                        "source_mask",
                        "background_mask",
                    )
                },
                **(
                    {key: model[key] for key in ("psd", "empirical", "pairs")}
                    if name == "C0"
                    else {}
                ),
            )
    return context if record["status"] == "ready" else None, record


def update(map_path, context, destination, verbose=False):
    """Infer a complete replacement on a new total map with frozen selection.

    Normalization and scientific support may change after each fresh weighted
    cleaner. The observation/array grid cannot change. No old model is added.
    """
    require(isinstance(context, FeedbackContext), "feedback context unavailable")
    require(not Path(destination).exists(), "feedback destination must be fresh")
    signal, support, coverage, native, header, bundle = _read_map(map_path)
    require(
        bundle["observation"] == context.observation
        and bundle.get("frozen_health_identity") == context.frozen_health_identity,
        "feedback observation or frozen health identity differs",
    )
    require(
        tuple((key, native[key]) for key in grid_keys(native, array=True)) == context.grid
        and signal.shape == context.full_shape,
        "feedback frozen grid or array differs",
    )
    s, valid, _, stamp_header, half = source_patch(signal, support, coverage, header)
    require(
        half == context.half
        and tuple((key, stamp_header[key]) for key in grid_keys(native, array=True))
        == context.header,
        "feedback source crop differs",
    )
    fixed = SimpleNamespace(
        header=stamp_header,
        beam=context.beam,
        scale=context.base_scale,
        noise_valid=context.noise_valid,
    )
    guard = measure_expected(s, valid, fixed, context.scale, context.psd,
                             **_expected_policy(native))
    selected = candidate(s, valid, fixed, guard) if guard["accepted"] else None
    if selected is not None:
        selected["header"] = stamp_header
    return _publish(
        map_path,
        destination,
        native,
        guard,
        selected,
        verbose=verbose,
        initial_map_sha256=context.initial_map_sha256,
        bundle=bundle,
    )


def measure_only(map_path, context, additive=None):
    """Measure a total/ideal-added map with its frozen selector covariance.

    Diagnostic only: no candidate, covariance relearning, feedback or new
    reduction. The optional additive is a full-grid brightness operand.
    """
    require(isinstance(context, FeedbackContext), "feedback context unavailable")
    signal, support, coverage, native, header, bundle = _read_map(map_path)
    require(
        tuple((key, native[key]) for key in grid_keys(native, array=True)) == context.grid
        and signal.shape == context.full_shape
        and bundle["observation"] == context.observation
        and bundle.get("frozen_health_identity") == context.frozen_health_identity,
        "measurement frozen context differs",
    )
    if additive is not None:
        additive = np.asarray(additive)
        require(
            additive.shape == signal.shape and np.isfinite(additive).all(),
            "ideal map addition invalid",
        )
        signal = signal + additive
    s, valid, _, stamp_header, half = source_patch(signal, support, coverage, header)
    require(
        half == context.half
        and tuple((key, stamp_header[key]) for key in grid_keys(native, array=True))
        == context.header,
        "measurement source crop differs",
    )
    fixed = SimpleNamespace(header=stamp_header, beam=context.beam)
    guard = measure_expected(s, valid, fixed, context.scale, context.psd,
                             **_expected_policy(native))
    return _guard_frame(guard, native)
