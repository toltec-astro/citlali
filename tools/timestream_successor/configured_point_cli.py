#!/usr/bin/env python3
"""Ordinary POINT application adapter; TolTECA owns input preparation and merging.

The native executable remains the scientific stage owner. This boundary reads
one fully merged request, binds inputs, runs PTC then MAP, and publishes only
complete requested products. It never invokes a historical reduction fallback.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, nullcontext
from dataclasses import asdict
from functools import partial
import json
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import yaml

from configured_point_config import (
    BRACKET_OBSERVATIONS,
    BRACKET_SCHEMA,
    load_coadd_members,
    load_request,
)
from configured_point_runtime import data_root
from configured_point_parallel import PointArrayExecutor, THREAD_LIMITS
from configured_point_session import PointObservationSession, native_command
from configured_point_types import FileBinding, PreparedPoint


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(*args, **kwargs) -> PreparedPoint:
    from configured_point_inputs import prepare as implementation

    return implementation(*args, **kwargs)


def publish_maps(*args, **kwargs):
    from configured_point_products import publish_maps as implementation

    return implementation(*args, **kwargs)


REPO = data_root().parent


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")


def bind(path: Path) -> FileBinding:
    return {"path": str(path.resolve()), "sha256": digest(path)}


def reserve_reduction(output):
    """Create only a new child; never reuse or remove a prior reduction."""
    output.mkdir(parents=True, exist_ok=True)
    ids = [int(p.name[4:]) for p in output.iterdir() if re.fullmatch(r"redu\d+", p.name)]
    number = max(ids, default=-1) + 1
    while True:
        candidate = output / f"redu{number:02d}"
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            number += 1


def native_call(
    binary,
    request,
    dest,
    *,
    terminal,
    workers=1,
    method=None,
    verbose=False,
    timeout=None,
    session=None,
):
    dest.mkdir()
    config = {
        "schema": "citlali-development-v1",
        "input": bind(request),
        "output": str(dest / "products"),
        "terminal": terminal,
        "network_workers": workers,
    }
    if method is not None:
        # Per-array ranks live in the effective YAML. A global rank would
        # override all arrays, so it is deliberately absent here.
        config["ptc"] = {"method": method}
    path = dest / "development.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    env = dict(os.environ, **THREAD_LIMITS)
    started = time.monotonic()
    log_path = dest / "native.log"
    with log_path.open("w") as log:
        if session is None:
            code = subprocess.run(
                native_command(binary, path, verbose),
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                **({"timeout": timeout} if timeout is not None else {}),
            ).returncode
        else:
            if (
                (terminal != "map" and not (terminal == "cal" and session.start_at_cal))
                or method is not None
                or timeout is not None
            ):
                raise ValueError("Invalid configured POINT observation stage")
            code = session.run(binary, path, log, env, verbose)
    elapsed = time.monotonic() - started
    # No process sampler or repeated output-tree inventory in ordinary mode.
    # Preserve warnings/errors in the user-facing launch log as well as disk.
    tail = []
    error_lines = []
    with log_path.open(errors="replace") as log:
        for line in log:
            tail.append(line.rstrip())
            tail = tail[-20:]
            if re.search(r"\[(error|critical)\]", line, re.I):
                error_lines.append(line.rstrip())
            if verbose or re.search(r"\[(warning|warn|error|critical)\]", line, re.I):
                print(line.rstrip(), flush=True)
    record = {
        "terminal": terminal,
        "seconds": elapsed,
        "return_code": code,
        "request": bind(path),
        "unexpected_error_lines": error_lines,
    }
    execution_path = dest / "products/execution.yaml"
    observation_path = dest / "products/observation-receipt.yaml"
    if execution_path.is_file():
        record["execution"] = yaml.safe_load(execution_path.read_text())
        record["execution_receipt"] = bind(execution_path)
    elif observation_path.is_file():
        receipt = yaml.safe_load(observation_path.read_text())
        if "execution" in receipt:
            record["execution"] = receipt["execution"]
            record["execution_receipt"] = bind(observation_path)
            if "bracket_astrometry" in receipt:
                record["bracket_astrometry"] = receipt["bracket_astrometry"]
            if session is not None and session.start_at_cal:
                record["point_handoff"] = (
                    [row["point_handoff"] for row in receipt["networks"]] if code == 0 else []
                )
                astrometry = [
                    {"network": row["network"], **row["CAL_astrometry"]}
                    for row in receipt["networks"] if "CAL_astrometry" in row
                ]
                if astrometry:
                    record["CAL_astrometry"] = astrometry
    write_json(dest / "stage.json", record)
    if code or error_lines:
        raise RuntimeError(f"{terminal} failed; see {log_path}\n" + "\n".join(tail))
    return record


def map_request(prepared: PreparedPoint, upstream, destination, owner, request):
    networks = []
    for nw in prepared["networks"]:
        root = upstream / "products" / f"network{nw}"
        receipt = root / "donor-continuity/ptc/receipt.yaml"
        result = yaml.safe_load(receipt.read_text())
        if (
            result["failed_fits"]
            or not result["available"]
            or any(
                not s["converged"] or s.get("application_failed_times", 0)
                for s in result["segments"]
            )
        ):
            raise RuntimeError(f"network {nw}: required PTC result unavailable")
        networks.append(
            {
                "root": str(root),
                "input": bind(prepared["effective_config"].parent / f"network{nw}-input.json"),
                "receipt_sha256": digest(root / "receipt.yaml"),
                "ptc_receipt_sha256": digest(receipt),
            }
        )
    value = {
        "schema": "citlali-map-saved-ptc-v1",
        "owner_binding": bind(owner),
        "pixel_size_arcsec": request.pixel_size_arcsec,
        "coverage_cut": request.coverage_cut,
        "networks": networks,
    }
    write_json(destination, value)
    return destination


def release_transport(work, *, post_notch_networks=()):
    """Drop only generated binary transport after all its consumers complete.

    Retain native receipts with their payload digests. They describe execution,
    not a promise that an optional replay payload remains on disk.
    """
    upstream = work / "upstream" / "products"
    diagnostic_files = {
        upstream / f"network{nw}" / "donor-continuity" / name
        for nw in post_notch_networks
        for name in (
            "post-notch-psd.f64",
            "post-notch-outcome-original-psd.f64",
            "post-notch-outcome-conditioned-psd.f64",
            "post-notch-spectra.yaml",
            "post-notch-outcome.yaml",
            "post-notch-reassessment.yaml",
        )
    }
    work_root = work.resolve()
    for path in diagnostic_files:
        if path.resolve() != work_root / path.relative_to(work) or not path.is_file():
            raise RuntimeError(f"missing or unsafe requested post-notch diagnostic: {path}")
    retained = {path for path in diagnostic_files if path.suffix == ".f64"}
    count = size = 0
    transport_suffixes = {".f64", ".u8", ".u16", ".u64", ".i32", ".i64"}
    for root in (upstream, work / "map" / "products"):
        for path in root.rglob("*"):
            if path in retained or path.suffix not in transport_suffixes:
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(work_root):
                raise RuntimeError(f"unsafe generated transport path: {path}")
            if path.is_file():
                size += path.stat().st_size
                path.unlink()
                count += 1
    result = {
        "files": count,
        "bytes": size,
        "native_receipts_retained": True,
        "replay_payloads_retained": False,
    }
    if retained:
        result["retained_post_notch_payloads"] = sorted(str(p.relative_to(work)) for p in retained)
    return result


def execute(config_path, native, *, launch_dir=None, mode="pointing"):
    launch_dir = Path.cwd() if launch_dir is None else launch_dir
    config_path = config_path.resolve()
    native = native.resolve()
    config_bytes = config_path.read_bytes()
    received = yaml.safe_load(config_bytes)
    source = {"path": str(config_path), "sha256": hashlib.sha256(config_bytes).hexdigest()}
    coadd = received.get("coadd") if isinstance(received, dict) else None
    combined = mode == "science" and isinstance(coadd, dict) and coadd.get("enabled") is True
    if combined:
        members = load_coadd_members(received, launch_dir)
    else:
        members = (load_request(received, launch_dir),)
    if mode not in ("pointing", "science") or members[0].reduction_type != mode:
        raise ValueError("configured entry and requested reduction mode differ")
    version = subprocess.check_output([str(native), "--version"], text=True).strip()
    reduction = reserve_reduction(members[0].output_dir)
    if combined:
        _run_coadd(reduction, members, native, version, launch_dir, source, config_bytes)
    else:
        with ExitStack() as lifetime:
            _run_observation(
                reduction, members[0], native, version, launch_dir, source, config_bytes, lifetime
            )
    return reduction


def _run_coadd(reduction, members, native, version, launch_dir, source, config_bytes):
    from configured_science_coadd import ObservationMean, COEFFICIENT

    started = time.monotonic()
    runs = reduction / "members"
    pending = reduction / ".coadd-pending"
    record = dict(
        schema="citlali-configured-science-coadd-m0-v1",
        status="running",
        received_config=source,
        executable=bind(native),
        version=version,
        observations=list(BRACKET_OBSERVATIONS),
        map=members[0].effective_config["successor"]["map"],
        ranks=members[0].ranks,
        workers=members[0].workers,
        coefficient=COEFFICIENT,
        additional_shift_pixels_xy=[0, 0],
        members=[],
        products=[],
        response="unmeasured",
        covariance="unavailable",
    )

    def checkpoint():
        temporary = pending / ".RUN.pending"
        write_json(temporary, record)
        temporary.replace(pending / "RUN.json")

    pending.mkdir()
    try:
        checkpoint()
        (reduction / "received.yaml").write_bytes(config_bytes)
        runs.mkdir()
        for obs in BRACKET_OBSERVATIONS:
            (runs / str(obs)).mkdir()
        mean = ObservationMean(members[0])
        for obs, request in zip(BRACKET_OBSERVATIONS, members, strict=True):
            directory = runs / str(obs)
            with ExitStack() as lifetime:
                member = _run_observation(
                    directory, request, native, version, launch_dir, source, config_bytes, lifetime
                )
            if member["executable"] != record["executable"] or bind(native) != record["executable"]:
                raise ValueError("SCIENCE member executable differs from the coadd generation")
            mean.add(obs, directory / str(obs) / "raw", member)
            record["members"].append(dict(observation=obs, run=bind(directory / "RUN.json")))
            checkpoint()
        products = mean.publish(pending)
        record.update(products=products, status="completed", seconds=time.monotonic() - started)
        checkpoint()
        # The maps and their final receipt become visible in one rename in our reserved root.
        pending.rename(reduction / "coadd")
    except Exception as exc:
        record.update(
            status="failed", products=[], error=str(exc), seconds=time.monotonic() - started
        )
        checkpoint()
        raise
    print(f"SCIENCE coadd complete: {reduction / 'coadd'}", flush=True)


def _run_observation(
    reduction, request, native, version, launch_dir, source, config_bytes, lifetime
):
    science = request.reduction_type == "science"
    label = "SCIENCE" if science else "POINT"
    publisher = publish_maps
    if science:
        from configured_science_products import publish_maps as publisher
    work = reduction / (".science-work" if science else ".point-work")
    work.mkdir()
    record = {
        "schema": "citlali-configured-science-run-v1"
        if science
        else "citlali-configured-point-run-v1",
        "status": "running",
        "received_config": source,
        "executable": bind(native),
        "version": version,
        "launch_directory": str(launch_dir.resolve()),
        "plan": asdict(request),
        "stages": [],
        "products": [],
        "calibration_eligible": False,
        "downstream_legacy_image_analysis_compatible": False,
    }
    started = time.monotonic()
    (work / "received.yaml").write_bytes(config_bytes)
    write_json(reduction / "RUN.json", record)
    array_executor = None
    try:
        drop_enabled = (
            request.effective_config["successor"]["rtc"].get("disturbance_exclusion", "disabled")
            != "disabled"
        )
        if drop_enabled:
            from configured_point_drops import collect, console_summary

            # Preparation can fail before the exact detector inventory exists.
            # Preserve unknown populations rather than manufacturing zero losses.
            summary = collect(work / "upstream/products", None, [])
            summary["evaluation_state"] = "not_evaluated"
            path = reduction / "detector-drops.json"
            write_json(path, summary)
            record["detector_drops"] = bind(path)
        try:
            prepared = prepare(
                request.effective_config,
                work / "inputs",
                launch_dir=launch_dir,
                rtc_profiles=request.rtc_profiles,
            )
        except Exception:
            if drop_enabled:
                print(console_summary(summary, path), flush=True)
            raise
        record["inputs"] = {k: v for k, v in prepared.items() if k != "bindings"}
        write_json(work / "input-bindings.json", prepared["bindings"])
        print(
            f"{label} {prepared['observation']}: {len(prepared['networks'])} networks, "
            f"all three arrays, {request.workers} workers",
            flush=True,
        )
        support = "window_support" in request.effective_config["successor"]["rtc"]
        cal_session = None
        if request.weighted and not request.weight_comparison and not request.retain_intermediates:
            cal_session = lifetime.enter_context(PointObservationSession(work, start_at_cal=True))
        try:
            record["stages"].append(
                native_call(
                    native,
                    prepared["observation_request"],
                    work / "upstream",
                    terminal="cal" if request.weighted else "ptc",
                    workers=request.workers,
                    method=None if request.weighted else request.cleaning_method,
                    verbose=request.verbose,
                    **({"session": cal_session} if cal_session is not None else {}),
                )
            )
        except Exception:
            # Keep the original native failure. A partial cohort has no band fraction.
            if support:
                from configured_window_support import acquisition_report, bind_native_acquisition

                path = reduction / "window-support.json"
                try:
                    products = work / "upstream/products"
                    audited = acquisition_report(prepared, products)
                    native_decision = products / "acquisition-window-support.yaml"
                    if native_decision.is_file():
                        bind_native_acquisition(audited, native_decision, bind)
                    write_json(path, audited)
                    record["window_support"] = bind(path)
                except Exception as diagnostic_error:
                    record["window_support_evidence_error"] = str(diagnostic_error)
            raise
        finally:
            if drop_enabled:
                from configured_point_drops import collect, console_summary

                summary = collect(
                    work / "upstream/products", prepared["observation"], prepared["networks"]
                )
                path = reduction / "detector-drops.json"
                write_json(path, summary)
                record["detector_drops"] = bind(path)
                print(console_summary(summary, path), flush=True)
        if support:
            from configured_window_support import acquisition_report, bind_native_acquisition, require_acquisition

            support_report = acquisition_report(prepared, work / "upstream/products")
            bind_native_acquisition(support_report, work / "upstream/products/acquisition-window-support.yaml", bind)
            support_path = reduction / "window-support.json"
            write_json(support_path, support_report)
            record["window_support"] = bind(support_path)
            require_acquisition(support_report)
        if drop_enabled and summary["evaluation_state"] != "complete":
            raise RuntimeError("required detector-drop evaluation/application is incomplete")
        # Native setup is the single authority for CPU availability. Array
        # workers inherit that effective budget; the requested YAML stays intact.
        array_executor = PointArrayExecutor(
            request.workers, record["stages"][0].get("execution", {}), maximum=32 if science else 12
        )
        record["array_execution_budget"] = array_executor.budget
        record["array_execution"] = array_executor.reports
        print(
            f"{label} CPU budget: requested {request.workers}, effective "
            f"{array_executor.budget['effective_workers']} "
            f"({array_executor.budget.get('availability_source', 'native setup')}); "
            f"up to {array_executor.workers} array workers, numerical-library threads limited to 1",
            flush=True,
        )
        if request.weighted:
            from configured_point_weighted import execute as weighted_point

            # Diagnostic comparison arms retain standalone replay semantics.
            session_context = (
                nullcontext(cal_session)
                if cal_session is not None or request.weight_comparison
                else PointObservationSession(work)
            )
            with session_context as session:
                map_products = weighted_point(
                    prepared,
                    work,
                    reduction,
                    native,
                    request,
                    record,
                    native_call=native_call
                    if session is None
                    else partial(native_call, session=session),
                    bind=bind,
                    write_json=write_json,
                    array_executor=array_executor,
                    memory_handoff=cal_session is not None,
                )
        else:
            owner = REPO / "data/development/bright_point_base_v1/map-owner.json"
            q = map_request(prepared, work / "upstream", work / "map-request.json", owner, request)
            record["stages"].append(
                native_call(native, q, work / "map", terminal="map", verbose=request.verbose)
            )
            map_products = work / "map/products"
        if request.weight_comparison:
            from configured_point_comparison import execute_equal_arm

            execute_equal_arm(
                prepared,
                work,
                reduction,
                native,
                request,
                record,
                native_call=native_call,
                bind=bind,
                write_json=write_json,
                publish_maps=publish_maps,
                array_executor=array_executor,
            )
        # Publish into hidden staging first. A failed required product never
        # leaves a discoverable, apparently complete observation directory.
        staged = work / "publish"
        raw = staged / "raw"
        record["products"] = publisher(
            map_products,
            raw,
            prepared["observation"],
            request.arrays,
            fit_diagnostics=request.fit_diagnostics,
            verbose=request.verbose,
            pointing_metadata=prepared.get("pointing_metadata"),
            array_executor=array_executor,
        )
        # The observation child verifies originals, finishes and joins while
        # final products are still private and original transports still exist.
        lifetime.close()
        if cal_session is not None:
            if cal_session.final_binding is None:
                raise RuntimeError(
                    "POINT observation closed without an authenticated final receipt"
                )
            record["final_original_inputs"] = cal_session.final_binding
        if not request.retain_intermediates:
            products = request.effective_config["successor"]["products"]
            networks = prepared["networks"] if products.get("post_notch_diagnostics") else ()
            record["transport_retention"] = release_transport(work, post_notch_networks=networks)
        else:
            record["transport_retention"] = {"replay_payloads_retained": True}
        published = reduction / f"{prepared['observation']:06d}"
        staged.rename(published)
        # Paths reported by publisher must follow the published directory.
        record["products"] = json.loads(
            json.dumps(record["products"], default=str).replace(str(staged), str(published))
        )
        record.update(
            status="completed",
            seconds=time.monotonic() - started,
            scientific_scope=(
                "weighted POINT maps with explicit FRUIT outcome"
                if request.weighted
                else "forward POINT maps"
            )
            + " and qualified diagnostics; astrometry table when eligible, flux calibration held",
        )
        if science:
            record["scientific_scope"] = (
                "single-observation compact-source SCIENCE in FK5/J2000 TAN; "
                "explicit feedback outcome; no coadd, POINT consumer or flux-calibration qualification"
            )
        if science and request.effective_config["successor"]["schema"] == BRACKET_SCHEMA:
            record["scientific_scope"] = (
                "NGC4449 individual bracket-corrected M0 alignment in FK5/J2000 TAN"
            )
        write_json(reduction / "RUN.json", record)
        print(f"{label} complete: {published}", flush=True)
        return record
    except Exception as exc:
        record.update(status="failed", seconds=time.monotonic() - started, error=str(exc))
        write_json(reduction / "RUN.json", record)
        raise
    finally:
        if array_executor is not None:
            array_executor.close()


def default_config(mode="pointing"):
    # TolTECA supports a fully specified low_level dictionary. The explicit
    # profile migrates the old default tree into the new native request shape.
    result = yaml.safe_load((REPO / "data/config.yaml").read_text())
    overlay = yaml.safe_load(
        (
            REPO
            / (
                "data/configured_science_compact_v1.yaml"
                if mode == "science"
                else "data/configured_point_v1.yaml"
            )
        ).read_text()
    )

    def merge(dst, src):
        for k, value in src.items():
            if isinstance(value, dict) and isinstance(dst.get(k), dict):
                merge(dst[k], value)
            else:
                dst[k] = value

    merge(result, overlay)
    return result


def main(argv=None, *, mode="pointing"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", required=True, type=Path)
    parser.add_argument("-l", "--log-level", default="info")
    parser.add_argument("--version", action="store_true")
    parser.add_argument("--dump_config", action="store_true")
    parser.add_argument("config", type=Path, nargs="?")
    args, extra = parser.parse_known_args(argv)
    # Versioned APT admission remains the existing native protocol, including
    # stdin/stdout and nonzero exit status. No reduction is launched here.
    if extra and any(x.startswith("--canonical-apt-contract-") for x in extra):
        return subprocess.call([str(args.native), *extra])
    if extra:
        parser.error("unrecognized arguments: " + " ".join(extra))
    if args.version:
        return subprocess.call([str(args.native), "--version"])
    if args.dump_config:
        print(yaml.safe_dump(default_config(mode), sort_keys=False), end="")
        return 0
    if args.config is None:
        parser.error("a merged TolTECA YAML is required")
    try:
        execute(args.config, args.native, mode=mode)
    except Exception as exc:
        print(f"{'SCIENCE' if mode == 'science' else 'POINT'} failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
