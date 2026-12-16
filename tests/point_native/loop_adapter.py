"""Trial only. Keep the qualified launcher, health, support checks and final publisher.

Give the C++ controller exclusive use of both pipes between health and final
input verification. Python does not inspect or choose models between passes.
"""

import json
import re
import subprocess

import yaml

from configured_point_weighted import ARRAYS, detector_summary
from configured_window_support import bind_cycle_support


def execute(
    prepared,
    work,
    reduction,
    native,
    request,
    record,
    *,
    native_call,
    bind,
    write_json,
    array_executor,
    memory_handoff,
    driver,
):
    if (
        not memory_handoff
        or request.weight_comparison
        or request.verbose
        or request.reduction_type != "pointing"
        or request.retain_intermediates
    ):
        raise ValueError("requires ordinary in-memory POINT")
    session = native_call.keywords["session"]
    networks = record["stages"][0]["point_handoff"]
    config = prepared["effective_config"]
    for nw, row in zip(prepared["networks"], networks, strict=True):
        if (
            row["root"] != str(work / "upstream/products" / f"network{nw}")
            or row["transport"] != "observation-memory"
            or row["input"] != bind(config.parent / f"network{nw}-input.json")
            or not re.fullmatch("[0-9a-f]{64}", row["handoff_sha256"])
        ):
            raise ValueError("unexpected CAL handoff")
    base = dict(
        schema="citlali-configured-weighted-point-v1",
        effective_config=bind(config),
        networks=networks,
        verbose=False,
    )
    health = work / "health-request.json"
    write_json(health, dict(base, stage="health"))
    stage = native_call(native, health, work / "health", terminal="map", workers=request.workers)
    record["stages"].append(stage)
    execution = stage["execution"]
    generation = execution["health_generation_sha256"]
    decisions = work / "health/products/detector-decisions.yaml"
    if (
        not re.fullmatch("[0-9a-f]{64}", generation)
        or bind(decisions)["sha256"] != execution["detector_decisions_sha256"]
    ):
        raise ValueError("unbound health")
    summary = detector_summary(
        yaml.safe_load(decisions.read_bytes()), "citlali-point-optical-decisions-v1"
    )
    write_json(reduction / "detector-health.json", summary)
    record["detector_health"] = bind(reduction / "detector-health.json")
    frozen = record["frozen_health"] = dict(transport="observation-memory", sha256=generation)
    write_json(
        work / "weighted-00-request.json",
        dict(base, stage="cycle", health=frozen, cycle_index=0, models={}),
    )
    budget = request.feedback_iterations if request.feedback_enabled else 0
    obs = f"obs:{prepared['observation']}_0_2"
    session.process.stdin.flush()
    subprocess.run(
        [driver, work, obs, str(budget), str(request.workers)],
        stdin=session.replies,
        stdout=session.process.stdin,
        check=True,
    )
    log = session._new_log_text()
    (work / "loop.log").write_text(log)
    if re.search(r"\[(?:error|critical)\]", log, re.I):
        raise RuntimeError("unexpected native log error")
    report = yaml.safe_load((work / "loop.yaml").read_text())
    last = report["last"]
    cycles = []
    for i, seconds in enumerate(report["pass_seconds"]):
        path = work / f"weighted-{i:02d}"
        products = path / "products"
        perf = products / "execution.yaml"
        step = dict(
            terminal="map",
            seconds=seconds,
            return_code=0,
            request=bind(work / f"{path.name}-request.json"),
            unexpected_error_lines=[],
            execution=yaml.safe_load(perf.read_bytes()),
            execution_receipt=bind(perf),
        )
        write_json(path / "stage.json", step)
        record["stages"].append(step)
        cycle = products / "cycle.yaml"
        arrays = yaml.safe_load(cycle.read_bytes())["arrays"]
        entry = dict(cycle_index=i, native=bind(cycle), arrays={})
        for band in ARRAYS:
            m = arrays[band]
            details = {
                k: m[k]
                for k in ("contributing_detectors", "contributing_samples", "product_identity")
            }
            details["window_support"] = bind_cycle_support(path, m, band, bind)
            entry["arrays"][band] = details
        if i < budget:
            entry["source_selection"] = {
                band: json.loads((path / f"feedback-{band}/feedback.json").read_bytes())
                for band in ARRAYS
            }
        cycles.append(entry)
    if len(cycles) != last + 1 or not 0 <= last <= budget:
        raise ValueError("unexpected pass count")
    trajectory = dict(
        requested_feedback_applications=budget,
        applied_feedback_applications=last,
        stopping_reason=report["reason"],
        convergence_claim=False,
        cycles=cycles,
    )
    record["feedback"] = trajectory
    record["final_cycle"] = last
    write_json(reduction / "weighted-point.json", trajectory)
    record["weighted_point_diagnostic"] = bind(reduction / "weighted-point.json")
    return products
