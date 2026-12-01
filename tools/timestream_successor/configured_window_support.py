"""Audit the native detector decisions before a configured observation publishes maps."""

import hashlib
import json
from pathlib import Path

import yaml

from configured_point_config import ARRAYS, WINDOW_SUPPORT


def band_decision(entering, excluded):
    if not 0 <= excluded <= entering:
        raise ValueError("window support counts disagree")
    if entering == 0:
        return "unavailable"
    return "stop" if 100 * excluded > 33 * entering else "continue"


def acquisition_report(prepared, root):
    """Count a native paired detector once, over the networks bound at preparation."""
    networks = prepared["networks"]
    inputs = prepared["effective_config"].parent
    config_sha = hashlib.sha256(prepared["effective_config"].read_bytes()).hexdigest()
    scope = {k: prepared[k] for k in ("observation", "subobservation", "scan")}
    if len(set(networks)) != len(networks) or any(type(n) is not int or not 0 <= n <= 12 for n in networks):
        raise ValueError("invalid expected network roster")
    report = dict(schema="configured-acquisition-window-support/v1", policy=WINDOW_SUPPORT,
                  **scope, effective_config_sha256=config_sha, stage="RTC", bands={})
    groups = {band: [] for band in ARRAYS}
    for network in networks:
        array_index = 0 if network < 7 else 1 if network < 11 else 2
        path = root / f"network{network}/window-support.yaml"
        rows = groups[ARRAYS[array_index]]
        if path.is_file():
            request = inputs / f"network{network}-input.json"
            rows.append(_network_counts(path, request, scope, config_sha, network, array_index))
        else:
            rows.append(dict(network=network, status="missing"))
    for band, rows in groups.items():
        result = dict(networks=rows, decision="incomplete", entering=None, excluded=None,
                      percent=None)
        if rows and all(r["status"] == "assessed" for r in rows):
            entering = sum(r["entering"] for r in rows)
            excluded = sum(r["excluded"] for r in rows)
            result.update(entering=entering, excluded=excluded,
                          percent=100 * excluded / entering if entering else None,
                          decision=band_decision(entering, excluded))
        report["bands"][band] = result
    return report


def _network_counts(path, request, scope, config_sha, network, array_index):
    data = path.read_bytes()
    native = yaml.safe_load(data)
    request_bytes = request.read_bytes()
    bound = json.loads(request_bytes)
    identity = {**scope, "network": network}
    if (
        native["schema"] != "point-science-window-support/v1"
        or native.get("roster_state") != "stable"
        or native.get("interval") != "acquisition"
        or native["input_sha256"] != hashlib.sha256(request_bytes).hexdigest()
        or native["policy"] != WINDOW_SUPPORT or bound["window_support"] != WINDOW_SUPPORT
        or any(type(native[k]) is not int or native[k] != v or bound[k] != v
               for k, v in identity.items())
        or type(native["band"]) is not int or native["band"] != array_index
        or native["effective_config_sha256"] != config_sha
        or bound["effective_config"]["sha256"] != config_sha
    ):
        raise ValueError(f"foreign or unfinished RTC window support evidence in {path}")
    roster = native["roster"]
    expected = [d["channel"] for d in bound["detectors"]]
    actual = [d["channel"] for d in roster]
    identities = [d["detector_occurrence"] for d in roster]
    if (
        any(type(c) is not int or c < 0 for c in actual + expected)
        or sorted(actual) != sorted(expected) or len(set(expected)) != len(expected)
        or any(not isinstance(d, str) or not d for d in identities)
        or len(set(identities)) != len(identities)
    ):
        raise ValueError(f"RTC detector roster differs in {path}")
    states = {"prior_ineligible", "retained", "support_excluded"}
    if any(d["state"] not in states or
           (d["state"] != "retained" and not d.get("reason")) for d in roster):
        raise ValueError(f"invalid RTC support decision in {path}")
    excluded = [d for d in roster if d["state"] == "support_excluded"]
    prior = sum(d["state"] == "prior_ineligible" for d in roster)
    return dict(network=network, status="assessed", entering=len(roster) - prior,
                excluded=len(excluded), prior_ineligible=prior, detectors=excluded,
                receipt=dict(path=str(path), sha256=hashlib.sha256(data).hexdigest()))


def bind_native_acquisition(report, path, bind):
    """Check the observation-wide native decision against its exact network inputs."""
    checked = bind(path)
    observation = yaml.safe_load((path.parent / "observation-receipt.yaml").read_bytes())
    published = observation["acquisition_window_support"]
    if published["sha256"] != checked["sha256"] or Path(published["path"]).resolve() != path.resolve():
        raise ValueError("native acquisition decision differs from observation receipt")
    native = yaml.safe_load(path.read_bytes())
    if (native.get("schema") != "point-science-acquisition-band-support/v1"
        or any(native.get(k) != report[k] for k in
               ("observation", "subobservation", "scan", "effective_config_sha256", "policy"))
        or set(native["bands"]) != set(ARRAYS)):
        raise ValueError("foreign native acquisition decision")
    for band, audit in report["bands"].items():
        decision = native["bands"][band]
        if any(decision.get(k) != audit[k] for k in ("entering", "excluded", "decision")):
            raise ValueError(f"native and audited RTC counts differ for {band}")
        expected = {r["network"]: (r["receipt"]["sha256"], r["entering"], r["excluded"])
                    for r in audit["networks"]}
        rows = decision["networks"]
        actual = {r["network"]: (r["receipt_sha256"], r["entering"], r["excluded"])
                  for r in rows}
        if len(actual) != len(rows) or actual != expected:
            raise ValueError(f"native and audited RTC network receipts differ for {band}")
    report["native_decision"] = checked


def require_acquisition(report):
    for band, row in report["bands"].items():
        if row["decision"] != "continue":
            raise RuntimeError(f"RTC support {row['decision']} for {band}: "
                               f"{row['excluded']} of {row['entering']}; see window-support.json")


def bind_cycle_support(stage, bundle, array, bind):
    """Authenticate the native per-window decisions that produced this map plan."""
    path = stage / f"window-support-{array}.yaml"
    plan = stage / "products" / array / "plan.yaml"
    if bind(plan)["sha256"] != bundle["files"]["plan.yaml"]:
        raise ValueError(f"changed {array} window support plan")
    bound = bind(path)
    # The native writer attaches this digest only after all windows passed.
    if yaml.safe_load(plan.read_bytes()).get("window_support_sha256") != bound["sha256"]:
        raise ValueError(f"unbound {array} window support decisions")
    return bound
