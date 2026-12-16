"""Shared POINT/SCIENCE support gate, exercised before public maps or coadds."""
import hashlib
import json

import pytest
import yaml

from configured_point_config import load_request, WINDOW_SUPPORT
from configured_window_support import acquisition_report, require_acquisition, band_decision
from test_configured_point_config import config
from test_configured_point_v2_config import weighted_config
from test_configured_science import science_config


@pytest.mark.parametrize("case", ["weighted_config", "science_config"])
def test_policy_is_opt_in_for_configured_modes(case, request, tmp_path):
    received = request.getfixturevalue(case)
    before = load_request(received, tmp_path).effective_config["successor"]["rtc"]
    assert "window_support" not in before
    received["successor"]["rtc"]["window_support"] = WINDOW_SUPPORT
    assert load_request(received, tmp_path).effective_config["successor"]["rtc"]["window_support"] == WINDOW_SUPPORT
    received["successor"]["rtc"]["window_support"] = "ignore-errors"
    with pytest.raises(ValueError, match="window_support"):
        load_request(received, tmp_path)


def test_unweighted_profile_does_not_claim_support_handling(config, tmp_path):
    config["successor"]["rtc"]["window_support"] = WINDOW_SUPPORT
    with pytest.raises(ValueError, match="requires weighted"):
        load_request(config, tmp_path)


def test_each_network_receives_policy(tmp_path):
    from test_configured_point_inputs import fixture, run
    config, launch, profiles = fixture(tmp_path)
    config["successor"] = dict(rtc=dict(window_support=WINDOW_SUPPORT))
    prepared = run(config, launch, profiles)
    for nw in prepared["networks"]:
        native = json.loads((prepared["effective_config"].parent / f"network{nw}-input.json").read_text())
        assert native["window_support"] == WINDOW_SUPPORT


def make_report(tmp_path, populations, *, effective=None, observation=137554, output=None):
    if effective is None:
        effective = tmp_path / "config.yaml"
        effective.write_text("example")
    output = output or tmp_path
    sha = hashlib.sha256(effective.read_bytes()).hexdigest()
    scope = dict(observation=observation, subobservation=0, scan=2)
    for nw, (n, excluded, prior) in populations.items():
        rows = []
        for channel in range(n + prior):
            state = "prior_ineligible" if channel >= n else "support_excluded" if channel < excluded else "retained"
            rows.append(dict(channel=channel, detector_occurrence=f"net{nw}/ch{channel}",
                             state=state, reason=state))
        inputs = dict(window_support=WINDOW_SUPPORT, network=nw, **scope,
                      detectors=[dict(channel=r["channel"]) for r in rows], effective_config=dict(sha256=sha))
        encoded = json.dumps(inputs).encode()
        (tmp_path / f"network{nw}-input.json").write_bytes(encoded)
        target = output / f"network{nw}/window-support.yaml"
        target.parent.mkdir(parents=True)
        target.write_text(yaml.safe_dump(dict(schema="point-science-window-support/v1",
                         policy=WINDOW_SUPPORT, interval="acquisition", roster_state="stable", **scope, network=nw,
                         band=0 if nw < 7 else 1 if nw < 11 else 2,
                         effective_config_sha256=sha, input_sha256=hashlib.sha256(encoded).hexdigest(), roster=rows)))
    return dict(networks=list(populations), effective_config=effective, **scope)


def native_receipt(report):
    bands = {}
    for band, audit in report["bands"].items():
        rows = [dict(network=r["network"], entering=r["entering"], excluded=r["excluded"],
                     receipt_sha256=r["receipt"]["sha256"]) for r in audit["networks"]]
        bands[band] = {k: audit[k] for k in ("entering", "excluded", "decision")}
        bands[band]["networks"] = rows
    return dict(schema="point-science-acquisition-band-support/v1", bands=bands,
                **{k: report[k] for k in ("observation", "subobservation", "scan",
                                          "policy", "effective_config_sha256")})


def write_native_receipt(path, native):
    from configured_point_cli import bind
    path.write_text(yaml.safe_dump(native))
    receipt = {"acquisition_window_support": bind(path)}
    (path.parent / "observation-receipt.yaml").write_text(yaml.safe_dump(receipt))


def test_percent_is_pooled_within_each_band_only(tmp_path):
    prepared = make_report(tmp_path, {0:(100,33,2), 7:(20,10,1), 9:(80,0,3), 11:(100,34,0)})
    report = acquisition_report(prepared, tmp_path)
    short, middle, long = (report["bands"][band] for band in ("a1100","a1400","a2000"))
    assert (short["decision"], short["percent"]) == ("continue",33)
    assert (middle["decision"], middle["excluded"], middle["entering"]) == ("continue",10,100)
    assert long["decision"] == "stop"
    with pytest.raises(RuntimeError, match="34 of 100"):
        require_acquisition(report)
    assert band_decision(3,1) == "stop"


def test_missing_population_and_empty_roster_have_no_fraction(tmp_path):
    prepared = make_report(tmp_path, {0:(100,0,0), 7:(0,0,5), 11:(100,0,0)})
    (tmp_path / "network0/window-support.yaml").unlink()
    report = acquisition_report(prepared, tmp_path)["bands"]
    assert report["a1100"]["decision"] == "incomplete" and report["a1100"]["excluded"] is None
    assert report["a1400"]["decision"] == "unavailable" and report["a1400"]["percent"] is None


@pytest.mark.parametrize("defect", ["occurrence", "channel", "reason", "input", "config", "observation", "network", "state"])
def test_foreign_or_malformed_evidence_is_an_error(tmp_path, defect):
    prepared = make_report(tmp_path, {7:(2,1,0)})
    path = tmp_path / "network7/window-support.yaml"
    data = yaml.safe_load(path.read_text())
    if defect == "occurrence":
        data["roster"][1]["detector_occurrence"] = data["roster"][0]["detector_occurrence"]
    elif defect == "channel":
        data["roster"][1]["channel"] = 8
    elif defect == "reason":
        data["roster"][0]["reason"] = ""
    elif defect == "state":
        data["roster"][0]["state"] = "numerical_failure"
    elif defect == "input":
        data["input_sha256"] = "1"*64
    elif defect == "config":
        data["effective_config_sha256"] = "1"*64
    else:
        data[defect] += 1
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        acquisition_report(prepared, tmp_path)


def test_bound_segment_plan_required_before_publication(tmp_path):
    from configured_point_cli import bind
    from configured_window_support import bind_cycle_support
    root = tmp_path / "products/a1400"
    root.mkdir(parents=True)
    evidence = tmp_path / "window-support-a1400.yaml"
    evidence.write_text("status: pass")
    plan = root / "plan.yaml"
    plan.write_text(yaml.safe_dump(dict(window_support_sha256=bind(evidence)["sha256"])))
    bundle = dict(files={"plan.yaml":bind(plan)["sha256"]})
    assert bind_cycle_support(tmp_path, bundle, "a1400", bind) == bind(evidence)
    evidence.write_text("changed")
    with pytest.raises(ValueError, match="unbound"):
        bind_cycle_support(tmp_path, bundle, "a1400", bind)


@pytest.mark.parametrize(("fixture_name", "mode"), [("weighted_config","pointing"), ("science_config","science")])
def test_band_stop_precedes_first_map_and_retains_receipt(fixture_name, mode, request, monkeypatch, tmp_path):
    import configured_point_cli as cli
    import configured_point_weighted as weighted

    received = request.getfixturevalue(fixture_name)
    received["runtime"]["output_dir"] = str(tmp_path / "reduced")
    received["successor"]["rtc"].update(window_support=WINDOW_SUPPORT, disturbance_exclusion="disabled")
    received["successor"]["products"]["retain_intermediates"] = True
    config_path = tmp_path / "requested.yaml"
    config_path.write_text(yaml.safe_dump(received))
    binary = tmp_path / "native"
    binary.write_bytes(b"fixture")
    monkeypatch.setattr(cli.subprocess, "check_output", lambda *args, **kwargs: "fixture")
    def prepare(effective, destination, **kwargs):
        destination.mkdir()
        result = make_report(destination, {0:(20,0,0), 7:(20,8,0), 11:(20,0,0)})
        path = destination / "observation.json"
        path.write_text("{}")
        result.update(observation_request=path, bindings=[])
        return result
    def native(binary, request, directory, **kwargs):
        from shutil import copytree
        assert kwargs["terminal"] == "cal"
        for nw in (0,7,11):
            copytree(request.parent / f"network{nw}", directory / f"products/network{nw}")
        prepared = dict(effective_config=request.parent / "config.yaml", networks=[0,7,11],
                        observation=137554, subobservation=0, scan=2)
        report = acquisition_report(prepared, directory / "products")
        write_native_receipt(directory / "products/acquisition-window-support.yaml", native_receipt(report))
        return dict(terminal="cal")
    monkeypatch.setattr(cli, "prepare", prepare)
    monkeypatch.setattr(cli, "native_call", native)
    monkeypatch.setattr(weighted, "execute", lambda *a, **kw: pytest.fail("map attempted"))
    with pytest.raises(RuntimeError, match="a1400: 8 of 20"):
        cli.execute(config_path, binary, launch_dir=tmp_path, mode=mode)
    reduction = tmp_path / "reduced/redu00"
    saved = json.loads((reduction / "RUN.json").read_bytes())
    assert saved["status"] == "failed" and saved["products"] == []
    assert saved["window_support"] == cli.bind(reduction / "window-support.json")
    assert not (reduction / "137554").exists()


@pytest.mark.parametrize("science", [False, True])
def test_zero_loss_observation_delivers_all_three_maps(science, request, tmp_path, monkeypatch):
    from test_configured_point_weighted import _weighted_cli_handoff_case

    received = request.getfixturevalue("science_config" if science else "weighted_config")
    received["successor"]["rtc"]["window_support"] = WINDOW_SUPPORT

    def native(inputs, products):
        prepared = make_report(inputs, {0:(6,0,0), 7:(5,0,2), 11:(6,0,0)},
                               effective=inputs / "effective.yaml", observation=152389, output=products)
        audited = acquisition_report(prepared, products)
        write_native_receipt(products / "acquisition-window-support.yaml", native_receipt(audited))
    _weighted_cli_handoff_case(tmp_path, received, monkeypatch, retain=False,
                               science=science, rtc_evidence=native)
    reduction = tmp_path / "reduced/redu00"
    report = json.loads((reduction / "window-support.json").read_bytes())
    assert all(row["decision"] == "continue" and row["excluded"] == 0 for row in report["bands"].values())
    assert report["native_decision"]["sha256"]


def test_disagreement_with_native_authority_fails_closed(tmp_path):
    from configured_point_cli import bind
    from configured_window_support import bind_native_acquisition
    prepared = make_report(tmp_path, {0:(20,0,0), 7:(20,0,0), 11:(20,0,0)})
    audited = acquisition_report(prepared, tmp_path)
    native = native_receipt(audited)
    native["bands"]["a1400"]["networks"][0]["receipt_sha256"] = "0" * 64
    path = tmp_path / "native.yaml"
    write_native_receipt(path, native)
    with pytest.raises(ValueError, match="network receipts differ"):
        bind_native_acquisition(audited, path, bind)
