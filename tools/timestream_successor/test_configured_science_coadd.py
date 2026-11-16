"""Focused owner-run coverage of the configured SCIENCE bracket-pair route."""

from copy import deepcopy
import json
import math

import numpy as np
import pytest
import yaml
from astropy.io import fits

import configured_point_cli as cli
import configured_science_cli as science
from configured_map_frames import SCIENCE_FRAME
from configured_point_config import ARRAYS, BRACKET_OBSERVATIONS, load_coadd_members
from configured_point_products import EMPIRICAL_FAMILY, EMPIRICAL_INTERPRETATION
from point_empirical_io import exact_header
from test_configured_science import bracket_config, science_config, config  # pytest fixtures


@pytest.fixture
def pair(bracket_config):
    cfg = deepcopy(bracket_config)
    second = deepcopy(cfg["inputs"][0])
    second["meta"]["name"] = "152392_0_2"
    second["cal_items"][1]["pointing_offsets"][0]["value_arcsec"] = [-7.0, -8.0]
    cfg["inputs"].append(second)
    cfg["coadd"] = {"enabled": True}
    cfg["runtime"].update(output_dir="output", n_threads=16)
    cfg["successor"]["map"].update(pixel_size_arcsec=2.0, coverage_cut=0.15)
    cfg["successor"]["map"]["target_grid"].update(rows=3, columns=3)
    cfg["successor"]["cleaning"]["ranks"] = dict.fromkeys(ARRAYS, 10)
    return cfg


@pytest.mark.parametrize(
    "defect", ["duplicate", "reverse", "short", "offsets", "weight", "feedback"]
)
def test_invalid_member_plan_never_opens_native(pair, tmp_path, monkeypatch, defect):
    if defect == "duplicate":
        pair["inputs"][1] = pair["inputs"][0]
    elif defect == "reverse":
        pair["inputs"].reverse()
    elif defect == "short":
        pair["inputs"].pop()
    elif defect == "offsets":
        pair["inputs"][1]["cal_items"][1]["pointing_offsets"].pop()
    elif defect == "weight":
        pair["coadd"]["inverse_variance"] = True
    else:
        pair["successor"]["feedback"]["enabled"] = True
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(pair))
    monkeypatch.setattr(cli.subprocess, "check_output", lambda *a, **k: pytest.fail("native ran"))
    with pytest.raises(ValueError):
        science.execute(path, tmp_path / "no-binary", launch_dir=tmp_path)
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize(
    "defect",
    [None, "second_failed", "checksum", "wcs", "missing_array", "write", "receipt", "binary"],
)
def test_two_member_lifetimes_and_required_output(pair, tmp_path, monkeypatch, defect):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(pair))
    binary = tmp_path / "native"
    binary.write_bytes(b"fixture")
    original = deepcopy(pair)
    assert len(load_coadd_members(pair, tmp_path)) == 2 and pair == original
    monkeypatch.setattr(cli.subprocess, "check_output", lambda *a, **k: "fixture")
    events = []

    def observe(directory, request, native, version, launch, source, received, lifetime):
        (item,) = request.effective_config["inputs"]
        obs = int(item["meta"]["name"].split("_")[0])
        index = BRACKET_OBSERVATIONS.index(obs)
        assert item["cal_items"][1] == pair["inputs"][index]["cal_items"][1]
        assert source["sha256"] == cli.digest(path) and yaml.safe_load(received) == pair
        assert events == ([] if index == 0 else [("start", 152390), ("closed", 152390)])
        events.append(("start", obs))
        lifetime.callback(events.append, ("closed", obs))
        if index and defect == "second_failed":
            raise ValueError("fixture observation failure")
        raw = directory / str(obs) / "raw"
        raw.mkdir(parents=True)
        rows = []
        data = np.array([[np.nan, 2.0, 4.0], [6.0, np.nan, np.nan], [np.nan, np.nan, np.nan]])
        if index:
            data[0] = [np.nan, np.nan, 8.0]
            data[1] = [2.0, 0.0, np.nan]
        grid = pair["successor"]["map"]["target_grid"]
        for array in ARRAYS:
            wcs = dict(
                SCIENCE_FRAME,
                CRPIX1=2.0,
                CRPIX2=2.0,
                CDELT1=-2 / 3600,
                CDELT2=2 / 3600,
                CRVAL1=math.degrees(grid["center_ra_rad"]),
                CRVAL2=math.degrees(grid["center_dec_rad"]),
            )
            if defect == "wcs" and index and array == ARRAYS[-1]:
                wcs["CRPIX1"] += 1
            header = exact_header(
                fits.Header(dict(wcs, ARRAY=array, BUNIT="mJy/beam", NOMBFWHM=10.0))
            )
            product = raw / f"toltec_science_{obs}_{array}_successor.fits"
            with fits.HDUList(
                [
                    fits.PrimaryHDU(data, header=header),
                    fits.ImageHDU(np.isfinite(data).astype("u1"), name="SCI_SUPPORT"),
                ]
            ) as hdus:
                hdus.writeto(product, checksum=True)
            with fits.open(product) as hdus:
                wcs = {k: hdus[0].header[k] for k in wcs}
            rows.append(
                dict(
                    array=array,
                    observation=obs,
                    coadd=False,
                    native_cycle_index=0,
                    coefficient_family=EMPIRICAL_FAMILY,
                    coefficient_interpretation=EMPIRICAL_INTERPRETATION,
                    signal_units="mJy/nominal beam",
                    WCS=wcs,
                    nominal_beam_fwhm_arcsec=10.0,
                    native_product_identity=f"{obs}-{array}",
                    map=product.name,
                    sha256=cli.digest(product),
                )
            )
        if index and defect == "checksum":
            rows[-1]["sha256"] = "0" * 64
        if index and defect == "missing_array":
            rows.pop()
        member = dict(
            inputs=dict(observation=obs, pointing_metadata=dict(meta=dict(source="NGC4449"))),
            final_cycle=0,
            feedback=dict(applied_feedback_applications=0),
            status="completed",
            products=rows,
        )
        member["executable"] = cli.bind(binary)
        if index and defect == "binary":
            member["executable"]["sha256"] = "f" * 64
        cli.write_json(directory / "RUN.json", member)
        return member

    monkeypatch.setattr(cli, "_run_observation", observe)
    if defect is None:
        from configured_science_coadd import ObservationMean

        add = ObservationMean.add

        def reject_and_retry(self, obs, raw, member):
            if obs == BRACKET_OBSERVATIONS[-1]:
                bad = deepcopy(member)
                bad["products"][-1]["sha256"] = "0" * 64
                with pytest.raises(ValueError, match="parent FITS changed"):
                    add(self, obs, raw, bad)
                assert self.observations == [BRACKET_OBSERVATIONS[0]]
            add(self, obs, raw, member)

        monkeypatch.setattr(ObservationMean, "add", reject_and_retry)
    if defect == "receipt":
        write_json = cli.write_json

        def fail_receipt(path, record):
            if path.name == ".RUN.pending" and record["status"] == "completed":
                raise OSError("final receipt failure")
            write_json(path, record)

        monkeypatch.setattr(cli, "write_json", fail_receipt)
    if defect == "write":
        write = fits.HDUList.writeto

        def fail_late(self, filename, *args, **kwargs):
            if str(filename).endswith("a2000_m0_coadd.fits"):
                raise OSError("required coadd failed")
            return write(self, filename, *args, **kwargs)

        monkeypatch.setattr(fits.HDUList, "writeto", fail_late)
    root = tmp_path / "output/redu00"
    if defect:
        with pytest.raises((ValueError, OSError)):
            science.execute(path, binary, launch_dir=tmp_path)
        failed = json.loads((root / ".coadd-pending/RUN.json").read_text())
        assert failed["status"] == "failed" and failed["products"] == []
        assert not (root / "coadd").exists()
        return
    assert science.execute(path, binary, launch_dir=tmp_path) == root
    assert events[-1] == ("closed", 152392)
    run = json.loads((root / "coadd/RUN.json").read_text())
    assert run["status"] == "completed" and len(run["products"]) == 3
    for product in run["products"]:
        assert [p["observation"] for p in product["parents"]] == list(BRACKET_OBSERVATIONS)
        with fits.open(root / "coadd" / product["filename"]) as saved:
            counts = np.array([[0, 1, 2], [2, 1, 0], [0, 0, 0]])
            expected = np.array([[np.nan, 2.0, 6.0], [4.0, 0.0, np.nan], [np.nan, np.nan, np.nan]])
            np.testing.assert_array_equal(saved[0].data, expected)
            np.testing.assert_array_equal(saved["OBS_COUNT"].data, counts)
            np.testing.assert_array_equal(saved["SCI_SUPPORT"].data, counts > 0)
            assert all(h.verify_checksum() == h.verify_datasum() == 1 for h in saved)
