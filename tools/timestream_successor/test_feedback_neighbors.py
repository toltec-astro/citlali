"""A missing neighbor is reportable in POINT; an invalid operand is unusable."""
import numpy as np
import pytest
from astropy.io import fits

import configured_point_feedback as feedback
from point_fruit_trajectory import candidate_guard
from test_configured_point_products import native_map


@pytest.mark.parametrize("invalid_selected", [False, True])
def test_configured_point_feedback_with_unsupported_neighbor(tmp_path, monkeypatch, invalid_selected):
    original = feedback.candidate
    contact = {}

    def candidate_with_hole(*args, **kwargs):
        result = original(*args, **kwargs)
        admitted, valid, values = result["selected"], result["valid"], result["candidate"]
        # Use one diagonal neighbor to exercise the eight-connected rule.
        admitted[:] = False
        values[valid] = 0.
        row, col = result["summary"]["anchor_row_column"]
        admitted[row, col] = True
        values[row, col] = 42.
        valid[row + 1, col + 1] = False
        values[row + 1, col + 1] = np.nan
        if invalid_selected:
            admitted[row + 1, col + 1] = True
        contact.update(row=row, col=col)
        return result

    monkeypatch.setattr(feedback, "candidate", candidate_with_hole)
    _, record = feedback.initialize(native_map(tmp_path / "map"), tmp_path / "feedback")
    if invalid_selected:
        assert record["status"] == "stopped"
        assert "unsupported admitted feedback" in record["cause"]
        assert record["model_path"] is None
        return
    assert record["status"] == "ready"
    assert "borders 1 unsupported pixel" in record["warning"]
    with fits.open(record["model_path"]) as f:
        planes = {name: f[name].data for name in ("ADMITTED", "VALID", "CANDIDATE")}
        row, col = contact["row"], contact["col"]
        assert planes["CANDIDATE"][row,col] == 42.
        hole = (row + 1, col + 1)
        assert not planes["VALID"][hole] and not planes["ADMITTED"][hole]
        assert np.isnan(planes["CANDIDATE"][hole])
        h = f[0].header
        np.testing.assert_allclose(record["unsupported_neighbor_offsets_arcsec"], [[
            (hole[1]+1-h["CRPIX1"])*h["CDELT1"], (hole[0]+1-h["CRPIX2"])*h["CDELT2"]]])
        with pytest.raises(ValueError, match="unsupported contact"):
            candidate_guard(planes, feedback.learner_header(h))
