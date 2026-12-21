"""Use the commissioning Q-start screen for each actual Tune block."""
import csv
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import yaml
from astropy.table import Table
from tollan.config import RuntimeContext
from tolteca_datamodels.data_prod import DataProdStore, resolve_index
from tolteca_kids import _model_fit
from tolteca_kids.runner import run_sources

sys.path.insert(0, os.environ.get("BEAM_V3_RELEASE", str(Path.home() /
    ".codex/visualizations/2026/11/19/01a1f492-013f-7260-9bc6-8ae48693c26f/neptune-cleaning-checkpoints")))
from tune_bounds import bounds_rows


def fit(tune, recipe, seed, attempt, sweep_uid, blocks):
    table = Table.read(seed)
    nw, = set(map(int, table["nw"]))
    probes = dict(zip(map(int, table["kids_tone"]), map(int, table["uid"]), strict=True))
    root = attempt / "model-store"
    cfg = yaml.safe_load(recipe.read_text())
    cfg["kids"]["model_fit"]["analysis"]["qr_bounds"] = [500.0, 200000.0]
    cfg["kids"]["output"].update(path=str(root), namespace="comparison")
    (attempt / "fit.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    original_fit = _model_fit.fit_python
    original_screen = _model_fit.screen_plan
    seen = set()

    def inspect_block(block, config, plan):
        number = int(block.meta.block)
        if (block.meta.uid_raw_obs, block.meta.interface) != (sweep_uid, f"toltec{nw}") or number in seen:
            raise ValueError("Unexpected calibration sweep identity")

        def screen(*args, **kwargs):
            screened = original_screen(*args, **kwargs)
            bounds = tuple(kwargs["analysis"].qr_bounds)
            if bounds != (500, 200000):
                raise ValueError(f"Unexpected effective Q bounds: {bounds}")
            keys = screened.group_id.values.astype(str)
            eligible = screened.fit_eligible.values.copy()
            status = screened.fit_plan_status.values.astype(object)
            usable = screened.isel(row=np.flatnonzero(eligible))
            grouped = {}
            for row in bounds_rows(number, usable, bounds, probes):
                grouped.setdefault(str(row["group"]), []).append(row)
            flags = []
            for group, members in grouped.items():
                invalid = [r for r in members if r["reason"] != "in_bounds"]
                high = [r for r in members if r["Q_start"] > 100000]
                if invalid:
                    action = "skipped_invalid_start"
                    eligible[keys == group] = False
                    status[keys == group] = action
                elif high:
                    action = "fit_with_high_Q_start"
                    status[keys == group] = action
                else:
                    continue
                for r in members:
                    flags.append(dict(nw=nw, action=action, **r))
            with (attempt / f"block-{number}-seed-flags.csv").open("x", newline="") as f:
                fields = ["nw","action","block","group","resonance","fr_hz","lo_hz","hi_hz","Q_start",
                          "Q_min","Q_max","reason","component_probes","group_probes","group_probe_uids"]
                writer = csv.DictWriter(f, fields)
                writer.writeheader()
                writer.writerows(flags)
            screened["fit_eligible"] = ("row", eligible)
            screened["fit_plan_status"] = ("row", np.asarray(status, dtype=str))
            return screened

        # The maintained fitter uses this screen immediately before selecting its plan rows.
        # Scope the additional check to this block and retain its original full plan on disk.
        with patch.object(_model_fit, "screen_plan", screen):
            result = original_fit(block, config, plan)
        seen.add(number)
        return result

    with patch.object(_model_fit, "fit_python", inspect_block):
        targets = [uid for uid, tree in run_sources([tune], RuntimeContext(cfg))]
    if targets != [sweep_uid] or seen != set(range(blocks)):
        raise ValueError("Missing or unexpected sweep product")
    store = DataProdStore(root, namespace="comparison")
    model = Path(resolve_index(store.get_index_path(sweep_uid, "dp_raw_obs_proc")))
    (attempt / "model-index.json").write_text(json.dumps(str(model.resolve())))


if __name__ == "__main__":
    fit(*(Path(p) for p in sys.argv[1:5]), sys.argv[5], int(sys.argv[6]))
