"""Owner-run inspection of the eligible fit starts in the two saved Neptune NW3 sweeps."""
import csv
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml
from tollan.config import RuntimeContext
from tolteca_kids._model_fit import fit_python
from tolteca_kids.model_fit import ModelFitConfig
from tolteca_kids.runner import run_sources
from tolteca_kidsproc.analysis import KidsModelAnalysis

ROOT = Path.home() / "work_toltec/local_data/beammaps_refactor/neptune_157335_v3"
NW = ROOT / "frequency-sweep-tests/nw3"
FAILED = NW / "attempt-gk9elv1t/fit"


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Changed input: {path}")


def eligible_starts(block, config):
    # Use the actual masking, plan generation and group screening in fit_python.
    # Capture its output at the optimizer boundary and stop this block there.
    class PlanReady(Exception):
        pass

    def capture(analysis, sweep, plan, **kwargs):
        raise PlanReady(plan, analysis.qr_bounds)

    with patch.object(KidsModelAnalysis, "__call__", capture):
        try:
            fit_python(block, config, None)
        except PlanReady as result:
            return result.args
    raise RuntimeError("Fitter did not expose the expected plan")


def bounds_rows(block, plan, limits, probes):
    gids = plan.group_id.values
    rids = plan.resonator_id.values
    for group in dict.fromkeys(gids.tolist()):
        group_mask = gids == group
        channels = sorted(set(map(int, plan.chan.values[group_mask])))
        for rid in dict.fromkeys(rids[group_mask].tolist()):
            mask = group_mask & (rids == rid)
            first = np.flatnonzero(mask)[0]
            fr = float(plan.fr_initial.values[first])
            qr = 1 / (2 * float(plan.r_initial.values[first]))
            if "fr_search_min" in plan:
                lo = float(plan.fr_search_min.values[first])
                hi = float(plan.fr_search_max.values[first])
            else:
                lo, hi = fr - fr / qr, fr + fr / qr
            qlo, qhi = limits
            failures = []
            if not (np.isfinite([lo, hi]).all() and 0 < lo < fr < hi):
                failures.append("frequency_bounds")
            if not (0 < qlo < qhi and np.isfinite(qhi) and qlo <= qr <= qhi):
                failures.append("Q_bounds")
            own = sorted(set(map(int, plan.chan.values[mask])))
            yield dict(block=block, group=group, resonance=rid, fr_hz=fr, lo_hz=lo, hi_hz=hi,
                       Q_start=qr, Q_min=qlo, Q_max=qhi, reason=" ".join(failures) or "in_bounds",
                       component_probes=" ".join(map(str, own)), group_probes=" ".join(map(str, channels)),
                       group_probe_uids=" ".join(str(probes[c]) for c in channels))


def main():
    config_path = FAILED / "fit.yaml"
    verify(config_path, "4a075521c4b6459c2b18c387a0b03e31bcfd41fbaebea3dcabc742ed0739f118")
    manifest, = json.loads((FAILED / "acquisitions.json").read_text())
    tune = Path(manifest["tune"])
    verify(tune, "901007fbe7e2d2116907fb560599a68cdcb5d85b47160dc1b3a1813c9ec6a3ff")
    with (ROOT / "binding/probe-bindings.csv").open() as stream:
        ledger = [r for r in csv.DictReader(stream) if int(r["nw"]) == 3 and r["selected"] == "True"]
    probes = {int(r["probe_channel"]): int(r["uid"]) for r in ledger}
    selected, = {int(r["block"]) for r in ledger}
    if len(probes) != len(ledger) or (probes[297], probes[240]) != (1931, 1874):
        raise ValueError("Unexpected science probe binding")
    cfg = yaml.safe_load(config_path.read_text())
    kids = cfg["kids"]
    model_config = ModelFitConfig.model_validate(kids.pop("model_fit"))
    kids.pop("model_fit_plot", None)
    kids["output"]["enabled"] = False
    rows, seen = [], []
    for uid, tree in run_sources([tune], RuntimeContext(cfg)):
        for block in tree.toltec_kids.blocks:
            number = int(block.meta.block)
            if uid != "tcs-157335-0-1" or block.meta.interface != "toltec3" or number in seen:
                raise ValueError("Unexpected sweep identity")
            seen.append(number)
            plan, limits = eligible_starts(block, model_config)
            rows.extend(bounds_rows(number, plan, limits, probes))
    if sorted(seen) != [0, 1] or not rows:
        raise ValueError("Incomplete two-sweep inspection")
    output = NW / "seed-bounds.csv"
    temporary = output.with_suffix(".partial")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)
    for number in seen:
        bad = [r for r in rows if r["block"] == number and r["reason"] != "in_bounds"]
        print(f"Sweep block {number} (selected={number == selected}): {len(bad)} invalid starts")
        for r in bad:
            print(f"  group {r['group']}, resonance {r['resonance']}: {r['reason']}; "
                  f"Q={r['Q_start']:.8g}, group probe UIDs {r['group_probe_uids']}")
    print(output)


if __name__ == "__main__":
    main()
