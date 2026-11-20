# Compare selected KIDs models

Build Citlali against the coordinated Kidscpp and Tula source revisions supplied
with the comparison. Keep the scientific map configuration fixed while changing
the selected KIDs model. Record the raw inputs, selected calibration, effective
configuration and exact executable revision for each run.

## Select a model on a network data item

```yaml
data_items:
  - meta: {interface: toltec0}
    filepath: /absolute/path/to/science.nc
    stubs:
      - filepath: /absolute/path/to/science_kids_model_stub.nc
        mode: override
```

Insert this fragment in the corresponding existing input. The raw NetCDF remains
the base. An exact ECSV selection uses `model_params: {filepath: ...}` instead
of `stubs`. The two selections are mutually exclusive. The selected model must
describe the consuming acquisition's channel identity and probe frequencies.

Citlali uses the shared Kidscpp reader and solver. It preserves calibration and
sample flags in the timestream diagnostics and propagates rejected samples into
map masks. Joint recovery requires explicit detector/component bindings in the
APT; a channel number alone does not establish detector identity.

The consumer currently processes one timestream block per input. Comparing both
Tune sweep blocks does not establish support for several timestream blocks in
one acquisition. Telescope-coordinate corrections, changes to observation output
names, beammap convergence and other map algorithms are separate changes.

## Verify the handoff

Run the native test suite. `TOLTECA_KIDS_MODEL_MANIFEST` enables the recorded
standalone/Citlali sample comparison; `TOLTECA_JOINT_MAP_MANIFEST` enables recorded
joint-recovery, APT identity and mask checks. Without those manifests, the
corresponding tests report skips. Use a writable copy of the joint manifest in
an output directory: that test writes diagnostic products beside the manifest.

These checks qualify model consumption. A pointing comparison additionally
requires the affected observation, raw calibration, APT, pointing corrections
and the same scientific settings. Passing library tests does not establish the
cause of an observed pointing discrepancy.
