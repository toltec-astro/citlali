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

## Nonlinear model consumption

Full nonlinear joint reports are consumed through Kidscpp's common ECSV/stub
reader. Citlali does not serialize or approximate them separately. Grouped
solving preserves the full gain, nonlinear drive and branch, resonator identity,
and ambiguity flags. A successful fit or full-rank Jacobian does not guarantee
unique timestream solutions; ambiguous samples remain masked.

`TOLTECA_COMMON_MODEL_MANIFEST` enables `CommonNonlinearReportUsesNativeSolvingWithoutLoss`.
Its cases provide the raw `source`, selected `stub`, sample count, complete
`model_report`, and Python `fr`, `r`, `flags` arrays. The test compares the actual
Citlali data-item path with direct native solving and checks Python sample
validity. Controlled real-fit trajectories are checked separately in Tolteca.

## Sweep-anchored solving

Kidscpp now selects a coupled group's initial solution near the fitted sweep
state and tracks subsequent samples from the last accepted state. Every sample
is checked against independent starts. Multiple admissible solutions remain
flagged. The default component-wise motion limit is 0.25 in reference loss and
full-linewidth coordinates; it is an explicit assumption about detector motion.

Citlali starts each independently processed scan segment at the sweep anchor.
Within a segment, packet-counter gaps and nonfinite samples discard continuity.
The recovery metadata records the branch-selection policy and motion limit.
Parallel segments do not share mutable state. Passing these checks does not
repair a poor calibration model. See the coordinated model-report specification
for the complete policy and the local 145609 measured-stream parity test.

Set `kids.solver.joint_state_step_max` in the Citlali configuration to override
the default limit. The saved recovery metadata retains the effective value.
