## Development decision on 2026-12-17

Grant adopted the signal sampling change of 655db31c7 on parallel development
parent 1d154f27. The original plan below records the serial experiment.
For Neptune 137758 job 3325305, both arms agreed with the independent FITS
reconstruction in all bands. Changing weights shifted the median paired
1.4 mm flux scale by −0.404% on 1,015 common detectors. This is a check
on sensitivity to weighting. It cannot establish absolute calibration.

Full variance remains the default. The experimental branch adds a reference
cap to the same parallel source. Compare Uranus 143138 and 3C 273 134784
independently with the same per-observation V3 inputs, registered POINT
tables, full variance control and cap treatment. Use automatic dispatch.
Check actual parallel passes, native pointing, accepted detector turnover,
paired widths, calibration spread and NW8 losses. Keep the two builds and
their evidence distinct. The combined changes await owner-run qualification
and comparison. This decision grants no production or integration approval.

## Original experiment

# BEAM empirical photometry on incomplete pixel grids

Grant owns builds, tests, Unity runs and adoption. This Tier 2 experiment
starts on the clean development parent e62e686ce1cf8907d60ff5ff59727842f8677898
in ~/.codex/worktrees/beam-interpolation-20261217/citlali-refactor,
branch codex/beam-interpolation-20261217. Engineering Governance and Review
and Conformance reviewed. No new timestream processing contract. The
scientific conventions, ADRs 0018 and 0025 and REFACTOR_STATUS govern
timing, stage ownership and sequencing.

Grant's 137758 saved-map comparison interpolation385-xkwf7otv reproduced
the original medians for 385 shared contributors and 1,013 a1400 pairs.
With geometric renormalization the +2 arcsec difference fell from 13.02 to
−0.32 percentage points of peak. The median paired change in flxscale went
from +11.78% to +0.58% for templates alone and −0.11% for both steps.
All pairs survived. Those results describe the saved maps only.

## Bounded change

BEAM owns sampling from a finalized detector map at fractional row and
column relative to its fitted center. The signal and weight grids must
match. Keep finite signal, including zero, with finite positive weight.
Divide the bilinear signal sum by the sum of geometric coefficients
on these neighbors. Omit a point with no such area. Retain the original
four-corner grid boundary and full-support formula. Apply to edge median,
local peak, normalized contributors and detector amplitudes. The statistical
fit weight is still the original bilinear weight, with its existing finite
positive requirement and cap. Unsupported weight may reduce the fit
coefficient. Do not reweight interpolated signal by inverse variance.

Only empirical-template photometry and its derived values intentionally
change. No change to sample timing, projection, Gaussian fits, quality
cuts, fallback policy, flags or product schemas. Tests cover holes,
boundaries, nonfinite values, true zeros, sparse rows and the amplitude
and background at the consumer. Verify on the same CLI before replay.

## Reassessment and comparison

The previous weighting code was experimental and its activation also
selected old protection and a full eigensolve. Keep the new sampler in
its own commit. A second trial-only commit may recover the reference cap
from 60435049dc51e4fa25d8fc4f24042abcc57990f2 without those overrides.
Retain full variance as default. Both arms use current protection and N+4.
Use serial detector map dispatch while parallelism is under test.

The owner-run incremental Spack qualification includes both slews with
distinct network phases and gaps at BeamNativeTime, the shifted native
prior, source exclusion, full weighting, FRUIT and APT crossings. Then
citlali --beam-v3 on saved continuous readout for 137758 uses native
occurrence and corrected network time with +16.384 ms telescope lookup,
five passes and naive detector grids. Require equivalent input and native
pointing evidence. Compare yield, fallback, widths, positions, paired
flux scales and dispersion by band and network. Keep each arm's ordinary
library selection. Check the delivered fit against an independent sampling
of final FITS. A median near zero cannot establish absolute accuracy.

Review unexpected fit failures, calibration drift or timing mismatch before
adoption. Focused build, numerical tests, paired Unity run, broader CTest,
baseline tools, configuration preflight and independent exact-SHA review
are pending owner action. No integration, push, activation or cleanup.
