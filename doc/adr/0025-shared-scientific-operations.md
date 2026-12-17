# 0025 · One owner for each shared scientific operation

Owner direction, 17 December 2026. Applies to POINT, BEAM and SCIENCE.

## Decision

Every scientific operation used by multiple reduction modes must have one
implementation owner. Each difference must be explicit in the effective
processing plan, scientifically justified and covered by regression tests.

A shared executable is insufficient. A consumer can bypass a common disk
test by inventing a different center, or duplicate a noise estimator after
another mode fixes it. Resolve the choice once at the appropriate stage.
Pass immutable typed facts, including units, native support and missing-data
semantics, to its consumers. Record the effective choice, its version and
realized exceptions in the reduction evidence. Keep adapters concerned
with input representation. Keep scientific policy out of launch scripts.

## Review

For each change trace POINT, BEAM and SCIENCE from input to consumer.
For identical policies compare results on identical data, including gaps
and moving pointing. For different policies exercise the intended divergence
and its boundary. Add the consumer checks to shared qualification.
Keep named historical controls isolated. New quality vetoes require the
[archive review](../REDUCTION_ROBUSTNESS.md) before adoption.

Different readout observables, projection frames, response models and noise
estimators can justify different plans. Do not create a generic processor
framework or require every mode to use every operation. Revisit by a later
recorded architecture decision if these constraints cease to fit.
