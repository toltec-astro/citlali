# POINT and SCIENCE detector support trial

Grant Wilson authorized this bounded candidate on 2026-12-01. In each physical processing window, each observing band gets its own detector-loss decision. Grant owns all builds, tests, execution, transfers, and sky assessment.

## Authority and scope

The clean local baseline is `codex/refactor-mainline` at `977f5c8e34bd54aed8d7549adafb0aafadad6b3d`. The candidate branch is `codex/point-science-window-support-20261201`, in the BEAM workspace’s `point-science-support-trial/source` worktree. This is one Tier 2 successor implementation increment. Engineering governance, timestream successor governance, review and conformance, current state, scientific conventions (native network time, array identities, validity and required outputs), and ADR 0018 apply. The owner’s window policy and the collected POINT 137554 replay are the scientific decision and observation evidence, respectively.

Activation is explicit through `successor.rtc.window_support: per-band-33-percent-v1` on configured weighted POINT or SCIENCE. The trial exercises the existing paired readout, frequency analysis, optical selection, network cleaning, inverse-noise weighting and configured map consumers.

## Support and ownership

RTC evaluates the requested spectral comparison over one detector acquisition. The four-second Fourier windows contribute to that comparison. A positive sample-support diagnosis excludes the paired detector for the acquisition. The producer records the original scientific reason alongside the detector occurrence and channel. Independent upstream rejection is reported separately. Known losses cannot seed events, serve as donors or contribute science samples. Shared estimates affected by a membership change must be regenerated from the original inputs.

PTC evaluates the support needed by the existing estimator on each of its network-local processing segments. It keeps the underlying sample flags and each network’s native pointing assignment. Only support decisions are combined by physical interval across networks. The interval’s entering population includes applicable upstream support losses and the detectors otherwise eligible for that measurement. Count each detector once. A later independent segment can use a detector again. Insufficient support is distinct from corrupt identities, cadence, nonfinite arithmetic or a failed required product.

For N entering detectors and D verified support losses, stop before public map publication if 100D exceeds 33N in any observing band. An empty required population is unavailable. Report entering and excluded counts, identities, reasons and decision. Keep each observation distinct in a SCIENCE coadd.

## Qualification and operational boundary

The Ubuntu/Unity Spack target is `unity-gcc13`, DAG `nuefnc6fkaul2m5x7l2x6qbblvsxezoe`. Native and configured fixtures cover the strict percentage boundary, local detector recovery, donor removal, integrity failures, evidence bindings, and moving native-time pointing. The first observation is POINT 137554 with the original received config and inputs. NW7/308 and NW9/37 had longest eligible stretches of 404 and 329 samples, versus 488 required. Channel 0 on each network supplied 25 windows. Verify those four decisions, all participating networks, all three bands, and the pointing-table disposition. Missing input/clock/integrity evidence and an ineligible pointing table keep their original meanings.

The designated Unity write root is `/work/toltec/commissioning2025-refactor/beammaps/pilot-137573/window-support-trial`. The trial has its own build, logs, reduction and qualified receipts. Preserve the original runs. Representative SCIENCE sky data, broader CTest and config gates, resource measurements and owner review remain pending. Integration, promotion of the pointing table into the 137573 BEAM project, production activation, push and cleanup require separate decisions.
