## BEAM weight comparison — 2026-12-17

This candidate carries the parallel dispatch and interpolation of 032d141a4.
BEAM_INTERPOLATION_TRIAL selects control or weighting only in paired jobs.
Qualification and comparisons on 143138 and 134784 await Grant.

## BEAM development baseline — 2026-12-17

Grant adopted [guarded N+4 for detector BEAM](BEAM_PCA_2026-12-17.md)
at `2f4b2b5a89b343aa7ae28d68a9d8add508c99103` after Unity job 3299724.
Leave `BEAM_PCA_BENCHMARK` unset in ordinary runs. At rank three with
at least 64 active detectors, request seven and remove three. Retain the
full solver for smaller groups, other ranks and failed numerical checks.
Grant adopted [explicit source protection](BEAM_PROTECTION_WEIGHTING_2026-12-17.md)
for native detector BEAM after Unity job 3305317. Keep existing full
variance weighting. The experimental reference cap stays on its trial branch.
[ADR 0025](adr/0025-shared-scientific-operations.md) records common ownership.
Grant also adopted [opt-in scan diagnostics and parallel indexing](BEAM_OUTPUT_2026-12-17.md)
from Unity job 3308923. Leave `CITLALI_SCAN_DIAGNOSTICS` and
`CITLALI_INDEX_SERIAL` unset for ordinary runs. The original exact QC gate
failed on last-digit RMS and S/N differences. The scoped saved-table rescore
passed for 3308923 (maximum seven binary64 steps, limit eight). The output comparison used N+4 without explicit protection.
Grant adopted [parallel detector maps](BEAM_MAP_PARALLEL_2026-12-17.md)
after the saved-table rescore of Unity 3318302. Leave CITLALI_BEAM_MAP_WORK
unset for automatic dispatch. Set it to serial for the serial control.
Unity 3326208 qualified the default. The separate provenance and numerical
rescore of 3326209 passed on 6,022 detectors and five parallel passes.
Grant adopted [supported bilinear interpolation](BEAM_INTERPOLATION_2026-12-17.md)
for both empirical template construction and detector fitting after 3325305.
Combined build and science checks remain pending. Keep full variance weighting.
This is a development baseline, not a production qualification.

## Shared processing development candidate — 2026-12-17

[Shared PCA, source disks and FRUIT](SHARED_PROCESSING_2026-12-17.md)
extends the CLI qualified in Unity job 3297286. Keep that build as a
control. The candidate requires a fresh mixed-mode build receipt and
matched observational comparisons before adoption.

## Shared reduction development candidate — 2026-12-16

The [shared executable work order](SHARED_REDUCTION_2026-12-16.md) brings
the native V3 BEAM entry point onto the standalone POINT and SCIENCE M0
checkout. Test the three modes from one incrementally built CLI. Bind its
revision, executable hash and cross-mode test results in the launch packet.
Saved pointing tables retain their own original provenance. This candidate
does not replace any qualified Unity build or approve new reductions.

## POINT development baseline — 2026-12-16

Grant adopted the **200-iteration ceiling for ordinary weighted POINT
cleaning** at `2a28e2bbef3056b42b9c13af2df65bcb4917a230`. This is a
POINT development decision on the standalone branch. The
[configured POINT guide](CONFIGURED_POINT_PIPELINE.md#weighted-point-cleaning)
records the scope and the unchanged stopping rules.

Unity job 3280744 passed both phase and moving-pointing tests and all
19 inverse-noise tests. With the original matched APT and input selection
for 144176, the replay matched the survey's native times, calibrated values,
causes and sample slots on all 11 networks. At M0, scan 4, NW11 converged
at 147 and mapped 130,084 samples across the window. NW12 exhausted 200
iterations and received zero weight in that window. POINT completed M9
and TolProj read the published three-band astrometry table. Separations
from the archive were 0.67, 0.14 and 1.11 arcsec in wavelength order.
Replay summary SHA-256 is
`5f878b8ab9d9340111599872a18b0bdacf6c15b390039f74bc01934d90306f02`.

Preserve the heterogeneous evidence. Of 72 pointings on `0d0eed9c3`,
67 passed directly and 130336 and 130338 passed saved-product assessment
with the separate survey reader at `e4405d60e`. The 144176 replay adds
one usable table, for 70 total. Only 144176 was replayed with the higher
ceiling. The 148717 and 148719 failures precede cleaning at CAL. Require
the separate Unity registration receipt before counting 144176 in a live
TolProj project. No campaign-wide BEAM or production qualification follows
from these checks.

## Standalone configured POINT — 2026-12-16

The [six-worker Mac comparison](../tests/point_native/STANDALONE.md)
exercised the opt-in `citlali --point CONFIG RTC_PROFILE_DIRECTORY` route
on native code at `f3a6a4121`. One C++ process owned the configured weighted
three-band reduction through the published pointing table. All three
observations reached M9. Maps and table measurements agreed with both
combined controls within the existing limits. Project launcher and reader
checks remain open. This development result leaves the reference launcher,
other modes and production routing in place.

## POINT development milestone — 2026-12-16

The [combined Mac comparison](../tests/point_native/COMBINED.md) on
`fe3b36a40` retains the three existing RTC defaults from `be551b0cc` and
exercises the native FRUIT controller from `a81f8fe31`. All nine local
six-worker runs on 131228, 143121 and 123426 reached M9 and issued eligible
tables. The mean wall time was 123.5 s with the earlier preparation policy,
82.2 s with current defaults and 81.8 s with defaults plus C++ FRUIT.
Treat the controller as a tested development path. Configured POINT still
uses Python for normal operation. No canonical integration or production
activation follows from this milestone.

## Native reduction boundary — 2026-12-16

Grant selected [ADR 0024](adr/0024-native-reduction-boundary.md). Local
[POINT comparisons](../tests/point_native/README.md) cover final measurements,
three-band table publication and FRUIT source selection on fixed maps.
The [local closed-loop trial](../tests/point_native/CLOSED_LOOP.md) uses a
C++ controller for M0 through M9 against the same live POINT child. The
configured launcher and publisher still use Python. No production route,
feedback policy, timing or cuts change here. Integration and broader
validation remain pending.

## Incremental development builds — 2026-12-01

Grant selected the incremental builder as the development baseline across modes.
Apply it to the next POINT/SCIENCE qualification round. The submitted 137554
trial (`run-085d9c1d51496ad0`) uses a fresh build tree.
[Build workflow](../spack/README.md#incremental-development-builds)

## POINT development default and map performance probe — 2026-12-16

Grant selected the combined RTC optimizations after the six paired comparisons
on Unity matched. See [scope and evidence](../tools/point_survey/map_benchmark.md).
Mac default qualification is recorded above. The separate Unity probe
at `8cc303611` completed on 128578, 123426 and 131228 with exact results
in the collected six-worker comparisons. Its optional scheduling and reader
changes are outside the combined Mac milestone.

## Combined horizontal POINT candidate for 131228 — 2026-12-14

Grant requested this Tier 2 POINT module increment on clean
`codex/point-overlap-20261214` in `point-overlap-20261214/citlali-refactor`
at local development baseline `44a649b9aa9496b8d1e9e64d8f25f15d2c6053b4`.
Preflight covered Engineering Governance, Timestream Successor Governance,
Review and Conformance, ADR 0018 and the [selected recipe](../validation/point_baseline_2026-12-14/README.md).
Grant owns all builds, tests, transfers and reductions.

Bring the optical RTC arm of `92592fdbf3699cb5d9d2c325ed50f8aa2d9ca2bc`
into the configured POINT candidate. Keep paired reentry for unresolved
events and use the stricter optical treatment on recovered planet crossings.
The survey input adapter owns the four known telescope repairs and their
provenance. Preserve original files, per-network occurrences, x/r validity,
time, APT assignments, native AST projection in arcsec and the 33% rule.
One additional native track per active planet network, temporary detector
geometry and derived March input files are expected. No new science veto,
SCIENCE or BEAM change. Stop on ambiguous bindings or unverified timing.

Require incremental Mac Spack qualification including both slew directions,
phase and gap tests at the mask and map, optical vetoes, reentry, overlap
and mixed-window cases, plus March and ordinary input controls. Replay
131228 with no special clock or planet treatment. Compare RTC losses
to the original survey and record the table outcome. All runtime results,
combined planet and March map checks, broader gates, Unity qualification
and independent exact-revision review are pending. No integration,
publication, production activation or cleanup.

## POINT development baseline selected — 2026-12-14

Grant selected the [paired recovery and network-window recipe](../validation/point_baseline_2026-12-14/README.md)
at `62f005b5b995e7bf4390717388704faff2118a65`. The recipe explicitly enables
paired reentry. Grant's incremental Mac build passed 49 focused checks.
151601 and control 151599 both reached M9 with eligible three-band tables.
151599 retained its previous band results. The 151601 1.4 mm source aperture
lost NW9 at M2 in one window. Track [NW9 convergence](RETAINED_DEBT.md#point-151601-nw9-convergence)
and distinguish feedback and publication noise estimates in the survey.

Across separate trials 69 of 72 have produced eligible tables. The combined
planet treatment, March input handling, exact-revision review, broader gates,
Unity qualification and fresh survey remain pending. This records a local
development choice only. Grant owns execution and publication.

## POINT mixed support losses in a failed network window — 2026-12-14

Grant requested this Tier 2 follow-up on the clean POINT module worktree
`point-overlap-20261214/citlali-refactor`, branch `codex/point-overlap-20261214`,
parent `cf2b7efbad8d224a44b2e681f6025be233a9d6b9`. Preflight covered
Engineering Governance, Timestream Successor Governance, Review and Conformance
and the Dec 12 and 13 POINT baselines. Grant owns all execution.

The parent passed 45 focused Mac checks and reproduced the 151599 table.
151601 M0 recovered NW1 and NW4, then stopped at 1.4 mm. NW8 had one inherited
exclusion, two diagnosed support shortages and 35 iteration-limit losses.
The zero-output classifier admitted only zero-input exclusions. Repair this
in the POINT disposition of PTC evidence. Keep the estimator unchanged.

Only ordinary weighted POINT can pair identified support shortages with
iteration exhaustion. Require the exact channel roster, zero output, evidence
for each cause and an actual mapped peer in the same time window. Preserve
the 33% test on the remaining networks, including inherited losses. Report
losses including the whole omitted network separately. Unknown causes and
inconsistent evidence cannot enable continuation. No change to the separate
2 mm partial-projection rule, SCIENCE, BEAM, timing, masks, weights or fits.
Work is confined to support receipts on failed windows, with no additional
timestream buffers. Source coverage is a diagnostic only.

Use the incremental Mac Spack CLI and frozen POINT launcher. Require moving
mask and both-slew native pointing fixtures (ADR 0018), support regressions
including the saved NW8 failure, and paired recovery on 151601 and 151599.
Compare native times, calibrated inputs, coverage, centroids and final table
eligibility. Focused tests, replays, broader gates, Unity qualification and
independent exact-revision review remain pending. No integration, push,
production activation or cleanup.

## POINT window overlap candidate — 2026-12-14

Grant requested a matched Mac replay of 151601 and control 151599 on clean
`codex/point-overlap-20261214`, based on the paired reentry candidate
`05b7c4b5f72339d86d5bc885088992b86f6d25ff`. Tier 2, one PTC module experiment.
Preflight covered Engineering Governance, Timestream Successor Governance
and Review and Conformance. Preserve native network time (ADR 0018), scan
membership, RTC masks, source protection, optical selection, rank, FRUIT,
weights and the existing per-band support decision.

In Grant's Mac diagnostic `trial-p0vakx0u` the original M0 scan index 1
had four pairs with no common samples on NW1 and twenty on NW4. Omitting NW1 channel
14 and NW4 channel 23 in a separate fit restored 284 and 113 weighted
detectors respectively. The diagnostic did not publish a map.

For ordinary weighted POINT with window support, PTC responds only to the
specific covariance initialization shortage. On the admitted network
columns, connect pairs sharing fewer than two eligible native rows. Remove
the highest remaining degree first, then prefer removing fewer samples,
then lower channel number. Undo redundant removals in reverse order.
Recompute donor support, noise and cleaning once from the original segment
residual. Record losses in the band receipt and preserve failures. Start
fresh each segment and pass. No changes to SCIENCE, BEAM or injected,
isolated-network and weighting-comparison diagnostics. Extra work and a
second temporary fit are confined to this failure path.

Compare the two paired-reentry arms against their saved Mac controls.
Check input and time identity, M0 masks and weights, later re-entry, losses,
three-band tables and archive centroid distances. Focused Mac tests, matched
replays, broader regression, Unity qualification and independent exact-SHA
review are pending. No integration, production activation or push.

## POINT 151601 paired reentry trial — 2026-12-13

Grant requested a matched 151601 replay with 151599 as control on clean
`codex/point-clock-20261212` at fa7ac67069f703175230f0d769c2f45f88290a4f.
This Tier 2 RTC event-treatment experiment leaves the default unchanged.
Only configured POINT with `CITLALI_POINT_REENTRY=paired-v1` may narrow
the operational mask of an unresolved natural event. Its physical recovery
remains unknown. Keep all seed guards and affected rows, with an additional
0.5 s on either side. Search outwards in approximately 0.25 s steps in
the same physical run for two quiet seconds in original paired x/r.
Exclude invalid, outside-processing, transient and candidate evidence.
Each of four half-second blocks needs at least 16 samples, positive
1.4826 MAD and excursions within 8 such scales. Require scale ratio at
most 3 and block median span at most 3 median scales per coordinate.
Across flanks require the same ratio and agreement within 3 larger
scales or retain only the longer side (later on ties). Unconfirmed
sides stay masked to the run boundary. No level correction or gap filling.
These thresholds are trial settings, not established science cuts.

The mask union feeds existing stable domains and finite filter footprints,
with original validity and native row identities. Preserve per-network
times through AST and weighted mapping (ADR 0018), spectral and band
checks, optical decisions and the M0–M9 recipe. Keep first and final event
masks in acquisition receipts. Stop on a masked sample leak. Compare both
settings for both pointings by detector identity, final contributing counts,
table eligibility and archive centroids. Report losses and stopped arms.
Check for residual jumps, control degradation and changes in source
coverage before adoption. Local candidate only. Focused Unity Spack tests,
matched runs, broader regression gates and independent exact-revision review
pending. No integration, activation or publication.

## Horizontal POINT development baseline — 2026-12-13

Grant selected the [clock and local window baseline](../validation/point_baseline_2026-12-13/README.md)
after the 123426 replay. Ordinary weighted 2 mm POINT with per-band support
now uses the successful partial-window rule without a trial switch. Retain
the original 33% check, native clocks, source treatment and fit decisions.
Other bands and SCIENCE retain their previous behavior. Track the
[NW12 jumps](RETAINED_DEBT.md#point-123426-nw12-jumps) separately.

The survey plus targeted replays yielded 60 eligible tables in 72 pointings.
This is the comparison set for a fresh survey. Finish bounded POINT changes,
review and qualify the exact revision, have Grant publish it, then run all
72 from scratch before selecting the batch BEAM inputs. Default-path tests,
independent review, publication and the fresh survey are pending.

## POINT partial network loss trial — 2026-12-13

The owner requested a bounded test for Neptune 123426 on POINT
`d185ceb13b3425a91ebe6b94f9dd28fe0460a311`. Unity job 3127052 confirmed the
12 native clock axes on each bracket, including −1 s on NW9, NW11 and NW12.
123424 published a three-band table at M9. At 123426 M0, scan 3, 268 of
289 NW12 entrants had no eligible input. The other 21 supplied 12,192 map
members, so the fully empty network exception did not apply. NW11 supplied
208,810. See the two owner-collected observation receipts and the M0 band
receipt under point-clock-replay run
`c9a979975b588305bc02324484d2cab23da49d9bc36933d47e3d126da6770e9b`.

For the matched replay only, opt in with `POINT_PARTIAL_WINDOW_TRIAL=a2000`.
First report the proposed decision against the frozen M0 receipt. An existing
band stop can be recovered if exactly one converged network loses over 33%
of its active channels solely to zero eligible input, contributes a nonempty
projection, and spans exactly the physical window. Require a mapped peer in
that interval and a passing remaining band including inherited losses.
Exclude that projection before accumulation and feedback, retaining the
original counts, weight loss, coverage and cause masks. Ambiguity still stops.
No change to timing, ALS, optical decisions, fit or table eligibility.
Use the stable archive 1.1 mm M0 position only to measure coverage in a 10″
radius. The archive 2 mm fit moved 48″. Inspect the three final maps and
centroids together before deciding on use. Focused tests, Unity replay,
broader gates, independent review and adoption are pending.

## POINT clock qualification for the 123425 brackets — 2026-12-12

This candidate applies the [global UTC second decision](GLOBAL_CLOCK_RECONCILIATION_2026-12-12.md)
from `20916190730f016c6edae2d3c7a6f9a6e28ad7b2` to horizontal POINT
`cce54de6f075a10a18cebbeff63175a84f3ec2fe`. Grant's Mac tests covered the
clock branch alone. Run fresh 123424 and 123426 through the survey launcher,
with original KMPs, telescope, matched APT, recipe and zero additional POINT
delay. Inspect all network decisions and native digests, telescope support,
three-band table eligibility and same-cycle archive residuals. Preserve
the 58/72 count until results are reviewed. Combined Unity gates, independent
review, integration and activation are pending. No telescope repair is included.

## Horizontal POINT development baseline — 2026-12-12

The [POINT baseline](../validation/point_baseline_2026-12-12/README.md) records the
native network-window change and the corresponding survey launcher. Combining
the survey and 17 targeted replays gives 58 usable three-band tables for 72
pointings. Use this snapshot for the remaining 14 cases. Canonical integration
and production qualification remain separate.

## BEAM 122 Hz commissioning timing and planned cadence test — 2026-11-30

Grant retained a +16.384 ms telescope lookup on each network's native time for
122 Hz beammaps. The commissioning executable completed five-pass naïve 1.1 mm
reductions on Neptune 137573 and 137758. A matched zero-offset replay of 137573
confirmed improved scan-direction agreement and narrower Az beams on NW0–5.
Routine workflow integration, NW6 and the 1.4 and 2.0 mm arrays remain pending.
The [decision and paired
122/244 Hz observing test](BEAM_TIMING_ON_SKY_2026-11-30.md) give the sign,
scope, reduction evidence and measurements to collect when TolTEC returns.

## Native network time applies to all modes — 2026-11-29

Grant extended the existing network-time requirement to all new refactor work,
including experimental reductions on pinned binaries. The Neptune 137758 BEAM
bridge used each network's hardware clock to select samples, then evaluated
pointing on a shared grid. Reassigning the same saved samples at native times
reduced the NW1–NW2 difference from 4.53 ms to 0.24 ms. The median
right-minus-left timing equivalent across the 1,702 paired detectors was
−17.32 ms. These values describe a post-cleaning pointing comparison. A
native-time detector BEAM reduction remains pending route
implementation and owner-run evidence at the mapmaker.
[Timing rule and regression case](SCIENTIFIC_CONVENTIONS.md#native-network-time)

## Ordinary SCIENCE M0 post-notch repair accepted — 2026-11-18

Grant accepted the RTC post-notch change at `fc0bfcdc8` for ordinary SCIENCE
M0. In Unity job `1985996` all 22 final RTC decisions and all 45 member and
coadd FITS data planes for 152390 and 152392 matched control `dfa4a609e`.
The application stays on its candidate branch pending an integration decision.
The next observational gate uses the same binary to check scan-sign noise and
one application of the unfiltered coadd model. [Owner acceptance and evidence](../validation/science_post_notch_2026-11-18/OWNER_ACCEPTANCE.json)

## Two-observation SCIENCE M0 accepted locally — 2026-11-17

Grant accepted application `4daebbed30542f04dd3090efd22c601a156fc772` for
the configured 152390 and 152392 M0 coadd from one YAML. Its ancestry includes
bracketing-pointing admission, RTC peer-comparison optimization, shared detector
workers and the Linux NFS publication repair. The qualification uses one Unity
node, sixteen workers, ranks 10/10/10, the existing RA/Dec grid and zero additional
shift. Job `1924744` matched all nine array planes against job `1863013`.

The Mac focused tests and required config preflight completed. Unity passed 427
configured Python cases, 207 baseline cases and seven focused publication cases.
Full CTest returned 8 for the previously reviewed JINC roundoff assertion, with
1,464 passes and one historical disabled case. The independent exact-source
review passed with recorded limits. [Owner acceptance and evidence](../validation/science_coadd_m0_2026-11-17/OWNER_ACCEPTANCE.json)

Measured command time was 3,047.73 seconds against 2,931.69 seconds for the
separate controls and engineering coadd. Peak process RSS was 111.4 GiB,
whole-step memory including charged file cache reached 124.6 GiB, and retained
output occupied 92.1 MiB. The run used
`/work/toltec/wilson/citlali/ngc4449-coadd-m0`. Source response, coadd
covariance, coadded feedback and larger-cohort scaling remain open. Grant
continues to own runtime execution and GitHub publication.

## Mac CFITSIO 4.7.0 upgrade accepted — 2026-11-09

Grant accepted `5a041bcdb` for the Mac Spack development build. All eight
software gates passed. The six-worker 152389 M0–M5 comparisons passed all
51 POINT checks and all 46 SCIENCE checks against the accepted 4.3.0 controls.
Qualification on Unity, retained-driver replay and deployment remain separate.
[Owner acceptance and evidence](../validation/cfitsio_mac_2026-11-09/OWNER_ACCEPTANCE.json)

## Single-observation SCIENCE accepted locally — 2026-11-09

Grant accepted compact-source SCIENCE application `3b816fbee` on 2026-11-09.
Local mainline now includes the single-observation RA/Dec route for 152389
through M5. Grant ran the Mac Spack software gates, both SCIENCE reductions
and the matched POINT regression. All 14 POINT comparisons passed. The
[owner acceptance](../validation/science_single_2026-11-06/OWNER_ACCEPTANCE.json)
binds the exact executable, the a2000 offset check and the independent reviews.
Coaddition, source recovery, absolute astrometry and Unity scaling remain open.

## SCIENCE single-node planning scope — 2026-11-06

After accepting the POINT assessment foundation, Grant supplied the SCIENCE
resource and data envelope: begin with one Unity node (two sixteen-core CPUs,
roughly 370 GB), approximately twenty real twenty-minute observations, and
approximately ten one-square-degree map cases. The
[scope record](SCIENCE_SCALING_SCOPE_2026-11-06.md) distinguishes these estimates
from a bound inventory and the eventual hundred-observation capacity target.
Next is the connected SCIENCE architecture and scaling plan, carrying forward
accepted POINT engineering and recovering applicable scientific contracts.
Grant selected the existing **152389** POINT fixture for the first connected
SCIENCE milestone: a single observation in RA/Dec, coaddition disabled. Real
coadd and scaling qualification follow that small end-to-end case.
Multi-node execution is deferred; no new implementation or runtime pass is
claimed. Grant owns all builds, tests and reductions.

## POINT assessment foundation accepted locally — 2026-11-06

Grant accepted application `ec3a447c1666fddb6be5c5823cee1b438f9c57c7`, tree
`06b8c58aa415bfd347b87be751a9e0e7c966dc8a`, as a bounded software increment.
Local mainline fast-forwarded from `dfe8b3ea8` to that exact tested application.
The [owner acceptance](../validation/point_policy_foundation_2026-11-06/OWNER_ACCEPTANCE.json)
binds the passing Mac Spack software gates, independent source and packet
reviews, and all 11 matched six-worker 152389 M0–M5 checks. Existing detector
decisions, maps, feedback, fits and pointing-table measurements matched exactly
within the comparator's declared scientific scope. The new report preserves
the final facts and leaves rule evaluation explicitly `not_evaluated`.

The [handoff](POINT_POLICY_FOUNDATION_HANDOFF_2026-11-06.md) identifies the
available interface. “Assess contract compliance” owns scientific rule design
and approval; the next implementation increment needs its exact approved
revision. No new selection, background, consumer or accuracy claim is accepted.
Grant retains all execution. The following acceptance commit changes only
documentation/evidence; no push, runtime replacement or deployment is included.

## POINT selection and reporting scope prepared — 2026-11-05

The [initial decision table](POINT_METHOD_AND_USE_ACCEPTANCE_2026-11-04.md#agreed-decision-table)
records the owner-approved disagreement, beam override, missing-array and
background-coverage rules. The [team summary](POINT_TEAM_SUMMARY_2026-11-04.md)
incorporates those later decisions. The
[bounded scope](POINT_POLICY_IMPLEMENTATION_SCOPE_2026-11-05.md) is ready for
Grant's approval before application changes. Its explicit proposals cover
unavailable a1100 shape, numerical background definitions, publication and
consumer handling. Absolute accuracy and threshold qualification remain open.

## Configured POINT CAL/APT and diagnostic I/O repairs accepted — 2026-11-05

Grant accepted the CAL/APT handoff at `c6ed37f58` and diagnostic I/O at
`fc9c1f293`. Local mainline includes both tested applications. His Mac Spack
software gates and both six-worker 152389 comparisons through M5 passed.

The handoff shared 5,518 CAL channels and one admitted APT generation. All
18 comparison checks passed. [CAL/APT acceptance and evidence](../validation/point_cal_handoff_2026-11-05/OWNER_ACCEPTANCE.json)

The corrected diagnostic I/O repair completed verbose M0 and the full matched
M5 comparison with CFITSIO 4.3.0. All 11 checks passed. The ordinary run
took 66.31 seconds versus 115.16 seconds for the handoff baseline and removed
zero transport files at cleanup. All 49,662 detective RTC exports matched
their references. Saved replay and required writer failure checks passed.
[Diagnostic I/O acceptance and evidence](../validation/point_diagnostic_io_2026-11-05/OWNER_ACCEPTANCE.json)

## Weighted POINT observation-scoped CAL reuse accepted — 2026-11-05

Grant accepted application `5b0d63bd6` after his Mac Spack software checks,
the three-worker 152389 comparison through M5 and independent review. Health
prepared CAL once and six map passes reused it. All 17 comparison checks passed.
Saved-input loading fell from 122.47 to 57.93 seconds. Local mainline includes
the exact application. [Owner acceptance and evidence](../validation/point_cal_reuse_2026-11-05/OWNER_ACCEPTANCE.json)

## Configured POINT repairs integrated locally — 2026-11-05

2026-11-05 Grant accepted the configured POINT parallel repair at `07723269e7`
and the saved-APT loading repair at `3031ddf67`. Local mainline advanced by
fast-forward to each exact application in that order. The [parallel receipt](../validation/point_parallel_2026-11-04/OWNER_ACCEPTANCE.json)
and [loading receipt](../validation/point_saved_apt_loading_2026-11-05/OWNER_ACCEPTANCE.json)
bind their software gates and matched three-worker 152389 results. Scientific
products agreed exactly. Saved-input loading in the latter pair fell from
183.34 to 123.27 seconds. The intermittent M4 and M0 stalls remain open.
Grant approved a separate observation-scoped CAL reuse increment with final
verification timing. Grant runs all builds, tests and reductions.

## Weighted POINT saved-input loading candidate — 2026-11-05

The [loading increment](../validation/point_saved_apt_loading_2026-11-05/PLAN.md)
is prepared separately from the measured parallel candidate `07723269e7`.
The weighted loader shares one fresh canonical APT interpretation within each
native pass, retaining file and detector binding checks. Software and matched
152389 timing/product gates await Grant's execution.

## Configured POINT parallel execution candidate — 2026-11-04

Grant authorized holistic parallel design and implementation, permitting bounded
additional memory for throughput. The [plan and authority map](../validation/point_parallel_2026-11-04/PLAN.md)
start from accepted mainline `09794feddde610e4332b0924fabf235e2d10005e` in
`codex/point-parallel-20261104`. The unaccepted hashing experiment remains
preserved and parked; it is not incorporated into this candidate. OG Citlali
is a reference for engineering care, not an implementation template.

Configured native networks, optical learning and weighted segment cleaning use
a bounded CPU budget and independent task state. Ordered merges preserve the
existing numerical order. Reduction-owned spawn processes handle array feedback
and final fits, inheriting the native effective budget and single-thread
numerical-library limits before imports. Resource/timing records distinguish
requests from realization. Saved loading, v1 saved MAP, final map accumulation
and publication retain their serial boundaries. Scientific recipes are unchanged.

All builds, tests and measurements remain pending Grant execution. Independent
exact-candidate static review and same-candidate serial/parallel 152389 evidence
are required before acceptance. No speedup, integration, production acceptance,
runtime replacement or push is claimed.

## POINT seed repair accepted and integrated locally — 2026-11-04

Grant accepted exact application `972484e7e46cb9245fc6e311701c2b90e48d5e9d`.
Clean mainline fast-forwarded from `cd0a3c33e`; the following acceptance record
changes documentation only. [Owner acceptance and scope](../validation/point_seed_repair_2026-11-04/OWNER_ACCEPTANCE.json)
bind [software and observation evidence](../validation/point_seed_repair_2026-11-04/ACCEPTANCE_EVIDENCE.txt):
14 optical, 39 weighted, 1427 enabled CTests, 207 baseline tests and full config
preflight passed; one historical forensic replay remains disabled. Two 152389
M0–M5 runs match all scientific health, 126 map planes and final fit diagnostics
despite differing CAL/provenance receipts. Independent static/evidence reviews
passed with recorded limitations. No wider scientific/production acceptance.
The next authorized work is a separate bounded hashing performance candidate.
Grant retains all execution; no push, runtime replacement or cleanup.

## POINT seed reproducibility repair candidate — 2026-11-04 (historical preparation)

Grant authorized a bounded seed-dependence repair before performance work.
The [work order](../validation/point_seed_repair_2026-11-04/WORK_ORDER.md) binds
clean mainline base `cd0a3c33e` and isolated branch
`codex/point-seed-repair-20261104`. Optical bootstrap draws now use a separate
versioned fingerprint of realized centered learning inputs; receipt timings
and destination metadata remain provenance, not random-seed inputs. Health
schema v2 records that binding and rejects silent reuse of v1 health evidence.
The statistical method and thresholds are unchanged, but historical bootstrap
realizations and borderline decisions may change intentionally.

Implementation and regression coverage are prepared; all build/test and
observational gates await Grant. Independent exact-candidate review is required.
No integration, push, runtime replacement, scientific acceptance or performance
optimization follows from preparation. Prior qualification remains valid in
its recorded scope; the later profile exposed the new reproducibility defect.

## Configured POINT 152389 run reviewed — 2026-11-04

Grant's single-observation configured POINT run at `19b6fc462` completed all
11 networks, 13 native calls and M0–M10, with all three final fit guards accepted
and a published astrometry table. [Assessment and independent static review](../validation/point_152389_qualification_2026-11-04/ASSESSMENT.md)
found no actionable issue within inspected evidence. Logs are free of
warning/error messages; all final fit-diagnostic fields match the historical
fixture except its referenced map hash. No absolute-accuracy, flux-calibration,
new-policy, SCIENCE or production acceptance is inferred. This result does not
authorize another observation; no rerun or repair is indicated. No push.

## POINT 152389 preflight reviewed; owner reduction next — 2026-11-04

Grant's version and input-preparation commands passed for accepted application
`19b6fc462`. [Review](POINT_QUALIFICATION_152389_2026-11-04.md#preflight-assessment--2026-11-04)
found matching source/native/config/environment and all 39 external input
hashes, no warnings/errors, and the selected settings for source 1146+399 across
11 networks/all three arrays. The separate owner reduction command is ready;
no scientific processing result exists yet. No application change, new policy
acceptance, SCIENCE qualification, runtime replacement or push follows.

## POINT strategy team approval recorded — 2026-11-04

Grant reports team approval of the [strategy summary](POINT_TEAM_SUMMARY_2026-11-04.md)
reviewed at `5dc124d1acf8997434f9b75133ac3d7f6e9e86cf`. The
[approval receipt](POINT_METHOD_AND_USE_ACCEPTANCE_2026-11-04.md#team-approval)
closes that review while retaining the explicitly provisional threshold and
unresolved cases. Next is a complete method/use decision table and bounded
implementation scope. Scientific qualification, runtime gates, and consumer
adaptation remain pending. Documentation only; no application changes, new
branches/worktrees, execution, or push. Grant retains all execution.

## Individual configured POINT 152389 prepared — 2026-11-04

Grant selected 152389 only, preserving the completed fixture's weighted recipe:
2 arcsec pixels, coverage 0.15, ranks 3/4/6, zero applied offsets, three workers
and at most ten feedback applications. The [prepared owner packet](POINT_QUALIFICATION_152389_2026-11-04.md)
binds accepted application `19b6fc462` and the matching Mac Spack executable.
Run input/configuration preflight first; review its receipt before the separate
reduction command. All executable gates remain pending owner execution.
The new array-selection/beam policy, absolute-accuracy claim and SCIENCE
qualification remain separate. No application or installed-runtime changes,
new branch/worktree, push or cleanup.

## POINT method and use decisions recorded for review — 2026-11-04

The [team summary](POINT_TEAM_SUMMARY_2026-11-04.md) and
[draft acceptance record](POINT_METHOD_AND_USE_ACCEPTANCE_2026-11-04.md)
record the approximately 1.5 arcsec combined-error target, normal-case mean of
consistent arrays, 5 arcsec outlier/disagreement direction, and provisional
a1100 FWHM greater than 8 arcsec trigger. A usable a2000-only solution under
that trigger takes precedence over nominal-beam disagreement failure.
All per-array results remain available; gain monitoring is a separate optional
use. The intended observer output leads the later TolTECA adaptation.

Frozen SCI-POINT compatibility authority and authorized development fitting
remain distinct. Complete successor method/use acceptance, nominal/consistent
definitions, ambiguous and unavailable-fit cases, report/consumer details,
and accuracy evidence remain open. Documentation only: no implementation,
tests, reductions, schema change, new branch/worktree, push, or cleanup.
Grant retains all execution. The separate qualification route selection below
is preserved; these new policies do not make its experiment launch-ready.

## Individual successor POINT now; SCIENCE qualification deferred — 2026-11-04

Grant clarified that he wants the recommended sequence: qualify individual
configured successor POINT now and defer SCIENCE/coadd/known-offset qualification
until successor SCIENCE is connected. This supersedes the earlier two-route
selection below. The [plan](POINT_SCIENCE_QUALIFICATION_PLAN_2026-11-03.md)
keeps only freeze/preflight and individual POINT active. The retained-driver
build packet is preserved on hold; do not run its earlier command for this plan.
POINT input/configuration binding remains pending. Accepted software repairs
remain accepted; no scientific acceptance, application changes or pushes follow.
Grant alone executes all builds, tests, probes and reductions.

## Earlier configured POINT plus retained SCIENCE selection — superseded 2026-11-04

Grant selected these two implemented execution routes with separate acceptance
claims. The [qualification plan](POINT_SCIENCE_QUALIFICATION_PLAN_2026-11-03.md)
includes an exact owner-run build-only command for the retained validation
driver at accepted application `19b6fc462`. Preparation reuses the preserved
Spack environment; no application code or installed runtime changes. Driver
build/version and observational qualification remain pending owner execution.
Input/reference/offset selection is still needed for reduction commands.
Connected successor SCIENCE remains unqualified. No push or cleanup.

## POINT / SCIENCE workflow and qualification preparation — 2026-11-03

Owner clarification: individual POINT uses delta-source Alt/Az; coadding is a
SCIENCE workflow in RA/Dec. A known-offset SCIENCE check should demonstrate the
source's expected celestial position. The [bounded qualification plan](POINT_SCIENCE_QUALIFICATION_PLAN_2026-11-03.md)
records the sequence and existing coordinate authority without introducing
thresholds or changing algorithms. Route/input/reference/offset bindings remain
pending; configured POINT and retained SCIENCE must have separate acceptance
claims, and connected successor SCIENCE remains a prerequisite if selected.
No reductions or new validation gates have run. Grant retains all execution.
No push, deployment, runtime replacement, new application repair or cleanup.

## Stage 3 accepted and integrated locally — 2026-11-03

Grant accepted exact application `19b6fc462930af6f0a7bf2ca5b5350dd3c72af6e`
after owner-run Mac Spack gates and independent fresh-context review passed
with recorded limitations and no actionable findings. Mainline fast-forwarded
locally from `fba31ae90`. [Acceptance](../validation/review_stage3_integration_2026-11-03/OWNER_ACCEPTANCE.json)
closes stage 3 as a bounded software repair, including the console-logger
correction. Stages 1–3 are accepted and integrated locally; earlier pending
statements below are historical. Full scientific qualification remains separate.
Grant alone executes builds, tests, probes, reductions and validation runners.
No push, runtime replacement, cleanup or additional repair stage is authorized.
The acceptance receipt changes documentation only; application evidence remains
bound to `19b6fc462`.

## Stage 3 console-report correction prepared; owner rerun pending — 2026-11-03

Grant's Mac Spack build/version and all 13 focused C++ cases passed for
`6d6a9f9afaf126375aed5162b2cca75093df2750`. The actual-CLI gate passed six
of seven cases but caught suppressed native setup text: the new summaries used
the default logger, whose console sink deliberately permits only critical
messages during CLI execution. CTest, baseline and config gates did not start.

The correction routes all three setup/result summary call sites through the
existing named application logger, preserving its verbosity and sink ownership.
The failing actual-CLI assertion remains unchanged. The failed attempt and
original binding are preserved in the external packet. No scientific settings
or numerical code changes. Corrected-candidate owner gates and independent
exact-SHA review remain pending; no stage-3 integration or push is authorized.

## Stage 3 configuration setup and reporting prepared; owner gates pending — 2026-11-03

The isolated `codex/review-stage3-20261103` candidate starts at canonical
`fba31ae909bbaf6358390937ec0845fe1716dcf3`, after accepted stage-2 application
`3d537e978`. [Work order](REVIEW_STAGE3_CONFIG_SETUP_2026-11-03.md) bounds
the work to native PTC configuration preflight and requested/effective/realized
reporting. Existing cleaning checks move before processing; each selected
network receives a setup-resolved solver request. Required setup records and
console summaries distinguish intended settings from actual availability/failures.
No numerical method, threshold, terminal policy or RTC-only CAL preparation
changes. Configured POINT receives native service reports; its Python orchestration
and retained standard reduction remain unchanged.

Six focused C++ cases and three actual-CLI cases are prepared, unexecuted.
Grant alone runs all builds, tests, probes, reductions and validation.
Mac Spack gates and independent exact-SHA review remain pending. Stage 3 is
not integrated or scientifically/operationally accepted. No push or runtime change.

## Stage 2 accepted and integrated locally; stage 3 authorized — 2026-11-03

Grant accepted exact application `3d537e978ac0a8e067c93af7804eadf4723f86ff`
after owner-run Mac Spack gates and independent re-review passed with recorded
limitations and no actionable findings. Mainline fast-forwarded locally from
`6760ee210`. [Acceptance](../validation/review_stage2_integration_2026-11-03/OWNER_ACCEPTANCE.json)
closes stage 2 as a bounded software repair, including the symlink-parent
correction. Earlier pending statements below are historical. Stage 3 covers
upfront configuration checks and readable requested/effective/realized reports;
scientific algorithms, calibration policy and RTC-only CAL preparation remain
unchanged. Grant alone executes all builds, tests and probes. No push, runtime
replacement, cleanup or new scientific/production acceptance is authorized.

## Stage 2 path-resolution repair prepared; owner rerun pending — 2026-11-03

The isolated `codex/review-stage2-20261103` candidate starts at canonical
`6760ee2100bae091a66de8a1247f64919ecee61f`. Native RTC/CAL/PTC claims its
run root and creates selected structural directories at setup, before shared
preparation and worker execution. [Work order](REVIEW_STAGE2_OUTPUT_SETUP_2026-11-03.md)
records the exact scope, unchanged scientific behavior and exclusions. The initial
candidate `a6feeaf9c` passed owner-run gates, but independent review found that
lexical normalization could redirect a symlink/.. output path. The owner-authorized
correction preserves filesystem path interpretation and adds two filesystem
regressions plus one actual-CLI case, each covering trailing separators. Seven
filesystem and four CLI cases now await execution on the corrected candidate.
All build/test/probe execution remains Grant-owned; exact-SHA re-review and owner
acceptance remain pending. No stage-2 integration or push is authorized.

## Stage 1 accepted and integrated locally; stage 2 authorized — 2026-11-03

Grant accepted exact application `11937f2e7ba0a9ad0fca64910ecab1ee633572b8`
after owner-run Mac Spack gates and independent fresh-context review passed
with recorded limitations. Mainline fast-forwarded locally from `fefdd6b7b`.
[Acceptance](../validation/review_stage1_integration_2026-11-03/OWNER_ACCEPTANCE.json)
closes stage 1 as a bounded software repair. Full coadd qualification remains
separate; no production or configured successor POINT acceptance is inferred.
The earlier pending statements below are historical. Stage 2 now covers output
naming/claims during setup before RTC/CAL/PTC processing. Grant alone executes
all builds/tests/probes; no push, runtime replacement or cleanup is authorized.

## Review stage 1 build correction prepared; owner rerun pending — 2026-11-03

Grant approved two bounded repairs after review of exact mainline
`fefdd6b7bde5b272ed664561cf996f805cf6852b`: safely read the first NetCDF
header element (repeated values remain supported), and mark unfitted retained
pointing coadds invalid while omitting their fit measurements. The isolated
`codex/review-stage1-20261103` candidate preserves observation fit behavior and
map arithmetic. [The work-order and conformance note](REVIEW_STAGE1_REPAIRS_2026-11-03.md)
records the owner clarifications, scope, eight prepared regression cases and
evidence limitations.

Grant's first Mac Spack attempt configured successfully, then failed compiling
the new FITS regression test at candidate `b2464ee6b3beebfc14c20def30cf8b8287b4555f`.
The test exposed a missing direct include for `FruitLoopWeightPolicy` in
`pointing.h`. The bounded correction adds that include and places `pointing.h`
first in the regression test; no runtime behavior changes. The failed attempt's
logs and exact binding are preserved beside the isolated checkout.

All builds, tests, probes and reductions remain Grant-owned. The corrected
candidate has not been built or tested; the first attempt stopped before version
verification and test execution. Independent exact-SHA review remains pending.
No mainline integration, runtime replacement, push or scientific/production acceptance is
claimed. Output setup/ownership and user-facing configuration reporting remain
later stages; RTC-only/CAL preparation remains deferred investigation.

## Publication housekeeping and scientific acceptance clarity — 2026-11-02

Grant requested the remaining housekeeping, deferred launch/deployment work, and
selected clarification of software checks versus open scientific acceptance as
the next focus. Base was clean published mainline
`8ed25efb416af40d5f9987b41578041638527b34`. GitHub's Python 3.11/3.13 checks passed
in [run 41551997054](https://github.com/toltec-astro/citlali/actions/runs/41551997054).
Grant completed the separate SCI-ALIGN remote deletion; live verification shows
28 branches with only the approved deletion/mainline update. The local cache was
refreshed, removing only the stale SCI label and updating cached mainline; the
SCI tip remains protected by its archive ref and earlier backups.

[Current state](CURRENT_STATE.md#what-existing-checks-establish) now separates
hosted software checks, owner-run native checks, retained-driver representative
product comparisons, frozen configured-POINT assessments and historical V2
acceptance. Its [open scientific questions](CURRENT_STATE.md#scientific-questions-still-open)
retain the calibration/corrected-POINT/SCIENCE/coadd/consumer holds and explain
why broad-source recovery remains a scientific question despite passing software
checks. This is a report of existing evidence, not new scientific authority.

Only four orientation/status/ledger documents change. No application, scientific
contract, threshold, runtime, accepted-run ledger or historical receipt changes.
No build/test/probe/reduction/validation runner or Unity command is executed;
Grant retains execution and push ownership. No further branch/worktree retirement
or remote write is included. Five folders, eight local branches and three stashes
remain. Independent static review and preservation receipts:

`/Users/gwilson/.codex/visualizations/2026/10/29/01a188f2-4d30-7e60-88a8-956b50bb08cf/citlali-acceptance-clarity-20261102`

Older pending-publication/deletion statements below are historical checkpoints.

## Final local housekeeping completed — 2026-11-02

Grant approved the four-item cleanup proposal with “Please proceed with all of these.”
Base mainline was `bb92e062bd05fb517a81bca8da8206b06797cb6e`, already published
with passing [Python 3.11/3.13 checks](https://github.com/toltec-astro/citlali/actions/runs/41532733119).
The [cleanup acceptance](../validation/final_cleanup_2026-11-02/OWNER_ACCEPTANCE.json)
binds the exact local candidates, preservation and owner-run remote boundary.

Local candidate names `codex/pointing-handoff-integration-20261031` (`f2ad2913a`)
and `codex/ptc-metadata-20261101` (`012cc7adc`) were deleted after confirming
both histories are fully included in mainline. The metadata working folder was
retired after a verified archive of its ignored build and Git-administration copy;
its qualified executable and old run evidence remain preserved. The live GitHub
cache now contains 29 branch labels plus the default-branch pointer, following
92 obsolete-label removals, one tip refresh and one added label. Thirty-one new
archive references retain necessary historical cached tips and the remote SCI tip.

There are five working folders (three refactor plus two protected), eight local
branches and three untouched legacy stashes. Pointing work, Citlali 4.x/5.x,
retained runtimes and prior recovery artifacts remain protected. Only current
orientation/acceptance documentation changes; no application or runtime gate is
triggered. Grant owns execution and pushes; no builds/tests/probes/reductions,
Unity access or remote writes were performed for cleanup.

Remote SCI-ALIGN deletion is prepared for Grant at exact `353b11887ff04dfd7bca12915917495f81a587fa`;
it is not yet executed. No other GitHub retirement is included. The local cleanup
documentation push is separate. Recovery, restoration conditions and final review:

`/Users/gwilson/.codex/visualizations/2026/10/29/01a188f2-4d30-7e60-88a8-956b50bb08cf/citlali-final-cleanup-20261102`

Earlier inventories and pending-candidate statements below are dated checkpoints.

## Output-metadata repairs integrated locally — 2026-11-02

Grant approved and local `codex/refactor-mainline` fast-forwarded from
`7a8e2cd828a648330aa944220e1a49cf6f9c2a19` to qualified application
`012cc7adc5b50bd3491c47021744310735de3a8a` (including `949d38da4`).
The [owner acceptance](../validation/metadata_integration_2026-11-02/OWNER_ACCEPTANCE.json)
and [integration ledger](INTEGRATION_LEDGER.md) bind this exact operation.
This following documentation closeout changes no application source; executable
qualification remains bound to `012cc7adc`, not to a later documentation revision.

The fixes initialize PTC iteration metadata before use, preserve Beammap's completed
fitting iteration through finalization, and correct ordinary scan bounds for unequal
lengths. Grant ran all new builds, tests and reductions: eight focused metadata tests,
1,402 enabled CTests (one inherited disabled), 207 baseline tests and full config
preflight passed. Three pointing iterations preserve compared scientific products.
Complete candidate/control Beammap runs preserve common numerical products and APT
payloads; saved iteration 2 and all 198 scan bounds are correct. The original strict
comparison exit 2 is retained and reconciled by the reviewed role-paired APT supplement.
Independent exact-SHA assessment passed with recorded limitations.

Qualification is bounded to this Mac Spack realization and these fixtures. The
PTC-disabled control has no full PTC payload for direct equality comparison. No
Unity, historical-profile, production or managed-deployment acceptance is inferred.
Existing binaries, pointing work, Citlali 4.x/5.x and backups remain untouched.
No rebuild, push or cleanup accompanies integration. Grant retains execution and
push ownership. Six folders (four refactor plus two protected), ten local branches
and three stashes remain; the metadata candidate is retained pending separate cleanup.

Integration operation and final preservation/review receipts:

`/Users/gwilson/.codex/visualizations/2026/10/29/01a188f2-4d30-7e60-88a8-956b50bb08cf/citlali-metadata-integration-20261102`

Earlier pending-candidate entries below are historical preparation records.

## Beammap final-header repair prepared; owner execution pending — 2026-11-01

Representative pointing validation of `949d38da4` passed the bounded same-environment
comparison, but a completed production-header probe found that Beammap's saved
fitting iteration was overwritten by the outer FRUIT counter. The two long
Beammap runs were stopped and preserved; no complete Beammap qualification or
integration was claimed. The sealed `citlali-metadata-representative-20261101`
packet records the failure and independent review.

The follow-on in the existing `codex/ptc-metadata-20261101` folder gives final-header
metadata an explicit iteration owner. Beammap PTC preserves its required existing
int32[1] field; other streams retain outer-counter behavior. Full/mini regression
tests now invoke the actual final header, with pointing/RTC and malformed-schema
guards. No numerical algorithm or cross-cutting Engine state changes.

**All new runtime gates are pending Grant's execution.** The owner's November 1
instruction reserves builds, tests, probes and reductions on both Mac and Unity
to Grant. Codex prepares commands and reviews returned logs. This boundary is
recorded in shared Codex instructions and this branch's `AGENTS.md`; it supersedes
older imperative build/test instructions. Static review is not runtime validation.
No mainline integration or push is authorized by prepared code or commands.

The work order, owner-run commands, exact source binding and review are in:

`/Users/gwilson/.codex/visualizations/2026/10/29/01a188f2-4d30-7e60-88a8-956b50bb08cf/citlali-beammap-iteration-20261101`

Pointing work, Citlali 4.x/5.x, prior evidence and all backups remain protected.

## Bounded output-metadata repair candidate — 2026-11-01

On `codex/ptc-metadata-20261101`, both recovered metadata defects were reproduced
against unchanged mainline `7a8e2cd828a648330aa944220e1a49cf6f9c2a19` using the
real NetCDF writers. The PTC initial schema lacked `FRUITLOOPS_ITER` before the
Beammap updater needed it; ordinary scan bounds were wrong for unequal lengths.
The bounded fixes initialize the existing field earlier and derive ordinary
bounds from the actual sample append offset. Sample values, flags, selected scan
identities and outer-context semantics are preserved by regression assertions.
The five initial focused Spack tests pass after the repairs; additional raw
outer-context coverage is included in the full gate.

This is a local candidate, not an accepted integration or observing qualification.
The owner requested supported Mac Spack checks and independent exact-SHA review;
the external completion receipt records their final results without a self-referential
source commit. No mainline move, push, Unity run, runtime replacement or cleanup
is authorized. The one temporary repair folder brings the inventory to four
refactor folders plus two protected folders, ten local branches and three stashes.
The earlier workspace-map counts describe the completed retirement snapshot.

The bounded work order, tests-only failing patch, red/green logs, exact source and
environment identities, final review and completion are in:

`/Users/gwilson/.codex/visualizations/2026/10/29/01a188f2-4d30-7e60-88a8-956b50bb08cf/citlali-ptc-metadata-20261101`

Old repair patches are reference evidence only; no old scientific diagnostics or
application changes were adopted. Existing integer field shape and inclusive
zero-based bounds are retained. Synthetic writer tests do not assess old products
or qualify a Unity observing campaign. Pointing work, Citlali 4.x/5.x and backups
remain outside the repair scope.

## Owner-approved SCI-ALIGN retirement completed — 2026-11-01

The obsolete SCI-ALIGN checkout and local branch at `dd4a35992` are retired after
owner approval, independent operation review and fresh preservation checks.
All 227 remaining changed/untracked originals are preserved separately; the
existing physical archive and restored repository cover the source and all 78
separate commits. No bulk merge or additional full archive was created.

Pointing's build now uses 18 verified local dependency-source copies. A separate
AppleClang/Homebrew CLI/native-test build, version check, CTest and configuration
preflight passed. This is supplemental relocation qualification, not Spack V2
or observational acceptance. The existing pointing executable remains byte-identical.
The owner moved the Codex project's primary folder to mainline; old chats remain
parked with an explicit continuation/restoration requirement.

The [workspace map](WORKSPACE_MAP.md) records **three refactor folders plus two
protected folders, nine local branches and three stashes**, preservation paths
and the exact execution receipt. Pointing work, Citlali 4.x/5.x and all backups
remain intact. GitHub is unchanged. Two recovered output-metadata repair proposals
remain separate future work. Earlier entries below retain their dated counts.

## Obsolete collaborator pilot retired — 2026-11-01

The owner directed a clean start from current mainline and approved retiring the
old pilot working folder/local branch, disabling its obsolete entry points and
discarding disposable builds without another bulk archive. Execution leaves four
refactor folders plus the two protected folders, ten local branches and three
stashes. The [workspace map](WORKSPACE_MAP.md) records the exact scope and recovery
route. Existing history backup covers all 11 separate pilot commits; the shared
project's ongoing pointing work, inputs, products and all existing backups remain.

Five legacy entry points now exit 64 with a clear retirement message. An idle
shell in a separate pointing folder was identified and left alone; the guard was
bounded to the actual removal/modification targets. No application/scientific
behavior, frozen executable, Unity operation or GitHub reference changed. The
following documentation closeout is local. Earlier pilot-hold entries below are
historical and do not reinstate that discontinued workflow.

## Owner-approved scientific workspace batch C completed — 2026-11-01

Grant approved the exact 238-file batch C manifest. Fresh preservation and live-use
checks and independent execution-script review passed. Only the listed historical
document working copies were removed; the older scientific workspace now has
227 changed/untracked paths. The [cleanup record](SCIENTIFIC_WORKSPACE_CLEANUP_2026-11-01.md)
routes the verified archives, restoration instructions and execution receipt.

All remaining source files, tracked science, ignored dependencies, original bundles,
pointing evidence, Citlali 4.x/5.x, branches, stashes, seven working folders and all
backups remain preserved. The subsequent documentation closeout records actual
completion; it changes no application/runtime/scientific behavior and is not pushed.
No additional deletion is authorized. Earlier preparation entries below describe
the state before this approval and execution.

## Documentation clarity and scientific-file cleanup preparation — 2026-11-01

The documentation entry points now distinguish current instructions, accepted
scientific specifications and dated evidence. The pointing/handoff integration
is described as completed, and the September contract handoff is labeled as a
dated transition. Historical records and scientific authority are unchanged.

[Batch C](SCIENTIFIC_WORKSPACE_CLEANUP_2026-11-01.md) is prepared for owner review:
238 untracked historical document/check/render files (about 64 MB), with a fresh
verified archive and scratch restoration, are proposed for removal from the older
scientific workspace. Its 465 original status paths remain unchanged. Approval
would leave 227 paths, including all original bundles and pointing-analysis files.
The full folder, branch, tracked source, build dependencies, pointing work,
Citlali 4.x/5.x and all backups remain protected. No deletion or push is authorized
by preparation; the packet binds the exact plan and independent review.

## Owner-approved A+B folder retirement completed — 2026-10-31

Grant approved removal of the completed engineering and parked scientific-contract
handoff folders, explicitly accepting restoration of the parked chat's working
folder before resuming there. The [retirement record](WORKSPACE_RETIREMENT_2026-10-31.md)
and [workspace map](WORKSPACE_MAP.md) record seven remaining folders: **five
refactor folders plus two protected legacy/performance folders**.

Both retired commits remain in mainline ancestry and verified history backups.
Full physical archives, scratch Git-state restoration, independent review, fresh
pre-execution checks and post-operation preservation checks passed. The removals
changed no branch, tag or stash. Both pointing workspaces, the pilot executable
fallback, older science workspace, Citlali 4.x/5.x, all recovery evidence and the
shared Git store remain protected. The following documentation-only closeout
updates mainline's records; no application code, native runtime, science policy,
Unity operation or remote write is part of this cleanup.

The older scientific workspace's 465 paths are individually classified and copied
into an organized external catalog; originals and ignored dependencies remain
unchanged. Scientific authority is routed separately from drafts and evidence.
MacOS-managed metadata restoration limits remain explicit in recovery receipts.
The exact operation, independent checks and final documentation commit are bound
by the execution packet's `COMPLETION.json`. Earlier dated entries below retain
their historical counts and scope.

## Owner-approved pointing and handoff integration — 2026-10-31

Grant approved pointing cutoff `6969dcf8168bcffbdfdbf7ebe56a22730545e086` and handoff
cutoff `1f3bf6db744050102bc78e06917613e5dbe7fe3d`, candidate preparation and local
integration after supported Spack checks and independent exact-source review.
[Owner acceptance](../validation/pointing_handoff_integration_2026-10-31/OWNER_ACCEPTANCE.json)
binds the scope; the external completion receipt records the actual final source,
gates and guarded mainline move. This record is effective as completed integration
only when that reviewed candidate reaches local mainline.

The candidate combines the seven pointing evidence/planning commits and two
handoff commits, retaining historical status entries below. It adds the missing
pointing-table test to hosted CI while preserving full-history checkout and all
previous checks. Handoff production files remain identical to the approved cutoff;
no new uncertainty, weighting, FRUIT, grid or coordinate policy is introduced.
Current-state/status conflicts preserve the modern front page and dated evidence.

Qualification uses the already installed isolated Mac Spack dependencies and
`build/spack-pointing-handoff-20261031`, preserving the old qualified executable.
Full native, Python, configuration, package/runtime and pinned-consumer gates and
independent review are required before the guarded local fast-forward. Exact
source, executable and results are recorded in the execution packet identified by
the owner acceptance. Subsequent hosted CI requires owner publication.

Flux eligibility, corrected-POINT table conversion, SCIENCE/coadds, owner-run
observational qualification and production remain held. Pointing source branches,
Citlali 4.x/5.x, all existing workspaces, stashes and recovery evidence are protected.
One candidate branch is retained; no new working folder, push or deletion occurs.

## Workspace clarification and next pointing integration review — 2026-10-31

Published mainline `8078ba4567b3096b74ee378a99acfca270e27c3f` now passes
[hosted checks](https://github.com/toltec-astro/citlali/actions/runs/41201517670).
[Current state](CURRENT_STATE.md) and the [workspace map](WORKSPACE_MAP.md) distinguish
that accepted development baseline, active pointing work, frozen references,
retired branch names, retained working folders and recovery locations.
The verified inventory remains 10 local branches, 29 GitHub branches, nine
working folders and three legacy/performance stashes. These documentation changes
create no branch or working folder and do not rename or delete anything.

The [next integration proposal](POINTING_HANDOFF_INTEGRATION_2026-10-31.md) recommends
pointing evidence cutoff `6969dcf8168bcffbdfdbf7ebe56a22730545e086` and handoff cutoff
`1f3bf6db744050102bc78e06917613e5dbe7fe3d`. Independent scope review found only
documentation merge conflicts and a missing hosted table-test entry that must be
included with the implementation. The seven pointing commits are evidence/plans;
the two handoff commits introduce correction compatibility and guarded astrometry
table publication. Flux eligibility, corrected-POINT residual conversion,
SCIENCE/coadds, observational qualification and production remain held.

This is documentation maintenance and integration preparation only. The exact
cutoffs/scope and conditional local integration operation await owner approval;
no application merge, source-worktree change, push or cleanup occurred. Prior
source reviews do not replace combined-candidate Spack gates and exact-SHA review.
The earlier dated records below retain their original scope.

## GitHub checkout-history repair and cleanup verification — 2026-10-31

The owner published mainline `85cfa6e4064921d1ae7b4df87499f11cfd77665f`.
[Hosted run 41199043504](https://github.com/toltec-astro/citlali/actions/runs/41199043504)
failed because checkout fetched only one commit. The science-change ledger
requires historical source/integration commits for object, ancestry and patch
identity checks. Both Python matrix jobs encountered the same seven ledger-test
failures. The workflow now requests full branch/tag history (`fetch-depth: 0`);
test selection, scientific ledgers and application behavior are unchanged.

A fresh isolated public GitHub clone reproduced the seven failures with depth 1.
Fetching full published history made the same seven tests pass without source
changes. On this Mac with Python 3.13.2, all 203 source baseline tests, 75 build-tool
tests, 130 configuration tests, 300 configured POINT tests, checked-in configuration
contracts and full require-all configuration preflight passed. These are local
checks; a new hosted result requires owner publication. No native build, Unity
operation, scientific qualification or production change is implied.

The owner's branch-retirement commands were verified: 10 local branches, 29 GitHub
branches, nine retained working folders and three stashes. Engineering is retained
as a detached checkout at `5c4620105`; its branch names and the duplicate local
combined-candidate name were retired. Protected refs, including pointing and
Citlali 4.x/5.x, match the retirement snapshots. Recovery-bundle hashing, restored
object verification and all captured reflog roots passed. This checks the stated
recovery packet and ref/worktree status, not every byte of all historical products.

Work order, downloaded-log digests, red/green reproduction, cleanup verification,
local test logs and independent exact-commit review are recorded under
`/Users/gwilson/.codex/visualizations/2026/10/29/01a188f2-4d30-7e60-88a8-956b50bb08cf/citlali-ci-history-repair-20261031`.
This bounded local maintenance repair creates no branch or working folder and
performs no push or further deletion. The earlier dated records retain their
original scope.

## Local mainline integration and documentation consolidation — 2026-10-30

Grant approved bringing exact candidate `44171fd3a6ba5924f8f4dba0324defe0922c597d`
into `codex/refactor-mainline`. [Current state](CURRENT_STATE.md) is the concise
entry point; the [integration ledger](INTEGRATION_LEDGER.md) records exact owner
authority, prior canonical, governance incorporation and retained limits.
Acceptance documentation and a bounded Ninja version-header dependency repair
follow the qualified application source. The existing regression now uses the
actual build generator. Application numerics, defaults and scientific contracts
are unchanged; the reassessment and new native gates are recorded in the ledger.
An independent exact-SHA review and live compare-and-swap precede local canonical
movement. The external completion receipt records the actual final tip and gates.

The local Mac Spack prerequisite is complete. Eligible hosted CI follows owner
publication; Unity, immutable release/export, calibration, SCIENCE/coadds,
downstream qualification and production remain separate. Newer pointing/handoff
work, Citlali 4.x/5.x and all backups remain protected. No push or deletion is
authorized by this completed integration. Older dated entries below describe
their original checkpoints and are not competing current status.

## Isolated Mac Spack developer qualification completed — 2026-10-30

Grant authorized the 44-dependency installation in the existing combined
candidate. The [qualification record](SPACK_QUALIFICATION_2026-10-30.md) and
[receipt](../validation/spack_qualification_2026-10-30/QUALIFICATION.json) record
all 44 installed, fresh LLVM20/strict-C++23 native build, all 1,388 enabled
CTests, 207 baseline tests, full require-all configuration preflight, installed
synthetic consumers, four standalone headers and managed runtime identity.
One inherited test stays disabled. SDK26.5 selection resolves the SDK27/LLVM20
header incompatibility while preserving the real macOS27 target and exact lock.
Two unpolarized JINC fixtures now explicitly initialize their polarization flag;
production algorithms, defaults and scientific contracts are unchanged.

Final exact-source review, executable refresh and preservation are bound in the
external evidence packet. The local Mac developer prerequisite is complete;
root-package release/export, owner-run Unity, hosted CI and scientific/production
acceptance remain separate. Canonical remains
`e32c4584dec07617d6caa857d39bf13047b6c4b0`. No push or mainline move is authorized.
Active pointing, legacy 4.x/5.x, backups and upstream dependency store are protected.
The following assembly entry retains its earlier pre-installation checkpoint.

## Isolated pointing/engineering candidate authorized — 2026-10-30

Grant approved the acceptance table and exact pointing cutoff
`797d013f115e403a30663eb92254082e8e742826`, and authorized one isolated combined
candidate with engineering `5c46201057d6b6d1048aac2949a64e9a34e9bad3`.
The [candidate work order](POINTING_ENGINEERING_CANDIDATE_2026-10-30.md)
records the accepted development/diagnostic/evidence scope and preserved holds.
This candidate owns only its new worktree and branch. Canonical remains at
`e32c4584dec07617d6caa857d39bf13047b6c4b0`; moving it or pushing is forbidden.
Ongoing pointing may advance independently beyond the chosen cutoff.

The cutoff includes the completed five-case saved assessment and independent
review; no newer runtime changes are inferred. General v2 overlay defaults
remain 1 arcsec / coverage 0.1 / M10, distinct from the frozen trial's
2 arcsec / 0.15 / M10 and the prospective M5 diagnostic budget. No trial,
M5 preparation, calibration/SCIENCE/coadd qualification or production is
activated by candidate assembly. Historical OOF replay instructions are held
until their separately archived repair is recovered and qualified.

Assembly is complete at merge `c83375dc030095821999a0e0ff435f13bf82b914` with both
approved parents intact. The [local validation receipt](../validation/pointing_engineering_candidate_2026-10-30/LOCAL_VALIDATION.json)
records 1,388 enabled CTests, 207 baseline tests, 300 synthetic Python tests,
full configuration preflight, six tool-caller builds and supporting gates.
One inherited CTest remains disabled. Independent source review has no findings;
final documentation-only closure and executable identity are bound in the external
packet. Supported Mac Spack graph validation passes, but 44 dependencies remain
uninstalled for the current OS. Supplemental local checks do not waive supported
Spack qualification or later exact-candidate owner acceptance. Existing pointing runtimes,
legacy 4.x/5.x, all recovery evidence, stashes and dependency consumers remain
protected. Older entries below retain their original dated scope.

## Saved five-case POINT recovery assessed — 2026-10-30

Grant completed the five-case152418 experiment. The saved-product
[assessment](../validation/weighted_point_recovery_assessment_2026-10-30/REPORT.md)
authenticates the original CAL restoration, exact REF image parity and fixed
benchmark support. At M10 compact signed gains are99.46–101.41%; shoulder gains
are93.02%,95.19%,84.37% for a1100/a1400/a2000. Broad-source shape and aperture
losses remain, particularly a2000. Feedback-only seed differences decay strongly;
M10 residual norms are0.00000145%,0.0000186%,0.01552% of the injected shoulder norm.
These are descriptive transfer diagnostics, not absolute calibration acceptance.

M5–M10 changes are tiny for a1100/a1400. a2000's REF peak changes0.202% and centroid
0.00219″, while its shoulder response gains4.41 percentage points and seed residual
norm falls1.50%→0.0155%. Preserve the owner's prospective M5 economy, but do not
claim a2000 broad response is settled at M5. No iteration budget, source policy,
noise weighting or2″ grid was changed. No new reduction, source fit, restoration,
Unity operation or push occurred. Independent exact-source assessment review passed
with recorded limitations; the [review record](../validation/weighted_point_recovery_assessment_2026-10-30/REVIEW.md)
includes independent numerical and identity reproduction.

## Future POINT trials stop at M5 — owner direction, 2026-10-30

Grant reports that the prepared five-case 152418 test is running and requests
that future runs stop at M5 because little change has been apparent by then.
For subsequent POINT diagnostic trials, use M0 plus at most five feedback
applications (M1–M5), with no automatic extension. Preserve the final-step drift
and source-recovery/model-memory diagnostics; numerical settling alone does not
establish scientific adequacy. Any later proposal for additional passes must
identify the evidence and obtain an explicit owner decision.

The running, frozen M10 experiment is unchanged. Its completed M5–M10 evidence
can be assessed when Grant reports completion. No process was inspected or
interrupted, no bound runtime/input/manifest was edited, and no reduction or
monitoring was launched. This records a prospective trial budget, not a change
to general SCIENCE or production defaults. The current diagnostic runner still
encodes M10: adapting and verifying its budgets, endpoint measurements and
configuration together belongs to the next trial preparation.

Documentation-only recording under the engineering, successor and review
governance read for this turn. Base993a407efdc1bffe3fd2b2e9d089e3328d09d6ab;
initial worktree clean on codex/configurable-point-20261028. Scope is this status
entry only. Scientific/behavioral: owner direction recorded, runtime unchanged.
Architecture: unchanged. Evidence/repository: historical frozen records preserved.
Verification: diff and whitespace checks; builds/reductions are not applicable.

## Weighted POINT recovery diagnostic implemented — 2026-10-30

Grant approved implementation and owner-run preparation of the five-case152418
plan. The [implementation work order](../validation/weighted_point_recovery_plan_2026-10-30/IMPLEMENTATION_WORK_ORDER.md)
records the signed native diagnostic interface, one-use seed, immutable parent
hashes, actual weighted MAP reference checks, fixed-domain measurements and bounded
runner. Noise-weighting rules and2″ grid remain unchanged. Local synthetic/build,
config and broader checks pass. Independent exact-source review passed after two
bounded repairs; the matching clean-version runtime and local trial are prepared.
Read-only readiness passed; no observation processing occurred. See the
[owner shell handoff](../validation/weighted_point_recovery_plan_2026-10-30/HANDOFF.md)
and [exact preparation identities](../validation/weighted_point_recovery_plan_2026-10-30/PREPARED.json).

Deleted CAL transport requires one original-executable, exact-hash input restoration
in the owner's future shell run, followed by at most54 map-cycle invocations.
Archived reductions stay untouched. The runner never retries, tunes or continues
past M10, and stops the matrix on reference mismatch. Scientific release thresholds
remain unset; execution completion will not certify source recovery or calibration.

## Weighted POINT source-recovery test defined — 2026-10-30

Grant requested a bounded current-route test recovered from September25, retaining
noise weighting and2″ sampling and forbidding reductions. The proposed
[plan](../validation/weighted_point_recovery_plan_2026-10-30/PLAN.md) tests the current
policy first:152418, all three arrays, REF/compact±/data shoulder/one-time feedback
seed, M0 plus at most10 feedback applications. Five all-array trajectories are the
ceiling; no candidate policy, Gaussian-tail completion, second observation or
automatic extra pass is included. Current branch-local M0 selector initialization
and residual noise relearning are preserved; weighted references and AltAz frames
require explicit adaptation of historical tools. A1100 injection/source-free
mask overlap is disclosed as part of full-procedure response. Scientific acceptance
criteria remain separate from execution completion. No implementation, new fits,
source rasters, runtime/trial preparation, reductions, Unity or calibration issuance
occurred. Exact prior-work dispositions and existing-input anchors accompany the
plan; implementation and owner-run preparation are subsequent decisions.

## Saved a1100/a1400 feedback inspection — 2026-10-30

Grant retains noise weighting and authorized saved-mask/profile/sampling inspection
only. The [inspection](../validation/point_feedback_inspection_2026-10-30/REPORT.md)
verifies all twenty M0–M9 model associations and exact selected-pixel values. Both
masks stop changing after M2. a1400 has omitted positive shoulder brightness in all
four quadrants; a1100 is more asymmetric and mixed with negative structure.
Idealized containing-pixel sampling of saved Gaussian shapes gives 2″ relative L2
shape errors of 20.84%/18.24%, roughly halved at 1″, with negligible signed total
brightness error. These are representation diagnostics, not predicted flux losses.
No source refits, reductions, runtime/configuration changes, threshold decisions,
new trial preparations or calibration issuance occurred. Feedback support and
sampling merit separate controlled tests after owner approval; temporal studies
remain paused.

## Completed 152418 paired weighting assessment — 2026-10-30

Owner follow-up: retain noise weighting. Grant directs attention to whether the
a1100/a1400 FRUIT source feedback captures the source adequately. The current
follow-up is saved-evidence inspection and discussion; it does not authorize
changing feedback settings, preparing a new reduction or launching one. The
earlier hybrid-weight experiment remains a recommendation, not an active task.

Grant completed both arms. The [saved-product assessment](../validation/point_weight_control_2026-10-30/ASSESSMENT.md)
reauthenticates exact detector/sample support across all three arrays and M0–M10:
33 array-cycle comparisons, 726 segment pairs, identical HITS. Coefficient-dependent
output coverage masks differ and are recorded; background comparisons use common
pixels. Final noise-weighted peaks are 33.16%/16.57%/2.10% below equal weights in
a1100/a1400/a2000, while background scatter falls by factors 3.00/2.64/2.14.
a1100's deficit is already 32.37% at M0 and persists after numerical settling;
a2000 FRUIT recovers most of its much larger initial deficit. Compact aperture
measurements corroborate the a1100 brightness difference. This identifies the
combined weighting/feedback effect, not true flux loss or faulty detectors.
Cleaning-versus-mapmaking attribution and photometric qualification remain open.
No reductions, runtime changes, threshold changes or calibration issuance occurred
during this audit. Temporal studies remain paused.

## Paired 152418 weight-control preparation — 2026-10-30

Grant authorized a controlled equal-versus-noise-weight comparison on 152418,
with all reductions reserved to his shell. The bounded
[work order](../validation/point_weight_control_2026-10-30/WORK_ORDER.md) adds an
explicit comparison-only equal-coefficient arm through the current configured
POINT route. It shares original CAL and frozen health with the noise-weighted
arm, preserves all other settings and the ten-pass FRUIT recipe, and requires
exact support agreement at every cycle. Source models evolve independently as
consequences of weighting. Initial maps isolate the pre-feedback contrast.
The default noise-weighted route, 0.10 cut, unresolved-detector decisions and
calibration eligibility are unchanged. Temporal studies remain paused.
At preparation, no observation had been run or amplitude conclusion drawn for this
comparison. Preparation/review and owner commands are recorded in
[the handoff](../validation/point_weight_control_2026-10-30/HANDOFF.md).

## POINT/calibration audit; temporal research paused — 2026-10-30

Grant paused temporal-change development and redirected this thread to saved
POINT products, a1100 amplitude changes and the existing calibration machinery.
Keep the 0.10 cut, current runtime and detector selections unchanged. Telescope
optics, including possible thermal M1 deformation, must remain distinct from
detector-health claims. The [audit work order](../validation/point_calibration_audit_2026-10-30/WORK_ORDER.md)
authorizes saved-product measurements and read-only consumer tracing, with no
new reductions or calibration issuance. Both temporal studies remain preserved
research evidence, not a prerequisite statistical certificate for POINT release.

The [saved-product audit](../validation/point_calibration_audit_2026-10-30/REPORT.md)
finds that a1100's −29.3%/−22.6% peak changes are versus recent uniform trials;
versus archived V2 PPT they are +5.5%/−4.9%. The 152389 comparison also changes
pixel size, ranks and coverage; 152418 preserves those settings. Aperture behavior
shows improved background stability in 152389 but remaining ambiguity in 152418.
Different M1/M2 settings between observations are optical-state evidence, not a
measured explanation of loss or a detector-health verdict. Historical factors and
APT multiplication reproduce, but native POINT lacks qualified PPT/error/correction
compatibility and successor brackets 152391/152393. Existing SCIENCE YAML selects
reference calibration intentionally; no new SCIENCE execution is claimed. No
runtime, detector, calibration or release acceptance changes follow from this audit.

## Direct temporal-change synthetic study — 2026-10-29

Grant authorized a fixed-reference temporal-change study and synthetic map-impact
tradeoffs, preserving the0.10 optical cut and forbidding new reductions. The
[study](../validation/temporal_change_2026-10-29/REPORT.md) tests12,000 synthetic
realizations plus known-noise controls and a separate fixed-operator map sweep.
Direct contrasts avoid the earlier two stationary counterexamples, but learned
noise-dependence intervals fail nominal99% coverage and small/temporary changes
can be missed. Oracle controls identify dependence learning as a major limitation.
No automatic admission, harm threshold, detector restoration or runtime change
is accepted. Map tradeoffs are illustrative beam-unit simulations, not predictions
for the two saved POINT observations or three-array calibration qualification.

## Optical response / temporal stability synthetic study — 2026-10-29

After both weighted POINT trials completed under Grant's shell control, saved
health evidence showed that many unresolved detectors pass full-observation
response tests but fail short-subset precision. Grant authorized a revised
decision specification and synthetic cases, retaining the 0.10 cut and making
no new reductions. The [candidate rule and study](../validation/optical_decision_separation_2026-10-29/REPORT.md)
separate full-domain response from temporal stability without touching the native
learner, active runtime, YAML or observational membership.

47 focused tests pass; two strict-XFAIL scientific counterexamples expose a
stationary-response false veto from the proposed early/late non-overlap rule.
Twelve physical cases across sixteen fixed noise realizations support response
separation but do not validate that temporal veto. The candidate requires
revision before activation; no detector restoration, calibration acceptance,
Spack qualification or new observational run follows from these synthetic tests.
## Local branch consolidation completed — 2026-10-30

The [owner-approved branch archival](BRANCH_CONSOLIDATION_2026-10-30.md) completed
104 → 41 → 10 local branches. All 94 retired names are mapped to permanent
archive refs, plus 12 historical roots recovered from branch logs; independent
restore and post-operation checks passed. Seven working folders, pointing work,
4.x/5.x, three stashes and existing recovery evidence remain protected. Historical
verifiers use isolated restoration of original labels/checkout state. No science
acceptance, canonical integration, push or remote deletion was performed.

## Grouped refactor-folder consolidation completed — 2026-10-30

Grant expanded cleanup to grouped retirement after verified local backups and
restricted it to 2026 refactor work, excluding 4.x/5.x. The [operation record](REPOSITORY_CONSOLIDATION_2026-10-30.md)
records 13 retired folders and seven retained: five refactor workspaces plus two
legacy/performance checkouts. All 104 branches, three stashes and original
recovery evidence remain. Current pointing and its retained pilot fallback remain
protected. Saved OOF replay and pending launch preparations retain exact-source
recovery prerequisites; they are not cancelled or scientifically accepted by
archival. Native/scientific qualification, canonical integration, push and
production authority are unchanged.

## Working-folder consolidation prepared — 2026-10-29

Grant authorized preparation toward 3–5 active working folders with exact small
deletion batches approved separately. The [bounded consolidation record](REPOSITORY_CONSOLIDATION_2026-10-29.md)
selects five core folders, accounts for all other 15, and proposes only the
source-only paired-guard folder for the first approval. All 104 branch tips,
three stashes, the detached checkout and historical recovery commits are
preserved in independently restored backups. Three older folders’ 467 unsaved
entries have byte-verified archives. Pointing remains active and untouched.
Build/runtime dependencies hold the later batches; ignored binaries are not
assumed reproducible. No existing working folder, branch, stash or original
recovery artifact was deleted. Application/scientific status and integration,
push and production authority are unchanged.

## Hosted CI workflow validation repair — 2026-10-29

GitHub [run 40942913840](https://github.com/toltec-astro/citlali/actions/runs/40942913840)
at engineering source `941ccf476da011fa72043488fa566f7aafe45785` failed with zero
jobs. The introduced job-level `runner.temp` expressions were invalid for that
scope; YAML parsing and shell syntax checks had missed them. The bounded
[repair record](ENGINEERING_CLEANUP_2026-10-29.md) moves cache initialization
into a runtime step and adds explicit configuration for the existing custom
runner label. Actionlint 1.7.12 reproduces the defect and passes all three
workflows after repair. Hosted execution of the repaired revision remains an
owner-run gate. Application behavior, native/scientific evidence and the
completed 33-registration cleanup are unchanged.

## Approved missing-worktree cleanup completed — 2026-10-29

Grant approved only the [exact 33-registration metadata batch](REPOSITORY_CLEANUP_PROPOSAL_2026-10-29.md).
Repeated identity/absence, archive, object-reachability and dry-run checks passed
before pruning. Exactly 33 registrations were removed; all 20 existing worktrees
remain, and a fresh prune preview is empty. Immediate before/after checks found
all 104 branch tips, three stashes, shared reflogs, dirty-file contents, 41
original recovery bundles, two preservation artifacts and checked frozen runtime
files unchanged. Independent preflight and post-operation verification passed.
The two reflog-only commits remain recoverable through the verified bundle and
its retained prerequisites. No existing checkout, branch, trial or recovery
artifact was removed. The execution occurred at engineering source
`941ccf476da011fa72043488fa566f7aafe45785`; this documentation follow-up preserves
that source as ancestry and records the completed owner decision. Application,
scientific and supported-environment qualification status is unchanged.

## Collaborator engineering candidate — 2026-10-29

The bounded [engineering work order](ENGINEERING_CLEANUP_2026-10-29.md) has
completed build/test parity, native publication/resource ownership, shared
application input services and curated Python deployment. The implementation
snapshot is `8c3b676ec9c3f5d8c7ccbb0f0f2ede97a959c983`; documentation and
preservation proposals follow as separate commits. All 1,382 enabled native
tests, 207 baseline tests, full config preflight and 273 configured POINT
Python tests pass. The inherited disabled native lifecycle test remains
explicit. Mac environment recreation and focused lint/typing pass; supported
Spack/Unity and Linux runtime qualification remain open. No reduction ran.

[Current state](CURRENT_STATE.md) gives exact canonical/candidate/frozen-trial
identities, release blockers and the owner integration proposal. Grant confirmed
trials finished, enabling these local engineering checks; scientific product
assessment remains in the original chat. Original checkout and frozen runtime
identities are preserved. Repository inventory and recoverable metadata/object
backups supported an [exact proposed cleanup batch](REPOSITORY_CLEANUP_PROPOSAL_2026-10-29.md),
later approved and completed as recorded above. No branch deletion, push or
canonical integration occurred.

The older entries below retain their dated scope and acceptance status.

## Weighted POINT and FRUIT implementation candidate — 2026-10-29

The owner authorized the complete response/noise/FRUIT suite and chose conditional
resampled response intervals with their limitations reported. The new explicit
`citlali-point-v2` candidate connects all-array CAL, frozen optical-health decisions,
inverse-noise ALS and map coefficients, and fresh original-CAL FRUIT passes through
the existing configured POINT interface. The tunable optical default is 0.10;
the feedback budget defaults to ten. Uniform v1 behavior remains selectable.
See the [implementation and limitations](../validation/weighted_point_2026-10-29/IMPLEMENTATION.md)
and [bounded work order](../validation/weighted_point_2026-10-29/WORK_ORDER.md).

Reviewed source `331ff29ea1720b1454e671cbbab93814d8df8321` is now frozen with a
matching executable in fresh local trials for 152389 and 152418. The
[prepared handoff](../handoff/WEIGHTED_POINT_PREPARED_2026-10-29.md) records exact
software/configuration identities and Grant's shell commands. All 1,366 enabled
native tests, 256 configured POINT Python tests, 207 baseline tests and full
configuration preflight pass. Independent review caught and repaired an optical
bootstrap support mismatch; two new regressions detect that actual false-weak
classification. Corrected native and application reviews pass all three categories
within their stated local/synthetic scope. Both new project merges, snapshots and
resource checks pass; no reduction was launched. Grant alone launches them. Map improvement,
actual rejected populations, interval coverage, timing and scientific acceptance
are not established by these engineering tests. This candidate does not complete
the later POINT calibration-consumer/SCIENCE/coadd release milestone.

## Owner adopts configurable optical-response default — 2026-10-29

Grant accepted the atmospheric-response/noise-weighting direction after the saved
152418 assessment and chose **0.10 as the default minimum relative optical
response, tunable in YAML**. The [owner decision](OPTICAL_RESPONSE_POLICY_2026-10-29.md)
records `successor.detector_response.min_relative_response`, its normalized
meaning and the required effective-value diagnostic. The decision is settled;
the optical gate, inverse-noise coefficients and corrected-frame FRUIT connection
remain to be implemented and verified. The current profile must not accept and
ignore this future control. No runnable configuration, frozen trial or reduction
was changed by this decision record; Grant retains sole launch control.

## Owner adopts local compromised-detector exclusion — 2026-10-28

The owner subsequently approved the concrete repeated-level-shift/unassessable-
remainder rule, its implementation and a fresh152418 shell trial. The local
candidate now contains an explicit opt-in RTC decision and paired exclusion,
one original-input reapplication, and required compact detector-drop diagnostics.
Three focused native tests pass, including unchanged retained-detector values,
completed partial RTC handoff and forbidden donor reuse. The local CTest suite
passes1335 enabled tests (one inherited disabled); baseline tests and full config
preflight pass. Exact-source review and runtime freeze precede owner execution.
No new observation has been processed; final map-contributor counts remain
explicitly unmeasured by the RTC drop diagnostic.

The repaired source4767cc1440d973ee883868e4d744b060883db895 passed independent
exact-source review and was frozen with a matching native executable. All165
Python adapter/package tests pass. The fresh152418 trial passes check-only
TolTECA configuration/identity verification and TolProj resource validation;
Grant has the sole launch command in the
[prepared trial handoff](../handoff/DISTURBANCE_152418_PREPARED_2026-10-28.md).
Previous reductions remain intact; actual drops and scientific outcomes await
his shell run. This documentation closure does not change the frozen runtime.

Grant adopted observation-local exclusion of compromised detectors while
continuing when the remaining data support the requested products. Disturbance
evidence and downstream consequences must determine rejection; no arbitrary
minimum uninterrupted duration is selected. The
[owner decision and diagnostic specification](COMPROMISED_DETECTOR_POLICY_2026-10-28.md)
require compact, always-on counts by array, identities and reasons, separate
from prior unavailability and final contribution. This supersedes prioritizing
short-stretch assessment for152418. The automatic predicate was approved in
the subsequent implementation directive above; no reduction was run.
All-array product requirements and Grant's exclusive launch control remain.

## Configurable local POINT candidate and owner-run boundary — 2026-10-28

Reviewed source87e9217fc0016839d43684f539e93774199a32a1 connects ordinary
TolTECA-prepared YAML to all-array forward POINT with configured inputs, ALS
ranks, map pixels/coverage and resources. [Handoff](../handoff/CONFIGURABLE_POINT_LOCAL_RESULT_2026-10-28.md)
and [evidence](../validation/configured_point_2026-10-28/LOCAL_EVIDENCE.json)
record the exact source/runtime and outcomes. POINT152389 produced all three
maps and accepted qualified fits in111.83s; all11networks/66segments completed.
Independent152418 stopped correctly at network11/channel92's nonempty but
spectrally insufficient RTC support. Its failure and reference reductions are
preserved; no scientific guard or threshold was altered.

Grant alone triggers reductions from the shell. Codex prepares commands and
waits for his completion notice. The two local trials were launched by Codex
before Grant reaffirmed this boundary; no further reduction or scientific
reprocessing is running or authorized for Codex. The work order records this
correction explicitly. Source review does not authorize operational launches.

168 focused tests were independently reproduced;1332 enabled native tests,
207 baseline-tool tests and the full config gate passed. One inherited native
test is disabled. Local AppleClang/Homebrew evidence remains supplemental.
Conventional POINT flux-calibration compatibility, corrected-frame feedback,
SCIENCE/coadds, downstream analysis and Unity/Spack qualification remain open.
No push, canonical integration or production activation occurred.

## Delta-source AltAz repair and OOF JINC preparation — 2026-10-02

The owner resumed the coordinate repair and requests three same-sample a2000
JINC maps for152385–152387 in the historical R delta-source AltAz frame.
[Work order](../validation/oof_altaz_2026-10-02/WORK_ORDER.md) owns native AST
and ordinary POINT/OOF MAP frame enforcement, exact saved-slot/detector checks,
and the existing JINC runner. CAL/RTC/PTC, numerical rule, coefficient family
and support remain fixed. Original FK5 maps are preserved. POINT campaigns
remain closed; its historical FK5 feedback reader must reject new AltAz parents
until separately validated. This is not an optical solver or production claim.
Exact-source gates, review and freeze precede the owner foreground launch and
manual resume. No observational map accumulation has occurred at this checkpoint.

## OOF a2000 JINC run completed; coordinate repair deferred — 2026-10-02

The [saved assessment](../validation/oof_jinc_2026-10-02/COMPLETION.md) records
three successful map-only applications at524845cd7. Central100″ support is
complete and JINC removes much of the ordinary pixel grain. Central peaks are
137.31/554.33/227.05mJy/nominal beam. Equal recovered morphology remains
unestablished across FK5/AltAz. Full maps expose large signed-C cancellation
artifacts outside central comparison windows; numerical support is not blanket
scientific-quality admission. Prior outputs and all frozen parents are preserved.
The launch allowance is consumed; no new reductions or feedback.

Owner now requires delta-source(offset) AltAz for POINT and OOF. Implement that
through shared native AST/MAP after discussion of these results; this assessment
makes no coordinate change. POINT scientific campaigns stay closed. No optical
inference, remote access, integration, push or production claim.

## OOF a2000 saved-sample JINC preparation — 2026-10-02

Owner requests a new map-only comparison for152385–152387, selecting historical
1″ numeric JINC settings and an OOF-specific numerical-accuracy rule. The
[work order](../validation/oof_jinc_2026-10-02/WORK_ORDER.md) preserves existing
cold-M0 samples, calibration, uniform coefficients and native FK5 coordinates.
Shared JINC retains accepted exact-root/ceil-square semantics. Scan1 publication
identity is repaired for future MAP outputs; original defective scan2 strings
remain preserved with explicit descendant lineage. No morphology equivalence
was established by the prior focus-order assessment. Preparation/gates/review
and owner foreground launch remain required; no upstream reruns or feedback.
POINT remains closed; no integration, push or optical inference.

## a2000 OOF M0 assessed; improvement not established — 2026-10-02

The [completion assessment](../validation/oof_a2000_m0_2026-10-01/COMPLETION.md)
closes the bounded three-S/zero-R batch from exactf79db1faa. All36 ALS fits
converged; central32″ support is complete; native peaks148.11/564.85/245.77mJy/beam
preserve the focus pattern. Native texture/negative tails are worse than the
operational historical R maps. FK5/AltAz limits prevent exact consumer or paired
pixel assessment. MAP published scan2 identity strings despite bound scan1
inputs/AST: this is a provenance conformance defect, preserved and not silently
corrected. No extra attempt, optical inference or feedback was performed.

Numerical runtime106.72s; peak sampled process-treeRSS2.061GB; role retention
1.610GB and shared derived storage21.710GB. The launch allowance is consumed;
original launch commands are historical, not a retry authorization. Original
products remain unchanged. No quality-improvement/production claim; POINT stays
closed. See completion and external report measurements for bounded findings.

## a2000 OOF operational M0 supersedes unstarted a1100 proposal — 2026-10-02

Owner work order adopts a2000 networks11/12 for152385–152387: three serial S
cold-M0 starts, historical complete-band R reuse, zero R starts and feedback.
[Readiness](../validation/oof_a2000_m0_2026-10-01/READINESS.md) records977 detector
identities,853 positive calibration factors per acquisition and the genuine
existing a2000F2 filter. Shared RTC/CAL/PTC/AST/MAP owners remain authoritative.
Operational preprocessing gives LM600/600/600 and ML1024/1024/1024 supported
samples; unequal outer-map counts do not trigger the fixed-count defect in this
invocation. General solver defect and writer/reader half-cell discrepancy remain
unrepaired and optical inference unexecuted. Native S remainsFK5 with explicit
cross-frame limitations. The earlier six-role42.332GB proposal is superseded;
three-role shared peak reservation29.330GB is below30GB, with2GB free reserve.

Exact-source gates, independent review and freeze receipts govern launch; the
owner runs the foreground command and manually resumes with “done”. No Codex
observational launch, retry, sibling edit, remote access, push or merge. POINT
stays closed. The older status below is preserved as historical evidence, not
an active veto on this owner-approved M0 comparison.

## OOF engineering preparation validated; launch remains gated — 2026-10-01

The [OOF readiness report](../validation/oof_preparation_2026-10-01/READINESS.md)
records implemented/tested source0e63e6459112c0ddaeb284694612fd7d09b3d637:
explicit OOF/scan1 routing through shared native owners, exact detector/APT/Tune
identity, metadata-only preparation of152385–152387 and cold-M0 orchestration
without POINT source gates or feedback. Native1322, baseline207, POINT214,
OOF11 fixtures and required config gates pass; one pre-existing disabled lifecycle
test remains disclosed. Historical maps pass exact existing LMTOOF reader checks,
but its joint LM residual vector assumes equal valid counts: these maps would
leave623 uninitialized entries, now rejected at the attachment boundary.

No OOF observational reductions or inversions launched; POINT remains closed.
The proposed3R+3S network1–4 rank3 comparison is not launch-ready: reference
population selection, FK5/AltAz attachment, existing solver support repair,
model/astrometric authority and resource reservation remain explicit. Provisional
shared peak42.332GB exceeds30GB by12.332GB; R resource cost is not yet bound.
No cleanup, sibling edit, production activation, push or merge. This status update
is documentation/evidence only; future launch requires an exact rebuilt/frozen
candidate and owner-run foreground/manual-resume procedure. See the
[handoff](../handoff/OOF_PREPARATION_2026-10-01.md).

## POINT map-quality milestone assessed and closed — 2026-10-01

The [completion assessment](../validation/point_quality_2026-10-01/COMPLETION.md)
records three successful exact-a6d2c4bb2 roles, 15 feedback applications, no retry.
Corrected152420 peak291.818mJy/beam differs by0.008 from earlierB; compact analytic
finite-response gains improve from0.784/0.790 atM0 to1.027/1.001 atT5. Conditional
input-equivalent peak uncertainties13.745/14.096mJy/beam do not establish R/S
sensitivity. Paired-valid source exposure retention59.2%, residual response errors,
adaptive positive-arm support changes and unmatched R controls remain explicit.
Overall improvement over earlier processing is not established. No furtherPOINT
starts or tuning follow automatically; unused numerical allowance remains parked.
[OOF completion handoff](../handoff/POINT_TO_OOF_COMPLETION_2026-10-01.md) carries
local152385–152387 sequence into mode/scan1 and solver-adapter fixture preparation;
noOOF observational start, inferred feedback policy or production acceptance.
Prelaunch bounddocuments remain unchanged as historical inputs. Native executed
source remainsa6d2c4bb2; closeout changes only saved-product analysis and reporting.

## POINT map-quality checkpoint and OOF preparation — 2026-10-01

The [saved-product assessment](../validation/point_quality_2026-10-01/ASSESSMENT.md)
finds R/S scientific improvement not established: calibration lineage is explained,
but population/frame/weighting/support and response controls are not matched.
Repaired152430 endpoint is431.20mJy/beam with conditional sigma15.37; no new152430
pass required. Prepare only corrected152420 B-REF/compact± (three roles, noQ),
separate new14start ceiling, exact-source foreground owner/manual-resume workflow.
New observation starts zero at this checkpoint; no OOF numerical execution.
[OOF handoff](../handoff/POINT_TO_OOF_2026-10-01.md) nominates complete local
152385–152387/0/1 sequence and names native mode/scan routing plus unadopted
OOF feedback inference as execution boundaries. POINT morphology policy does not
become OOF policy. No production/scientific-contract activation or algorithm tuning.

# Citlali Refactor Status

## 2026-09-30 — POINT152420 APT lineage reconstructed; absolute selection open

The [lineage audit](../validation/point152420_amplitude_investigation_2026-09-30/APT_LINEAGE_ASSESSMENT.md)
traces explicit canonical baseline148670 versus historical152307. Their recorded
source fluxes divided by associated calibration amplitudes reproduce all1,342
common valid network1–4 factor ratios to6.66e-16 relative. Hero geometry preserves
historical factors. Ordinary matched POINT state is permitted; successor canonical
admission executes and no missing/doubled correction is demonstrated. The guard
verifies declared lineage, not scientific superiority of148670. That selection
rationale and absolute calibration remain open, along with map-response attribution.
A regression covers permitted alternative parents and rejection of copied factors
from the wrong declared parent. All1,321 enabled CTests,207 baseline tests and full
config gate pass. Three prepared M0 controls are deferred with their original
freeze preserved; zero new starts. No production algorithm or authoritative input
changed. The [resume record](../validation/point152420_amplitude_investigation_2026-09-30/RESUME.md)
supersedes the earlier ready-to-launch instruction.

## 2026-09-30 — POINT152420 calibration discrepancy investigation

The owner opened a separate [amplitude investigation](../validation/point152420_amplitude_investigation_2026-09-30/ASSESSMENT.md),
with six planned plus two diagnosed replacement starts, not additive to the prior
allowance. SciPy loading and the periodic-angle fitter are repaired; remeasured
B T5/redu09 peaks remain291.8103/574.5877mJy per nominal beam. Intermediate B
angle-bound fit measurements are superseded; original executed trajectories remain
unchanged. Common-detector successor/historical APT factors have medians0.40–0.45;
actual atmospheric gain is about1.0333. Historical a1100 included network0 and its
own initial plus four feedback applications. These establish a calibration lead,
not a map-level causal allocation. Three frozen-M0 controls are prepared to
separate native replay, common population and historical conversion before PTC.
No observation-profile start during preparation. Q remains parked; B photometry
and historical width/background differences remain unresolved. See the new
[resume record](../validation/point152420_amplitude_investigation_2026-09-30/RESUME.md).

## 2026-09-30 — POINT152420 completed; Q parked with fit limitation

The [completion assessment](../validation/rtc_point_transfer_2026-09-28/ASSESSMENT.md)
binds runnable source `518e05891`: eight roles completed all 40 feedback
applications and eight endpoints, with zero replacement starts. B peak rises
223.28→291.81 mJy/beam; Q ends at 291.87. Common-background scatter improves
only 0.052% with Q, while broad pixel response is 0.861 B / 0.780 Q. Independent
review supports parking Q in the tested a1100 networks 1–4 profile and retaining
B. This is no production or unrestricted-fit acceptance. Intermediate angle-bound
fits and fitted-constant coupling are recorded as D20; a supplemental refit was
unavailable because local SciPy failed to load. Two diagnosed replacement starts
remain unused, with no further numerical work scheduled. Frozen evidence is
preserved and the handoff now points to completion rather than relaunch.

## 2026-09-30 — authorized POINT152420 completion and bounded development autonomy

The owner authorized the [completion directive](../validation/rtc_point_transfer_2026-09-28/COMPLETION_AUTHORITY.md)
and standing in-scope successor implementation/repair authority, recorded in the
existing successor governance and AGENTS routing. [Completion preflight](../validation/rtc_point_transfer_2026-09-28/COMPLETION_PREFLIGHT.md)
separates auxiliary template support from unchanged 40 arcsec source/feedback
policy. The fresh eight-role completion batch retains the two historical failed
trajectories and permits two further diagnosed replacement starts, never blind
retries. B five-application completion and B/Q scientific assessment are now complete
as recorded above; this paragraph preserves the preparation history. No production/default change, Unity access or push.

## 2026-09-29 — redu09 saved-map contrast qualifies footprint diagnosis

[Owner-selected redu09 comparison](../validation/point152420_map_comparison_2026-09-29/redu09/ASSESSMENT.md)
finds574.59mJy/beam and12.57×7.31arcsec under the same free-ellipse fit,
versus223.28mJy/beam and10.81×4.84arcsec in successor M0. redu09 records
FRUIT enabled at iteration index4; current M0 precedes FRUIT, so no controlled
recovery or treatment improvement is inferred. Its46.56arcsec template extent
also fails the unchanged40arcsec helper, showing containment failure alone does
not establish a faulty reduction. Pipeline policies remain unchanged; all input
maps and original comparison evidence are preserved. No reduction or launch.


## 2026-09-29 — transfer reaches M0; saved-map elongation comparison

The runtime-repaired152420 B-REF completed RTC on four networks, all24 PTC fits
and M0, then stopped at the fixed-template40arcsec boundary before any FRUIT.
[Saved-map comparison](../validation/point152420_map_comparison_2026-09-29/ASSESSMENT.md)
uses the same freely rotated descriptive fit: earlier a1100 map8.16×5.94arcsec,
current10.81×4.84arcsec. Pixel averaging and a core-only check preserve the
elongation difference; the current fitted center plus3major FWHM reaches41.27arcsec.
The upstream cause is unresolved. Production policies and campaign inputs remain
unchanged; no new reduction, gate relaxation, launch or adoption is authorized
by this evidence follow-up. Original maps and failed attempts are preserved.


## 2026-09-29 — approved transfer runtime-policy repair

B-REF at6eb15ca33 stopped before FRUIT: network4 channel155 lacked a full diagnostic
window, and network1 scan4 exhausted100 PTC iterations. One trajectory is charged.
After independent diagnosis, the owner explicitly approved conditioned diagnostic
padding and cap500 with unchanged convergence tolerance/rank.
[Runtime repair](../validation/rtc_point_transfer_2026-09-28/RUNTIME_REPAIR.md)
binds this intentional development profile, preserved failed attempts, fresh root
and tightened per-role storage admission. Exact-source tests/review must pass
before owner relaunch; no new trajectory or adoption is implied by repair.


## 2026-09-29 — owner-authorized transfer build repair

The first transfer attempt stopped at build exit 2 before any scientific work.
The owner authorized repairing and exercising preflight, then stopping for a new
owner launch. [Repair scope](../validation/rtc_point_transfer_2026-09-28/BUILD_REPAIR.md)
records explicit configure-before-build, a preflight-only stop before B, preserved
failed evidence and a fresh launch root included in the shared storage budget.
Scientific policy and the eight-trajectory ceiling are unchanged. Exact-source
build/test evidence and independent review must pass before the new ready handoff.


## 2026-09-29 — independent POINT transfer preparation

The owner resumed preparation for POINT152420/0/2, a1100 networks1–4. The frozen
portable rule and bounded foreground runner are recorded in
[preflight](../validation/rtc_point_transfer_2026-09-28/PREFLIGHT.md) and
[resume](../validation/rtc_point_transfer_2026-09-28/RESUME.md). Local original
input bindings and short selector/runner fixtures pass. Full native build,
CTest/baseline/POINT/config/native-request gates are mandatory runner prerequisites;
no transfer trajectory or scientific result is claimed here. The 30GB bound now
includes prior retention, seven completed-role caps, active reservation and metadata;
an output exceeding its allowance stops without deletion. Historical excerpts do
not establish complete portable D88 recovery. Exact-source independent preparation
review must pass before owner launch. Its initial execution-safeguard findings
(partial terminal evidence and pre-import thread limits) are repaired and covered
by eight short fixtures; corrected-source review remains required. B remains rollback; adoption awaits measured
independent evidence and final scientific review. No production activation/push.


## 2026-09-29 — approved scratch cleanup verified; transfer preflight pending

The [cleanup closeout](../validation/rtc_point_transfer_2026-09-28/cleanup_2026-09-29/CLOSEOUT.md)
verifies153,062 native files /16.04GB removed, all7,347 protected files and2,620
retained campaign files unchanged, and17 byte-identical report artifacts after
removal. Remaining shared campaign bytes1.86GB leave28.14GB under30GB. The earlier
partial storage obstruction is removed; the full eight-role transfer budget and
portable-selector/native preflight remain unproven. POINT152420/a1100 networks1–4
remain selected; zero transfer trajectories launched. B remains reference.
Owner foreground execution avoided model monitoring. No additional cleanup,
cap increase, scientific launch, push or automatic follow-on.


## 2026-09-28 — routing repaired; bounded quarantine comparison completed

The [two-stage assessment](../validation/rtc_two_stage_2026-09-28/ASSESSMENT.md)
completes unchanged B and four frozen Q roles: 5 trajectories, 25 feedback
applications and 5 endpoints, with no failed launch or retry. B agrees exactly
with the sealed full M0–T5 reference. Quarantining network 2 D88's whole physical
run reduces residual scatter 39.62→30.46 mJy/beam on 58 shared event-footprint
pixels; one additional footprint pixel becomes unavailable, not clean. Overall
four science pixels and 0.069794% of MAP contributions are lost. Global/POINT
changes are small; compact response is unchanged, while broad gain improves and
morphology mismatch worsens. Keep B as the development reference; Q remains
experimental. Earlier failed campaign `da94a4379` remains failed evidence.
All scratch is retained; no production promotion, fixed11 revival, exposure
recovery, Unity execution, push, merge or automatic follow-on.


## 2026-09-28 — contamination-first residual audit stopped at failed replay gate

The owner prioritizes trustworthy accepted streams, maps and POINT measurements;
large rejection is acceptable. The earlier exposure-recovery/processing-scan
containment proposal is explicitly deferred. No unmasking or releveling is allowed.
The [new partial assessment](../validation/rtc_retained_residuals_2026-09-28/ASSESSMENT.md)
at science c51744486 completes an exact B RTC/M0 replay and a full CAL/M0
population audit, then stops at a native FRUIT campaign-scope rejection beforeT1.
One parent/trajectory and one attempted feedback are charged; zero completed
feedback/endpoints, zero replacement and zero Q trajectories. Full T5 population
equivalence and quarantine benefit remain untested. SavedT5 n1_w5 maps outside
final science support; direct final-map residual scatter is comparable to the
saved local noise, which is not proof of cleanliness. B remains baseline; fixed11
parked. The no-replacement order blocks further science. Compact preservation,
saved-only reproduction and independent review govern closeout; new scratch
cleanup needs new exact-scope approval. No production change, Unity, push or merge.


## 2026-09-28 — step-rich networks 1–4 consequence assessment

The [four-network assessment](../validation/rtc_step_consequences_2026-09-28/ASSESSMENT.md)
uses POINT152430/0/2 **a1100 partial array**, source839f31b28: four completed
M0–T5 branches /20 feedback; five conservatively charged launches include the
single repaired CLI-routing replacement. No extra RTC-only capture. Network3
loses50.27% of valid x detector-time; unresolved-extent run exclusions dominate.
Recoverable information is not demonstrated. Several retained transitions are
largely removed by PTC with no measured consequential penalty. Compact T5 gain
0.9895–0.9909; broad0.8486. Positive injections change one event/support decision;
full REF ideal normalization and unavailable support remain explicit. One
unimplemented containment comparison is proposed, pending separate approval.
B retained; fixed11 parked. After independent review and new exact-scope owner
approval, the guarded procedure removed 102,336 native files (11,019,638,906 bytes),
verified all 5,130 protected paths unchanged and completed its one exhaustive
check. All 13 artifacts (six figures) regenerated exactly under OS read denial
after deletion. See the [closeout](../validation/rtc_step_consequences_2026-09-28/CLOSEOUT.md).
No production/default change, Unity execution, push or automatic follow-on.


## 2026-09-28 — POINT step cleanup completed after owner approval

The owner explicitly approved the pending native scratch deletion. The unchanged
reviewed procedure removed60,540 enumerated files (5,235,017,122bytes), verified
all3,632 protected paths unchanged, and completed its one exhaustive native
scratch check. All17 saved-report artifacts (11figures) regenerated exactly
under OS read denial after deletion. Scientific results and the B/fixed11
choices are unchanged. See [closeout](../validation/rtc_step_point_2026-09-27/CLOSEOUT.md).
No new scientific execution, push, merge, or follow-on.


## 2026-09-27 — bounded POINT step assessment completed

The [assessment](../validation/rtc_step_point_2026-09-27/ASSESSMENT.md) at science
source `43b510b3d` completes five trajectories / 25 feedback applications, no
extra RTC-only captures or replacement. Frozen original-domain selection152420
exercises 89 admitted detector-event groups versus152430's9. B replay is exact;
planned/realized filter support agrees, with no donor crossing. Broader scan/run
exclusions carry measured cost; their avoidable fraction is not established.
Two retained unflagged x-transition examples survive RTC/CAL and are largely
removed by PTC. Best-supported next issue is Learn coverage, pending a separate
owner decision; no tuning or follow-on is authorized here. Active injections
change no event decisions or support; compact T5 spatial gain0.990–0.993, broad
0.873. Compact-minus fit-angle-bound width discrepancy remains explicit.
B stays development reference, fixed11 stays parked. Compact preservation,
saved-only isolation, independent final review and guarded cleanup govern the
local closeout. See [handoff](../handoff/RTC_STEP_POINT_2026-09-27.md).

## 2026-09-27 — fixed 11 Hz comparison completed (local experimental evidence)

The owner-authorized fixed population comparison completed at science source
`b3d997456a8b9762d9fc323e37827f96b4ec7b37`: 9 trajectories, 45 feedback
applications, 2 RTC-only captures, no replacement. Selected 331/486 nw11 and
151/491 nw12. The notch suppresses treated line power but loses 3.1884% of MAP
contributions, raises conditional peak uncertainty 3.32%, and increases median
exit latency 12.39%. Recommendation: retain B development reference; C-fixed11
remains experimental and is not adopted. No follow-on. Compact preservation,
saved-only verification and independent final review govern cleanup. See
`validation/rtc_fixed11_2026-09-27/ASSESSMENT.md` and
`handoff/RTC_FIXED11_2026-09-27.md`.


## Bounded RTC cost/source response — completed 2026-09-27

The [assessment](../validation/rtc_cost_response_2026-09-27/ASSESSMENT.md) completes
A (three REF and three pre-RTC responses) and B (three exact-equivalent REF runs):
9 trajectories, 45 feedback applications, one RTC-only capture, no replacements.
Warm initialized, fully re-solved observed-entry ALS rank 10, cold M0 and exactly
five applications are the development endpoint for POINT152430/a2000 networks
11/12. m4 is applied; m5 is recorded only. The cold rank10/T10 freeze is unchanged.

RTC occupies 15.88–18.77% of command wall time under explicit overlap bounds.
It suppresses high-frequency power for antialiasing but leaves the consequential
11 Hz line. Compact RTC projection gain is 0.996307; injection changes no support.
B's exact serialization changes reduce network-11 publication median by 30% and
command CPU by 3.81%; exit medians 72.676 s (A), 73.197 s (B) do not establish an
end-to-end speedup. B response is inherited only after all three exact gates.

At that closeout C was deliberately unselected because applicability was unresolved.
The subsequent owner order and fixed11 comparison above resolve that decision;
this historical next action is superseded.
No new numerical threshold, observation, Unity access, push or promotion.
Compact evidence is 90.6 MB. Saved-only reporting passed with original inputs
denied; independent final review passed at ed388e84d. Guarded cleanup removed
117,673 enumerated native files (7.908 GB), with all 31 protected inputs unchanged.
Remaining campaign metadata/FITS were outside that deletion plan. See [reproduction](../validation/rtc_cost_response_2026-09-27/REPRODUCTION.md)
and [handoff](../handoff/RTC_COST_RESPONSE_2026-09-27.md).

## Bounded POINT latency/PCA comparison — completed 2026-09-27

The [owner-authorized comparison](../validation/point_speed_pca_2026-09-27/OWNER_DIRECTIVE.md)
completed26 trajectories/198 feedback calls,20 raw parents and26 endpoints with no
replacements. A science e28f6630f passed exact rank10/rank15 and shortened-prefix
regressions. B science08f81382d passed all12 cells and full support checks.
Recorded T10 median exits: current rank10 123.75s, warm145.80s, covariance163.63s.
However, repeated whole-campaign storage scans grow with run order; wall times
cannot establish intrinsic method speed ordering. Warm native fitting8.75→0.60s
is promising but no end-to-end improvement is established. Phase C deliberately
unselected. Current rank10 N5 completes in84.46s (single) with near-T10 compact
and shoulder response; this is descriptive, not a new stopping rule.

Keep the current rank10 reference. Next bounded recommendation: remove storage
accounting/provenance overhead without scientific changes before a fresh matched
latency comparison and subsequent independent-observation qualification. See
[assessment](../validation/point_speed_pca_2026-09-27/ASSESSMENT.md). Final independent
review passed at cec7917ef with explicit timing limitations. Compact evidence164MB
is committed; exact native cleanup13.22GB is verified, with31protected inputs
unchanged. No RTC change,
new observations/arrays, automatic stopping, push or production promotion.

## Bounded PTC rank-response/noise comparison — completed 2026-09-26

POINT152430/a2000 ranks 5/10/15 completed all 12 trajectories and 120 applications
at reviewed science source e3cbf1eeadda256e4d9f400a834f9f7d462c1ae2. Rank10 REF is
exactly equal to the frozen M0–T10 reference; all three rank10 injection regressions
pass. One raw-derived RTC/CAL parent, three noise packages/endpoints and nine ideal
controls; no replacement attempts or native errors. All 132 maps have equal full
coverage/support. The original frozen profile/tag remain unchanged. Final independent review passed
exact candidate e67cf6c4303ca4516e5a5c0947e6df70e41242f2 with recorded scientific and
local-environment limitations; implementation and evidence hygiene pass. Compact
evidence is committed and native scratch cleanup is verified.

Rank15 improves compact response-normalized conditional uncertainties (about 12%
peak, 31% template, 41% aperture), with lower residual power in both networks. It
also increases broad shoulder aperture loss: 81.6% recovery versus 84.3% at rank10.
Keep rank10 as reference; rank15 is promising for one independent-observation
confirmation, not a promoted default or universal optimum. No follow-on executed.
See [assessment](../validation/ptc_rank_response_2026-09-26/ASSESSMENT.md) and
[handoff](../handoff/PTC_RANK_RESPONSE_NOISE_2026-09-26.md). This supersedes only the
older deferral of this rank comparison. RTC and other method development stay
parked; no Unity access, merge, push or production activation.

## Bright-POINT downstream reference frozen — 2026-09-26

FRUIT method testing is parked. The next lane is RTC/PTC evaluation through the
ordinary MAP + BASE-POINT endpoint, using the single [pipeline quickstart](BRIGHT_POINT_PIPELINE.md)
and [handoff](../handoff/RTC_PTC_MAP_FRUIT_BASELINE_2026-09-26.md). The isolated
original-input POINT152430/a2000 regression completed M0 and ten applications on
its first attempt at b47c13e1f5b745b94880218e347f77b4142686ff. Every compared MAP and
candidate plane, measurement, initial noise field and conditional endpoint record
is exactly equal to the retained reference; no tolerance relaxation. Temporary
native arrays were removed after compact preservation. This is a bright-POINT
development reference, not production/all-mode qualification.

Fresh observations/upstream settings initialize their own M0/C0/BASE quantities;
PTC relearns per network/processing segment on every residual. Ten cycles, measured
brightness, unity gain, full replacement and unapplied m10 remain fixed. The
existing high-coverage continuation is informational, with genuine guards intact.
CORR/DIAG/JINC/CUT3/seed/extra-cycle studies, the proposed mode-count comparison,
and a pre-RTC injection boundary are deferred. No upstream experiment starts in
this closeout. Older next-step directions below are historical where superseded.


## POINT 152430 a2000 no-upper-coverage-veto comparison — completed 2026-09-26

All 15 trajectories completed M0–T10 at science commit ac2bee1febaab82b808f7f751374b797de033c6a: 150 feedback attempts, four physical inputs, nine ideal controls and three endpoint covariance analyses, without native failure or retry. Source/binary/input bindings and the current assessment are in validation/point_152430_no_upper_coverage_veto_2026-09-26.

The owner-authorized high-coverage semantic change preserves existing numerical predictions, lower-coverage handling and real-defect guards. Fresh M0's three pixels above the training maximum remain usable, with separate extrapolation metadata. No production/default or threshold change.

CORR equals BASE-POINT at all 55 paired map/candidate stages. The shoulder aperture mismatch remains −2.5498% of source; DIAG modestly improves it to −2.3219%, about 0.064 conditional aperture sigmas. The substantial 152389 supplement benefit does not recur; full covariance adds no demonstrated advantage here. Seed, compact and terminal-drift effects are small relative to matching conditional uncertainties. Keep the method/default decision parked.

Superseded attempt products and tracked records were erased without a new failure archive or Git-history rewrite. This run's inactive numeric intermediates are removed; useful new maps/masks, controls, measurements, inputs/configuration and reproduction records are retained compactly in permanent Git. Protected inputs and retained 152389 evidence remain unchanged. No downloads, push, merge or follow-on numerical experiment.

## Whole local-data RTC/PTC purge — completed 2026-09-26

The owner's later September 26 directive supersedes **all earlier saved RTC/PTC
retention and restoration claims below**, including unique/shared parents and
producer-specific restart exceptions. Across the whole local_data tree, 221,249
identified inactive outputs were removed: 356,819,904,701 logical bytes. Mixed
NetCDF non-target contents were first separated and verified (1,311 companions,
5.194 GB). Actual deletion-interval free-space gain was 353,300,783,104 bytes;
logical tree size changed from 970.754 to 619.129 GB. No failures or live exceptions.
All 329,137 original non-target file identities and all 20 symlinks are unchanged.

Maps, scientific conclusions, original manifests, raw/tune/calibration inputs and
independent matrices remain. Durable compact recovery records were committed before
removal at 6a0b75236c8880e0ae588f9b21c8766ebaa4eb9c in the permanent Git repository.
Deleted routes now require explicit upstream reprocessing; old full-payload seals
and canonical-copy availability are historical, not current. Current purge and
archive-reader notices make this absence explicit without automatic regeneration.
Six purge tests and eight archive-reader tests pass; independent safety and inventory
reviews bind the operation. No scientific algorithms or defaults changed.

The inventory identifies 21 sky packages complete against saved input inventories,
five with expected-inventory/calibration readiness unverified, and partial 123424.
Proposed citlali-work root, 200 GB working budget and 1.830/9.410/26.963 GB input
corpora await owner selection; they are not a quota or a limit on retained historical
data. CUT3 and the next observation remain parked. No Unity access, merge or push.
See validation/local_data_rtc_ptc_purge_2026-09-26/REPORT.md and COMPLETION.json,
and handoff/LOCAL_DATA_RTC_PTC_PURGE_2026-09-26.md. Stop after this cleanup/report.

## POINT 152389 importance and archive compaction — completed 2026-09-26

The owner's September 26 directive supersedes the earlier proposed science next
step: the unfinished three-pixel CUT3 experiment and second-observation comparison
are parked. The untested CUT3 hook was removed using its preserved recovery patch;
its directive, draft preflight and parked status remain in validation. No new
scientific processing, source/covariance fits, candidates or synthetic trials ran.

Authenticated cached extraction covers 729 measurement effects and 24 source
records. The a2000 CORR seed peak change is -0.103601 mJy/nominal beam,
-0.0127448% of its own REF peak and 0.0159702 of the affected branch's conditional
POINT-EXPECTED guard scale. This is practical size, not significance of a paired
difference or empirical endpoint noise. Park the isolated seed/peak/late-drift
investigations; retain the coherent shoulder-policy tradeoff as consequential
evidence. Current endpoint aperture/template, parameter and local-extreme scales
remain unresolved. No new science experiment is recommended from the small effects.
The 9.28448% compact-plus aperture discrepancy is relative to the injected increment;
it is 0.910059% of the REF source aperture and 0.554133 historical aperture scatters.

Reviewed duplicate compaction removed exactly 48,151 files, 110,330,864,284 logical
bytes (110.331 GB), with 6,287 directly retained counterparts. All 54,438 target and
canonical files were freshly hashed before removal; six confined byte restorations
passed. Post-removal checks confirm targets absent, 198,590 original retained file
identities unchanged, all original manifests unchanged, and cached report extraction
identical. Eight focused tests and seven existing FRUIT tests pass; independent
scientific, dependency, exact-manifest and post-removal reviews bind the evidence.
Two initial sandbox/Python startup probes aborted before copying or numerical work;
the later native-copy proof passed and its temporary arrays were removed.

Observed free-space gain was 110,390,718,464 bytes (110.391 GB / 102.809 GiB),
with 274.409 GiB available immediately after removal. This operation is separate
from the earlier 7,039-file cleanup below. The 27 original bundles retain 120.581 GB
of original payload; notices and the approximately 50 MB closeout bring the current
combined footprint to about 120.631 GB. This includes 7.303 GB of shared processing
parents and about 113.328 GB of derived evidence/producer-specific exceptions.
**The provisional 25 GB derived-evidence target was not met.** Historical C+D,
injected guarded, JINC and frozen/basis routes require distinct retained-only
producer checks before deleting unique states. The optional numerical replay/trial
allowances were unused; one ordinary REF route cannot establish them all.

Original full-payload seals remain historical; the two affected layouts are
intentionally incomplete until explicit restoration. A new compact archive index,
retained-file representations and seal bind current evidence and recovery pairs.
Readers fail explicitly for intentionally compacted paths and never regenerate
while reading. Source code, maps, small evidence, unique state, originals and
indispensable inputs remain. No merge, push or production/default change.

See validation/point_152389_importance_compaction_2026-09-26/COMPLETION.json,
handoff/POINT_152389_IMPORTANCE_AND_ARCHIVE_COMPACTION_2026-09-26.md and the external
successor-point-152389-importance-and-archive-compaction-20260926/ASSESSMENT.md.
The future reporting/retention convention is in doc/SCIENTIFIC_GOALS.md.
Stop: the bounded assessment and supported compaction are complete; no next
scientific experiment is launched or recommended from these small effects.


## POINT 152389 approved duplicate cleanup — completed 2026-09-26

Owner approved the three exact targets in the recovery cleanup proposal.
All 7,039 target/retained pairs were freshly SHA256 verified before removal;
only the enumerated duplicates were deleted. All three target directories are
absent, preserved copies remain unchanged, and eight selected checkpoint
bindings authenticate before and after. Packet-specific records and the
unfinished CUT3 work are preserved. The old ready packet has a visible
retirement/restore notice; original scientific manifests were not rewritten.

Deleted logical payload is 11.925 GiB. Measured available-space increase was
1.296 GiB, to 173.180 GiB; do not equate logical deletion with physical recovery.
The filesystem accounting difference is recorded without assigning an unproven
specific cause. See validation/point_152389_recovery_cleanup_2026-09-26/
EXECUTION_COMPLETE.md and the exact execution receipt/deletion ledger.

The earlier approval-pending inventory below is historical and is superseded
for these three targets only. No larger deletion batch, scientific application,
Unity access, merge or push occurred. The unfinished bounded m1 replay/CUT3
implementation and independent pre-execution review remain the next science work.

## POINT 152389 recovery and cleanup inventory — 2026-09-26

Owner requested state recovery, generated-product cleanup and next-step planning
after the interrupted session. The last completed scientific checkpoint remains
the September 25 saved-product diagnosis below. The authorized a2000 three-pixel
m1 continuation stopped in preparation: one untested 20-line logging hook and
directive/preflight drafts, no new experiment output or live scientific process.
Implementation, tests and independent pre-execution review remain unfinished;
no new science application is recorded against the 18-application ceiling.

Eight selected checkpoint identity bindings authenticate. Recovery snapshots,
disk/dependency inventories and the exact proposed cleanup are recorded in
validation/point_152389_recovery_cleanup_2026-09-26 and
handoff/POINT_152389_RECOVERY_AND_CLEANUP_2026-09-26.md. Independent preservation
review passes with limitations for three redundant trees: 7,039 files,
11.925 GiB logical, all identical to retained copies. Exact deletion approval
is pending; nothing has been deleted. Current POINT products, raw originals,
the earlier immutable checkpoint and ready/local-evidence remain retained.

Next: approve/execute the bounded duplicate cleanup, then finish/review the
existing CUT3 implementation. Run the unchanged m1 replay T2–T10 first; only
after replay passes run the three-pixel intervention T2–T10. No new scientific
result, policy adoption, Unity access, merge or push is claimed by this recovery.

## POINT 152389 a2000 saved-product diagnosis — completed 2026-09-25

Cached-only analysis covers 15 histories/165 states, 33 seed differences,
30 exact candidate partitions, 99 signed responses and nine unapplied
same-map cross-candidates. No new fits, candidate evaluations or processing.
Policy-dependent seed divergence first appears in m1, affecting T2;
compact policy differences first appear in m2, affecting T3. CORR retains
nine late seed-only supplemental pixels, with nearly stationary but still
decreasing recorded late differences. This is not an asymptotic conclusion.

CORR T10 seed coefficient0.010234 is artificial-shoulder normalized: sampled
parallel peak0.412740mJy/beam, orthogonal norm8.99952 versus parallel2.98448,
full-map max4.70609. Fitted peak changes−0.103601mJy/beam (−0.0127448% ownREF),
large aperture+173.555 (.203416% ownREF). CORR compact-plus aperture discrepancy
is+776.465 (9.284% of ideal compact increment), while fitted-peak discrepancy
is−.851772 (−1.047%). Shoulder aperture recovery improves substantially.
Overlapping admission pixels support a related sensitivity, not a proven
common cause; DIAG compact asymmetry persists without late seed dependence.

Focused ten tests and independent arithmetic/figure/interpretation review
bind the isolated reporting lane. All3424bound inputs (~.938GB) authenticate;
no125GBparent rehash. Initial plotting/font-discovery guard failure remains
explicit; successful arithmetic matches it. Five inspected figures, full
pixel/measurement ledgers, limits and one unexecuted three-pixel m1 intervention
recommendation are in validation/point_152389_a2000_saved_diagnosis_2026-09-25.
Exact revisions and derivative seal are recorded in its COMPLETION.json.
Stop: no adoption, new science, appliedm10/cycle11, Unity, merge or push.

## POINT 152389 guarded feedback comparison — completed 2026-09-25

The authorized BASE-POINT/CORR/DIAG five-branch comparison completed all 45
trajectories and 450 native feedback applications. Twelve physical M0s were
reused; no new initial PTC/MAP, RTC/CAL, calibration fields or JINC execution.
The unchanged POINT-EXPECTED guard accepted all 495 stages. Minimum frozen-C0
S/N is 79.97 including M0, and 98.13 across feedback outputs. T10 consumed m9;
m10 and 27 same-map cross-candidates remain unapplied. Full histories, 297
response controls, 27 ideal-addition fits and nine endpoint diagnostics are sealed.

a1100 policies coincide (shoulder g=0.97437, eta=0.07571). a1400 shoulder g/eta
improves from BASE-POINT 0.91107/0.14559 to CORR 0.96444/0.09561 and DIAG
0.92774/0.12821, with tiny seed-only persistence. a2000 improves from
0.84988/0.22117 to CORR 0.99210/0.11327 and DIAG 1.00450/0.13126, but CORR
retains seed projection 0.010234 versus about 6e-6 for the others and worsens
compact-plus distortion. Both supplements increase compact sign asymmetry in
a2000. No blanket adoption follows. Endpoint background scales remain close
to C0; source-location transfer remains unvalidated and sigma_A is conditional,
not a new endpoint uncertainty.

All 9,900 segment records preserve the native recipe and known a1100 network-3/
scan-5 condition; no new processing failure. Subtract/rejoin and remap errors
are below 4.30e-11 versus the 1e-8 tolerance. Two a1400 compact-minus T6
angle-bound fits are retained. Independent numerical, ownership, figure and
closure review passes. Tests cover native 7, CLI 20, focused CTest 9, baseline
207 plus 137 subtests, all 305 successor tests through corrected broad/fixture
runs with 111 subtests, reporting/closure 10, and required configuration gates.
Unbuilt unrelated CTest targets and initial setup/report writer failures remain
explicit; saved fit caches avoided repeated inference. Local cached-dependency
validation is not Unity/Spack evidence.

Campaign source a30509934; numerical report 908f71d30; figures 49e5c4771;
closure code acbf5ed18. Exact roots, final seal, revisions and independent reviews
are in validation/point_152389_guarded_feedback_comparison_2026-09-25/COMPLETION.json.
See its ASSESSMENT.md and handoff/POINT_152389_GUARDED_FEEDBACK_COMPARISON_2026-09-25.md.
Only recommendation: inspect existing a2000 CORR seed-path products without new
fits, trajectories or retuning. Recommendation not executed. Stop: no production
change, cycle 11, applied m10, Unity, merge or push.

## POINT 152389 expected-source guard — completed 2026-09-25

Owner-selected POINT-EXPECTED-v1 implements one bounded Gaussian+constant fit,
sigma>=1.5arcsec during optimization, strict width/SNR>10 acceptance, positive
peak and inclusive20arcsec radial position. Amplitude uncertainty propagates
allseven nuisance columns through the original full frozen M0 covariance.
Ordinary rejection/nonconvergence gives complete empty selection; computational
failure remains unavailable. This diagnostic route leaves the historic fitter,
production defaults and normative SCI-POINT contract unchanged.

All18 archived diagnosis outcomes and15 real-map fits/candidates replay exactly
on the historical route. Newguard retains every bright control and rejects all
diagnosed/noiseless blanks; old9failed cases converge and reject onwidth. New
brightcandidate membership is unchanged; maximumpeakdelta1.37e−5mJy/beam.
All6144replayed fields+768stressreuses complete, everycore accepted/everyblank
rejected, zero computational errors. Remaining finite blank nonconvergence is
explicit and yields empty selections. Six thresholds now defined and allsix
replayed statistical screens pass:jointcounts9/6/6per1024 for bothpolicies,
U95=.01529/.01153/.01153; zero final validation supplemental events. StressCORR
finalevents0/1/2per256,DIAGzero. Validation fields were previously examined.
Validationempirical/predicted amplitudeerrors .982/.990/.957 withoutrescaling.
UnappliedT10 extrasCORR0/1/19 andDIAG0/0/11. No newfeedback/map/endpoint results.

Independent implementation/control review preceded calibration; final numerical,
ownership/evidence andfivefigure review passes. Focused17,successor300+111subtests,
baseline207+137subtests,requiredconfig and38available frozen-native/CLI checks
pass. Initial broad CTest could not run unrelated unbuilt targets; no fullsuite
pass claim or binaryrebuild. Exactcampaign0441f293e,report110fab8d2; closure/seal
identities in validation/point_152389_expected_source_guard_2026-09-25/COMPLETION.json.
Preserve original-C0/regional/source-depth qualifications. Stop: no newtrajectory,
production/default, Unity, merge orpush. Recommend only separatelyauthorized
BASE-POINT/CORR/DIAG trajectorycomparison. See associatedassessment and
handoff/POINT_152389_EXPECTED_SOURCE_GUARD_2026-09-25.md.

## POINT 152389 blank-fit diagnosis — completed 2026-09-25

The owner-requested bounded diagnosis reproduced 18 archived outcomes exactly
and ran three isolated budget-only probes, using existing fields. All nine
sampled failures exhaust max_nfev3000 with finite data, parameters and residuals;
all three probes still fail at6000. Failed-fit minor FWHM is below the2arcsec
pixel spacing. Coupled amplitude/width drift with little cost improvement is
consistent with poorly determined subpixel noise peaks, not proof of the cause
of every archived failure. Paired core controls converge in15/17/15 evaluations.
The inherited pre-fit absence rule admits all archived blank trials to fitting;
convergence and bound flags do not establish source presence. No fitter repair,
absence rule, threshold recalibration or feedback was adopted. Six gates remain
unavailable. Ten focused tests and exact archived-outcome/input checks pass.
See validation/point_152389_blank_fit_diagnosis_2026-09-25/ASSESSMENT.md and its
completion/review records. Runtime14.547s;18replays+3probes;zero new fields.

## POINT 152389 correlation-aware admission — failed launch gates 2026-09-24

The fixed ordinary-MAP CORR-NEIGHBOR-v1/DIAG screening campaign completed all
6,144 independent fields and 768 prescribed amplitude-stress reuses. Blank-scene
POINT solver failures make the joint search maxima incomplete: calibration
125/165/233, validation126/173/226, stress38/50/53 for a1100/a1400/a2000.
All core-scene outcomes are numerically valid. Finite constrained fits retain
the inherited no-candidate outcome; solver failures are not source absence.
All six thresholds and confidence bounds are unavailable. No CORR/DIAG
feedback, response, seed-persistence or endpoint-covariance trajectory ran.

All three BASE REF controls completed ten feedback cycles with exact original
maps, measurements, candidates, applied operands and same-stage PTC state:
660 segments and 3,960 numerical files. Thirty applications total; m10 remains
unapplied. Fifteen exact BASE saved-map screens and 30 nominal evidence screens
retain the distinction between unavailable admission and zero admitted pixels.
Original A+B M0 covariance and K0 were reused, distinct from BASE additive-r2
admission scale; no covariance refitting or scientific retuning occurred.

Independent science review passed the realized accounting, all BASE replays,
fixed covariance/generation checks and seven figures. A minor availability
label was corrected. Local gates pass:293 successor/111 subtests,
207 baseline/137 subtests,34 native/CLI tests and required config. Exact native
source ee54efb6d; validation0a651e88a; BASEbdd3d5645; final report1371640d6.
The 5,327-file root seal passed; all 29,474 consumed originals remain unchanged.
Exact seal completion is recorded in the associated validation directory.
Recommend only a bounded investigation of inherited blank-scene fit failures
and a reviewed absence/candidate-outcome rule before new calibration; not
executed. No defaults, contracts, MAP weights, source fit, Unity or push changed.
See handoff/POINT_152389_CORRELATION_ADMISSION_2026-09-24.md and
validation/point_152389_correlation_admission_2026-09-24/ASSESSMENT.md.

## POINT 152389 map-only JINC — completed with qualifications 2026-09-24

The complete owner-selected all-array rmax3/nsub16 experiment ran on the
original adaptive C+D histories. All 15 ordinary signal/numerator and source
measurement replays are exact. All 75 native accumulations pass the selected
componentwise certificate; no-member pixels remain unavailable. Three M0 and
12 T10 rejoin controls pass (maximum2.774e-11). Native sourcea5c45cd7e;
science/noise41e82b2ca. Header-only WCS repair preserved1,692 plane byte
sequences; failed attempts and the original sealed preparation are preserved.

30 primary maps,18 references,54 phases and1,536 T10 trials completed.
Zero trial failures;20 constrained trials retained. JINC lowers pixel scatter
but has no consistent response-referenced precision gain, increases phase
variation, retains the shoulder response deficit and adds unstable edge
support. All a2000 JINC source-fit pixels require noise-amplitude extrapolation.
All six ensembles remain conditional, qualified model calculations.

Numerical artifacts, WCS repair, realized science/uncertainty, assessment and
all 13 corrected rendered figures passed independent review at 0c8d54c1b.
The final 4,149-file bundle seal passed; all 8,254 original input hashes remain
unchanged. Root manifest and exact source bindings are recorded in the associated
validation COMPLETION.json. Current local checks:283 successor tests,
207 baseline tests,34 native/CLI tests and required config pass. No Unity,
production/default change or push. Recommend only a future correlation-aware
admission experiment on established ordinary MAP; not executed.
See handoff/POINT_152389_MAP_ONLY_JINC_FULL_2026-09-24.md and the associated
validation/point_152389_map_only_jinc_full_2026-09-24/ASSESSMENT.md.

## POINT 152389 a2000 REF basis sequence — completed 2026-09-24

Both a2000 branches completed M0 plus T1–T10. Regenerated REF replay is exact;
all 132 stage/segment bases and 3,401 consumed original identities authenticate.
Fresh branch means and own-candidate replacement pass independent review; no
observation Learn, support transition or m10 application. T10 g improves from
0.849880964 to 0.938558431, eta from 0.221172508 to 0.125459182, and rho from
0.162423992 to 0.109384368. Avoided old subspace +0.081198791 and changed history
+0.007478676 close within 3.051e-12 mJy/nominal beam. No default is adopted.

Execution/report source 6ac6b9dc7. REF/shoulder walls 115.419/103.084 s;
M0/T10 diagnostics 4.126 s; report 17.179 s. Three independent segment workers,
ordered publication, one numerical thread. 271 successor tests/111 subtests,
207 baseline/137 subtests, 28 native tests and required config pass. Local
validation remains supplemental, not Spack V2/Unity.

Scope deviation: inherited replay tooling performed 22 unnecessary control fits
(11 old REF, 11 redundant new REF) with no effect on candidates or scientific
state. This is disclosed, not retroactively waived; the reusable command now
reuses saved/required fits, with a no-fit regression fixture. No trajectory rerun.
Independent numerical and four-figure reviews pass with this qualification;
final metadata/source verdict is preserved in the validation receipt. One
sign-reversed a2000 shoulder comparison is recommended only, not executed.
See handoff/POINT_152389_A2000_REF_BASIS_SEQUENCE_2026-09-24.md and
validation/point_152389_a2000_ref_basis_sequence_2026-09-24/COMPLETION.json.


## POINT 152389 frozen-PTC shoulder decomposition — completed 2026-09-24

All15 authorized saved pairs M0/T1/T3/T5/T10 pass:330 native segment
applications, exact own-state means and cleaned residuals, primary map closure
within3.294e-12 and mean-aware closure within3.394e-11 mJy/nominal beam.
T10 uses savedm9; reverse anchor onlyT10. No Learn/admission/source fits or new
adaptive trajectory. All4,713 consumed original files authenticated.

T10 direct/feedback/mean/subspace projections are
0.909387/+0.081071/-0.005896/-0.010196 (a1100),
0.920764/+0.050269/-0.025895/-0.034067 (a1400), and
0.933620/+0.038435/-0.040975/-0.081199 (a2000), reproducing saved
g0.974365/0.911071/0.849881. Mean-aware DC is0.837154/0.830512/0.819027,
with FC0.147407/0.114627/0.112053. These are signed conditional allocations,
not a unique causal budget or uncertainty estimate. Retained-brightness changes
provide most feedback effect; geometry alone does not quantify protection.

Native execution6f00d638b; reportccddaf2e3;78.333s execution and6.854s final
report. Three array workers, one numerical thread each.265 successor/111
subtests,207 baseline/137 subtests,28 native tests and required config pass.
Local cached AppleClang validation remains supplemental, not Spack V2/Unity.
Independent source and numerical artifact audits pass; final figure/assessment
review is recorded in the completion evidence. One a2000 paired saved-REF-basis
sequence counterfactual is recommended, not executed. No production/default
change, integration, push, m10 application or cycle11.
See handoff/POINT_152389_FROZEN_PTC_SHOULDER_2026-09-24.md and
validation/point_152389_frozen_ptc_shoulder_2026-09-24/COMPLETION.json.


## POINT 152389 C+D response / robustness — completed 2026-09-23

Owner authorized the fixed eight-trajectory-per-array campaign: fresh REF,
three signed/broad pre-PTC injections, three initial-candidate interventions,
and one threshold5 comparison, each through at most T10. Original parents,
measurements, admission scale and unapplied m10 remain immutable. See
`handoff/POINT_152389_RESPONSE_ROBUSTNESS_CD_2026-09-23.md` and archived
owner directive. No default adoption, flux correction, upstream-response claim,
cycle11, integration, push or production activation.

All24 prescribed trajectories reachedT10 (252 native invocations). REF exactly
reproduces original products; independent native artifact audits pass. Compact
T10 projection gains span0.997439–1.015367. Broad shoulder gains are
0.974365/0.911071/0.849881, with spatial residuals larger than gain loss alone.
Initialization residuals are tiny atT10 (maximum peak departure0.000334631
mJy/nominal beam); threshold5 separately shifts peak/shape/aperture measurements.
No default is adopted. Runtime source26af74ac5; report source698e5eea5.
Final assessment and independent artifact review pass with stated limitations;
five constrained a1100 shoulder ideal fit controls are retained and qualified.
Allm10 remain unapplied.
Final report262 successor/111 subtests,207 baseline/137 subtests,28 targeted native and
required config gates pass locally; supplemental, not Spack V2 evidence.

## POINT 152389 post-FRUIT noise and uncertainty A+B — completed 2026-09-23

Saved M0/T1/T3/T5/T10 maps were compared on fixed common support and a
conservative four-major-FWHM union source mask; a larger five-FWHM union and
north/south/lag sensitivity were retained. No native observation execution,
feedback/source/weights/calibration change, m10 application or cycle11 occurred.
All15 saved peak/template/aperture measurements reproduce exactly; input hashes
and per-pixel network contributions verify before/after and across cycles.

T10 conditional additive peak SDs are7.905909/5.680591/6.628750 mJy/nominal beam,
from256 trials per array with no failed fits and finite constraints1/3/3 retained.
Original fixed template and all three apertures use the trial-refitted constant;
their joint covariance and raw/background cross terms are saved. a1100/a1400
are provisional model-based conditional estimates. a1100 has substantial regional
aperture covariance sensitivity; a1400's17 overlapping blanks fall below model
predictions. a2000 remains assumption-dependent: matched-depth north/south
background second moments differ markedly and no old blank survives the mask.
Background-to-source transfer after feedback remains an explicit assumption.

Matched fixed-background template noise changes−2.83/−0.89/+0.60% fromM0 toT10;
largest-aperture changes−3.18/−1.70/+5.62%. No fitted-peak M0→T10 uncertainty
claim is made from unmatched legacy models. Source response, calibration and
adaptive-FRUIT repeatability remain unmeasured.

Runtime source6b1e59c9e7032dcfe8181b85fed264ff805cbca4, companion52.164s;
independent192×16×6 synthetic validation30.496s. One of24 original linear
sampling checks failed; a prospectively fixed4096-draw linear-only follow-up at
5f5853bff67ff2f330400702461cb1afcd01fdb5 passed all8 checks while preserving
the anomaly. Numerical propagation is distinct from model representativeness.
Gates249 successor/111 subtests,207 baseline/137 subtests,28 selected native
fixture/CLI tests and full required config passed. Local native evidence is
supplemental AppleClang/cached dependencies, not Spack V2 reproduction.
Independent exact-source/artifact review passes all three categories with the
recorded limitations. No integration, push or production activation.

[Owner assessment](/Users/gwilson/work_toltec/local_data/citlali-validation/development-runs/successor-point-152389-post-fruit-ab-20260923/ASSESSMENT.md),
[full linked tables/figures](/Users/gwilson/work_toltec/local_data/citlali-validation/development-runs/successor-point-152389-post-fruit-ab-20260923/companion/REPORT.md),
`handoff/POINT_152389_POST_FRUIT_AB_2026-09-23.md`, and
`validation/point_152389_post_fruit_ab_2026-09-23/completion.json`.


## POINT 152389 FRUIT through ten cycles — completed 2026-09-23

The owner superseded the one-cycle stop and authorized nine further cycles per
array, reusing existing T1 and saved m1. All arrays completed T2–T10 after fresh
zero controls exactly reproduced all six parent planes and source fits. Every
cycle reused immutable original post-RTC/CAL data, learned PTC afresh under the
unchanged rank-10 recipe and restored the identical applied operand. No guard
tripped; coverage, normalization and eligibility remain unchanged. The inherited
network 3 / scan 5 failure persists without rescue or new failure.

T10 fitted amplitudes are 937.421686 /664.734078 /813.617700 mJy/nominal beam
(+14.836/+19.955/+37.111% relative to M0). Final amplitude steps are 0.00005205 /
0.00007847 /0.00176997. Widths, fixed apertures, profiles and background settle
together; candidate supports remain 35/49/68 pixels from m2/m3/m4 respectively.
No persistent period-two signature or late expanding footprint/pedestal is
observed. This is descriptive stabilization, not calibrated recovery or a
mathematical convergence claim. Stop: ten total cycles completed; m10 unapplied.

Runtime/report source `1c1393b4df31ae721597dabc82498eb000c02f59`, tree
`061dd4b4257aaf93a91c4fe503a160c5679acea0`; new workflow 270.297s. Ten focused
Python tests independently pass; 239 successor tests/111 subtests, 207 baseline
/137 subtests, 28 selected CTests and full required configuration preflight pass.
The native continuation rejects indices 1/11 before scientific input loading.
Local cached AppleClang evidence is supplemental, not Spack-backed V2.
Independent exact-source implementation review and completed-run audit pass all
three required categories, with recorded limitations. Final completion-record
review of `e1fe84d3faf438c0382d219930aacf40341737b4` also passes all three
categories with no remaining findings, including all 15 figures. No cycle 11, integration, push or activation.

Products, all 15 inspected figures, exact identities and scope:
`handoff/POINT_152389_FRUIT_TEN_CYCLES_2026-09-23.md`.

## POINT 152389 first FRUIT cycle — completed 2026-09-23

Exactly one nonzero threshold-3, unity-gain cycle per array completed after
fresh-PTC zero controls exactly reproduced all six parent MAP planes and source
fits. The owner-approved outside-disk no-feedback and direct identical-operand
removal/rejoin choices are bound explicitly. Original RTC/CAL products and
per-network/segment observed-entry ALS rank 10 recipe remain unchanged.

M0 → T1 fitted amplitudes are 816.311 → 919.123, 554.151 → 643.449,
593.401 → 761.964 mJy/nominal beam (+12.59/+16.11/+28.41%). Coverage,
normalization, input eligibility and output causes remain unchanged in all 66
segments. Only inherited network 3/scan 5 remains nonconverged. T1=R1+A1
holds within 1.81e-11 mJy/nominal beam. Replacement m1 adds 4/6/2 pixels,
removes none, and remains unapplied. This is not convergence or calibrated
source recovery; restored source content is not independent confirmation.

Scientific runtime source `dfc10ef5fd8ad880958c57278b6b07d36d841242`;
diagnostic repair `46bbeb182bb5e973c8356b51b2c8b509f7186c1b`. A saved-basis
layout defect affected only a projector comparison; corrected diagnostics-r2
preserves identical maps/m1, with no scientific rerun. Original receipts remain
preserved and explicitly superseded for that one comparison.

Whole bounded workflow 75.764 s; report-only correction 6.681 s. Three native
and three Python focused tests, 232 successor tests/111 subtests, 28 selected
CTests, 207 baseline tests/137 subtests and required configuration preflight pass.
The local AppleClang/cached-dependency build is supplemental, not Spack-backed V2.
Independent implementation and diagnostic-repair reviews pass all three required
categories with recorded scientific limitations. Final completion-record review
of `dc4eab09e772f9ab9ae95d0ecd2f6d44f2ebf7c6` also passes all three categories
with no remaining findings. No second cycle, noise campaign, integration, push or
activation. Full assessment, source/input identities, runtime and figure links:
`handoff/POINT_152389_FIRST_FRUIT_CYCLE_2026-09-23.md`.

## Bright POINT152389 admission prototype — 2026-09-23

The owner-authorized read-only candidate experiment now compares four controls:
threshold3 reference,2,5, and3 with doubled pixel-noise scale (equivalent6).
Measured-centroid eight-connected support retains source-relative map brightness,
with invalid support distinct from valid zero exclusions. The original40″ radius
fit, weights, upstream products and FRUIT state remain unchanged.

Recommend retaining reference threshold3 in all arrays for a first separately
authorized bounded FRUIT experiment. Actual candidate amplitude changes
+0.36/+0.95/+0.25%; width changes at most1.23%; no boundary/invalid-support contact.
All32 deterministic source-plus-correlated-noise trials retain each source in
every case; all384 candidate fits succeed without constraints. Reference median
paired amplitude changes+0.88/+1.30/+2.20% remain a clipping-related limitation;
a2000 stress width changes reach9.76%, so certain admission is not shape invariance.
A2000 inherited spatial-model caveat persists; no new noise investigation.

Runtime source `b9d455af113d46d42b83ba2ac7087de017e121ab`, companion36.891s.
Seven focused tests,229 successor tests/111 subtests,207 baseline tests/137
subtests and required config preflight pass. Exact-source independent numerical
and completion review of `c4583af71e21ed4140bce01488c4ccbeaa5f0e03` passes
scientific behavior with limitations, architecture and repository/evidence; no
remaining findings. Full products and scope:
`handoff/POINT_152389_ADMISSION_PROTOTYPE_2026-09-23.md`.
No FRUIT iteration, upstream reprocessing, integration,push or activation.

## POINT 152389 conditional additive uncertainty — 2026-09-23

A separate reusable saved-map companion now estimates full-observation additive
scatter using source-masked, coverage-dependent amplitude and signed directional
covariance. It reuses the exact saved seven-parameter Gaussian+constant fit,
including the40″ radius footprint and original weights/initialization/bounds.
Runtime source `d70233e1c22b96065f700d43ed65f952da3cf32a` changes no MAP, source
measurement, upstream processing, calibration, feedback or FRUIT state.

All256 refits per array succeed, with finite constrained fits retained. Additive
SD is8.633/6.024/6.596 mJy/nominal beam. a1100/a1400 are provisional conditional
estimates; a2000 remains an assumption-dependent calculation, with observational
errorbar unsupported by the spatially varying background after coverage
normalization. Monte Carlo precision4.4% excludes learned-model uncertainty.
Sensitivity uses equal64-trial budgets and flags depth extrapolation separately.
No Gaussian significance, calibration/attenuation uncertainty or admission rule.

Final companion52.328s; independent synthetic192×16 across six cases32.164s.
Synthetic challenge cases retain model-mismatch/long-range limitations even when
sampling-aware scalar checks pass. 222 successor tests/111 subtests,7 focused
tests,207 baseline tests/137 subtests and required config preflight pass. The
missing native protocol binary was restored from current source and cached local
dependencies solely for the baseline gate; no new Spack/Unity/native-science claim.
Independent exact-source completion review of
`3a544f3c93c1f5109765e0180e725992f3370154` passes scientific behavior with
recorded limitations, architecture/ownership and repository/evidence; no open findings.
Detailed products, applicability assessment, identities and gates:
`handoff/POINT_152389_ADDITIVE_UNCERTAINTY_2026-09-23.md`.
No integration,push,activation or broader scientific-method promotion.

## POINT 152389 balanced first-pass comparisons — 2026-09-22

The companion now reconciles the saved runtime as six forced 10-second processing
chunks within raw acquisition152389_0_2 and constructs all ten complementary
three-versus-three partitions from original summed numerators/normalizations.
The separate four-scan reference is not identified in the bound inputs; no chunks
are discarded. Every measurement uses fixed original footprints and each subset's
own coverage cut. Local depth, background context, detector/network populations
and exclusions accompany measurements; unsupported footprints remain unavailable.

Complete 40″ paired fits number8/1/0 and complete paired templates10/8/3 for
a1100/a1400/a2000. No individual chunk fully supports the40″ fit. These are
first-pass reconstruction differences; differential inherited cleaning response
remains unresolved, and complete support alone is not response equivalence.
No final uncertainty, calibration-instability diagnosis or FRUIT threshold follows.

Runtime source`12e1fc80a489ed898dd78357d5b46c4ecd24a058` preserves all parent
maps and processing state. Final run73.197 s, no upstream rerun. 215 successor
tests (111 subtests),207 baseline tests (137 subtests),required config preflight,
139 product hashes and483 FITS HDUs pass. Independent review identified and
verified repair of the timing-input ledger binding. Detailed exact identities,
results, figures, exclusions and final review are in
`handoff/POINT_152389_BALANCED_PAIRINGS_2026-09-22.md`.
Independent review of evidence candidate
`2995d2553c6cbecd2def033669229257854c8d40` passes science/behavior with
recorded limitations, architecture and repository/evidence; no open findings.
No integration,push,activation or production qualification. Prior companion
estimates below remain historical evidence; stricter complete-footprint rules
here govern the new balanced comparisons.

## POINT 152389 empirical uncertainty companion — 2026-09-22

The bounded reusable Python companion now reports per-array source-masked
background statistics, coverage-matched raw template/aperture scatter,
map-domain refit scatter and interleaved saved-PTC split maps. Exact saved
seven-parameter descriptive POINT measurements are reused; separately
unavailable SCI-POINT numerical methods are not invented or rebound.

Runtime source `3e9b5512e42e47e67dbdfe06b4c4183d0c707f61` preserves all
three six-HDU MAP files, cleaning, calibration, weights, source feedback and
FRUIT state. Fixed-template scatter is 12.92/8.35/4.79 mJy/nominal beam;
full 40-arcsec refit scatter is available only for a1100 (10.80). a1400/a2000
have only 1/0 complete matched refit placements. a2000 compact scatter uses
only five overlapping placements. Split source residuals remain an explicit
separate diagnostic; no threshold or significance is chosen.

204 successor tests (111 subtests), 207 baseline tests (137 subtests), required
config preflight and 240 independent synthetic maps pass. Synthetic cases
separate fit scatter from non-Gaussian model mismatch. Final companion runtime
is 8.346 s with previously accessed inputs; no native/RTC/PTC reruns. Final
products, definitions, exact artifact identities, review repair and retained
limitations are in `handoff/POINT_152389_EMPIRICAL_COMPANION_2026-09-22.md`.
Independent exact-SHA review of evidence candidate
`5b8a8ff763b325dc42372b5a54f2bc65bb9a22f8` passes science/behavior with
recorded limitations, architecture and repository/evidence, with no open
findings. The earlier upstream/network results below remain immutable parent
evidence. No integration, push, activation or production qualification.

## POINT 152389 network rescue validated — 2026-09-22

Owner approved the bounded RTC processing-boundary/VAL repair after the offset
and network-failure audit. The existing MAP branch now carries complete typed
science/context/outside-science relations into jump planning, preserves local
transition causes and the three-group detector rule, and requires the same
outside-domain restrictions when resolving filter support. No filter, detection,
APT, CAL, PTC or MAP numerical method is changed. Native tail facts no longer
stand in for a network-wide validity judgment. See
`handoff/POINT_152389_NETWORK_RESCUE_2026-09-22.md` for work-order scope and gates.

All 1,289 runnable rebuilt CTests, 175 successor Python tests, 207 baseline Python
tests and required config preflight pass locally. Final runtime source
`e93e8861be3b9d84049cc72d431fd72ab35d8959` recovers 2,936,552 retained
samples from nw2 and 1,379,512 from nw11; all six PTC segments converge in each.
All 7,616 nw0 control binaries are bit-identical. Three rebuilt MAP bundles pass
exact parent/operator replay and WCS/support checks; a1400 numerical planes are
bit-identical. Existing nw3 scan 5 ALS failure remains separately unavailable.
Fresh-context review found and verified repair of an interval-ordering boundary
case. Exact evidence candidate `38ab73d4437fbf14098d1d89d3424c6002fd2c36`
passes independent science/behavior, architecture and repository/evidence
review with recorded limitations and no open findings. See the linked handoff for
artifact manifest, source positions, measured runtime/memory and limitations.
Earlier completed MAP/audit entries below remain historical evidence.

## POINT 152389 offset/network audit — 2026-09-22

Owner follow-up finds that the older POINT offsets are altaz, with a different
APT and boresight coordinate calculation. A coordinate-only diagnostic retaining
all successor signals and selected samples, but using the earlier geometry and
altaz calculation, agrees with the earlier published offsets within 0.06–0.23
arcsec. No science product, selected APT, frame or treatment was changed.

RTC nw2/nw11 failure is now localized: respectively 2 and 15 admitted jump groups
fall in the native tail outside the six processing science intervals. The jump
planner treats known non-overlap as unavailable scan binding and throws before
RTC Apply/downstream VAL decisions, aborting each network worker. This is not a
VAL decision that every detector is unusable. The exact native replay reproduced
both failures and bit-identical events/times. Repair must preserve outside-domain
facts, local use/cause semantics, the existing per-detector jump-count rule, and
full context/filter influence; no tail-event bypass was introduced.

See `handoff/POINT_152389_OFFSET_NETWORK_AUDIT_2026-09-22.md` for the full comparison,
source/input identities, evidence and bounded repair direction. Original MAP
completion below remains a nine-network result. Network recovery and the
separate nw3 scan-5 convergence failure remain open. This evidence-only follow-up
changes no application source and claims no additional production qualification.

## POINT 152389 maps complete and independently reviewed — 2026-09-22

The requested central source is clearly visible in all three first-forward maps
of 1146+399. Runtime `a42373f75` preserves no spatial mask, observed ALS rank 10,
J2000 and the selected nominal beams/uniform MAP coefficients. Nine usable
network publications contribute; RTC networks 2/11 failed on transitions without
processing-scan support, and network 3 scan 5 failed ALS convergence. Those
failures remain excluded and preserved: this is not an all-network upstream PASS.

Final maps use 2 arcsec pixels and the previous 0.5 coverage cut. Measured
major/minor FWHM is 5.8×5.1, 7.2×6.3, 9.5×8.5 arcsec, with consistent centroids
near 4.4 arcsec east and 5.3 arcsec south. These are descriptive first-pass source
fits, not a measured full-chain response. All bundles pass exact PTC/operator
replay, WCS, support and provenance checks. Current gates: 1,284 runnable CTests,
175 successor Python tests, two real-parent mutation checks and full config
preflight pass. MAP cost 57.51 s wall / 34.40 s CPU / 1.465 GB peak RSS.

Products, retained upstream failures and diagnostics are under
`/Users/gwilson/work_toltec/local_data/citlali-validation/development-runs/successor-point-152389-forward-map-20260922`.
See the existing MAP handoff and
`handoff/evidence/MAP_POINT_152389_FORWARD_2026-09-22.json`. Independent review of `4c1aefac9` passes with recorded limitations and no
findings; the reviewer independently reproduced all three bundle replays and
source fits. No FRUIT, Unity access, push or canonical integration.
Earlier preparation/selection-pending entries below are historical.

## Owner-selected POINT 152389 follow-on in progress — 2026-09-22

The owner requests POINT 152389 (1146+399) as the first recognizable-source
demonstration. The prior 152390 three-network MAP remains reviewed engineering
evidence; it does not close this POINT request. All 11 supplied POINT networks
and 5,518 detector channels have verified local raw/Tune/APT bindings.
Bounded observation-identity, native processing-request and constant-pointing
adapters are validated for preparation-only scope at `7aa0d73e1`, with
independent review passing with recorded limitations. Scientific numerical
owners and ALS rank 10 remain unchanged. The owner explicitly selected the current no-spatial-mask treatment for
152389 on September 22, under its own observation-specific binding. Execution
has resumed. No POINT
RTC/CAL/PTC completion, map, source fit or final observational review is claimed.
See the current section of the existing MAP handoff.

## First real forward MAP pass complete and reviewed — 2026-09-22

Separate base maps for a1100/a1400/a2000 now exist from saved observed-entry
PTC networks 0/7/12 of observation 152390/0/2. Native runtime is `7d16b8019`;
final inspector is `6bbb2b58b` (reader-only repairs; native source unchanged).
All three complete bundles pass exact PTC/operator/numerator replay, required
handoff closure, FITS/WCS/support checks and visual inspection. The owner-selected
uniform family, FK5 J2000.0 and 5/7.5/10 arcsec fixed nominal beams are bound.
Independent Tier-2 review passes with recorded limitations and no open findings.

The pass took 146.45 s wall / 122.43 s CPU and 4.97 GB peak RSS. Current gates:
1,283 runnable CTests pass (one established disabled), 207 baseline-tool tests,
172 timestream-tool tests, two real-parent mutation checks and required config
preflight pass. Local AppleClang/Homebrew evidence is supplemental. Full upstream
response, covariance, original-footprint exposure and production qualification
remain unavailable; the measured Gaussian probe is MAP-only, inserted after PTC.
The three local networks do not stand in for the full Unity campaign or repair
its network-4 exclusion. No FRUIT, upstream treatment change, Unity access,
push or canonical integration occurred.

Durable products/evidence: `/Users/gwilson/work_toltec/local_data/citlali-validation/development-runs/successor-first-forward-map-20260922`.
See the [existing handoff](../handoff/MAP_SUCCESSOR_FIRST_FORWARD_001_2026-09-21.md)
and [machine-readable closeout](../handoff/evidence/MAP_SUCCESSOR_FIRST_FORWARD_REAL_2026-09-22.json)
for commands, identities, scope, results and prioritized next MAP+/FRUIT questions.
Earlier incomplete/blocked entries below are historical. Stop at owner review.

## Saved-PTC forward MAP candidate implemented — 2026-09-22

The resumed first-pass implementation connects completed saved PTC segments to
PTC-owned uniform coefficient publications, separate VAL coefficient-QC and
MAP-admission evaluations, AST-owned same-RTC-slot coordinates and a frozen
one-hot MAP plan. The native development entry accepts `terminal: map` with an
explicit saved-PTC request; upstream numerical treatment is not rerun.
Required bundles contain signed signal, numerator, normalization, incidence,
two support planes, exact sparse operator/output rows, and digest-bound producer,
AST/QC/admission records. Full upstream response, covariance and original-footprint
exposure remain explicitly unavailable; FRUIT is deferred.

An engineering run produced separate a1100/a1400/a2000 maps from available local
networks 0/7/12 (74,946,311 / 27,672,182 / 27,157,906 contributions). This is not
the September 21 eleven-network Unity campaign. Native binding mutation checks,
15 focused numerical/interface tests, 10 reload/replay fixtures, 207 baseline-tool
tests and required config preflight pass. Full current CTest passes with the
established disabled lifecycle case. Exact-candidate rerun, complete real-product
reload/visual inspection and final independent review remain pending. See the
existing MAP handoff for bounded scope and reproducible invocation.

## MAP frame confirmed; implementation resumed — 2026-09-22

The owner confirms FK5/equinox J2000.0 and that SourceRaAct/SourceDecAct
already carry this frame. Together with the selected 5/7.5/10 arcsec nominal
beams and uniform coefficients, this resolves the outstanding scientific input
questions. Their exact values are recorded in
`validation/map_first_forward_owner_binding_2026-09-22.json`. The connected
producer/admission/bundle implementation and real-data MAP pass remain work in
progress on the existing isolated MAP branch. Earlier blockers below are
historical. No FRUIT activation or upstream numerical change is implied.

## MAP owner follow-up: fixed nominal beams selected — 2026-09-21

The owner selects fixed nominal calibration FWHM values of 5, 7.5 and
10 arcsec for a1100, a1400 and a2000 respectively for the first forward pass.
Measured beam widths and focus/deformation effects remain distinct; these
numbers do not declare a measured PSF or realized transfer function. This
resolves the nominal-beam definition question for this work order. Publication
of that binding in actual CAL/MAP products remains to be implemented.

The owner specifies J2000 celestial coordinates. The narrower FITS/WCS
reference-system clarification (FK5/equinox J2000.0 versus another system,
and whether source coordinates already carry that frame) remains pending under
SCI-AST-041. The uniform coefficient family remains explicitly selected.
No numerical changes or real MAP run follow from this record alone. See the
owner-follow-up section of the existing MAP handoff; the prior blocked report
below is retained as historical evidence.

## First forward MAP increment: numerical core tested; real handoff blocked — 2026-09-21

The owner parked timestream development and authorized ordinary forward MAP
implementation, explicitly deferring FRUIT. Work is isolated on
`codex/map-successor-first-forward-001`, based on reporting commit
`686c280037762450b1870308c920e9191216dc16`; upstream numerical reference remains
`5cd3e28396a08917986f3ec73314a69d3605bd0d`. The owner selected the accepted
PTC-owned uniform family for this pass. It is not a default or inverse variance.

The new compiled MAP numerical boundary implements one-hot half-open placement,
positive-coefficient N/Q, exact science-support row selection, separate
normalization/science support, immutable same-operator companion application,
and original-footprint union arithmetic. Focused tests cover signed/zero values,
constant/delta response, small-N thresholds, ordering, concurrency, nonfinite
inputs, overflow/underflow, and original deduplication. This is **partial
implementation**, not a complete successor MAP product/CLI route. PTC coefficient
publication/QC, AST persistence, MAP/VAL admission and complete bundle publication
remain unimplemented. The default executable still ends at PTC/VAL.

Actual saved PTC arrays were inspected on local full networks 0, 7 and 12:
74,946,311 / 27,672,182 / 27,157,906 retained entries, no failed fits in these
specific earlier local runs. A separate bounded network-11 test has zero retained
entries and 124 failed fits; it is not positive coverage evidence. These local
results do not replace the exact 11-network Unity campaign or its network-4
exclusion. The inspector verifies numerical components and selected parent links,
not whole-chain scientific conformance, and returns MAP-blocked rather than PASS.

The real base-map boundary cannot be resolved from the available inputs:
`SourceRaAct/SourceDecAct` are labeled only J2000, without an authoritative
reference-system declaration; the selected APT and recovered beammap provenance
lack the originating fixed nominal-beam identity. SCI-AST-041 and SCI-MAP-002/044
forbid guessing these facts. Owner questions remain open. These are required
frame/calibration facts, unlike optional absent response, covariance or
original-footprint exposure. No MAP product, WCS diagnostic, source-response
measurement, NOI/FLT companion or FRUIT result was manufactured.

Independent review of repaired numerical candidate
`b319544483645b3591fee70aa5d4ea2ea12e3569` passes with recorded partial-scope
limitations. A discovered nonzero-subnormal rounding defect was repaired and
regression-tested. All 1,557 runnable CTests (1,558 registered; one established
disabled lifecycle test), 8 inspector tests, 207 baseline-tool tests and config
preflight pass in the supplemental local environment. Review does not establish
real-data MAP or complete-route conformance.

See [the worklist and resumption record](../handoff/MAP_SUCCESSOR_FIRST_FORWARD_001_2026-09-21.md)
for authority reconciliation, exact input evidence, tests, limits and commands.
No integration, push, Unity access, upstream treatment change or FRUIT activation.

## Full available-network campaign complete — 2026-09-21

Owner-returned parallel diagnostic evidence verifies PASS for all eleven
supplied networks: preparation 64671623, array 64671625, finalizer 64671626.
All 162 compact manifest entries and current completion records verify. Networks
0/1 reused sealed serial results; the remaining nine ran concurrently. The
continuation took about 36 minutes including 7m34s finalization. No reduction or
scientific implementation was changed; runtime remains exact 5cd3e2839 and
parallel scheduling source f5d589c84. Earlier pending statements below are
historical. The 44 exact worker comparisons and five reduction timings remain
valid at their original source identities.

Coverage: 5,518 requested detectors, 3,962 with CAL and some PTC support across
all three arrays; networks 6/10 absent. The sole network-4 fit failure remains
explicit, accounting for 0.0650% of all CAL detector-time. Diagnostic time
intersections and support-only 90% supplements do not change production masks.
Twelve requested / eleven active workers remain the fastest tested development
setting: 25.1 minutes, 81.31 GB sampled process peak, 6.66x serial speedup from
single unrepeated runs. The diagnostic costs are separate; 85.2% of summed
process-wall time is numerical residual/control comparison work.

Science: shared near-11-Hz CAL structure generalizes across arrays, with
concentrated-detector exceptions. Remaining identifiable output structure is
network-specific. Network 12 is the clearest consistent case above conditional
frozen-operator controls. Several large peaks chiefly reflect individual
channels; low-frequency evidence does not justify changing atmospheric learning
intervals. Controls are not physical noise estimates or source-transfer tests.

Retain the existing ALS10 development baseline. The one proposed next experiment
is a network-12-only held-out, paired-injection comparison against one fixed,
longer-learned 11.006-Hz treatment, measuring residual suppression and source
distortion together. This proposal requires owner authorization and has not been
implemented. No automatic rank/cleaner selection, new flags, MAP or FRUIT.
See the [full population/science/cost result](TIMESTREAM_SUCCESSOR_PTC_SPOD_001_2026-09-19.md#full-available-network-result--2026-09-21)
and existing performance handoff for exact evidence and review bindings.

## Parallel diagnostic scheduling — 2026-09-21

The owner requested concurrent network diagnostics after serial job 64668312
reported both network 0 Fourier profiles complete at 20m22s, with no completed
network checkpoint yet. That is progress evidence, not a completed diagnostic.
The former 1–2-hour estimate is unverified and must not be used as a gate.

The bounded continuation uses a Slurm array for the eleven supplied networks,
up to eleven concurrent one-core/16 GiB tasks. A shared preparation job verifies
bindings once; a finalizer waits for all tasks and verifies every completion.
The scheduler can place tasks on multiple nodes. Each scientific process remains
single-threaded, with the exact runtime 5cd3e2839 diagnostic, original saved
one-worker CAL/PTC inputs, 2/8-second profiles and 120-second pools unchanged.
No build, reduction, new treatment or scientific policy is introduced.

The old serial packet remains immutable. After the owner stops its writer,
completed networks are rehashed and reused in place under identical scientific
and environment bindings. Incomplete work restarts separately. Locks prevent
serial/parallel and duplicate-network writers from overlapping. Failed tasks
stop; other tasks stop if they observe a failure marker at their prelaunch
check. Tasks already past that check may finish and preserve their results. No campaign PASS
is possible with missing or failed tasks. Resume retains successful checkpoints.

Fourteen scheduling tests pass, including concurrent exact fixture outputs,
checkpoint reuse, mutation rejection, failure propagation and Slurm dependency
construction. The unchanged diagnostic tests and configuration gate are retained
in the exact packet checks. Independent exact-SHA/packet review is required
before delivery. Real Unity concurrency and scientific results remain pending.
Owner controls pushes, transfer, cancellation of job 64668312 and submission.
See the existing performance handoff for bindings, resource limits and commands.

## Unity worker equivalence complete; spectral diagnostics next — 2026-09-21

Owner-returned job64656301 and all123 compact-manifest entries verify. All44
comparisons pass across11 networks for the1/2/4/8/12-worker runs: numerical arrays
are bitwise equal and metadata has identical scientific meaning under the
existing enumerated runtime/provenance normalizations. Verifier source is exact
`6f1d5a1722e6486dc67d8dcf70cda50179fc6cc4`; reduction runtime remains
`5cd3e28396a08917986f3ec73314a69d3605bd0d`. No reductions/builds were repeated.
Verification took7983.96s, sampled process-family RSS306,532,352 bytes; accounting
took110.59s. The Slurm batch memory figure is a different measurement and is not
used as this process-memory estimate. Full scientific campaign closure remains
pending the existing spectral/residual diagnostics.

Of5,518 requested detectors on11 supplied networks,3,962 have nonzero CAL
support. Networks6/10 were not supplied. The sole PTC failure is network4 scan121,
native interval[147621,148841),319 fit detectors,100 iterations, stopping reason
`iteration-limit-not-converged`. Its387,422 eligible samples exactly explain the
entire CAL-to-PTC loss:3,173.761 detector-seconds,0.0650% of total CAL detector-time.
All other fitted intervals and networks remain preserved. Do not relax the
convergence rule or call the rejected fit successful.

The fastest measured setting remains12 requested/11 active workers:25.1min,
81.31GB sampled process peak, versus167.4min/15.88GB serial (6.66x speedup).
These are single runs, without optional repeats. Serial interval accounting is
9.53min input preparation,129.42min RTC including its evidence/publication,
6.42min CAL,16.34min PTC,4.45min final checks/publication,0.98min shared preparation
and0.25min remaining overhead. PTC numerical fitting plus application totals
182.07s; preparation/output dominate its remaining time. Parallel per-network
intervals overlap and must not be summed as elapsed runtime.

Next: execute the unchanged fixed2s/8s,120s-pool SPOD/matched-residual diagnostic
on the saved workers-1 outputs, one network at a time, one numerical thread,
1CPU/16GiB/8h. Representative full local networks0/7 already measured8.01/3.63GB
and320/129s; new Unity costs remain unknown. Each completed diagnostic is sealed
and can resume without repeating prior successes. Existing source/config/input
snapshots, inventory and cost traces are exact-bound. No new scientific settings,
reduction, rank sweep, raw transfer, build, MAP or FRUIT. Current17 diagnostic
unit checks and10 packet controls pass; exact-SHA/packet review is required.
Live canonical remains e32c4584dec07617d6caa857d39bf13047b6c4b0 and feature6f1d5a172
was verified pushed before this recording increment. See the existing
[performance handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_PERFORMANCE_001_2026-09-18.md).

## Completed Unity reductions; verification recovery — 2026-09-21

Owner-returned records confirm that all five fixed scheduling runs completed on
job64621061, using the unchanged tested runtime5cd3e2839. The job subsequently
hit its8-hour limit during output comparison. It is not a successful campaign
closure, and the timeout does not invalidate the completed reduction timings.

| Requested workers | Started workers | Wall (min) | Sampled process peak (GB) |
|---:|---:|---:|---:|
|1|1|167.4|15.88|
|2|2|116.5|27.25|
|4|4|66.6|47.12|
|8|8|41.1|67.41|
|12|11|25.1|81.31|

All five invocations report exit2 with network4 the only partial network. Keep
its failed PTC fit and successful upstream/other-segment products explicit.
Network0's complete1-versus2 comparison passes (8,560 exact binary files plus
16 semantically equal YAML documents); network1's6,928 binary files match, but
its metadata comparison was interrupted. The other equivalence checks and
frequency/time diagnostics remain pending. No full campaign PASS is claimed.

The bounded verification repair preserves the existing exact scientific rules,
parses each product once, reuses the one-worker reference for four comparisons,
and records atomic per-document checkpoints. Restart rehashes input content;
changed inputs, parser/environment bindings or corrupted checkpoints fail.
Six verification processes fit the owner's6-core/16GiB launch scope based on
local parser measurements; actual Unity costs remain to be measured. A separate
small packet reads the existing products and performs the unchanged cost summary;
it runs no build, reduction, optional repeat or spectral diagnostic. No new raw
or derived scientific arrays are uploaded. The spectral diagnostics follow this
verification as a separate stage with their existing scientific settings.

Local46 comparison/campaign tests,7 packet tests and config preflight pass.
The192.6MB representative document retains its exact pre-repair semantic digest;
parsing fell from38.0s/42.2MB peak to30.9s/45.4MB on the Mac. These are local
verification-tool timings, not Unity processing timings. Batch MaxRSS is kept
separate from process-family RSS; an out-of-memory failure was not demonstrated.
An independent fresh-context exact-SHA/packet review is required before handoff.
Canonical was reverified at e32c4584dec07617d6caa857d39bf13047b6c4b0 and the pushed
spine at a3785432a6860eb7e516f0f48f918aee8ead457f before this repair. No integration,
push, Unity access, scientific-policy change, MAP or FRUIT work was performed.

## Unity reference-comparison repair — 2026-09-20

Owner-returned evidence for job 64619145 verifies the exact 5cd3e2839 build, all 1,267
runnable tests (59 focused RTC/CAL controls), and a successful 414-channel reference
replay in 595.35 s with 7.56 GB sampled peak RSS. The deployment stopped at the
cross-platform comparator; no eleven-network run has started. Preserve that
failed gate and reuse its completed verification at its actual source identity.

The comparator incorrectly required an exact `original_parent` string although
its final component hashes calculated x/r content already allowed to differ in
the cross-platform report. The raw/Tune identities, full scientific input request,
timing, initial VAL, detector population and spectral support match. All 4,099
published timing/validity/support file digests match. CAL/PTC receipt semantics
also agree after interpreting the declared numeric PTC tolerance fields: yaml-cpp
spelling `1e-05` was read as text locally and as numeric 1e-5 on Unity.

The bounded repair verifies each original-parent projection digest against its
ordered detector/sample-hash records, requires exact raw/Tune/network identities,
and reports derived content differences explicitly. Only the two declared numeric
PTC tolerance fields are parsed numerically; their values still must agree exactly.
No numerical tolerance, mask, support, scientific operation or runtime binary is
changed. Fifteen comparator tests and 24 combined comparison/campaign/staging tests
pass; Unity numerical magnitudes remain pending the corrected comparison.

A continuation must reverify the preserved job artifacts and executable, run the
corrected comparison, then execute the unchanged 1/2/4/8/12-worker campaign only if
its exact checks pass. No repeated compilation or reference replay is needed.
Temporary/cache directories must be explicitly under `work_toltec/wilson`.
The owner's Python/pip repair remains owner-managed; the held bootstrap changes
are not part of this continuation. Independent exact-SHA/packet review is required.


## Unity layout correction and extended parallelism — 2026-09-20

The owner supplied the local mirror `/Users/gwilson/work_toltec/local_data/2026-refactor`
and confirmed its Unity root `$HOME/c2025r/2026-refactor`. The revised test packet
is `citlali-successor-all-networks-20260920` beneath that root. The saved project
configuration binds the eleven raw filenames under
`projects/SCI_ALIGN_STAGE7_NGC4449_152390/data`; the local TEL digest matches.
Resident raw/TEL size and SHA256 checks run before submission and again before
building. Local absence of raw files is not evidence of Unity absence. There is
no NetCDF upload. Preserve the old sealed packet as historical evidence only.

The older mirrored APT differs from the accepted comparison bundle. The revised
packet carries the exact accepted auxiliary metadata (~28MB) plus the existing
derived local comparison (~4.6GB), without changing their scientific identities.
A local layout fixture using the accepted raw files reproduced all eleven
requests and the414-channel reference exactly apart from locations. Seventeen
staging/campaign/comparison checks pass, including missing/tampered resident
inputs, path escape,8/12-worker coverage and honest failure reporting. No new
scientific replay or Unity performance result is claimed.

Allocation is12 CPU/192GiB/8h, build concurrency4,600GiB free-space preflight;
internal numerical threads remain1. Eleven times the largest measured12.60GB
representative peak is138.6GB, with remaining headroom for shared/runtime state.
Five primary product sets and measured-headroom optional repeats are retained.
Requested12 workers starts at most11. The established owner-tested GCC13 Spack
checkout/dependencies remain under `$HOME/work_toltec`; all new builds/results
belong in the owner's named testing directory. Packet `PREPARATION.json` and
`INDEPENDENT_REVIEW.json` bind exact source and readiness after final review.
Canonical remains `e32c4584dec07617d6caa857d39bf13047b6c4b0`; remote spine was
verified at `310aa5134e8a8dc6e6ba8e2b00ae71b9489f8fb6`. Owner push and submission
remain the next actions; no Unity connection or push was performed.

The following records the initial correction before the owner supplied the mirror:

The owner corrected the deployment plan: raw NetCDF inputs already exist on
Unity and must be referenced there, not uploaded from the Mac. The previous
packet's raw-data transfer instructions are superseded. Preserve that sealed
packet as historical evidence; do not submit it as the revised experiment.
Unity testing/output, raw/Tune/TEL, APT/calibration/configuration and checkout/
Spack locations are requested from the owner. Do not guess those bindings.

The requested scheduling comparison is now1/2/4/8/12 cores, with one numerical
thread per network worker. Eleven supplied networks cap actual simultaneous
network workers at11; record requested and started counts separately. This is a
scheduling/deployment continuation on the same clean spine from pushed
`310aa5134e8a8dc6e6ba8e2b00ae71b9489f8fb6`, not a scientific-policy change.
The revised executable builds, its ordinary default-CLI checks pass, and all11
comparison/campaign unit tests pass. Extended full-data timings are pending Unity. Revised
resource sizing and the final owner packet depend on the confirmed Unity layout.

## Eleven-network Unity submission preparation — 2026-09-19

The ordinary successor route now passes full-population local RTC → CAL → PTC
readiness on networks0 and7. The owner-approved v2 completion rule keeps wholly
producer-invalid original x/r pairs unavailable without blocking useful detectors;
it does not rescue samples or relax filtering, donor, support or failure rules.
Exact runtime `ae4842e89068e9bf83fa4ec0e3846fc108440ae0` passes independent
three-axis review, all1,267 runnable CTests,52 focused boundary controls and
config preflight. One pre-existing lifecycle test remains disabled.

| Full local run | Requested | CAL/PTC-supported | PTC fits / failures | Wall | Sampled peak |
|---|---:|---:|---:|---:|---:|
| network0 / a1100 |630|498|124 /0|382.51s|12.44GB|
| network7 / a1400 |420|184|124 /0|252.95s|11.45GB|

All5,678 pre-existing network0 RTC binary products (4,320,067,532 bytes) are
bitwise unchanged from its preserved stopped run. Newly available CAL/PTC
products keep every requested identity and explicit unavailable causes. Missing
calibration/geometry and RTC support are not converted into passed measurements.
The existing414-channel network12 comparison and bounded mixed-cadence1/2/4
worker equivalence remain preserved, with their actual executable identities;
these are not relabeled full-array or final-runtime replays.

The same diagnostic now covers498/184 supported detectors on networks0/7.
Their2-second matched comparisons have770/831 windows; the separately learned
11Hz pattern remaining after ALS10 is approximately0.014–0.018% /0.00040–0.00041%
of its matched input projection and below the conditional phase-control maxima.
Network12 retains approximately12–14% in its earlier363-detector reference.
These are pattern-specific evidence, not isolated-line removal efficiencies.
Keep network patterns separate; the full eleven-network result must precede a
new cleaning choice. Diagnostic common-support losses are not production loss.

The final reporting/verification continuation checks CAL/PTC receipt identities,
VAL generations, physical intervals and detector mappings as well as arrays;
cross-platform floating differences remain explicitly reported for review with
no new tolerance. Array summaries preserve supplied/requested/assessed counts,
optional-repeat costs and separate PTC preparation/fitting/application/publication.

Existing spine: `codex/timestream-successor-multinetwork-001` in
`/private/tmp/citlali-timestream-successor-cal-001`. Verified canonical remains
`e32c4584dec07617d6caa857d39bf13047b6c4b0`; remote spine was `0ef1c6e...`.
No push, canonical integration or Unity access was performed. Local builds are
supplemental AppleClang/Homebrew evidence, not the Unity Spack qualification.

Durable submission checkpoint:
`/Users/gwilson/work_toltec/local_data/citlali-validation/development-runs/successor-full-network-ready-ae4842e-20260919`.
Its `RESTART.md`, final review, local checks and `unity-packet/PREPARATION.json`
bind the final reporting revision and readiness verdict; the earlier
`successor-full-network-checkpoint-98380090e-20260919` remains immutable.
The owner packet builds its exact source then requests all5,518 supplied channels
on11 networks, with6/10 explicitly absent, at1/2/4 workers/internal threads1.
Allocation is4 CPU/96GiB/8h, with400GiB free-space preflight and conditional
measured-headroom repeats. Review and manifest sealing must pass before the
packet's submission guard is enabled. See the existing
[performance handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_PERFORMANCE_001_2026-09-18.md)
for evidence scope and exact provenance. Next: owner push/submission, then assess
the broad-population result. No new treatment, MAP, FRUIT or production claim.


## Bounded PTC frequency/time learning diagnostic — 2026-09-19

The owner-authorized SPOD module probe consumes preserved CAL inputs from the
reviewed short-array closure `0ef1c6e626630962a41ebab0cdd3b5833ee6b039`.
The full network12 population (363 usable of 414 requested) and existing
small network0/7 cohorts pass the same diagnostic path without RTC/CAL reruns.
Complex spectral correlations support a broadly shared ~11-Hz pattern;
several larger peaks instead concentrate power in individual detectors.
Local low-frequency evolution is not established beyond sampling uncertainty.

Retain the current observed-entry ALS10 baseline. A bounded rank5 comparison
leaves more contamination with little computing benefit, while the conditional
source probe shows the expected response tradeoff. The recommended separate
next experiment is longer learning of the specific ~11-Hz pattern with held-out
data and both frozen/relearned source injections. No cleaner/default, membership,
filter or scientific policy changes. See the [scientific report and exact
limitations](TIMESTREAM_SUCCESSOR_PTC_SPOD_001_2026-09-19.md).

This occupies only the module-probe slot; the shared-preparation/multi-network
spine remains intact and pending. Other networks need the already planned
connected CAL ingress before they can enter this diagnostic. Production and
MAP/FRUIT remain outside scope. Independent fresh-context review of exact
implementation `d4f13c13c1915665abf786cc074597e6360a969d` passes all three
axes with recorded scientific limitations and no required repairs. The reviewer
reproduced all six spectral profiles and their stored complex patterns exactly,
reproduced 99 successor tests, and verified the immutable evidence and inputs.
The [report](TIMESTREAM_SUCCESSOR_PTC_SPOD_001_2026-09-19.md#exact-source-review-and-closure-record)
binds the full review and evidence digests. The probe is complete and retained
for owner disposition; it no longer consumes an active implementation slot.
Live canonical remains `e32c4584dec07617d6caa857d39bf13047b6c4b0`;
the prerequisite multi-network branch is now verified pushed at `0ef1c6e626630962a41ebab0cdd3b5833ee6b039`.
The SPOD branch has not been pushed or integrated.


## Short-array low-pass prerequisite — 2026-09-19

The owner selected development of the a1100/a1400 low-pass plans before the
all-network replay. Exact implementation `530743ec54670647a88c36452c80898e241e4575`
on the one spine `codex/timestream-successor-multinetwork-001` adds explicit
67- and 33-tap finite profiles. At the retained 235 arcsec/s design ceiling,
the 51.68/40.66-Hz optical bands require native factor1 output. The accepted
307-tap a2000/factor2 coefficients are unchanged. Runtime selection checks the
exact coefficient, APT array and cadence binding; there is no automatic factor
or notch selection. See the [profile record](../validation/rtc_development_lowpass_2026-09-19/README.md).

Ordinary development invocations on twelve fixed detector identities each from
networks0 and7 of observation152390 complete RTC → CAL with the new plans.
Original x/r is unchanged, and every emitted paired value agrees with direct
convolution. Existing unavailable detector dispositions remain explicit. The
full 414-detector network12 invocation completes through PTC; all 5,968 binary
products remain bit-for-bit identical to the accepted residency replay.
Independent source review, 119 focused RTC tests, 1,264 runnable broad tests,
and the numerical/configuration/Python/source-graph gates pass. These are
local AppleClang/Homebrew checks, not a new Unity or production qualification.

The pushed prerequisite is `868c911f6ed4e1d66eb4b945af5987a6654ae721`; live
canonical remains `e32c4584dec07617d6caa857d39bf13047b6c4b0`. No canonical
movement or push is implied. The approved continuation remains shared
observation preparation, complete per-network ingress, and an eleven-network
1/2/4-worker comparison. This prerequisite does not claim those runs are done.
Default development continues through PTC/VAL where requested; MAP and FRUIT
remain outside this task. Details and retained limitations are in the
[existing handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_PERFORMANCE_001_2026-09-18.md).

## Observation residency and preparation reuse — 2026-09-19

The authorized reset continuation is implemented on the single spine
`codex/timestream-successor-observation-residency-001`, from reviewed receipt
`4ef390456fc7c64c616a1f4507f36b2987e01f5e` above live canonical
`e32c4584dec07617d6caa857d39bf13047b6c4b0`. Exact implementation
`ba173150fc8bba3d20b0c307ab19e23fe3700e95` removes measured repeated
full-observation boundary reconstruction and adds preparation/CPU diagnostics.
The same full-network run falls from 306.62 to 237.42 seconds, chiefly ingress
127.08 to 63.44 seconds. All 5,968 binary products and the scientific contents
of all 16 YAML products are unchanged. Memory remains approximately 7.3 GB;
this is one local comparison with recorded baseline profiling/overlap limitations.

Full-observation native residency is currently per network; numerical scope
remains physical finite filter support and independent PTC processing intervals.
PTC's configured rank 10 is not an established optimum. Three existing saved-CAL
PTC replays match exactly and take 0.24–0.59 seconds without repeating RTC/CAL.
The twelve-detector development fixture takes 48.74 seconds, retaining its
known five unavailable fits and explicit partial-result exit 2. Independent
implementation review passes all three axes; 51 focused and 1,262 runnable broad
tests pass with configuration/Python/source-graph gates. See the updated
[existing handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_PERFORMANCE_001_2026-09-18.md)
for accounting, evidence and exact limitations.

The next responsibility is one observation request sharing preparation across
the eleven available networks, with connected paired ingress and explicit
per-array filter/factor bindings. The present application binds network12 to
a2000/factor2; those settings cannot simply be copied to the other arrays.
Consequently no all-network or 1/2/4-worker result is claimed yet. Canonical
promotion/push remain owner-controlled; the default development route still
executes RTC → CAL → PTC → VAL and stops before MAP. FRUIT remains deferred.

## RTC performance Unity build/regression PASS — 2026-09-19

The owner supplied the inspection of Slurm job **64573248** at
`2026-09-19T13:44:23+00:00`. The gate completed on September 18 at
`18:55:35.128125+00:00` with PASS / exit 0, testing exact source
`4bb7091443b8fa71b165bd14219af451973b6b9e`, tree
`c2f31ae4f51543476334eb61d6fea24fd44231c5`. GNU 13.3.0 / Spack / C++23
Release passed all 1,261 runnable tests and the 43 focused controls; the one
previously disabled MapFitterLifecycle test remains disabled. Source binding,
source-graph parity and the successor-default CLI check passed. The supplied
inspection reports all evidence checksums OK and empty Slurm stderr.

This closes the outstanding representative build/regression check for that
exact source. It does not measure all-network data processing or replace the
separately recorded local performance comparison. See the
[existing handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_PERFORMANCE_001_2026-09-18.md)
for the evidence path, digests and resource accounting. The scheduled
residency/scope/all-network increment remains separate; no implementation or
scientific policy changes are made by this receipt.

## RTC-wide performance and storage repair — 2026-09-18

The owner authorized the bounded
[performance repair](TIMESTREAM_SUCCESSOR_RTC_PERFORMANCE_001_2026-09-18.md)
from live canonical `fe448860741c543b731faaa76c0eea5194e7599f`, on the one
spine branch `codex/timestream-successor-rtc-performance-001`. The completed
RTC/CAL/PTC route and all scientific policies remain the baseline. Work covers
measured repeated identity/event queries, shared timing/pointing calculations,
allocation lifetimes, and streamed evidence publication.

The exact implementation `f34f9d9d896132b4ba6bb9d30380b9d34e94d867`
passes independent review, 43 focused tests and all 1,261 runnable CTests.
The identical full-network run completes through PTC/VAL in 311.27 seconds
versus 631.43 seconds at the preserved baseline. CAL's pre-publication subtotal
falls from 57.56 to 1.33 seconds; comparable polled peak RSS falls from 13.84
to 7.29 GB (candidate internal high-water 7.31 GB). All 5,968 binary products
are identical; all 12 existing YAML documents retain their scientific contents,
with explicitly verified changed runtime/provenance fields. The same 363
detectors and 27,157,906 eligible samples remain. See the
[completion and storage handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_PERFORMANCE_001_2026-09-18.md).
This is one local AppleClang measurement, not new Unity or scientific
qualification. On owner approval, local canonical was fast-forwarded from
`fe448860741c543b731faaa76c0eea5194e7599f` to reviewed, pushed performance
closure `4bb7091443b8fa71b165bd14219af451973b6b9e`; the canonical remote push
remains owner-run. The default executes RTC → CAL → PTC → VAL and stops before
MAP. Fifteen absent-worktree registrations were removed with exact refs retained;
23 other stale registrations still have directories and were left untouched.

The next owner-requested task is an **all-TolTEC-network Unity observation**.
Current ingress explicitly supports only 152390/0/2 network12, so this requires
a bounded multi-network input/binding extension before it can be claimed as a
test of the connected route. Do not substitute the 414-detector network12 run
or a build gate for that request. A current-source Unity GCC13 build/regression
packet is ready at `/private/tmp/citlali-rtc-performance-unity-4bb709144`:
4 CPUs, 32 GB, two hours; 1,261 runnable tests and 43 focused controls. It is
owner-run; its subsequent PASS is recorded above. No observation replay is
included in that packet.

## Scoped RTC/PTC completion — 2026-09-18

The owner directed completion with good detectors while preserving the 51
fully excluded detectors and all existing scientific controls. The
[partial-completion binding](SCI_RTC_PTC_PARTIAL_COMPLETION_OWNER_BINDING_2026-09-18.md)
authorizes scoped RTC completion and explicit zero-support PTC admission before
fitting. The one branch is `codex/timestream-successor-partial-completion-001`,
based on pushed canonical `cb5361f7425ba7d211e284ee57a9a3a67cf393b5`.

The ordinary full-network invocation now completes RTC → CAL → PTC → VAL
with exit 0: 363 detectors provide output, all 124 fits converge, and all
27,157,906 eligible samples remain. All 414 output identities and the same
51 unavailable detectors are preserved. All 3,734 prior RTC binary files match
exactly. Pipeline execution 96247c943 and reviewed source 4690f9747 differ only
in the repaired comparison-tool reader. Both methods pass all 124 matched
replays. All 1,258 runnable CTests, configuration/Python gates and independent
exact-SHA review pass. The full run took 618.69 seconds; PTC took 32.96 seconds,
including 3.62 seconds of fitting. See the
[completion handoff](../handoff/TIMESTREAM_SUCCESSOR_PARTIAL_COMPLETION_001_2026-09-18.md)
for membership, timing, rank probes and exact bindings. The prior failed run
remains preserved. No threshold, scientific qualification, MAP/FRUIT or Unity
status changed. The default remains active through PTC/VAL.

## Connected observed-entry PTC development — 2026-09-18

The owner resolved the missing-data choice in the
[observed-entry realization](SCI_PTC_OBSERVED_ENTRY_OWNER_BINDING_2026-09-18.md).
The one active spine is `codex/timestream-successor-ptc-001`, based on pushed
canonical `35b05ba91c761646dd08340906c7e2e05e8d2587`, with exact CAL-input
prerequisite `52288eb835d5dee674dc6e059b269b0bad7c36c8`. The frozen old-route
comparison and accepted RTC/CAL remain unchanged.

The candidate ordinary development route now runs RTC → CAL → PTC → VAL.
PTC Learn fits observed-entry fixed-rank least squares by alternating least
squares, using a recorded pairwise-covariance initializer. Consider freezes
the exact CAL/VAL source, segment, group, means, masks, metric and configured
rank. Apply uses the frozen full-rank time-local masked operator. An explicit
`ptc.method: pairwise-covariance` uses the same input and Apply. Rank comes
from the bound effective request, or an explicit positive `ptc.rank`.
Direct replacements cannot influence fitting or retained output. Admitted
original neighbors remain eligible; no complete-case restriction is added.

The connected scope is existing 152390/0/2 network12 ingress and explicit
network grouping within one array. Processing-scan supports and physical
native runs delimit fits. Missing or unsupported fits remain unavailable,
with no method substitution, detector removal or rank reduction. CAL
classification, uncertainty, timing and RTC/AST/ALIGN lineage remain retained.
The exact PTC-local response operator is supported; absent upstream complete
response is not invented. MAP and FRUIT remain outside the route.

Focused tests cover SVD agreement, masked learning, excluded nonfinite donor
storage, full-rank and nonconvergence failure, exact CAL/VAL and local response.
Evidence and preserved CAL inputs for the real and controlled cost probes are
under `/private/tmp/citlali-successor-ptc-001-20260918`. Current development
verification is AppleClang/Homebrew; the earlier Unity PASS remains evidence
only for its exact earlier RTC revision. Review and regression gates precede
canonical promotion; the owner performs pushes. There is no production
scientific-qualification claim or change to the frozen comparison baseline.

The exact implementation `6ee33211bfd449954a2fab0330160215275f9683` passed
independent review and 1253 runnable CTests. The ordinary twelve-detector run
retains 833,599 of 882,766 eligible entries with 5 explicitly failed fits; all 152
upstream numerical/support files are unchanged. The414-detector RTC attempt
stops before CAL/PTC because 102 required coordinate outcomes lack qualifying
spectral support. Synthetic400-detector costs remain provisional. See the
[compact completion/cost handoff](../handoff/TIMESTREAM_SUCCESSOR_PTC_001_2026-09-18.md).
No upstream guard or cohort was changed to manufacture network qualification.

The next pipeline responsibility is the typed MAP-facing consumption of PTC
values, retained CAL classification, support and response limitations under
MAP's own named-use contract. Rank optimization and complete-chain response
qualification remain separate decisions; this increment prices ranks rather
than selecting a new astronomical objective.

## CAL single-opacity owner correction — 2026-09-18

The owner confirmed the telescope file has one tau225 reading and explicitly
corrected the contract: one observation-associated reading is constant over
the observation; multiple readings retain interpolation. The
[versioned owner amendment](SCI_CAL_SINGLE_OPACITY_OWNER_CORRECTION_2026-09-18.md)
supersedes the earlier singleton/header prohibition. Frozen earlier authority
and evidence remain intact. No new freshness threshold or multi-record endpoint
hold is introduced.

The pushed/live canonical base is `d07dab475e145b005376e4ebd061a53d215e4972`.
The bounded continuation is `codex/timestream-successor-cal-single-opacity-001`,
reusing the clean completed CAL worktree. CAL Learn preserves the one source
reading and exact original observation bounds; Consider freezes constant-opacity,
varying-elevation multipliers; Apply uses actual RTC output and publishes VAL
facts. Missing/invalid inputs remain explicit. The ordinary 152390 run now
uses the supplied tau225=0.018; real-data calibration is no longer blocked solely
by absence of an opacity time series. Within-observation variability and WVR
uncertainty remain unmeasured.

Focused tests, the same ordinary twelve-detector run and unchanged RTC byte
comparison, broader local gates, exact-source review and canonical promotion
are bound in `/private/tmp/citlali-successor-cal-single-opacity-001-20260918`.
The historical all-unavailable result below remains valid for its earlier
policy/source. This correction is not a new Unity or full four-mode qualification.
PTC DC/common-mode processing remains the next connected implementation owner;
MAP and FRUIT remain deferred. The owner performs all pushes.

## Connected CAL development increment — 2026-09-17

Owner continuation: “pushed. Let's move on to CAL.” Live canonical was verified
at `e633dd3e529897defa8d38d6f189f27289401492`; the owned continuation is
`codex/timestream-successor-cal-001`. The preceding RTC/default work and frozen
old-route baseline are preserved.

The ordinary default now continues from the actual RTC terminal through the
bounded, previously permitted AST V2 detector-coordinate adapter and CAL.
Runtime Learn binds exact RTC/VAL, selected child APT rows, AST output-grid
pointing, WVR support and the frozen atmosphere authority. Consider freezes
sample admission and the once-only `flxscale * C` multiplier. Apply consumes
conditioned x and retains the immutable RTC pair, exclusions, replacement and
support history. CAL-owned facts enter a new VAL generation. No r calibration,
additive baseline operation, implicit weighting or response qualification is
introduced. Engineering Learn/Consider/Apply remains the development workflow;
it does not substitute for these executable runtime boundaries.

The real 152390 telescope artifact lacks a time-series WVR input: its scalar
`Header.Radiometer.Tau` is not eligible under the approved WP7 no-fallback rule.
The default executes CAL and reports `no-calibrated-output` with explicit
per-slot causes and exit 2, preserving the RTC result. Supported controlled
fixtures exercise the actual calibrated-signal path. The next required input
work is to bind the genuine same-observation WVR record times and source
validity, then run that same connected path on supported real samples. PTC is
the next unimplemented processing responsibility (DC/common-mode removal),
but is not activated here. FRUIT remains deferred.

Scientific authority is SCI-CAL scientificr0.5/engineeringr0.4, WP3-D002--D008
and the approved WP7 2026-08-25 addendum. Exact existing atmosphere/passband
bytes are checked at configuration and retained in the operator. No new
scientific choice is made. Evidence and exact-source independent review are
bound in `/private/tmp/citlali-successor-cal-001-20260917`; this increment has
its own local gates and does not inherit the earlier Unity result.

## Successor is the development default — owner direction 2026-09-17

The owner identifies this as a development-only codebase with one user and
explicitly authorizes canonical integration plus default activation of the
implemented successor. This supersedes earlier requirements to keep the old
processing route as the default or to wait for production qualification before
running development code. Scientific contracts, explicit treatment selection,
and truthful unsupported-case failures remain binding. The operating model is:
run the new code, compare with frozen old code, fix material differences, and
extend the same connected route.

Before canonical movement, old canonical
`0f52e1a421416eadaf7d8d99d64f537132395c0c` was preserved as
`codex/baseline-before-successor-default-2026-09-17`, with a complete Git bundle,
built comparison CLI, exact copied dependency sources, compiler/link inventory
and existing Spack provenance. The durable owner-local copy is under
`~/work_toltec/local_data/citlali-validation/development-baselines/pre-successor-default-20260917`;
[the baseline record](../validation/timestream_successor_development_baseline.json)
binds its exact identities. This is a frozen comparison, not another maintained
route. The unrelated scientific-authoring checkout and historical worktrees
remain untouched.

Ordinary `citlali development.yaml` now dispatches directly to the successor.
`--dump_config` describes that request; no feature switch or alternate executable
is needed. Existing RTC Learn, Consider, frozen-plan Apply, matched-support
outcome comparison/reassessment, and RTC output/VAL completion execute through
one shared application implementation. Each Apply starts from the admitted
original pair. A single selected donor-continuity plan executes; comparison
arms remain confined to the optional comparison tool. Filter coefficients,
thresholds, motion rules, source treatment, paired validity and reconstruction
semantics are unchanged. CAL receives the existing immutable `CalRtcSource`
binding, but **calibration is not executed yet**.

Current input coverage is the existing exact-bound native-pair request for
152390/0/2 network12 and its reviewed twelve detectors. General legacy
`data_items` conversion and other unimplemented cases fail with a specific
limitation, without invoking the old reduction. The output is an explicitly
requested RTC-only terminal, not a completed science reduction. The next
connected increment is the approved AST detector-coordinate binding and the
contracted CAL operator consuming this actual RTC output. Missing final
scientific qualification does not keep this development route inactive.

Unity job `64548643` remains evidence for exact source `165684816...` only.
Changed CLI/build/routing verification is separately bound under
`/private/tmp/citlali-successor-development-default-20260917`, including the
ordinary real-data invocation, numerical/support parity, focused failure cases,
local regression gates and independent exact-SHA review. The continuing
[RTC handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_TREATMENT_OUTCOME_001_2026-09-17.md)
records final evidence and the recovered CAL requirements. All pushes remain
owner-run. No scientific-production release, PTC/MAP or FRUIT work is implied.

## RTC output Unity gate passed — 2026-09-17

Owner-run Unity job `64548643` completed `0:0` on exact source
`165684816cad61705540049975665baeb23661c2`, tree
`1661cef0fc9649dfb0427e03706682662dd449f6`. The GNU 13.3.0 / C++23 Spack
build passes all 1,217 runnable tests (1,218 registered; the established
MapFitterLifecycle disable is unchanged) and 24 focused scan/grid/terminal/VAL
controls. CLI source binding, source-graph parity, strict floating-point and
no-PCH compilation checks, caller/safety build, explicit ordinary-science
request rejection, and source/dependency/environment preservation gates pass.
Elapsed time is 17m39s with four CPUs / 32 GB; batch MaxRSS is 19,348,564 KiB
and Slurm stderr is empty.

The owner supplied the inspection at `2026-09-17T20:56:42+00:00`, with all
archive member checksums reported OK. Exact script digests match the reviewed
local packet; the full Unity archive has not been downloaded. This closes the
pending build/test gate below and verifies both bounded repairs. Failed jobs
`64545779` and `64547738` and their packets remain historical evidence.
Independent exact-source review passed with no actionable findings; the
documentation-only receipt is separately reviewed at its exact commit.

Live GitHub topic matches the tested source; canonical remains
`0f52e1a421416eadaf7d8d99d64f537132395c0c`. This record changes no executable
content and requires no new compilation. It closes the requested RTC-only
output build verification, not ordinary CAL/science admission, managed
deployment, historical V2-lock reproduction or production activation. Further
integration or implementation remains a separate owner disposition. Full
receipt, limitations and archive hashes are in the continuing
[RTC handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_TREATMENT_OUTCOME_001_2026-09-17.md)
and `/private/tmp/citlali-rtc-output-unity-closure-20260917`.

## RTC output test portability repair — 2026-09-17

Owner-run Unity job `64547738` confirms the preceding Spack linkage repair:
the offline RTC caller links, the CLI reports exact `8bcaa7edc`, GNU 13.3.0 and
C++23, and the source/float-option prechecks pass. The gate then stops while
compiling the RTC test translation unit, before CTest runs. Two processing-scan
fixtures used `Eigen::MatrixXI`, a Tula shorthand imported implicitly by the
local precompiled header. Compiling the complete unchanged test file locally
without that header reproduces both missing-type errors and their cascades.

The bounded repair replaces those two declarations with the identical explicit
`Eigen::Matrix<Eigen::Index,Eigen::Dynamic,Eigen::Dynamic>` type used by the
production interface. It also disables precompiled headers for this test file
in the shared test CMake, so both build entry points exercise its declared
include dependencies. No production code, test input/assertion, scientific
policy, Spack library fix or dependency realization changes.

The full test-file compile without PCH now passes, and the rebuilt RTC test
executable passes 24 focused processing-scan/grid/terminal/VAL controls. Required
config preflight and 280 build-tool/baseline tests plus 137 subtests pass locally.
Exact repair identity, broader local CTest, independent review and the new
owner-run Unity packet are recorded in the continuing
[RTC handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_TREATMENT_OUTCOME_001_2026-09-17.md)
and `/private/tmp/citlali-rtc-output-test-portability-2026-09-17`.
Unity compilation/test completion is still pending; prior failed source and
packets remain preserved. No activation, integration, cleanup or scientific
change follows from this portability repair.


## RTC output Unity build repair — 2026-09-17

Owner-run Unity job `64545779` tested the pushed RTC checkpoint
`58a539af2b3bb8e52c582bfc43e6711ab247538b` and failed while linking the
offline RTC caller, before version binding or CTest. The caller compiled, but
the Spack library source list omitted the existing
`timestream_rtc_common_mode.cpp`. The ordinary local build included it. The
existing source-graph parity test reproduces this exact omission; it was
missing from the preceding gate selection and the build-packet review did
not catch it. Prior local results and contract reviews remain their scoped
evidence, not a passing Unity result.

This bounded repair adds that unchanged source to the Spack library with its
existing strict floating-point settings and declares the existing RTC caller
as a non-default Spack target. The temporary external target hook is retired
from the replacement gate. No C++ implementation, header, scientific policy,
filter, source/VAL binding, package realization or production route changes.
The shared build-graph test's expected source count advances from 14 to 15.
All 73 build-tool tests, required config preflight and 207 baseline tests plus
137 subtests pass locally. Full compilation and the 1,217-runnable-test Unity
check remain pending at the repaired exact source; the Unity GCC13 linker
gate has not been reproduced on this Mac.

The owner-requested build check continues on the same RTC branch, with the
failed source/packet/archive preserved. A new packet adds the source-graph
precheck and compiled-source/float-option binding, and reports failure details
directly. It requests the same four CPUs / 32 GB / two hours. Exact repair SHA,
independent review, and packet identities are in the continuing
[RTC handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_TREATMENT_OUTCOME_001_2026-09-17.md)
and `/private/tmp/citlali-rtc-output-spack-repair-2026-09-17`.


## RTC-only output completion and boresight clarification — 2026-09-17

The owner permitted the bounded V2 geometry/pointing binding for the twelve-
detector 152390 fixture, then asked why telescope boresight positions were not
enough. Independent prerequisite review found that the preceding checkpoint
had over-required detector geometry for **RTC-only** terminal completion. The
approved D004 terminal addendum §4, horizontal IS009–012, RTC EQ022/REQ048–053,
and AST REQ057–060/074 distinguish RTC-owned logical content from requested
ordinary science coordinates. This corrects an implementation interpretation;
no contract is reopened. Existing accepted AST boresight-motion facts suffice
for the selected filter operation. Detector geometry remains AST-owned and is
required when that coordinate role or ordinary science handoff is requested.
The owner's fixture permission remains available for that later binding.

The continuation on the same clean RTC spine branch adds logical finalization
and atomic RTC-only publication, an immutable complete RTC producer-fact block
attached to a new VAL generation, and a CAL-facing conditioned-x source object.
The block references the exact output grid, retaining every scheduled slot and
separate coordinate availability, direct exclusions, replacement influence,
speed restrictions and support causes without allocating a finding per cell.
Final decisions, full plans, original x/r, ALIGN/AST motion and donor support
remain referenced. Complete numerical response/covariance are truthfully
unavailable; partial filter coefficients are not claimed as the full response.

The request is explicitly RTC-only before execution. Detector direction/tangent
and CAL science admission are not requested; source-content completeness does
not imply CAL admission, eligibility, calibration or production qualification.
Missing **required** pointing still halts a requested science handoff, and
there is no fallback from that failure to a successful RTC-only request.
The offline twelve-detector caller publishes only after its final exact
reassessment decision. Required file failures propagate to the CLI.

Runtime `8d738132f5ee2e3036f73aaa5eb8b58a4116d00f` passes 12 grid/terminal
controls, 10 VAL regressions, all 1,217 runnable CTests, required config
preflight and 207 baseline tests plus 137 subtests. Independent exact-SHA
review passes with recorded scope/environment limitations and no actionable
findings. The exact twelve-detector replay completes both RTC-only terminals
and preserves all 230 numerical/support artifacts byte-for-byte. Each VAL
fact block is 16 bytes, retaining the existing grid; finalization/publication/
CAL-source binding costs 0.155 seconds per arm. These are supplemental local
AppleClang/Homebrew results, not Unity/Spack or ordinary-science qualification.
Detailed verification and review are recorded in the continuing
[RTC handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_TREATMENT_OUTCOME_001_2026-09-17.md).
No filters, scientific thresholds, donor policy, timing, production route,
CAL/PTC/MAP numerics, FRUIT, canonical integration, push or cleanup are changed.

## Scientific goals and RTC stopping judgment — 2026-09-17

The owner's September 17 goals are recorded in
[Scientific goals](SCIENTIFIC_GOALS.md): timely useful PI delivery, aspirational
SCIENCE calibration/PSF and BEAM PSF performance, tentative BEAM amplitude
precision, empirical OOF modeling reference, and recovered POINT scope with
unrecovered numerical accuracy/stopping targets explicitly marked. These are
development guidance, not new scientific requirements or runtime thresholds.

For the reviewed compact-source case, retain the selected 1 Hz / 3 s notch and
stop further optimization. The 2.304% to 0.052% controlled added amplitude-error
reduction, 0.059% to 0.095% waveform RMS change and 1.155-point support cost are
good enough to proceed in that bounded domain. They do not measure final PSF,
total calibration error or sensitivity. The one-crossing limitation remains.
This supersedes the earlier recommendation to make a new numerical error
budget the next development task; existing contracts and integrity rules hold.

The single recommended next increment is the S2 connection from assembled
nonidentity RTC treatment to the existing RTC-only completion/publication
boundary, using an explicitly selected frozen plan and preserving paired data,
output timing, exclusions, support and failure semantics. Learn/Consider/Apply
already exist; this fills the terminal connection beyond the experiment
caller, not another scientific selector or framework. Focused boundary checks
and one existing representative compact-science fixture should demonstrate
the connection. Full POINT/OOF/BEAM, fast-source and extended-source
qualification do not gate that bounded step. No implementation, experiment
rerun, new policy, production activation, downstream connection or push occurs
in this documentation increment.

## RTC purpose-aware treatment consequences — 2026-09-17

The owner authorizes a bounded diagnostic comparison on the same twelve-detector
152390/network12 fixture: existing lowpass-only versus the selected1Hz/3s finite
notch plus that lowpass, with existing support, validity, donor/event, motion
and F2 scheduling fixed. No coefficients or acceptance thresholds are selected.
RTC Learn now measures source projection/centroid/waveform consequences at actual
scheduled final outputs, with exact frozen Apply, original/VAL, source/geometry,
purpose, estimator rows and overlay bindings. Reassessment and the existing
decision retain measured versus unavailable requirements alongside the explicit
missing purpose-specific acceptance requirement. No qualification is inferred.

Six source-transfer cases and24 controlled line-phase cases are preregistered:
existing slow/fast compact crossings at faint/bright scales, two apparent
extended Gaussian sizes; controlled source+fixed-noise with/without the existing
studied11Hz line at measured-fixture levels, shared/independent phases. These
are diagnostic surrogates, not POINT/OOF/BEAM or broad SCIENCE qualification.
OOF model/evaluator, full pointing fit, beam wings and calibrated normalization
remain unavailable. Exact runtime `1b5feb3e74689d4bcbf02373ece86b47f529954e`
passes six new consequence controls (41 focused total), 1,205 runnable CTests,
207 baseline Python tests, 89 RTC Python tests plus eight subtests, four focused
Python controls and required config preflight. The existing disabled test is
unchanged. The local AppleClang/Homebrew result is supplemental, not Unity/Spack
qualification. Exact replay preserves all 382 prior numerical/support/outcome
artifacts and existing receipt semantics; both diagnostic arms agree.

Only channel269 supplies complete source-estimator crossings in this fixed
design. At its quiet faint compact crossing, maximum additional line projection
error over the eight controlled phase/population cases falls from 2.304034% to
0.052025%; source-only projection error is +0.003115% versus +0.002999%.
The selected notch retains 851,646/909,228 scheduled paired positions, versus
862,148 for lowpass alone: 1.155 percentage points of extra loss. Fast compact
and larger extended source measurements remain unavailable under existing
support. The noise calculation is conditional on the fixed white-noise probe;
no population sensitivity or purpose qualification is inferred. The proposed
acceptance form is additional source-estimator error plus separate transfer and
support limits, with numerical limits unselected.

Report, exact source/gates, replay, independent review and closure are bound at
`/private/tmp/citlali-rtc-purpose-consequence-2026-09-17`. The reviewer found an
odd-native-origin diagnostic scheduling defect; it was repaired and covered by
an executable control before the final replay. No existing filter/support
policy changed. This completes scoped consequence evidence through RTC Learn
and reassessment; purpose-specific acceptance authority remains to be selected.
Production, common-mode science, CAL/PTC/FRUIT/MAP, push, merge and cleanup remain
outside. This is the next continuation of the existing RTC outcome handoff.

## RTC explicit reassessment execution — 2026-09-17

The owner authorizes the next bounded runtime connection: matched-support
outcomes now feed an explicit retain/revise/unavailable decision, and
`RtcPipelineResult::advance` acts on it. Retain requires a positive, exact-bound
authority/purpose/rationale for a provisional development candidate. It is
separate from scientific qualification, which remains unresolved because no
residual-line acceptance policy is selected. Missing authority/outcomes or a
request for unavailable qualification preserve the inspection candidate and
report the affected scope; they do not authorize rejection or downstream use.

A prescribed complete finite-filter alternative may execute once from original
x/r under explicit selection authority. Existing event/donor/support/motion/
sampling controls cannot change in this increment. No-op, repeated-plan and
second-revision requests terminate unresolved. The computational bound is not
convergence. The twelve-detector real replay explicitly selects retain and uses
the unchanged filters. Common-mode science remains separate.

Exact runtime `ed59ba0697312241341e2adcdb23136841e3be3f` passes ten new
executable decision tests (35 focused total), 1,199 runnable CTests, 207 baseline
Python tests, 82 RTC Python tests and required config preflight. The existing
MapFitterLifecycle test remains disabled. The exact-source twelve-detector replay
retains both complete plans with 24/24 available outcomes per arm and preserves
all 370 prior science/support/injection files plus 12 outcome artifacts, byte
for byte. Decision costs about 8 microseconds per arm; the retention action is
under 1 microsecond in this run. Controlled revision equals a standalone Apply
of the prescribed plan to original x/r bit for bit; the intentionally cumulative
comparison differs by 0.138351 fixture units.

Independent fresh-context exact-SHA review passes scientific/behavioral,
architecture/ownership and repository/evidence axes with no actionable findings
and recorded environment/qualification limits.
Evidence is bound at `/private/tmp/citlali-rtc-reassessment-decision-2026-09-17`.
Local AppleClang/Homebrew validation is supplemental, not Unity/Spack
qualification. The next unresolved scientific decision is a purpose-specific
residual-contamination acceptance requirement; this increment neither selects
that requirement nor qualifies real treatment or automatic stopping.
The [existing RTC handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_TREATMENT_OUTCOME_001_2026-09-17.md)
records this continuation and exact owner-directive digest. No merge, push,
reconciliation, cleanup, CAL/PTC/FRUIT/map integration or production activation.

## RTC matched-support treatment outcomes — 2026-09-17

The owner accepts the bounded common-mode diagnostic and census as complete
for their present RTC purpose. The separate
[detector-response investigation handoff](../handoff/DETECTOR_RESPONSE_INVESTIGATION_2026-09-17.md)
retains verified identities and evidence, and records tune dependence as an
untested hypothesis. That investigation is not an RTC prerequisite; no health
rejection, calibration, or weighting policy is introduced.

Runtime Learn now reuses the accepted D2 estimator to measure original and
conditioned native spectra on identical intersected support and windows.
Consider binds the outcome to the exact prior Apply, original transient evidence,
stage, attempt and VAL. Full admitted-run nonfinite checks, source and donor
history, coordinate-local availability and physical gaps remain explicit.
Stored PSD powers and optional ratios are descriptive; they are neither a
noise estimate nor retrospective event classification or a stopping rule.
Initial spectra, complete plans, filtering/support/validity and fresh-original
execution remain unchanged. Exact runtime candidate
`cae0ebdc0de91e1d952593e2a32526e7a74a0602` passes nine focused tests,
1,189 runnable CTests, 207 baseline Python, 82 RTC Python and required config
preflight. Independent exact-SHA review passes all three axes with recorded
local-environment limits and no actionable findings. The twelve-detector replay
preserves all 370 earlier science/support/injection files and both frozen plans.
Notched x retains 1.634–2.893% of the original stored power in the existing
11 Hz feature band on matched support; this is descriptive, not a noise gain
or acceptance threshold. Added comparison costs about 1.3 s per full arm.

Evidence: `/private/tmp/citlali-rtc-treatment-outcome-2026-09-17` and
[completion handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_TREATMENT_OUTCOME_001_2026-09-17.md).
AppleClang/Homebrew evidence is supplemental, not Unity/Spack qualification.
The shorter adaptive spectral-review support does not change output retention.
This completes the numerical outcome-evidence connection within S2. The next RTC responsibility is an explicit complete-plan
accept/revise/unavailable decision consuming these outcomes and original
evidence, followed by replay from the original pair. Automatic stopping and
scientific admission thresholds remain unselected; this does not complete all
S2 or authorize CAL/PTC, FRUIT, production, integration, push or cleanup.

## RTC common-mode repeatability census — 2026-09-16

The owner-approved bounded census is complete for NGC4449 SCIENCE observations
152390/152392, network 0/a1100, with all 630 targets retained in each. Only one
suitable local repeat was available. All six followed identities use accepted
unique matching paths through the same exact baseline calibration artifact.
Recovered producer semantics distinguish 426's flagged seed from its accepted
identity; prior flags and unavailable calibration remain intact.

221 changes from weak coupling to a larger, noisy response in the repeat
(counterpart channel 218); 445 retains high calibration-relative q (6.206 to
4.394). Both changes survive exact fitted-support matching and two fixed,
disjoint reference subsets. 426's negative fitted duration falls from 618.08 s
to 2.38 s; a stable physical inversion is not established. 236's baseline gain
is reference-dependent amid strong existing spectral contamination. Controls
301/492 are comparatively stable. Retain the diagnostic as useful early
evidence; no rejection threshold or calibration correction is selected.

Baseline/parity source `4162c2b18bd4c7d39608e25205fbeabf859106fa` and repeat
source `14b67cccf7c638d91d7e7a3aa13b5be4bcf0d44a` differ only in a repeat-only
AST schema literal. Core common-mode source/header remain byte-identical to
accepted `9a47dd8d3`. Final original pairs are unchanged; 370 science/support
files and both frozen-plan arms match the disabled and accepted earlier output.
Eleven focused common-mode tests, eight reporting tests, 1,180 runnable CTests,
207 baseline Python tests, 67 RTC Python tests and required config preflight
pass locally. Final adapter builds/replays cover later bounded ingress repairs;
local AppleClang/Homebrew evidence is supplemental, not Unity/Spack qualification.

Full report, 1,260-row census, identity/support bindings, preserved failures and
reassessments, source/seals and fresh independent exact-SHA review reside at
`/private/tmp/citlali-rtc-common-mode-repeatability-2026-09-16`; see the
[work-order handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_COMMON_MODE_REPEATABILITY_001_2026-09-16.md).
The final continuity/plot commit has its own exact external review binding.
This census adds no prerequisite before the planned treatment-outcome comparison.
No canonical integration, push, production, masks, weights, FRUIT or cleanup.

## RTC common-mode detector-health diagnostic — 2026-09-16

The owner authorizes one early runtime Learn diagnostic and bounded replay,
without a rejection rule or science subtraction. A fixed time-wise median of
baseline-centered original x supplies free signed affine response fits;
Consider compares those with calibration and existing original transient and
spectral evidence. Plan/Apply do not consume the diagnostic. Initial paired VAL,
physical gaps, unresolved edges and existing adaptive speed restrictions remain.

Final runtime candidate `9a47dd8d30c844ac2838827c438486f3a53a58d7` has a complete
owner-identified **152390/network0** replay: 630 targets, 548 initial reference
contributors and 622 targets with fits. Channel426 has sustained negative
episodes and prior APT flags/invalid calibration; it is not a new fully
qualified inverted detector. Channels221/445 add response-stability and
calibration-consistency information; channel236's oscillation is already
conspicuous in original spectra. Recommend diagnostic-only status; no new
rejection threshold is established. Network12 remains a development proxy
and twelve-column unchanged-output control, not a pooled reference.

Ten focused controls, 1,178 runnable CTests, 207 baseline Python tests, 67 RTC
Python tests and required config preflight pass locally. The final control
preserves 370 science/support/decision files bitwise and both frozen-plan arm
receipts semantically. Learn takes 8.817 s and six self-exclusion checks
2.793 s; logical diagnostic products occupy about 44 MB plus 7.3 MB of check
references, excluding shared parents/allocator overhead. This is supplemental
AppleClang/Homebrew evidence, not Unity/Spack qualification.

Exact-source replay, evidence and independent review are bound externally at
`/private/tmp/citlali-rtc-common-mode-health-2026-09-16` and in the
[work-order handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_COMMON_MODE_HEALTH_001_2026-09-16.md).
Fresh independent review of the runtime candidate passes with recorded
limitations and no remaining material findings across all three axes. The
documentation-only closure has its own exact identity and review binding.
No production policy, canonical integration, push, FRUIT connection,
recalibration or common-mode subtraction is authorized.

## RTC fixed-filter speed support — 2026-09-16

The owner selects original x/r support through speed-only excursions while
retaining the existing exclusions at scheduled output centers. The
[bounded authority](TIMESTREAM_SUCCESSOR_RTC_SPEED_SUPPORT_OWNER_AUTHORITY_2026-09-16.md)
narrowly supersedes the complete-speed-footprint restriction for these fixed
finite filters. Runtime Consider now separates support and center dispositions;
Apply retains finite intermediate support. Existing donor/adaptive spectral
populations, paired validity, non-speed exclusions, phase and original inputs
remain unchanged. Production filtering remains inactive.

The fixed twelve-detector 152390 replay reconciles exactly: control 440,542,
low-only 556,356, high-only 640,512, both 851,646 out of 909,228 scheduled paired
positions. All 411,104 predicted positions recover. Direct exclusions remain
36,159; additional support loss falls to 21,423. The control, unaffected
outputs, event decisions and existing learned spectral numerics reproduce the
prior results. No new donor, natural-event admission, mask or filter selection.

Source probes retain sky signal during excluded intervals. The fastest crossing
exposes real fixed-notch ringing in eligible neighbors (2.88% of the injected
peak); its excluded peak is not recovered. Low-boundary and high-boundary
maximum errors are 0.148% and 0.947% of the injected peak, respectively, with
incomplete principal coverage explicitly recorded. Native sampling tests use
fine telescope-knot trajectory truth and provisional uniform integration;
unknown hardware response remains a limitation. Retention alone is not science
qualification. Recommend original low-speed support; high-speed support remains
useful but carries the quantified notch/source-response limitation before any
production qualification. Do not reinstate a false missing-measurement rule.

Evidence and exact source/gates/review binding:
`/private/tmp/citlali-rtc-speed-support-2026-09-16/REPORT.md` and
[work-order handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_SPEED_SUPPORT_001_2026-09-16.md).
Local supplemental environment, not Unity/Spack reproduction. The known legacy
endpoint support defect is preserved. No canonical integration, push, cleanup,
FRUIT, PCA changes or production activation.

## Inert r-continuity comparison — 2026-09-16

The owner authorizes a bounded test of reconstructing r for numerical filter
support. Accepted SCI-RTC v0.1/r0.12 and its x-only runtime donor exception
remain unchanged. The same controlled event and existing x fill are compared
with r-specific donors, target-only bracketing and a target-cubic control;
six predefined one-/three-sample hidden-r cases use the existing cohort.
Originals, masks, filters, thresholds and motion rules remain fixed.

All three estimates restore 334 original-centered paired neighbors in the
controlled case; the directly replaced occurrence remains excluded. Neighbor
r RMS errors are 3.7117e-9 (bracketing), 6.4620e-10 (cubic), 6.8163e-10
(donor); x errors are unchanged. Holdout performance is mixed and r donors
add little over the cubic. Finite support is not scientific qualification;
reconstructed r cannot independently validate its own treatment. No method,
error tolerance or consumer eligibility is adopted by this diagnostic.

Evidence: `/private/tmp/citlali-rtc-r-continuity-test-2026-09-16/REPORT.md`.
Exact runtime replay parity, seven cases with hidden-value guards, original
hashes, strict floating-point checks and helper compilation/lint pass. Source
and fresh independent review are externally bound. This is not a runtime LCA
component or a change to its ownership. No natural admission, production,
FRUIT, integration or push. The retention audit at e96a8c3e2 independently
passes with recorded limitations; its small adapter defect remains unfixed.

## RTC support-retention audit and acceptance — 2026-09-16

The owner accepts closure `1130d51ee8c9af4d543589e3b639f04993389d56` as a
successful bounded connection. Natural-event admission is deferred, not the
next task. Same twelve 152390/n12 detectors, masks, timing and coefficients:
873,069/909,228 scheduled positions pass directly (96.0231%), 585,110 retain
LPF-only support (64.3524%), and 440,542 retain current support (48.4523%).
All selected positions and 5,424 run/stage counts match independent accounting.

Repeated crossings of the fixed speed boundaries, expanded by the 153- or
336-sample half-footprint, dominate loss. Internal processing boundaries do
not reset filters. A small existing adapter defect conflates legacy endpoint
science selection with numerical-support availability: a masks-only diagnostic
attributes 712 current positions (0.0783 percentage points) to it. No excluded
values were filtered, and no runtime repair is part of this audit.

Controlled donor accounting distinguishes 334 additional original-centered x
outputs with donor influence from the one directly replaced/excluded output.
Those 334 x outputs remain available, with RMS reference error 2.1766e-9 and
maximum 1.1816e-8 in original units; propagated r unavailability is not an x
failure or universal exclusion. SCI-RTC v0.1/r0.12 and its named consumer
eligibility boundary are verified unchanged. The +2 paired count alone does
not measure the purpose or benefit of x continuity.

Evidence: `/private/tmp/citlali-rtc-retention-audit-2026-09-16/REPORT.md`.
Existing d92cd3a51 runtime reused; six diagnostic tests, 1,165 runnable CTests,
67 RTC Python tests, 207 baseline tests, require-all config and lint pass.
One established CTest remains disabled. Local supplemental environment only.
Exact diagnostic candidate and independent review are bound externally.
No runtime policy changes, integration, push, cleanup, production or FRUIT.
The subsequent owner request authorizes a bounded inert r-continuity test,
not an amendment of the accepted runtime contract.

## Real-data RTC decisions and complete Apply — 2026-09-16

The bounded connection is implemented at exact source
`d92cd3a5184bf9189a8b90739647a746e26d4f11`, tree
`223243d41da7484480be8e3afd5faf54d5289edb`, following the reviewed binding repair.
The existing twelve-detector 152390 cohort runs Learn, all-event Consider, true
segmented exclusion control, donor-continuity Apply and conditioned relearning.
Existing scan/timing owners recover 124 processing intervals from exact input
identities; support comes from physical/shift boundaries, exclusions and actual
native membership. Manual event IDs or drawn intervals are not the runtime path.
Originals, settled cubic/recovery/donor method and fixed filter plans are preserved.

Natural result: all 44 groups receive decisions; three admitted jumps keep their
full-scan exclusions, 38 recovered candidates retain unavailable isolated
admission, and three lack a resolved seeded-coordinate excursion. No natural
isolated event is accepted or donor-filled. One narrow **unapproved** admission
predicate would advance 11 candidates to existing donor checks; it does not
assert full-network isolation or physical origin. The report states the rule,
scientific rationale, ambiguity and exact consequences. No manual curation is
requested. The scoped no-mask decision retains astronomical signal.

The declared paired contaminant in a copied usable real interval exercises one
actual x donor replacement, leaves r unavailable and preserves full propagation.
It adds 337 finite x outputs but only two paired-available outputs versus true
exclusion. This is continuity, not demonstrated independent exposure or map gain.
Natural loss is dominated by the already-fixed motion/sampling and filter-support
limits. Full table, pair-counted losses, plots and separated stage timings are
in `/private/tmp/citlali-rtc-decision-apply-2026-09-16/REPORT.md`.

Final local gates: 1,165 runnable CTests, RTC Python 94 + 38 subtests,
baseline 207 + 137, require-all config, exact CLI and header/lint checks pass.
Independent exact-source review: PASS WITH RECORDED LIMITATIONS, no actionable
findings on all three axes; the earlier event-generation binding finding is
repaired and re-reviewed. Supplemental AppleClang/Homebrew with disclosed
existing kids dirt, not Unity/Spack V2. Evidence seal: 348 files, digest
`1b5d0a0e4c45b7c09be7fa4d8d53c9ba1668518a931441b54c88cae788f6dcfb`.
Details: current notch-recovery handoff, integration ledger and sealed evidence.

The owner accepted the bounded connection on 2026-09-16; push remains pending
and isolated admission is deferred. Production filtering stays inactive;
no integration, cleanup, FRUIT, PTC, CAL or MAP extension. Runtime
Learn/Consider/Apply boundaries are implemented independently of the development
workflow. Stop after this bounded pass.

## Simultaneous RTC caller and initial no-mask Learn — 2026-09-15

The bounded offline multi-detector caller is implemented at exact source
`99db334f219985a75186167c4de083b7b3b7d189`, tree
`dc3b1e5ad67ae6dbaa9a2705097e964ff427dddb`, directly following the no-mask
decision receipt `0c9f3e9288b0c6e010f8eea652d0d31c94e80a84`. The twelve existing
152390/n12 cases now share one native parent, verified static APT flxscale,
exact timing/occurrences and VAL. The owner-selected empty protection region
is explicitly scoped to 152390/0/2, retaining astronomical signal.

Runtime Learn runs accepted transient and spectral components on original x/r.
The caller connects explicit reviewed event/stable/contamination facts and
existing processing-scan support to the established complete-plan Consider
and Apply owners. Controlled tests exercise donor reconstruction through the
assembled plan; conditioned relearning keeps exact stage/support history.
No isolated-spike candidate is automatically accepted and no absent support is
assumed stable.
These runtime boundaries are separate from the engineering workflow.

The real observation completes Learn only: 151,537 rows across twelve detectors,
52 candidate edges, 44 event groups and three admitted jump groups. All 24
original spectra are byte-identical to the preceding sealed assembly outputs;
original x/r remains unchanged. Local wall time is 9.307 s and peak child RSS
about 247 MiB; internal transient/spectral learning takes 0.104/0.594 s, with
8.154 s input verification/loading. This is not production scaling evidence.

Real Apply remains unavailable pending explicitly reviewed isolated events,
stable donor/contamination support, and the existing exact processing-scan
relation to native time. Local serialized provenance exposes counts/digests
but not that interval relation; the three admitted jumps require it for the
accepted full-scan exclusion. Do not replace it with acquisition ScanNum or a
new partition. The mask decision is settled; these are separate inputs.

All 1,154 runnable CTests pass (one established disabled), RTC Python 91 plus
38 subtests, baseline 207 plus 137 subtests, require-all config and exact CLI.
Independent exact-source review passes with recorded limitations and no
actionable findings; it independently repeats 22 focused C++ and 3 Python
tests. Evidence is supplemental AppleClang/Homebrew, not Unity/Spack V2.
The [existing handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_NOTCH_RECOVERY_001_2026-09-14.md)
binds the report, review plots, sealed evidence and separate closure review.

Production filtering remains inactive; FRUIT/PTC/CAL/MAP and automatic policies
remain deferred. The fixed notch baseline and prior measured source loss are
unchanged. Existing topic only, no integration, push or cleanup. Canonical at
preflight remains `0f52e1a421416eadaf7d8d99d64f537132395c0c`; the published topic
is `becccce85816379e578ac1a325e8c9fe156defbe`. Later work is local. Historical
statements below about the caller not yet existing retain their original scope.

## Initial 152390 pass without a spatial source mask — 2026-09-15

The owner selects no spatial source-protection mask for the initial RTC pass
on NGC4449 observation 152390, assessing this single observation's source as
not bright. Retain astronomical signal in original x/r. Bind an explicitly
empty protected-region set to this exact observation; this is an owner choice,
not an inference from missing metadata or a general brightness threshold.
Ordinary event checks still apply. The established beam/motion safeguard
remains specific to source-protected regions when such regions are selected.
This settles the mask choice, not event acceptance or stable donor support.
The [existing handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_NOTCH_RECOVERY_001_2026-09-14.md)
records the binding and remaining caller work. No executable profile has yet
changed or been rerun. The preceding assembly closure
`becccce85816379e578ac1a325e8c9fe156defbe` is verified pushed; production
filtering remains inactive.

## Bounded RTC assembly and native relearning — 2026-09-15

The approved first RTC-only assembly is implemented at exact source
`ae8227b97b0e0b10dbe453bb24b6ba315c710ade`, tree
`07f4acf8ce1188f8c11d44ae473d8e7d47737554`. Runtime Learn now consumes actual
native intermediate products beside original transient evidence; Consider
freezes explicit complete detector plans; Apply composes transient/donor
treatment, optional finite notch and LPF/decimation afresh on original x/r.
This implements a bounded part of S2, not the entire production RTC pipeline.
The engineering workflow remains separate from these runtime responsibilities.

Native evidence preserves exact input, stage, attempt, VAL, timing and support.
Donor x remains flagged, r is never reconstructed, and coordinate availability
and nonrepresentative influence remain distinct from downstream eligibility.
Resolved run exclusions also constrain donor background and median dependencies.
Later-VAL evidence is separately bound; initial-VAL numerical plans cannot be
silently replayed under a later snapshot. No automatic admission, factor or
stopping policy is introduced.

Same twelve 152390 cases, 32 explicit plans and 320 paired Apply calls pass:
416 prior reference artifacts are byte-identical, and all 24 relearned spectra
after returning to LPF alone exactly match the initial LPF spectra. Original
x/r and the selected 1 Hz / approximately 3 s baseline are unchanged, including
its measured fast-source loss up to 2.19%. Local median Apply is 0.044 s for LPF
and 0.133 s for notch plus LPF per approximately 20.7-minute detector record;
learning both native intermediate spectra adds 0.070/0.046 s respectively.
These are fixed single-detector timings, not production throughput estimates.

All 1,147 runnable CTests pass; one established test remains disabled.
Focused 34/34 (15 assembly tests), RTC Python 88 plus 33 subtests, baseline
207 plus 137 subtests, require-all config and isolated headers pass. Evidence
is supplemental macOS AppleClang/Homebrew, not Unity/Spack V2 qualification.
Fresh exact-source independent review passes with recorded limitations and
no actionable findings; two earlier composition findings were repaired.

The real replay supplies no new donor admission. Binding existing selected
event, static-transfer, stable-segment and contamination authorities into a
representative multi-detector RTC caller remains the next implementation gap;
controlled tests cover the assembled donor path. FRUIT/PTC/CAL/MAP connection
remains deferred. Production filtering is inactive. The existing topic is
clean and local; fresh canonical remains `0f52e1a421416eadaf7d8d99d64f537132395c0c`.
No integration, push or cleanup occurs. The existing
[handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_NOTCH_RECOVERY_001_2026-09-14.md)
binds source, review, full results and the separately reviewed closure.

## RTC completion before downstream FRUIT connection — 2026-09-15

The owner defers the FRUIT connection and downstream comparison until the full
RTC pipeline has been assembled. This supersedes the next-step FRUIT proposal
below. The connection investigation was read-only: no bridge, runtime change,
or new comparison was implemented or run.

The next implementation target returns to the existing implementation-baseline
S2, complete RTC plan and apply: connect the established transient treatment,
optional notch, then low-pass/decimation responsibilities in an RTC-only path.
Runtime Learn produces original and explicitly bound conditioned evidence;
Consider evaluates that evidence jointly and freezes the complete plan; Apply
replays each revised complete plan afresh on the original admitted x/r pair.
Preserve native-resolution evidence, timing, paired validity, source protection,
and replacement/support/VAL history. RTC-wide reassessment is distinct from
both the engineering workflow and downstream FRUIT sky feedback.

The selected 1 Hz / approximately 3 s working baseline and all prior measured
limitations remain unchanged. This sequencing decision supplies no automatic
line admission, stopping threshold, factor-selection rule, or scientific waiver.
RTC conformance tests, paired source fixtures, 152390 replay and compute timing
should support the implementation; downstream connection and qualification
follow pipeline assembly. Production filtering remains inactive. This record
changes documentation only and performs no integration, push or cleanup.

## Owner-selected RTC notch baseline — 2026-09-15

The owner selects **1 Hz full width / approximately 3 s duration** as the
working RTC notch baseline for continued development and qualification.
This settles the candidate choice; it does not change the experiment's
measured tradeoff or waive astronomical-response requirements. The exact
selected realization is `w1-t3` from source
`898ed9a4e1c142f0334cc6f5dfe9974536ee227a`, reviewed closure
`a2b96e48c9ca64fce4f90f6261d8dcd9fc9dc955`. That closure is now verified pushed.
Live canonical remains `0f52e1a421416eadaf7d8d99d64f537132395c0c`.

Keep its existing Hann family/normalization, measured native cadence,
367-tap notch, exact saved 307-tap LPF and factor-two phase zero. Actual notch
span is 2.9982948303 s; complete sequential half-support is 2.7525329590 s.
The current 11.0062558446 Hz center and coefficients bind the tested case;
selection does not automatically admit every line, detector or cadence.
All original exclusions, paired x/r rules, source protection, replacement
flags and fresh-original frozen-plan replay remain unchanged. Production
filtering remains inactive and no global executable default is edited.

The measured benefits and costs remain attached: 56.5% more affected time
than the narrow six-second reference, about 0.17% residual known-line power
relative to LPF, restored detector269 boundary coverage, and up to 2.19%
fast-source peak loss relative to native sky. This is a working baseline,
not a finding that it wins the final scientific comparison. The previous
narrow/LPF references and all nine-design evidence remain preserved.

Next proposal for owner discussion: one fixed-design comparison of this
baseline, LPF alone and the saved narrow reference through necessary RTC
conditioning and PTC within FRUIT. It should use the existing affected/control
population and paired source injections, checking final source recovery,
residual contamination, support and feedback-sky contamination. First establish
a faithful connection to the existing FRUIT path; the prior isolated Cleaner/
map diagnostic does not supply it. Preserve the unchanged scientific budgets
and do not assume FRUIT restores upstream losses. This proposal does not start
a campaign, select an automatic admission threshold, or authorize integration.

This continuation changes only the status, ledger and existing handoff.
The handoff binds the exact owner decision, coefficients, prior evidence and
fresh independent exact-SHA review. No rebuild or computational rerun is
needed for this documentation-only selection; prior measured gates retain
their original source and environment identities.

## Bounded wider-notch / shorter-support RTC experiment — 2026-09-15

**Result: useful tradeoff, but no clear winner.** The owner-approved grid
confirms that broader spectral disturbance buys shorter temporal support,
but worsens fast-source response. No candidate is scientifically admitted.
Stop at the tested grid; keep production filtering inactive.

Exact source `898ed9a4e1c142f0334cc6f5dfe9974536ee227a`, tree
`f8687e48f012439979fac46e6700de80df03c505`, directly follows the pushed
coherent-experiment closure `92544d92401a5c2bdb69b63ac2985d9480a78a19`.
Fresh live canonical remains `0f52e1a421416eadaf7d8d99d64f537132395c0c`;
the remote experiment now verifies at that pushed coherent closure.
Earlier publication-pending notes below are historical. This continuation
stays on `codex/timestream-successor-rtc-notch-recovery-001`, without
canonical integration, push, activation or cleanup.

The old 0.5 Hz is full cutoff separation. Nine fixed designs cover 0.5/1/2 Hz
and 1/3/6 s; exact old narrow coefficients, center, Hann family, normalization,
307-tap LPF, native cadence and factor-two phase remain unchanged. Only
1 Hz/3 s and 2 Hz/1 s advance to new native replay, beside LPF and the exact
0.5 Hz/6 s reference. Same eight affected detectors and four controls; only
the eight receive optional notches. Runtime Learn evidence and initial VAL 0
feed existing explicit Consider and frozen paired Apply afresh on original
x/r. Five Python tool/test files change; no production C++/library or new
filter-bank framework changes. Development workflow does not replace these
runtime responsibilities.

Complete half-support is 4.252 s narrow, 2.753 s for 1 Hz/3 s and 1.753 s for
2 Hz/1 s, all below the unchanged five-second limit. Affected output-cell
seconds are 2624.2/4106.9/5594.3 versus 6457.0 LPF; 1 Hz/3 s retains 56.5%
more time than narrow. Whole-network static reference-weight seconds are
2511.14/2548.97/2586.91 versus 2608.92 LPF, not achieved map sensitivity.
Known constructed-line residual power is 1.112–1.131%/0.167–0.170%/
3.482–3.484% of LPF on matched valid windows. Real feature and broad total
powers stay separate: the lowest broad power in 2 Hz/1 s does not imply the
strongest known-line suppression. Line/noise separation and residual epsilon
remain unavailable/unselected.

At the newly inspected supported 122.9 arcsec/s crossing, worst native-source
peak losses are 1.12%/2.19%/4.47% (narrow/1 Hz/2 Hz); template, centroid,
waveform and ringing costs remain explicit. Detector 269's boundary is
14/46 output samples narrow versus 46/46 for both wider candidates. Its
extended five-sigma timestream domain is 400/491 narrow, hence unavailable,
and 491/491 for LPF and both wider candidates. Other detectors retain their
own coverage dispositions. The excluded 221.4 arcsec/s crossing remains
excluded. No poorly covered prior extended map is used as evidence.

The owner clarifies that eventual scientific qualification is necessary RTC
conditioning followed by PTC within FRUIT, not the first PCA-cleaned map.
If further work is authorized, only 1 Hz/3 s merits a bounded FRUIT-inclusive
comparison with LPF/narrow, addressing both source response and contamination
of feedback. This does not assume FRUIT restores upstream losses or compensate
for failed astronomical requirements with retained time. Accepted mapped
budgets remain mandatory; no new RTC threshold or speed restriction is chosen.
No downstream campaign runs in this continuation.

Supplemental local gates pass: 1,132 runnable CTests, one established disabled;
79 RTC Python tests plus three subtests; 207 baseline tests plus 137 subtests;
require-all configuration and exact CLI. Twelve exact-source C++ invocations
execute 360 frozen paired Apply calls. Original pairs remain unchanged; 57
reference artifacts are byte-identical; all 17,631 prior sealed files survive.
No Unity or Spack-backed V2 qualification is claimed.

Independent exact-source review passes with recorded limitations and no
actionable findings. Evidence manifest SHA256: `cb09214f637e65fe91b109e911c1d48422440daea2de09da9b19c59d3a4b1f1d`.
The [existing handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_NOTCH_RECOVERY_001_2026-09-14.md)
records the report, exact identities, review and sealed evidence. This separate
documentation-only closure receives its own fresh independent exact-SHA review.

## Bounded coherent RTC removal and science-error comparison — 2026-09-15

The owner's next directive authorizes one 152390/n12 coherent candidate and
a small downstream science diagnostic, preserving the existing branch and
production-inactive state. Exact source
`10ac50f4537d11cde77a0e7c44cce0a2155471da`, tree
`77865c5917c6d38cfe357ab2a2cd712cd13d12a4`, follows population closure
`5b39eb9e4eabd2389e16745c7b8c26d93969bd11`.
Fresh live canonical remains `0f52e1a421416eadaf7d8d99d64f537132395c0c`;
the remote experiment remains `1870f99c90218dc7af83d8478eae146a09643bc2`.
Population and coherent continuations are local, unintegrated and pending
owner publication. Earlier next-step recommendations below are historical.

**Result: extra RTC line treatment does not show a consistent science-error
advantage for this tested population. Preserve LPF/F2 plus existing downstream
cleaning as the comparison reference; do not activate the coherent model or
choose a residual-line allowance.** This is a conditional diagnostic result,
not production qualification or a general decision to retain contaminated data.

Eight affected detectors and four descriptor-quiet controls use held-out time
and disjoint donor/target groups. Original x has a 0.9724 normalized rank-one
power fraction; held-out complex power-error ratios are 0.0212–0.0486
(approximately 14.6–22.1% RMS error). A single measured common complex envelope
with fixed coordinate-specific couplings is supported descriptively. It is
not an identified non-astronomical oscillator or a successful long-horizon
forecast. r remains an explicitly provisional leakage control.

The bounded Python diagnostic separates immutable coherence evidence, explicit
Consider disposition and frozen original-pair Apply. The actual C++ witness
also repeats existing transient/spectral Learn with sky present before Learn.
These do not constitute an admitted coherent RTC stage. No production library,
Engine, automatic selector, notch optimization or downstream algorithm changes.
The candidate's short direct window does not erase its global fitting
dependencies: projection reach is 1234.747 s, so it **fails the five-second
support rule**. Full-model effective degrees of freedom and calibrated parameter
covariance remain unavailable; two coefficients are only a conditional fit rank.

Four treatments reuse existing ten-mode Cleaner, relearned in each arm, and
NaiveMapmaker with 419 originally APT-good detectors, own pointing and fixed
diagnostic scales/weights. This owner-authorized small map diagnostic uses
four fixed ten-second chunks; it is not a production PTC/CAL/JINC/FRUIT route.
Eight correlated background realizations, known sky/added line, phase controls,
common/actual support and separate bias/uncertainty/MSE preserve that distinction.
Extended-source coverage is only 42.2% and its error is poorly constrained.

For six common complete windows, detector269's actual post-PCA x band power
is 420.0 with LPF versus 668.2 finite-notch and 709.8 coherent; detector402
gives 216.3 versus 428.9 and 409.1, in matched-APT (mJy/beam)^2. Earlier spectral
suppression does not establish a better downstream outcome. Coherent gains
about 902 target-seconds over finite-notch support but no consistent science
advantage, and remains ineligible. LPF/finite/coherent/rejection retain
6457.0/2624.2/3525.8/0 eight-target seconds beyond the existing exclusions.
The finite-notch boundary challenge loses the principal crossing (14/46
central-lobe samples); other detectors' map coverage does not recover it.

Final supplemental local gates pass: 1,132 runnable CTests, one unchanged
disabled; 64 RTC Python tests; 207 baseline tests plus 137 subtests; require-all
config and exact CLI. Exact source reproduces 495 geometry, 160 runtime and
4,464 downstream artifacts. All 3,623 prior sealed files remain unchanged.
No Unity or Spack-backed V2 qualification is claimed.

Independent exact-source review passes with recorded limitations and no
actionable findings. The 14,008-file evidence manifest SHA256 is
`221ed79ddff18ea1c89b0232410c8e87902401d02b240dca5fc363e393a5dd22`.
The [existing handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_NOTCH_RECOVERY_001_2026-09-14.md)
records the directive, report, exact review, preserved pilots and next-decision
limits. This documentation-only closure receives its own independent exact-SHA
review and external binding. No integration, push, activation or cleanup.

## RTC treatment-aware population audit completed locally — 2026-09-15

The owner directive supersedes further isolated-notch optimization with a
bounded detector/network/array contribution audit. Live refs verify previous
short-notch closure `1870f99c90218dc7af83d8478eae146a09643bc2` and canonical
`0f52e1a421416eadaf7d8d99d64f537132395c0c` are pushed. This continuation stays
on the existing `codex/timestream-successor-rtc-notch-recovery-001` module
branch; no new branch, canonical integration, push or production activation.
Earlier publication-pending notes below are historical.

Final implementation source `225931039d33a71b079f06942da7a912c0f39615`, tree
`d725902a9aa6c3b2a4c26bfa08c668eb6391c392`, preserves the original native
spectral/transient estimators and frozen paired Apply. RTC Learn now retains
complete observation-local population/exclusion context, and Consider
requires a complete exact-bound baseline before reporting optional recovery
contribution. Offline corpus knowledge is separately identified and never
silently imported into runtime Learn. Unavailable recovery remains distinct
from rejection's zero contribution. No automatic selector or new framework.

The prior 143-file/13-observation audit is reused: 71,734 occurrences, 70,024
producer-eligible, and 286 independent inspections. Only 152390/a2000 n11/n12
has the prior exact motion/beam/filter bindings for physical post-filter
population accounting. That denominator is 769,224.876 detector-seconds and
4,895.119 fixed APT reference-weight seconds. Rejecting occurrences selected
by the exploratory approximately 11 Hz descriptor costs 19.18% of time and
26.44% of this proxy; rejecting their measurement-window intervals costs
13.00% and 17.81%. The existing six-second footprint offers ceilings of
7.54%/10.44% for whole observations or 4.99%/6.87% on active-window support.
These are conditional support ceilings, not qualified recovery or map
sensitivity. Cross-network simultaneity and missing physical domains remain
unavailable; arrays and science products are not pooled.

A single new contribution-ranked replay, 152390/n12/ch269 at 11.0063 Hz,
retains 328.016 s versus 807.182 s for LPF/F2 and reduces actual common-support
x target-band power 90.10% to 5.1556e-15. Paired source tests reach 0.691% peak
change and 2.500% waveform error over the retained 8.5–113 arcsec/s fixed
fixtures. The original 221 arcsec/s and boundary crossings remain excluded.
Its potential reference contribution is 44.2 times the prior bright, low-value
case. A targeted pair 269/402 has 0.943 original x coherence near 11 Hz; this
supports shared structure but no physical-origin or interference inference.
The prior 54 Hz/quiet cases continue to favor no added notch.

Recommendation: targeted qualification of the recurring, high-contribution
11 Hz population is worthwhile; retain rejection as the competing treatment
for low-contribution or independently established unhealthy occurrences.
No covered recovery is claimed for broad, drifting, crowded, or unqualified
multiple-line features. The missing narrow-line residual allowance and bound
cleaned-noise/source reference remain explicit, alongside source-domain and
covariance qualification. No scientific threshold was invented.

Final supplemental local gates pass: 1,132 runnable CTests (1,133 registered,
one unchanged disabled), 19 focused native controls, 58 RTC Python tests,
207 baseline tests + 137 subtests, config require-all, exact CLI and saved driver
bindings. The new 491-detector runtime Learn witness reproduces old spectra
and original-pair identities; population construction takes 5.68 s and owns
0.51 MB of logical context. One-pair Apply adds 37–38 ms over LPF, not a
whole-array throughput claim. 18 uninjected repeat artifacts are identical.
All 3,385 files across four prior evidence seals are unchanged.

Independent exact-source review passes with recorded limitations and no
remaining findings. The 238-file source evidence seal is
`066e5a494e6d1056461c9f2394cb6c401dfb168f99f34ab1841b7f08df5f7d83`.
Detailed report, accounting, scientific limitations and review bindings are
recorded in the
[existing notch-recovery handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_NOTCH_RECOVERY_001_2026-09-14.md).
Documentation closure receives its own fresh independent exact-SHA review.
The candidate remains local and unintegrated. Production filtering is
inactive; no Unity/Spack V2 qualification, cleanup, CAL/PTC/MAP work or new
filter search was performed.

## RTC shorter finite-notch continuation completed locally — 2026-09-15

The owner requested shorter-duration notches after the preceding experiment.
Fresh live refs verify canonical `0f52e1a421416eadaf7d8d99d64f537132395c0c`
and experiment closure `a4f3234cf4a4cb77b64a6aa5716c3632baafe4c5` are pushed.
The same module branch continues at exact source
`dcf40780e582d24f7a09fc387f9e8598b63b0a5c`, tree
`85985c65a5820099f8247bff1762b9703cc750f3`. Canonical is unchanged.

Exactly three supplied finite Hann notches, with approximately 1, 3 and 6 s
end-to-end span and the same requested 0.5 Hz band, run through existing RTC
Consider/frozen Apply followed by the unchanged FIR/F2. Their complete
half-supports are 1.753, 2.753 and 4.252 s, all within the retained five-second
rule. Initial VAL, original x/r, native AST and motion/sampling admission,
paired exclusions and exact previous source-injection fixtures are preserved.
There is no automatic selection, policy change, new bank or route activation.

For the audited 11 Hz case, the three trials retain 683.729, 495.190 and
310.657 native-cell seconds and remove 43.23%, 88.82% and 99.794% of measured
x target-band power. Their largest tested source-peak changes are 0.833%,
0.784% and 0.780%; waveform errors reach 1.588%, 2.401% and 2.908%.
The six-second finite notch is the provisional in-band recovery candidate,
retaining about 10.5 times the previous IIR's 29.639 s. It still loses 60.9%
of FIR-only retained support. The 54 Hz case continues to favor FIR alone,
and the quiet spectral control gives no reason to notch.

These are candidate retained durations and finite timestream diagnostics,
not qualified recovery, map sensitivity or mapped 1% response acceptance.
Broader use still needs a residual narrow-line allowance with a bound
cleaned-noise reference, and conformance evidence for the wider phase/speed
and source-response domain. Settled scientific policy remains unchanged.

Final supplemental local gates pass: 1,128 runnable CTests (1,129 registered,
one unchanged disabled), 34 focused native tests, four Python controls,
211 baseline/Python tests plus 137 subtests, config require-all and CLI
source binding. Independent exact-source review passes with recorded
limitations and no findings; documentation closure is separately reviewed.
The 870-file prior seal remains intact, 99 prior baseline artifacts reproduce
byte-for-byte, and 84 repeat-run artifacts are deterministic. The new 458-file
seal and exact reviews are recorded in the
[existing notch-recovery handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_NOTCH_RECOVERY_001_2026-09-14.md).
This continuation remains unpushed and unintegrated; production filtering is
inactive. No Unity, map qualification, cleanup or subsequent RTC/PTC work.


## RTC canonical integration complete; bounded notch experiment — 2026-09-14

The owner-authorized assessment integration is complete on local canonical
`codex/refactor-mainline` at `0f52e1a421416eadaf7d8d99d64f537132395c0c`, after
exact reconciliation, gates and independent review. Both input histories and all
accepted executable content are preserved. Remote canonical remains
`86c20b31f7300ba4063be044380b61cd0baf25eb`; owner publication is pending.
Production filtering remains inactive.

The separately authorized finite-record experiment is complete at source
`c9765cd5017ea74da791f759144bd73dbf979f48`, tree
`969420246c398dfa03245e34f5b051db4feab32e`, on
`codex/timestream-successor-rtc-notch-recovery-001`. It reuses RTC Learn and
Consider evidence and implements frozen-plan experimental Apply from original
x/r. Three audited 152390 cases compare FIR/F2, explicit notch plus the same
FIR/F2, and rejection, with exact native AST/VAL identities and paired full-sky
source injection. No production route, automatic selection or new bank is added.

The tested 11 Hz notch removes about 99.9% of measured target-band power but
retains only 29.639 s versus 795.394 s for FIR-only, with about 1.25% peak
attenuation at the fastest retained injected crossing. The 54 Hz case favors
FIR-only suppression; the quiet spectral control provides no notch rationale.
The long-memory notch is explicitly ineligible under the retained five-second
finite-half-support requirement. Motion/sampling exclusions and complete run
boundary erosion are preserved; candidate retained time is not qualified recovery.

Final local supplemental gates pass: 1,124 runnable CTests (1,125 registered,
one unchanged disabled), 11 focused C++ controls, four Python controls, 211
baseline/Python tests plus 137 subtests, required config and exact CLI binding.
Fresh independent exact-source review passes all three axes with recorded
limitations and no remaining repair findings. Initial failed-support evidence
is preserved and superseded by the repaired replay. This documentation closure
receives its own exact-SHA review.

The recommendation is to leave this notch inactive and reserve further bounded
recovery work for the in-band class with a compliant shorter footprint. Broader
line admission still needs an explicit residual narrow-line allowance and bound
cleaned-noise reference; the existing broadband 1% rule does not supply it.
Settled beam, motion, sampling, response and support policy remains unchanged.
Full results, integration identities, reviews, failure dispositions, evidence
seal and exact owner push commands are in
[the notch-recovery handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_NOTCH_RECOVERY_001_2026-09-14.md).
The experiment is not integrated into canonical, and no push, Unity run,
map qualification or production activation has occurred.



## RTC completed-assessment canonical admission — 2026-09-14

The owner authorizes integration of reviewed and pushed closure
`0bcb132df284257418c6d5196b50c549b9775673` (source
`a7ef9811401c93851bb087854ab82082805bf94a`) into canonical
`codex/refactor-mainline`, preserving both it and canonical input
`86c20b31f7300ba4063be044380b61cd0baf25eb`. The common ancestor is
`b675bb64a7054f7b24403c79898965e8765cfd02`. The 55 topic-only commits carry
completed RTC evidence, treatment components and assessment work; the nine
canonical-only commits carry unrelated MAP contract records. Those records and
all executable topic bytes are preserved. Only these two narrative records need
conflict reconciliation; earlier pending/publication labels remain historical.

This owner-authorized admission takes effect after the exact integration commit
passes its gates and fresh independent three-axis review and is actually placed
on canonical. The external completion receipt records the exact resulting SHA,
checks and atomic canonical advance. Evidence is under
`/private/tmp/citlali-rtc-assessment-integration-2026-09-14`. Remote publication
remains owner-performed; production filtering stays inactive.

The owner also authorizes one subsequent bounded finite-record notch-recovery
experiment, based on the integrated result: audit-selected in-band, high-frequency
and quiet cases; explicit frozen-plan original-pair replay; common scientific
low-pass/decimation; source-injection paired runs; residual, distortion, support
and incremental recovery measurements. Include about 29 Hz only for a distinct
question. No automatic selection, broad search, new bank framework or map-level
qualification is authorized. That scientific-module implementation has its own
bounded worktree and evidence after this integration operation completes.


## RTC line-transfer assessment: reviewed local candidate — 2026-09-14

TIMESTREAM-SUCCESSOR-RTC-LINE-TRANSFER-001 is locally complete at source
`a7ef9811401c93851bb087854ab82082805bf94a`, tree
`e62c6a860fae0c4a84b19d19e8e50880b6e23fbf`, on
`codex/timestream-successor-rtc-line-transfer-001` at
`/private/tmp/citlali-timestream-successor-rtc-line-transfer-001`.
Runtime RTC Consider now measures exact supplied notch/low-pass/factor trials
against bound spectral, line, transient and VAL evidence. It reports combined
response, native-bin folding/power and optional conditional x optical-domain
errors. Accepted Learn and original x/r are preserved; Apply is unchanged.

Fresh-context exact-source review passes all three governance categories with
recorded limitations and no findings after one repaired native-Nyquist rounding
case. Local AppleClang 21 arm64/C++20 supplemental gates pass: 19 focused tests,
1,113 runnable CTests (1,114 registered; one unchanged disabled), CLI/safety,
CLI source binding, required config modes, 207 baseline tests plus 137 subtests.
Independent numerical witnesses check 4,016 controlled/retained Case E bins.
These are unrouted numerical fixtures, not Spack/Unity V2 or recovery acceptance.

The report and 176-file evidence seal are under
`/private/tmp/citlali-rtc-line-transfer-2026-09-14`; `EVIDENCE_SHA256SUMS` has SHA256
`f765dcc6ded30ba983f508dfdc4de814f4a7bf0cbdeb5909b8d0d2a65e99ed42`.
The existing RTC handoff records scope, exact reviews, earlier failures, gates,
ancestry and limitations. This documentation-only closure is separately reviewed.

Fresh remote canonical remains `86c20b31f7300ba4063be044380b61cd0baf25eb` on
`codex/refactor-mainline`. Source and canonical diverge at `b675bb64a...` (9
canonical-only, 54 source-only commits); any canonical admission needs refreshed
live authority, bounded reconciliation and independent review of its resulting
exact SHA. The audit and transfer branch refs remain absent remotely. Owner
acceptance/push remain separate; no integration, activation or production action.
Next work may consume the numerical assessment under concrete mode/source
bindings. Filter-bank qualification, finite-record/continuous-band response,
coherent alias guarantees and any missing narrow-line admission decision remain
outside this closure; the broadband 1% allowance supplies no new line threshold.

## RTC audit recommendations: owner agreement and science context — 2026-09-14

The owner agrees with the completed audit's recovery recommendations and adds
that about 11 Hz lies squarely in the astronomical signal band for most
observations, about 29 Hz is the next sensitive family, and lines above 40 Hz
must receive sufficient pre-decimation suppression to prevent harmful fold-back.
The notch need not achieve the entire attenuation requirement on its own.
Assess the chronological notch -> low-pass -> decimation chain using the
observation's approved array/beam, motion, cadence and selected-mode identities.
The quoted frequencies describe the audited families, not universal band edges.

This refines the earlier "start around 11 Hz" recommendation: 11 Hz is a high-
value, scientifically sensitive recovery case, not an intrinsically safe first
notch. Higher-frequency line assessment must account for attenuation already
supplied by the low-pass; remaining line alias and astronomical-transfer effects
are judged for the complete plan. ADR 0020 and its v2 owner authority already
separate line mitigation from generic broadband alias certification. Preserve
that separation: its 1% broadband variance bound is not automatically a new
narrow-line residual budget. No numeric notch width, depth, admission threshold,
or factor is selected by this clarification. The next recovery assessment must
reuse settled beam/motion/response authorities and preserve original evidence.

This is a documentation-only owner disposition on audit closure
`3fe59f26b7c781fa81f040d5d890ff1757f7ec23`; the sealed census and recommendations
remain preserved, with this later qualification governing their use. Runtime
Learn/Consider/Apply, filtering, flags, map products and production are unchanged.
The existing RTC handoff records the exact owner context and authority links.

## Bounded real-data spectral/transient audit completed — 2026-09-14

Owner-authorized RTC-REAL-DATA-AUDIT-001 completes the fixed 143-file,
13-observation native audit before background improvement or notch development.
Branch `codex/rtc-real-data-audit-001`, worktree
`/private/tmp/citlali-rtc-real-data-audit-001`, retains literal pushed line-power
base `4c066f1e771b904ae78ed030c232f055dbc8dd16`. Fresh read-only GitHub checks
still find canonical `86c20b31f7300ba4063be044380b61cd0baf25eb`, the same pushed
base, and no remote audit branch. No ancestry integration or push occurs.

All 143 exact raw/Tune/compact-APT bindings pass: 71,734 detector-observation
occurrences, 70,024 initially eligible pairs, 140,048 available x/r spectra.
Original values, initial VAL and accepted spectral/transient machinery are
unchanged. All 17,160,988 exported coordinate-window records replay to their
pooled accepted PSD with zero discrepancy. The 155 inventory entries lacking
exact prerequisites remain deferred. Source status remains unknown and retained;
the four-ULP clock envelope qualifies numerical audit arithmetic only.

The explicit exploratory x10 screen selects 37,779 occurrences (53.95%); 28,761
(76.13% of that group) meet the disjoint-window relative-power recurrence rule.
Leading families near 11.01, 29.77, 47.78 and 52.78 Hz recur across all 13
observations. Conditional whole-observation rejection costs 63.04%, 75.91%,
26.77% of baseline detector-time at 1100/1400/2000 microns respectively; static
APT-weighted RMS multipliers are 1.608/2.348/1.199. Ten-second native-cell costs
remain almost as high. These cells are hypothetical scan models; actual
native-to-PCA scan bindings are unavailable. Sensitivity is a per-array,
APT-good finite-positive inverse-square proxy with explicit coverage, not a
measurement of PCA or map performance.

Only about 0.1284--0.1285% of x10-active time overlaps prior measured direct
transient support. Noise-screening-required exclusions form the known baseline;
source-bound accepted corpus transient Apply is unavailable, so measured
support overlap is not a claim about full accepted exclusion replay. Nine x10
recurrence targets are unavailable; all activity-dependent support, overlap,
exposure and sensitivity costs carry lower/upper bounds rather than zero fills.

286 channels were selected independently of ranking before measurement; all
39 fixed contacts and the full atlas were inspected, with earlier A--F and
ranked supplements separately labeled. Broad humps expose limitations of the
narrow-line descriptors. A report-only stored-band-power check selects 78
illustrative occurrences and explicitly misses an inspected 30--36 Hz hump;
it is not a total broad-hump census, estimator change or production classifier.
The 17 previously identified detector-health concerns are cheap to reject in
this corpus, but do not establish overall unhealthy-detector prevalence.
Recommendation: prioritize source-preserving recovery assessment for recurring
isolated narrow families, then related multi-line cases. Retain broad examples;
no blanket background rewrite or general broad-spectrum salvage is justified by
this audit. No production flags or recovery treatment are selected.

Measurement source `c155e638c1ca0243689d6859ca87ba628e2ee26a`; final Python
analysis/plot source `35507be810f676966056044ee9409425c85ff211`, tree
`aa9b776ac47ee92a527aea386564161d864cfda7`. Driver/runner/CMake are identical
between them; measurement receipts are not relabeled as Python repair builds.
Independent exact-source review passes with recorded limitations and no remaining
findings. CLI/safety builds, 1094/1094 runnable CTests (1095 registered; one
unchanged disabled), four config modes, 207 baseline tests plus 137 subtests,
ten focused tests and 39 reused-accounting tests pass locally. Failed/pilot
attempts remain preserved. All 44 scientific headers, both previous Python
estimators, governance and prior sealed evidence are unchanged. Actual
AppleClang 21 arm64/Homebrew/cached results are supplemental local evidence.

Evidence/report: `/private/tmp/citlali-rtc-real-data-audit-2026-09-14/REPORT.md`.
Audit seal SHA256:
`6b631e36bb1532c7bf21c3eb51a2395acd7f30de20495f31ba13861321fa286b`.
Source-review SHA256:
`68e9428ade864eab53a9cc865643604880c9c64a9a5feee9d0ce339a9a581d04`.
This documentation-only closure receives its own fresh independent exact-SHA
review, including the final report and post-inspection band-power arithmetic.
The existing RTC handoff records details. The user controls acceptance/push;
eventual canonical admission requires fresh moving-base checks and independent
exact integration-SHA review. No runtime Consider/Apply decision, notch,
filtering/downsampling, outer loop, PTC/AST/CAL/MAP, Unity or production work
is implemented or activated here.


## RTC line-power measurement reviewed component closure — 2026-09-14

Owner-approved TIMESTREAM-SUCCESSOR-RTC-LINE-POWER-001 is implemented and locally
reviewed on `codex/timestream-successor-rtc-line-power-001`, in
`/private/tmp/citlali-timestream-successor-rtc-line-power-001`. Literal published
base is `77cc29503ae54484cb6f128744f7d32aef0dd8f2`. The verified canonical authority
remains `86c20b31f7300ba4063be044380b61cd0baf25eb`; no ancestry integration occurs.

Runtime Learn now measures connected positive excess above the explicitly approved
+/-2-Hz rolling median of the immutable native PSD. It retains exact input/VAL,
source/unknown status and support, full background, finite-bin power, descriptive
extent, contrast and separate edge/neighborhood flags. Named signed-band measures
retain negative residuals independently of discovery. Runtime Consider ranks each
detector/coordinate separately and retains the exact joint transient evidence.
Apply is unchanged. The native intermediate/attempt/VAL interfaces remain available
for later RTC relearning; a future complete plan still replays on original x/r.
No notch, numerical admission threshold, filtering, downsampling, post-PCA/PTC,
AST/CAL/MAP, full-loop or production route is implemented or authorized here.

Tested source `1ab054a40eb45d70dbd4cf571b3c52182fb29686`, tree
`6bcae1ee75e5471d2a50aace8b5746bcb2065b01`, passes 15 focused tests,
1094/1094 runnable CTests (1095 registered; one unchanged disabled), CLI/safety
builds, all four configuration modes and 207 baseline tests plus 137 subtests.
All 1080 prior registrations, 42 scientific headers, both Python estimator sources,
prior evidence and nine cached dependency patches are preserved. The public header
compiles in isolation. Actual AppleClang 21 arm64 C++20/Homebrew/cached results are
supplemental component evidence, not Unity/Spack V2 or production validation.

Independent source review passes with recorded limitations and no remaining
findings. Initial `d83061b1256454bc8f92ce851a305472d9c308c2` had one minor audit-
tolerance finding: a unit-scale absolute floor could miss errors in tiny real PSDs.
The repaired source uses actual-window/peak-PSD scaling and adds an explicit
low-amplitude complete/gap-padded regression. Current arithmetic and all exported
measurement/plot bytes remain unchanged. The initial review and gates are retained.

The bounded 576 null/288 injection/six transient/three Case E profile evaluations
show that the descriptors are insufficient alone for notch admission or benefit.
Strong isolated tones recover about 99--100% of their known estimator band power,
but dense five-tone injections yield only 5--9% discovered excess at +/-2 Hz
because they raise their own background; sensitivity to +/-1/4 Hz is substantial.
Noise-only strongest-region fractions have medians about 13% for short white,
3% for long white and 70% for long sloping records. These are stored-PSD-relative
diagnostic fractions, not probabilities or interference fractions. Case E retains
the roughly 11-Hz feature, but its two windows overlap by 426/488 samples and do
not establish independent persistence. The odd-transform highest-bin underweight
is explicitly audited and retained. No median correction or new policy is selected.

Evidence: `/private/tmp/citlali-rtc-line-power-2026-09-14`, including the numerical
report/plots, exact bindings and independent reports. Source seal SHA256
`0522142e111d5dd66fb92ad77b2c66632e8addc9190d7636abcd5b76e28ae0be`;
source review SHA256
`015aa41becfd860a02405b15fbd1d9eacbd1084870050813ac5058590657b991`.
The existing RTC handoff records the precise owner definitions, measurement results,
reassessment and exclusions. This closure changes only status and that handoff;
source test results are not relabeled as a build of the documentation SHA, which
receives its own independent exact-SHA review. GitHub push remains owner-only.
Eventual canonical admission requires fresh moving-base checks and independent
exact integration-SHA review; local component review does not supply that authority.

## RTC initial native spectral learning reviewed closure — 2026-09-14

Owner-approved TIMESTREAM-SUCCESSOR-RTC-NATIVE-SPECTRAL-LEARN-001 is a locally
reviewed component on `codex/timestream-successor-rtc-native-spectral-learn-001`,
literal published base `5de31ec52cb3b079b22e47fee95b0725662c69a8`. Fresh canonical remains
`86c20b31f7300ba4063be044380b61cd0baf25eb`; no ancestry integration occurs.

Runtime Learn measures original native x/r under the explicit initial-use policy,
producer coordinate validity and exact initial VAL. It retains astronomical signal,
protected/outside/unknown annotations and unaccepted transient candidates. The
existing D2 four-second Hann/50-percent-overlap/two-window measurement conventions
are unchanged, including actual median centering, normalization, arithmetic window
averaging, padding and end anchoring. Each result records the native support used.
Declared-invalid support splits eligible stretches without collapsing time;
unexpected admitted NaN/Inf invalidates the affected coordinate/physical-run and
records input-consistency failure. Good remaining runs may yield explicitly partial
evidence; unavailable evidence does not automatically reject a detector.

Consider retains spectra and exact transient evidence jointly, with per-event
coordinate/run links. It changes no prior decision and admits no treatment. The
initial-only numerical producer is separate from the typed stage/VAL descriptor,
which supports later explicitly bound native intermediate/conditioned identities.
Future numerical producers must retain actual parent values and replacement/support
history. Every revised Apply remains frozen complete-plan replay on the original
admitted pair. No full loop, notch/spike admission, stopping threshold, protected-source
change, conditioned spectrum or production route is implemented by this component.

Tested source `a7cd4f8fabf7c8f83d4f30a392105c6ac94d90ea`, tree
`ea52eaaf87bc3361c4408cfd7f8fdae9daca382d`, passes 22 focused tests,
1079/1079 runnable CTests (1080 registered; one unchanged disabled), CLI and safety
builds, all four configuration modes and 207 baseline tests plus 137 subtests.
All prior 1058 registrations, 41 scientific headers and both Python estimator sources
are preserved. The new header compiles in isolation; golden numerical references
regenerate byte-identically. Exact input/VAL, source retention, declared-invalid and
unexpected-nonfinite cases, insufficient support and unchanged original x/r are tested.

Independent fresh-context exact-source review passes with recorded limitations and
no remaining findings. RTC-NSL-R01 on initial `f45a442b20d8fb0622fe242f1c3d24f8e6af7fa5`
understated cadence scratch storage; the repair accounts for both cadence/median
buffers and releases them before coordinate measurement. Its 10,000-row all-invalid
regression passes independently. This closure changes only status and the existing
handoff; source test results are not relabeled as a build of the documentation SHA.

A three-detector, 1600-row, 128-Hz fixture takes 0.0324197
seconds for 100 spectral Learn calls, excluding upstream transient Learn; it owns
18688 logical output bytes with a 5248-sample
visible numeric scratch bound. This is not observation throughput. Evidence is
`/private/tmp/citlali-rtc-native-spectral-learn-2026-09-14`; source seal SHA256
`db037a411b987ee326d51389c14fbbc500d22cc6fecf3a0d0ebabfc977ebf2cf`; independent source report SHA256
`6f3dcb6e488441ca0dfe6758c6a3f2f346e610b07fb4225af040a559fe22e08c`. Actual AppleClang 21/Homebrew/cached-dependency results are
supplemental, not Unity/Spack V2. Controlled fixtures only; no real-corpus treatment.
The exact docs-only closure receives its own external independent review.

Fresh GitHub refs confirm the same canonical and published donor tips; this spectral
branch is absent remotely. No integration, push, activation or cleanup occurs.
Push remains owner-only. Eventual moving-base admission requires fresh ancestry
checks and independent exact integration-SHA review. The existing RTC handoff
records owner policy, runtime responsibilities, exact evidence and remaining bounds.

## RTC donor-fill component reviewed closure — 2026-09-13

Owner-approved TIMESTREAM-SUCCESSOR-RTC-DONOR-FILL-001 is implemented as a
candidate on `codex/timestream-successor-rtc-donor-fill-001`, based on pushed
closure `d1e9bab76dadded53e8dd107947d508142e2b8ed`. Fresh canonical authority is
`86c20b31f7300ba4063be044380b61cd0baf25eb`; no ancestry integration is performed.
The new worktree is `/private/tmp/citlali-timestream-successor-rtc-donor-fill-001`.
The earlier two decision-note edits are preserved in their original worktree
and copied into this candidate; no unrelated dirt or sealed evidence is changed.

Runtime Learn/background is reused. RTC Consider consumes explicitly selected
event support, exact original VAL, reviewed screening/jump exclusions, original
peer eligibility and caller-bound prior flxscale/resolved-segment/contamination
facts. It freezes eligible/central donor identities and the median samples at
native times. Apply uses the selected target cubic plus donor fluctuations
relative to their end-to-end line, tapered with `16 u^2 (1-u)^2` between clean
bracketing occurrences. Replacements are available only to conditioning,
permanently excluded as independent/map inputs, and create conditioned-r
unavailability; original x/r and retained values remain unchanged.

Missing donors, transfer, background, stable boundaries, prior exclusion or
nonfinite arithmetic leaves an explicit unrepaired excluded gap. Fits that used
newly selected samples or cross resolved target-segment boundaries are not reused.
This implements one bounded fill operation, not automatic spike/optical admission,
a complete RTC route or propagation through not-yet-implemented filters. No
application producer currently supplies the selected-event/factor/segment bindings;
the focused fixtures do so explicitly. No production or real-corpus repair claim.

Tested source `9d3d6a66b2e731e20c01d07d3c9d91ffbbd13db6`, tree
`b1b6ec05259ebdbd56d5c6a1323de71e66960bc2`, passes 22 focused tests,
1057/1057 runnable CTests (1058 registered, one unchanged disabled), all four
configuration modes and 207 baseline tests plus 137 subtests. All prior 1036
registrations and 40 prior headers remain; the new header compiles in isolation.
Independent exact-source review passes with recorded scope/environment limits
and no remaining findings. Its background-contamination finding on initial
`36a9c76b947a467fc9fe471e50f191239acb5530` was repaired and independently
reproduced at the tested source. This closure changes only status and handoff;
it does not relabel source tests as a build of the documentation commit.

The three-detector/eleven-row fixture measures 1000 Consider+Apply operations in
0.0430852 seconds, with 1040 logical plan bytes and 88 numeric output bytes;
Learn is excluded, so no production throughput claim follows. Local AppleClang
21/Homebrew/preserved cached results are supplemental, not Unity/Spack V2
reproduction. Evidence is `/private/tmp/citlali-rtc-donor-fill-2026-09-13`;
source seal SHA256 `d5bc90ea015fc89c6e6766f88b7f9a290b1522403332b33fe3ae7e0df233b5a1`;
independent source report SHA256 `0abefcd52144acc7007c5ef45860351ad44a9f620daed5df33fc3597c1855e0b`.
The exact docs-only closure receives its own independent review externally.
No application producer or automatic event/optical admission is supplied; these
remain prerequisites to exercising real-data treatment. Existing D2/VAL/RTC,
frozen scientific packages, AST/CAL/PTC/MAP and config/route defaults remain.
Fresh remote assessment confirms the same canonical and published transient tips;
the new donor branch is absent remotely. No push, integration, activation or cleanup
is performed. Push remains owner-only; eventual moving-base admission requires
fresh ancestry checks and independent exact integration-SHA review. Detailed
preflight, results and retained limits are in the existing RTC handoff.

## RTC donor-pool and combination owner decisions — 2026-09-13

The owner reports the reviewed transient-exclusion closure
`d1e9bab76dadded53e8dd107947d508142e2b8ed` pushed to
`codex/timestream-successor-rtc-transient-apply-001`; the supplied GitHub output
reports creation of that feature branch. This is an owner-supplied push receipt,
not a fresh remote-ref verification or canonical admission.

The owner has now approved the first isolated-spike donor pool: other eligible,
uncontaminated detectors on the same network at the same native sample time,
excluding failed-screening and protected/unknown-source donors. This supersedes
the donor-pool-pending statements in the earlier closure below. The existing
compatible flxscale transfer, resolved stable-segment, x-only repair and raw-r
preservation requirements continue to apply. This is a partial binding of
SCI-RTC-OWNER-004, not closure of its remaining choices. The owner also approved
the median of eligible donor values after compatible transfer into target raw-x
scale, averaging the two central values for an even count. The owner clarified
that donor values serve only to maintain a continuous stream where needed:
replacements remain flagged and must never enter the map. Numerical filling
must not restore map eligibility; the replacement identity/cause must survive
later transformations. Existing full-support influence requirements remain.
The owner approved using the median with at least one eligible donor and an
explicit unrepaired, excluded gap when none is available. The owner then raised
edge matching: multiplicative transfer and a median alone do not ensure a
continuous join. The owner subsequently approved reusing the target's existing
local cubic background, removing an end-to-end trend from the transferred median
donor segment, and adding its fluctuations with a taper that vanishes in value
and slope at both gap edges. This joins the fitted background without modifying
retained measurements; it does not force equality with noisy neighboring samples
or authorize bridging a true shift or missing boundary. The precise realization,
remaining deterministic/reuse details and exact event/optical admission still
need their implementation binding. See the appended owner-decision record in
the existing RTC event-background handoff. These are working decision notes for the
next increment; no reconstruction code or new reviewed candidate is claimed.

## RTC transient continuation and sequencing — 2026-09-13

Owner directs RTC-first development: transients, line/notch workflow, lowpass,
then downsampling. Final corpus loss measurement and real scan bindings may
wait for preliminary RTC assembly; focused conformance/timing remain active.
For isolated spikes the owner selected donor reconstruction first. The existing
x-only donor/conditioned-r availability contract is preserved; donor selection,
combination, fallback and hard-event/source predicates need their exact bindings.

**TIMESTREAM-SUCCESSOR-RTC-TRANSIENT-APPLY-001** is locally implemented and
independently reviewed at exact `be4d1d4eb921c9a1adb78fb64902715bb6052bd1`, tree
`7aa541da3ac58d3085d685198f57e41d51449d5e`, directly preserving reviewed base
`4d609306c868338e2f5c6b7920b81a4d39ebf967`. Source review passes with recorded
limitations and no findings on all three axes.

The original Learn and all numerical scientific policies are unchanged. RTC
Consider composes the exact original screening decision and reviewed jump plan,
checks common Learn/VAL identity, and freezes their paired exclusion union.
Apply checks input/plan/VAL/ordered-partition identity and withholds excluded or
producer-invalid payloads through its accessor. Raw parents and retained values
are unchanged. Screening failure, coordinate of cause and accepted jump remain
distinct; overlapping reasons count a pair cell once. This completes those two
selected exclusions only, not isolated-spike/donor treatment, a full RTC route,
or any downstream PTC/VAL named-use admission.

All 15 focused tests, isolated public header, 1,035 runnable CTests, four config
modes and 207 baseline-tool tests pass. All 1,021 earlier registrations remain;
15 added, with only the established disabled test unchanged. Tests include
8,800 bitwise source-sample comparisons and physical-run/block/partition
boundaries. Source review independently repeated the focused tests, isolated
header and CLI. The CLI reports `gbe4d1d4eb`; 39 previous scientific headers and
nine cached patches remain unchanged. The first NaN-finiteness fixture failure
is preserved and corrected. Final application/test gates have no unexpected errors.

These are supplemental local AppleClang/Homebrew/cached-dependency results.
No Unity/Spack reproduction, real-corpus exclusion count, donor accuracy or
production performance is claimed. Full CTest took 29.37 seconds. The focused
process took 0.36572 seconds and peak child RSS 10,649,600 bytes; its small
1,000 plan/Apply microtest took about 0.00050 seconds and owned 144 logical bytes.
Apply owns no numeric/state plane. The donor-pool question remains pending;
no silent donor, fallback or event/optical admission choice was made.

[Results](/private/tmp/citlali-rtc-transient-apply-2026-09-13/README.md) and the
existing RTC handoff bind source, gates, owner sequencing and limitations.
Source evidence seal: 136 files, SHA-256
`4735a74e311694f855f10463e7ce4c794419590bdb3ad25dee52cd261e54059b`;
independent source review SHA-256
`878c3f282ee57c795a1146644a27c558a2f893425aaee57db087b1b54609d5b6`.
This documentation-only closure follows the tested source directly and receives
separate exact-SHA review, externally bound without rebuilding at the docs HEAD.

The owned worktree is
`/private/tmp/citlali-timestream-successor-rtc-transient-apply-001`, branch
`codex/timestream-successor-rtc-transient-apply-001`. Fresh preflight canonical
remained `86c20b31f7300ba4063be044380b61cd0baf25eb`. No push or cleanup is needed
to continue locally. The old published RTC tip is 23 commits behind this
increment's literal base; publishing the reviewed descendant is an optional
owner-run checkpoint. Both histories and old worktree/evidence records remain.
No integration, push, activation, production or cleanup occurred. Future
canonical admission still requires moving-base verification and independent
review of the exact integration SHA.

## RTC initial jump admission and exclusion completed locally — 2026-09-13

Owner-approved **TIMESTREAM-SUCCESSOR-RTC-JUMP-APPLY-001** is implemented at exact
`19fa68da7e357b12a5b5193c5764d0970ba8a7cd`, tree
`bd18813c5946d2d4964fb3c2bef9708920eb9771`, directly preserving reviewed closure
`e7ccd3da4bf2ac3412508dd07118f136272655c5`. Independent exact-source/evidence
review passes with recorded limitations and no findings on all three axes.

Outside explicitly protected source regions, final measurements passing the
preserved two-duration >=5 sigma_delta amplitude, same-sign / <=2 sigma_delta
agreement, supported transition/post-level and usable non-recovery checks now
qualify for paired exclusion. Either coordinate can qualify. Every intersected
existing requested PCA scan is selected; three qualifying original groups select
the exact detector occurrence for the observation, counting paired evidence once.
Protected, unknown and unresolved cases remain unavailable under this initial
rule. These empirical checks do not claim independent physical-event truth.

Preserved runtime Learn supplies the measurements. RTC Consider now produces
admission causes and one immutable plan for the selected jump-exclusion operation;
Apply executes it as a mask-aware native paired view with original samples and
producer causes preserved. Exact input, original VAL, complete ordered partitions,
and existing-scan generation/native-support authorities are checked. RTC treatment
facts remain separate from PTC/VAL named-use admission. This is one executable S2
RTC component; no complete RTC/PTC or production-route claim is made.

All 16 new focused tests, both public-header isolation checks, 1,020 runnable
CTests, four configuration modes and 207 baseline tests pass. All 1,005 earlier
registrations remain, plus 16 new; the sole established disabled test is unchanged.
Full Learn/Consider source injections at four brightnesses, alone and with a jump,
preserve 12,800 protected coordinate-sample values bit-for-bit. The CLI reports
`g19fa68da7`. All 37 previously bound scientific headers and nine cached-dependency
patches remain unchanged. Initial build/test setup failures and their bounded
repairs are preserved; final application/test gates have zero unexpected errors.

Focused tests took 0.05176 seconds with whole-process peak child RSS 12,976,128
bytes; Apply owns no duplicate numeric/state plane. Full CTest took 24.37 seconds.
These are supplemental local AppleClang/Homebrew/cached-dependency results, not
Unity/Spack reproduction or production timing/qualification. The saved corpus
still lacks source membership and complete native-to-existing-PCA-scan bindings;
no real-corpus exclusion or loss fraction is claimed. Beam/AST/ALIGN/readout rules
remain preserved; protected optical and unresolved-contamination predicates remain
unselected. No maps, filtering, downsampling, spectra, correction or route activation.

[Implementation results](/private/tmp/citlali-rtc-jump-apply-2026-09-13/README.md)
and the existing RTC handoff bind source, tests and review. The 137-file source
evidence seal has SHA-256
`2fd3f3da49c4094da4d42c5896e55b0183b2f293ab8db22c90697ddfcf780188`;
source review SHA-256 is
`2a8b18a3b0fd9bec40c86a0d8a7a33fbc94a9d7701cfbc525e5f919f84d2d8f4`.
The owned branch is `codex/timestream-successor-rtc-jump-apply-001`, worktree
`/private/tmp/citlali-timestream-successor-rtc-jump-apply-001`. Live preflight
canonical was `86c20b31f7300ba4063be044380b61cd0baf25eb`; both histories remain
preserved. No integration, push, Unity, production or cleanup. The separate
docs-only closure directly follows tested source and requires independent
exact-SHA review, bound externally. Future canonical admission requires fresh
moving-base verification and independent exact integration-SHA review.

## RTC observation recurrence assessment completed locally — 2026-09-13

Owner-approved **RTC-OBSERVATION-RECURRENCE-001** is implemented at exact
`71ea2580df0129ae41ddcce4779a9b08727f540e`, tree
`14639acfbb488a4581a6348f4eb4d8db207ba688`, preserving literal accepted census
closure `4eb5de86ce3f4fe071053e0c2381bf77fdc14e1c`. This local evidence
consumer summarizes the sealed runtime Learn/Consider census; it selects no
runtime exclusion threshold, Consider plan or Apply operation. Original groups,
D2/VAL, scientific methods and the 143-file/13-observation cohort remain unchanged.

All 71,734 detector occurrences and 242,014 original groups reconcile. Initial
eligible exposure remains 17,216,191,725,568 microseconds across 70,024 records.
The 8,389 groups with retained transition evidence still count paired x/r once.
Whole-observation cuts at >=2/3/5/10 such groups would discard respectively
3.93448/3.06864/1.90358/0.87404% of initial detector-time. These are conditional
measurement groups, not independently accepted physical events.

Exploratory joint sensitivity uses group rates per eligible minute and four
equal elapsed-time quarters, which are not processing scans. At >=3 groups,
>=0.5 groups/minute and >=3 occupied quarters, 296 detector-observation records
represent 0.829318% of initial exposure; rates >=1 or >=2 with the same other
settings select 246/225 records and 0.467997/0.316362%. These coordinates are
not recommended or selected scientific defaults. Recovery, unresolved and
review-only health concerns remain separate; all 17 existing health concerns
have zero retained transition groups. No permanent detector identity is inferred.

Read-only scan investigation recovered 124 bounded native scan summaries in
each of Science 152390/152392, including alignment/observation binding digests,
RTC interval-authority names and PTC counts. The 11 short-observation records
declare native-cohort provenance unavailable. Pointing NetCDF scan indices
refer to output timebases; saved log matrices are abbreviated. Exact native
intervals and per-network native-to-processing relations are still missing, so
full-scan costs and incremental loss beyond scan-by-scan treatment remain null.
This is a missing explicit binding, not an unresolved scientific scan-selection
rule: every intersected existing scan remains the accepted policy.

Fresh 18 recurrence tests and 21 existing census-consumer tests pass. The
full-corpus accounting run and replay reproduce nine scientific artifacts
byte-for-byte; all 66 inspected metadata/log/NetCDF files reverify. Both plots
are inspected. Local runs took 20.340 and 12.454 seconds with peak whole-process
RSS 780,009,472 and 777,846,784 bytes. Initial metadata-guard failure is preserved
with its bounded repair; final accounting reports zero unexpected errors.
Independent exact-source/evidence review: PASS with recorded limitations and no findings.
No C++ or Spack build, Unity campaign, event reanalysis or map processing occurs.

[Assessment and plots](/private/tmp/citlali-rtc-observation-recurrence-2026-09-13/run-02/README.md)
bind the source and output manifest SHA-256
`3126f56626846290d9e914f8d2f8317e380b111a99d8287f7e8d5c4a87f7a26f`.
The existing RTC handoff records preflight, reassessment and full conformance.
The same owned branch remains `codex/rtc-disturbance-burden-census-001` in
`/private/tmp/citlali-rtc-disturbance-burden-census-001`. Live preflight canonical
was `86c20b31f7300ba4063be044380b61cd0baf25eb`; this evidence lane remains local.
The docs-only closure must directly follow tested source and receive independent
exact-SHA review, bound externally. No threshold selection, flags, correction,
activation, integration, push, new data or cleanup. Future canonical admission
requires fresh moving-base verification and independent exact integration-SHA review.

## RTC native disturbance-burden census completed locally — 2026-09-13

Owner-approved **RTC-DISTURBANCE-BURDEN-CENSUS-001** is implemented at exact
`5973de4eb696ad211be4eceeeabcc20e25435b6f`, tree
`ccdd4a8d1edca3c6c2b64c46d01ec392fe8a07f8`, preserving literal reviewed
RTC closure `8fff882dd0e8891512b01e6065cdb442981b1e5d` and original producer
source `81a35ced25d45eeccafabc3243b5aa3010893625`. The bounded Python tool
consumes preserved runtime Learn evidence and Consider dispositions; it creates
engineering accounting artifacts, not a runtime plan or Apply operation.
D2/VAL, detector/event methods, thresholds, grouping, single reassessment,
source protection, spectra and all runtime/scientific contracts are unchanged.

Across the same 143 eligible network files / 13 observations, the fixed initial
producer/VAL paired denominator is 17,216,191,725,568 microseconds, or 4,782.275
**detector-hours**. It contains 70,024 initially eligible detector streams;
1,710 initial exclusions represent 107.692 detector-hours. All x/r and event
support overlaps are unioned. The 155 deferred entries retain unavailable
exposure. Failures and unresolved extents do not shrink the denominator.

Available direct support occupies **0.1282264%** of initial detector-time:
transition support 0.0035881%, bounded finite recoveries 0.1249041%, with overlap.
Original fitting exclusions occupy 0.3103354%, and direct-plus-candidate-edge
sensitivity 0.1633147%; neither is a physical-extent or treatment-policy claim.
Final retained measurements reconcile to 11,150 coordinates in 8,389 original
groups. There are 75,745 unresolved groups in 7,020 detector streams; those
streams represent 14.92746% of initial exposure, not measured disturbance
extent. Three producer refinement-limit causes persist, and 703 reassessed
recoveries lack exported new extents. No old bounds or zero-duration substitutes
fill those unavailable results.

The highest-burden 5% of eligible detector streams carry 74.77575% of available
direct support. Native duration/guard sensitivity and coordinate amplitude/
transition-duration distributions are reported with their conditional meanings.
No network file or acquisition ScanNum substitutes for a processing scan.
Full detector-scan rejection, longest/all segments per scan, releveling costs
and cross-network concurrency remain unavailable pending exact scan/clock
relations. The settled full-affected-detector/full-intersected-existing-PCA-scan
level-0 policy remains preserved; segmentation and releveling are not selected.

Fresh 21/21 analytical tests and all-corpus exposure/population/hierarchy/
concurrency gates pass. Independent exact-source/evidence review passes with
recorded limitations and no remaining findings. Review repaired two omitted
unresolved group causes without changing footprints, detector exposure or
runtime evidence. Initial-source full replay has 152 byte-identical artifacts;
the final repair preserves 149 timing/interval/metadata/original-plot artifacts,
all 71,734 detector support records and every original coordinate event field.
Four figures are inspected. Maximum endpoint rounding is 0.0078125 microseconds
under the declared integer-microsecond accounting representation.

Final local Python accounting took 67.184 seconds, whole-process peak RSS
293,289,984 bytes. Prior 1,004 CTests, 33 RTC tests, four config modes and 207
baseline tests remain inherited from unchanged C++; they are not rerun or
claimed as new gates. This is local Python evidence, not a Unity/Spack,
production-performance or end-to-end scientific acceptance result.

[Report and four plots](/private/tmp/citlali-rtc-disturbance-burden-2026-09-13/census-02/README.md) and the existing RTC handoff bind the
source, environment and 158-file output manifest (SHA-256 `e8156f63a96b21f045e571ff784d1c246994acd83f8e1cf0647e4c4ef33b95b4`).
The source review is `/private/tmp/citlali-rtc-disturbance-burden-2026-09-13/review-source.md` (SHA-256 `659b7f01e859aee62f594b50a9610117b83576c2272666db9d7890d7c275924f`).
The owned branch is `codex/rtc-disturbance-burden-census-001`, worktree
`/private/tmp/citlali-rtc-disturbance-burden-census-001`. Live preflight canonical
was `86c20b31f7300ba4063be044380b61cd0baf25eb`; no canonical admission occurs.
A separate two-document closure must directly follow the tested source and
receive independent exact-SHA review, bound externally after commit. Future
admission requires fresh moving-base verification and exact integration review.
No integration, push, cleanup, Unity access, new data, maps, activation, science
flags, correction, filtering, spectra or subsequent runtime work occurs.

## RTC plateau-boundary implementation completed locally — 2026-09-12

The owner-approved rule is implemented at exact `81a35ced25d45eeccafabc3243b5aa3010893625`,
tree `cf70c8b7f35c825f85ca37260026ba0299bb9802`, directly preserving reviewed
closure `bed75cd828a2db9655f311545cc739c0cd3b32c6`. Within an original group,
runtime Learn keeps nearby edges unresolved until original samples confirm the
fitted post-jump level for 50 ms within ±4 frozen residual sigma. Original edge
cells cannot certify that plateau. Later members retain their guards, and a
later guard overlapping the first selected evidence withholds the measurement.
Existing Consider consumes this coordinate-local evidence under the unchanged
single-reassessment limit. Original candidates, grouping, fits, scale roles,
thresholds and D2/VAL remain preserved. No runtime Apply plan is produced.

Across the same 143 eligible files, final conditional coordinate measurements
increase from 9,667 to 11,150: 9,656 retained by both, 1,494 gained and 11 lost.
This recovers 1,091 of the 1,170 preceding guard-conflict losses and preserves
1,746 of the 1,757 preceding gains. The 11 new losses follow unchanged fitting
support (seven), offset consistency (two) or remaining overlap (two) checks.
Initial bounds change from 10,318 to 12,219; paired refits from 1,314 to 2,030.
These are conditional measurement outcomes, not accepted physical events or
truth-accuracy rates. Some retained bounds still accompany multiple levels
and substantial background residuals.

All 1,004 runnable local CTests, 33 focused tests, four config modes and 207
baseline-tool tests pass. Fixed injections retain 15/24 jump coordinates,
unchanged from the onset control; all six gradual-ramp misses remain explicit.
All 14,164 available native bounds, 184 selected coordinate/version sample
records and 50 selected first-post confirmations pass their audits. The 46
comparison figures are inspected. All 858 earlier output files, 143 sample
exports and two injection backgrounds remain byte-identical. Independent
exact-source/evidence review passes with recorded limitations and no findings.

The whole transition/reassessment chain costs 2.451023 seconds, 0.135191% of
preceding input/numerical work in this local run. This is supplemental
AppleClang/cached-dependency evidence; concurrent work prevents a controlled
speed comparison, and peak whole-process RSS (4.970 GiB) is not added memory.
The same 155 missing-binding inputs remain deferred. Source protection, spectra,
physical-event admission and real scan relations retain their existing limits.

[Results, timing and plots](/private/tmp/citlali-rtc-jump-guard-boundary-2026-09-12/README.md)
and the existing RTC handoff bind the tested source, sealed evidence and review.
The engineering conformance workflow is separate from the runtime Learn and
Consider responsibilities implemented above. A separate two-document closure
must have the tested source as its direct parent and receive fresh independent
exact-SHA review; its identity and verdict are recorded externally after review. This
completes the bounded implementation for owner acceptance. Future canonical
admission must freshly verify moving ancestry and review the exact integration
SHA. No integration, push, activation, flags, correction, filtering, spectral
work, MAP/CAL/PTC/AST, Unity access, new data, production or cleanup occurs.

## RTC onset-support full-corpus test completed locally — 2026-09-12

The unchanged reviewed onset method has now run on all 143 eligible network
files: 13 observations, 71,734 channel timestreams and 2,148,911,461 paired
samples. Exact run source `e83815a91fc87d658fd63f1da40ecac82d602105`, tree
`6d91ff288f53ce5c65e8bb0ca2211af32eeccf09`, directly preserves reviewed
closure `f0deca48083d6b7a20931a1aa09d4b706063dd8c`. All scientific headers,
contracts, tests and C++ diagnostic code remain unchanged. Only the inert
Python census checks and existing documentation changed for this work order.

Final conditional coordinate measurements change from 9,100 to 9,667:
7,910 retained by both, 1,757 gained and 1,190 lost. Of the gains, 1,350 recover
former fitting-support failures and 329 recover missing post confirmations.
Of the losses, 1,170 arise from competing neighbor exclusions, 19 lose an
earlier partner-refit opportunity and one lacks post confirmation. Initial
bounds decrease from 11,830 to 10,318; paired refits decrease from 3,226 to
1,314. Natural-data retention is not physical-event truth. The full corpus
shows both benefits and losses that the prior 20-case injection trial did not.

All 858 pre-transition output files, 143 original-sample exports and two
injection backgrounds match the control. All-event support/decision audits,
11,693 available onset-bound checks, deterministic selected replay and 152
coordinate/version sample checks pass. The 38 final figures are inspected.
Prior 1,002 runnable CTests, four config modes and 207 baseline tests remain
inherited from unchanged reviewed science; they were not rerun at this source.
Fresh independent exact-source/evidence review passes with recorded limitations
and no findings.

Transition plus reassessment work costs 1.793314 seconds, 0.095002% of preceding
input/numerical work. Whole-process peak RSS is 4.981 GiB; neither this nor
prior-run wall-time differences measure incremental production performance.
This is supplemental local AppleClang/cached-dependency evidence. The same 155
missing-binding inventory entries remain deferred. All 196 onset-trial and
2,281 preceding reassessment evidence files remain preserved.

[Full comparison, timing and plots](/private/tmp/citlali-rtc-jump-onset-corpus-2026-09-12/README.md)
and the existing RTC handoff bind the evidence. Runtime Learn produces
conditional onset evidence; unchanged Consider audits support and permits at
most one reassessment. Engineering review of the corpus is separate from those
runtime responsibilities. No Apply plan is produced.

Recommend reviewing the nearby-edge guard tradeoff before promoting this rule
unchanged; no replacement edge policy is selected here. This closes the
authorized test, not a scientific-policy or production admission. The exact
documentation closure and its fresh independent review are recorded externally
after review. No canonical integration, route activation, flags, correction,
spectral work, MAP, agent push or cleanup occurs.

## RTC onset-support trial completed locally — 2026-09-12

The bounded owner-approved trial is committed at exact
`d929070dbdfb8d8262bad109126d000b5c941462`, tree
`10a02bdb8ff39a7f647eed13d14a5b288a4a1dd0`, with reviewed diagnosis closure
`019a0ee3fe710c1a62da3107286cf3c92794a5ca` as direct parent/literal base.
Runtime RTC Learn anchors the conditional onset bound to seed-connected native
candidate edge cells; disconnected later members keep their existing masks.
Existing Consider consumes that evidence under the same single-reassessment
limit. Original candidate finding/grouping, fits, scale roles, contexts and
thresholds are unchanged; no runtime Apply plan is produced.

The same 20 fixed trials retain 15/24 injected-jump coordinate measurements,
compared with 9/24 for the preserved control: six gained, zero lost. Candidate
detection remains 18/24. All six gains are x/r for three injections on the
152385/network 4/channel 61 background. Its sharp transition now spans three
native cells (24.576 ms), versus 0.852 seconds; the short fit keeps 104 post
samples, or 89 with a neighboring spike, instead of 20. Three detected x cases
on the other real background remain unresolved, and all six twelve-cell ramp
misses stay in the denominator. Synthetic no-jump/spike/pulse controls retain
zero persistent-jump measurements in eight coordinate cases.

All 1,002 runnable local CTests, 31 focused transition/reassessment tests, four
config modes and 207 baseline-tool tests pass. Independent fresh-context
exact-source/evidence review passes with recorded limitations and no findings.
All 194 predecessor evidence files and both control binaries are preserved;
37 other timestream headers and frozen contracts remain unchanged. The fixed
replay is deterministic. Local evidence is supplemental; concurrent diagnostic
process timings do not measure incremental processing cost. No full-corpus
rerun or Unity/Spack/production qualification is claimed.

[Trial results and four inspected figures](/private/tmp/citlali-rtc-jump-onset-trial-2026-09-12/report-final-01/README.md)
and the existing RTC handoff bind the evidence and limitations. The separate
documentation closure must have this tested source as its direct parent; its
exact identity and fresh independent review are recorded externally after review.
Ready for owner acceptance of this bounded trial. Canonical admission, route
activation, flags, correction, spectral work and subsequent increments remain
outside it; no agent push or cleanup occurs.

## RTC jump-loss diagnosis completed locally — 2026-09-11

The bounded diagnosis is committed at exact `8ef77477823a5393f9cc7860d8f963509aee0fc8`, tree
`5d6d10ac9ef5d0068898ad3f0053f7e559062fc2`, directly preserving closure
`8a66bc0203383995a2e6bdcf4261245003a20237` and its tested single-pass method.
Production headers, frozen contracts and runtime Learn/Consider ownership are
unchanged. Truth exclusions and supplied-location probes remain test-only; no
runtime Apply plan, flags or corrections are produced.

Saved 143-file results reconcile 11,830 original coordinate measurements into
7,809 retained without refitting, 1,263 retained after refitting and 2,758
unresolved. The 3,226 paired refit requests are counted separately. Mutually
exclusive loss causes include 1,994 insufficient-support cases and 343 short/long
offset disagreements. Losses span 1,039 observation/network/channel combinations;
none came from a stream with a saved health concern, which is not a health
certification. The corpus was not rerun.

Twenty fixed targeted trials preserve all 18 preceding outputs byte-for-byte.
A failed sharp injection is grouped with later edges, yielding a 0.851968-second
bound and leaving only 20 short-fit post samples against the required 64.
Known-support fitting restores 111 samples and passes the existing offset checks,
but the unchanged wide-bound overlap rule still withholds final retention.
A separate x-coordinate consistency failure remains visible. All 24 injected-jump
coordinate cases, including six twelve-cell-ramp candidate misses, remain in the
end-to-end denominator; known-location downstream probes do not repair detection.
The selected sigma_delta remains a fixed empirical comparison tolerance, not a
refitted-offset standard error.

All 1,000 runnable local CTests, 102 focused tests, four config modes and 207
baseline-tool tests pass. Independent exact-source/evidence review passes with
recorded limitations and no findings; all 2,281 sealed control files and three
control binaries are preserved. This is supplemental local evidence, with no
Unity/Spack or production qualification. [Compact report and four figures](/private/tmp/citlali-rtc-jump-loss-diagnosis-2026-09-11/report-final-01/README.md).

Recommend one next change for owner consideration: keep later grouped candidate
edges from forcing stable post-jump data into the onset transition. This is not
implemented or an authorization for a new classifier, threshold, iterative pass,
candidate policy, flags, spectra, MAP, route or production work. The existing RTC
handoff binds results and limitations; the documentation closure and its required
fresh exact-SHA review are recorded externally after review. No canonical
admission, agent push or cleanup occurs. Ready for owner acceptance.

## RTC single support reassessment completed locally — 2026-09-11

The owner-approved one-pass support reassessment is implemented on exact
`aaa86ea1b006cb11aa740adce2429375b13e5026`, tree `0cceff728976b7ee8ced918ab49d91460105482c`, directly preserving
reviewed control closure `6de4d5914c3598eb2d93f22b0bdc0aa32d9ee97f`. Runtime Learn/Consider
products recover actual fit support, request one paired-mask refit, freeze the
existing scale roles and remeasure under unchanged 4-sigma/50-ms conditions.
No runtime Apply plan or automatic flags are produced.

All 143 inputs complete and all 1,001 prior scientific outputs are byte-identical.
Of 4,464 brackets outside the original fitting exclusion, 3,785 overlap their own
primary fitting samples and 679 do not. One paired refit is requested for 3,226
candidate detector groups. Of 11,830 original coordinate measurements, 7,809 need
no refit and 1,263 remain measured after refitting; 2,758 remain unresolved.
Another 28 partner-coordinate measurements become available, separately counted.
These are numerical evidence records, not accepted physical-event counts.

The A-F controls plus 24 fixed distinct groups across all 13 observations have
original-sample, support, residual and confirmation audits. Eighteen fixed
candidate-through-transition injection trials retain gradual 12-cell misses and
sharp/finite steps whose original brackets do not survive reassessment on one
real background. No thresholds
were tuned. Real detector-scan assignments remain unavailable without an accepted
native-to-existing-scan timing relation; four controlled boundary fixtures verify
intersection arithmetic only. Protection, harmfulness, event identity and timing
uncertainty remain separate admission requirements.

All 1,000 runnable local CTests (10 new focused tests), isolated-header compilation,
four config modes and 207 baseline-tool tests pass. Independent exact-source and
full-evidence reviews pass with recorded limitations and no remaining findings. New
numerical work costs 2.267549 seconds (0.125414% of preceding stages), including
2.045850 seconds of refitting; additional diagnostic output costs 0.411774 seconds.
Peak whole-process RSS is 4.976 GiB, not incremental memory. This is the recorded
supplemental local AppleClang/cached-dependency realization, not Unity/Spack or
production. Prior source/evidence remains preserved.

[Results and 30 detail plots](/private/tmp/citlali-rtc-jump-reassessment-2026-09-11/README.md) and the existing RTC work order
bind exact source and evidence. The documentation closure's exact identity and
independent review are recorded externally in `completion.json`. Ready for owner
acceptance; no canonical admission, route activation, agent push or later work.

## RTC jump transition implementation and measurement — 2026-09-10

The owner-approved transition learner is implemented on exact
`14c93a4ad4793a554eb98360c7dd9fe9aabe59e7`, tree
`bddc3b6325ea2da57735188c382f5189e03bb8f8`. Explicit runtime Consider requests
original-sample Learn evidence using the unchanged primary cubic/offset and
inclusive +/-4 frozen residual-sigma agreement for 50 ms. Half-open numerical
bounds retain native/VAL identity, separate x/r support and explicit limitations.
Physical-event identity, timing uncertainty, complete admission, scan binding
and Apply remain separate; no full-scan flag is executed.

The same 143 files, 71,734 channel timestreams and 2,148,911,461 sample pairs
complete; all 858 preceding output files are byte-identical. Of 12,815 requested
coordinate assessments, 11,830 have measured conditional brackets;
985 remain unavailable. D has the same three-cell bracket in x/r,
24.576 ms under the provisional native timing assumption. A-F original decisions
remain unchanged. These are evidence records, not accepted physical-event counts.

All 990 runnable local CTests (19 new focused tests), isolated-header compilation,
four config modes and 207 baseline-tool tests pass under the recorded exact-source
and repair scopes. Independent source and evidence reviews pass with recorded
limitations and no remaining findings. Prior D2/VAL/native/RTC science is preserved.
New request/Learn work totals 0.134634 seconds, 0.007593% of
preceding driver stages; new diagnostic output costs 0.699774 seconds.
Peak whole-process RSS is 4.973 GiB, not incremental memory.
These are local Apple M4 Pro/AppleClang measurements, not production or Unity.

[Results, A-F figures and timing](/private/tmp/citlali-rtc-jump-transition-2026-09-10/README.md)
and the completion entry in the existing RTC work order bind exact source and
sealed evidence. The documentation closure's exact identity/review and final
manifest are recorded externally in `completion.json`. Ready for owner acceptance;
no canonical admission, route activation, agent push or cleanup occurs.

## RTC level-0 scan intersection rule selected — 2026-09-10

The owner reports the push and approves the starting recommendation: exclude
the affected detector from every existing scan intersected by an accepted
conservative physical transition bound. A transition spanning a scan boundary
therefore selects both scans; preserve the shared scan definitions and configured
PCA rank. This selects treatment extent for an accepted event, not a new event
admission rule or permission to flag a candidate automatically.

Read-only live GitHub verification finds the RTC module branch at exact closure
`d1ed875f7aa3ccbadbe783b571f635d7ba96b2e4` and canonical at unchanged
`86c20b31f7300ba4063be044380b61cd0baf25eb`. The pushed closure preserves tested
implementation `0d04f442f70fb221694355cba20c301bccb1008c` and its reviewed local
timing/census evidence. Publication does not imply canonical admission.

The [decision in the existing RTC work order](../handoff/TIMESTREAM_SUCCESSOR_RTC_EVENT_BACKGROUND_001_2026-09-08.md#owner-decision-every-scan-intersected-by-an-accepted-transition-bound--2026-09-10)
records the remaining narrow prerequisite: the physical transition-bounding
method and its support/uncertainty binding to native pair cells and existing
scans, required by SCI-RTC REQ-094/096. The settled half-open interval convention
from SCI-RTC notation and SCI-ALIGN REQ-031/053 remains unchanged.
The current +/-50 ms fitting exclusion is not an accepted physical bound.
Runtime Learn must produce that evidence, Consider must resolve accepted events
and their scan-use consequences under the named RTC/PTC/VAL owners, and Apply
must consume the completed plan. Existing amplitude/consistency predicates,
source-protection requirements and hard-class pair-union policy stay intact.
This is a documentation receipt; no application code or sealed evidence changes.

## RTC jump consistency implementation and timing — 2026-09-10

The owner-approved fixed consistency check is implemented in explicit RTC
Learn/Consider products on exact `0d04f442f70fb221694355cba20c301bccb1008c`,
tree `a75ba2e8a955a0f7500ebdc0bc00fa4b1bad4648`. The original two-second fit and
all accepted native/D2/VAL/spike/background/assessment science remain intact.
The same 143 files, 71,734 channel timestreams and 2,148,911,461 original sample
pairs pass; all 715 earlier output files are byte-identical. All 971 runnable
local CTests (16 new focused tests), four config modes and 207 baseline-tool
tests pass. Independent exact-source and final evidence reviews pass with
recorded limitations and no remaining findings.

New numerical work takes 6.533 seconds across the corpus: 0.445% of the existing
1,469.529-second event assessment, or 0.370% of all original driver stages.
Additional diagnostic output costs 0.866 seconds. The largest per-network
relative increment is 1.628%; largest absolute increment is 1.251 seconds.
Peak whole-process RSS is 4.977 GiB; shorter-fit support reaches 244 rows.
These are local Apple M4 Pro/AppleClang 21 measurements, not production RTC/PTC
or a Unity gate. [Timing, counts and A-F figures](/private/tmp/citlali-rtc-jump-consistency-2026-09-10/README.md)
and the completion record in the
[existing RTC work order](../handoff/TIMESTREAM_SUCCESSOR_RTC_EVENT_BACKGROUND_001_2026-09-08.md)
bind the tested source and sealed evidence. The documentation closure's exact
identity/review is recorded externally in `completion.json` at that evidence root.

D passes the selected fitted-offset consistency check in both coordinates;
B's x offset fails agreement across the two windows. These are bounded
predicates, not complete hard-event admission. No full-scan flag is executed:
source protection, complete event admission and exact scan binding remain
required. Spectra remain owner-deferred. No canonical admission, push or route
activation occurs; this module result is ready for owner acceptance.

## RTC jump amplitude rule selected — 2026-09-10

The owner approved the initial jump-amplitude cut
`abs(fitted additive offset) >= 5 * sigma_delta`, reusing the candidate's
existing detector/coordinate first-difference noise scale from its exact
ten-second block. The [existing RTC work order](../handoff/TIMESTREAM_SUCCESSOR_RTC_EVENT_BACKGROUND_001_2026-09-08.md#owner-decision-initial-5-sigma-jump-amplitude-cut--2026-09-10)
records the definition and limits. This is an empirical amplitude criterion,
not fitted-offset significance or permission to reject on amplitude alone.
Persistent-shift/background-adequacy admission, required source protection and
exact event-to-scan binding remain prerequisites for the selected full-scan
detector treatment. This receipt changes documentation only.

## RTC level-0 jump treatment selected — 2026-09-09

The owner selected full-existing-scan flagging of the detector with a confirmed
level jump as the level-0 treatment. Preserve the shared PCA scan and configured
mode count; detector-local event windows do not create shorter PCA scans.
The [existing RTC work order](../handoff/TIMESTREAM_SUCCESSOR_RTC_EVENT_BACKGROUND_001_2026-09-08.md#owner-decision-level-0-full-scan-detector-flagging--2026-09-09)
records the decision, ownership, and remaining implementation prerequisites.
This selects treatment, not a jump-acceptance threshold or executable rejection.
The next decision is sufficient event evidence to justify detector-scan loss;
accurate offset recovery is not a prerequisite for this level-0 treatment.
Accepted code and sealed census evidence are unchanged. No PTC implementation,
route activation, integration, or push follows from this documentation receipt.

## RTC event assessment and same-corpus rerun — 2026-09-09

The owner approved the A–F continuation in the existing
[RTC work order](../handoff/TIMESTREAM_SUCCESSOR_RTC_EVENT_BACKGROUND_001_2026-09-08.md).
New RTC Learn/Consider evidence implements multiple paired fitting exclusions,
bounded recovery and event membership, per-candidate same-network context, and
the explicit observation-time health review rule. Accepted native/D2/VAL/spike
and original joint-fit code remains unchanged. The owner explicitly deferred
native spectral context for this rerun. No hard pathology, numerical correction,
Apply route or automatic scientific rejection is claimed.

Exact implementation `17c1bf0e6a33648d2ea0aede03fa111012ad4bed` passes
independent three-axis source review with no remaining findings, 955/955 runnable
local CTests (23 new focused tests; one established disabled test), four config
modes, and 207 baseline-tool tests / 137 subtests. The same **143/143 files,
71,734 channel timestreams in 13 observations, and 2,148,911,461 original sample
pairs** complete. All 910,241 original candidate identities/rows/scores, input
digests, original screening decisions, and A–F sample windows reconcile exactly.

The 242,014 grouped review assessments include 123,715 measured returns, 28,704
persistent/compound unresolved cases, 51,386 unavailable backgrounds, and 38,209
with no resolved excursion. Three retain an explicit numerical refinement limit.
These are not accepted physical event counts. The trial health rule raises 17
channel-observation concerns: five with clear APT quality, one already flagged,
and eleven with unavailable quality fields; all retain valid Tune flags. F's r
coordinate satisfies both trial conditions in all 124 complete ten-second blocks.

[Results, A–F figures, and health records](/private/tmp/citlali-rtc-event-assessment-2026-09-09/README.md)
are bound by the completion entry in the existing work order and the sealed
external evidence. The serialized census took 30.89 minutes, peak 4.98 GiB.
Local AppleClang/Homebrew/cached-dependency results are supplemental; no new
representative Spack/Unity gate or owner acceptance is implied. Fourteen other
observations still lack required detector-binding manifests and remain untested.

Canonical was reverified at `86c20b31f7300ba4063be044380b61cd0baf25eb`;
its later changes are documentation only. The module continues from literal
`be5636087af3c662655779eb99a032156799f04b`, preserving both histories for later
independent exact-admission review. This documentation receipt's exact review
and final seal are recorded externally. No integration, push, production or
cleanup occurs in this continuation.

## RTC real-timestream census completed — 2026-09-09

Owner-requested census source `bff55895310c415a2924273514146cee3c9ad30c`
completed all **143/143 network invocations**, **71,734 channel timestreams in
13 observations**, and **2,148,911,461 original x/r sample pairs** locally.
The 910,241 candidate edges seed separate x/r fitting attempts; they are not
physical event counts or a measured affected-data fraction. Numerical fits are
available for 130,791 x and 338,458 r attempts; nearby candidates in fitting
flanks account for 775,929 x and 568,299 r unavailable attempts. Insufficient
support and explicit iteration limits account for the remainder.
The census preserves original scientific implementation and accepted D2/VAL/RTC
bytes, with 83/83 focused regressions and independent source review passing.
The full [results and figures](/private/tmp/citlali-rtc-event-census-2026-09-09/report/README.md)
and exact source/input/executable checks remain externally bound. Fourteen
other discovered observations lack required local detector-binding manifests
and are explicitly untested. This documentation receipt's exact review and
completion seal are recorded externally; no new scientific policy, acceptance,
canonical admission, push, Apply or activation is implied.


## RTC real-timestream census continuation — 2026-09-09

The owner requests a broad census using the current RTC event-background
implementation before deciding acceptance. The bounded continuation in
[the existing work order](../handoff/TIMESTREAM_SUCCESSOR_RTC_EVENT_BACKGROUND_001_2026-09-08.md)
adds an inert raw/Tune/compact-v2 test driver and local runner, preserving every
scientific application header and the reviewed implementation/Unity receipt.
Initial real-input execution and 83 focused successor tests pass locally;
input-mismatch/output-preservation checks pass. The local corpus contains
27 observations; 13 have detector-binding bundles for strict input verification.
Complete census counts, input/executable/source hashes, failures, time/memory,
figures and exact candidate review are bound in the external completion evidence
under `/private/tmp/citlali-rtc-event-census-2026-09-09`.
This is descriptive Learn/Consider evidence; hard classification and Apply,
owner acceptance, canonical integration, push and activation remain pending.


## RTC Event Background Unity Gate Passed — 2026-09-09 UTC receipt

Owner-supplied job **64109974** passes the representative GCC13/Spack gate for
exact implementation `d73a33a81dbe45ef2f478ca212ebf93d481ef7b4`: **932/932 runnable
and 83/83 focused tests**, matching CLI/source/tree, clean pinned dependencies,
21 successful checksum checks and zero-byte stderr. The
[receipt](../handoff/TIMESTREAM_SUCCESSOR_RTC_EVENT_BACKGROUND_UNITY_RECEIPT_2026-09-09.md)
preserves exact identities, evidence limitations and prior passing source review.
Owner acceptance and canonical admission remain pending. Live canonical has
advanced to `3efd079bb5c28f28f6f2d49296a29e966bde050b` through documentation-only
work; admission must preserve both histories and receive exact-merge review.
No source change, push, activation or further scientific decision occurs here.

## 2026-09-08 RTC Event Background Learn Candidate

The owner selected the joint cubic versus cubic-plus-additive-offset method
and authorized this next bounded S2 implementation. The
[work order and recovered decisions](../handoff/TIMESTREAM_SUCCESSOR_RTC_EVENT_BACKGROUND_001_2026-09-08.md)
implement RTC-owned original-pair background-fit evidence and bounded Consider
constraints on canonical base `b675bb64a7054f7b24403c79898965e8765cfd02`.
Accepted D2, VAL and RTC spike Learn, including its original screening
consequences, are preserved. No complete event classification or Apply
correction is claimed: offset uncertainty/significance, fit adequacy, trial
exclusion containment, completed recovery and protected optical predicates
remain explicit prerequisites.

Local supplemental AppleClang/Homebrew gates pass: 16 new tests, 83 focused
successor tests, 932/932 runnable CTest tests, four config modes and 207 baseline
tool tests. One established MapFitterLifecycle test remains disabled. The
actual cached dependency dirt is disclosed in the work order/evidence; these
results do not substitute for a new exact-source GCC13/Spack Unity gate.
Independent exact-SHA review, owner-run Unity evidence, acceptance and canonical
admission remain pending. No push, route activation, map comparison, downstream
implementation or cleanup is authorized by this candidate. Historical records
below preserve their original scope and identities.

## MAP contractual activation — 2026-09-09

The owner approved the exact registered MAP/VAL r0.4 generation for contractual
evaluation. [The activation record](scientific_contracts/acceptance/SCI_MAP_PROFILE_ACTIVATION_2026-09-09/ACTIVATION_RECORD.md)
binds the approval, passed post-owner review and canonical-effect condition:
after exact merge review and actual canonical incorporation, the existing
occurrence/coadd policies are active for evaluation under their unchanged
six-role rules. Object facts and verified decision artifacts remain required;
activation creates no object admission or map. Stronger companions, coadd and
FRUIT are not base-observation prerequisites. Application work, numerical
execution and production remain separately gated; NOI stays paused here.
Earlier unavailable/pending labels below are historical for this generation.


## Current MAP profile registration and source binding — 2026-09-08

The owner approved the exact r0.4 profiles, five final generation identities,
and paired bindings. [The admission record](scientific_contracts/acceptance/SCI_MAP_PROFILE_ADMISSION_2026-09-08/REGISTRATION_AND_SOURCE_BINDING.md)
records the passed post-owner review and the canonical-effect condition:
after exact merge review and actual canonical incorporation, this generation
is registered and formally source-bound, with activation/evaluability still
unavailable. The external completion receipt records the actual merge and
canonical advance. Earlier proposal/pending labels below are historical.
All prior science and accepted bytes remain exact. No application work or
qualification occurs; NOI remains paused here and FRUIT remains independent.


## MAP profile approval — 2026-09-08

The owner [approved the exact profile-admission proposal](scientific_contracts/acceptance/SCI_MAP_PROFILE_ADMISSION_2026-09-08/OWNER_APPROVAL_2026-09-08.md)
at `808db18143dbb83eb9e455e0929872e88e102e5a`. Profile-policy approval and
the five final generation allocations are complete. Post-owner consistency
review and canonical registration/source-binding admission remain pending.
Activation remains unavailable. All earlier scientific and proposal bytes
are preserved; application work and independent FRUIT remain separate.


## MAP profile-admission proposal — 2026-09-08

The owner confirmed the canonical r0.4 incorporation push and authorized the
next contract step. [The exact admission proposal](scientific_contracts/acceptance/SCI_MAP_PROFILE_ADMISSION_2026-09-08/README.md)
presents final identities, complete inherited Registry records and MAP/VAL
source bindings for owner disposition. Generic MAP science remains frozen;
profile approval, registration, source binding and activation remain separate
and pending. This is contract development; the application is unchanged, the
NOI candidate remains paused here, and FRUIT remains independent.


## Current MAP contract incorporation and binding status — 2026-09-08

The owner authorized [documentation-only canonical incorporation](scientific_contracts/acceptance/SCI_MAP_V02_R04_2026-09-08/README.md)
of the published, frozen SCI-MAP v0.2/r0.4 packet. This entry takes effect when
its exact merge passes independent review and is present on canonical ancestry;
the actual review and fast-forward are recorded in the external completion receipt.
The [current reconciliation](scientific_contracts/acceptance/SCI_MAP_V02_R04_2026-09-08/BINDING_RECONCILIATION.md)
supersedes stale MAP authorship, owner-review and incorporation gates below.
Settled science is preserved. Profile-policy approval, final immutable identities,
formal Registry/source binding, activation and object-specific evidence remain
separate. Files in the contract library do not activate a numerical route.
Application content is preserved exactly from the canonical first parent; no
implementation qualification occurs. The NOI candidate stays preserved and
paused in this task, and unfinished FRUIT work remains independent.



**Current SCI-MAP authority — 2026-09-08:** [v0.2/r0.4 is frozen as generic
scientific authority](scientific_contracts/packages/SCI-MAP/v0.2/SCIENTIFIC_OWNER_FREEZE_R0.4.md), following
[owner acceptance](scientific_contracts/packages/SCI-MAP/v0.2/SCIENTIFIC_OWNER_ACCEPTANCE_R0.4_2026-09-08.md) and a
passing fresh post-owner consistency review. [Exact frozen artifacts and
bindings](scientific_contracts/packages/SCI-MAP/v0.2/FREEZE_BINDING_R0.4.json) retain all prior approvals and all
52 requirements / 25 predictions. Affected profiles and numerical routes remain
pending or unavailable under their separate gates. Topic-branch publication
is owner-authorized; this record supplies no remote receipt. Canonical integration and implementation
qualification are separate. Earlier candidate entries below are preserved as
historical records and do not override this status.


## Current SCI-MAP document candidate — 2026-09-08

[SCI-MAP v0.2/r0.4](scientific_contracts/packages/SCI-MAP/v0.2/revisions/r0.4/README.md) is the current bounded scientific-document candidate, superseding r0.3 candidate navigation below. [The delivery index](scientific_contracts/packages/SCI-MAP/v0.2/revisions/r0.4/DELIVERY_INDEX.md) links the corrected views, sources, fixtures and acceptance evidence. The owner accepted r0.3 architecture as the basis and closed its earlier repairs; prior approvals and predecessor bytes remain preserved.

[The proposed conditional freeze](scientific_contracts/packages/SCI-MAP/v0.2/revisions/r0.4/PROPOSED_SCIENTIFIC_OWNER_ACCEPTANCE_AND_FREEZE_DISPOSITION.md) keeps affected draft-identity routes unavailable. Finished r0.4 owner acceptance, fresh post-owner consistency review and later freeze remain pending. Profile approval, registration, binding, activation and object decisions remain separate; this entry performs none of them.

This task owns scientific-contract development and review. No application change, implementation qualification, push or integration is recorded. The NOI candidate remains preserved and paused here; FRUIT remains independent and unfinished. [The scope record](scientific_contracts/packages/SCI-MAP/v0.2/revisions/r0.4/build/MANAGER_SCOPE_AND_COMPLETION.md) records the bounded document gates and scope. Exact-commit review and archive identities are in the external receipt. Historical entries below retain every original byte.


## Current SCI-MAP document candidate — 2026-09-08

[SCI-MAP v0.2/r0.3](scientific_contracts/packages/SCI-MAP/v0.2/revisions/r0.3/README.md) is the current bounded scientific-document candidate, superseding r0.2 candidate navigation below. [The delivery index](scientific_contracts/packages/SCI-MAP/v0.2/revisions/r0.3/DELIVERY_INDEX.md) links all 14 requested items. The owner accepted r0.2 architecture as the basis; prior approvals and predecessor bytes remain preserved.

[The proposed conditional freeze](scientific_contracts/packages/SCI-MAP/v0.2/revisions/r0.3/PROPOSED_SCIENTIFIC_OWNER_ACCEPTANCE_AND_FREEZE_DISPOSITION.md) keeps affected draft-identity routes unavailable. Finished r0.3 owner acceptance, fresh post-owner consistency review and later freeze remain pending. Profile approval, registration, binding, activation and object decisions remain separate; this entry performs none of them.

This task owns scientific-contract development and review. No application change, implementation qualification, push or integration is recorded. The NOI candidate remains preserved and paused here; FRUIT remains independent and unfinished. [The scope record](scientific_contracts/packages/SCI-MAP/v0.2/revisions/r0.3/build/MANAGER_SCOPE_AND_COMPLETION.md) records document gates and the disclosed manager-read limitation. Exact-commit review and archive identities are in the external receipt. Historical entries below retain every original byte.

## 2026-09-07 MAP v0.2/r0.2 Targeted Contract Revision

Grant Wilson accepted the r0.1 scientific architecture as the basis for one
[targeted r0.2 revision](scientific_contracts/packages/SCI-MAP/v0.2/revisions/r0.2/README.md). The candidate uses one five-stage
lifecycle, six explicit observation/coadd roles, exact response comparison
spaces, current NOI claim limits, and separate ECS result/artifact states.
It preserves the settled MAP owner decisions, 52 requirement and 25 prediction
identities, the admitted uniform science, and every r0.1 package file.

The three PDFs have passed [document build and visual checks](scientific_contracts/packages/SCI-MAP/v0.2/revisions/r0.2/build/PDF_VISUAL_QA_AND_METADATA.md)
over 75 pages. All ECS requirement results remain `not_assessed`. This
candidate is prepared for fresh exact-SHA review and scientific-owner
disposition; the review receipt binds the final commit separately. Acceptance
of the r0.1 basis does not approve or freeze the completed r0.2. Historical
uniform identifiers and approvals remain intact; dependent r0.2 profile/source
bindings remain candidate, with no source-closed frozen numerical-route claim.

This increment contains contract documents and their artifact-build tools only.
NOI engineering remains paused and preserved; FRUIT continues independently.
No application/configuration/test change, implementation qualification, push,
canonical integration, activation, freeze, cleanup, or Unity operation follows.
Earlier candidate and pending-gate checkpoints below retain their historical
meaning and do not reopen settled owner decisions.

## 2026-09-07 MAP v0.2/r0.1 Contract Candidate Prepared

The owner-approved Scope Brief and exact 56 references have produced the
[SCI-MAP v0.2/r0.1 candidate](scientific_contracts/packages/SCI-MAP/v0.2/README.md)
through fresh implementation-blind authorship. The common source and three
rendered views incorporate all nine decided MAP owner questions and the
already admitted uniform-family boundary, retaining 52 requirement and 25
prediction identities. In particular, SCI-MAP-OD-007 is decided and incorporated
in this candidate; the old frozen ledger remains historical.

The [authoring record](scientific_contracts/studies/SCI_MAP_POST_FREEZE_RECONCILIATION_2026-09-07/AUTHORING_RECORD_2026-09-07.md)
binds scope, source separation, document checks and preserved work. This exact
candidate is submitted for independent review and scientific-owner disposition.
It is not frozen, source/VAL-activated, canonically integrated or pushed.
Application conformance and Spack/Unity qualification are unassessed. The paused
NOI candidate is preserved, FRUIT remains independent, and no application,
configuration/default or implementation-test changes accompany this work.
Earlier authoring/pending checkpoints below are historical.

## 2026-09-07 MAP Successor Authoring Scope Approved

Grant Wilson approved the exact Scope Brief and 56-reference list at reviewed
candidate `ba1187fe1e30525d4bd1f6f782a22b7103e83e9d`. The
[scope approval](scientific_contracts/studies/SCI_MAP_POST_FREEZE_RECONCILIATION_2026-09-07/SCOPE_APPROVAL_2026-09-07.md)
closes that gate and preserves the approved input bytes. A fresh
implementation-blind author is commissioned from an isolated packet to prepare
SCI-MAP v0.2/r0.1 on the existing contract lane. All settled MAP decisions and
admitted uniform science remain inputs; no new scientific choice is made.

The resulting contract candidate still requires owner scientific disposition,
independent consistency review and exact successor freeze/binding gates.
Application work and NOI engineering remain outside this approval; FRUIT
continues independently. No canonical integration, push or activation follows.
Earlier scope-preparation entries below are historical checkpoints.

## 2026-09-07 MAP Post-Freeze Contract Reconciliation Candidate

The owner directed contract reconciliation after clarifying that “repair”
meant scientific/engineering contracts, not application code. The
[reconciliation record](scientific_contracts/studies/SCI_MAP_POST_FREEZE_RECONCILIATION_2026-09-07/README.md)
recovers exact August 28 decisions from `54475956f...`, preserves frozen MAP
r0.7.1, and accounts for the already admitted uniform family/profile and
separate consumer grants. All eight later MAP choices are decided; versioned
incorporation remains pending. Current navigation is corrected selectively;
archived decision/audit snapshots retain their original bytes.

The one documentation branch `codex/map-contract-reconciliation-2026-09-07`
starts at canonical `8eccf8990027b8f65febb5f20d9a415829152322`. Its bounded
Scope Brief and exact scientific references are prepared for independent
review and owner scope disposition before implementation-blind successor
authorship. No new scientific choice is made and no settled one is reopened.
The NOI application candidate is preserved and paused for separate engineering
ownership; this task opens no implementation slot. FRUIT remains independent,
OOF remains deferred, and no code/config/test/build, frozen-source, Registry,
canonical, push, Unity, activation or cleanup operation is performed.

## 2026-09-08 RTC Spike Learn Accepted and Incorporated

The owner accepted reviewed candidate
`835d7d9940cbdf3c416f7d5f75980a88b3fe7201`, preserving exact Unity-tested
implementation `4e6d9dbc5997909483e10e3ea95a94202e852bd2`. Live GitHub and
clean local canonical were reverified at its literal base
`8eccf8990027b8f65febb5f20d9a415829152322`; local canonical was then
fast-forwarded to the accepted candidate. Both exact source and receipt reviews
passed all three governance axes with recorded limitations and no findings.
Unity job `64075137` passed 916/916 runnable and 67/67 focused tests.

The [acceptance and closure record](../handoff/TIMESTREAM_SUCCESSOR_RTC_SPIKE_LEARN_CLOSURE_2026-09-08.md)
binds the owner decision, verbatim admission review and preserved evidence.
This four-path documentation closure requires its own independent exact-SHA
review before the authorized final canonical fast-forward. Its final identity,
review and incorporation bind externally. GitHub push remains owner-held.

This completes the bounded original-pair spike-candidate Learn unit and its
screening-failure Consider constraint. Full event assessment, the complete RTC
plan and Apply remain pending under the existing S2 work order. The next
implementation unit is not opened by this acceptance. Existing D2, VAL and
scientific authority remain unchanged; 152390 remains a timestream fixture.
Earlier pending-acceptance entries below remain historical checkpoints.

## 2026-09-08 RTC Spike Learn Unity Gate Passed

Owner-run Unity GCC13/Spack job `64075137` passed at exact reviewed source
`4e6d9dbc5997909483e10e3ea95a94202e852bd2`, tree
`d7e4d0f43ebe32a8d9dc1fb8d6ea6b9b02f5fb22`: 916/916 runnable tests and
67/67 focused successor tests, including all 17 new RTC tests. The supplied
receipt binds a matching clean source/CLI, clean pinned dependencies, 21
successful archive checksums and the prepared gate-script digest. Allocation
was six CPUs / 64 GiB; elapsed 10m11s; batch MaxRSS about 21.74 GiB.

The [receipt review](../handoff/TIMESTREAM_SUCCESSOR_RTC_SPIKE_LEARN_UNITY_RECEIPT_2026-09-08.md)
records exact evidence identities and limitations. Source independent review
already passed all three axes with recorded limitations and no findings.
This completes the required source-build/test gate; source owner acceptance
and canonical admission remain pending. Real 152390 measurements, final event
classification and Apply treatment are not established by this gate.

Live canonical was reverified at `8eccf8990027b8f65febb5f20d9a415829152322`.
Only receipt/status documentation is added on the existing feature branch;
tested executable inputs remain unchanged. Its documentation SHA receives a
separate exact-SHA review. No integration, push or subsequent component is
authorized by the supplied test receipt. Earlier pending-gate entries below
remain historical checkpoints.

## 2026-09-07 Original Paired RTC Spike Learn Implementation

The owner re-anchored the next increment to the existing contracted S2 work
order and selected the bounded spike-learning policy one question at a time.
From verified live canonical `8eccf8990027b8f65febb5f20d9a415829152322`, the
isolated `codex/timestream-successor-rtc-spike-learn-001` branch implements
original x/r adjacent-difference noise and candidate Learn evidence, the
owner-selected paired exclusion requirement when screening cannot run, and a
conditional sampled-optical reference using the approved beam/AST authorities.

The [implementation handoff](../handoff/TIMESTREAM_SUCCESSOR_RTC_SPIKE_LEARN_001_2026-09-07.md)
records the owner decisions, exact base, runtime Learn/Consider/Apply boundary,
remaining event predicates and local conformance evidence. All 916 runnable
local CTests pass, including 17 new tests; config preflight and all 207
baseline-tool tests pass. Local AppleClang/cached-source evidence is
supplemental. Independent exact-SHA review and a new owner-run Unity gate
remain required before acceptance/admission. Existing D2 and VAL remain intact.
No complete despiking Apply plan, operational route, map comparison, filtering,
downsampling or subsequent component is delivered by this unit. Earlier
planning-only and no-new-unit entries below remain historical checkpoints.

## 2026-09-07 VAL Native Target Accepted and Incorporated

The owner accepted exact admission `74a2727539a5d1812892042a59f4ca9b14ff9c2e`,
tree `a35fc4f957991f197ee9ecfec0d8f1e21cd6e10a`, and approved bounded
documentation closure. After rechecking live GitHub and clean local canonical
at `36176ac14abe23a5c331ba40af2bb86d3e97a7f6`, local canonical was
fast-forwarded literally to the accepted SHA. Its two parents preserve that
canonical history and exact reviewed/Unity-tested VAL source `37e6fb6ce...`.
The independent admission review passed all three axes with recorded
limitations and no findings. All 1600 executable-input identities match the
tested source; scientific authority and both documentation histories remain
intact.

Unity job `64035873` passed 899/899 runnable CTests and 50/50 focused tests
with matching clean source/CLI and clean pinned dependencies. The
[closure record](../handoff/TIMESTREAM_SUCCESSOR_VAL_NATIVE_ADMISSION_CLOSURE_2026-09-07.md)
binds the owner decision, exact review, completed evidence, remaining historical
SCI-VAL verifier and unmanaged-deployment limitations. The four-path
documentation closure needs its own fresh exact-SHA review before the already
authorized canonical fast-forward; that final identity and review bind
externally. GitHub push remains owner-held and unperformed by this task.

The VAL native-target unit is complete and no new application unit is opened.
The owner's requested program overview supports the next planning discussion;
it does not authorize measurement-producer adoption, a PSD-use policy,
filtering/downsampling, activation or subsequent implementation. Earlier
preparation and pending-gate entries below are historical checkpoints.

## 2026-09-06 VAL Native Target Unity Gate and Admission Preparation

Owner-run Unity GCC13 job `64035873` passed at exact VAL implementation
`37e6fb6ce50acba644f04b6b6b546762bf07f384`, tree
`32dea6ffe86b5855ad75a21cd56e6817559fb9f9`: 899/899 runnable CTests and
50/50 focused successor tests, including 10 VAL and 8 D2 tests. The clean
CLI/source binding, clean pinned dependencies, all 21 archive checksums and
zero-byte stderr are confirmed by the owner receipt. It completed in 9m34s
on six CPUs with the original 64 GiB request; batch MaxRSS was about 22 GiB.
This completes the required representative source-build/test gate, with
unmanaged deployment labels and owner-held archive limitations retained.

Canonical advanced independently to live/local
`36176ac14abe23a5c331ba40af2bb86d3e97a7f6`, admitting the reviewed uniform
scientific authority below. Its 136 intervening paths are documentation-only;
all 1600 executable inputs match the VAL implementation base. The bounded
[admission candidate](../handoff/TIMESTREAM_SUCCESSOR_VAL_NATIVE_ADMISSION_001_2026-09-06.md)
preserves canonical first and the tested implementation second, reconciles
only overlapping status/ledger histories and retains all scientific bindings.
Its executable inputs must match the tested source exactly. Unity evidence
remains bound to that source, not the later admission SHA.

The implementation's independent exact-SHA review passed with recorded
limitations and no findings. The new merge requires its own fresh-context
read-only exact-SHA review; its identity, checks and verdict bind externally
after commit. Canonical source admission is pending explicit owner approval.
No canonical movement, push, route activation, production or subsequent
implementation is performed by this preparation. The historical SCI-VAL
verifier failure remains disclosed. Earlier pending-gate entries are preserved
as historical checkpoints rather than edited into later results.

## 2026-09-06 Uniform Scientific Authority Canonical Admission

The owner-authorized integration binds reviewed scientific candidate
`867879b992598484e1bc5b481e5e14ff91c04dab` after independent review passed
all three axes with no actionable findings. The
[exact admission record](scientific_contracts/acceptance/PTC_UNIFORM_R04_2026-09-06/INTEGRATION_RECEIPT.md)
preserves canonical `080df2a1431487e8cabc255beb9ddc59c0721b59` first and
the reviewed science second. After its exact merge review and literal
canonical fast-forward, this record establishes the frozen uniform authority,
complete Registry/profile bindings and separate MAP/JINC boundary grants on
canonical ancestry. Earlier pending checkpoints below remain historical.

The CTI-OD-002 uniform-first scientific subgate is complete on that admission;
other coefficient/NOI routes retain their gates. The approved source/PDF
bytes and literal identifiers are unchanged. Canonical application, D2,
configuration, tests and prior validation evidence are preserved exactly.
No actual coefficient publication, runtime VAL evaluation, end-to-end route,
default, implementation conformity or production authority follows.
The [repair/compatibility decisions](scientific_contracts/acceptance/PTC_UNIFORM_R04_2026-09-06/NEXT_IMPLEMENTATION_DECISIONS.md)
remain proposed for CTI-OD-003/004/006; no application unit is opened.
The external exact-merge review and completion receipt bind the final SHA
and actual canonical movement. GitHub push remains owner-held.

## 2026-09-06 Uniform Coefficient Freeze and Admission Candidate

The owner directed freeze, immutable Registry and separate MAP/JINC boundary
admission, review and integration of the approved r0.4 contract. The fresh
implementation-blind post-owner consistency review passed all three review
axes with no material findings. The
[freeze and admission package](scientific_contracts/acceptance/PTC_UNIFORM_R04_2026-09-06/README.md)
binds unchanged scientific sources and both approved PDF views, the brief,
crosswalks, decision disposition and complete source/permission records.
The literal approved `@draft-0.1` identities remain unchanged; exact admission
supersedes historical proposal statuses without silently renaming science.

The new PTC Registry entry, complete VAL profile and separate consumer
successors are scientific authority candidates for canonical admission after
exact-SHA review. All prior frozen sources, Registries, boundaries and study
artifacts remain intact. CTI-OD-002's uniform-first authority step is ready for
that admission; other coefficient families and additional NOI authority remain
deferred or unavailable. No actual PTC/MAP/JINC realization, default,
end-to-end conformity or operational availability follows.

The [next implementation decision brief](scientific_contracts/acceptance/PTC_UNIFORM_R04_2026-09-06/NEXT_IMPLEMENTATION_DECISIONS.md)
recommends the separate repair sequence, milestone-based predecessor
compatibility and an initial NOI coefficient-nonmutation mapping unit.
CTI-OD-003/004/006 remain pending their concrete owner dispositions; application
work is not started. Canonical integration follows the recorded two-parent
route and passing independent review; GitHub push remains owner-held.

## 2026-09-06 CTI-OD-002 Uniform r0.4 Scientific Approval

Grant Wilson reviewed and approved exact uniform-coefficient scientific
candidate `b38ce251207e4f445d5b421f42f774ae3e4f0477`, tree
`87f8a1837b2707e797a9f61ea784f331b50d5632`. The
[owner decision and exact inventory](scientific_contracts/studies/CTI_OD_002_COEFFICIENT_AUTHORITY_2026-09-05/stage_b/owner_approval_r04/SCIENTIFIC_OWNER_APPROVAL.md)
adopt all fourteen UFC-OD proposals, separately grant the proposed MAP/JINC
scientific permissions, and confirm Grant Wilson acting for SCI-PTC, resolving
UFC-Q-001. The five deferred subjects remain deferred. This completes the
first substantive scientific-owner round; it supersedes the older pending
approval wording without changing any of the 48 submitted artifacts.

The next charter gate is a fresh implementation-blind consistency review of
the two exact approved views and their mappings. Freeze and the later bounded
Registry/boundary admission remain separate. CTI-OD-002 is not yet closed;
canonical integration, the owner-held GitHub push, application implementation,
validation and route activation are not performed by this approval record.

## 2026-09-06 CTI-OD-002 Uniform r0.4 Candidate Repair

Independent review of exact r0.3 candidate
`0dbcc9f0527d73fb873e29edaefa35095636ddc7` returned repair required for one
bounded scientific wording finding F01. The
[preserved review and repair preflight](scientific_contracts/studies/CTI_OD_002_COEFFICIENT_AUTHORITY_2026-09-05/stage_b/owner_review_1/README.md)
record the ambiguity between authoritative publication binding failure and
corruption of already-bound payload bytes. Architecture and evidence checks
passed; independent cached compilation was limited by a local pre-TeX panic.

The isolated author repaired that distinction in v0.1-draft.1/r0.4 without
changing the exact-unity mathematics, publication proposal, original inputs or
owner-review round. The sealed return has 5 scientific pages, 14
engineering pages, 25 requirements, 16 predictions and ten worked cases;
manifest SHA-256 `e8ba0c16a9ee64358b8fb45d8989fdf5988c929bcbae3b1463e8ca767952c17e`. All prior draft generations and the exact review are
preserved. Focused preservation, fidelity/scope, traceability and final render
checks passed; a fresh exact-SHA review of the committed repair is required
before renewed owner presentation.

This remains substantive owner round 1. All fourteen proposals, UFC-Q-001
and CTI-OD-002 remain open. Complete scientific approval, final consistency
review, freeze, Registry activation, canonical integration and the owner-held
push remain separate; no application unit or default is authorized.

## 2026-09-06 CTI-OD-002 Owner Review 1 and Uniform Revision

Grant Wilson supports the exact-unity coefficient design in principle and
returned the paired r0.2 draft at `448194ac3e650a12e5a3862d86a4a05f867a90c5`
for nine targeted corrections before complete contract approval. The
[owner review and bounded preflight](scientific_contracts/studies/CTI_OD_002_COEFFICIENT_AUTHORITY_2026-09-05/stage_b/owner_review_1/README.md)
preserve the verbatim assessment, exact frozen PTC rank/publication recovery,
and independently rechecked prior sources. This is substantive owner round 1.

The isolated author revised the common six-module contract to
v0.1-draft.1/r0.3, with a 5-page explanatory scientific rationale and
14-page engineering specification, 25 requirements, 16 predictions, ten
worked decision cases and a point-by-point response. Manifest SHA-256:
`87eafdbaed29dc8d810a5bba9d4ba818d57a837c04337a4c71c31b06215f0ee9`. Payload and permission states, mixed evidence, request versus shared
failure scopes, compact representation, bounded publication, rank authority,
version/realization identity, finalization and notation are explicit. Source,
manifest, crosswalk and all-page render checks passed; an independent Tier 2
review must bind the committed candidate before renewed owner presentation.

Original Stage A/recovery bytes and both earlier draft generations remain
preserved. All fourteen consequential proposals and UFC-Q-001 remain open;
CTI-OD-002 remains open. No complete freeze, Registry activation, application
unit, default, new NOI permission, implementation conformance or production
claim is authorized. Canonical advanced independently to `5244e046...`; the
recorded reassessment keeps this revision on its existing owned draft branch.

## 2026-09-05 CTI-OD-002 Exact-Input Release and Scientific Authorship

Grant Wilson approved release of the exact uniform-first author input at
`959bb90947d4b9651fbba9f16a0eb73dde893b84`, manifest SHA-256
`3140f1769ce1d4ed970c21f8cb56ff50e697880d5676983314d7b0584afd8f00`,
after its independent review passed with recorded limitations and no findings.
The [release and Stage B record](scientific_contracts/studies/CTI_OD_002_COEFFICIENT_AUTHORITY_2026-09-05/stage_b/README.md)
preserves the exact approval and input review. A fresh implementation-blind
GPT-5.6 Sol Ultra author completed the first draft from the isolated 11-file
input. The preserved v0.1-draft.1/r0.2 package has 25 requirements, 16
predictions, two rendered views and an explicit owner ledger; its artifact
manifest SHA-256 is
`9c05f8d5d14c338ee4f58d81101f7e23d2bc361401012076b8c47a366e063064`.
The approved Stage A and prior recovery bytes are unchanged. The first
candidate `f605be6f23560ef81aa05598091964081b8fe749` remains preserved;
its independent review found one QC outcome ambiguity. The isolated author
repaired the structural-binding versus payload-fidelity cases in r0.2, with
a fresh exact-SHA candidate review required. This later release supersedes
the earlier pending-release checkpoint below.

The returned deliverable is a first proposed common coefficient-entry contract and
uniform/constant family for separate MAP/JINC permission review. Scientific
substance, final consistency review, freeze and Registry adoption remain later
gates. CTI-OD-002 remains open, and no application unit, default or usable
numerical route is authorized. Canonical integration and the owner-held push
remain separate.

## 2026-09-05 CTI-OD-002 Uniform-First Scope Approval

Grant Wilson approved preparation of the registry contract and one
uniform/constant coefficient family first, for explicit MAP/JINC permission
review, in response to the independently reviewed decision brief at
`84974658c8179057fd26184110871f187c4bb793`. The
[first-scope approval and Stage A packet](scientific_contracts/studies/CTI_OD_002_COEFFICIENT_AUTHORITY_2026-09-05/stage_a/README.md)
record that direction and assemble the exact sanitized author-input candidate.
Sensitivity and residual-scatter entries remain deferred; no constant,
normalization, numerical QC rule or mode default is selected.

This is a topic-branch preparation record. Canonical integration, exact
author-input release and scientific authorship remain pending. CTI-OD-002
stays open; CTI-OD-001 remains accepted/closed, CTI-OD-003--006 remain open,
and CTI-OD-007 remains inherited/closed. Frozen authority, current Registry
records, application code and all existing numerical-route limitations remain
unchanged. No application unit is authorized by this scope decision.

## 2026-09-06 VAL Native Target 001 Implementation

The owner accepted prerequisite candidate
`080df2a1431487e8cabc255beb9ddc59c0721b59`, tree
`a619f802a11eca8f9adccbebbf230517b2891945`, following independent exact-SHA
PASS with recorded limitations and no findings, and approved its bounded VAL
implementation. Local canonical was fast-forwarded literally from verified
live GitHub `5244e04638db5aa92180feab52acd782229cfa32` to that accepted
candidate. GitHub remains at the earlier pushed closure; this known one-commit
documentation difference requires no push before the approved implementation.

`TIMESTREAM-SUCCESSOR-VAL-NATIVE-TARGET-001` occupies the sole active spine
slot on `codex/timestream-successor-val-native-target-001`, based exactly on
accepted local canonical `080df2a1...`. Its [work order](../handoff/TIMESTREAM_SUCCESSOR_VAL_NATIVE_TARGET_001_2026-09-06.md)
records mechanical coordinate/realization targets, exact parent and immutable
snapshot preservation, no scientific-policy change, focused/broad local gates,
and a new owner-run Unity gate before later source admission. Source admission,
push, activation and subsequent numerical work are separate dispositions.
Earlier preparation entries below are historical checkpoints.

## 2026-09-06 VAL/D2 Prerequisite Review

The owner approved the next bounded VAL/D2 prerequisite approach after the
D2 admission closure was pushed. Read-only GitHub verification resolved
canonical to `5244e04638db5aa92180feab52acd782229cfa32`, matching clean
local canonical. `TIMESTREAM-SUCCESSOR-VAL-D2-PREREQUISITE-001` records
authority recovery and a proposed implementation boundary on one isolated
documentation branch. No application implementation slot is opened.

The [prerequisite work order](../handoff/TIMESTREAM_SUCCESSOR_VAL_D2_PREREQUISITE_001_2026-09-06.md)
separates mechanical coordinate/realization targeting from named-use
eligibility. Frozen SCI-VAL supplies the ownership, identity and immutable
lifecycle rules. Current VAL stores opaque producer facts but has no typed
coordinate target or policy evaluator. The admitted D2 carrier binds its
exact realization-time snapshot and deliberately exposes no usability mask.
The reviewed registry set supplies no D2 PSD profile, and existing PTC/MAP/NOI
profiles cannot be repurposed by name. An offline tool's Boolean `valid`
array is not a substitute for an exact owner-approved scientific-use rule.

The smallest proposed source unit is VAL-owned native-coordinate fact
targeting, preserving existing unqualified findings and immutable snapshots,
with no eligibility evaluator, mask export or D2 carrier change. Producer
and PSD-policy adoption remain separate later work. This three-document
candidate requires independent exact-SHA review; its identity and verdict
bind externally after commit. Canonical movement and GitHub publication of
this prerequisite record are not performed here. No filtering, factor
selection, downsampling, substantive RTC/PTC/AST, common-grid, MAP, CAL,
production, activation or cleanup is started.

Scientific-contract layout passes. The unchanged SCI-VAL verifier fails the
same historical MAP-unbound assertion at this worktree and its exact canonical
base; the handoff records this limitation without weakening the check or
changing the accepted registry. Frozen Core digests and complete preservation
outside the three documentation paths are checked separately.

## 2026-09-06 Timestream Successor D2 Canonical Admission

The project owner accepted exact independently reviewed admission candidate
`aeea0eef04ec70d8142c8a20fd7b09dfb64725ed`, tree
`751f274f57b13883eadb02ab546105601e1f66dc`, and authorized canonical
admission. After rechecking live GitHub and clean local canonical at
`00b974c9039d4c3025dcce18f26bca69d36af9c3`, local
`codex/refactor-mainline` was fast-forwarded literally to that accepted SHA.
Its ordered parents preserve that canonical history and the validated repair
`7d57a5acf893ae0f34c3639499484b3f5976768a`. No accepted commit was rewritten.

Fresh independent exact-SHA review passed with recorded limitations and no
findings on all three required review axes. Owner-run Unity GCC13 job
`64018093` passed at exact repaired source `7d57a5acf...`: 892/892 runnable
tests, 8/8 focused D2 tests, matching clean CLI/source identity, clean pinned
dependencies and 21/21 archive checksum successes. All 1600 tracked inputs
outside `doc/` and `handoff/` match that source. Evidence remains bound to
the tested repair; unmanaged runtime deployment labels and owner-held remote
logs remain explicit limitations.

The [admission closure](../handoff/TIMESTREAM_SUCCESSOR_D2_CANONICAL_ADMISSION_CLOSURE_2026-09-06.md)
records the owner decision, exact ancestry, evidence and preserved boundaries.
The [accepted candidate review](../handoff/TIMESTREAM_SUCCESSOR_D2_CANONICAL_ADMISSION_002_EXACT_SHA_REVIEW_2026-09-05.md)
is preserved verbatim. The documentation-only closeout continues on the owned
admission branch and requires its own fresh exact-SHA review before its
fast-forward to canonical; its final identity and review bind externally
after commit. The owner retains the GitHub push, which has not been performed
by this task. No further implementation unit is opened. Route activation,
filtering, factor selection, downsampling, substantive RTC/PTC/AST,
common-grid, MAP, CAL, production, cleanup and subsequent work remain outside
this admission. Earlier preparation entries below are historical checkpoints.

## 2026-09-05 Timestream Successor D2 Canonical Admission 002 Preparation

Owner-approved D2 admission preparation continues against reverified local
and live GitHub canonical `00b974c9039d4c3025dcce18f26bca69d36af9c3`.
The prior repair remains frozen at exact independently reviewed
`7d57a5acf893ae0f34c3639499484b3f5976768a`. The isolated admission candidate
uses canonical first and that repaired D2 commit second, preserving both
histories. The intervening canonical change is documentation-only; the sole
text conflict is resolved by retaining the complete MAP source-study and
D2 preparation checkpoints below.

The complete owner-supplied receipt confirms corrected Unity GCC13 gate
`64018093` PASS at exact `7d57a5acf...`: 892/892 runnable tests, 8/8 focused
D2 tests, matching CLI source identity, clean pinned dependencies and source,
21/21 archive checksums verified, and empty Slurm stderr. Slurm completed
`0:0` in 9m20s on six CPUs with 64 GiB requested. The CLI records GNU 13.3.0,
C++23 and the compiled Spack DAG; runtime deployment labels remain unmanaged,
so this is source-build/test evidence, not managed-deployment acceptance.
Failed job `64008057` is preserved; it stopped before tests because the
external runner used the local fallback CLI path instead of the Spack
build-root executable. The corrected runner was independently reviewed.
No application source repair followed that job.

The proposed admission preserves every application/build/config/test input
from the Unity-tested source; only status/closure records are newly authored.
Unity evidence remains bound to `7d57a5acf...` and is not relabeled as a run
of the later merge. Staged tree/input equivalence and completed evidence binding pass; fresh
independent exact-SHA review remains required before owner canonical
admission. See the
[admission 002 work order](../handoff/TIMESTREAM_SUCCESSOR_D2_CANONICAL_ADMISSION_002_2026-09-05.md).
This preparation performs no canonical movement, push, activation, cleanup,
production or subsequent application work. The older candidate-time entries
below are historical; this entry supersedes their current-tip and review/
Unity-pending checkpoints. The final merge review is pending at record
preparation and must bind the committed candidate externally.

## 2026-09-05 Map-Space Source-Study Acceptance

Grant Wilson accepted exact independently reviewed source study
`f36cb788dc1ce99dad9c30bcd4442dc8bfbf681e`, tree
`c12a3cb915cd900331661fc1f9e3fdf2899a197c`, under **CTI-OD-001** and
directed the manager to proceed. The accepted study classifies 17 products
and 32 edges at exact inspected application base
`9f42d348298d76c5d5145aaf0c3eace1f3e154c1`. It establishes zero complete
conformant end-to-end frozen map-space routes; useful predecessor behavior
remains. This is source-study acceptance, not an operational failure or a
runtime-validation result.

The [owner acceptance and integration route](scientific_contracts/acceptance/MAP_SPACE_CONFORMANCE_001_2026-09-05/README.md)
preserves all 13 reviewed packet files and both documentation histories. The
route joins canonical handoff `ae953ed4d87d1f693d2bbf42aebbc25ef730c771`
and the exact accepted study through one independently reviewed merge, with
only eight additional manager/evidence paths. Canonical advancement requires
that exact integration review and a clean unchanged base; the owner holds
the GitHub push.

CTI-OD-001 is accepted/closed; CTI-OD-002--CTI-OD-006 remain open and
CTI-OD-007 remains inherited/closed. The next recommended owner discussion
is the PTC-owned consumer coefficient authority under CTI-OD-002. No
application implementation unit is active or authorized by this acceptance.
SCI-OOF requires a separate recovery-first Stage A scope/launch decision;
SCI-FRUIT continues independently. Frozen science, application source,
configuration, tests, Registry and validation bytes are unchanged. No
production, activation, performance, Unity or new numerical-route claim is
made.

## 2026-09-04 Timestream Successor D2 Admission Repair

Independent exact-SHA review of admission candidate
`218988dc21cfc279cdfe7a4318b574f070cd45f9` returned **repair required** for
one inherited mechanical failure-path defect, `D2-ADM-F01`: non-finite
line-frequency metadata reached `std::sort` before rejection. The owner
approved the narrow repair and reconciliation with independently advanced
local canonical `ae953ed4d87d1f693d2bbf42aebbc25ef730c771`. Live GitHub
canonical remained `9f42d348298d76c5d5145aaf0c3eace1f3e154c1` at preflight.

`TIMESTREAM-SUCCESSOR-D2-ADMISSION-REPAIR-001` uses the clean
`codex/timestream-successor-d2-admission-repair` worktree, with local
canonical first and preserved `218988dc...` second in the merge candidate.
Both earlier candidate and accepted D2 refs remain unchanged. Only the
existing finite-frequency checks move before sorting, with focused malformed
metadata regression coverage; residual `x/r` non-finite handling and VAL
ownership are unchanged. The new test fails against inherited source under
libc++ debug hardening and all eight D2 tests pass with the repair.

Local CLI/isolated-header builds, 8/8 focused D2 tests, all 892 runnable
CTests, 207 baseline-tool tests, full config preflight, and both validation
ledgers pass. Fresh independent exact-SHA review remains pending at record
preparation. Because source changed, original Unity job `63987273` remains
historical evidence only;
a fresh owner-run Unity gate is required before canonical admission.
The [repair handoff](../handoff/TIMESTREAM_SUCCESSOR_D2_ADMISSION_REPAIR_001_2026-09-04.md)
records the owner scope, ancestry, regression, and acceptance boundaries.
This bounded repair temporarily occupies the spine slot; the prior candidate
is retained evidence. No canonical movement, push, activation, production,
cleanup, or subsequent implementation is authorized by preparation.

The prior admission entry below is a preserved preparation checkpoint; this
section supersedes its pending-review and unchanged-source gate disposition.

## 2026-09-04 Timestream Successor D2 Admission Candidate

The owner approved `TIMESTREAM-SUCCESSOR-D2-CANONICAL-ADMISSION-001` to
prepare one Tier 2 integration candidate on
`codex/timestream-successor-d2-canonical-admission`, based exactly on live
canonical `9f42d348298d76c5d5145aaf0c3eace1f3e154c1`. Its second parent is
accepted and pushed D2 closure `54c3254aaf8a6639d3fe1e56e23709e29cd34b3b`.
The original implementation `bb060947175523d6fc6a777ae4ad4606693e9e5f` and
both closure commits remain unchanged. The merge applied without conflicts;
canonical's intervening documentation-only changes do not overlap D2's five
paths, all of which are preserved byte-for-byte.

This section records candidate preparation, not canonical admission. Local
CLI/header builds, 7/7 focused D2 tests, 891/891 runnable CTests, 207/207
baseline-tool tests, the complete 130-test config preflight and audits, and
both validation ledgers pass. The original authoritative Unity gate remains job
`63987273` at exact implementation `bb0609471...`, with 891/891 runnable tests
passing; evidence reuse requires exact application/build/test-input
equivalence, established by the preservation proof, and does not relabel
that run as the merge SHA. Full identities,
owner authorization, moving-base reassessment, preserved VAL ownership,
validation, and independent-review requirements are in the
[admission handoff](../handoff/TIMESTREAM_SUCCESSOR_D2_CANONICAL_ADMISSION_001_2026-09-04.md).

Canonical remains at `9f42d3482...`; independent exact-SHA review and a later
owner decision are required before canonical movement and user-controlled
push. This integration operation occupies neither a spine nor module-probe
slot. It authorizes no route activation, filtering, factor selection,
downsampling, substantive RTC/PTC/AST, common-grid, CAL, MAP, production,
cleanup, or subsequent implementation. The completed map-space closure below
and all unrelated canonical content remain preserved.

## 2026-09-04 Map-Space Horizontal Audit Closure

The scientific owner accepted independently reviewed MAP-space shared-
conventions repair candidate
`a983e3e31ca6422ade8f081585f5ef6babcfe5d0`, tree
`c54bcd0c9b26055f02fe4975e2ea06f6007238d5`, after the review returned
`PASS WITH RECORDED LIMITATIONS` on the scientific/behavioral,
architecture/ownership, and repository/evidence axes. Canonical
`codex/refactor-mainline` was then fast-forwarded literally from exact audit
base `5f0fc20042b88fb6cd883c92d1b59b7f22832901` through the reviewed linear
repair history to `a983e3e31ca6422ade8f081585f5ef6babcfe5d0`. The owner reports
that canonical push complete; this local record does not independently verify
the remote ref.

The accepted repair closes `MSP-F-001`--`MSP-F-004` in repository
documentation while preserving the product-scoped frozen SCI-MAP v0.1/r0.7.1
and SCI-JINC v0.1/r0.3 meanings. The seven exact horizontal-audit artifacts
remain byte-identical at preserved audit commit
`34a29a1eac8a2c41a97263bbd775bd36c3d06398`; frozen packages, application
source, tests, validation products, algorithms, defaults, and numerical-route
states are unchanged. Post-integration execution of the exact candidate
repair verifier and the scientific-contract layout verifier passed from the
clean canonical checkout.

`MSP-F-005` is now an owner-acknowledged, manifest-superseded, nonblocking
editorial residue. The stale candidate/approval wording inside the frozen MAP
and JINC sets remains unchanged; any byte correction requires a separately
authorized versioned freeze-only erratum or successor. `MSP-F-006` is closed
by the manager-record corrections in this closeout. Exact identities,
dispositions, preservation boundaries, and nonclaims are recorded in the
[scientific-owner acceptance and integration record](scientific_contracts/audits/MAP_SPACE_SHARED_CONVENTIONS_REPAIR_001/SCIENTIFIC_OWNER_ACCEPTANCE_AND_INTEGRATION_2026-09-04.md).

The next independent scientific-contract package eligible for separate owner
authorization is recovery-first SCI-OOF Stage A. SCI-BEAM already owns
per-detector Beammap fitting, and blank-field source fitting remains deferred.
Active SCI-FRUIT remains independent; after its own completion, review, and
integration, it requires a focused attachment audit against the repaired
map-space chain rather than a wholesale repeat of the completed six-package
audit. This closeout makes no implementation-conformity, validation,
achieved-response, achieved-covariance, performance, readiness, production,
activation, deployment, or Unity claim.

## 2026-09-03 Timestream Successor Identity Route Canonical Admission

The project owner authorized canonical admission of independently reviewed
exact Timestream Successor Identity Route candidate
`2f59ef8b9906b2912c4980fbcf9c7ab3a28c310a`, tree
`6e9666d4c994d8d1cb16f0f1bdc7a135730232a4`. The clean local canonical branch
was fast-forwarded literally from exact
`6d6e5d570e2a311687ede8e954c996046772af6f` through the candidate's linear
15-commit ancestry, with no merge commit, rebase, cherry-pick, squash, or
content repair. At this record's preparation checkpoint the cached remote
canonical ref remains at the exact base; pushing canonical is held for
independent exact-SHA review and owner acceptance of this documentation-only
record.

The admitted spine preserves canonical Paired-D1 while adding the bounded
KIDs adapter, native AST/ALIGN context, always-present immutable VAL plane,
identity RTC Learn--Consider--Plan--Apply lifecycle, RTC-only publication, and
typed terminal route context. Identity RTC remains factor one and phase zero,
preserves native `x/r` values and causes without a common grid, keeps AST in
the RTC input context while marking motion dependence `not_applicable`, and
uses the owner-approved midpoint occurrence policy. CAL, PTC, and MAP remain
typed unavailable and no MAP action is manufactured.

Independent fresh-context Tier 2 review of exact `2f59ef8b9...` passed with no
scientific/behavioral, architecture/ownership/anti-bloat, or
repository/evidence findings. Fresh local exact-candidate validation passed
all 52 focused Timestream Successor CTests, 207 baseline-tool tests, 130 config
preflight tests and audits, 73 build-tool tests, 26 historical WP-7 tests, and
9 acceptance-validator tests. The owner-run clean Unity gate at exact runtime
implementation subject `b3f03ae20059022ecb709dd411dfbdde3723fef3`
used the accepted `unity-gcc13` Spack compiler wrappers and target arguments,
passed all 884 runnable CTests, and completed the bounded identity-route
acceptance witness and validator. Candidate `2f59ef8b9...` differs from that
runtime subject only in the two documentation/status paths that close the ABI
evidence record.

This canonical admission does not activate an ordinary route, change an
accepted end-to-end executable generation, perform a Citlali reduction or MAP
action, establish representative science, authorize production use, retire
legacy code, or authorize substantive D2, filtering, factor selection,
downsampling, CAL, PTC, RTC, AST, common-grid, or mapspace work. The preserved
Spack release-contract reconciliation branch
`codex/spack-release-contract-reconciliation` remains at exact
`a586fd2cb11d427053205109bf5d7a9a617a5a58`; its overlapping status and build
tool paths require a later bounded reconstruction and review on the new
canonical ancestry, not silent merge or discard.

After this record is independently reviewed, owner accepted, pushed, and the
local and remote canonical refs are verified equal, Identity Route 001 is
closed. No Timestream Successor spine increment or module probe is then
active. Further application development requires a new bounded proposal and
explicit owner approval.

## 2026-09-03 Timestream Successor Unity GCC13 ABI Conformance

The owner-accepted feature candidate
`b3f03ae20059022ecb709dd411dfbdde3723fef3`, tree
`1712f13d16506895fb94b72b845f2cbb821bccb7`, has completed its authoritative
owner-run Unity gate. A fresh unmodified `unity-gcc13` configure/build/test
used Spack compiler wrappers for C and C++, matched concrete
`-march=cascadelake -mtune=cascadelake` target arguments, and Spack root DAG
`ryu6zhjvp5sh7fsbwrzyykbkgkglzkkx`. All 884 runnable CTests passed; the only
non-run test was the established disabled
`citlali::MapFitterLifecycle.ExactProductSequence`.

The explicitly built, opt-in Timestream Successor identity-route acceptance
executable completed the full bounded real-data witness and its v2 validator
passed. The earlier repeatable invalid free in Eigen/Kidscpp did not recur.
The exact acceptance JSON, runner log, validator log, and retained evidence
manifest have SHA-256 identities `0c418997...`, `27d69c67...`, `4f19dec0...`,
and `4abeecc8...`, respectively. Their full identities, authoritative Unity
path, execution limitations, and source disposition are recorded in the
[ABI-conformance handoff](../handoff/TIMESTREAM_SUCCESSOR_UNITY_GCC13_ABI_CONFORMANCE_001_2026-09-02.md).

This closes the feature candidate's build/profile and representative
acceptance-tool evidence gates. It does not establish canonical integration,
ordinary-route activation, a Citlali reduction, MAP action, production use,
legacy retirement, release, or a representative science claim. The
documentation-only closure candidate still requires independent exact-SHA
review and owner disposition before any separately authorized canonical
integration proposal.

## 2026-08-31 Timestream Successor Paired-D1 Canonical Admission

The project owner accepted independently reviewed exact Paired-D1 candidate
`30c42528f86bb9b7d8104bbda63834ce72595798` and then fast-forwarded and
pushed canonical `codex/refactor-mainline` to that exact commit. Its sole
parent is accepted governance-effectiveness record
`77507836325eff9f469062d5884481ea37599594`; its exact tree is
`bebf6688caa53da86a8f0fbf7784bd389449624d`. Local canonical, the local
canonical branch ref, and cached `origin/codex/refactor-mainline` were all
verified at `30c42528f...` after the push.

The admitted four-path increment establishes only the observation/network
owned, in-memory native paired-`x/r` D1 product contract and its isolated-header
and behavioral tests. The product preserves exact producer-interface,
Tune/mapping, parent-readout, pair-occurrence, detector-association,
tone/channel, native timing/support, coordinate convention, availability,
validity, cause, and lineage references on each originating network's native
axis. It remains move-only and const-facing, stores payload and compact
coordinate state at detector-occurrence-cell scale, and keeps occurrence,
detector, mapping, and lineage facts on their natural axes.

Three implementation/test blobs are recovered byte-for-byte from preserved
source commit `d7d19bc90d7c994fa767ec2a9fd35e4d8599f032`. The focused CMake
registration is recovered semantically with only the stale historical
`WP7-REPLAY-002A` comment, target, and test-prefix names replaced by enduring
Timestream Successor names. All six control/status paths introduced by
historical closure commit `2f1d836c1db122d22015853582133abf3611bc30`
remain historical evidence only and were not imported. Neither preserved
source commit is an ancestor of `30c42528f...`.

Independent fresh-context review passed exact candidate `30c42528f...` with no
scientific/behavioral, architecture/ownership/anti-bloat, or
repository/evidence findings. Exact-candidate validation passed 6/6 focused
tests, all 838 runnable CTests with the one established disabled test
unchanged, 130 configuration tests and every config-authority audit, all 207
baseline-tool tests, all 62 build-tool tests, all 26 historical WP-7 tool
tests, and both validation ledgers. The C++ results used the local AppleClang
fallback dependency realization and are supplemental regression evidence, not
a reproduction of the accepted Spack-backed V2 campaign. The reused external
Kidscpp source snapshot was already dirty. A pre-existing test-harness omission
also remains: `check` does not build `citlali_safety_test`; explicitly building
that target before full CTest produced the complete passing result.

Canonical admission does not establish a producer adapter, application-route
wiring, persistent TOD, D2 plane, filter or factor selection, downsampling,
RTC/PTC/CAL/AST processing, common-grid projection, activation, release,
production use, or a new accepted end-to-end executable generation. No
Timestream Successor spine increment or module probe is active. The next
implementation or activation milestone requires a separate bounded proposal
and explicit owner approval. The earlier governance-effectiveness section
below remains the historical state at `775078363...`; this section supersedes
its then-correct statement that Paired-D1 had not yet integrated.

## 2026-08-31 Timestream Successor Governance Effective On Canonical Lineage

The project owner accepted exact Timestream Successor governance candidate
`06a3ade51c1b3f38887295433d913811bf25cd14` and explicitly authorized its
fast-forward integration into canonical `codex/refactor-mainline`. The clean
canonical branch advanced from exact
`4dc7844e59e03cf2d18a9262fe5b75d3ff078681` to the accepted candidate with no
merge commit, rebase, cherry-pick, or content repair. Exact candidate tree
`56d652bc23364761bacb805b04975e331114515e` and all four governed-document
SHA-256 digests are recorded in `doc/INTEGRATION_LEDGER.md`.

The accepted engineering, Timestream Successor, and review/conformance
governance documents are therefore effective on canonical application
ancestry. Their independent fresh-context exact-SHA review closed with no
remaining scientific/behavioral, architecture/ownership, or
repository/evidence findings. This later status/effectiveness record does not
alter their reviewed content or exact identity.

This integration changes no scientific contract, implementation,
configuration, executable, build environment, validation acceptance,
activation, release, or production authority. Paired-D1 implementation
`d7d19bc90d7c994fa767ec2a9fd35e4d8599f032` and historical closure record
`2f1d836c1db122d22015853582133abf3611bc30` remain preserved, pushed evidence
and are not integrated. No Timestream Successor spine increment or module
probe is active. The owner explicitly held paired-D1 integration until this
canonical effectiveness-record commit receives independent exact-SHA review
and is reported for owner disposition.

## 2026-08-31 WP7-REPLAY-001 Canonical Integration

The project owner reviewed and accepted exact bounded D2 evidence-tooling
commit `f8ba732bc4072e918c2521a013305be354ed7b53` and authorized its
integration into canonical application mainline. Local
`codex/refactor-mainline` was fast-forwarded from governance closeout
`f6c9033f80810da255a9bfa987e0fba8a082b785` to that exact commit.
`WP7-REPLAY-001` is closed and the accepted tooling identity remains
`f8ba732bc...`; this later administrative record does not change its source or
scientific scope.

The acceptance covers only the offline PSD/line evidence-tooling increment.
It does not authorize the preserved producer/prefilter/residual prototype,
filter design, factor selection, downsampling implementation, route wiring,
or any additional scientific or architectural choice. No WP-7 application
work order is active after this integration. The next bounded G4 increment
must be proposed to and accepted by the owner before any source capture,
branch creation, implementation, or replay begins.

## 2026-08-31 WP-7.1 G0--G3 Owner Closure And G4 Resume

The project owner reviewed and accepted the committed G0--G3 governance
package at exact commits
`e874044c4c562fe672890495a3f4d5064e789d8f` and
`28e9e559b7e74d13e05427c54b13c89e9a6c6f1b`, including the later
Spack-backed V2 build-environment authority correction, and explicitly resumed
WP-7 application work at G4 on 2026-08-31. `WP7-GOV-001` is closed and its
implementation hold is released. This owner gate does not itself establish
WP-7.1 implementation conformance, same-SHA validation, readiness, release, or
production authorization.

The first active G4 work order was `WP7-REPLAY-001` on
`codex/wp7-g4-replay-001`. Its bounded candidate was the D2 PSD/line evidence
tooling introduced by exact divergent source commit
`49fe73e757daa1885cd23127e8441cba47e648d2`; it is now integrated and closed as
recorded above. Replay remains selective and canonical: every source path
receives an explicit import, reconciliation, or non-import disposition; stale
divergent status and ADR references are not cherry-picked wholesale.

The uncommitted four-file D2 prefilter/residual producer prototype remains
preserved in the divergent worktree but is not an immutable source identity
and is excluded from this first replay unit. D2 remains open until that or a
replacement producer receives a separate review and canonical work order.
Neither the evidence tooling nor the resume decision authorizes factor
selection, FIR design, a nonidentity RTC route, or production activation.

### WP7-REPLAY-001 D2 evidence-tooling candidate

The first G4 unit selectively replays the D2 measurement layer from exact
divergent source `49fe73e757daa1885cd23127e8441cba47e648d2` into canonical
ancestry. The imported
[`rtc_filter_psd_line_evidence.py`](../tools/wp7/rtc_filter_psd_line_evidence.py),
[`rtc_filter_psd_line_corpus.py`](../tools/wp7/rtc_filter_psd_line_corpus.py),
and explicitly discovery-only
[`export_legacy_tod_psd_line_discovery.py`](../tools/wp7/export_legacy_tod_psd_line_discovery.py)
are offline evidence tools. They do not change the executable Citlali route,
configuration, numerical processing, product publication, or production
authority.

The tooling reuses the established masked-Welch/line detector, keeps network
physical runs and fixed frequency grids separate, records median, upper-tail,
and maximum aggregation alternatives without choosing one, and withholds
foldable factors unless explicit realized protection precedes decimation.
Legacy rectangular TODs are structurally excluded from native aggregation.
The exact ten-path source disposition and canonical validation are recorded in
the [G4 replay handoff](../handoff/WP7_G4_REPLAY_001_D2_TOOLING_2026-08-31.md).

D2 remains open. A separate reviewed unit must establish an immutable,
network-native in-memory producer/observer for native-rate prefilter and
post-cleaning residual planes on each accepted D1 network axis, together with
route-specific source masks and realized pre-decimation line-operator
evidence. Only then may the Beammap, Science, and OOF corpus assess envelope
sensitivity or line/fold eligibility.

Fresh canonical replay verification passes 26 focused D2 tests, Python syntax
compilation, 130 configuration tests, all four mode kits, 8/8 compact
compatibility cases, 100% surface coverage, all 207 baseline-tool tests, both
validation ledgers, the local `citlali_cli` build/version identity gate, and
all 832 runnable fallback-build CTests with the one established disabled test
unchanged. The fallback executable and CTest results are supplemental local
regression evidence, not reproduction of the accepted Spack-backed V2
campaign. No affected-mode reduction is triggered because this unit changes
no application route, configuration, numerical operator, or product.

## 2026-08-31 Spack-Backed V2 Build-Environment Authority Correction

The project owner identifies `citlali-validation/v2` as the most recent
accepted end-to-end operational/application validation and confirms that it
was built and run under Spack. This acceptance is not build-environment-neutral.
Exact machine-readable provenance is in
`validation/citlali_v2_spack_validation_authority.json`; build policy remains
owned by [ADR 0014](adr/0014-spack-build-foundation.md), and portable release
composition remains separately owned by
[ADR 0015](adr/0015-release-bundle-contract.md).

The campaign is intentionally mixed-SHA. Beammap job `63725492`, OOF job
`63738161`, and point job `63752439` used exact application
`c31a60a0b74a7149d03d542966d6e35b77b8091c`, executable SHA-256
`9d3ce4f31260bbdf3f630dbaa09e0c18eb92b3ebcc8be15eb146024acd6f7f65`.
Science job `63763140` used exact child application
`187df04b21e942701cf41e6d9c50883922fd65aa`, executable SHA-256
`8ba17d8ca03668f7a56f76fc15243c984469028955cda698d2a0a168fc4424fb`.
Both executables passed their owner-run Unity Spack build gates with all 832
runnable CTests passing and the one established disabled test not run.

All four reductions used deployment profile `unity-gcc13`, Spack DAG
`nuefnc6fkaul2m5x7l2x6qbblvsxezoe`, and lock SHA-256
`84d22da445fc89dde76e3cb57efb435aaa075633c8a21d8e1b46c3cf3b830625`.
The downloaded campaign manifest has SHA-256
`c40307c124b77bad7a7377aad73b4b683e16267668296a699aff1ed1fbeb3c45`;
its eight audit reports are bound by checksum-manifest SHA-256
`dcc71fbc8dcf66de1a936f05388d6da5be65d3dabd4bc41f996d0f227638b039`.
Every mode completed with exit `0:0` and valid required provenance. This is
accepted end-to-end operational/application evidence, not a same-SHA Phase 5
successor scientific baseline, release promotion, or production expansion;
the accepted-run and intended-science-change ledgers remain unchanged.

The Spack build lane
`d9843e85ed87ba9ac8c42d8cc21f997dacbe1046` entered canonical application
ancestry through merge `4cf8db223cdfc7163bbac91972528d8c0c2dbe78`.
Both V2 source commits, integrated Native Integration Baseline
`f0f423827ab321640e0cbcb003f7bf015368f694`, canonical base
`cb3d568c701217ee0248c77f6dccd0bab7deef31`, and governance parent
`e874044c4c562fe672890495a3f4d5064e789d8f` form one locally verified ancestry.
Build adaptation remains a separately governed workstream; that separation
does not make Spack speculative.

One reproducibility gap remains. The repository retains the exact Unity
`spack.yaml` definition and its SHA-256
`d0ea4f244ea4b4b04cef78e83ef3c6c0e7e58fcc21cab0fbd94529d0b1cfcccd`,
and V2 retains the realized lock digest and DAG, but the `spack.lock` bytes
matching `84d22d...` are absent from Git and the downloaded campaign. The
different development-candidate lock/DAG cannot substitute. Reproducing or
extending this generation therefore defaults to Spack while exact-lock
reconstruction remains retained debt. Non-Spack builds are supplemental only.
Conan is legacy or explicitly owner-authorized bounded compatibility
infrastructure; material new Conan work requires a separate compatibility
work order.

## 2026-08-31 Application-Baseline And WP-7.1 Governance Reconciliation

The project owner approved a canonical reorganization around explicit
application, contract, validation, and work-program identities. The thin
[`application-baseline router`](APPLICATION_BASELINES.md) now names the Legacy
Fork Comparator, preserved legacy `gw_dev` head, Structural Refactor Baseline,
Native Integration Baseline, WP-7.1 Timestream Contract Baseline, and active
WP-7.1 Timestream Successor Program without inventing retroactive release
numbers.

The five status axes are independent: application integration, scientific
conformance, build-environment identity, validation evidence, and production
authorization. In particular,
exact integrated application `f0f423827ab321640e0cbcb003f7bf015368f694`
is the Native Integration Baseline. It contains substantial bounded scientific
and operational work but is not WP-7.1-conformant. The owner accepts the August
Spack-backed V2 campaign as the most recent end-to-end operational/application
validation—point, OOF, and Beammap at `c31a60a0`, science at `187df04b`—while
preserving that it is mixed-SHA rather than a relabeled same-SHA successor
scientific baseline. Production remains `existing_use_only` and Phase 5
remains `preparing`.

The WP-7.1 Timestream Contract Baseline is a separate scientific authority:
exact successor source
`170ecea9de1ee810da7d7e45a489a4545ccd623d` and exact closure commit
`20ba6ae5dcf0b90a24ac3e778a75eff0a1bbe2aa`. Contract closure records zero
regressions, recurrent findings, new successor findings, or unresolved
contract contradictions within the bounded scope. It does not establish
implementation conformance, observational validation, performance, readiness,
or production authorization.

The governance program lane `codex/wp7-governance-reconciliation` was created from
exact canonical `codex/refactor-mainline`
`cb3d568c701217ee0248c77f6dccd0bab7deef31`. The divergent implementation and
evidence lane is preserved at exact committed head
`49fe73e757daa1885cd23127e8441cba47e648d2`; any later uncommitted work in that
worktree is preserved but is not an immutable identity. That hold was
subsequently released by the owner decision recorded above.
Scientific-contract and mapspace-contract authoring continue independently
under their own package/WIP authority.

Canonical ADR numbering is now prospective and collision-free. The divergent
WP-7 ADR numbers 0014--0020 map to canonical ADRs 0017--0023, after the
existing canonical Spack/release/runtime-state ADRs 0014--0016. Every imported
record preserves its divergent path and introduction commit as provenance.
The machine-readable
`validation/wp7_timestream_successor_authority.json` binds the exact contract
packet and closure, the seven retained scope-limit groups, the nonconformant
reviewed predecessor application, the accepted post-closure timing, common-
grid, RTC planning/filter-bank/occurrence-speed, and AST motion/route-family
authority, and the governance hold.

The G0--G3 package is now committed and owner-reviewed. G4 replays the
preserved divergent work in bounded canonical units with exact source-commit,
path, authority, and validation bindings. D2 PSD/line tooling at `49fe73e75`
is the first candidate replay unit; D2 remains open pending a reviewed
network-native in-memory prefilter/residual producer, and filter design is not
yet authorized.

## 2026-08-30 Post-Integration Readiness And Repository Hygiene

Validated application integration identity remains
`f0f423827ab321640e0cbcb003f7bf015368f694`, the exact target of annotated tag
`wp7-native-memory-integration-20260830`. Its documentation-only administrative
descendants do not change the tested application tree. The Stage 7, first WP-7
integration, and exact Unity-tested memory-repair identities remain separately
tag-pinned. The 13 bounded source-disposition targets remain absent; no
additional source or header cleanup is authorized by this administrative pass.

The executable Phase 5 readiness record was reevaluated on 2026-08-30. It now
names the integrated Spack Adapt path rather than the superseded Conan 2 path
and records that native macOS and Unity GCC 13 build, test, installed-consumer,
and deployment-identity gates pass. Phase 5 remains `preparing`: immutable
release source/recipe archives, accepted profile locks, final release
composition, and the same-SHA four-mode candidate matrix remain open. The
completed Spack-backed V2 campaign is preserved as the owner-accepted most
recent end-to-end operational/application validation—point, OOF, and Beammap
at `c31a60a0`, science at `187df04b`. It is not relabeled as a same-SHA
successor scientific baseline or Phase 5 release promotion.

The post-integration ref/worktree census is
[`REPOSITORY_REF_WORKTREE_INVENTORY_2026-08-30.md`](../handoff/REPOSITORY_REF_WORKTREE_INVENTORY_2026-08-30.md).
It preserves all divergent lanes, tags, stashes, Codex-managed refs, dirty
worktrees, untracked user material, and reflog-only commits. One stale
administrative worktree entry for the already absent
`/private/tmp/citlali-legacy-apt-dispatch` directory was pruned with no live
path or file removal; 25 live worktrees remain. Twenty-one contained,
unattached local branches and 19 corresponding remote branches were classified
as optional retirement targets. Following separate explicit owner
confirmation, all 21 local branches were deleted with ancestry and worktree
guards; 112 local branches remain. The 19 corresponding remote branches remain
unchanged and user-controlled.

## 2026-08-29 Native Runtime Memory Architecture Repair

The owner-run V2 NGC4449 science job `63757963` reached 100.93 GiB MaxRSS
with 16 workers before stopping at the separately diagnosed lowpass-only
Wiener-template policy gate. The realized map dimensions were about 409 by
455 pixels and each ten-realization, three-array noise cube reported only
about 0.04 GB. Source inspection established that WP-7 retained several
structured representations per detector sample: cell bindings with copied
support and strings, prepared and processed cell records, per-cell update
batches, and a node-based revision/value ledger. That state narrated every
deterministic operation while duplicating the dense numerical matrices and
compact masks that already owned the calculation.

The project owner explicitly rejected that retention model without requiring
another pre-repair reduction. ADR 0016 now supersedes the runtime-ledger clause
of ADR 0013. The repair retains established dense numerical state, compact
validity/exclusion masks, row/network identity anchors, detector-scope causes,
and one bounded issue/commit gate per scan stage. It removes the per-cell
bindings, update collection, revision histories, node-based value map,
projection-cell copy, transient RTC-to-PTC cell cohort, and the unreachable
historical sample-ledger/cohort API. Historical v2 provenance and bounded
opt-in debug tracing reconstruct selected transitions on demand from the
authoritative matrices and natural-scope metadata.

This is an ownership and resource correctness repair; it does not intentionally
change RTC, PTC, mapmaking, JINC, Wiener, weight, or fruit-loop arithmetic. No
accepted-run or intended-science-change ledger entry is authorized by the
structural repair. Local focused equivalence, append-only-mask, atomic-failure,
bounded-provenance, deterministic-thread-count, and header-isolation gates are
required before commit.

Local repair validation completed with all 94 focused sci-align tests and all
832 runnable CTests passing; only the established disabled
`MapFitterLifecycle.ExactProductSequence` test was not run. The full config
preflight passed 130 Python tests, all four mode kits, all eight compatibility
cases, and every boundary audit. The baseline-tool suite passed 207 tests;
validation-ledger, intended-science-change-ledger, validation-profile,
Phase 5 readiness, generated-schema, header-isolation/link, and session-exit
checks all validated without unexpected error-level output. Phase 5 remains
in its existing `preparing` state for reasons unrelated to this repair.

Unity operational acceptance is complete for exact repair commit
`187df04b21e942701cf41e6d9c50883922fd65aa`. Spack job `63760739` exited zero,
all 832 runnable CTests passed, and only the established disabled lifecycle
test was not run. The installed executable reports
`v4.0.0-3754-g187df04b`, DAG `nuefnc6fkaul2m5x7l2x6qbblvsxezoe`, lock
`84d22da445fc89dde76e3cb57efb435aaa075633c8a21d8e1b46c3cf3b830625`,
and `binding=dag-match`; its SHA-256 is
`8ba17d8ca03668f7a56f76fc15243c984469028955cda698d2a0a168fc4424fb`.

The owner-run replacement NGC4449 job `63763140` then completed all four
fruit-loop iterations for observations 152390 and 152392 in 02:47:37 with
zero unexpected error-level records. MaxRSS was 55,654,124 KiB (53.08 GiB),
47.4% below the superseded design's 100.93 GiB result. Each observation
completed 124 scans; all 248 bounded scan records are populated and finite,
and both products explicitly record `detector_sample_expansion: false`. The
final `redu03` audit exited zero with every required science provenance family
valid, 51 files, 26 comparable products, and all 26 comparable products stable.
The final index SHA-256 is
`7288bf4dc983e0c7018af9b9a91c5ecf37fcca3cd37ffcc46325c91474026ab3`;
the audit JSON and Markdown SHA-256 values are respectively
`3c904153bbf2732a7e8c8e2c650d2e7a9bcc7a3bba807e11e09eb3c24f5a9d93`
and `79872c3c22c29dca070402b45646b1d3c61a9d1f5f727401f0ec613c2bb1f4b3`.
The separately selected full-Wiener policy was used to let the run finish; this
evidence accepts the resource repair, not a new numerical or scientific
baseline.

## 2026-08-28 Unity Build Acceptance And V2 Science-Kit Repair

The successor-build acceptance was repeated at exact application commit
`7087d9bb3316afd68c992e1a5e5fe4bb97d823fd`. Unity Slurm job `63723415`
exited zero, all 832 runnable CTests passed, and only the established disabled
`MapFitterLifecycle.ExactProductSequence` test remained not run. The installed
executable has SHA-256
`1859affb1f46123bb52c414586e3809c5ef29c9b7d9fc8e056ab021c515d3594`
and reports Spack DAG `nuefnc6fkaul2m5x7l2x6qbblvsxezoe`, lock
`84d22da445fc89dde76e3cb57efb435aaa075633c8a21d8e1b46c3cf3b830625`,
profile `unity-gcc13`, and `binding=dag-match`.

The first V2 raw-only Beammap-baseline submission, job `63724470`, then stopped
inside TolTECA's pre-launch update check before Citlali executed. The legacy
checker reduced the nearer operational tag
`wp7-timestream-integration-20260826-36-g7087d9bb` to the nonexistent revision
`wp7` and failed its repository log query. This is a version-presentation
compatibility defect, not a Beammap, configuration, or application-runtime
failure. Git-version generation now restricts describe candidates to release
tags matching `v[0-9]*` in the established build, Spack build, and Unity
refresh helper. Exact commit identity remains in the resulting
`v4.0.0-<distance>-g<revision>` string. The build-refresh regression creates a
nearer non-release tag and proves that it cannot displace the release-line
identity. Unity rebuild and acceptance remain required for this repair commit
before the Beammap bootstrap is resubmitted.

The owner-run Unity Spack acceptance completed at exact application commit
`81681ded16d71cac9bbd2c46d03c2fda57c6666a`. Slurm job `63693972` exited
zero, all 832 runnable CTests passed, and the one established disabled test
remained not run. The installed executable reports `81681ded1`, Spack DAG
`it7gtnz5gnwnemku6qwa54thijcajuu2`, deployment profile `unity-gcc13`, and
lock identity `f7614af652c5799de3049075ecd7e559a906ba6d6d0115759332608e5cc3a2ea`;
its SHA-256 is
`01ab39211d4dde0ad157aba415a07a7b566979886ea8dd0fbe465bbee0989686`.
The owner accepted the repeatable point-case build-stack differences as
scientifically negligible for that bounded case only. This does not establish
an all-mode successor baseline or authorize an accepted-run entry.

The subsequent V1 NGC4449 science submission, Unity job `63719161`, reached
the exact installed executable but exited with code 1 during configuration
validation before science processing. The frozen V1 policy combines a
nonzero fruit-loop S/N gate (`sig2noise_limit: 2.5`) with
`noise_maps.products.enabled: false`; the explicit activation contract
correctly rejects that combination because the gate consumes empirical noise
products. V1 and the failed job remain immutable historical evidence.

The canonical successor kit is now `phase4.1-v2.3`. Its science policy enables
empirical noise products while preserving the 2.5 S/N threshold, matching the
completed Stage 7 NGC4449 configuration rather than weakening the activation
gate. A focused cross-file regression test now requires enabled noise maps, a
positive realization count, and enabled empirical products whenever that
canonical science S/N gate is active. The full config preflight passes 130
Python tests, all four mode-kit policy checks, all eight compatibility cases,
and every boundary audit. TolPROJ must vendor this exact hash-checked kit before
a fresh V2 validation-suite root is initialized on Unity. No scientific
algorithm, accepted-run ledger, or intended-science-change ledger is changed.

## 2026-08-26 Spack Build-Modernization Integration

The owner directed the completed successor-build work into application
mainline before the next WP-7 audit cycle. The dedicated local branch
`codex/integrate-spack-build-modernization` starts from exact pushed
application checkpoint `a36abaebfb82d503b113de0cf4c1c6e0f6dcffc3` and
merges exact clean build-lane head
`d9843e85ed87ba9ac8c42d8cc21f997dacbe1046`. The source build lane remains an
evidence-preserving pointer and is not rewritten or deleted.

The `a36abaeb` Unity point smoke is the frozen pre-build comparison checkpoint.
Its audit JSON, Markdown report, and manifest are preserved outside Git under
`2026-refactor/archives/wp7-point-a36abae-20260826/`. This evidence does not
promote an accepted scientific baseline or change either validation ledger.

Integration carries the accepted Tula CMake/Spack dependency graph, installed
consumers, managed deployment identity, NetCDF output serialization repair,
build timing evidence, and release-composition contract without importing
`tolteca_deploy` or changing mature numerical algorithms. Mainline now has
eight library and three CLI translation units; source-graph parity is an
explicit regression gate for the established and Spack CMake paths. The Spack
path also uses the same change-sensitive build-time Git-version refresh as the
fallback build so a persistent tree cannot report a stale application commit.

Local established-build, Spack/build-tool, CTest, configuration, baseline,
ledger, schema, header, and session-exit gates remain required at the merged
candidate. The owner-run Unity gate will build that exact commit with the
modern environment and repeat the same point project for an A/B comparison
against `a36abaeb`. Until those gates pass, `codex/refactor-mainline` remains
at the pre-build checkpoint and the fallback build remains operational.

## 2026-08-26 Unity Stage 7 Completion And WP-7 Integration Candidate

The owner-run Stage 7 NGC4449 observation 152390 campaign completed from exact
application commit `3ebc2a67fc32bad69759ff45638484efabf91773`. The published
executable identity is `v4.0.0-3712-g3ebc2a67f`. All four fruit-loop iterations
each completed 124 scans, and the downloaded final `redu04` log contains zero
warning-, error-, or critical-level records. The final scan-diagnostic product
has shape 124 by 5,518 for `rms`, `stddev`, `median`, `flagged_frac`, and
`weights`; all 684,232 cells in each matrix are finite. There are 660,300
nonzero RMS, standard-deviation, and median cells, 326,995 nonzero flagged
fractions, and 484,755 positive weights.

The raw v3 sidecar reports 124 completed scans, a reconciled detector
population of 5,518 = 4,512 APT-eligible + 1,006 APT-excluded detectors, no
detector-sample expansion, and `validated_complete` bounded canonical
publication. An independent recursive check verified all six product indexes,
all 33 immutable indexed files (134,493,770 bytes), and the one explicitly
checksum-excluded operational log with no missing, extra, size-mismatched, or
digest-mismatched artifact. The final root index is the downloaded
`SCI_ALIGN_STAGE7_NGC4449_152390/.../reduced/redu04/index.yaml` with SHA-256
`e72c7c8f326d514ec0025691ca8b31206c40d0f08b7b50729fc093d7a5273040`.

Commit `3ebc2a67f` restores the second-pass diagnostic carriage required for
configured native busy-row weight suppression. The final log records 36
factor-zero suppressions across 22 scans and seven networks. The owner has
explicitly judged this restored suppression not overly aggressive. That is a
bounded disposition of this correctness repair, not acceptance of a general
successor science baseline. The campaign still lacks the same-input accepted
comparison required by the current accepted-run and intended-science-change
ledger contracts, so `validation/accepted_runs.json` and
`validation/intended_science_changes.json` remain unchanged.

The local WP-7 integration candidate preserves `3ebc2a67f` as the exact
Unity-tested application identity. Commit `aa85a2287` removes only the 13
pre-censused inactive or placeholder source files, their seven stale commented
CMake entries, and the four obsolete legacy-main config-audit exceptions.
Before removal, the active graph was verified as eight library and three CLI
translation units; none of the deleted sources was compiled or included, while
all corresponding implementation headers remained among the 733 headers
reachable from the active graph. Commit `ff7899668` repairs two reduction-audit
false negatives without changing application behavior: PyYAML `datetime`
build timestamps are valid v3 identity values, and one unambiguous config
`reduction_type` supplies mode evidence outside the historical validation-root
path convention.

The owner fast-forwarded `origin/codex/refactor-mainline` to exact candidate
`a36abaebfb82d503b113de0cf4c1c6e0f6dcffc3` and published the Stage 7 and
WP-7 integration tags. The separate build-adaptation and divergent
scientific-contract/evidence lanes remain retained until their independent
gates and evidence-preservation dispositions complete.

## 2026-08-25 Production-JINC Diagnostic Repair and Full Local Completion

The first frozen local Stage 7 NGC4449 observation 152390 production-JINC
replay completed all four fruit-loop iterations at
`8addcce62c79c1a1cad12912c1d16cfef0ed47ea`, but subsequent scientific-product
inspection invalidated it as a complete reduction candidate. Its required
124-by-5,518 scan/detector statistics product serialized all-zero `rms`,
`stddev`, `median`, `flagged_frac`, and `weights` matrices even though the maps
and other diagnostics were populated. Successful process exit and checksum-
valid publication therefore did not establish required-product validity.

The compact-v2 native Science route returned before the established
`Diagnostics::calc_stats` lifecycle. The Pointing route calculated those
statistics from the legacy PTC state before replacing the projection input
with the native prepared PTC, so even a populated result could describe the
wrong execution state. Commit
`f17c356f88584b8c817c370d9031c362a9b4cbf9` adds one shared native-consumer
diagnostic collector after native map-scan preparation in both routes. It
validates complete shapes and scan identity, then fills the existing product
matrices from the same native PTC flags and weights consumed by mapmaking.

Focused coverage verifies finite, positive RMS values, exact native weights,
and exact per-detector native flagged fractions. All 823 runnable CTests pass
with the one established disabled test not run. The required config preflight
passes 129 Python tests, all four mode kits, all eight compatibility cases, and
every boundary audit. The exact post-commit executable reports
`v4.0.0-3708-gf17c356f8` and has SHA-256
`e23a6063985c570278c2bcf4bd91666cbab7f4232e1ccb59552f1620706baea9`.

A production-data smoke used the frozen merged input with SHA-256
`13e1fbfee5f4581b90aa1f13073a0137ce42a6b28482ebb91296884ad96a51ad`,
changing only the isolated output root and the required minimum fruit-loop
count to two iterations. It completed all 248 scan executions and exited zero
with no error-level records. The final 124-by-5,518 product has 660,300 nonzero
RMS and standard-deviation cells, 660,300 nonzero median cells, 327,774
nonzero flagged fractions bounded by [0,1], and 497,107 positive weights; all
684,232 cells in every matrix are finite and no weight is negative. An
independent recursive audit verified all six indexes and all 34 immutable
files (131,904,936 bytes) against their recorded sizes and SHA-256 values.

The exact four-iteration frozen-input replay then completed all 496 scan
executions in 1h52m16.609s with no error- or critical-level records. Its final
`redu03` statistics product remains fully populated: 660,300 nonzero RMS and
standard-deviation cells, 660,300 nonzero median cells, 326,999 nonzero
flagged fractions bounded by [0,1], and 497,211 positive weights. Every matrix
cell is finite and no weight is negative. Canonical publication reports 124
completed scans, 5,518 detectors reconciled as 4,512 eligible plus 1,006
excluded, no detector-sample expansion, and validated-complete bounded
provenance. A second recursive audit verified all six indexes and 34 immutable
files (133,869,964 bytes); the root-index SHA-256 is
`f8489173bd1dbec2f9e975af44dfa6687b48e010fb705a885aff987412d41a57`.
All 8,681 warnings belong to the four previously classified fallback or
optional-diagnostic classes, with no unclassified warning.

The map comparison is informative but is not yet an equivalence gate. Against
the established July JINC reference, the candidate uses one science
observation and a canonical flux-calibrated APT, whereas the reference uses
two observations and a legacy APT. The maps have the same angular scale and
sky reference with an exact integer WCS footprint shift; central-three-arcmin
correlations after 16-arcsec smoothing are approximately 0.676, 0.809, and
0.921 for a1100, a1400, and a2000. Their coherent morphology supports
continued validation, but the input/cohort differences prevent interpreting
the residuals as implementation differences.

The repaired full replay's nine FITS products also agree with the earlier
completed `8addcce62` replay within `rtol=atol=1e-12`. The a1100 and a1400 raw
and filtered coadds are bit-for-bit identical; the largest a2000 absolute
difference is approximately `3e-12`. Collecting the required native statistics
therefore did not materially change the established map arithmetic.

The earlier four-iteration `8addcce62` replay remains useful execution and
transactional-publication evidence, including its verified bounded provenance
and legacy `MEDRMS` transition, but it is explicitly superseded for required-
diagnostic validity. No accepted-science ledger entry has been added. The next
gate is for the owner to push exact source commit `f17c356f8`, build it on
Unity, record the Unity executable SHA-256, and perform one campaign reduction
confirmation. Scientific acceptance remains separate because no same-input
established reference exists for this one-observation canonical-APT campaign.

## 2026-08-24 Bounded Native Scientific Provenance

The owner rejected the proposed compressed NetCDF encoding of exhaustive
native detector-sample lineage. Runtime sample state, canonical scientific
provenance, and diagnostic tracing now have separate contracts under ADR 0013.
The native-required Science route publishes the bounded
`citlali-native-cohort-product-provenance-v3` contract: authoritative
observation/APT/input/config/software identities, one observation-wide record
per APT detector exclusion, named causes at their natural scope, reconciled
scan populations, detector-scope weight/map identities, and final product
checksums. It neither serializes nor hashes a complete detector-by-sample
revision history. The historical v2 contract remains independently readable,
and execution repair `9c3b71e79` remains its own reviewable commit.

Detailed sample tracing is now an explicit diagnostic API, disabled by
default, with required scan/network/detector/row selection and a hard record
bound. Its products declare themselves noncanonical and carry no retention or
completion requirement. Ordinary publication never calls this API.

Native publication is fail-closed at the index boundary. Iteration completion
does not publish the reduction-root index for a native-required run. The
observation index follows validation and atomic publication of the bounded
sidecar, and the final checksum-bearing root index follows every required
reduction sidecar. Live log/profile files are classified as mutable
operational artifacts and are explicitly excluded from the immutable checksum
set rather than carrying stale checksums. The v3 sidecar records an explicit
`validated_complete` publication status, and the reduction auditor requires
it.

The frozen local 152390 native-gap campaign completed all 124 scans and all
three array maps with no error- or critical-level records. The 8,168,140-byte
bounded sidecar contains 1,006 observation-wide APT exclusions and 124 scan
summaries, declares `detector_sample_expansion: false`, and replaces the
previous roughly 835-million-record requirement. All 23 independently checked
hash bindings across the three product indices passed. The data-pathology
review is separate from completion: 77 network-step masks occurred across 39
scans, and 204 local-residual despike guard summaries reported 1,207 rejected
detector occurrences, including a maximum added fraction of 0.9598 against the
0.1 cap. These are observed-data events, not software completion failures.

All 817 runnable CTests pass with the one established disabled test not run;
the focused bounded-provenance/publication tests, Python provenance auditors,
and required config preflight also pass. The localized production JINC config
differs from the downloaded Unity merge in local paths and one explicit
scientific correction: empirical noise products are enabled because JINC
fruit-loop S/N selection requests them. The downloaded merge requested ten
noise realizations and positive S/N selection while disabling those products,
which is invalid and fails the typed validator.

The exact production-JINC replay exposed an orchestration-parity gap in the
compact-v2 native-required route rather than a sequence of independent JINC
defects. That route bypasses mature Lali orchestration and initially admitted
only a restricted RTC/PTC subset. A first separately gated execution layer now
supports exact run-local extinction FCF aggregation, native kernel carriage
through RTC and PTC, and gap-bounded full-cohort RTC execution for line audit,
Alt/Az destriping, cross-network coincidence, and detector inverse-variance
cuts. The full-cohort adapter preserves exact common-slot identity, accepts
interleaved input detector columns through stable internal grouping, scatters
back to original identities, and runs before downsampling. The production
replay now reaches the next intentional boundary, reduction learning.

The second execution layer now admits the established PTC second-pass only on
complete network cohorts within each native gap-bounded segment. Numerical
results carry an append-only runtime exclusion mask through PTC and into map
weighting; neither existing exclusions nor gaps may be removed. Post-clean
detector-outlier exclusions are applied afterward. Canonical provenance
reconciles the final mask actually consumed by mapmaking, but reduces new
second-pass and post-clean exclusions to named detector intervals and counts;
it does not publish the runtime mask. Focused tests cover complete-network
admission, rejection of incomplete groupings and mask rollback, final map
eligibility, and bounded interval causes.

The third execution layer restores ordered reduction-learning behavior without
publishing an exhaustive detector-sample ledger. Earlier-iteration RTC masks
are applied on absolute common-slot coordinates before each native RTC body;
earlier-iteration PTC masks are applied on concatenated, gap-bounded output-row
coordinates before each established PTC body. Learned detector and network
exclusions run at their configured pre-RTC, pre-PTC, and pre-map boundaries.
The exact applied pre-map detector set, rather than a difference inferred from
already-flagged samples, owns detector-weight zeroing. Bounded canonical
lineage distinguishes learned RTC flag bits, learned PTC detector intervals,
and learned pre-map detector causes with named authorities and reconciled
counts. Canonical UIDs outside the legacy learning integer domain are rejected
instead of narrowing into a different detector identity.

Focused activated-learning tests prove strict earlier-iteration selection,
both coordinate systems across a native gap, append-only PTC masks, exact
pre-map weight exclusion even when samples were already flagged, all three
bounded cause authorities, and oversized-UID non-aliasing.

The fourth execution layer restores the established seeded noise-realization
assignment and native science-projection arithmetic. The detector-by-
realization sign matrix remains runtime state. Canonical provenance records
only the effective realization and assignment dimensions, positive/negative
population counts, the deterministic assignment digest, and the named native
projection authority; it explicitly does not serialize assignment values.
Both shared-sign and per-detector randomization shapes fail closed, and every
runtime sign must be exactly minus or plus one. An identical-time fixture
proves exact native/legacy JINC noise-map arithmetic.

The fifth execution layer restores the mature fruit-loop order without a
second feedback algorithm: previous-map subtraction precedes each PTC body,
source-subtracted weights and empirical-noise maps follow PTC, model add-back
precedes final mapping, and the configured policy selects retained or
recomputed weights. Detector-specific native pointing is supplied through the
existing precomputed-pointing carrier to the established map-to-TOD sampler,
including its JINC interpolation, threshold, adaptive-support, and kernel
rules. Pass-through PTC groups receive the same deterministic model transform
without being sent through the cleaner. Final map projection uses an
append-only transient state overlay while the committed PTC projection remains
the provenance comparison authority.

Canonical fruit-loop provenance remains bounded: iteration, interpolation
mode, model-map count, source-model/noise-pass/weight-policy decisions,
subtraction and add-back population counts, and a named support authority. It
explicitly does not serialize projected detector-sample values. Focused tests
prove exact reuse of the established feedback arithmetic, ordered native
subtraction/add-back, pass-through transformation, append-only projection
state, and bounded serialization.

The CLI builds, all 821 runnable CTests pass with the one established disabled
test not run, and the required config preflight passes 129 Python tests, four
mode kits, eight compatibility cases, and every authority audit. The next
exact production-JINC replay reaches the remaining native outer-context guard:
152390 carries 32 valid context samples on each side of its inner scan
interval. Native context carriage remains required before the clean-commit
JINC replay and one exact-SHA Unity confirmation.

## 2026-08-24 Build-Time Git-Provenance Refresh Repair

The Stage 7 Unity workflow exposed that a successful build after changing Git
commits could compile current source while retaining an older embedded Citlali
revision. Tula's Git-version helper queried Git only during CMake configuration;
its generated-header target depended on the already-existing header and had no
input edge that changed when HEAD moved. A build-only invocation therefore had
no reason to refresh `citlali_config/gitversion.h`, making `citlali --version`
and reduction provenance potentially stale even when compiled implementation
files were current.

The active Citlali graph now adds an always-run build dependency ahead of the
existing generated-header target. It resolves the current short revision and
`git describe` identity, rewrites the header atomically only when that identity
changes, and otherwise leaves its contents and timestamp untouched. A Git
identity change therefore recompiles the version-dependent objects in the same
build invocation, while an unchanged checkout retains a true no-op build. A
missing Git executable or unreadable checkout fails the provenance refresh
instead of silently reusing an unverifiable identity.

The build-system regression creates a temporary Git repository and executable,
builds its first commit, advances HEAD, and proves that a second build without
reconfiguration embeds the new revision. It also proves that a following no-op
build does not rewrite the generated header. The real Citlali target reproduces
both outcomes: the first identity refresh recompiles and relinks the dependent
objects, and the next build performs no compilation or link. The complete
local surface passes all 800 runnable CTests with the one established disabled
test not run, all 205 baseline-tool tests, and the full required config gate:
129 unit tests, all four mode kits, and all eight compatibility cases. A final
owner-run Unity confirmation remains pending.

## 2026-08-24 Native Explicit-MJD Pointing-Support Repair

The owner-run Stage 7 NGC4449 science reduction for observation 152390
successfully admitted its observation-matched, pointing-flux-calibrated APT v2
and reached native RA/Dec geometry, then failed because the native pointing
offset model used the narrower common science telescope grid as the support for
two pointing-derived offset values. Exact detector timestamps may legitimately
extend just beyond that common grid while remaining inside the explicit MJD
bracket supplied by pointing observations 152389 and 152391, so the strict
no-extrapolation guard rejected a supported target.

Two-value native pointing offsets now use their positive, increasing explicit
MJD pair as the interpolation support, converted through the established
MJD-to-Unix utility. Only configurations without an explicit MJD pair retain
the observation-span support. Constant offsets are unchanged, and the native
model continues to reject evaluation outside the applicable calibration or
observation support; this repair does not permit extrapolation.

Focused regressions prove that exact native timestamps outside the common grid
but inside the explicit calibration bracket are accepted, that targets outside
the calibration bracket remain rejected, and that the no-explicit-MJD fallback
retains common-grid support. Both the 10-test native-carrier suite and the
16-test astrometry/native suite pass. The CLI builds, all 799 runnable CTests
pass with the one established disabled test not run, all 205 baseline-tool
tests pass, and the full required config gate passes 129 unit tests, all four
mode kits, and all eight compatibility cases. The validation and science-change
ledgers, profile registry, and Phase 5 readiness report also validate. Owner-run
Unity replay of the Stage 7 science reduction remains pending.

## 2026-08-24 Canonical APT v2 Pointing-Flux Calibration

Citlali now owns issuance and admission of immutable
`citlali-observation-fluxcal-apt-v2` children from an ordinary fresh
matched-v2 parent. The public `issue-fluxcal-apt-v2` operation verifies the
parent, a closed TolProj request, the request/report digests, exact observation
and cohort bracket identity, and one positive finite binary64 correction for
each TolTEC array. Publication is no-replace and receipt-last, followed by an
independent filesystem reread. TolProj remains the correction-estimation and
orchestration owner; it does not write canonical APT bytes.

The calibrated child retains the matched detector relation and changes only
positive finite `flxscale` values through typed `field-deviation` exceptions.
Nulls remain null and finite zeros remain bitwise unchanged. The authority
reference binds the matched-parent semantic identity, request digest, report
digest, and all three exact factors; each exception repeats its applicable
factor so admission proves the output by multiplication instead of recovering
a potentially rounded ratio.

A local end-to-end smoke used the downloaded Stage 7 NGC4449 152390 matched-v2
bundle: all 5,518 observation rows reread successfully, with 813 null scales
and 193 zero scales preserved and all 4,512 positive scales transformed with
zero bitwise mismatches against the requested three-array factors. The focused
seven-test canonical-v2 C++ suite and the 32 focused TolProj integration tests
pass. The complete Citlali surface passes all 797 runnable CTests with the one
established disabled test not run, all 205 baseline-tool tests, and the full
required config gate: 129 unit tests, all four mode kits, and all eight
compatibility cases. The complete TolProj surface passes 222 tests with one
established skip and the full Ruff check.

## 2026-08-24 Flagged Non-Finite PCA Masking Repair

The canonical Stage 7 two-observation Pointing replay with empirical map
weighting enabled exposed a processed-timestream masking defect rather than a
JINC or weighting defect. The matched-v2 APT correctly represents unavailable
detector fields as typed nulls, and the corresponding detector/sample flags
correctly exclude those payloads. RTC retained finite active samples, but the
ordinary PCA paths used multiplication by a zero/one mask. Under IEEE
arithmetic, a flagged `NaN * 0` remains NaN, so nullable flagged detector
payloads contaminated the PCA projection and made every PTC detector sample
non-finite. JINC then correctly admitted no contributors, and the empirical
global-nonprecision scale failed closed as unavailable.

All ordinary and adaptive PCA covariance, projection, and correction paths now
use explicit selection of a finite zero for excluded samples. PTC mean
subtraction applies the same rule to detector and kernel means. Flagged payloads
remain outside the numerical contract and retain their original representation
in the cleaned result; unflagged finite values and the established PCA
algorithm are otherwise unchanged. A focused regression alternates NaN and
infinity in flagged cells and proves that the eigensystem and every unflagged
cleaned sample are invariant to those excluded payloads.

The complete downloaded Stage 7 local replay succeeds with the canonical
empirical-weight configuration for both 152389 and 152391. Every unflagged PTC
sample is finite (13,333,916 and 13,467,298 samples respectively); the JINC
maps contain 307,096 and 300,853 supported pixels with maximum contributor
counts of 56,082 and 55,715; every array has a positive formal map-weight sum
and a finite empirical scale. Both observations produce valid Pointing fits,
the reduction exits successfully, and its log contains no error- or
critical-level entries. The complete local C++ surface passes all 797 runnable
CTests with the one established disabled test not run. All 205 baseline-tool
tests pass. The full config preflight passes 129 unit tests, all four mode kits,
and all eight compatibility cases.

The owner then supplied the completed Unity Stage 7 Pointing reduction from
job 63565989. The log records Citlali `v4.0.0-3693-g16dda3011`, KIDs
`04088da`, and the expected Citlali executable SHA-256
`35940cc8b96a0084a61ed350376bb274d871f41a6900fc85eac2220bef610173`.
The six-thread OpenMP reduction completed in 172.493 logged seconds with no
error- or critical-level records, marked `status.pointings_done` true, and
published both observations plus all required reduction sidecars. Its two PTC
products reproduce the local finite-eligibility counts exactly, and its JINC
support/contributor counts and empirical scales agree with the local replay.
All six Pointing-fit rows are bit-for-bit identical to the local single-thread
replay across every ECSV column.

Intake exposed validation-tool drift rather than a product failure. The general
auditor still admitted only mapmaking provenance v1/v2 and coadd provenance v1,
although the reviewed application contracts emit mapmaking v3 and coadd v2.
The preparing Phase-5 Pointing profile also still referenced the immutable
Phase-4 product contract, whose legacy FITS unit spellings are `sec` and `N/A`;
the current JINC Pointing products correctly use FITS-standard `s` and `1`.
The auditor now admits and semantically cross-checks the successor schemas, and
the preparing profile uses a new `phase5-point-products-v2` successor contract
without changing the Phase-4 snapshot. The supplied Unity reduction passes all
required provenance checks and all 27/27 classified product checks. This is
owner-supplied Unity campaign evidence, not an accepted-ledger promotion; the
Phase-5 profile remains preparing pending the coordinated validation decision.

## 2026-08-24 Stage 7 Pointing Output Completion Repairs

The downloaded Stage 7 two-observation Pointing project now completes a local
single-iteration replay after disabling empirical-weight application for this
bounded output/lifecycle check. Both 152389 and 152391 independently load their
own telescope file and matched-v2 APT, run through mapmaking, write all three
array FITS products, publish raw-timestream lineage, and participate in final
reduction provenance. This confirms the earlier telescope observation-state
replacement repair across the complete two-observation lifecycle; it is not a
claim that the separately configured empirical global-nonprecision scale gate
has passed.

The replay exposed two independent output defects after mapmaking. Invalid
Gaussian fits correctly produce non-finite optional pointing-table values and
`fit_valid=0`, but the FITS adapter attempted to serialize those values as
floating-point header cards. It now omits only non-finite optional
`POINTING.*` fit-value cards while retaining the ECSV table values and explicit
fit-validity card. The existing fruit-loop map reader already treats those
value cards as optional and requires a valid fit before consuming them. The
replay then exposed a NetCDF API mismatch in final noise-product validation:
querying a missing `comment` attribute throws rather than returning a null
attribute. Validation now enumerates attributes, remains strict for the three
noise-contract variables, and ignores unrelated variables without comments.

The owner-local Pointing compatibility fixture moved under the campaign's `v1`
directory, so the compatibility manifest now follows that existing location.
The complete local C++ surface passes all 796 runnable CTests with the one
established disabled test not run. All 203 baseline-tool tests pass. The full
config preflight passes 129 unit tests, all four mode kits, and all eight local
compatibility cases. The bounded Stage 7 replay exits successfully and writes
the final noise, post-processing, and Pointing provenance sidecars.

## 2026-08-24 Distinct OOF Reduction Identity

OOF is now a distinct public low-level reduction identity instead of being
encoded as `runtime.reduction_type: pointing`. The runtime enum, parser,
canonical TolTECA v1/v2 mode kits, compact expander, reverse converter,
baseline auditor, and provenance-facing configuration all carry `oof`
directly. Pointing and OOF remain one numerical execution family and both
dispatch to the existing `PointingTodProc`; this change does not fork or
duplicate their mature RTC, PTC, mapmaking, fitting, or output algorithms.
Exact identity remains available for future mode-specific contracts.
The changed canonical kits are versioned as successor `phase4.1-v1.1` and
`phase4.1-v2.2` artifacts so TolProj cannot confuse them with an installed
pre-change bundle.

Complete matched-v2 APT authority is admitted equivalently for Science,
Pointing, and OOF, and partial native authority is rejected for all three.
The current native numerical activation candidate remains Science-only.
Pointing and OOF therefore publish admitted matched-v2 calibration values but
continue through their established legacy numerical path until each mode has
an approved native product and kernel-support contract. Existing low-level OOF
files that say `pointing` remain valid legacy Pointing requests; new canonical
OOF kits say `oof` and select the same Pointing processor explicitly.

The complete local C++ surface passes all 795 runnable CTests with the one
established disabled test not run. All 203 baseline-tool tests pass. The full
config preflight passes 129 unit tests, all four v1 mode kits, all config
authority/boundary gates, and the six locally available OOF, Beammap, and
Science compatibility cases. OOF's two historical comparisons admit exactly
the one named `runtime.reduction_type` identity migration; all numerical
leaves remain exact. The two Pointing compatibility cases retain the recorded
missing owner-local fixture and are not represented as passed. The independent
v2 mode-kit validator also passes all four modes with the revised OOF policy
digest. The coordinated TolProj vendor update remains the closeout gate for
this candidate.

## 2026-08-24 Telescope Observation-State Replacement Repair

The owner-run Stage 7 two-observation Pointing reduction passed compact-v2
admission and the repaired constant-offset evaluation. During initial geometry
for the second observation, 152391, native telescope capture rejected
`alt_phys` under its finite/shape contract. The reduction-lifetime
`Telescope` compatibility object retained derived tangent-plane fields created
while preparing 152389. The next telescope load overwrote configured raw
fields but did not clear the observation-owned data/header maps, so the stale
152389 `alt_phys` entered the 152391 native snapshot with the earlier
observation's cardinality and values. The same behavior could also retain an
optional raw field or header omitted by a later telescope file.

The telescope file boundary now clears only the observation-owned data and
header containers immediately before every load. Reduction-wide telescope
configuration remains intact. The next observation therefore constructs its
raw trajectory solely from its own file, and missing optional inputs remain
missing instead of inheriting prior values. A pipeline regression seeds stale
raw, derived, and optional-header state and proves that all are replaced before
the next loader runs. This changes no telescope values within an observation,
interpolation, pointing offsets, RTC/PTC, mapmaking, or product contract.

Local verification builds the complete CLI, passes all eight focused telescope
pipeline cases and all 68 SCI-ALIGN cases, and passes all 793 runnable CTests
with the established single disabled test not run. All 203 baseline-tool tests
pass and both ledgers are valid. The config preflight passes all 127 unit tests,
all four mode kits, and the six locally available OOF, Beammap, and Science
compatibility cases. Its two Pointing cases retain the recorded missing
owner-local `point/refactor/70_reduce.yaml` fixture and are not represented as
passed.

## 2026-08-23 Native Constant Pointing-Offset Support Repair

The owner-run Stage 7 Pointing reduction using repaired matched-v2 APTs passed
canonical admission and reached native telescope/offset construction, where it
failed with `native pointing-offset target is outside support`. TolProj's
Pointing kit supplies one finite azimuth value and one finite altitude value,
both zero. That is the established constant-observation offset model, but the
native evaluator incorrectly subjected it to the support bounds required only
for two-value interpolation. Exact delivered detector timestamps may extend
slightly beyond the legacy common-slot grid while remaining inside the raw
telescope trajectory, so a valid constant model was rejected.

The native evaluator now applies the no-extrapolation support guard only to a
genuine two-value interpolation model. A one-value model remains constant at
every finite exact native target time; raw telescope interpolation retains its
independent strict measured-support guard. Focused coverage proves constant
azimuth/altitude values on both sides of nominal common support and proves a
two-value model still rejects the same request. This changes no reconstructed
timestamp, telescope interpolation, offset value, detector relation, RTC/PTC
kernel, mapmaker, or product contract. The complete 792-test runnable CTest
surface passes with the established single disabled test not run, and all 203
baseline-tool tests plus 137 subtests pass. The config preflight passes all
127 unit tests, all four mode kits, and the six locally available OOF,
Beammap, and Science compatibility cases. Its two Pointing cases retain the
recorded external owner-fixture gap and are not represented as passed.

## 2026-08-23 Canonical APT v2 Typed-Null Issuance Repairs

The first owner-run Stage 7 Pointing reduction using project-local matched-v2
bundles exposed a producer/consumer contract inconsistency. The observation
issuer correctly made every copied Beammap-baseline field nullable and marked
it `copy-seed-or-null`, but retained the baseline field's
`missing_policy: reject`. General matched-bundle verification did not check
that policy, so publication and TolProj validation succeeded; the stricter
typed detector-relation admission then correctly rejected the bundle because
an unmatched detector requires an explicit typed null.

The issuer now records `missing_policy: typed-null` for every copied baseline
field, and general matched-bundle validation independently requires the same
policy. The public protocol regression now issues and rereads a TolProj-style
bundle, admits its typed detector relation, proves a matched baseline `flag`
is retained, proves an unmatched `flag` is null, and rejects a copied-field
policy changed back to `reject`. This changes no target/seed choice, detector
identity, finite copied value, Pointing numerical algorithm, RTC/PTC,
mapmaking, or Beammap baseline bytes.

The first owner-run regeneration with that repair exposed the companion value
conversion defect. A selected 137389 seed carried
`cal_amp_over_fit_amp` as the baseline's permitted `nan-token`; the issuer
declared the matched field `typed-null` but copied the raw NaN, so its own row
validator correctly rejected publication. Matched-v2 issuance now normalizes
both baseline nulls and permitted baseline NaNs to the one declared typed-null
representation. Finite selected-seed values remain exact, and independent
matched-bundle verification reconstructs the same normalization rule. The
public protocol regression includes this production-shaped matched-seed NaN
case and completes a filesystem reread plus typed detector-relation admission.

The owner removed the three defective project-local Stage 7 bundles rather
than retaining them as evidence, so TolProj may regenerate the original labels
after deployment. The verified observation 137389 Beammap baseline remains
reusable and unchanged. Local verification builds the affected test targets,
passes all 791 runnable CTests with the established single disabled test, and
passes all 203 baseline-tool tests plus 137 subtests. The earlier config
preflight result for this branch remains 127 unit tests, all four mode kits,
and all six locally available OOF, Beammap, and Science compact-compatibility
cases. Its two Pointing cases remain unavailable because the owner-local
`point/refactor/70_reduce.yaml` fixture is absent, the same recorded external
input gap as the parent candidate; therefore the local `--require-all` config
gate is not represented as complete.

## 2026-08-23 Legacy Pointing APT Admission Repair

The first owner-run Stage 7 Pointing setup exposed a compatibility regression
at the APT format boundary. TolProj correctly supplied the established
observation-matched Pointing ECSV, but Citlali routed every APT locator through
compact-v2 root-manifest admission. The strict guardian correctly rejected the
legacy filename because it was not an absolute `manifest.ecsv` locator.

Citlali now dispatches explicitly on the fixed compact-v2 root name:
`manifest.ecsv` receives strict v2 verification with no fallback, while every
established non-manifest APT ECSV uses the restored legacy loader. The load
remains transactional, and a rejected manifest cannot be reinterpreted as a
legacy table. This changes no APT values, matching, detector filtering,
Pointing numerics, ALIGN, RTC/PTC, JINC, or TolProj behavior. Stage 7 may use
the unchanged legacy Pointing products for observations 152389 and 152391 and
the explicit matched-v2 science product for observation 152390.

Local verification passes all 647 runnable C++ tests with the established
single disabled test and builds the complete CLI. The required config gate
passes all 127 unit tests and all four mode kits; its six locally available
OOF, Beammap, and Science compact-compatibility cases pass. The two Pointing
cases remain unavailable because the owner-local
`point/refactor/70_reduce.yaml` fixture is absent, the same recorded external
input gap as the parent candidate.

## 2026-08-23 TolProj-Orchestrated Observation APT v2 Candidate

The controlled `issue-observation-apt-v2` producer boundary is implemented as
an integration candidate. TolProj owns project/cohort selection, exact raw/KMP
source discovery and byte binding, and realization of the established tone
matcher. Its compact SHA-pinned match request contains exact target KMP facts,
source/application ranks, matcher evidence, and selected target/seed UIDs.
Citlali remains the sole authority for target/relation validation, canonical
identities, selected-seed value copying, typed unmatched nulls, receipt-last
publication, and filesystem reread.

The operation requires one fresh verified Beammap baseline and publishes one
fresh observation-matched bundle without replacing any existing destination.
Digest disagreement and post-request source-byte tampering fail before
publication. `canonicalize-target-v2` and `migrate-v1-to-v2` remain disabled.
This candidate does not change the Beammap producer, matcher numerics, ALIGN,
JINC, RTC/PTC, detector membership, the shared APT library, or legacy APT
selection. Stage 7 remains unaccepted until the owner runs the 152390 campaign
and supplies the matched-product and science-reduction evidence.

Local candidate verification passes the complete 646-test C++ binary with the
established single disabled test, all 203 baseline-tool tests plus 137
subtests, and all 127 config unit tests with all four mode kits. The six
locally available OOF, Beammap, and Science compact-compatibility cases pass.
The two Pointing cases remain unavailable because the owner-local
`point/refactor/70_reduce.yaml` fixture is absent; this is the previously
recorded external-input gap.

## 2026-08-23 Compact-v2 Product-Index Contamination Repair

The first owner-produced Beammap compact-v2 baseline exposed a publication
boundary defect before Stage 7 Science activation. The Beammap producer wrote
the receipt-complete `.apt-v2` bundle correctly, but the later generic
reduction product-index pass recursed into that bundle and added an unbound
`index.yaml`. Public `describe-baseline-v2` verification correctly rejected
the resulting directory as containing an extra member. The adjacent
`manifest.ecsv.sha256` is the canonical five-line receipt, not a GNU
`sha256sum -c` input file.

Generic product indexing now treats every `.apt-v2` directory as an opaque
product namespace. Its parent index may list the bundle, but the indexer does
not recurse into it or write any member inside it. A regression test freezes
the bundle membership across final product-index publication. This repair
does not change APT values, Beammap fitting, native alignment, RTC/PTC, or
mapmaking behavior.

The focused SCI-ALIGN publication cases and all 67 SCI-ALIGN cases pass. All
789 runnable CTests pass with the established single disabled test not run,
and all 203 baseline-tool tests pass. The config gate passes all 127 unit
tests, all four mode kits, and all six locally available Beammap, Science, and
OOF compact cases. Its two Pointing compatibility cases remain unexecuted
because the owner-local `point/refactor/70_reduce.yaml` fixture is absent;
this is an external-input gap, not a code failure.

An already produced field bundle can be salvaged without rerunning the
Beammap by retaining the injected `index.yaml` as evidence outside the
`.apt-v2` directory, leaving every canonical member untouched, and then
passing the public compact-v2 verifier. Successful verification is still
required before the baseline is eligible for the separately gated
observation-matched producer work; Stage 7 remains unaccepted.

## 2026-08-21 Compact-v2 Native ALIGN Consumer Reconstruction Plan

The orphaned native-consumer behavior in historical commits `fd3627fc7` and
`9d9d55a54` has been reduced to a bounded compact-v2 reconstruction plan. The
historical patches remain ineligible for cherry-pick: together they mix a
superseded canonical APT v1 authority with 48 application paths spanning
alignment, KIDs ingress, RTC/PTC, pointing, mapmaking, and product provenance.

The [reconstruction plan](COMPACT_V2_NATIVE_ALIGN_CONSUMER_RECONSTRUCTION_PLAN_2026-08-21.md)
defines compact-v2 detector identity, native-time and gap invariants,
transactional gather/scatter, numerical-preservation boundaries, and seven
separately gated implementation stages. It also promotes the Beammap
correction to an explicit mode contract: detector/automatic Beammap remains
the raw/APT producer; the existing non-detector calibration-table lane remains
unchanged; and neither may acquire an observation-matched consumer lineage
merely because native timing or pointing is present.

Independent review of exact plan commit `82b086856f891873167760534b64a0811840f3cb`
returned `revise` on 2026-08-22. The revised plan distinguishes both Beammap
calibration lanes, names baseline-governed `flag` and its authorized typed
missing state, freezes exact signed-counter continuity and gap association,
and assigns immutable observation, mutable scan/chunk, and output publication
owners. See the [initial review record](../handoff/COMPACT_V2_NATIVE_ALIGN_PLAN_INDEPENDENT_REVIEW_2026-08-22.md).

Independent re-review then returned `accept` with no blockers for exact plan
commit `a3f2bf465a26048b24017ebd50876c4a2684b1b8`, tree
`3ef26b7f05413dd3a48139fb0be3fd0586a59a2b`. The
[acceptance record](../handoff/COMPACT_V2_NATIVE_ALIGN_PLAN_ACCEPTANCE_2026-08-22.md)
opens Stage 1 only: immutable verified compact-v2 bundle-to-detector-column
relation and atomic `Calib::get_apt` publication, without runtime consumer
activation. Later stages retain their separate stop gates.

Stage 1 is implemented at exact commit
`da9e1deac139f4904d059822e8518259838e45c0`, tree
`41897db2ef8468d408153c7da2110812b880c36e`. The immutable relation binds the
verified matched bundle and relation component to presentation-ranked legacy
detector columns while retaining exact target, raw network/channel, rank,
disposition, selected-seed, and baseline-governed `flag` facts. The numeric
APT compatibility view and typed relation publish through one candidate
`Calib` transaction; rejection leaves live APT and derived grouping state
unchanged.

Science and Pointing loads retain this relation. Detector/automatic Beammap
continues through its raw producer lane. Existing non-detector Beammap loading
keeps its numeric calibration-table view but explicitly discards native-
consumer lineage. No runtime consumer is activated. The
[Stage 1 handoff](../handoff/COMPACT_V2_NATIVE_ALIGN_STAGE1_2026-08-22.md)
records focused rejection coverage, public-header isolation, 736/736 runnable
CTests, the established single disabled test, 203/203 baseline-tool tests, the
complete 127-test required config preflight, and valid ledgers. That accepted
snapshot opened the separately gated Stage 2 carrier work.

Stage 2 is implemented at exact commit
`838f50249ac07bd90308f90f49397d3a38c4cd4a`, tree
`f38ef2fe1e1cacc676a250a21474dd1877208114`. Immutable observation-owned
carriers now preserve per-network delivered timestamps, exact signed packet
counters, counter discontinuities, scan-bounded contiguous runs, and the
relational association of native rows to existing compatibility slots.
Association pins the established one-candidate `std::round` behavior, the
inclusive realized-`dt/2` edge, injectivity, and exact legacy presence-mask
parity; it never synthesizes a missing detector sample.

Raw telescope trajectories and the existing one- or two-value pointing-offset
model are evaluated at each network's exact native detector times. The
pointing carrier is admitted only when every network, row interval, and sample
identity exactly matches its immutable alignment handle. Observation
publication constructs and validates the complete alignment/pointing pair
before one pointer swap, so rejected absent, stale, foreign-scope, duplicate,
nonfinite, fractional, out-of-range, or cross-handle input leaves the accepted
pair pointer-identical.

The [Stage 2 handoff](../handoff/COMPACT_V2_NATIVE_ALIGN_STAGE2_2026-08-22.md)
records 7/7 focused carrier cases, 22/22 complete SCI-ALIGN cases, 743/743
runnable CTests, the established single disabled test, 203/203 baseline-tool
tests, the complete required config gate, the CLI build, and valid ledgers.
Current common-time compatibility products and all numerical routes are
unchanged. Detector values, RTC/PTC, naive/JINC mapmaking, products, and runtime
activation remain outside this stage; Stage 3 has not begun and retains its
separate stop gate. No Unity run is required for this carrier-only stage.

Stage 3 is implemented at exact commit
`6008ec6330e7058c7c87f3a6a7e568165763f35b`, tree
`de5edb31e645bf662e4dfe82daf890f4ba38863f`. The scan admission boundary now
joins every raw KIDs source and channel to exactly one compact-v2 detector
column while retaining exact raw source, network, channel, detector-column,
output-UID, disposition, and baseline `flag` identity. The immutable mapping
distinguishes mapped-valid, mapped-invalid, and absent cells across complete
and partial cohorts. Original native flag bits are retained, and a nonfinite
value or nonzero original flag is mapped-invalid rather than being converted
into an absent or synthesized sample.

The existing measured matrices remain the value owners: admitted network
inputs and the measured mapping retain shared handles, so Stage 3 introduces
no second O(rows x detectors) value copy. A scan/chunk transaction constructs
the complete mapping, a fresh per-sample revision ledger, and a fresh monotonic
operation sequence before one owner swap. Rejected admission leaves the live
lifecycle pointer-identical; commit, rollback, or boundary destruction clears
all scan-owned mapping, ledger, and sequence state.

The [Stage 3 handoff](../handoff/COMPACT_V2_NATIVE_ALIGN_STAGE3_2026-08-22.md)
records 6/6 focused ingress cases, 28/28 complete SCI-ALIGN cases, 749/749
runnable CTests, the established single disabled test, 203/203 baseline-tool
tests, the complete required config gate, exact-commit CLI identity, and valid
ledgers. Runtime routing, RTC/PTC, naive/JINC mapmaking, products, and numerical
kernels remain unchanged and inactive. The native-required processing mode
still cannot enter RTC. No Unity run is required for Stage 3; before Stage 4,
the required small owner-reproducible native-gap fixture must be frozen
locally.

That pre-Stage-4 fixture gate is satisfied at exact commit
`6d65b151eb836e2bbd5f5f1d3bf381427800528a`, tree
`406d1784d64d6fb41e567aab083798324f871634`. The frozen
`urn:citlali:sci-align:native-gap:v1` YAML is raw-byte pinned by SHA-256
`a4dfdfe4b45638952f57f5f258badfab84f5d6ce1d022abfefc47a9e84091701`
and has a reusable test-only loader. It contains two interleaved detector
networks, exact zero/large/max-int64 output UIDs, measured values, original
flag bits, five relational slots, and one delivered network-7 packet gap with
the exact `701 -> 703` counter discontinuity. The gap remains one explicit
absent cell; it is not allocated a value or native identity.

The fixture freezes complete-cohort slot intervals `[0,2)` and `[3,5)`, exact
packet-contiguous network runs, and a factor-2 Stage 4 oracle for run-local
selected anchors and bitwise-OR original flag support. Four focused fixture
tests reject any unreviewed byte change and prove that the current Stage 2
alignment contracts materialize exactly that topology. The
[fixture-gate handoff](../handoff/COMPACT_V2_NATIVE_ALIGN_STAGE4_FIXTURE_GATE_2026-08-22.md)
records 32/32 complete SCI-ALIGN cases, 753/753 runnable CTests, the established
single disabled test, 203/203 baseline-tool tests, the complete required
config gate, exact-commit CLI identity, and valid ledgers. This test/data-only
commit does not call RTC, alter a numerical route, or activate runtime
processing. The fixture prerequisite is closed and Stage 4 RTC adapter work
may begin under its existing separate stop gate.

Stage 4 RTC contiguous-run dispatch is implemented at exact commit
`23a5cabe9fa6ec6579c91ec7c7a344339d06c993`, tree
`bd2c74f4dde97e3eb9f99b845d2f4741ee458d76`. The adapter derives maximal
complete temporal segments from the Stage 3 measured scan, dispatches each
network's detector partition one packet-contiguous run at a time, and invokes
the existing downsampler separately for every run so its stride anchor resets
at a discontinuity. Each output records ordered exact native support, selected
anchor, detector partition, common slots, and the bitwise OR of actual input
flags. Delivered flagged rows remain temporally present; nonfinite measured
values, cross-run windows, numerical-body shape drift, removed input flag bits,
and nonfinite outputs fail closed.

Five focused cases pass separately at OpenMP thread counts 1, 2, 4, and 8;
the complete SCI-ALIGN executable passes 37/37 cases; and the public header
compiles in isolation. All 758 runnable CTests pass with the established
single disabled test not run, all 203 baseline-tool tests pass, and the full
required config gate passes 127/127 unit tests, all four mode kits, and 8/8
compact-compatibility cases with zero skips or gaps. Both ledgers remain valid,
the frozen fixture digest is unchanged, and the exact implementation-boundary
CLI is `v4.0.0-3672-g23a5cabe9` with binary SHA-256
`88bc483ca7fe9a3ee8a26be73e1505cf6504e3be8391a737be9f0358d412c89a`.

The [Stage 4 handoff](../handoff/COMPACT_V2_NATIVE_ALIGN_STAGE4_RTC_DISPATCH_2026-08-22.md)
records the complete evidence. This stage does not call `RTCProc::run`, change
an RTC numerical kernel, enter PTC/PCA or mapmaking, publish products, or
activate a production route. RTC product writing remains disabled and the
native-required mode still cannot enter production RTC. No Unity run is
required at this boundary. Stage 5 PTC/PCA cohort gather and transactional
scatter may begin as a separate commit, with its stop gate before mapmaking.

Stage 5 PTC/PCA cohort gather and transactional scatter is implemented at
exact commit `35a61eaaf91722ac7167bfb90d1029f09b4d1df2`, tree
`11b7c62726f3678fb54ef5f0513935dc0d0e0383`. The adapter accepts only a
complete Stage 4 RTC dispatch that exactly matches the admitted scan's run
inventory, raw inputs, detector partitions, run boundaries, ordered support,
and anchors, with internally consistent recorded ORed flags. It builds a
separate detector-level cohort for every contiguous Stage 4 segment, so PCA
cannot bridge the frozen packet gap.

Ordinary `all`, `nw`, `array`, and per-detector groups use exact typed relation
membership, including noncontiguous presentation-ranked columns. Enabled
`corr_nw` delegates subgroup selection to its established grouping body and
preserves ungrouped columns as pass-through. Unsupported group identities and
second-pass/windowed requests fail closed. Excluded cells use checked finite
private placeholders; the established optional-mode compatibility authority
runs before a grouping or cleaner body; and both PCA-invalid and pass-through
cells preserve the exact finite RTC value entering PTC.

The scan/chunk ledger now stages the complete scatter before one swap of
sparse current values and dense revisions. Foreign, stale, duplicate,
identity-changing, shape-changing, or nonfinite results leave both unchanged
and may be corrected and retried under the same issued operation. A successful
scatter advances each affected anchor revision exactly once and records a
monotonic committed operation inside the existing scan/chunk owner.

Six focused Stage 5 cases pass separately at OpenMP thread counts 1, 2, 4,
and 8; the complete SCI-ALIGN executable passes 43/43 cases; and the public
header compiles in isolation. All 764 runnable CTests pass with the established
single disabled test not run, all 203 baseline-tool tests pass, and the full
required config gate passes 127/127 unit tests, all four mode kits, and 8/8
compact-compatibility cases with zero skips or gaps. Both ledgers and all
boundary audits remain valid, and the frozen fixture digest is unchanged.

The [Stage 5 handoff](../handoff/COMPACT_V2_NATIVE_ALIGN_STAGE5_PTC_COHORTS_2026-08-22.md)
records the complete evidence. This stage does not alter an established RTC
or PTC numerical kernel, enter naive or JINC mapmaking, publish products, add
public `Engine` state, or activate a production route. No Unity run is required
at this boundary. Stage 6 native science pointing and map projection may begin
as a separate commit, with its stop gate before output-lineage claims or mode
activation.

Stage 6 native science pointing and map projection is implemented at exact
commit `d09234f37b2eda851f35106d994be2620e2468bc`, tree
`12137d9701025ac6c3faa6e40eb6f44e1c56ba39`. The immutable projection is
constructible only from the exact Stage 3 measured-scan handle retained by a
successfully committed Stage 5 operation. It freezes every rectangular
consumer cell's exact network-native identity, post-PTC revision and value,
validity state, native latitude/longitude pair, detector binding, and current
map index. Missing cells are never materialized; invalid cells remain present
but flagged and cannot project.

Before either mapmaker can mutate a destination, the adapter revalidates exact
sample values and flags, pixel axes, resolved map grouping, map indices, typed
output UID/array/flag identity, and detector offsets. Stale, foreign,
incomplete, duplicate, unequal, nonfinite, unresolved, or synthetic
candidates fail closed. The opt-in naive and sequential/parallel JINC entry
points then execute their existing accumulation bodies with only the pointing
source selected from the admitted native snapshot. JINC's established unique
map-owner preflight remains in force.

Six focused Stage 6 cases pass, including bit-exact identical-time equivalence
with naive checksum `8052882556844240840`, JINC checksum
`4269599267376700904`, and exact JINC repetition at OpenMP thread counts 1, 2,
4, and 8. The complete SCI-ALIGN executable passes 49/49 cases; all 770
runnable CTests pass with the established single disabled test not run; all
203 baseline-tool tests pass; and the full required config gate passes 127/127
unit tests, all four mode kits, and 8/8 compact-compatibility cases with zero
skips or gaps. Both ledgers and the session-exit audit remain valid, and the
frozen fixture digest is unchanged.

The [Stage 6 handoff](../handoff/COMPACT_V2_NATIVE_ALIGN_STAGE6_SCIENCE_PROJECTION_2026-08-22.md)
records the complete evidence. No ordinary runtime route, output lineage,
product publication, or numerical kernel is changed or activated. No Unity
run is required at this boundary.

Stage 7 is now implemented as a local activation candidate at exact commit
`36f6ada25d06f2236dfcd279d53c6afc40298cb1`, tree
`40099545347326aed03df7be22bcc7cfe74e0e7d`. An ordinary Science observation
activates the native-required route only with one complete verified compact-v2
matched relation and its exact native alignment/pointing carriers. That route
is exclusive: it does not run the legacy common-grid RTC/PTC pass first, and
it does not advertise or create legacy RTC/PTC TOD or diagnostic products.
The established RTC/PTC numerical bodies run on admitted native runs/cohorts,
and the established naive or JINC body projects measured cells through the
Stage 6 native pointing snapshot.

The observation-owned `citlali-native-cohort-product-provenance-v2` lineage
binds compact bundle/relation, raw manifest, alignment, pointing, scan
operation, RTC support, PTC groups, revision transitions, detector weights,
eligible map inputs, and product occurrence. JINC occurrences additionally
bind the processing configuration and actual native scan trace. Required
lineage is committed with the scan, and final product-index replacement is
deterministic and atomic after required-product existence checks.

Mode routing remains deliberately asymmetric. Pointing fails closed when
native authority is present because the current low-level identity cannot
distinguish Pointing from OOF. OOF remains inactive. Detector/automatic
Beammap remains the raw/APT producer; non-detector Beammap remains the existing
calibration-table consumer; neither can request matched-consumer lineage.

The candidate domain also fails closed on operations that lack native support
lineage: polarimetry, extinction, RTC kernels, cross-network RTC observers,
line audit, AltAz destriping, nonzero raw/processed detector outlier cuts,
learning, noise maps, TOD output, source-mask radii, PTC second pass, fruit
loops, weight validation, duplicate-tone exclusions, and outer scan context.
Only disabled, naive, or JINC mapmaking is admitted. These restrictions must
be made explicit in the first Unity Science config; they are not silently
discarded.

All 66 SCI-ALIGN cases pass at OpenMP thread counts 1, 2, 4, and 8. All 788
runnable CTests pass with the established single disabled test not run; all
203 baseline-tool tests pass; the full required config gate passes 127/127
unit tests, all four mode kits, and 8/8 compact cases; and both ledgers,
Phase 5 readiness validation, and the 733-dependency session-exit audit pass.
The frozen raw execution census remains exactly 48 records with digest
`efd347b41857542b770de90c9c383a254fbb5a4890988f3b1da43f27de4bcf9f`,
zero review-required entries, and no drift. The exact CLI is
`v4.0.0-3678-g36f6ada25` with local binary SHA-256
`95c53af60db30a353b6bfd8e2badcbb368a16d112fb04f876218183cdab84a7a`.

The [Stage 7 candidate handoff](../handoff/COMPACT_V2_NATIVE_ALIGN_STAGE7_ACTIVATION_CANDIDATE_2026-08-22.md)
records the implementation, bounded config domain, complete local evidence,
and owner checklist. Campaign 1 preparation is frozen at exact package commit
`39138fc24aa762ceb3dda8a471ffe1747f359d1c`, tree
`9191007a1f50f611cba7ee0487d345e00de2edcc`, under
[`validation/campaigns/SCI-ALIGN-STAGE7-UNITY-001/campaign-1-native-gap/`](../validation/campaigns/SCI-ALIGN-STAGE7-UNITY-001/campaign-1-native-gap/README.md).
The campaign-only final overlay selects naive projection, disables every
unsupported operation and the nonzero-context Science FIR, and retains the
supported network-local RTC, PCA, and weighting bodies. Its preflight passes
four focused positive/fail-closed tests and emits the explicit merged config,
numbered-source inventory, override origins, and policy digest. The full
required config gate remains green: 127/127 unit tests, four mode kits, 8/8
compact cases, and zero skips or gaps. Bundle/raw admission, exact native
carriers, zero duplicate tones, and realized zero outer context remain
owner-observation checks and are not prefilled.

Stage 7 is not accepted or production-ready. Campaign 1 is prepared but not
launched. Its next gate is owner selection of one conforming small matched-v2
Science observation, explicit deployed merged-config review, and owner-run
Unity execution. The remaining campaign sequence is identical-time/no-gap
legacy comparison, same-scan naive/JINC, detector or automatic Beammap
producer regression, and non-detector Beammap calibration-lane regression,
all with exact source, binary, config, input, log, index, and retained-product
evidence.

## 2026-08-21 JINC Parallel Ownership Reconstruction

The independently accepted SCI-MAP-002 ownership contract has been
reconstructed on the current convergence line without replaying historical
`jinc_mm.h`. The implementation rejects map-index cardinality mismatches,
invalid or duplicate detector ownership, and incompatible signal, coefficient,
conditioning, coverage, kernel, or noise destinations before contribution
diagnostic allocation, destination mutation, output side effects, or the
parallel launch. The reconstruction adapts the old contract to today's JINC
state by including the absolute-denominator and contributor-count destinations
introduced after the original repair.

The established worker suffix beginning at `grppi::map` is byte-identical to
parent `c67f12120ca29f0c2d603fd551146635ef7b3782` (SHA-256
`5d3030566e7616139c73061f8f7556078a4e2e5b9be504577fc2fa6466309ccf`).
The focused six-case suite passes at 1, 2, 4, and 8 OpenMP threads; all 28
focused current-JINC tests pass; the CLI builds; all 732 runnable CTests pass
with the one established disabled exact-product-sequence test not run; all 203
baseline-tool tests pass; the 127-test required config preflight passes all
four mode kits, 8/8 compact-compatibility cases with zero skips, 100% compact
surface coverage, and every authority audit; and the 60-record validation and
three-change/five-integration-commit science-change ledgers validate.

No Unity rerun is required for this contract-only reconstruction. The accepted
`redu04` run used detector-grouped JINC mapmaking, the admitted domain is the
already governed unique per-detector ownership path, and neither worker
arithmetic nor valid-path output changed. The accepted targeted Unity result at
`e77460cff` therefore remains the science authority beneath this fail-closed
hardening. General JINC promotion remains bounded by the four deliberately
unavailable large FITS products. See the
[reconstruction record](../handoff/JINC_PARALLEL_OWNERSHIP_RECONSTRUCTION_2026-08-21.md).

## 2026-08-21 APT / ALIGN / JINC Convergence Audit

The exact Unity-tested JINC implementation
`e77460cffad49387795009539d6abc7e370e8b58` is now the application authority
for the targeted working-support incident repair. Local convergence branch
`codex/converge-apt-align-jinc` starts at that tested commit and carries the
documentation-only `redu04` validation record at parent
`91f42ccdc8ce9a4e6811f2f03857180d50d21345`. The tested tree is byte-identical
to local repair tree `59a142b334a4d7882f85f031ba090cdd74171839`;
the local cherry-pick history remains an equivalence backup and is not another
replay source.

The frozen [convergence audit](../handoff/APT_ALIGN_JINC_CONVERGENCE_AUDIT_2026-08-21.md)
accounts for all 76 commits on the historical SCI-ALIGN Lissajous line plus
the relevant side branches. None of the 76 commits is eligible for direct
application replay: ten touch application sources but remain an unaccepted
old-base repair, diagnostic-only mapmaking/configuration, or incomplete PTC
product repair; the other 66 are diagnostic tooling, generated evidence,
campaign/transport mechanics, or an unrelated handoff.

The audit also corrects the ancestry implied by merge subject `a71fce419`.
That merge contains compact APT v2 plus SCI-ALIGN native-cohort foundation
`c87d5693d`, but not consumer commits `fd3627fc7` and `9d9d55a54`. Those
patches are based on the superseded canonical APT v1 lineage and have no
independent exact-SHA acceptance record, so they must be reconstructed against
compact v2 rather than cherry-picked. Independently re-audited JINC ownership
repair `e6c8d1261` has now been cleanly reconstructed and locally validated on
the convergence line. PTC metadata repairs `7fc59344c` and `5c6309125` remain
a separate conditional lane, with the latter's fresh-root Unity replay still
pending.

The frozen audit itself changed no application code, production status, remote
ref, or general JINC/ALIGN/APT acceptance. Its first proposed reconstruction
has since passed the governed local gates above; broader application
integration remains blocked on the compact-v2 native-consumer reconstruction,
its independent review, and owner-controlled push.

## 2026-08-21 JINC Working-Support Incident Repair — Targeted Unity Validation Passed

The owner-provided Unity validation Beammap for observation 148670 completed
under JINC after the inactive-notch provenance fix but failed scientific
validation. The controlled comparison held the observation and merged
configuration fixed: current naive reduction `redu02` retained 4,829 good
detectors and had median map RMS `1.80e-7`, while current JINC reduction
`redu03` retained 462 good detectors, rejected 4,754 for signal-to-noise, and
had median map RMS `4.12e-6`. The byte-identical older JINC configuration at
`cfae989c` retained 4,973 good detectors. This exact application snapshot is
therefore rejected for JINC scientific use but remains diagnostic evidence.

The bounded incident repair is prepared on
`codex/repair-jinc-working-support` from exact failed application base
`a71fce4198769a88c6c0c85fc035ec3496ccbe03` plus the retained inactive-notch
hotfix `5ef2d011660d7d7d3e17e4a30874003f713746b5`. It leaves JINC accumulation,
signed `N/C`, formal `C^2/Q`, dimensionless cancellation conditioning, cache
geometry, phase sampling, and the ordinary mapmaking path unchanged. After
formal finalization it now applies the already governed `coverage_cut / 10`
normalization-support rule to the formal coefficient plane as a downgrade
only, atomically clearing rejected signal, coefficient, coverage, kernel,
noise, and persisted support pixels. A zero cut retains all formally supported
pixels. `MapBuffer::cov_cut` also receives a deterministic zero default for
directly constructed test and library buffers; configured reductions continue
to supply their requested value.

The focused production regression proves that a denominator which passes the
formal `2*gamma_n` resolution rule but would realize `1e10`-scale working-map
values is rejected by the empirical support floor, while seven ordinary pixels
remain exactly unchanged. All 22 focused JINC contract tests pass. The CLI and
all separate test targets build; 726/726 enabled CTests pass with the one
pre-existing disabled exact-product-sequence test not run. The complete
baseline-tool suite passes 203 tests plus 137 subtests. The required config
preflight passes 127 tests, all four mode kits, 8/8 compact-compatibility cases
with zero skips, 100% compact-surface coverage, and every authority audit. The
inactive-notch hotfix's new `run_tod_notch` shadow comparison is now explicitly
classified in the raw-execution census: 48 records, digest
`efd347b41857542b770de90c9c383a254fbb5a4890988f3b1da43f27de4bcf9f`, zero
review-required entries, and no drift.

The owner-run Unity rerun `redu04` passed that targeted incident gate with
Citlali `v4.0.0-3657-ge77460cf`, KIDs `04088da`, and Tula `f30f81d`. Its
requested and merged configuration hashes are byte-identical to failed JINC
run `redu03` (`d81ac8b1...` and `5035d010...`, respectively). The repaired run
retained 4,973 good detectors, rejected 181 for signal-to-noise, had median map
RMS `1.036e-7`, built all three empirical templates from 500 detectors each,
used template calibration for 5,133 of 5,234 detectors, found 494 reference
candidates, and bounded the final kernel peak at `7.798`. The failed run had
462 good detectors, 4,754 signal-to-noise rejections, median map RMS
`4.124e-6`, no empirical templates, 51 reference candidates, and final kernel
peak `1.403e4`. The healthy naive comparison retained 4,829 detectors with
median map RMS `1.800e-7`; the repaired detector yield also exactly restores
the older controlled JINC result's 4,973 detectors. The `redu04` log contains
zero error- or critical-level records and completes normally. Working-support
downgrades were active on 7,810,611, 9,901,143, and 9,859,003 pixels in the
three iterations, directly connecting the repaired behavior to the intended
support-floor mechanism.

This is accepted targeted Unity evidence that the JINC working-support defect
is repaired for observation 148670. It is not yet a complete validation-ledger
product snapshot: the local retrieval intentionally omits four indexed large
FITS products (all three good-detector cubes and the a1100 bad-detector cube),
so strict full-product comparison and general JINC promotion remain pending.
The retained small products, log, configuration snapshots, provenance, fit-QC
table, and compact APT v2 bundle are sufficient for the incident verdict and
are inventoried in
`handoff/JINC_WORKING_SUPPORT_UNITY_VALIDATION_2026-08-21.md`. No push,
production authorization, or unrelated JINC numerical broadening is performed
or implied.

## 2026-08-19 OWNER PRIORITY: APT-PROD-003 compact v2

APT-PROD-001/002 v1 histories remain immutable evidence, but new v1 issuance
and ordinary v1 admission are stopped. The valid 148669-to-148670 v1 product
is 249,525,124 bytes; 233,948,454 bytes are 261,700 repeated per-cell
transformation records for a 3,541,490-byte scientific table. The owner has
classified this as a contract-design defect.

The active APT-only repair is [compact v2](CANONICAL_APT_V2.md), a normalized
content-addressed ECSV bundle with one root manifest/receipt. All APT-dependent
baseline generation, pointing validation, consumer conformance, and scientific
acceptance remain suspended until the exact 148669/148670 equivalence, size,
determinism, relocation, tamper, guardian, and publication gates pass. No
ALIGN, JINC, map, RTC/PTC, CAL, TolTECA, Unity, or production work is activated
by this status.

This is the living roadmap and completion ledger for the Citlali refactor.
Update it when a phase gate, governing decision, or validated snapshot changes.

The current implementation checkpoint provides the compact v2
model, deterministic ECSV component codecs, content-addressed root bundle,
receipt-last no-replace publisher, fresh Beammap baseline adapter, matched-v2
consumer guardian, and read-only `validate-bundle-v2` /
`describe-baseline-v2` public protocol. New v1 issuance is mechanically
disabled. The TolProj-orchestrated `issue-observation-apt-v2` integration
candidate is active behind its closed request and verification boundary; the
standalone target canonicalizer and v1 migration command remain fail-closed.
This checkpoint authorizes only the controlled Stage 7 campaign documented in
`CANONICAL_APT_V2.md`, not general APT-library activation or scientific
acceptance.

## Governing Decision

On 2026-07-10 the project formally adopted the five-phase roadmap from the
[independent architecture review](../handoff/EXTERNAL_REFACTOR_ARCHITECTURE_REVIEW_2026-07-10.md).
The review verdict, **sound with material reservations**, is accepted.

The original [structural refactor plan](STRUCTURAL_REFACTOR_PLAN_2026-06-29.md)
remains the historical statement of intent. This document governs current
sequencing and exit criteria where the original plan differs.

The project will improve the existing tree incrementally. It will not restart
as a broad rewrite and will not rewrite the granular history of the validated
branch. The exact validated tree will remain available for forensic review.

## Current Integration Model

As of 2026-07-31, `codex/refactor-mainline` is the canonical application
integration branch. Continued scientific, diagnostic, configuration, and
operational development remains active there. The previous
`codex/structural-refactor` and `codex/fruit-loop-calibration-reference`
branches are retained as historical pointers rather than competing
application authorities.

The successor build proceeds independently on `codex/build-adaptation` in a
separate worktree created from the application mainline. It incorporates
mainline regularly and may return only after the bounded Adapt gates pass. It
does not wholesale-merge an upstream Citlali build branch, replace the refactored
application, or mix numerical algorithm changes into build integration.

The live branch, upstream revision, gate, and import policy are recorded in
[`INTEGRATION_LEDGER.md`](INTEGRATION_LEDGER.md). The durable rationale is
[ADR 0014](adr/0014-spack-build-foundation.md).

## 2026-07-31 Spack Build Reset

The build owner replaced the Conan 2 implementation with a decentralized
Spack package graph and reconciled design. The project accepts Spack as the
successor dependency/environment foundation while retaining the bounded Adapt
strategy. Exact revisions, reproduced evidence, reported compiler/real-data
results, requirement dispositions, and entry gates are recorded in
[`TOLTECA_SPACK_BUILD_INTEGRATION_REVIEW_2026-07-31.md`](TOLTECA_SPACK_BUILD_INTEGRATION_REVIEW_2026-07-31.md).

The new architecture substantially improves the earlier NetCDF C++ export
problem and has stronger installed-package and real-data evidence. Its
installed adapter still omits NetCDF-C's include directory for independent
consumers, so Citlali retains a bounded direct NetCDF-C target. It does not
remove the need to port the full refactor, preserve provenance and tests, add
explicit HDF5/Zlib ownership, provide native Mac and Unity environments, or
define immutable release sources and a portable lock. The existing build
remains the operational path until those gates pass.

The build owner subsequently confirmed the intended deployment contract:
native macOS is supported and Unity installation is in user-owned space. The
upstream developer workflow uses sibling repositories and the Tula CMake
`Justfile`. Citlali's bounded adaptation instead owns an exact revision
manifest and materializes clean build-only Tula CMake, Tula, and Kidscpp
checkouts under ignored `build/spack-sources/`; unrelated developer checkouts
and `tolteca_deploy` are not modified. Project policy makes exact Homebrew LLVM
20 the initial Mac gate and treats containers as optional CI/troubleshooting
infrastructure, not a local prerequisite. Real-data fixture identity,
provenance improvements, and release locking remain implementation work.

The native-Mac foundation checkpoint is complete on the build-adaptation
branch. A tested preflight accepts exact Homebrew LLVM 20.1.8, Spack 1.2.2,
CMake 4.3, Ninja 1.13, the supported Spack Python launcher, the three pinned
package sources, and the current Citlali build worktree while rejecting
AppleClang, wrong Spack releases, missing repositories, and globally forced
unversioned Homebrew `libomp`.

The source-built Tula component closure now installs through a concrete
macOS Spack environment. Fourteen Tula tests and an independent installed
consumer pass under LLVM 20. NetCDF-C is constrained to explicit Spack HDF5,
Szip, and Zstandard edges after an undeclared Homebrew-header/Spack-library
ABI mix was reproduced and eliminated. The accepted upstream Tula CMake
package now supplies the normalized NetCDF C++ target without relying on
metadata that NetCDF C++ 4.3.1 does not install, so the bounded local adapter
has been removed.

The native Kidscpp checkpoint is also complete. The accepted upstream
`tula-perflibs` recipe declares exact `llvm-openmp@20.1.8` and exports that
resolved runtime to installed consumers; the local override has been removed.
Kidscpp installs from source, its independent installed consumer passes, and a
separate reader consumer opens a current raw pointing file and reads a
two-sample I/Q slice. The 2026-08-04 upstream revision cleanly separates
portable generated-input tests from the optional historical real-file test,
so an unavailable large fixture is no longer counted as a skipped success.
The project now publishes a path-independent content manifest for pointing
observation 152389, network 0, scan 2. The acceptance tool verifies its
basename, byte size, and SHA-256 before the installed Kidscpp reader opens the
external payload and reads a two-sample I/Q slice. That gate passes under the
exact native LLVM 20 graph; the historical upstream fixture is no longer an
acceptance dependency.

The full native-Mac application checkpoint is now complete locally. The
parallel Spack CMake project builds all eight active refactor implementation
sources, the production CLI, generated default/config/version headers, and the
complete compiled test surface under exact Homebrew LLVM 20 and C++23. Direct
HDF5 and Zlib ownership is explicit. A bounded Kidscpp V3 adapter preserves the
TolTEC raw-timestream boundary while the legacy build path remains available;
the constructed but unused sweep fitter is excluded only in the V3 lane.
Ceres 2, Tula 3 ECSV, and public-header isolation differences are handled by
localized compatibility code rather than algorithm changes.

All 533 enabled CTests pass in the persistent native build tree; the one
disabled map-fitter lifecycle test remains explicitly reported. The complete
123-test/four-mode config preflight passes. The installed CLI exposes the full
operational help surface, and an independent installed
`find_package(citlali)` consumer configures, links, and passes. The CLI reports
Citlali commit/dirty state, Kidscpp version, build type, exact compiler,
Wiener variant, and concrete Spack DAG hash. A persistent Ninja workflow now
separates ordinary incremental development from the slower `spack install`
packaging gate; a measured no-op build takes 0.82 seconds.

Phase 5 is still not complete. Exact first-party development revisions are now
machine-readable and checked, but immutable release source archives, a portable
release lock, the user-owned Unity environment, point smoke run, and same-SHA
four-mode validation matrix remain open. The legacy build therefore remains
the operational fallback.

The formal build-timing gate is complete. At clean source `3a4defda5`, the
native LLVM 20/Ninja campaign recorded 5.93 seconds configure, 161.60 seconds
clean build, 0.94 seconds no-op, and 173.22 seconds for the production CLI
translation unit. At clean source `4f9c7e55a`, the Unity GCC 13/Make campaign
recorded 20.16, 315.56, 4.98, and 277.38 seconds respectively. Both results
show small build-system overhead and a header-dominant CLI compile as the
development bottleneck; they do not claim a cross-host performance ranking.

The Citlali-owned release-composition contract is now defined by
[`spack/release/`](../spack/release/README.md) and
[ADR 0015](adr/0015-release-bundle-contract.md). Its validator distinguishes a
checked development candidate from a release, verifies repository inputs and
checksums, separates immutable first-party source and recipe revisions,
requires a checked audit proving every recipe resolves its accepted source,
requires one source-based lock without development paths per supported
profile, and makes buildcache trust explicit while retaining source
reconstruction. The first audit is correctly blocked for all ten first-party
package recipes: Citlali is unbound and the Tula CMake, Tula, and Kidscpp
recipes identify older sources than the accepted development revisions. No
release profile will be generated until repository-owned recipe revisions
close that mismatch. Archives, profile release locks, deployment propagation,
and the same-SHA four-mode acceptance matrix also remain open.
`tolteca_deploy` remains external and unchanged.

On 2026-08-14, isolated metadata-only commits in each owning repository bound
the ten canonical package recipes to the exact accepted source revisions. The
manifest now records the tested source and later recipe revisions separately,
and the local recipe/source audit passes 10/10 with zero failures. These are
proposed recipe revisions pending maintainer review and publication; no source
archive, recipe archive, portable release profile, or release lock has been
generated. Normal `develop:`-based work remains unchanged.

The first user-supplied Unity inventory is now recorded operational evidence:
Ubuntu 24.04 x86_64 exposes GCC/G++/GFortran 13.3 and Clang 18.1, CMake 3.30 through the
TolTECA environment, Python 3.12, and no user-callable Spack or Ninja command.
Cluster modules are generated under Spack paths but do not provide the package
manager itself. A versioned `unity-gcc13` profile now uses system GCC/libgomp,
Unix Makefiles, and a user-owned Spack 1.2.2 checkout while source-building the
declared dependency graph. Matching GFortran is registered for OpenBLAS's
internal build requirement without enabling public Fortran interfaces. This
is an acceptance candidate, not a claim that
GCC 13 belongs to the upstream GCC 14/LLVM 20 matrix. Concretization, install,
compiled tests, package-consumer acceptance, and reduction validation remain
pending on Unity.

The first Unity concretization passed with historical lock SHA-256
`02e5dddbd3775e4335d4d5ddd4c72a45493562fe531180f225b206467073f6ac`.
The 2026-08-03 upstream-adapter adoption intentionally supersedes that graph:
the new root distinguishes pipeline OpenMP from Wiener OpenMP and consumes
pinned upstream Tula adapters from Citlali's build-only source area. A fresh
Unity concretization, install, compiled-test run, installed-consumer check, and
point reduction are therefore pending. The checked Slurm acceptance script
owns those gates and records final executable provenance.

The 2026-08-04 dependency refresh accepts exact TulaCMake `e8b6721e`, Tula
`47471cf7`, and Kidscpp `006c980d` candidates. Their immutable source-release,
provenance, and portable-test improvements compile under the native Mac graph;
all 533 enabled Citlali CTests pass. The upstream Citlali `37099244` revision
is reviewed as design evidence only and is not imported as application code.
Exact-clean installed-package acceptance and Unity validation remain the next
gates for this refreshed graph.

The 2026-08-10 refresh supersedes that dependency snapshot with exact
TulaCMake `6433cdab`, Tula `aa16c853`, and Kidscpp `498ece11`; upstream Citlali
`ceb4335c` and TolTECA Deploy `0a6b896` are reviewed reference evidence only.
The full refactored CLI builds natively with the new concrete root
`u2qcns6o5rtnzzzblqvqsnbdr7uldxgf`, and all 539 enabled CTests pass. Managed
activation now supplies a deployment profile, lock digest, and environment
path. Citlali checks that the lock contains exactly its compiled root DAG
before running and records the accepted identities in its version output and
science-product metadata. Unmanaged developer launches remain explicit. A
clean installed package now reports the exact source revision and managed DAG
binding, preserves the full CLI surface, passes its independent consumer, and
passes all 539 enabled developer CTests. The real Unity GCC 13.3 acceptance
lane is still required; the upstream ARM64 development locks are not Unity
evidence.

The first exact-source Unity GCC 13.3 attempt, Slurm job `62888690`, used
Citlali `0add18c24f45580cca7637449b6ff02ca92c9d11`, dependency lock SHA-256
`d2204524bc170cf9e9458a9f83f2730f4e44c78fe628eb01f7d9f8dee0c52f72`,
and concrete root `elcot6ah6jtv3onjjmqerxaznnshumqh`. Spack installed the
full package, the persistent developer build completed, and all 539 enabled
CTests passed; the pre-existing `MapFitterLifecycle.ExactProductSequence`
remained explicitly disabled. The job then failed before installed-CLI and
consumer acceptance because Spack's expected Linux development build
directory was not ignored and the clean-source gate rejected it. This is a
build-lane hygiene failure, not a compilation or test failure. The Linux
development build directory is now ignored consistently with the existing
macOS Spack build directory.

The second exact-source attempt, job `62889350`, used Citlali
`34b83df514847695e8c17648eb7b66e75e97b7d3` with the same accepted lock and
concrete root. The full package and persistent developer build again
completed, all 539 enabled CTests passed, and the clean-source gate passed.
The installed CLI then reported the correct source prefix `34b83df5`, Kidscpp
identity, GCC 13.3/C++23 build identity, concrete DAG, deployment profile,
lock digest, and `binding=dag-match`. The acceptance checker nevertheless
failed because it requested a fixed nine-character Git abbreviation from the
source tree while Git's generated version header selected the valid
eight-character abbreviation. The checker now compares the reported dynamic
abbreviation against the full source commit. The independent installed
consumer did not run after this checker-only failure; one fresh exact-SHA job
and then a point reduction remain required.

The third exact-source attempt, job `62890572`, closes the Unity build and
installed-package gates at Citlali
`7ee2c4f7c7bdc04846966032587ce458ee9be62d`. It used the same lock and
concrete root, installed the full package, passed source hygiene, passed both
executions of all 539 enabled developer CTests, and passed the independent
installed consumer `1/1`. The expected lifecycle test remained explicitly
disabled. The completed manifest records installed executable SHA-256
`89a159c508f3f51bd0556105486fb4dadccf6bce525a6d0ceff99f53da04145e` and
the CLI reports source `7ee2c4f7`, Kidscpp 3.1.0, GCC 13.3/C++23, concrete
DAG `elcot6ah6jtv3onjjmqerxaznnshumqh`, deployment profile `unity-gcc13`,
the accepted lock digest, and `binding=dag-match`. The job completed without
stderr diagnostics beyond GNU Time output. A Unity point reduction using
this exact installed executable is now the remaining operational smoke gate.

The first point smoke with that installed executable completed in 61.9
seconds with no warning, error, or critical diagnostics. Its effective config
and product contract passed, the common pointing-fit columns were exactly
unchanged, and FITS differences against the earlier validation epoch were
numerically negligible. That launch did not inherit the managed deployment
variables, however, so its products correctly recorded `profile=unmanaged`
and it did not close the managed-operation gate.

The 2026-08-14 managed rerun then exposed a nondeterministic reliability
defect after PTC diagnostics output: HDF5 1.14.6 segfaulted while closing a
NetCDF file on a `libgomp` worker. Source inspection showed that RTC TOD, PTC
TOD, RTC diagnostics, and PTC diagnostics each had independent ordering but
could enter NetCDF-C/HDF5 concurrently. The candidate repair shares one mutex
across those four output callbacks while leaving scan computation parallel.
Its fresh native LLVM 20/C++23 Spack build passes all 540 enabled CTests,
including a cross-stream serialization regression, all 31 build-tool tests,
all 135 baseline-tool tests, and the complete 123-test/four-mode config
preflight. The exact repair commit `b8e80fb15` subsequently completed the
interactive Unity acceptance workflow with six CPUs and 16 GB. Two completed
point runs reproduced all 1,930 compared scientific records exactly and the
HDF5 failure did not recur. Their 66.43- and 67.72-second iteration times are
close to one another; the increase from the unsafe 61.84-second run is
consistent with removing overlapping NetCDF writes but is not a controlled
performance result.

Managed deployment propagation remains open. Direct invocation of the
installed executable with the three deployment variables reports
`profile=unity-gcc13`, the accepted lock digest, and `binding=dag-match`, but
the same environment applied to `tolteca reduce` produces science products
marked `profile=unmanaged`. The project assigns this launch-boundary contract
to the external TolTECA deployment owner and will not add a competing
Citlali- or TolProj-local wrapper. A deployment-owned propagation fix and one
short point rerun are required to close the managed-operation gate.

## 2026-08-14 APT-PROD-001 Canonical Baseline APT v1 Candidate

The project owner accepted the frozen APT-E2E-001 audit at
`6cf83a21169516303db1fa30d26f4be32a813844` as architectural authority and
authorized the bounded Citlali-only producer package on
`codex/repair-apt-prod-001-canonical-baseline-v1`, created from exact
application base `46ad23888a40f5102cdfd50c06e49a549bdf8a20`.

The candidate defines the accepted `citlali-canonical-apt-v1` artifact model,
typed canonical ECSV codec, exact built-in field registry, order-independent
semantic SHA-256, occurrence-bound envelope SHA-256, separate exact-byte
transport SHA-256, raw manifest and complete `uid -> (network, channel)`
relation, executable artifact validator seam, and receipt-last no-replace
publication protocol. The Beammap adapter preserves the existing detector set,
row order, ToneFreq bits, exact integral values, and scientific table values;
any drift remains a stop condition rather than an allowed schema change.

The accepted identity decision is narrow: `uid` is a unique nonnegative exact
`int64` artifact-local row key in `0..2^53-1`, sparse permitted, and never a
persistent detector identity. Persistent measured-detector identity and tune
identity are omitted. Required nullable `fg`, `pg`, `ori`, and `loc` remain
nonidentity semantic content under explicit unresolved authority. Optional
`kids_flag` preserves the exact signed KIDs fit-report flag under declared
`kids:fit-report-v1` authority and remains distinct from `flag` and `flag2`;
simulation omits it when no fit report exists.

The candidate artifact contract in `validation/product_contracts.json` remains
explicitly `unactivated`. It does not amend an active validation profile,
activate downstream ingestion, migrate or repair historical APTs, establish
CAL physical-science closure, or change matcher, calibration, fit, map, RTC,
PTC, or detector-selection policy. Historical APTs remain historical/test-only
for this producer. TolTECA, TolProj, TolAPT, `toltec_beammap`, CAL, and ALIGN
remain outside this package.

The normative contract is
[`CANONICAL_APT_V1.md`](CANONICAL_APT_V1.md), with durable rationale in
[ADR 0010](adr/0010-canonical-baseline-apt-v1.md). The coherent producer
candidate was committed and pushed as
`d4a808c59f383a5f77059b83083af2a69802a12a`, with parent
`46ad23888a40f5102cdfd50c06e49a549bdf8a20`, tree
`f77150abe863de73585d37a91485ea0e8a1951d0`, and full-index binary patch
SHA-256 `ab40312b4de4844e0fcc5d7bd646787a83e4e1b7dbbc00002911f7493d385ffd`.
That accepted producer artifact remains unactivated; push of the bounded
candidate did not authorize application-mainline integration or downstream
admission.

## 2026-08-14 APT-PROD-002 Observation-Specific APT v1 Candidate

APT-PROD-002 is a bounded Citlali-only successor to the pushed APT-PROD-001
producer. Its branch `codex/repair-apt-prod-002-observation-contract` starts at
exact baseline commit `d4a808c59f383a5f77059b83083af2a69802a12a`; the frozen
APT-E2E-001 audit `6cf83a21169516303db1fa30d26f4be32a813844` remains the
governing architecture authority. The independently accepted Phase-B
checkpoint changed exactly twelve authorized implementation, contract, and
test paths, with full-index binary patch SHA-256
`8f452e9775a5a74b688ef3766ec31ae327e80ba50359953eebb436a006114cb8`.

The candidate closes the row-position correspondence defect without inventing
a persistent detector namespace. A verified immutable Beammap baseline row is
referenced by its baseline occurrence and artifact-local `uid`; target,
relation, and output local keys are scoped to their own opaque occurrences.
Citlali reconstructs digest-bearing references from those scoped facts. Source,
application, seed-source, and output-presentation sequences remain explicit
complete permutations and are never identity.

The accepted persisted product is deliberately small: exactly one
observation-specific canonical APT-family ECSV and its adjacent
envelope-bound completion receipt. The complete target manifest and generalized
match relation remain typed logical records embedded in the final ECSV's
normative metadata and row evidence; they are not separately published files.
The relation retains every target matched/unmatched disposition, every baseline
seed matched/unused disposition, complete pair sets, network/matcher evidence,
and per-field transformation lineage. Unmatched targets have no fabricated
seed endpoint and use the contract's typed-missing transformation state.

JSON is used only by the explicit versioned machine request/response protocol.
It is not an APT scientific-data encoding. The protocol describes and verifies
the immutable baseline, accepts TolProj-issued observation and realized-match
facts as occurrence-scoped values, and lets Citlali own the fixed schemas,
canonicalization, identities, output-local UIDs, ECSV bytes, validation,
receipt, and no-replace publication. It does not implement or change matcher
policy.

The observation-specific KMP authority is closed to required `kids_fr`,
`kids_f_out`, and `kids_Qr`, plus artifact-optional `kids_flag`. Other
`kids_*` diagnostics remain transitively integrity-bound by their selected
source artifact SHA-256 and byte count but acquire no canonical field,
identity, matcher, transformation, output, unit, or authority meaning. Adding
one requires a separately reviewed field-specific successor authority.

The final publisher stages, rereads, recomputes, and validates the ECSV, refuses
replacement, publishes the artifact first, and makes the receipt visible last.
The accepted limitations remain explicit: the protocol is not fsync/crash-
durable before receipt; stdout failure after a successful receipt can yield a
false-negative acknowledgement recoverable through the validate operation;
and stdin has no owner-specified absolute size quota. These limitations do not
authorize policy accommodation in this package.

All three executable artifact-contract entries remain `unactivated`. This
candidate changes no validation profile, accepted run, ingestion path, CAL,
ALIGN, Beammap numerics, detector membership/order, TolProj repository, or
production state. The normative contract is
[`CANONICAL_APT_OBSERVATION_V1.md`](CANONICAL_APT_OBSERVATION_V1.md), with
durable rationale in
[ADR 0011](adr/0011-canonical-observation-apt-contract.md). The containing
coherent candidate commit is eligible for owner push only after the complete
Phase-C broad and retained gates pass; this record does not authorize that
push, downstream launch, or production use.

## Documentation Contract

As of 2026-08-07, the [`doc/` documentation guide](README.md) governs routing
for new user-visible scientific work. Team-facing workflow and product meaning
belong under [`doc/user/`](user/README.md). Non-obvious reusable mathematics
and statistics belong in the registered method library under
[`doc/science/`](science/README.md). A technique is explained once and every
pipeline stage using it links to the same stable method ID; audits and product
guides do not duplicate derivations.

The framework is intentionally demand-driven. A user-visible scientific change
must update the applicable documentation before final acceptance, but no note
or guide is created solely to populate the framework. Existing dated reports
remain historical evidence and are not being reorganized wholesale.

On 2026-08-16 the project added the
[`Scientific Contract Library Program`](scientific_contracts/README.md) as the
governing process for new implementation-independent scientific contracts.
Every package must begin by linking to that charter and completing a prior-work
recovery record before fresh derivation is commissioned. The recovery step
adopts, cites, abstracts, supersedes, defers, or excludes earlier material so
approved scientific reasoning is not needlessly repeated while implementation
behavior, audit findings, repairs, and validation evidence remain outside the
independent author channel. The initial proposed pilot order is CAL, shared
mapmaking/coaddition, then Beammap; Beammap contract work remains separate from
active ALIGN work.

On 2026-08-26 the scientific owner approved and archived the downstream
contract sequence from MAP closure through separate JINC, NOI, filtering,
source/mode, and FRUIT tranches. The owner also approved the horizontal
ALIGN-to-MAP decisions governing the mandatory PTC-to-MAP route, MAP-owned
admission policy, honest response and covariance disclosure, versioned later
derivatives, and coordinate/projection ownership. A bounded SCI-MAP Stage A
reopening is now active to reconcile those authorities with the older MAP
packet. The existing formal MAP clauses, 52 requirement IDs, 25 prediction
IDs, and local owner-decision ledger remain unchanged at launch; no Stage B
author, implementation change, conformity finding, validation result, Unity
work, freeze, performance claim, or readiness claim follows from this status.
The owner approved the exact four-file MAP author packet and Ultra Stage B
dispatch later on `2026-08-26`; this authoring approval does not approve the
revision that will be returned.
The fresh implementation-blind author returned a bounded r0.1 specification
on `2026-08-26`. Manager review retained its successful PTC-route, ownership,
response/covariance, and immutable-derivative science but did not accept it for
integration because it reinterpreted x/r identity, invented a universal PTC
availability-scope rule, standardized a JSON/SHA representation, and would
have closed OD-003 through an unapproved claim registry. The scientific owner
then directed a bounded correction of the actual canonical deliverable. The
r0.4 formal, rationale, and engineering sources now fix CAL-to-PTC-to-MAP as
the sole route; separate PTC facts from MAP admission and ALIGN/AST coordinates
from MAP projection; retain VAL only as a rule registry/evaluator; preserve
declared failure scopes; keep paired x/r upstream; and require honest response
and covariance disclosure with versioned later derivatives. All 52 requirement
IDs, 25 prediction IDs, and nine open decision IDs are retained. The durable
checker passes and all 56 rendered PDF pages passed independent Poppler visual
inspection. This is an owner-review draft, not an implementation-conformity,
validation, freeze, performance, Unity, or readiness result.

On 2026-08-27 the owner-directed targeted SCI-MAP r0.5 cross-package closure
was integrated for review without inspecting implementation, schemas, tests,
reductions, validation products, or production behavior. It binds frozen PTC
r0.5 and WP-7 closure, frozen CAL and AST authority, continuing VAL Core/
Registry/source bindings, and the exact exposure/coordinate boundaries. The
package now includes `SCI-PTC_TO_SCI-MAP v0.1/r0.1`, registered
`SCI-MAP:map_upstream_admission@1`, exact one-hot containing-pixel projection,
original-occurrence exposure carriage, typed response/null/covariance state,
and exact uniform observation-coadd/admission profiles. It renames the ordinary
quantity as calibrated-`x`-derived nonpolarimetric total-intensity-equivalent
rather than Stokes I. All 52 requirement and 25 prediction IDs remain stable;
OD-008 is resolved and eight owner decisions remain open. Frozen PTC leaves the
MAP-facing coefficient family open and MAP OD-007 leaves the admitted numerical
`coverage_cut` domain open, so no generally authorized ordinary numerical MAP
route is claimed. The durable verifier passes and all 58 PDF pages passed
Poppler visual inspection. This remains an owner-review document result only,
not implementation conformity, validation, achieved response/performance,
freeze, readiness, or production authorization.

The owner-approved SCI-MAP r0.6 targeted scientific-closure pass was completed
on `2026-08-27`. It preserves all 52 requirement IDs, 25 prediction IDs, nine
owner-decision IDs, and eight open MAP-local decisions while correcting OD-008
parity; typing all ten contribution gates; defining unique-original exposure
at each original's own AST coordinate; separating fixed-state, PTC
full-procedure, and whole-chain response; and registering source-current
`SCI-MAP:map_upstream_admission@2` plus VAL-governed aggregate
`SCI-MAP:observation_coadd_admission@1`. The exact
`SCI-PTC_TO_SCI-MAP v0.1/r0.1` artifact is byte-identical in both packets. The
durable verifier passes and all 60 rendered PDF pages passed Poppler visual
inspection. The conditional estimator is coherent, but the PTC coefficient
family and admitted numerical `coverage_cut` state still block a source-closed
numerical route. No implementation conformity, validation, response fidelity,
observational performance, freeze, readiness, or production authorization is
claimed.

On `2026-08-28` the final targeted SCI-MAP r0.7 closure packet completed its
content, mechanical, and rendered-document preflight for scientific-owner
review. It preserves all 52 requirement IDs, 25 prediction IDs, and nine
owner-decision IDs; imports one canonical shared authority into all three
views; binds the exact `SCI-PTC_TO_SCI-MAP v0.1/r0.1` source; and treats PTC
coefficient availability as structural while leaving coefficient finiteness
to MAP's numerical gate. The packet records the ordered A--E contribution DAG,
the single operator identity
`A_MAP,Pi = A_out = D_Q,out^-1 J_out G Omega`, fixed-state/PTC-full-procedure/
PTC+MAP-re-resolved response families, and original-footprint exposure at the
stable original's layered AST ALIGN-grid coordinate in the exact target WCS.
The two installed PTC/MAP boundary copies and every stable/r0.7 PDF pair are
byte-identical. The durable verifier passes, and all 65 PDF pages passed
Poppler inspection. The ordinary numerical route remains blocked by the
missing exact PTC MAP-facing coefficient family and unresolved admitted
numerical `coverage_cut` domain. This is an owner-review closure packet, not
implementation conformity, validation, achieved response or performance,
scientific-authority freeze, readiness, or production authorization.

On `2026-08-28` the owner-directed SCI-MAP r0.7.1 freeze-only errata replaced
the symbolic decision tuple with named request/applicability/eligibility/
realization fields, corrected the exact `coverage_cut` wording, canonicalized
boundary/profile identifiers, defined exact original-footprint exposure
aliases, narrowed REQ-010 structural-failure grammar, and bound the exact
Registry/source-binding records and reports through an externally SHA-bound
source manifest. All 52 requirement IDs and 25 prediction IDs remain stable;
estimator, response, exposure, support, covariance, coadd, and lifecycle
semantics are unchanged. This is an author-artifact closure record only and
makes no implementation, conformity, validation, performance, freeze,
readiness, production, or route-availability claim.

On `2026-08-28` Grant Wilson authorized the status-only freeze of the exact
SCI-MAP v0.1/r0.7.1 candidate at commit `bd010e20e`. The scientific-owner
freeze record binds the externally hashed source manifest, the 52 requirements,
25 predictions, exact boundary/profile/Registry identities, owner ledger, and
three canonical PDFs without changing their scientific or rendered bytes.
Eight MAP owner decisions and the two hard numerical gates remain explicitly
open; the source-closed numerical MAP route therefore remains unavailable.
The freeze establishes scientific authority only and makes no implementation
conformity, representation-fidelity, validation, response-achievement,
performance, readiness, or production claim. Future substantive changes
require explicit owner authority and a versioned successor or formally
reopened revision.

On `2026-08-28` the scientific owner launched SCI-JINC v0.1 as the next
downstream Stage A tranche from exact scientific-contract library authority
`codex/scientific-contract-library@731f821954d4321509765720c6ba1838c95eff3d`.
The package links the program charter, downstream roadmap, and frozen SCI-MAP
predecessor; recovers and classifies the frozen SCI-MAP-002 independent core,
all eight JINC owner decisions, later destination-ownership work, and later
integration/validation history; records exact revisions and content digests;
and preserved the unidentified memo behind the historical alignment note as
unavailable rather than reconstructing it. Later on `2026-08-28`, the owner
supplied F. Peter Schloerb's exact LMT OTF/JINC memo as an authoritative
generic-method reference; it is not asserted byte-identical to that unnamed
historical source. The package preserves the 42-page original,
admits only a verified pages-15--19 generic-method excerpt under an explicit
cover, and uses it to close the generic two-JINC plus envelope formula. The
memo is geared to 3-mm spectroscopic receivers: its FCRAO parameter values,
simulations, scales, optimization and performance claims are not TolTEC
authority. Exact `a1100`/`a1400`/`a2000` radial scales and per-array parameter
provenance remain open. The repaired packet also adds PTC/AST boundary
candidates, a JINC admission-profile candidate, collision-free notation,
geometry, grouping/product, response/covariance and inherited-decision tables,
while quarantining implementation, audit, repair, re-audit, Unity, validation,
achieved-performance, readiness, and production evidence. The repaired Scope
Brief, open-question ledger, and exact content-bound packet were returned for
renewed scientific-owner review. No implementation-blind Stage B rationale or
engineering conformance contract was commissioned or drafted, and frozen
SCI-MAP authority is unchanged.

Grant Wilson approved the exact repaired SCI-JINC Stage A candidate at
`6639bff3d94b92ace8faf3e407ccaefd5a38ea1f` on `2026-08-28`. The separate
approval record binds the manifest and Scope Brief hashes without changing any
approved author input. This closes only the exact-byte owner gate. The PTC
coefficient family, TolTEC per-array scale/parameter authority, VAL successor,
numerical phase/cache/error policy, outside-center edge rule, and residual
ledger gaps remain unresolved or require typed disposition. Stage B remains
unlaunched; Ultra use was not authorized; no implementation, validation,
performance, readiness, production or push claim follows.

Later on `2026-08-28`, Grant Wilson resolved `SCI-JINC-ODQ-101` for successor
architecture. PTC owns one versioned registry of positive analysis/gridding
coefficient families; every family/version explicitly permits `SCI-MAP`,
`SCI-JINC`, or both, and user or authorized versioned mode-policy selection
retains distinct requested/effective/observation-resolved/realized identities.
JINC consumes the same positive PTC-produced `omega_i` only with explicit JINC
permission and owns its signed `kappa_ip`, `w_ip`, normalization, conditioning,
support, response, covariance and product semantics. The exact post-freeze
predecessor at `54475956f6aefb839d43b2f0fb019a142cb64310`, SHA-256
`4d2b857b7ec9efe489fe065f464df4ecd23b57a4c1320cda6a10a56592825d1c`,
is admitted only under a JINC-specific cover and does not modify frozen MAP or
PTC. No family is registered by this decision, so numerical production remains
typed unavailable until an exact JINC-permitted family is selected and
realized. The bounded successor packet now awaits exact-byte approval under
`SCI-JINC-STAGE-A-Q002`; Stage B remains unlaunched. The next owner question is
`SCI-JINC-ODQ-102B`, the exact TolTEC per-array radial scale and parameter
source/value disposition.

Grant Wilson then resolved `SCI-JINC-ODQ-102B` on `2026-08-28` by a semantic/
no-numerical-route disposition. SCI-JINC preserves `r'_a=r/s_a`, with `s_a`
an explicit array-associated angular scale; the Schloerb `s=lambda/D`
realization is precedent but does not authorize current TolTEC values. The
inherited `lambda_a/(45 m)`, `(a,b,c)`, and mode-dependent `r_max` values remain
quarantined implementation evidence with partially recoverable history, not
TolTEC scientific authority, and no physical interpretation of `45 m` or
hidden default is admitted. Stage B may define parameter semantics and typed
unavailability, while a three-array numerical optimization is deferred to a
separate scientific exercise. The refreshed ODQ-101/102B successor packet
still awaits `SCI-JINC-STAGE-A-Q002`; Stage B remains unlaunched. The next
unresolved scientific-owner question is `SCI-JINC-ODQ-103`, the exact AST
coordinate-role/parent join, JINC admission/profile identity, boundary rule,
and cause policy.

Grant Wilson then resolved `SCI-JINC-ODQ-103` on `2026-08-28`. AST owns the
authoritative coordinate realization, its parent-sample association, validity/
support facts and producer causes; JINC consumes the coordinate associated
with the same processed sample realization entering its estimator. The
association is scientific authority, while any key, table join, index or
object mechanism is engineering choice. JINC owns the single profile
`SCI-JINC:jinc_map_contribution@1`, local geometry, sample-pixel support,
signed coefficient, coupled-accumulator identity and local cause policy. No
row/order/time/tolerance/detector fallback, ordinary MAP validity inheritance,
producer-owned JINC-usability decision or new per-contribution provenance
system is admitted. The successor boundaries are AST-to-JINC r0.2 and PTC-to-
JINC r0.3; frozen AST/MAP/PTC remain unchanged. The refreshed ODQ-101/102B/103
packet still awaits `SCI-JINC-STAGE-A-Q002`; Stage B remains unlaunched. The
next unresolved scientific-owner question is `SCI-JINC-ODQ-104`, whether base
v0.1 adopts only `jinc_coefficient_squared_time` and defers or authorizes a
distinct physical-exposure role.

Grant Wilson then resolved `SCI-JINC-ODQ-104` on `2026-08-28`:
`jinc_coefficient_squared_time=sum_i I_ip kappa_ip^2/f_s,i` is the sole
base-v0.1 time-support product. Its method-specific seconds meaning and
prohibited physical-exposure, precision, validity and significance
interpretations remain explicit. A separate physical-exposure product is
deferred until an identified scientific use requires and separately
authorizes exact original-occurrence lineage and semantics. The refreshed
ODQ-101/102B/103/104 packet still awaits `SCI-JINC-STAGE-A-Q002`; Stage B
remains unlaunched. The next unresolved scientific-owner question is
`SCI-JINC-ODQ-105`, whether base v0.1 is observation-only with any future JINC
coadd requiring a separately authorized boundary over complete JINC bundles.

Grant Wilson then resolved `SCI-JINC-ODQ-105` on `2026-08-28`. SCI-JINC v0.1
defines the estimator and complete product bundle for one observation and
authorizes no cross-observation combination semantics. Observation is the
scientific grouping boundary rather than a streaming, chunking, process or
memory boundary, so same-observation samples/chunks may accumulate
incrementally only under one exact array/JINC realization/bundle identity.
Any future JINC coadd requires a separately authorized boundary over complete
observation bundles and may not inherit ordinary MAP or infer accumulator-
addition or normalized-map algebra. The refreshed ODQ-101/102B/103/104/105
packet still awaits `SCI-JINC-STAGE-A-Q002`; Stage B remains unlaunched. The
next unresolved scientific-owner question is `SCI-JINC-ODQ-106`, the
independent per-array observation-bundle, missing/unrequested-array
cardinality and residual destination-identity disposition.

Grant Wilson then resolved `SCI-JINC-ODQ-106` on `2026-08-28`. For one
observation, JINC may produce zero through three independent bundles, with at
most one for each stable array admitted/requested under the exact JINC
realization and destination geometry. Missing, unavailable or unrequested
arrays create no placeholder or empty product and do not invalidate a
different produced bundle. Same-identity contributions may accumulate under
ODQ-105, while contributions with different array or destination identities
must not merge. Existing plan/bundle provenance remains sufficient; no per-
contribution provenance is added. The refreshed ODQ-101/102B/103/104/105/106
packet still awaits `SCI-JINC-STAGE-A-Q002`; Stage B remains unlaunched. The
next unresolved scientific-owner question is `SCI-JINC-ODQ-107`, the required,
conditional-required, optional and outside product-role disposition plus exact
cause vocabulary and unavailable-role representation.

Grant Wilson then resolved `SCI-JINC-ODQ-107` on `2026-08-28` by rejecting the
broad product-availability/provenance framework and fixing one closed per-
array bundle schema: required `N_p`, `C_p`, `Q_p`, derived `m_p` with its local
support/validity state, and `jinc_coefficient_squared_time`. Failure to form
any required whole-product role suppresses the complete bundle; ordinary
pixel-level invalid support does not make a role unavailable and creates no
role-availability record. No generic optional/conditional machinery, detailed
missing-product cause vocabulary, per-pixel/per-contribution provenance,
operational-reason archive, placeholder or required diagnostic is authorized.
The cancellation absolute-term sum/count/bound remains nonpersistent
construction state governed by ODQ-109. Every other role is outside/deferred;
ODQ-108 response/covariance products are deferred pending a concrete
scientific use, and their reference table is removed from author inputs. The
refreshed 16-object ODQ-101/102B/103/104/105/106/107 packet still awaits
`SCI-JINC-STAGE-A-Q002`; Stage B remains unlaunched. The next unresolved
scientific-owner question is `SCI-JINC-ODQ-109`, the exact summation/count
error bound, deterministic accumulation and phase/cache numerical policy.

Grant Wilson then resolved `SCI-JINC-ODQ-109` on `2026-08-28` by recasting it
around scientific conditioning and sufficient instrument-relevant numerical
accuracy. Finite-state requirements, `Q_p>0`, `C_p!=0`, exact-cancellation
rejection, finite-negative normalization, unit/common-scale invariance and
dimensionless `rho_p` remain. Total numerical error from arithmetic,
accumulation/reduction order, function evaluation, phase quantization and
cache/index realization must be negligible compared with the approximately
`10^-3` relative fidelity relevant to the instrument. No prescribed summation
algorithm, contributor-count/machine-epsilon bound, universal `rho` cutoff,
exact adequate tie/bin/cache choice, bitwise reproducibility or stronger
precision is a scientific requirement; adequate realization and test design
belong to later engineering conformance. The refreshed 16-object successor
packet still awaits `SCI-JINC-STAGE-A-Q002`; Stage B remains unlaunched. The
next unresolved scientific-owner question is `SCI-JINC-ODQ-110`, the rule for
a rounded sample center outside the finite map whose square support overlaps
the map.

Grant Wilson then resolved `SCI-JINC-ODQ-110` on `2026-08-28` with the center-
admission rule. The resolved rounded center used for JINC cache placement must
lie in the finite destination domain before footprint evaluation. An outside
center sets `I_ip=0` for every destination pixel and changes none of `N_p`,
`C_p`, `Q_p` or `T_p^(kappa^2)`, even when its square overlaps the map. An
admitted in-map center retains ordinary cropped square membership without
wrap, completion, renormalization or edge correction. JINC-then-crop
equivalence is not required, and no added edge cause, provenance or diagnostic
product follows. No unresolved numbered scientific-scope ODQ remains. The
next scientific-owner decision is `SCI-JINC-STAGE-A-Q002`, exact-byte approval
or revision of the 16-object successor packet; the versioned VAL registry
binding remains a separate Stage B dispatch prerequisite. Stage B remains
unlaunched.

Grant Wilson then approved `SCI-JINC-STAGE-A-Q002` on `2026-08-28` for the
complete exclusive Stage A successor packet represented by the author-packet
manifest at commit `88dcce8b0f7b1d78053b25831b39cf370afd47cc`, manifest
SHA-256 `52a8e843456a8cb033b7593d9b9f67fb83b0ee565c91c141d8e16d46b906140e`.
All sixteen allowed-object digests and the information firewall are approved;
the approved input bytes remain unchanged. Stage A is closed, no additional
JINC scientific-owner question remains, and Stage B authorship is authorized
from the controlled packet but was not dispatched in this closure increment.
The sole dispatch prerequisite is a versioned SCI-VAL source/profile registry
binding for `SCI-JINC:jinc_map_contribution@1`. Frozen SCI-VAL v0.1/r0.3
expressly preserves continuing registries, and the approved JINC profile
already supplies the owning policy, so this is an administrative/interface
successor rather than a reopened scientific choice. No Stage B normative
content, PDF, implementation-conformity, validation, performance, numerical-
readiness, production-readiness, or remote-push claim follows.

The SCI-JINC Stage B registry prerequisite was then satisfied on `2026-08-28`
through new immutable SCI-VAL continuing-registry successors. The source-
binding identity is `SCI-VAL_SOURCE_BINDING_REGISTER
v0.1/r0.3-map-r0.7.1-jinc-stage-a-q002-2026-08-28`, SHA-256
`0e7ca29ee2e9cd02fb1b76cf87cc64fce6164407a7801f9b9a105ca646317e88`;
the profile identity is `SCI-VAL_PROFILE_REGISTRY
v0.1/r0.3-map-r0.7.1-jinc-stage-a-q002-2026-08-28`, SHA-256
`4b9a1ebecfc847c83b59da772afd9b031ab1830e8febbb12d1a47f70ce5a1110`.
They register the exact JINC-owned atomic profile with neutral-preserved
`advisory` response/uncertainty roles. The existing MAP-bound registry files
remain byte-identical, so frozen MAP authority and verification are unchanged.
All SCI-JINC Stage B dispatch prerequisites are now satisfied; a fresh
implementation-blind Ultra author may launch from the exact approved manifest.
The registry binding itself is not an author input and creates no numerical
route, conformity, validation, performance, readiness or production claim.

On `2026-08-29` the implementation-blind SCI-JINC Stage B authoring and bounded
owner-review sequence completed. The two final views import one six-module
shared authority containing 44 stable requirements and 36 stable predictions.
Grant Wilson separately approved the positive-axis half-pixel center-tie rule,
which is bound with the phase-lattice disposition under stable decision
`SCI-JINC-DEC-PHASE-CENTER-001` without inferring one approval from the other.
SCI-JINC v0.1/r0.3 is frozen at commit
`a9f43877e01a661db13bd85b2e7f34ea5ac82fb7` and tag
`sci-jinc-v0.1-r0.3`; the superseding freeze-manifest SHA-256 is
`ff4b79e7cca3950831eda95a16ec6a535597f543c4676378d2fc2f01d50faed2`.
All source/hash, parity, identifier, reference, PDF reopen, metadata, render,
and visual checks passed. A post-freeze implementation-blind horizontal audit
over the exact frozen PTC/JINC/AST/VAL authorities found no material
incoherence and opened no successor. The verification evidence is committed at
`d6240cc5a6d3f617e60dc907f7f714c8e0212973`, and the consolidated
`codex/scientific-contract-library` branch contains that record. The numerical
TolTEC JINC route remains typed unavailable pending the separately owned
JINC-permitted PTC coefficient family, authorized TolTEC array parameter set,
and, where numerical support is claimed, exact adequacy profile with matching
certificate. No implementation candidate was inspected, and no conformity,
representation-fidelity, validation, achieved-performance, readiness,
production, or production-authorization claim is made. SCI-JINC is closed for
the time being; any later scientific correction requires an explicitly
authorized versioned successor and shall not modify the tagged bytes.

On `2026-08-29` Grant Wilson launched SCI-NOI v0.1 as a recovery-first Stage A
effort at high reasoning effort. The recovered candidate was then subjected to
the owner-directed final Stage A scope repair without further implementation,
configuration, schema, test, audit, validation, reduction, Unity, default, or
historical-behavior inspection. The repaired packet uses collision-free
`NOI-GEN`, `NOI-UNC`, and `NOI-STD` roles; exact fixed-state and relearned
operator DAGs; explicit finite assignment design, source-imprint,
target/estimator/rank/covariance, STD compatibility, and atomic lifecycle
semantics; exact sanitized MAP, JINC, and conditional pre-MAP PTC boundaries;
four NOI-owned VAL profile drafts; and a bounded FLT/Wiener/FRUIT record. One
sanitized decision artifact now separates every consequential choice, and the
exclusive author packet plus closure report bind exact bytes by SHA-256.

At that Stage A checkpoint, Stage B had not been launched. Grant Wilson
approved `SCI-NOI-ODQ-101` on
`2026-08-29`: fixed-state conditional-sign is the ordinary conditioning family;
relearned methods are separate and unavailable pending complete approved
graphs; fixed and relearned members cannot be mixed in one uncertainty
estimate. The closure repair does not treat that family as one method:
PTC-to-frozen-MAP, PTC-to-frozen-JINC, realized-MAP, realized-JINC, and
filtered routes have distinct identities and all remain unavailable. GEN owns
member completion truth; the corrected NOI profile governs only UNC member
admission; the assignment-design identity and STD unit `1` are explicit.

Grant Wilson then approved `SCI-NOI-ODQ-102A` on `2026-08-29`. The ordinary
route applies the NOI-defined realization assignment at the exact PTC-to-MAP
numerical boundary. MAP may consume the modifier inline during its frozen
ordinary accumulation, so a materialized randomized timestream is not
required. NOI owns assignment, ensemble design, realization identity, and the
resulting NOI realization map; MAP owns only conforming application. The
result is not an ordinary MAP science product. The route remains numerically
unavailable until its exact PTC coefficient and numerical `coverage_cut` gates
are realized; all other routes remain unselected and unavailable.

Grant Wilson then approved `SCI-NOI-ODQ-102B` on `2026-08-29`: once a detector
receives its member assignment, that assignment applies to all admitted samples
of that stable realized detector/channel throughout the observation. Scan,
subscan, chunk, sample/time, traversal, worker, container, and MAP accumulation
order cannot change it; the same detector identity in another observation is a
different coherence unit.

Grant Wilson then approved `SCI-NOI-ODQ-102C` on `2026-08-29`: the ordinary
route uses network-stratified, coefficient-balanced randomized detector signs.
Detector coefficient mass is derived from exact frozen MAP-admitted positive
contributions and balanced separately inside each stable readout network; no
network, array, or observation balances another. Complement-symmetric
admission/probability preserves marginal detector sign probability `1/2`;
equal detector counts and post-conditioning independence are not claimed. The
derived design coefficient is not precision, empirical NOI weight, exposure,
validity, or a replacement MAP-facing coefficient.

Grant Wilson then resolved `SCI-NOI-ODQ-102D` on `2026-08-29` as an authorship
delegation. Exact finite-design mechanics and scientific rationale belong to
the implementation-blind scientific-contract author. The proposed tolerance-
conditioned network-local construction is approved only as a nonbinding
suggestion that the author may adopt, revise, or reject within ODQ-102A/B/C.
No numerical availability or advance owner acceptance follows; the author must
supply complete exact mechanics or return one precise question.

Grant Wilson explicitly approved `SCI-NOI-ODQ-104` on `2026-08-29`. Every GEN
method must classify every scientifically consequential adjacent reduction
state as fixed, rerun/relearned, not applicable, or unavailable. A relearned
method must identify the consequential stages rerun/relearned and the resulting
state that may differ from the real-observation reduction; a generic or partial
`relearned` label is insufficient. This is scientific method definition, not a
requirement for exhaustive implementation provenance. It selects no relearned
method and does not change the ODQ-102A ordinary route or its availability.

Grant Wilson approved the scientific content of `SCI-NOI-ODQ-103` on
`2026-08-29`: randomization is intended to suppress source signal, but does not
by construction alone establish that the resulting maps are source-free. The
full source-content, target, assumption, finite-residual, consequential-
operator-effect, structured-residual, source-model-error, leakage, and
prohibited-claim disclosures remain required. Exact scientist-readable
terminology is delegated to the Stage-B scientific author; the provisional
long label is nonbinding and may not be replaced by terminology implying
guaranteed source removal. No achieved suppression or numerical availability
follows.

Grant Wilson approved `SCI-NOI-ODQ-105A` on `2026-08-29`. Candidate assignments
rejected during finite-design construction are search outcomes, not failures or
members. Once admitted, every requested realization must complete through the
declared frozen operator. Any admitted-member failure fails the entire GEN
ensemble closed for every UNC use; completed survivors cannot be silently
retained as a partial ensemble. GEN reports diagnostically sufficient failure
cause/context without exhaustive implementation provenance. Disabled remains
explicit zero-member/no-work; inability to resolve the required admitted design
is a design-resolution failure rather than an individual candidate failure.

Grant Wilson approved `SCI-NOI-ODQ-105B` on `2026-08-29`. The initial UNC
estimand is the zero-centered conditional detector-sign-randomization second
moment `V_hat_cond(p)=sum_b omega_b M_b(p)^2`, using exact normalized
finite-design weights on the common domain where every admitted realization
has a valid finite value. The ensemble mean is not subtracted and no `B-1`
correction applies. Dependence, complement structure, counts, design rank,
effective information, and estimator uncertainty/unavailability must be
reported; realization count is not independent astronomical count or exposure.
The squared-signal-unit result retains source imprint and structured nonzero
content and is not automatically physical-noise variance or MAP covariance.
Square root, projection, off-diagonal covariance, inverse, weight, and STD
transformations remain separately governed. Numerical availability remains
blocked on the existing GEN/design/domain/adequacy gates.

Grant Wilson approved `SCI-NOI-ODQ-106` on `2026-08-29`. The ODQ-105B
pointwise conditional second moment is the ordinary primary uncertainty
representation but is not covariance merely because it is pointwise or
diagonal-like. Retained ensembles and separately identified projected,
stationary/kernel, structured, full, or unavailable covariance methods are
permitted; dense full covariance is never universally required. Every
covariance method must declare exact estimator/member population, domain,
support/response, rank or rank limit, null/unresolved modes, regularization,
omissions, and uncertainty/calibration state. Unreported covariance is unknown
or unavailable rather than zero or independence. The initial method retains
its common-all-member rule and cannot use pairwise populations, survivor
subsets, or generic missing-data estimators to rescue failure. No covariance
representation implies an inverse or precision.

Grant Wilson approved `SCI-NOI-ODQ-107` on `2026-08-29`. The initial derived
inverse product is `W_hat_cond=1/V_hat_cond` on the exact finite strictly
positive parent domain. Its role is an inverse conditional second-moment scale
with inverse squared signal units, not inverse variance or precision. Zero,
negative, nonfinite, unavailable, or outside-parent-domain input yields
unavailable rather than a numerical zero; any floor, cap, clipping, epsilon,
shrinkage, or other regularization is a separate method. Marginal inverse
variance requires separately authorized marginal variance; precision requires
an authorized covariance inverse/generalized inverse on a declared subspace;
and consumer-effective weight is exact-use-specific. None is validity,
support, exposure, a PTC/MAP coefficient, or a parent-mutation instruction.
Cross-boundary use requires explicit future scientific authority.

Grant Wilson approved `SCI-NOI-ODQ-108` on `2026-08-29`. The first STD method,
`NOI-STD/MAP-CONDITIONAL-SECOND-MOMENT-SCALE@1`, divides the exact immutable
normalized real-observation MAP signal associated with the same frozen MAP
operator state by canonical `sqrt(V_hat_cond)` on their exact compatible
finite-positive valid-domain intersection. Exact estimator/generation,
parent, response, unit/beam, WCS, support, validity, lifecycle, transformation,
and numerator/scale dependence are bound. Invalid or incompatible scale is
unavailable rather than zero/infinity; interpolation, substitution, and an
implicit algebraic inverse-scale route are prohibited. The unit-`1` output
claims only MAP signal standardized by the stated conditional randomization
second-moment scale—never significance, probability, detection, completeness,
purity, or catalog authority. JINC remains a separate future method with a
JINC-specific compatible scale.

Grant Wilson approved `SCI-NOI-ODQ-109` on `2026-08-29`. SCI-NOI admits three
plan-selected modes: persisted ensemble, compact deterministic regeneration,
and streaming sufficient statistics. Requested/effective/applied/realized mode
is explicit; there is no universal default or silent fallback. Compact mode
binds exact parent/method/algorithm/operator/design/membership/key/configuration
identity and declares byte-identical or numerical reproducibility. Streaming
mode retains mathematically sufficient state for every published product/claim
and declares unsupported later reconstruction/reanalysis. ODQ-105A remains
absolute: every admitted member completes, failed ensembles yield no survivor
or partial streaming estimate, and partial accumulators carry no UNC authority.
Required persistence failure is product failure; planned transience is not.
Persistence/regeneration establishes no adequacy, covariance completeness,
calibration, significance, conformity, performance, readiness, or production
authority.

Grant Wilson approved `SCI-NOI-ODQ-110A` on `2026-08-29`. NOI does not choose
or define a deterministic filter or other scientific transformation. The
appropriate upstream/downstream scientific process owns the transformation and
the transformed scientific product. NOI must bind and apply exactly that
transformation to every admitted compatible randomization when estimating
uncertainty for that exact transformed product. Transformation authority,
version/state/parameters/order/domain/support/edge/missing-data/normalization/
unit/response/lifecycle/failure identity and parity are mandatory; omission,
substitution, relocation, inferred equivalence, and cross-product reuse are
prohibited. Member-specific transformation relearning is a separate ODQ-104
method. Every transformed route remains numerically unavailable until its owner
supplies exact content-bound authority and the NOI parity interface is
satisfied.

Grant Wilson approved `SCI-NOI-ODQ-110B` on `2026-08-29`. A Wiener
transformation learned once by its scientific owner and frozen before
application to randomizations follows ODQ-110A even when data-derived. If an
NOI product is used by that owner to learn, select, or update the
transformation, the prior UNC input, owner-learning generation, resulting
transformation, transformed science product, transformed GEN, and successor UNC
are separate immutable generations with explicit dependence. The prior UNC is
not independent evidence validating the successor and cannot be mutated.
Per-realization Wiener learning is a distinct ODQ-104 method and cannot mix
with fixed-Wiener members without an authorized mixture estimand. All numerical
Wiener routes remain unavailable pending their exact owner authority,
inference/relearning contract where applicable, and NOI boundary.

Grant Wilson approved `SCI-NOI-ODQ-110C` on `2026-08-30`. FRUIT retains
scientific authority over source modeling, subtraction/add-back, recurrence,
learning, stopping/restart/selection, response, support, validity, lifecycle,
failure, and interpretation. An exact fixed FRUIT residual or terminal
transformation may support only uncertainty conditional on frozen FRUIT state
under ODQ-110A parity. If an NOI product informs later FRUIT continuation, the
prior input, FRUIT-learning generation, transformation, science product, GEN,
and successor UNC remain separate immutable generations; the prior product is
dependent input, not independent validation. Partial or complete per-member
FRUIT replay is a distinct ODQ-104 method. Fixed and replayed members cannot
mix without an authorized mixture estimand. All numerical FRUIT routes remain
unavailable pending exact FRUIT-owner and NOI boundaries.

Grant Wilson approved `SCI-NOI-ODQ-111` on `2026-08-30`. The four exact NOI-
owned GEN-input, UNC-member, UNC-ensemble, and STD admission profile identities
and consumer actions are approved. Producer facts remain producer-owned, NOI
owns each named-use policy/action, and SCI-VAL may only bind and evaluate the
approved immutable bytes. No generic pass, implicit next-operation realization,
or cross-use veto/rescue follows. All bounded SCI-NOI Stage A owner decisions
are complete. Paired immutable SCI-VAL successors dated `2026-08-30` now bind
the exact r0.18 source packet and register the four profiles while preserving
all earlier MAP/JINC records. The process-only Registry/source prerequisite is
satisfied. Grant Wilson approved the exact r0.18 author manifest, r0.19 closure
report, paired Registry successors, and binding record on `2026-08-30`, and
authorized a fresh implementation-blind SCI-NOI Stage B author at high
reasoning effort. The author is restricted to the 17 manifest-admitted objects;
no implementation, evidence, manager record, or unlisted source is admitted.
MAP/pre-MAP numerical parents remain
unavailable pending the exact PTC MAP-facing coefficient and owner-admitted
numerical `coverage_cut`; JINC numerical parents remain unavailable under its
frozen gates. No frozen parent was modified, and no implementation conformity,
empirical calibration, physical-noise validity, significance, achieved
performance, readiness, or production claim is made.

On `2026-08-30` Grant Wilson launched
[`SCI-FLT v0.1`](scientific_contracts/packages/SCI-FLT/v0.1/README.md) as a
recovery-first Stage A scientific-contract effort from that authority line.
The initial owner-review packet included a package-specific prior-work
record, quarantined implementation-informed dossier, sanitized Scope Brief,
ownership/boundary classification, deterministic-transform science extract,
typed operator/product taxonomy, and eight bounded owner questions. It separately classifies fixed
deterministic convolution/low-pass, Wiener/noise-model-dependent,
matched/template-amplitude, source-sensitive, data-thresholded map-domain, RTC
temporal, and FRUIT feedback operations. Approved SCI-NOI Stage A controls:
FLT defines the exact transformation and NOI applies it to compatible admitted
randomizations for uncertainty of the exact transformed product; fixed-state,
successor-generation, and per-member-relearned routes remain distinct. Current
SCI-NOI Stage B draft material was excluded.

The final owner scope repair on `2026-08-30` retains `SCI-FLT` as the tranche,
selects `SCI-FLT-FIXED` as the first package, rejects `SCI-FLT-DET` because of
the detector-namespace collision, and retains `SCI-FLT-INF` only as a non-
authoritative holding tranche. Base v0.1 is strict-linear same-grid
`y=J_full L_Theta m`, fixed convolution is its concrete family, fixed low-pass
is a qualified subtype only with complete transfer facts, and full-footprint-
only is the sole edge/missing method. Affine offsets, boundary extension,
truncation, support renormalization, reprojection, inference-bearing state, and
coaddition are deferred. Exact MAP/JINC/NOI boundaries, decision tables, VAL
profile drafts, product/lifecycle roles, and a content-bound owner record now
form the repaired 17-object SHA-bound author candidate. All bounded Stage A
scope decisions are resolved. The exact bytes require owner approval and Stage
B has not begun. No algorithm or frozen authority changed, and no implementation
conformity, validation, calibration, achieved response/performance, readiness,
production, freeze, Unity, source/mode, NOI, or FRUIT action is claimed or
authorized.

Also on `2026-08-30`, a separate recovery-first
[`SCI-FLT-INF holding study`](scientific_contracts/studies/SCI-FLT-INF_STAGE_A_2026-08-30/README.md)
was prepared from exact SCI-FLT Stage A commit
`cd55752e716051383da54356833ef0fac20b083a`, with frozen SCI-NOI authority
`f28d7a2617160febca85c1c40e6f7ba7494e266e` available only through exact
read-only object bindings. No later SCI-FLT-FIXED authoring artifact was used
or modified, and all 17 protected SCI-FLT-FIXED Stage A author objects plus
their manifest remain byte-identical to the base.
Recovery concludes that `SCI-FLT-INF` should not become one combined contract:
normalized template-amplitude estimation, any genuine posterior/Wiener
reconstruction, selected-source/catalog amplitude estimation, learned-state
lifecycle variants, data-thresholded mode selection, method selection/fallback,
adaptive edge/background conditioning, and NOI-derived coefficient/
standardized products have different estimands, state graphs, response,
covariance, support, or ownership. Grant Wilson approved and closed
`SCI-FLT-INF-ODQ-001` on `2026-08-30`: the historical full path is an
**optimal matched-template amplitude estimator**, with unbiased normalization
for a matching supplied template under the declared assumptions. The ordinary
point-source-response kernel yields a matched point-source amplitude field;
other scientifically defined kernels yield their corresponding template-
amplitude fields. This is not a posterior/Wiener sky reconstruction and is
not ordinary source-shaped convolution. Grant Wilson then approved and closed
`SCI-FLT-INF-ODQ-002` on `2026-08-30`: the method belongs to a narrow map-
domain filtering package and publishes a matched-filtered version of its exact
admitted input map product or products, preserving applicable parent map-
domain structure and semantics. It does not implement or require source
detection, candidate selection, catalog construction, peak interpretation,
deblending, fitting, or other source analysis, and no SRC ownership boundary
is introduced. A future independent source-analysis contract may consume the
filtered map if separately authorized. Genuine posterior/Wiener reconstruction
remains separate and deferred. Grant Wilson approved and closed
`SCI-FLT-INF-ODQ-003` on `2026-08-31`: v0.1 admits both exact ordinary-MAP
observation bundles and exact ordinary-MAP coadd bundles as distinct
observation-local and coadd-local parent/grouping identities. No equivalence,
commutation, filtered-result combination, or filter-owned cross-observation
operation is approved; JINC and derived-map parents remain deferred. Frozen
ordinary-MAP numerical gates remain unchanged. On `2026-08-31`, Grant Wilson
author-delegated `SCI-FLT-INF-ODQ-004`: a future implementation-blind author
must develop bounded noise/covariance, spectral-weighting, and parent-
coefficient options in both the Scientific Rationale and Contract and the
Engineering Conformance Specification, using the same stable option
identities. The historically used radially symmetrized average map noise PSD
is a candidate for scientific examination, not a selected default, covariance
authority, or conformity claim. The owner must select or otherwise dispose of
the authored options before freeze or a numerical route is authorized.
Grant Wilson then approved and closed `SCI-FLT-INF-ODQ-005` on `2026-08-31`:
each base-v0.1 application uses one exact immutable scientifically declared
template-response product representing parent-map response per unit of the
declared amplitude. Its scaling and full unit, parent, WCS/phase, support/tail,
array/beam/calibration, validity, and provenance identity are explicit.
Admitted sources are an exact parent-bound point-source response or another
explicitly supplied scientific template; Gaussian/Airy is only complete-
product construction, while target/source/NOI-learned templates and the
historical high-pass/delta case are deferred. Grant Wilson then approved and
closed `SCI-FLT-INF-ODQ-006` on `2026-08-31`:
`A_hat=<t,Qm>/<t,Qt>` is the authoritative exact reference estimator,
conditional on the ODQ-004 `Q` and ODQ-007 support. Exact evaluation is
conformant. Approximate realizations are admitted only inside a quantitative
conformance envelope bounding normalization, matching-template response,
support/null behavior, and uncertainty. A future implementation-blind author
must develop matching bounded alternatives in both contract views for later
scientific-owner selection. Regularization defining `Q` or its null space
remains ODQ-004 state; an outside-envelope operator is a distinct method or
unavailable, and unresolved/nonpositive/nonfinite normalization is null or
unavailable rather than zero amplitude. Grant Wilson then approved and closed
`SCI-FLT-INF-ODQ-007` on `2026-08-31`: base v0.1 admits only complete-support
output locations, evaluated over the exact local or nonlocal influence domain
of the template, weighting, realization, and boundary convention. Every
required input must be in-domain, admitted, finite, available, and valid;
affected locations are unavailable rather than zero or partial-support
renormalized estimates. Numerical padding or fill is permitted only when
conservative erosion proves that no admitted output depends on it. Learned
support, background/fill, windows, and tapers are deferred to a separately
identified future method. Grant Wilson then approved and closed
`SCI-FLT-INF-ODQ-008` on `2026-08-31`: the filtered signal has the exact
template-amplitude unit `unit(m)/unit(t)`, and its fixed-state response is the
location-indexed row `L_x u=<t_x,Q_x u_x>/<t_x,Q_x t_x>`, with unity response
to the exact matching template at every admitted location. Off-diagonal
response need not be stationary, symmetric, isotropic, or one universal
kernel; a uniformly processed kernel requires an exact invariance proof before
that use. Parent WCS/grouping and provenance persist, but signal-unit, nominal-
beam, flux, DC/integral/surface-brightness, extended-source, and calibration-
covariance meanings do not transfer automatically. Any matched-filter beam or
solid angle is response-derived, and parent/template calibration dependence is
joint rather than presumed independent or cancelling. Fixed-state and full-
procedure response remain distinct. Grant Wilson then approved and closed
`SCI-FLT-INF-ODQ-009` on `2026-08-31`: every matched-filtered map truthfully
states covariance availability; when matching authoritative fixed-state parent
covariance exists, `C_cond=L C_parent L^T`. Only exact inverse-covariance GLS
premises make `D^-1` a marginal conditional variance, never full precision or
an independence claim. Frozen-NOI conditional second moments, calibration
uncertainty, and full-procedure uncertainty remain separate, and the signal may
remain valid with covariance explicitly unavailable. Both future contract
views must develop the same bounded covariance-representation alternatives for
later owner disposition before freeze or a numerical covariance route.
Grant Wilson subsequently approved and closed ODQ-010 through ODQ-013 on
`2026-08-31`: application state is declared or learned once from the exact
parent and frozen for identical NOI-member application; automatic selection,
fallback, and data-thresholded modes are excluded; only minimal non-mutating
derived companions are admitted; the exact owner-worded FLT→FRUIT scientific
interface is first-class while FRUIT remains a separate tranche; and signal
and qualified companions use tiered role-scoped atomic lifecycles with FLT-
owned named-use policies evaluated by VAL. Grant also approved
`SCI-FLT-MATCHED` as the successor package identity; the later Stage B freeze
selected the human title **Matched-template map amplitude estimation**. No
holding-study owner question remains.

On `2026-08-31`, the package-local
[`SCI-FLT-MATCHED v0.1`](scientific_contracts/packages/SCI-FLT-MATCHED/v0.1/README.md)
Stage A candidate was constructed. It contains package-specific recovery, a
quarantined dossier pointer, sanitized scope, scientific supersession cover,
owner decisions, operator/state/product taxonomy, adjacent-package boundaries,
and six stable authored-option families. The exact eight-object author packet
is SHA-bound and verified. It requires the Scientific Rationale and Contract
and Engineering Conformance Specification to carry identical alternatives for
weighting/noise authority (including the radially symmetrized average map noise
PSD candidate), quantitative approximation conformance, covariance
representation, immutable-state persistence, response/product/FLT→FRUIT
persistence, and VAL profile granularity. Grant Wilson approved the exact
eight-object packet at manifest SHA-256
`255c66da880fc7664a57635b28a98d874fc024490d04528f802635c0382a57c8`
and explicitly authorized a fresh implementation-blind Stage B author on
`2026-08-31`. The author is restricted to those exact objects and must develop,
not select, the six option families. Dispatch is the next process action.

The fresh implementation-blind author subsequently returned the Stage B r0.1
draft on `2026-08-31` without a blocking question. The shared six-module core
is imported identically by a 37-page Scientific Rationale and Contract and a
33-page Engineering Conformance Specification. It contains 39 stable
requirements, 18 falsifiable predictions, 15 assumptions, a seven-part
uncertainty budget, 21 exact alternatives across `AO-001` through `AO-006`, a
complete 78-ID crosswalk, and 17 open scientific-owner questions. The radially
symmetrized average map-noise PSD appears only as unselected weaker-weighting
candidate `AO-001-C`; no historical mechanics, covariance authority,
stationarity, isotropy, optimality, or default is inferred.

Manager review re-verified the approved packet hash, identical shared-source
imports, complete IDs, source/PDF consistency, clean build logs, and all 70
rendered pages. The draft is accepted for owner disposition, beginning with
`SCI-FLT-MATCHED-SODL-001`. It is not frozen scientific authority, and no
option, numerical route, implementation conformity, validation result,
performance, readiness, production, or Unity state is selected or claimed.

Grant then supplied a targeted Stage B r0.2 mathematical-closure,
option-refactor, lifecycle, and boundary directive on `2026-08-31`. The r0.2
draft preserves the approved eight-object packet and all r0.1 stable
requirement, prediction, and AO identities while adding a semantic repair map.
It closes collision-free notation, coordinate-basis measure/covariance
algebra, restriction-before-inversion and constrained singular GLS, the exact
parent-pixel output lattice, general-sky/nuisance response, five support roles,
Learn--Resolve--Apply, fixed/full-procedure/realized/reference response,
actual/reference covariance, exact science versus one preregistered engineering
numerical profile, AO-003--006 science/representation separation, expanded
lifecycle and SCI-VAL semantics, repaired `PRED-008`, and renamed
field-power-spectral `AO-001-C`. Exact MAP, template, NOI, and one-way FRUIT
producer-envelope boundary drafts plus a route-status table are present.

The r0.2 six-module core renders as a 32-page Scientific Rationale and a
30-page Engineering Conformance Specification with 50 requirements, 24
predictions, 21 stable AO alternatives, and a 95-ID crosswalk. All 62 pages
passed visual QA, both build logs have zero overfull boxes or compile defects,
and the 41-object draft manifest verifies at SHA-256
`4b66a449fc5b6a90e0ada6c71708e56a9344c3e89a7f69bc8d5b1c8bc88ef0e1`.
Fourteen SODL questions remain open, two are decided, and one is superseded.
No weighting, numerical route, implementation conformity, response/covariance
fidelity, observational validation, performance, readiness, production,
freeze, or Unity state is selected or claimed. Any later fresh author or
reviewer iteration uses xhigh effort rather than ultra.

On `2026-09-01`, Grant Wilson authorized the directed findings from an
independent ChatGPT Pro review of the exact r0.2 PDF pair and requested a second
review after repair. Stage B r0.3 closes the review's F01--F14 findings without
implementation inspection or a new option selection: construction now begins
from predeclared `D_loc(p)` rather than final application support; the actual
producer is the potentially nonlinear `F_g`, with operational response and U1
covariance primary and matrix forms conditional on established fixed-state
linearity; radial field-power `AO-001-C` now defines exact `A_p`, `D_p`, and
`W_p=A_p^dagger D_p A_p`; U1 and U2 are separately authorized; empirical
sampling is an engineering protocol; `K_NOI` is a frozen pre-Apply admission
predicate; `Q_FLT^0.1` is a finite FLT-to-FRUIT vocabulary; and scientific,
engineering, and successor-authorship authority are separated. The two
shared-core views now render as 36 and 33 pages. Mechanical consistency and
all-page visual QA pass, and the 43-object r0.3 draft manifest verifies at
SHA-256
`2c54d4d89599ae8b36b050aa1716755852b0e83d6b87575b65e6e138f725a880`.
The approved Stage A manifest remained unchanged. At that checkpoint, a second
independent ChatGPT Pro review at xhigh was the next gate; all scientific
nonclaims and open SODL states remained in force.

The second independent ChatGPT Pro review of the exact r0.3 pair then returned
`accept after minor repair` at confidence `0.90`, with no P0 or P1 finding.
Grant Wilson approved selectable covariance scope with explicit bundle-level
role/status and signal-preserving typed unavailability unless an exact
named-use policy requires the companion. Grant also approved effective-sample,
anisotropy/dispersion, and leakage quantities as mandatory `AO-001-C`
diagnostics rather than v0.1 scientific admission thresholds. Stage B r0.4
applies those two policies and all six direct minor repairs without estimator
re-derivation or implementation inspection: `h=(g,theta)` is the complete
frozen condition, U2 owns variation over `theta`, fixed `P_C` establishes the
finite covariance codomain, failure-bearing domains remain explicit, realized
normalization diagnostics are optional where no separable denominator exists,
template rescaling is restricted to pure fixed-state amplitude-coordinate
reparameterization, consequence assumptions are corrected, and general
operational response retains its parent dependence unless linearity is proven.
The shared core renders as 39-page scientific and 35-page engineering views;
source/PDF consistency and all 74 rendered pages pass. The active 46-object
r0.4 manifest verifies at SHA-256
`69f5a8a61b51e17ca4d976e9a65e4f4c25cee12887f5393167d20a1402efed7a`.
The complete 49-file payload is returned as a separately verified `.tar.gz`
archive at SHA-256
`e3dedc0df3492cf5ed421d9de6791186d71c8522c6c24605f78492f40f89d3dd`.
Fourteen SODL questions remain open, two are decided, and one is superseded;
r0.4 remains an owner-review draft rather than frozen authority.

Grant Wilson then supplied the exact r0.5 final targeted closure directive on
`2026-09-01`, accepting the r0.4 scientific architecture as its basis and
forbidding another broad derivation. Stage B r0.5 separately types parent-fact,
numerical-payload, construction, and exact nonzero application domains; adds
`PRED-025`; separates signal, response, covariance, NOI, and FLT-to-FRUIT
validity; completes LearnedCandidate through Published lifecycle semantics;
conditions U1 on pre-draw `h_pre`; distinguishes exact local-GLS reference
variance from operational-realized covariance; admits fixed templates from
authorized source-class, morphology, beam, or physical-response authority
while forbidding target-derived selection; and makes NOI/FRUIT state request-
qualified. Seven separate PA/SA/SP/CU/NU/RU/FH role profiles and all four r0.5
boundary drafts accompany the shared core. The two views render as 42-page
scientific and 38-page engineering documents; mechanical consistency and
final-build all-page visual QA pass. The 67-object authority manifest verifies
at SHA-256
`799faaa3b83ca9cf4441ffb17137e3353d0fa617755d00e23ae7ebc61d5c9177`,
and the complete 70-file payload is returned in a deterministic `.tar.gz` at
SHA-256
`ebfa5c653a6c989c7250ed2191898022b9f6382aeb8613e3bc120d3ed4561682`.
The title and AO packets are recommendations awaiting explicit owner
disposition; the provisional historical title carries
`optimality_status=not_claimed`. No option, numerical route, implementation
claim, validation, performance, readiness, production state, freeze, or Unity
activity is selected or claimed.

The exact r0.6 micro-repair directive then accepted r0.5 as the
freeze-candidate basis while initially withholding the title and AO
dispositions. The
r0.6 shared core distinguishes `S_parent_fact`, the stochastic model
`M:D_model->R`, and the observed payload `m_obs:D_m->R`; keeps model/covariance
construction authority required even where the final observed coefficient is
exact zero; corrects the successful lifecycle to Realized, complete
publication candidate, PublicationDecided, then Published or NotProduced; and
allows package authorization of multiple separately named AO-001 methods while
binding exactly one per request/realization with no mixing, data-driven choice,
or fallback. The seven PA/SA/SP/CU/NU/RU/FH records are frozen role-semantics
definitions while remaining SCI-VAL-unregistered and unevaluable. Stable
counts remain 50 requirements, 25 predictions, six AO families/21
alternatives, a 96-ID crosswalk, and 17 SODL IDs.

Grant Wilson then selected title option 1, **Matched-template map amplitude
estimation**, and authorized AO-001-A plus separately named AO-001-C as
eligible parameterized methods for ordinary-MAP observation/coadd parents and
eligible named uses. Every realization binds exactly one fully specified
authorized method; mixing, target-data selection, substitution, and fallback
are forbidden. A supports exact-local-GLS optimality/reference variance only
when every theorem premise is bound. C remains normalized but nonoptimal and
implies no noise, covariance, stationarity, isotropy, or optimality claim. B/D
remain nonselectable successor-authorship triggers. The owner also disposed
all remaining covariance-role, U2, state/response-query, named-companion,
flux-interpretation, public-intermediate, and supersession questions, closing
all 17 stable SODL entries.

The final views render as 45-page scientific and 41-page engineering
documents; mechanical consistency, the repository Stage A verifier, all-page
visual QA, and extracted standalone verification pass. The 46-object frozen
scientific-authority manifest has SHA-256
`6b0231a7e9d34f028eda9cce48f62de1fc9e594348aa1448a2d182d732f78688`.
The deterministic 50-file standalone archive has zero unresolved local links
and SHA-256
`b6d3341956f0f6f3bf10d22bcc4bf262ffc81e3d2e6c92a57a7941530c1dfc27`.
The external freeze record binds that exact manifest. `SCI-FLT-MATCHED
v0.1/r0.6` is complete and frozen as scientific authority.

This is a scientific-contract freeze only. No algorithm change, concrete
numerical realization, implementation conformity, validation, calibration,
performance, readiness, production, or Unity action is claimed or authorized.

The first pilot, [`SCI-CAL`](scientific_contracts/packages/SCI-CAL/v0.1/README.md),
completed its initial Stage A recovery and sanitized scope draft on 2026-08-16.
The recovery reuses the frozen implementation-independent CAL core and later
owner decisions, incorporates the layered APT-identity supersessions, and
keeps implementation, audit, repair, validation, Unity, and active ALIGN B3c
material outside authorship. Grant approved the v0.1 Scope Brief, its five
named scope decisions, and the four-item sanitized author-reference packet on
2026-08-16. The next gate is a fresh implementation-blind GPT-5.6 Ultra
scientific-author draft from that packet. Scope approval does not approve the
contract substance, establish implementation conformity, authorize
validation, or change production status.

The content-bound author packet was committed and a fresh GPT-5.6 Ultra
implementation-blind author was dispatched on 2026-08-16. The author is
restricted to the approved Scope Brief, independent core plus supersession
cover, exact passband manifest, and sanitized conventions/ownership extract.
The internal dossier, implementation, audits, repairs, tests, validation,
Unity evidence, and active ALIGN work are excluded. The next owner-facing
milestone is a manager-reviewed two-view contract draft or a precise scientific
decision that prevents one.

The implementation-blind author returned the first SCI-CAL two-view draft on
2026-08-16. The package contains one shared LaTeX authority, a 24-page
scientist-facing rationale, a 21-page engineering conformance view, 50 shared
numbered requirements, 30 shared limiting/pathological predictions, and a
complete 50-row crosswalk. The manager verified that the engineering view adds
no independent normative science and corrected one draft ambiguity so
`science-qualification-eligible` cannot be mistaken for an achieved
`science-qualified` or `calibrated-science` claim. Both PDFs passed mechanical
coverage checks and visual inspection. No scientific validation was run.

The draft is not frozen. `SCI-CAL-OWNER-Q001` remains open because the approved
packet does not contain the retained atmosphere operator's exact content-bound
nodes and ordinates, ordinate orientation, numeric support/seam rules, or
generating-model/passband provenance. Until one immutable record supplies
those facts, numeric atmosphere evaluation, calibrated numeric output,
representation-fidelity claims, and numeric science-qualification eligibility
remain unavailable. The next gate is owner scientific review; an independent
implementation-blind two-view consistency review follows only after the
science is approved.

Grant returned a complete science-team assessment of the 24-page rationale on
2026-08-16: major revision required, scientific core strong. The manager
rewrote the scientist-facing view as revision 0.2 rather than adding a summary
to the formal document. The new 14-page PDF has an approximately ten-page
physical narrative followed by formal appendices. It places the once-only
calibration equation first; adds calibration-lineage, factor-role,
uncertainty, validity, and validation explanations; moves exact hashes and
formal routing to appendices; and leaves the engineering v0.1 contract
unchanged as normative conformance authority.

The review exposed additional upstream scientific authority gaps rather than
authorizing invented answers. The rationale r0.2 register contains Q01--Q09:
physical `xs` meaning; baseline and pipeline ordering; `flxscale` derivation;
calibrator-to-target transfer; broadband photometric convention; the complete
numeric atmosphere operator (formerly Q001); opacity/segment policy rationale;
available numerical uncertainty products; and achieved-science evidence
criteria. The current durable convention maps `nw10` to `a1400`; no stronger
durable source classifying it as nonexistent or reserved was found, so the
science narrative omits the unnecessary roster and records the evidence
conflict for owner action. No implementation audit or scientific validation
was run. The package remains not frozen pending owner science decisions and a
subsequent fresh implementation-blind consistency review.

Grant then returned bounded rationale r0.3 corrections on 2026-08-16. The revised
rationale assigns source-calibration meaning to Beammap/source-APT
production, limits TolProj to target/source association and explicitly
approved child-APT transformations, limits SCI-CAL to applying the selected
child `flxscale` once plus target atmosphere, and assigns realized
mapmaker/filter response to MAP/FLT. It distinguishes scalar temporal
commutation, detector-mixing operations, and sample-dependent atmosphere;
uses an orientation-neutral atmosphere ordinate; removes unsupported `xs`
scope/layout claims; and adds the required Q01--Q09 owner-decision ledger,
r0.3 crosswalk, change log, and consistency report. No engineering
requirements, numerical science, implementation assessment, or validation
claim changed.

The final owner voice review judged r0.3 essentially finished and authorized
only a five-item cleanup: separate contract v0.1 from rationale r0.3; remove
the title-page production note; apply three sentence-level clarifications;
clarify the adopted opacity thresholds and Q06 consequence; and rename the
uncertainty table's status column. The live decision ledger now separates
resolution authority and date and records affected documents, and the PDF
decision snapshot is checked against it. The rationale architecture and
library house standard are frozen as the model for later packages, including
the v/r version-axis rule. There is no further stylistic round. SCI-CAL
scientific authority remains a draft pending owner disposition of the open
scientific questions and the final consistency gate.

After the owner directed the program to proceed, the second pilot
[`SCI-MAP`](scientific_contracts/packages/SCI-MAP/v0.1/README.md) completed
Stage A prior-work recovery on 2026-08-16. The recovery reuses the frozen
implementation-independent ordinary MAP-001 core and the later owner-approved
whole-bundle, nonprecision-coefficient, centered-integer-coadd, support,
validity, and raw-parent decisions. It also found and classified later
MAP-002 integration/ownership work and MAP-003 tracer-parent/implementation
work that postdate the initial registry. JINC and OOF residual transfer remain
separate scientific estimators and are not silently absorbed into ordinary
SCI-MAP v0.1.

The SCI-MAP package now contains the charter-linked recovery record, an
internal dossier, a sanitized Scope Brief, and author-only
supersession/convention extracts. Grant approved MAP-SCOPE-D001--D006 and the
exact three-part author packet on 2026-08-16. The approved packet reuses the
frozen MAP-001 core rather than repeating its derivation and keeps all
implementation, audit, repair, validation, Unity, MAP-002, MAP-003, and
production material outside the author channel. The next gate is a fresh
implementation-blind GPT-5.6 Ultra scientific-author draft from the exact
content-bound packet. Scope approval does not approve contract substance,
implementation conformity, validation, or production use.

The content-bound SCI-MAP author packet was committed and a fresh GPT-5.6
Ultra implementation-blind author was dispatched on 2026-08-16. The author is
restricted to the approved Scope Brief, exact independent core plus
supersession cover, and sanitized conventions/ownership extract. The internal
dossier, recovery record, implementation, audits, repairs, tests, validation,
Unity evidence, MAP-002/MAP-003 evidence, and production state are excluded.
The next owner-facing milestone is a manager-reviewed two-view contract draft
or a precise scientific decision that prevents one.

The implementation-blind author returned the SCI-MAP Stage B r0.1 draft on
2026-08-16. It contains one shared canonical LaTeX authority, a 22-page
scientist-facing rationale with a 12-page main narrative, an 18-page
engineering conformance view, 52 shared numbered requirements, 25 shared
falsifiable predictions, a complete crosswalk, and an exact seven-question
owner-decision register. The manager required explicit support-authorized row
selectors for map and coadd operators so unsupported storage rows cannot be
misread as zero-valued scientific output, and required the exact owner register
and compact traceability summary to appear in the scientist-facing PDF.

Mechanical checks pass for sequential identifiers, crosswalk and PDF coverage,
owner-ledger identity, support-row semantics, and absence of independent
normative science in the engineering view. Both PDFs compile without LaTeX
warnings, and all 40 rendered pages passed independent visual inspection. No
implementation candidate was inspected, and no validation, reduction, Unity
execution, or production decision occurred. The draft is not frozen.
`SCI-MAP-OD-001--007` remain open for threshold rationale and change authority,
response-unavailable use, covariance persistence, physical observation-map
publication, registered Pointing/OOF reuse, and the numeric domain, unit status,
boundary cases, and failure behavior of `coverage_cut`. The next gate is owner
scientific review; a fresh implementation-blind two-view consistency review
follows only after the science is approved.

The first SCI-MAP scientific editing round was integrated on 2026-08-16. The
r0.1 combined rationale/contract was preserved as a formal
scientific/engineering contract, while a separate science-team rationale r0.2
now follows the SCI-CAL house model and omits the full 52-requirement and
25-prediction inventories. The r0.2 rationale adds the fractional-projection
and complete-bundle coadd teaching figures, translates the eight map facts for
science users, and makes upstream ownership and claim layers explicit.

Dimensional review found `SCI-MAP-CI-001`: the accepted threshold equations
force `coverage_cut` to be dimensionless, while the r0.1 normative clauses
left its unit status open. On 2026-08-16 the scientific owner approved the
bounded amendment, and r0.3 incorporates it in the shared equations,
REQ-031/032, and PRED-012. OD-007 now remains open only for numerical-domain
and failure-policy questions. Existing OD-001--007 remain stable in identity; OD-008 appends the
unresolved projection-normalization/boundary authority and OD-009 appends the
unresolved canonical-grid preparation and future reprojection/mosaicking
ownership. Approved PTC D004 supplies coefficient meaning, and accepted ADR
0009 plus its 2026-08-05 amendment supplies WCS/FITS and the 0.1-arcsec
serialization authority, so neither resolved issue was reopened. The r0.3
science-team rationale is now the frozen SCI-MAP house version; it receives no
further stylistic round. No implementation inspection, validation, reduction,
Unity execution, or production decision occurred.

The contract-library package layout was normalized in the same documentation
pass after the project owner identified drift from the required bundle shape.
SCI-CAL and SCI-MAP now both expose `README.md`, `SCOPE_BRIEF.md`,
`DECISION_LOG.md`, `CROSSWALK.md`, all six canonical `src/common/` modules,
stable `src/scientific-rationale.tex` and
`src/engineering-conformance.tex` entry points, and stable versioned PDF
filenames. A small `doc/scientific_contracts/verify_layout.py` check prevents
future structural drift. The packages remain scientific contract v0.1;
filesystem normalization does not silently create v1.0 authority.

The CAL/MAP pilot lessons are now durable in
[`PILOT_PROCESS_REVIEW_2026-08-16.md`](scientific_contracts/PILOT_PROCESS_REVIEW_2026-08-16.md).
That review makes prior-work recovery, exact author-packet content binding,
Stage A/Stage B separation, one shared normative core, independent consistency
review, full rendered-PDF QA, and the four-trigger stopping rule mandatory for
later packages. It also confirms that SCI-BEAM may enter Stage A while remaining
separate from active ALIGN/AST work; this does not approve BEAM science or
physical timing/absolute-placement claims.

[`SCI-BEAM`](scientific_contracts/packages/SCI-BEAM/v0.1/README.md) completed
its Stage A recovery and sanitized scope draft on 2026-08-16. Recovery found no
dedicated approved implementation-independent BEAM core, so it preserved prior
scope, three historical dependency handoffs, current Citlali conventions,
TolAPT soft-prior ownership, and `toltec_beammap` downstream ownership without
promoting any of them into a scientific contract. Grant approved the Scope
Brief and `BEAM-SCOPE-D001--D012` on 2026-08-16. The exact three-part packet is
now content-bound: the approved Scope Brief, a sanitized conventions/ownership
extract, and a primary-reference boundary admitting only bounded context from
Bryan et al. 2018 and Golec and the TolTEC Collaboration 2024. No
analogue-instrument methodology paper, code, audit, handoff, test, validation,
current A/B or production status, or active ALIGN/AST material enters the
author channel. This approval authorizes a fresh implementation-blind author;
it does not accept the resulting contract, assess conformity, authorize
validation, or change production status.

The implementation-blind SCI-BEAM author subsequently completed document
revision `r0.1`, and the contract manager completed the bounded first review.
The draft has one shared normative core containing 46 sequential requirements
and 24 sequential falsifiable predictions, an exact 70-row crosswalk, a
13-page scientific rationale with nine substantive pages before its
appendices, and a 9-page engineering conformance view with no independent
normative science. The manager returned three bounded corrections to the same
author: exact reference-origin rather than unjustified unit-peak
normalization, modulo-pi and availability-aware convergence with separate
candidate/support/valid-detector stability, and sufficient substantive
rationale length. All were corrected without adding implementation-informed
input. The author packet hashes remained unchanged. The manager supplied the
already-approved `BEAM-SCOPE-D001--D012` ID mapping after author freeze,
closing one traceability-only question. Seven scientific-owner questions
remain open concerning later numerical policies, singular covariance,
model-inadequacy diagnostics, calibration-candidate compatibility,
response-completeness interpretation, and successor model families. The draft
is ready for scientific-owner review, then a fresh implementation-blind
consistency review; it is not accepted or frozen and makes no conformity,
validation, observational-performance, or production claim.

On 2026-08-17 the scientific owner issued a substantive SCI-BEAM r0.2
revision directive after deeper scientific review. The directive supersedes
conflicting r0.1 draft language while leaving contract version v0.1, the
original author packet, and its hashes unchanged. R0.2 defines the primary fit
as a standardized per-detector Beammap in raw fractional frequency shift
`Delta f/f`; defines the fitted tensor as the observation-local effective PSF
core rather than an intrinsic or complete beam; uses a fixed nominal-beam,
top-of-atmosphere reference-origin source amplitude with no additional
finite-source dilution factor; makes SCI-BEAM the desired authority for the
complete Beammap APT, accepted source-APT `flxscale`, and scan-domain NEFD-like
`sens`; requires full WCS metric, 2-D tensor, model Jacobian, joint covariance,
broadening, raw/horizon geometry, conventional-pivot limitations, exact
same-APT pointing transfer, independent quantity states, and empirical
map/residual companions; and deprecates `responsivity` as noncanonical.

The r0.2 authoring lane is explicitly independent of current code, APT
contracts/files, audits, repairs, tests, and production reductions. It produces
a separate science-team rationale and Formal Scientific/Engineering Contract,
retains 46 requirement and 24 prediction IDs with an exact r0.1 disposition
map, and records cross-package changes for later governed amendments rather
than editing CAL, MAP, AST, TolProj, weighting, or kernel authorities now.
Nine owner decisions remain open for sensitivity estimator details,
model-adequacy/wing policies, required science accuracy, physical pivot
registration, and kernel qualification. The planned final substantive step is
an r0.3 owner-voice/presentation pass, after which architecture freezes unless
a governed evidence or inconsistency trigger applies. No implementation,
validation, or readiness claim follows from r0.2 authorship.

The r0.2 document-consistency gate completed on 2026-08-17. The formal
contract contains all 46 requirement and 24 prediction IDs and the exact
70-row crosswalk; the separate rationale contains no formal ID inventory.
Both sources compile without warnings. The canonical PDFs are 17 pages formal
and 9 pages rationale, and all 26 Poppler-rendered pages passed visual review.
The approved three-item author packet hashes remain unchanged. R0.2 is ready
for owner review but is not accepted or frozen.

The scientific owner's final bounded SCI-BEAM review completed on 2026-08-17.
Document revision r0.3 makes NEFD-like `sens` strictly positive through
`abs(flxscale)` while preserving signed `flxscale`; separates map-fit
Jacobian/covariance from derived calibration and sensitivity propagation;
defines the centroid-to-detector sign/frame transformation; derives effective
rotation from parent-sample contribution support propagated through fit
support; requires the same immutable APT artifact for pointing/science
transfer; restores a concise soft-prior/convergence explanation; and binds the
three document-facing decision groups `SCI-BEAM-OD-001--003` to nine atomic
open ledger questions. The source flux is stated directly in TOA
mJy per fixed nominal beam without argumentative unit or duplicate-factor
language, and the rationale uses a compact contents list.

After final source/PDF consistency and rendered-page QA, SCI-BEAM v0.1/r0.3
is the frozen implementation-independent scientific authority. Its 46
requirement and 24 prediction IDs remain stable. The original author packet
and hashes remain unchanged; no implementation, APT storage, audit, repair,
test, reduction, or production behavior was inspected. Implementation
conformance, representation fidelity, observational performance,
science-impact qualification, and production readiness remain unassessed.
There is no further editorial round; only the contract-library's four governed
revision triggers may reopen the package.

After the project owner selected raw-timestream conditioning as the fourth
contract product, [`SCI-RTC`](scientific_contracts/packages/SCI-RTC/v0.1/README.md)
completed its initial Stage A recovery and sanitized scope draft on
2026-08-17. Recovery reuses the frozen implementation-independent RTC core,
approved D001--D004, the phase-zero point-selection amendment, and the
owner-approved learned-sampling design. It also reconciles those sources with
the later frozen SCI-BEAM raw `Delta f/f` boundary and conditional CAL, MAP,
and PTC interfaces rather than repeating their reasoning.

The v0.1 scope and exact three-item author packet were owner-approved on
2026-08-17 with one modification to `RTC-SCOPE-D004`. For raw donor `q` and
target `d`, valid compatible factors under `z_i = flxscale_i x_i` authorize
raw donor scale `flxscale_q / flxscale_d`; both factors must be valid for the
exact detector occurrences under the same convention/domain, and the target
factor must be nonzero. This does not restore a scientific role for legacy
`responsivity`.

The approved v0.1 scope preserves product-role-specific raw and calibrated
signal domains; exact unit-domain calibration/replacement order; transitive
synthesis/replacement ineligibility; complete-response-or-unavailable;
immutable stage identity; phase-zero sampling; fixed and optional learned
sampling; and one atomic RTC output bundle. Implementation, audits, handoffs,
repairs, re-audits, tests, validation, Unity evidence, active ALIGN work, and
production state remain quarantined. Stage B implementation-blind drafting is
now authorized from the exact content-bound packet. Eight downstream
scientific questions remain explicitly open. No RTC scientific authority,
implementation conformity, validation, or production claim has been
established.

The fresh implementation-blind author completed SCI-RTC Stage B v0.1/r0.1
from the exact approved packet on 2026-08-17. The manager-reviewed draft has
one six-file normative core, 20 definitions, 24 displayed equations, 12
bounded assumptions, 54 sequential requirements, 26 falsifiable predictions,
and an exact crosswalk. The scientist-facing rationale is 25 pages with ten
substantive pre-appendix narrative pages; the engineering view is 17 pages and
contains no independent normative mathematics. The owner-modified raw donor
rule appears literally as `flxscale_q / flxscale_d`, with exact occurrence and
domain validity, nonzero target denominator, unavailable fallbacks, and a
numerical direction falsifier. The prior eight broad question families are
decomposed into 23 open, one conditional, and four deferred owner entries.

Both PDFs compile without TeX warnings or errors. Independent manager rebuilds
match page counts and page text, and all 42 final pages passed 144-dpi Poppler
inspection. Packet hashes and author write boundaries pass. The draft is ready
for scientific-owner review but is not approved or frozen; implementation
conformity, representation fidelity, observational performance, validation,
science-impact qualification, and production readiness remain unassessed.

On 2026-08-18 the scientific owner directed an implementation-blind r0.2
revision that makes learn--resolve--immutable-apply the RTC organizing
principle. The completed revision defines operation purpose and signal model,
projected scan/beam temporal response, notch width/depth and adaptation,
low/high/band-pass meaning, constrained FIR order/taps, donor continuity and
physical limits, decimation/alias control, temporal registration, and complete
RTC-plan calibration compatibility. It preserves the approved
`flxscale_q/flxscale_d` donor convention, adds a same-Beammap circular-factor
prohibition, and imports no implementation evidence or production values.

The r0.2 shared core now contains 26 definitions, 30 equation tags, 12
assumptions, 70 requirements, and 38 predictions. The 33-page science-team
rationale has 12 substantive narrative sections and five diagrams; the
engineering view is 24 pages and contains no independent normative
mathematics. Thirty-six owner entries retain 31 open, one conditional, and
four deferred choices. Both PDFs compile without warnings; all 57 pages passed
Poppler inspection. The package remains a draft for scientific-owner review;
scientific approval, implementation conformity, validation, science
qualification, and production readiness remain unassessed.

On 2026-08-18 the scientific owner issued the targeted SCI-RTC r0.3 bounded
iterative notch-plan refinement directive. The completed implementation-blind
revision defines a finite outer sequence of immutable learn--resolve--apply
cycles, complete cumulative successor plans, default evaluation and final
replay on the original admitted input, and separately authorized cascade
semantics. Successor learning compares original, predicted, and conditioned
spectra; distinguishes hidden candidates from filter artifacts; preserves
cumulative scientific budgets; and terminates with an explicit accepted,
rejected, nonconvergent, or maximum-cycle disposition. It does not introduce
online adaptation or inspect current implementation evidence.

The r0.3 shared core appends three definitions, one equation tag, twelve
requirements, and eight predictions without renumbering prior authority. The
complete inventory is now 29 definitions, 31 equation tags, 12 assumptions,
82 requirements, and 46 predictions. Fourteen new owner decisions bring the
ledger to 50 entries: 45 open, one conditional, and four deferred. Both PDFs
compile without warnings; the rationale is 38 pages and the engineering view
29 pages, and all 67 Poppler-rendered pages passed visual inspection. The
package remains a draft for scientific-owner review; scientific approval,
implementation conformity, validation, science qualification, and production
readiness remain unassessed.

On 2026-08-18 the scientific owner approved two r0.4 boundary decisions and a
bounded correction pass. RTC now remains raw `Delta f/f` through replacement,
temporal conditioning, and phase-zero sampling; compatible
`flxscale_q/flxscale_d` is raw donor convention transfer, while absolute
`flxscale` and target-atmosphere correction belong to a later SCI-CAL handoff.
Directly selected ALIGN-synthesized or RTC-replaced occurrences are universally
excluded, while RTC preserves noncenter transitive influence and each
downstream consumer owns its eligibility policy. R0.4 also separates refinement
attempts from accepted plans, defines the initial evaluation product, corrects
phase-zero selection to the final pre-decimation stream, restores the
Learn--Resolve--Apply title and signal vocabulary, and adds a role-specific RTC
plan matrix. The 29-definition, 31-equation-tag, 12-assumption, 82-requirement,
and 46-prediction inventories retain their stable identifiers. The ledger now
contains 44 open, two resolved, and four deferred entries. Both PDFs compile
without warnings; the rationale is 39 pages and the engineering view 28 pages,
and all 67 final Poppler-rendered pages passed visual inspection. The package
remains a draft for scientific-owner review and freeze disposition; no
implementation conformity, representation fidelity, validation, science
qualification, or production-readiness claim is made.

Current SCI-RTC status supersedes the draft-stage statements above. Subsequent
bounded owner-directed revisions advanced the package through r0.12, which
Grant froze on `2026-08-21` with 52 definitions, 44 equation tags, 12
assumptions, 143 requirements, 108 predictions, and 103 owner entries. On
`2026-08-25`, the WP-7 scientific-owner disposition approved a source-resolved
explanatory correction: only the rationale's `OWNER-090--096` paraphrase
ordering now changes to match the controlling ledger. The shared normative
core, engineering source, ledger, crosswalk, numerical behavior, and retained
open states are unchanged. Both PDFs were rebuilt and rebound under
`SCIENTIFIC_OWNER_SOURCE_CORRECTION_2026-08-25.md` and
`SOURCE_MANIFEST_CORRECTED_2026-08-25.md`; package verification and all-page
Poppler QA pass. This publishes authority for a new WP-7 clean-room successor
only and establishes no implementation, validation, performance, production,
MAP, or finding-closure claim.

On `2026-08-26`, the source-commit-`170ecea9d` WP-7.1 successor audit and its
locked regression comparison completed. The independent audit found `TS-A`,
`TS-S`, and `TS-C` ready and the RTC-only terminal route contract-closed. The
comparison classified nine normalized predecessor issues as closed by the
approved successor authority, with zero regressions, recurrent findings, new
successor findings, or unresolved contradictions. Grant recorded the
[scientific-owner closure](scientific_contracts/audits/WP7_TIMESTREAM_CLEAN_ROOM_170ECEA9D/WP7_SCIENTIFIC_OWNER_CLOSURE_2026-08-26.md),
which closes WP-7 scientifically at its approved contract scope. The seven
retained limitations, including unavailable `TS-R`, `TS-U`, and `TS-T`, are
scope statements only and are not WP-7 findings, owner questions, or repair
requirements. Implementation conformity, observational validation, achieved
performance, and production readiness remain separate evidence programs; no
further WP-7 repair or audit cycle is authorized by this closure.

On `2026-09-03`, the scientific owner accepted SCI-POINT v0.1 r0.3 science as
the basis for an editorial r0.4 publication freeze and directed a three-view
separation. The final package now publishes an 18-page standalone normative
core, an 8-page scientist rationale, and a 9-page engineering conformance
specification. The six accepted common scientific source files are byte-exact
with r0.3 and retain ordered SHA-256
`c0ca71bd457b8e6d37a425eb3ead76400dba3a5e29c869420807928201cdcdbd`;
REQ-001--038, PRED-001--032, UNAV-001--023, equations, roles, lifecycle,
SCI-VAL, response, covariance, authority, source, and nonclaim boundaries are
unchanged. The two audience views fall from 43 to 17 pages by removing
duplicate formal registers, while the complete normative content appears once
in the core. The durable verifier and all-page Poppler inspection pass across
35 pages. This presentation freeze establishes no numerical route,
implementation conformity, response or covariance fidelity, uncertainty
coverage, observational accuracy, validation, performance, readiness,
production authorization, or Unity activity.

On `2026-09-03`, the owner authorized a bounded Tier 2 consolidation
preflight for POINT, frozen NOI, and conditionally frozen FLT-FIXED before the
planned map-space horizontal audit. The temporary branch
`codex/integrate-point-flt-fixed-2026-09-03` starts from exact canonical
mainline `4d14d0dce8c80b6bc9d0d39c9a90a8f4b2504538` and contains three explicit
merge commits: POINT `4bff928e89c2ba2664d26707d2650698b1bbed01`,
FLT-FIXED `1b0cecf90d4bed4c051c3ac840450d3cc228da34`, and NOI
`aed08007f86b7416f7630266394f9c4fc4b7d1ed`. The only content conflict was
resolved additively in `doc/SCIENTIFIC_CONVENTIONS.md`; all selected current
package verifiers, manifest checks, the complete configuration preflight, the
60-record validation-ledger check, reconciliation whitespace check, and
obsolete-source-path guard pass, subject to the explicitly recorded retired
Stage A/base-Registry assertions. Exact refs, results, exclusions, and
nonclaims are in the
[integration-candidate record](scientific_contracts/POINT_NOI_FLT_FIXED_INTEGRATION_CANDIDATE_2026-09-03.md).

At that preflight checkpoint, `codex/refactor-mainline` had not moved and
nothing had been pushed. The active SCI-FRUIT branch and its untracked
artifacts remained independent. The older dirty ALIGN worktree and its 77
uniquely reachable historical commits remained protected and untouched.
Independent exact-SHA review and owner acceptance were still required before
canonical movement, and the map-space horizontal audit had not begun. The
later `2026-09-04` closure entry at the top of this document supersedes only
those status statements. This consolidation changed no frozen scientific
semantics and made no implementation-conformity, validation,
achieved-performance, readiness, production, or Unity claim.

The previously approved `DOC-MAP-001` deliverable is the first queued user
guide. It will combine a canonical map dictionary with a compact per-reduction
rendering driven by effective and realized state, explaining what each emitted
map measures without duplicating its provenance package. MAP-, NOI-, and
filter-related work contributes stable semantics to this guide, which must
close before production expansion and Phase 5 closeout. The queue entry itself
changes no numerical behavior, output selection, or audit scope.

## 2026-08-05 SCI-MAP-001 Application Integration Candidate

The final independent re-audit at
`8fc716557ca78b0d220200a92be46fa3545797e9` and the final canonical
coordination candidate at
`c7bb0214edfd57fddf31165923f08784dfd1b8c9` accept the bounded
`SCI-MAP-001` scientific contract at exact application source
`af0c849ce59a5f80e5efc8db435bb6662863052f`. Within that scope the contract
is approved, the implementation is conformant, validation is complete within
the local plus owner-accepted bounded evidence scope, and the bounded verdict
is `accept`.

F001--F011 are closed. F012 is
`closed_bounded_owner_accepted` only for the exact-`ed28dafb` external
execution/completion, returned product/inventory, visible observation/coadd,
and SEQ/OMP claims. Its retained limitations are the absent independent raw
manifest and sample ledger, scan-farm pre-normalization planes and commit-order
trace, wrapper/Slurm/environment/collection/retrieval chain, and historical
same-case S-X observation-realization files. F013 remains `open_conditioned`
on `SCI-ALIGN-001`, `SCI-CAL-001`, `SCI-AST-001`, `SCI-PTC-001`, and
`SCI-VAL-001`.

The coordinator-directed 2026-08-05 application-integration task separately
authorizes this MAP candidate for application integration. The dedicated
`codex/integrate-sci-map-001` branch was created from exact canonical
application base `9aae0e669384c5c0c0dda93debc194d6b8dac787` and advanced only
by fast-forward through `ed28dafb3`, `1b824f138`, `02b9eb303`, `f84b9fd7d`,
and `af0c849ce`. The excluded convolve/noise candidate
`02a198cbfb379eaf6ab279c5a3d44ee73ff90435` is not in that ancestry. Before
the integration records were edited, the branch tree was exactly the
`af0c849` application tree, `47aa745554e47514398e72d579625484abdcb79e`.
The branch-tip child of `af0c849` is a documentation-only integration commit
that changes this status, the integration ledger, and the dated
[application-integration handoff](../handoff/SCI-MAP-001_APPLICATION_INTEGRATION_DECISION_2026-08-05.md);
it is not a later application-source revision.

The owner subsequently fast-forwarded the verified MAP integration candidate
onto `codex/refactor-mainline`; its documentation-only integration tip is
`d5015fe716971bf8ea617e8a187311bf5af05185`, while exact accepted MAP
application source remains `af0c849ce59a5f80e5efc8db435bb6662863052f`.
Production remains `existing_use_only`, no upstream dependency is closed by
MAP acceptance, and neither production expansion nor Conan-lane import was
authorized by that integration.

## 2026-08-08 SCI-NOI-002 Application Integration

The project owner and coordinator authorize the bounded SCI-NOI-002
application candidate for integration. Current application mainline
`d5015fe716971bf8ea617e8a187311bf5af05185` is the direct merge-base and
ancestor of accepted candidate
`5b29e13548a6fec884c67b192dec20c92f0bbb62`; the candidate is exactly six
commits ahead with no mainline divergence. The dedicated
`codex/integrate-sci-noi-002` branch was therefore advanced by fast-forward,
without conflict resolution, patch reconstruction, or audit/coordination
history. Before the integration records were edited, its tree was the exact
audited candidate tree `641c724f40a9fa9f322f09c703705239439d2374`.

Independent Cycle 4 re-audit
`6de648f5ae2b37f5bc65162feae221f19bb84a5a` and canonical coordinator
closeout `d03ef80b31f704859ef836e368801dc17d92e76e` establish the bounded axes
`approved`, `conformant`, `complete`, and `existing_use_only`, with controlled
verdict `retain`. C4-R001--C4-R004 and Cycle 3 P1-001--P1-003 close. F001,
F002, F003, F004, F007, and F008 are closed within their exact contracts.
F005/RA-B004 remain `open_conditioned` under SCI-FLT-001, and F006 remains
`held_external` under SCI-FRUIT-001.

The exact candidate passed four of four required Release targets, 40/40
focused core tests, 2/2 focused and 32/32 full science-product tests, 127
applicable Python tests, 623/623 runnable CTests, and the complete 127-test
configuration preflight with no required skip or gap. The accepted paired
C++/Python matrix covers compact ECSV/NetCDF missingness, actual coadd
membership/count truth, preservation of configured standalone realization
files, and split Beammap zero/one/multiple logical-map packages. It found no
estimator, normalization, realization-generation/sign, count/default,
mapmaking/filter, output-selection/layout, physical-variance, or significance
scope expansion.

No astronomical reduction was required or claimed for this bounded closure.
The current intended-science-change ledger requires every entry to cite an
accepted reduction; it is deliberately unchanged rather than weakened or
bound to an unrelated historical run. The exact audited
`validation/product_contracts.json`, independent report/result/proposal, and
canonical closeout remain the authority for the externally visible product-
contract and schema corrections. Admitting deterministic audit evidence into
that separate ledger would require a future framework decision.

The documentation-only child of `5b29e135...` changes only this status, the
integration ledger, and the dated
[application-integration decision](../handoff/SCI-NOI-002_APPLICATION_INTEGRATION_DECISION_2026-08-08.md).
It does not modify the accepted application bytes. The owner fast-forwarded
this exact integration tip,
`4846fa4db39bd2f7d4ddc41f693836834cbc5ff4`, onto
`codex/refactor-mainline`; the exact accepted application source remains
`5b29e13548a6fec884c67b192dec20c92f0bbb62`. Production expansion, F005/F006
work, Unity execution, realization-count recommendations, calibrated
significance, and Conan-lane synchronization remain separate decisions.

## 2026-08-10 SCI-MAP-002 Application Integration

The project owner and coordinator authorize the owner-accepted SCI-MAP-002
third-successor application candidate for bounded local integration. The
dedicated `codex/integrate-sci-map-002` branch was created at exact canonical
application target `46ad23888a40f5102cdfd50c06e49a549bdf8a20` and merged exact
candidate `86f1582fad92bdd0453bca3264ce39478b00c227` with a no-fast-forward
merge. Local merge commit `214484e21a00e0c11d86c2b0460ec98b969469f2`
has those exact target and candidate commits as its first and second parents,
respectively, and its tree is the accepted candidate tree
`f655e96daa578bd77c9b16528c3aaadf882ee80d`. The complete four-commit MAP
repair lineage is preserved without conflict resolution, patch
reconstruction, squashing, rewriting, or application-byte alteration.

Independent re-audit
`a70424a69365d7ed20fb39c45bc6334cc9e7bafe`, report SHA-256
`fe07901504ad26916cab2c5589f452b1873c11ef215239653ed938f45eefd4d5`,
and canonical owner acceptance `3625bc1946910d8d6f13e82fa03f5815112d67a1`
close RA-001 as preserved, RA-002, RA-003 as preserved, RA-004 as preserved,
and RA-005. The accepted axes are `approved`, `conformant`, `complete`, and
`existing_use_only`, with verdict `accept`. The 43 imported application paths
are exactly the accepted candidate inventory. RTC-, PTC-, and Beammap-named
touches remain MAP processing-provenance and application wiring; they do not
authorize or introduce a separate CAL, RTC, PTC, Beammap, or unrelated
scientific change.

The exact integrated application bytes pass the six requested focused and
application build targets plus the complete default build; 75/75 focused JINC
and science-map FITS CTests; and all 666 enabled CTests among 667 discovered
tests, with the one unchanged disabled exact-product-sequence test not run.
The complete baseline-tool suite passes 173/173 tests, including 24/24 direct
product-contract tests. The required config preflight passes 127/127 tests,
all four mode kits, 8/8 compact-compatibility cases with zero skips, 100%
compact-surface coverage, and every typed authority audit. The raw-execution
census is 47 records with exact digest
`37bbb9c4a1a7ed78e3d79571a4cd6e0e745af2520eddb24f54ca191d52d4d1bf`,
zero review-required entries, and no drift. The 60-record validation ledger,
three-change/five-integration-commit science-change ledger, four-active/eight-
preparing validation-profile registry, product-contract JSON registry, and
session-exit audit with zero library exits, CLI exits, or growth all pass.
There are no required-data skips or unexpected error-level messages in the
passing gates.

This bounded local integration does not push or remotely merge the branch,
authorize Unity access or a reduction, expand production, launch BEAM or
other downstream work, start a re-audit, alter the accepted scientific
contract, or synchronize the Conan lane. Owner-controlled push and any later
application-mainline update remain separate actions.

## 2026-08-08 SCI-MAP-002 Local JINC Repair Candidate

The bounded SCI-MAP-002 application repair was prepared on
`codex/repair-sci-map-002` directly from exact canonical application mainline
`46ad23888a40f5102cdfd50c06e49a549bdf8a20`. That base contains accepted
SCI-MAP-001 application source and the integrated SCI-NOI-002 product,
identity, writer/finalizer, atomic-publication, and provenance seams. Frozen
coordination authority is Git object
`dd5894679bf12bf4a5fb551e871b3c6010ef9b9b` on
`codex/scientific-audit-framework`; its bounded handoff, coordinator review,
eight owner decisions, corrected scientific-contract audit, local evidence,
ledger proposal, and applicable handoffs govern this candidate.

The candidate preserves signed finite JINC lobes, phase-quantized point
sampling, the fully populated square cache, and the established accumulators
`N = sum(q_i c_i d_i)`, `C = sum(q_i c_i)`, and
`Q = sum(q_i c_i^2)`. It finalizes signal as `N/C` and the distinct formal
mapmaker weight as `C^2/Q`; replaces unit-bearing absolute conditioning gates
with finite-state, positive-`Q`, exact-cancellation, and documented
dimensionless realized-rho checks; and fails invalid selected-array identity or
JINC parameter domains before deposition or publication. Formal support is
authoritative, empirical policy may only downgrade it, coverage remains the
formal-support-only coefficient-squared integration-time sum in seconds, and
the kernel product is the realized processing-filtered source-template
response finalized as `K/C`.

One compact atomic mapmaking-provenance record per coherent observation or
declared processing segment carries requested/effective digests, resolved
array identities, realized numeric policy, and immutable product/HDU/digest
joins. No per-sample, per-detector, or per-pixel provenance is added. The
existing v3 provenance identity is retained because the new state is an
additive realization record rather than a format break.

The exact local tree passes all five required build targets and 634/634
enabled Citlali CTests (one pre-existing disabled test). The focused fixtures
cover signed direct equations; square edge, corner, and map-edge cropping with
no radial predicate; phase-bin boundaries and bounded point-phase refinement;
cancellation/rho, unit rescaling, finite-range and invalid-`Q` behavior;
selected-array and parameter-domain admission; formal/empirical support;
coverage seconds; kernel response; compact provenance joins; all-valid
no-broadening; and sequential/concurrent agreement under the declared numeric
policy. The complete baseline-tool suite passes 173/173 tests. The required
config preflight passes 127/127 tests, all four mode kits, 8/8 compact
compatibility cases with zero skips, 100% compact-surface coverage, and all
typed boundary audits. The raw-execution census remains the exact canonical
45-record digest
`09572da976aec89d56506394420b478426a6efbd0942c864571a8f6f311da2f8`
with zero review-required entries.

This local candidate does not authorize Unity access, a reduction, evidence
collection, re-audit, production-status change, parameter campaign, or
algorithm broadening. Unity evidence and a fresh independent re-audit remain
external gates. The provisional processed-PTC diagnostic-writer issue is
outside this frozen repair, is unchanged, and is not used as positive JINC
validation evidence.

## 2026-08-08 SCI-MAP-002 Successor Repair Candidate

The owner-authorized successor repair is prepared on
`codex/repair-sci-map-002-successor` from exact rejected application candidate
`854a04b124e083e64706fd043e105182fee568af`. It retains that candidate's
approved JINC estimator, signed-lobe, square-support, conditioning, response,
coverage, and compact-provenance semantics while addressing only re-audit
RA-001--RA-005.

RA-001 resets `N`, `C`, `Q`, `sum(abs(q*c))`, contributor count, and formal
support as one iteration-owned state for the same Beammap active-map subset.
Per-map realization summaries persist across active-subset passes and are
reaggregated into coherent observation totals; joins are invalidated for each
new realization pass and regenerated by the writer. RA-002 replaces generic
provenance labels with compact exact digests of the realized upstream kernel
template and enabled processing operators, including loaded kernel images,
source-center state, FIR coefficients, configured notches, IIR settings,
typed raw/processed activation, PTC cleaner settings, and realized scan and
dynamic-notch counts. Coverage records the
finite-positive effective processed-timestream sample frequency used by
`sum(c^2/f_s)`. No per-sample, per-detector, or per-pixel provenance payload
is added. RA-004 applies strict-positive JINC parameter admission only when
JINC mapmaking is selected, preserving inactive-JINC behavior for naive
mapmaking.

The RA-003/RA-005 deterministic matrix now exercises both production JINC
population paths under sequential and OpenMP policies, active-subset atomic
reset and multi-pass summary coherence, below/equal/above-`r_max` response,
failure-before-cache-admission for a generated non-finite coefficient,
formal-support finalization, analytic-zero and coverage-rate behavior, compact
actual-identity serialization, immutable joins, and observation-state failure
suppression when joins are absent. Neighboring science-map and FITS writer
tests continue to cover required writer finalization and failure-before-write
boundaries.

The successor passes the `citlali_cli` build; 18/18 focused JINC tests; all
660 enabled CTests with the one pre-existing disabled exact-product-sequence
test not run; the complete 173/173 baseline-tool suite; and the complete
127/127 config preflight, four mode kits, 8/8 compact-compatibility cases,
100% compact-surface coverage, and all typed boundary audits. The raw
execution census remains the canonical 45-record digest
`09572da976aec89d56506394420b478426a6efbd0942c864571a8f6f311da2f8`
with no review-required entries.

No Citlali reduction, Unity access, push, re-audit, BEAM/downstream launch,
production-status change, merge, or external contact is performed or implied.
A fresh independent re-audit remains a proposed, unexecuted next handoff.

## 2026-08-09 SCI-MAP-002 Second-Successor Repair Candidate

The owner-authorized second-successor repair is prepared on
`codex/repair-sci-map-002-successor-2` from exact application commit
`6c74d214a49af5520f02ca071b5d513b14b58b03`. The approved SCI-MAP-002 JINC
scientific contract is unchanged. Closed RA-001 active-subset iterative
reset/finalization behavior and closed RA-004 selected-JINC-only positivity
behavior are preserved; this candidate changes only RA-002, RA-003, and the
nonduplicative local RA-005 seams.

RA-002 now binds processing configuration only after observation setup has
constructed the actual kernel, FIR, configured-notch, IIR, PTC-cleaner, edge-
guard, sample-frequency, and population-topology state. Processing realization
binds only after successful raw execution. Compact per-scan traces are reduced
to ordered identities and counts for RTC/PTC flags, APT flags, map routing,
source and mean masks, processed signal/kernel state, PCA eigensystems and
applied cuts, configured/dynamic/per-detector notches, completed scans,
detector topology, outer policy, kernel template, and the exact FITS product
joins. Successful provenance rejects any required unavailable identity or
missing binding; no per-sample, per-detector, or per-pixel provenance payload
is serialized.

RA-003 and local RA-005 evidence now enter through the production Beammap
population dispatcher and production FITS writer. The deterministic matrix
covers two scans, two maps, two detectors, ordinary sequential/OpenMP outer
policies, detector grouping, a populated second active-subset pass, retained
inactive-map state, exact writer joins, post-raw binding order, and required-
output suppression before the first HDU when processing provenance is
incomplete. Existing signed-lobe, support, coverage, kernel, RA-001, and
RA-004 tests remain unchanged and pass.

The candidate builds `citlali_cli`; passes 19/19 focused JINC tests, 34/34
production science-map FITS tests, and 87/87 focused affected CTests; and
passes all 663 enabled CTests among 664 discovered tests, with the one
pre-existing disabled exact-product-sequence test not run. The complete
baseline-tool suite passes 173/173 tests. The full config preflight passes
127/127 tests, all four mode kits, 8/8 compact-compatibility cases, 100%
compact-surface coverage, and all typed boundary audits. The authorized raw-
execution census is 47 records with digest
`9c1633f362fa0534ea1b9f66cba6122fcec3b299aefe59504f19116de61900fb`
and zero review-required entries. The 60-record validation ledger and
three-change/five-integration-commit science-change ledger validate, and the
session-exit audit reports zero library/CLI exits and zero growth.

Phase 5 readiness remains `preparing` and not promotion-ready for its existing
external same-SHA, build-integration, and accepted-successor-baseline blockers.
No Citlali reduction, Unity access, push, re-audit, BEAM/downstream launch,
production authorization, merge, or external contact is performed or implied.

## 2026-08-09 SCI-MAP-002 Third-Successor Repair Candidate

The owner-authorized third-successor repair is prepared on
`codex/repair-sci-map-002-successor-3` from exact application commit
`02f443bfeb85f3b2e12a6eff60f3a77e77fe342c`. The accepted second-successor
re-audit record `550e677fbe3eb9777187acb53d816a55961a3511` is evidence only
and is not part of this application branch. This candidate is limited to the
two remaining RA-002 truthfulness defects and the nonduplicative RA-005
required-writer failure/serialization seam. Closed RA-001, RA-003, and RA-004
behavior and all approved scientific arithmetic, support, coverage, products,
and configuration policy are unchanged.

RA-002 now digests the exact realized source-protection mask and records every
successfully applied RTC notch operator in execution order with stage,
detector identity where applicable, center, width, and phase policy. The
compact observation identity includes the exact configured, fixed, shared-
dynamic, and per-detector operator sequence and truthful actual counts; a
successful realization rejects an unavailable required identity. Configured
provenance also identifies configured-notch widths and the fixed line-audit
center/width vectors. PTC PCA removal returns its final limit after forced-
index selection, standard-deviation selection, and clamping, and that returned
limit is published as `applied_cut` while configured/requested state remains
separate. No filter, mask, notch, PCA, or estimator arithmetic is changed.

The RA-005 seam uses the production required-output publication helper to
prove that a complete processing realization can be written, completed at the
observation boundary, and serialized with the exact joins generated by that
writer. A second complete-provenance attempt fails inside the required writer
after output work has begun and proves that the completion callback, JINC
observation state, product joins, and serialized successful publication remain
absent.

The candidate builds the focused JINC/science-map products and `citlali_cli`,
`citlali_test`, `citlali_science_map_truth_test`, and `citlali_safety_test`.
It passes 74/74 focused tests, 308/308 affected CTests, and all 666 enabled
CTests among 667 discovered tests; the one pre-existing disabled exact-product-
sequence test is not run. The baseline-tool suite passes 173/173 tests. The
full config preflight passes 127/127 tests, all four mode kits, 8/8 compact-
compatibility cases, 100% compact-surface coverage, and every typed boundary
audit. The raw-execution census is 47 records with digest
`37bbb9c4a1a7ed78e3d79571a4cd6e0e745af2520eddb24f54ca191d52d4d1bf`,
zero review-required entries, and no drift. The 60-record validation ledger,
three-change/five-integration-commit science-change ledger, four-active/eight-
preparing validation-profile registry, product-contract registry, session-exit
audit, and diff checks pass.

No Citlali reduction, Unity access, push, merge, re-audit, external contact,
production authorization, or BEAM/downstream launch is performed or implied.
Owner push, coordinator identity verification, and a separately authorized
fresh independent re-audit remain external follow-up dependencies.

## Historical 2026-07-31 SCI-MAP-001 Bounded Repair Lane

This section preserves the repair-lane chronology and its candidate-time gate
states. Statements below about a then-pending final re-audit are historical
evidence, not current instructions or current package status; the application-
integration disposition above supersedes them as live state.

The project owner approved a bounded repair of `SCI-MAP-001` findings
F001-F011 on `codex/repair-sci-map-001`, created directly from governing
application source `9aae0e669384c5c0c0dda93debc194d6b8dac787`. The audit and
coordination lines remain read-only authorities. The convolve/noise candidate
`02a198cbfb379eaf6ab279c5a3d44ee73ff90435` is deliberately excluded and does
not land first.

The repair scope is the accepted ordinary-naive, array-grouped Stokes-I
successor contract: contract-derived fixtures; typed exposure, count, support,
and validity state; atomic full-precision map-bundle admission followed by one
admission commit phase; centered integer common-grid embedding with `L = I`;
preservation of the existing `Q += u`, `N += u * signal`, and
`K += u * kernel` operation
order; nonprecision coefficient labeling; the eight distinct F010 products,
compatibility aliases, explicit absence rules, and lossless realized
provenance. [ADR 0009](adr/0009-science-map-bundle-admission-and-validity.md)
and [the scientific conventions](SCIENTIFIC_CONVENTIONS.md) record the durable
meaning.

The candidate records the closed pre/post observation/coadd coefficient
stages, freezes a validated raw F010 snapshot before filtering, and carries
that immutable input through filtered signal, coefficient, F010, and alias
HDUs with matching lossless `RAWPDGST` identity. Unsupported JINC,
detector-grouped, and other non-v1 profiles retain their established legacy
coadd arithmetic with explicit successor-product absence and no F009/F010
claim.

The ordinary primitive uses one detector/sample order for sequential and
requested-parallel calls. Concurrent scan commits are serialized and governed
by `within-scan-exact-scan-farm-2gamma-n-sumabs-v1`: binary64 planes are tested
against long-double per-scan sums at the pre-registered
`2 * gamma_n * sum(abs(scan_value))` bound, while integer fact planes are
exact. The raw-execution read census is advanced only for the new immutable
science identity's existing kernel and separate-polarimetry state reads; it
adds no raw configuration authority.

The local candidate snapshot passes the required implementation gates without
required-data skips or unexpected error-level records: all five requested
build targets complete; CTest executes 588/588 enabled tests successfully
(one pre-existing disabled test); the focused science-map executable passes
29/29 contract, provenance, and equation tests; its ThreadSanitizer build
passes 7/7 repaired-primitive tests; 147 baseline-tool tests pass; and the full
config preflight passes 127 unit tests, all four mode kits, all eight compact
compatibility cases, 100% compact-surface coverage, and every typed boundary
audit. The classified raw-execution census remains 45 records with zero
review-required entries at digest
`09572da976aec89d56506394420b478426a6efbd0942c864571a8f6f311da2f8`.
The successor validation epoch and product registry parse and list cleanly.
Those initial local repair-candidate results did not themselves satisfy F012
or the independent re-audit.

This lane does not authorize general reprojection, interpolation, GLS,
covariance regularization, new defaults, or changes to RTC, PTC, JINC,
noise-realization, convolve, Wiener, source-fitting, Pointing/OOF, Beammap, or
fruit-loop algorithms. Historical accepted products and profiles retain their
original versioned contracts. Contract status is `approved`; implementation
remains `nonconformant`, validation `in_progress`, production
`existing_use_only`, verdict `amend`, and re-audit `required`. F009 and F010
remain `addressed_pending_reaudit` until a fresh independent disposition.

The human evidence owner executed all seven exact-SHA
`SCI-MAP-001-UNITY-001` cases on 2026-08-03 and returned the corpus locally.
The 2026-08-05 read-only reconciliation binds every captured executable and
reduction index to candidate `ed28dafb37f9113c0d3c95297148157129a90886` and
records the exact product inventory, evidence limitations, missing `S-X-SEQ`
observation-level realization serialization, and typed-WCS/Stokes discrepancy
in the campaign closeout note. Do not repeat the campaign. The later owner
amendment accepts F012 only for bounded external product/execution/SEQ-OMP
claims and retains every missing lane as a limitation; this reconciliation
does not close findings. F013 continues to condition calibration/unit/response,
projection/WCS, coefficient/covariance, and upstream-eligibility conclusions
on `SCI-ALIGN-001`, `SCI-CAL-001`, `SCI-AST-001`, `SCI-PTC-001`, and
`SCI-VAL-001`. A fresh
`codex/reaudit-sci-map-001` worktree must assess the committed repair and the
returned external corpus before findings or production disposition can change.

The independent re-audit at
`851035e67f63bdb2bacc122b17566877a9e6db97` remains intact historical evidence.
The project-owner amendment at
`6409a36d324072c9b29145c620d01a0686275870`, reproduced byte-for-byte as
`handoff/SCI-MAP-001_OWNER_SCOPE_EVIDENCE_AMENDMENT_2026-08-05.md` with
SHA-256 `52be19700b73659ba1847012d4cb0766407399cda5899570acb79bf5b45221f3`,
authorizes a second bounded repair only for F005 aggregate/index fail-closed
safety and coadd-enabled observation-realization persistence. It also defines
the production WCS/card tests and accepts F012 only for the named external
product/execution/SEQ-OMP claims, with every missing lane retained as a
limitation and no Unity rerun required solely for those absences.

The second-cycle candidate rejects floating and signed-count aggregate
overflow and finite projected coordinates outside the representable index
domain before live bundle mutation. It persists required observation
realizations alongside coadd realizations, preserves observation/coadd
ownership and realized cardinality, and propagates missing required writer
slots before the first HDU. Production-path fixtures enforce typed/sidecar to
physical-FITS WCS separation `<= 0.1 arcsec`, exact orientation and centered
integer placement, finite/unit-bearing threshold-card identity and aliases,
sidecar agreement at `rtol=1e-12`, complete realization identity, and
unchanged-WCS atomicity. Normal finite-domain mapmaking, coadd, threshold, and
WCS policies are unchanged.

The complete local second-cycle gate set passes: `citlali_cli`, the monolithic
test executable, the safety executable, and the isolated production-FITS
executable build; 592/592 enabled CTests pass with the one pre-existing
disabled test unchanged; the focused contract/provenance/truth executable
passes 31/31; its ThreadSanitizer build passes 9/9 without a race report; the
production FITS suite passes 22/22; all 147 baseline-tool tests pass; and the
127-test config preflight passes all four mode kits, eight compact
compatibility cases, 100% compact-surface coverage, and every typed-boundary
audit. These are repair-candidate results for fresh independent review, not a
finding or conformance disposition.

The second-cycle independent re-audit at
`fc26e24e6543d1102f9fcc9bf4e849369b39dd04` proposed F005, F007, and F010
for closure, but found one remaining F004/F011 bookkeeping defect: completion
provenance multiplied both observation and coadd products by the global
filtered-stage count even though coadd-enabled filtering writes only the raw
observation stage and writes both raw and filtered coadd stages. Those proposed
closures are re-audit findings, not coordinator-integrated canonical closure.

The final bounded bookkeeping candidate now applies the already-established
observation and coadd output-stage counts separately. In the audited one
observation, one-coadd, three-map, two-realization filtered case it records the
exact 18 realization writes and 9 empirical product maps; the existing
non-coadd filtered and coadd unfiltered states remain unchanged. This alters
only realized provenance cardinality, outside the numerical and output-routing
paths.

The final-bookkeeping local gates pass: all six required build targets
(`citlali_cli`, the monolithic test executable, the safety executable, the
focused truth executable, its ThreadSanitizer build, and the isolated
production-FITS executable) complete; the exact three-state cardinality test
selection passes 3/3; 593/593 enabled CTests pass with the one pre-existing
disabled test unchanged; the focused truth, ThreadSanitizer, and production
FITS suites pass 31/31, 9/9 without a race report, and 22/22; all 147
baseline-tool tests pass; and the 127-test config preflight passes all four
mode kits, eight compact compatibility cases, 100% compact-surface coverage,
and every typed-boundary audit. These remain repair-candidate results for a
fresh independent exact-SHA re-audit, not a finding or conformance disposition.

F004 and F011 remain pending the final exact-repair-SHA re-audit. F005, F007,
and F010 retain only the second-cycle re-audit's proposed closure pending
canonical disposition. F009 and F010 remain `addressed_pending_reaudit`;
production remains `existing_use_only`. F012 is owner-accepted only in the
amendment's bounded terms. F013 remains conditioned on `SCI-ALIGN-001`,
`SCI-CAL-001`, `SCI-AST-001`, `SCI-PTC-001`, and `SCI-VAL-001`; this repair
closes none of them.

On 2026-08-01 the versioned human-run campaign package for exact candidate
`ed28dafb37f9113c0d3c95297148157129a90886` was prepared under
`validation/campaigns/SCI-MAP-001-UNITY-001/repair-ed28dafb/`. It pins all
seven repaired-success cases, successor product contracts, explicit owner
deployment values, native TolProj/TolTECA source ordering, independent F010
reconstruction inputs, collection manifests, and frozen analysis. Package
preparation did not access Unity. The owner subsequently executed a bounded
minimal transfer of the seven cases; the external products remain in the
owner-supplied local corpus rather than this repository. The durable
`SCI-MAP-001_EXISTING_CORPUS_CLOSEOUT_2026-08-05.md` records what is present,
what is unavailable, and the exact re-audit route. The package also records
ALIGN-OD1 through ALIGN-OD8 and
ALIGN-C001 as owner-approved at record commit
`4f905f4f353e91847a303f4f3959654f3f03c302`, with canonical identity correction
at `35cc8ce246e8e70c569e650be6c1eae2c91b80ef`, and the bounded repair/re-audit
handoff at coordination commit
`0309fd48a973a6e7e136224906ac49c02f0171be`, and clean coordination-ledger HEAD
`846128c8ee6dc27851bd6c71aeecbe4739e1d24a`. The dedicated ALIGN phase-0 repair
is active from base `9aae0e669384c5c0c0dda93debc194d6b8dac787`, but no ALIGN
application-repair commit or re-audit exists. ALIGN implementation therefore
remains nonconformant, validation is in progress, and production remains
`existing_use_only`. A MAP campaign result cannot close ALIGN, CAL, AST, PTC,
or VAL; F013 remains conditioned until the ALIGN repair, exact-repair-SHA
evidence, and fresh re-audit succeed.

## 2026-07-26 Conan 2 Build Review

The previously deferred TolTECA build implementation is now available and has
received an initial architecture review. Exact evidence, requirement
dispositions, compatibility gaps, and the bounded integration sequence are
recorded in
`doc/TOLTECA_BUILD_INTEGRATION_REVIEW_2026-07-26.md`.

The project selected the **Adapt** path. Tula CMake's typed Conan 2 feature
registry, generated-preset workflow, explicit first-party package graph, and
compiler matrix are accepted as the foundation for the successor build. The
reviewed `citlali/v4.x_conan2` target is not a drop-in application build: it
intentionally contains only a five-source static-library slice, 41 headers,
and the Gaussian-model test, with no production CLI or generated source
identity.

The full refactored application still requires 709 Citlali headers, eight
active compiled library sources, the CLI, more than 500 focused CTests,
embedded default configuration, and source/dependency provenance. Kidscpp v3
also omits the active TolTEC raw-data adapter and the presently constructed
but apparently unused sweep fitter. Direct HDF5 and Zlib ownership must be
made explicit.

Phase 5 build integration is therefore unblocked but not complete. The next
work is a bounded compatibility and target adaptation, followed by the full
local gate, a Unity point smoke run, and the frozen same-SHA four-mode matrix.
The existing build remains available until the new path proves all of those
gates. No numerical algorithm changes are part of this integration.

A 2026-07-31 isolated retest of the latest upstream revisions materially
improved this disposition: Tula, Kidscpp, and the Citlali CLI build under exact
Homebrew LLVM 20 and C++23, and their available in-tree tests pass. The
installed Citlali package-consumer test still fails because CPM-provided
NetCDF C++ headers and library metadata do not propagate through the exported
Tula package. The bundled macOS profile also resolves unversioned Homebrew
`llvm` rather than enforcing LLVM 20, one Tula CMake Python test assumes a
specific Conan launcher form, and the real TolTEC reader tests remain skipped
without fixtures. These are adaptation entry gates, not reasons to replace or
freeze the application mainline.

## Current Snapshot

- On 2026-08-22, the scientific owner froze the exact SCI-ALIGN v0.1 Stage B
  r0.3 and SCI-AST v0.1 Stage B r0.3 scientific-contract packets after their
  bounded joint revision and implementation-blind horizontal coherence audit.
  The shared boundary identity is exactly
  `SCI-ALIGN_TO_SCI-AST v0.1/r0.1`; its two installed copies are byte-identical
  with SHA-256
  `04357d36b302d607b95950f529044e178deb2528d0c6f656d90da93067a5da36`.
  The freeze preserves all stable normative IDs and the typed unresolved
  owner questions; it establishes scientific-content authority only, not
  implementation conformity, observational validation, readiness, or
  production authorization. The exact content bindings and successor rules
  are recorded in the scientific-contract library's
  [ALIGN/AST freeze record](scientific_contracts/audits/ALIGN_AST_HORIZONTAL_R0.3/SCI-ALIGN_AST_STAGE_B_R0.3_FREEZE_RECORD.md).
- A 2026-07-30 coherent raw-I/Q event investigation has produced the first
  mode-aware observe-only production slice. The current RTC/PTC learning
  path records accepted intervals per detector UID (a run-scoped row key, not
  persistent identity) and compacts only within that UID, so a physical
  network event loses its tone-vector identity and
  fans out into many records. A versioned, fail-closed template schema,
  non-mutating classifier, alternating-half evaluation, typed configuration,
  strict template loader, all-network observation sidecar, and focused C++/
  Python tests are now in place. The extended evaluation scores all 11
  networks present in the corpus: 572
  event/network vectors and 1,210 quiet epochs. The same descriptive point
  selects 167/216 independently participating responses and 0/1,210 quiet
  epochs and surfaces 52/356 responses at shared epochs that did not
  independently trigger. Stable high-cosine but low-amplitude control modes
  show that cosine alone is not a pathology trigger. nw8 remains the positive
  benchmark and nw9 explicitly fails a single-mode stability gate, but
  neither result forms a runtime network allow-list. A catalog-time-blind
  three-state HMM trained on the first half of science observation 152431 now
  independently recovers 96.2% of catalog events in the held-out half and
  transfers with 78.3% and 81.1% recall to observations 152419 and 152433
  after unlabeled target-intrinsic shape normalization. All matched
  transitions have the expected direction and exceed 200 circular-shift null
  trials, while two quiet controls have zero catalog matches. Frozen-scale
  decoding exposes strong nonstationarity, including a 10.9-fold nw3 scale
  increase within 152431; shape evidence and absolute severity must therefore
  remain distinct. This is forensic validation, not an automatic flagger.
  See
  `handoff/SCIENCE_IQ_HELD_OUT_MODE_DETECTION_2026-07-30.md`. The opt-in
  production sidecar clusters RTC-seeded shared epochs and attempts a bounded
  raw-I/Q score for every raw network present, including networks that did not
  seed the event. It writes explicit template and compatibility status and
  changes no samples, flags, weights, learning state, or maps. The first
  bounded Unity
  smoke at `91f99bde` loaded all 11 templates and wrote a schema-valid
  sidecar, but exposed a lifecycle defect: standard RTC diagnostic output
  cleared detailed scan summaries before the observation-level sidecar read
  them, producing zero candidates. The corrected path now copies only
  threshold-passing seeds into a compact scan-keyed cache before detailed QA
  cleanup and clears that cache after sidecar publication. Its CLI build,
  14 focused tests, all 532 enabled CTests, and the full 123-test config
  preflight pass. A corrected observation-152433 Unity smoke, broader corpus
  validation, and same-input enabled/disabled output identity remain the next
  gates;
  coherent masking and subtraction remain disabled. See
  `handoff/COHERENT_RAW_IQ_MODE_OBSERVE_ONLY_ARCHITECTURE_2026-07-30.md`.
- A 2026-07-24 pointing fruit-loop investigation is active. Five controlled
  observations have exact no-feedback seeds but monotonically brighter and
  broader fitted sources through four feedback passes. Production
  subtract/add-back now has opt-in per-scan/array diagnostics; direct
  signal/kernel round-trip and controlled injected-Gaussian recurrence tests
  pass, rejecting a basic sign or unconditional double-add error. The frozen
  obsnum 133410 maps reveal that the low absolute flux cuts select a broad,
  one-sided positive model: 95--98% of active selected pixels and 57--79% of
  tapered positive model sum lie beyond 40 arcsec at the seed. Controlled
  learning, template-taper, and detector-weight Unity ablations are complete:
  learning and tapering are not material causes, and recomputing post-addback
  weights is image-array identical to the control. Fruit loops recover source
  width toward the propagated kernel width. The 13-variant follow-up matrix
  shows stable ten-iteration convergence and a strong PCA-depth response:
  cleaner strength, not broad model support or projection choice, controls the
  correction size. Cleaner-free real-source fits are farther from the
  matched-APT reference, so the reference mismatch does not establish a
  fruit-loop fault. A diagnostic-only, fail-closed full-PTC injected-source
  pair is now implemented locally: restart-matched control and injected
  branches differ only by adding a declared source through the pristine unit
  kernel before model subtraction, and the comparator fits their difference
  through every saved iteration. The first paired Unity run exposed an exact-
  restart defect: checkpoint v1 omitted retained PTC weight-validation state,
  so its control continuation diverged from the uninterrupted trajectory.
  Checkpoint v2 now stores and restores that state, rejects v1 checkpoints,
  and requires an exact uninterrupted-control gate before transfer metrics
  are interpreted. Its local CLI/test builds, all 514 enabled CTests,
  synthetic analysis-tool recovery, and complete config preflight pass. The
  corrected v2 Unity pair now passes exact continuation. The injected source
  recovers monotonically through iterations 9--13, its PSF converges to the
  realized kernel, centroids remain stable, and successive map changes shrink.
  The extended pair through iteration 18 again passes exact restart and
  converges to kernel-normalized recovery of 95.8%, 94.9%, and 98.3% for
  a1100, a1400, and a2000, with stable centroids, kernel-matched widths, and
  1.0--1.7% final map changes. The original monotonic growth is therefore
  resolved as stable recovery of cleaner-suppressed signal, not runaway
  feedback. The remaining 1.7--5.1% attenuation is a measured scientific
  limitation and not an automatic correctness fix. Production defaults
  remain unchanged. A 2026-07-26 calibration-reference assessment now
  separates the use cases: the existing products support qualified relative
  astrometry and effective processed-PSF use, do not support absolute
  photometric/transfer calibration, and cannot yet predict associated science
  response because no local pointing/science association or science-mode
  injection exists. The iteration-18 amplitude/shape plateau does not pass the
  all-array 1%, 2%, or 5% two-transition whole-map criterion; no production
  stopping policy was adopted. A minimum checkpoint-v2 Unity matrix and a
  bounded science-injection design await owner selection/approval; no new
  reductions have been requested. The follow-on 108-observation extension now
  has an independent, frozen quality baseline from all 324 RC1 array maps and
  processed kernels: 54 observations are labeled normal, 38 marginal, and 16
  stress for experiment design. The original five contain four normal, one
  marginal, and no stress observations. The 16 common-binary ten-iteration
  Stage A sentinels are now complete and downloaded: all 480 iteration metrics
  are finite, all 432 transitions are measurable or explicitly classified,
  and the predeclared Stage B gate passes with 8 normal, 5 marginal, and 2
  stress observations retaining all three source associations. At the strict
  combined endpoint gate, 7/48 array trajectories pass at 1%, 21/48 at 2%,
  36/48 at 5%, and 40/48 at 10%. One stress a2000 trajectory follows a
  cross-array-inconsistent source and eight trajectories have FWHM fits
  censored at the pointing fitter's upper bound; neither is counted as
  convergence. Astrometry is therefore qualified per source-associated stable
  trajectory, effective-PSF use is qualified only for uncensored fits,
  photometric calibration remains unsupported, and science response remains
  unmeasured. No stopping policy is adopted. The 92-observation Stage B array
  has now completed under the exact Stage A executable and unchanged policy.
  Its originally failed task 81 was rerun alone; all 16 Stage A and 92 Stage B
  jobs now pass product, log, config-checksum, and provenance audits. The
  complete analysis covers 108 observations, 324 array trajectories, and
  3,240 maps through iteration 9. It exposed a product-semantic defect in the
  historical pointing-table
  `sig2noise`: it is fitted amplitude divided by full-map RMS, so recovered
  source structure makes it a dynamic-range diagnostic rather than
  statistical significance. The population analyzer now excludes that legacy
  quantity from convergence, reports formal `amp / amp_err`, source-free
  background and roughness, and a versioned blank-sky empirical PSF S/N
  separately. A backward-compatible pointing-table v2 appends truthful
  `peak_over_full_map_rms` and `fit_sig2noise` columns while retaining the
  legacy column. The complete morphology-aware population supports a
  discussion candidate of 3% amplitude change, no evaluation before iteration
  6, and two consecutive all-array passes. Every one of 225 unresolved-source
  array trajectories resolves at 3%, with a 1.87% P90 and 3.57% maximum
  stopped-to-iteration-9 residual. Planetary disks use observation-epoch JPL
  Horizons diameters convolved with each realized kernel; only 77/99 planet
  trajectories resolve at 3%. The complete V0 multi-metric rule resolves
  57/108 observations. Of the 51 others, 23 are measurement-limited and 28
  retain measurable but unresolved trajectories appropriate for short
  checkpoint-v2 continuation. Formal and empirical point-source S/N rise
  while source-free background does not increase monotonically, confirming
  that the historical full-map dynamic-range decline is not scientific S/N
  loss. Separate PSF, centroid, map, support, learning, and noise criteria
  remain unapproved. See the
  [convergence-criteria discussion](FRUIT_LOOP_CONVERGENCE_CRITERIA_DISCUSSION_2026-07-27.md).
  The local implementation snapshot passes the `citlali_cli` build, all 517
  enabled CTests, all 135 baseline-tool tests, the complete 123-test config
  preflight and strict audits, and all 33 fruit-loop tool tests.
  Exact injected-source pairs remain reserved for one representative of each
  quality stratum. These are descriptive strata, not data rejection or
  production policy. See the
  [feedback investigation](FRUIT_LOOP_FEEDBACK_INVESTIGATION_2026-07-24.md)
  and
  [calibration-reference assessment](FRUIT_LOOP_CALIBRATION_REFERENCE_INVESTIGATION_2026-07-26.md),
  plus the
  [population extension plan](FRUIT_LOOP_POPULATION_EXTENSION_PLAN_2026-07-26.md).
- A 2026-07-24 reliability investigation is active for two long
  108-observation pointing jobs that received `SIGBUS` on the same a1400 Ceres
  solve after 45 completed observations. The fitter code is unchanged across
  the failed and current commits; 512 repeated synthetic fits and an exact
  138-fit replay from the downloaded scientific maps both pass, including
  ASan/UBSan instrumentation of the fitter translation unit. Corrected
  observation-boundary RSS is approximately 0.8--1.1 GiB rather than the
  step-wide 26/41 GiB Slurm peaks. Current work adds PID-level resource,
  executable-mapping, and robust signal diagnostics plus a low-level
  config-slicing/native-run harness. No algorithm or fit policy has changed,
  and a native Unity failure frame is still required before choosing a fix.
  TolPROJ now has a tested submission-time executable snapshot and
  checksum-verified node-local launcher on its development branch. This
  prevents future queued/running reductions from depending on a mutable
  `build/bin/citlali`, but is recorded as an operational safeguard rather than
  proof of the historical `SIGBUS` root cause.
  See the
  [investigation handoff](../handoff/CITLALI_MULTI_OBSERVATION_SIGBUS_INVESTIGATION_2026-07-24.md).
- Phase 5 validation-epoch preparation is complete as of 2026-07-24. The
  historical four-profile Phase 4 epoch remains active and immutable; a
  separate four-profile `phase5-v2.1-candidate-2026-07-24` epoch is registered
  as preparing. Its config comparison is exact except for the versioned
  `tolteca-native-project-bindings-v1` policy, which permits host/project path
  prefixes to move while preserving bound file and directory identities.
  Preparing profiles have no accepted baseline records, require an explicit
  comparator, and cannot report an accepted verdict. All four available V2.1
  suite fixtures pass config, product-contract, and product-comparison smoke
  gates; promotion remains blocked by runtime-provenance V1 in every fixture,
  missing science pointing provenance, the deferred build review, and the
  absence of a same-SHA four-mode candidate matrix. The one-command fixture
  verification matches all recorded outcomes. All 134 baseline-tool tests and
  the 123-test full config preflight pass. See the
  [successor-epoch preparation record](PHASE5_VALIDATION_EPOCH_PREPARATION_2026-07-24.md).
- Runtime resource debt D16 is closed as of 2026-07-24. TolPROJ keeps refactor
  runtime threads and generated Slurm CPUs coherent, rejects oversubscription
  before its recommended submission path, and preserves legacy defaults.
  Citlali uses an independent runtime safety net that resolves Slurm, affinity,
  and hardware
  availability, caps rather than aborts an allocated job, emits one warning,
  and writes `citlali-runtime-provenance-v2`. Local build, focused tests, full
  gates (500 CTests, 119 baseline tests, and 118 config tests), and the 147-test
  TolPROJ suite pass. The matching Unity case passed at `d339053cc` in
  `pointings_v22/redu00`: six requested threads matched six affinity-available
  and six effective OpenMP threads without adjustment; runtime provenance V2
  is valid, the run completed all 12 PTC chunks with no logged issues, and all
  non-profile scientific products are exact against `pointings_v21/redu00`.
  The intentionally mismatched direct-submission case then requested 12
  threads inside a six-CPU affinity allocation. It emitted exactly one
  resource-cap warning, continued with six effective and realized OpenMP
  threads, recorded the adjustment in valid V2 provenance, completed all 12
  PTC chunks, and again produced exact non-profile products. [The runtime
  resource contract](RUNTIME_RESOURCE_CONTRACT_2026-07-23.md) records the
  evidence.
- Refactor baseline: `376e0022`.
- Production code inspected by the external review: `84670829`.
- Latest accepted point reduction: Phase 3 exit checkpoint `redu66`, produced
  by `2a974e0dd`, is exact against full-Wiener checkpoint `redu65` across all 19
  non-profile scientific products, including complete RTC/PTC timestreams,
  with zero changed or skipped records. Their 490-leaf configs are exact. Both
  profiles contain the same multiset of 78 stage/context records; only elapsed
  values and concurrent completion order differ. The run has 12 complete PTC
  chunks, zero logged issues, all required provenance valid, and a successful
  VAST-backed exclusive output-root acquisition. `redu64` remains the accepted
  mature library-exit checkpoint and `redu63` the first compiled boundary.
  Observation-resolved astrometry
  provenance `redu61`, disabled polarimetry capability provenance
  `redu60`, external KIDs/config-source provenance
  `redu59`, post-processing authority cleanup `redu58`,
  realized provenance `redu57`, typed source-fitting `redu56`, source-finding `redu55`, map-filter `redu54`,
  enabled-filtering `redu53`,
  unfiltered `redu51`, and bounded full-noise-output `redu49` remain the
  immediate post-processing, pointing, and noise-products control fixtures.
- The Phase 4.1 self-contained point smoke `pointings_v21/redu00`, produced by
  `cfae989ce`, accepts the raw-only `phase4.1-v2.1` pointing policy. It
  completed all 12 PTC chunks in 135 log seconds with no error-level records,
  and every required provenance sidecar is valid. Requested and effective map
  filtering are disabled, realized filter-context and filtered-map counts are
  zero, and no filtered product directory exists. The raw pointing table
  contains three valid fits from three attempts, one for each array.
- Phase 3 full-Wiener point `redu65`, produced by `6dd0057f8`, is accepted
  against matched OG `redu10` at `ffc6b907`. Both use five noise realizations,
  a Gaussian template, and `lowpass_only: false`, and both execute all six
  expected Wiener core calls. The seven filtered products pass the strict
  scientific-tolerance gate with 148 compared records and no skips; the
  three-array pointing-fit table is exact. The refactor run has zero issues.
- Latest accepted OOF reduction: refactor `redu02` for observations
  152385-152387, produced by `9ea6d7f01`, is exact against accepted refactor
  `redu01`. The established OG `redu00` versus refactor relationship is
  unchanged. All 30 comparable products are
  present with no skipped records; pointing-table data and all per-observation
  ECSV/FITS dates are exact, and all scientific numeric differences pass the
  standard `2e-8 + 1e-10 * abs(reference)` tolerance. The only accepted
  differences are inactive RTC-despike config metadata recorded differently
  by the legacy and typed paths.
- Phase 4.1 OOF smoke `redu00` in the self-contained validation suite, produced
  by `e97de3fd`, intentionally enables diagnostic Gaussian fitting while
  retaining `psf_preserve` and `map_center`. All three observations completed
  in 59.4 seconds with zero logged issues, all required provenance valid, and
  nine valid array fits from nine attempts. Its matched APT differs materially
  from the older accepted OOF fixture, so this is mode-kit execution evidence,
  not a numerical replacement for accepted `redu02`.
- Latest accepted science reduction: clean single-job four-iteration sequence
  `redu28` through final `redu31`, produced by `a7a35a00`. Its 502-leaf config
  is exact against accepted `redu23`; all 12 FITS and 15 NetCDF product sets are
  complete. All 84 map layers pass the science-equivalence gate with maximum
  relative RMS `7.09e-14`, all integer diagnostics are exact, and all 1,394
  NetCDF variables pass. The final run has zero logged issues and every required
  provenance record is valid. This supersedes `redu23` as the science fixture.
- Latest accepted Beammap reduction: Phase 3 checkpoint `redu06`, produced by
  `6dd0057f8`, is exact against accepted `redu05` across all 12 comparable
  products and 16,453 comparison records, including complete detector TOD,
  diagnostic NetCDF, detector-fit tables, and six split-map FITS products. Its
  529-leaf config is exact, all required provenance is valid, and the log has
  zero issues. It accepts the fruit-loop input/feedback and mature Wiener
  failure-contract tranches for Beammap.
- The Phase 4.1 self-contained Beammap `redu00` produced by `cfae989ce`
  accepts the split-output correction. It completes 198 PTC chunks and three
  internal Beammap iterations in 3,779 log seconds with no error-level
  records, and all required provenance is valid. Its final APT marks 196, 27,
  and 38 bad detectors in a1100, a1400, and a2000; the split bad-detector FITS
  files now contain exactly those counts, while the good files contain 2,901,
  1,186, and 886 detectors. The three iteration fit counts, final
  network-position flags, and complete kernel-map diagnostic summary are exact
  against rejected predecessor `189bbf85d`, establishing that the fix changes
  output completion rather than Beammap science. Commit `e496dcb6e` catches
  the CCfits base exception at required map/header boundaries, and
  `a68bf1737` omits unavailable per-detector FITS keywords while retaining
  `NaN` in the authoritative APT table for compatibility with Unity's older
  CCfits. All 13 established Beammap product families pass. The immutable
  version-one contract continues to describe the historical 13-product
  snapshot. Successor contract `phase4.1-beammap-products-v2` classifies and
  schema-checks the required `citlali_restart_checkpoint.nc` and accepts all
  14/14 current products without changing the active V1 profile.
- `redu23` and `redu24` completed all 12 PTC chunks with zero error-level log
  records and complete TOD/diagnostic products. Their common numeric products,
  FITS maps, and pointing tables are exact; only profiling timing differs.
- `redu21` and `redu22` had exact common numeric products with complete TOD
  comparison, but both contained 12 logged NetCDF errors.
- The same YAML exposed two provenance defects in `redu22`: an effective IIR
  default appeared for a disabled filter and an extinction sentinel changed.
  `redu25` validates the intended disabled-state provenance correction with
  exact scientific products.
- Local `citlali_cli`/test builds and full config preflight pass.
- CTest discovers and passes all 490 tests. The Phase 4.1 config preflight now
  passes 117 focused tests; the checked leaf contract covers 578 leaves and the generated
  startup schema covers 728 normalized YAML nodes. The six new direct tests
  cover the production rejection of experimental maximum-likelihood
  mapmaking, analytic flux conversion, detector-specific calibration,
  detector pointing, and two source-finder safety boundaries. Eleven additional
  NGC4449 candidate tests cover cap-independent effective learning state,
  interval/penalty compaction, diagnostic decoupling, fruit-loop activation and
  realized feedback, Beammap policy isolation, and truthful standardized-map
  naming. Three additional tests cover the diagnostic-only learning/HK match
  contract and required sidecar output. Two additional Wiener tests cover
  fail-closed compensated-template normalization and unchanged
  well-conditioned convolution.

These facts are characterization evidence, not a production-equivalence claim.

### NGC4449 Full-Science Candidate Investigation (2026-07-21)

The first five-observation, ten-iteration NGC4449 run exposed four blocking
Citlali contracts: statically empty fruit-loop feedback, formal-weight
standardized maps mislabeled as S/N, a diagnostic learning cap that truncated
operational state in input order, and warning amplification that obscured QA.
The bounded investigation and candidate corrections are recorded in
`doc/NGC4449_CITLALI_INVESTIGATION_2026-07-21.md`.

Local builds, all 481 CTests, the 116-test config preflight, and 106 baseline-
tool tests pass. The changes are not an accepted scientific snapshot:
applying the full effective learned state intentionally changes the
previously cap-truncated flags and therefore requires a successor Unity science
profile and an intended-science-change ledger entry before acceptance. The
immutable phase-4 v1 product checks remain available for historical artifacts;
candidate v2 basic-map checks reserve S/N names for empirically calibrated
products. A new learning-housekeeping QA sidecar correlates deduplicated
busy-network pathologies with selected TolTEC thermometry and dilution-fridge
samples while remaining strictly outside the flagging and learning policy.

The first one-observation spatial-feedback control then exposed a separate
configuration-authority defect: science YAML requested
`pointing.source_strategy.fruitloops_center_mode: map_center`, but the science
execution path never loads the pointing plan and therefore continued with
automatic off-center peaks. A successor typed control,
`timestream.fruit_loops.source_center_mode`, is now owned by the processed-
timestream request, serialized in its snapshot and NetCDF config record, and
adapted directly to the fruit-loop processor. The additive `auto` default
preserves prior behavior. The NGC4449 successor requests `map_center`; a Unity
run must confirm the realized log before this becomes accepted science
evidence.

The project owner then approved state-complete cross-job fruit-loop
continuation so NGC4449 iterations can be extended without discarding learned
state. ADR 0006 defines the new required atomic
`citlali_restart_checkpoint.nc` artifact and explicit
`timestream.fruit_loops.restart_path`. The checkpoint stores compacted
operational masks and detector penalties, absolute iteration identity, ordered
observations, map type, creator version, and the complete learning-policy
snapshot; bounded diagnostic event history is intentionally excluded. Loading
is fail-closed for the stored compatibility contract, `path` and
`restart_path` are mutually exclusive, and `max_iters` is the absolute
exclusive stop. Local split-run tests show five completed synthetic learning
iterations plus a two-iteration restart exactly match seven uninterrupted
iterations. Local CLI/test builds, 488 CTests, the 116-test complete config
preflight, and all 108 baseline-tool tests (including 60 reduction-audit
tests) pass. A matched Unity split versus
uninterrupted science run is still required; the already-running older binary
cannot create this new checkpoint.

The first real exact-restart control, performed for the full-PTC
injected-source experiment on 2026-07-25, invalidated checkpoint schema v1.
Restarted absolute iteration 9 differed from uninterrupted iteration 9 by
4.6--26.6% relative RMS in signal maps and 8.3--49.7% in weight maps. The
missing state was the validated PTC weighting accumulator and finalized
detector-factor vectors retained in `PTCProc` across in-process iterations.
Schema v2 now stores those vectors and their phase, records a canonical
processed-timestream policy snapshot, and rejects v1 checkpoints. Focused
restart tests, the 500-test `citlali_test` binary, the local CLI build, and the
complete 123-test config preflight pass. A new uninterrupted v2 trajectory
plus exact restarted control is required before the injected-source transfer
experiment can be interpreted.

The completed older-binary continuation then exposed an invalid-success
boundary in lowpass-only kernel filtering. The latest radial `a1400` template
has `abs(sum)/sum(abs)` approximately `0.004`; unit-sum convolution therefore
amplified a compensated transfer kernel by a cancellation condition number of
about 251 and produced filtered signal/kernel/weight products with no valid
flux interpretation. A shared serial/OpenMP runtime contract now rejects a
non-finite, zero-L1, or cancellation-conditioned unit-sum template below a
`0.05` DC fraction, limiting normalization L1 gain to 20 and reporting all
conditioning values plus the full-Wiener corrective route. Well-conditioned
convolution behavior is unchanged. Local serial and OpenMP CLI/test builds,
all 490 CTests, the 117-test complete config preflight, and all 108 baseline-
tool tests pass. An NGC4449 full-Wiener Unity successor remains required
before acceptance; all filtered `a1400` products from the lowpass-only
NGC4449 series remain quarantined.

The follow-up raw-readout investigation on 2026-07-29 established the
producer-confirmed schema of `Header.Toltec.AdcSnapData`: shape `[2,4096]`,
with index `0` representing the beginning of the raw data file, index `1` the
end, and signed 12-bit ADC counts in `[-2048,2047]` stored in a NetCDF
`short`. The current input reader now names that boundary ordering and count
domain without changing numerical behavior. In the eight downloaded NGC4449
pointings, nw9 reaches both rails at both file boundaries in every
observation; nw3/nw4 have low headroom with sparse rail contact; and nw1,
nw2, and nw8 exhibit late map pathology without ADC saturation. ADC
utilization does not acquire the broader pathology's 152420 onset, so clipping
is a real nw9 validity problem but not its common cause. Retained debt D17 now
requires a cold-boundary saturation validator and explicit persisted
severity, while leaving warning, network-exclusion, and reduction-failure
thresholds unapproved pending representative validation.

## Active Phase

**Phase 4.1 - TolTECA operator config structure** is complete as of 2026-07-23,
and **Phase 4.2 - technique and performance review** is complete as of
2026-07-17. The project owner added both stages between the adopted Phase 4
evidence package and final Phase 5 integration. Phase 3 library/session work
is complete: local gates pass and Unity point `redu66` accepts the output-root
ownership repair and exact scientific behavior at the first compiled
boundary. Phase 2 config authority and provenance remains complete at Unity
point `redu62`. Formal Phase 5 integration remains blocked on the deferred
TolTECA build review; compilation-independent validation-contract and
integration-packet preparation may continue.

The TolTECA build owner is preparing a Citlali v4.x build approach intended to
apply here but has not yet provided an implementation for review. The
[`build integration requirements`](TOLTECA_BUILD_INTEGRATION_REQUIREMENTS_2026-07-23.md)
define the outcome and evidence expected from that work without prescribing
its tools or creating a competing build-system rewrite. This tree retains its
current working CMake path until the implementation can be evaluated and
adopted, boundedly adapted, or explicitly deferred.

Compilation-independent Phase 5 readiness is current as of 2026-07-24. The
existing local path builds `citlali_cli`; its previously established CTest
  gate remains valid, and the current 123-test config preflight and 134
baseline-tool tests pass. The 60-record validation ledger, three-entry
intended-science-change ledger, eight-profile/two-epoch registry, and
session-exit audit are valid, with zero supported library exits or growth. The
[`integration record template`](PHASE5_INTEGRATION_RECORD_TEMPLATE.md) now
captures the frozen-SHA build decision, local gates, four-mode Unity matrix,
science/capability disposition, and integration authorization without
pre-filling unavailable evidence. This readiness does not freeze a candidate
or close the deferred build criteria.

TolPROJ commit `e0754af` supersedes the custom suite installer and staging
layers introduced by commits `39f724d` and `8310c24`. The canonical
`suite.yaml` now contains only path-free observation selections and validation
metadata. `tolproj validation-suite init` queries TolPROJ's metadata database
and uses the existing native project builders to create ordinary `point`,
`oof`, `beammaps`, and `science` projects. The science project contains its own
complete pointing support, while the selected-observation Beammap builder
discovers source-matched pointing support from metadata. Raw discovery and
copying, tune reduction, cohort construction, APT seed selection and matching,
Beammap flux estimation, and `--refactor` reduction setup all remain owned by
the established TolPROJ commands. Native `project.yaml` is deliberately live
workflow state rather than a hashed immutable artifact. Verification guards
the portable selection and required native structure without objecting to
normal status, cohort, or APT updates. The workflow does not provision an OG
tree, submit jobs, or run Citlali. All 104 TolPROJ tests pass. Freshly created
Unity projects subsequently completed point, OOF, Beammap, and science smoke
reductions with their requested products and no unexpected errors, closing
the Phase 4.1 execution gate.

TolPROJ follow-up commit `d2c90f3` applies the first Unity setup corrections.
The native skeleton is mode-minimal: point and OOF omit an unused nested
`pointings/` directory; Beammap omits both unused `pointings/` and `apts/`;
science retains its pointing-support structure. All generated Citlali
`02_redu.sh` scripts now request the configured partition (`toltec-cpu` on
Unity). TolPROJ file logging is action-specific (`copyraw.log`,
`reducetunes.log`, `matchapts.log`, `pointings.log`, `science.log`, and
`flxscale.log`) instead of funneling independent steps into `tolproj.log`;
SLURM stdout remains separately named `<jobname>-%j.out`. All 105 TolPROJ tests,
full Ruff, and byte-compilation pass.

TolPROJ commit `9fb4c80` closes a science setup ordering hole found during the
first suite attempt. Science setup now verifies that every configured
`cal_objs` pointing-product directory exists before writing reduction configs,
and accepts `--pointing-reduction reduNN` so setup uses the same accepted run as
pointing flux calibration. This converts a late TolTECA `invalid calobj path`
failure into an actionable TolPROJ preflight error. All 106 TolPROJ tests pass.

The populated Unity tree then showed that existence alone is insufficient:
TolTECA recursively requires exactly one `ppt_*.ecsv` under each `cal_objs`
path, while an observation root can contain both raw and filtered tables.
TolPROJ commit `704b486` makes the established raw pointing product explicit,
validates exactly one table under `<obsnum>/raw`, and emits that directory for
science and Beammap pointing references. All 106 TolPROJ tests, full Ruff, and
byte-compilation pass.

Citlali commits `95b7b7f57` and `f59c663f8` establish config kit
`phase4.1-v2.1`. The self-contained OOF smoke showed that the prior default
produced vacuous all-zero pointing-fit tables, so OOF now enables diagnostic
Gaussian fitting while preserving PSF-preserving mapmaking and map-centered
fruit-loop support. Routine standalone, science-support, and Beammap-support
pointings now default to raw products; Wiener settings remain visible for an
explicit validation overlay but filtering is disabled. TolPROJ commit
`16ebe69` vendors the complete 29-file canonical kit byte-for-byte, retains
`phase4.1-v2` for historical reproducibility, and selects V2.1 only for fresh
`--refactor` setups. All 139 TolPROJ tests and Ruff pass. No Citlali
compilation is required for these numbered-YAML integration changes.

The four native-project smoke gates are complete. Point
`pointings_v21/redu00` verifies the V2.1 raw-only policy with three valid array
fits and no filtered outputs. OOF `redu00` verifies diagnostic Gaussian fits
under PSF-preserving mapmaking. Science `redu03` verifies the unchanged science
V2/V2.1 policy across two observations, four fruit-loop iterations, raw and
filtered coadds, noise products, and learning outputs. Beammap `redu00`
verifies all 198 PTC chunks, three internal iterations, APT good/bad
classification, and complete good/bad split FITS products after the required
split-output correction. All four runs completed without unexpected
error-level records. This closes Phase 4.1 and retained-debt item D09.

Compilation-side Phase 4 work is explicitly deferred as of 2026-07-16 pending
review of the TolTECA developer's revised C++ build and integration approach.
Do not change Citlali CMake structure, presets, dependency management, CI build
lanes, install/export rules, or cluster build helpers until that direction is
understood. This is a sequencing decision, not acceptance of the current build
as the final reproducible-build solution. Phase 4 continues meanwhile through
strict validation, current baseline/ledger work, controlled performance
evidence, and scientific-contract documentation that is independent of the
eventual compilation strategy.

The first compilation-independent Phase 4 tranche establishes a versioned
validation epoch. Four named profiles pin the current point, OOF, science, and
Beammap snapshots to their required provenance, exact low-level configuration,
and mode-appropriate product comparator. Point `redu66` is the zero-tolerance
structural-closeout snapshot; clean science `redu31` is the current
scientific-tolerance snapshot. One profile-driven command now performs the run
audit, config comparison, and product comparison without duplicating the
existing scientific comparator logic. Accepted snapshots are immutable.
Future intentional algorithm, default, schema, or product changes create a
successor epoch with a predecessor comparison and explicit scientific
rationale instead of silently replacing a baseline or loosening its policy.

The profile command now includes a fourth, versioned scientific-product
contract gate. `validation/product_contracts.json` classifies all accepted
FITS, NetCDF, ECSV, and CSV products: point 21/21, OOF 31/31, science 28/28,
and Beammap 13/13. Configuration-controlled families are evaluated against the
generated merged low-level YAML in both directions: requested output must be
present and disabled output must be absent. Products without an independent
switch remain required companions of their parent output; operational timing
and bounded learning records remain optional diagnostics. The contract records
scientific identity, coordinate frame, axes, units, indexing, missing-value,
and fatal required-write policies while naming existing metadata debt rather
than inventing semantics. See the
[scientific product contract](PHASE4_SCIENTIFIC_PRODUCT_CONTRACT_2026-07-16.md).

The intended post-baseline science-change census is now machine-readable in
`validation/intended_science_changes.json`. It identifies three accepted
imports from `gw_dev`: the RTC/PTC parallel determinism fix, the three-commit
Wiener optimization, and the active-detector PCA optimization. Full source and
integration commits are recorded. Four patch-equivalent cherry picks are
verified mechanically by stable Git patch identity; the manually transplanted
determinism fix is tied to its direct two-run OMP evidence. Every entry records
its expected behavior and numerical/schema effect, affected modes and product
families, accepted-run evidence, and limitations. Scientific behavior already
present at baseline `376e0022` is explicitly inherited rather than relabeled,
and later OG `ffc6b907` is recorded as a comparator rather than an imported
commit. Future non-structural changes require a ledger entry before acceptance.

The canonical human scientific contract is now
[`SCIENTIFIC_CONVENTIONS.md`](SCIENTIFIC_CONVENTIONS.md). It consolidates the
validated identity distinctions, sample/detector/map shapes, coordinate frames,
units, indexing, missing-data rules, requested/effective/observation/realized
semantics, output-failure policy, and active numerical gates. It explicitly
keeps enabled polarimetry and R-channel execution outside the validated
capability boundary and collects unresolved scientific-owner decisions without
inventing answers. During that census, the product registry's RTC/PTC
`output_scan_index` description was corrected to match the writer and NetCDF
metadata: it is the one-based original scan number, while dimension positions
remain zero-based. No product data or schema changed.

The canonical current software map is now
[`ARCHITECTURE.md`](ARCHITECTURE.md). It records the active target and CLI
entry, session/result boundary, runtime and scientific data flow, configuration
state transitions, lifecycle owners, failure and product contracts, and the
allowed direction for new dependencies. It explicitly distinguishes active,
transitional, unbuilt legacy/experimental, and deferred paths. In particular,
`Engine` remains an active but frozen compatibility aggregate, header-defined
mode and numerical code remains transitional, and the four unbuilt historical
main programs are not supported entry points. The document does not disguise
the still header-dominant physical build or authorize the deferred CMake and
dependency work.

The broader section-F.2 exit criteria are now mapped in the
[`Phase 4 closeout census`](PHASE4_CLOSEOUT_CENSUS_2026-07-16.md). Of the 15
criteria, ten are closed by implementation and evidence, two are closed by an
explicit owner scope decision or proportionality exception, and three are
compilation-dependent and remain deliberately deferred. The five focused ADRs
are indexed in `doc/adr/README.md`; root `CODEX.md` is now a concise canonical-
document redirect; and [`RETAINED_DEBT.md`](RETAINED_DEBT.md) records each
deliberate limitation with role owner, reopening trigger, and exit condition.
The adopted external-review Phase 4 compilation-independent criteria are
complete. The project owner subsequently added two explicit pre-integration
stages: the
[`four-mode TolTECA authoring structure`](PHASE4_1_TOLTECA_CONFIG_STRUCTURE_PLAN_2026-07-16.md)
and the
[`whole-code technique/performance review`](PHASE4_2_TECHNIQUE_PERFORMANCE_REVIEW_PLAN_2026-07-16.md).
These additions do not change the census counts or waive the three deferred
build criteria. They do replace the previous instruction to remain idle until
the TolTECA build direction is available.

The TolTECA build owner is unavailable until the week following 2026-07-16.
The project owner authorized a bounded
[`Phase 5 preparation lane`](PHASE5_PREPARATION_AND_INTEGRATION_PLAN_2026-07-16.md)
so closeout planning does not sit idle. This is not formal Phase 5 integration
and does not waive criteria 6, 7, or 10. The source disposition, final
same-SHA validation matrix, and integration packet can be prepared now; CMake
changes, placeholder deletion, final candidate tagging, and integration remain
blocked on the build review. Phase 4.1 and Phase 4.2 are the only additional
tranches authorized by this scheduling workaround.

The controlled-performance evidence path is now specified without touching
deferred compilation infrastructure. A Unity-side wrapper records GNU Time
wall/RSS/I/O data together with Citlali log time, exact config leaves, bounded
input hashes, runtime policy, binary identity, serious log counts, and
profile-stage totals. An offline campaign analyzer requires same-node warmups,
at least three alternating measured Beammap pairs, matched config/input/runtime
policy, complete measurements, an explicit runtime budget, and required RSS
measurement; it reports paired ratios plus median and IQR. The checked-in
campaign is a diagnostic template rather than a mandatory Phase 4 run. If used,
the 5% wall-time ceiling applies and peak RSS remains required evidence with an
evidence-driven limit.

The GNU Time wrapper passed its first live Unity exercise in point `redu67` at
`7ca0be50c`. It captured matching retained and attached evidence, binary and
dependency identities, host/storage/runtime policy, 131.08 seconds external
wall time, 110.477 seconds Citlali time, and 908,316 KB peak RSS. The active
point profile accepted `redu67` against immutable baseline `redu66`: zero
logged issues, zero differences across 490 config leaves, and zero changes in
2,064 records from 19 products. This qualifies the wrapper integration but does
not constitute a Beammap performance conclusion.

The project owner accepted a proportionality exception to a dedicated Beammap
campaign on 2026-07-16. Twelve accepted refactor checkpoints range from
3,397.522 to 4,215.296 seconds with a median of 3,594.693 seconds, move in both
directions, and end with a 1.9% adjacent increase. A prior 13.0% total-time
increase coincided with 1.3% faster mapmaking and was concentrated in
VAST-sensitive PTC and diagnostics I/O. This history and repeated scientific
validation show no sustained regression signal. Serializing Citlali jobs would
not control unrelated VAST traffic, so eight dedicated hour-scale reductions
are not justified now.

Future naturally required Beammap validation should use the wrapper to collect
peak RSS and full provenance. A controlled campaign becomes mandatory only for
a sustained runtime regression, unexplained stage slowdown, memory failure,
peak RSS near node capacity, or a material hot-path change. Profiling overhead
is likewise investigated when a performance signal warrants adding an explicit
control. See the
[controlled performance protocol](PHASE4_PERFORMANCE_PROTOCOL_2026-07-16.md).

A planned post-refactor re-reduction of approximately 50 historical Beammap
observations will provide the broader operational performance census. The
[`corpus plan`](BEAMMAP_CORPUS_PERFORMANCE_CENSUS_PLAN_2026-07-23.md),
manifest template, and offline analyzer are collection-ready as of 2026-07-23.
They reuse the existing GNU Time evidence record, verify observation identity
against Beammap provenance, require one current record per expected
observation, extract workload and output-volume evidence, report population
distributions and workload relationships, and preserve only explicit
same-observation comparisons. Unlike observations are not treated as repeated
trials, and ranked observations are never silently excluded. Eight focused
tests cover completeness, identity, pairing, grouping, workload relationships,
conflicting overrides, and failure behavior. The census itself remains a
future release baseline, not a Phase 4 closeout prerequisite.

Retained-debt item D15 now has a bounded offline evidence path. The
[`fruit-loop convergence study`](FRUIT_LOOP_CONVERGENCE_STUDY_2026-07-23.md)
and manifest-driven analyzer compare consecutive raw coadds for every array,
check support, weights, aperture and peak behavior, and require stable effective
learning state before simulating an explicitly non-production stopping rule.
The five active NGC4449 spatial-feedback iterations pass the study protocol
but do not demonstrate an early stop: the sequence changes non-monotonically
when learned state takes effect, and only the final transition passes the
exploratory all-array rule. The older map-path continuation resets its learning
lifecycle and is not appended as false state-continuous evidence. Production
retains `max_iters`; representative checkpoint-complete sequences and
scientific-owner threshold approval are still required to close D15.

Phase 1 safety stabilization is complete for point, Beammap, science, and OOF.
OOF refactor `redu01` closes the multi-observation date-header gate and is the
accepted comparison against OG `redu00`. Do not reopen typed analysis-control
migration during Phase 4; validation and reproducibility are now the priority.

Operational config migration must proceed one authority domain at a time with
the one-way requested-to-effective-to-realized contract, focused tests, and the
existing mode gates. Compact-config production rollout and open-ended file
splitting remain out of scope.

The initial Phase 3 session boundary is implemented locally. A non-copyable
`citlali::session::ReductionSession` owns sequential run state and returns a
structured `ReductionResult` containing status, diagnostics, product roots,
and published provenance artifacts. Standard reduction loading and processor
selection now execute inside that session. The CLI remains the only layer that
prints result diagnostics and translates success to a process exit code.
Focused tests cover success, exception conversion, failure recovery, two
sequential runs, nested-run rejection, CLI policy separation, independent
header compilation, and multi-translation-unit linkage. Both local test
targets build, all 448 CTests pass, and full config preflight passes. This is
the facade checkpoint, not the Phase 3 exit gate: reachable library exits,
complete internal failure classification, remaining lifecycle ownership cuts,
and validation of the first `.cpp` boundary remain open. The
[bounded ownership plan](PHASE3_LIBRARY_SESSION_PLAN_2026-07-15.md) records the
sequence and stop rules.

The first failure-boundary and exit-census slice is also complete locally.
`ReductionSession` classifies canonical config, I/O, output, runtime, and
internal errors without terminating the process. Eight direct setup exits are
retired without touching numerical loops. An independent scan-context test
found and repaired a real include-order dependency on typed runtime policy.
The new conservative session audit follows 667 project-header dependencies
from the reusable entry and freezes a no-growth baseline of 94 direct library
exits across 22 files, with no CLI exits in the graph. The
[exit census](PHASE3_SESSION_EXIT_CENSUS_2026-07-15.md) defines the bounded
retirement order and separates low-risk setup/output work from mature
timestream and Wiener kernels. The first post-baseline cluster removes all six
TOD output-selection config exits. Invalid strings, empty or nonpositive chunk
lists, negative counts, and impossible selection modes now accumulate atomic,
path-aware config diagnostics. The adjacent effective row-selection boundary
now converts invalid effective modes, empty source-crossing selections, and
out-of-range chunks to canonical errors while preserving valid row assignment.
The current dependency-reachable count is 85. Its isolated test also
characterized the remaining ambient named-logger dependency in the legacy
`get_config_value` helper for later ownership work.

The first observation-input tranche centralizes the three duplicated KIDs
matrix validity checks used by direct, loaded, and gap-aligned RTC input.
Finite matrices retain the same path; NaN and infinite values now become
canonical I/O errors that a `ReductionSession` can report without terminating
the process. Three focused tests cover the contract, and the session audit is
down to 79 dependency-reachable library exits.

The observation/input setup census group is now complete. Detector-count and
cross-network sample-rate mismatches, invalid gap-alignment sample rates,
negative derived extinction, missing polarization calibration groups, invalid
IIR/Nyquist combinations, and Beammap fit-map shape mismatches all use explicit
canonical failure categories. Existing valid setup, metadata reads, and
numerical work are unchanged; the sample-rate path retains one metadata read
per network. Eight focused contract tests pass, and the session audit is down
to 71 dependency-reachable library exits.

Required FITS image and PHDU output-slot validation is now session-safe. Nine
map, Stokes, array, noise-map, and PHDU cardinality exits route through one
canonical required-output failure helper: the library logs the concrete slot
diagnostic and throws an output error, while only the CLI selects a process
exit code. Valid slot lookup and map writing are unchanged. Focused success
and failure tests pass, including every retired branch, and the session audit
is down to 62 dependency-reachable library exits.

The FITS/ECSV adapter tranche completes the output census group. CCfits'
nonstandard `FitsException` hierarchy is caught at operation boundaries and
classified as input I/O or required-output failure; ECSV input and atomic
publication use the same categories. Negative-path tests found and fixed the
distinction between `FitsError` and its sibling open/create exceptions. The
last apparent exit in this group was inside a fully commented, unused Gaussian
transfer-function prototype, which was removed as dead code. The audit reached
57 exits after this tranche.

The final three non-kernel mapmaking preconditions are also session-safe.
Unsupported polarization/grouping combinations, non-altaz Beammap requests,
and missing Wiener template FWHM values now throw canonical config errors;
successful policy and template setup are unchanged. The audit now reports 54
dependency-reachable library exits, all confined to mature RTC, PTC,
timestream, and Wiener implementations. Further retirement must proceed by
measured algorithm-boundary tranche with corresponding mode validation, not by
mechanical replacement.

Run-owned profiling migration is complete locally without changing production
timing records. `ReductionSession` owns and resets a non-copyable
`StageProfileCollector`; the explicit owner now crosses loading, processor
selection, reduction, iteration, observation, generic output, engine setup and
pipeline, Pointing ordered-output, and Beammap internal and specialized-output
boundaries. Output-directory configuration, every production timing scope,
and sidecar publication use that owner. The process-static collector and the
legacy implicit adapter are deleted, and the collector is not stored in
`Engine`.

Tests prove sequential-run reset behavior and verify representative reduction,
observation, and map-output records in the supplied collector. Both local build
targets pass, all 451 CTests pass, and full config preflight passes after the
atomic cutover. Unity point `redu63` confirms unchanged products and profile-
sidecar behavior. Its profile contains the same 76 stage/context records as
accepted `redu62`; only elapsed values and the natural completion order of
concurrent chunk writes differ.

The first concrete lifecycle cut after profiling removes a duplicate collector
reset from `run_reduction_pipeline`. Reset policy now belongs only to
`ReductionSession`, and a regression test proves that records created before
scientific-pipeline entry survive in the same run-owned collector. This is the
bounded stale-state repair required by Phase 3 step 4; no observation or scan
state was moved without a demonstrated hazard.

The first real compiled implementation boundary is accepted.
Timestream enum name tables and parse/format definitions now compile once in
`src/citlali/core/config/timestream_enums.cpp`; the public header retains enum
declarations and small predicates. The header shrank from 946 to 712 lines and
the new source is linked through `citlali`. One immediate before/after CLI
compile pair was 62.4 versus 63.7 seconds, so this slice demonstrates neither a
build-time win nor a material regression. All three local targets build, all
451 CTests pass, and full config preflight passes. Unity compile and point
`redu63` accept the boundary with zero product differences and no runtime
regression attributable to the extraction.

The first bounded mature-implementation exit tranche is accepted for its point
coverage.
Two PTC weighting exits now classify non-contiguous network grouping as input
I/O failure and impossible counters as an internal failure. RTC kernel setup
classifies mismatched kernel-image cardinality as invalid configuration. Valid
paths and numerical loops are unchanged; focused contracts cover each error
class. The dependency audit now reports 51 library exits and zero CLI exits.
Point `redu63` exercises the unchanged valid PTC weighting path exactly. The
next production tranche is fruit-loop map ingestion and requires matched
science and Beammap validation after its local checkpoint.

The fruit-loop map-ingestion tranche is locally complete. All 37 exits in
`TCProc::load_mb` now become canonical config or input-I/O failures at the
session boundary. Required file discovery, FITS header/schema, grouping and map
identity, WCS, and cardinality diagnostics retain their concrete context.
Optional `GROUPING` and `RADESYS` handling ignores only missing-key exceptions,
preventing real schema failures from being swallowed after the move to
exceptions. Valid loading and numerical processing are unchanged. All three
local targets build, all 453 CTests pass, full config preflight passes, and the
session audit is down to 14 library exits with zero CLI exits. Matched science
and Beammap fruit-loop validation is pending.

The three adjacent fruit-loop feedback exits are also retired locally behind a
header-isolated invariant boundary. Non-contiguous calibration grouping,
unknown detector-array identity, and out-of-range map indices now become
session-owned input-I/O failures before the affected map access. Interpolation
and map-to-TOD loops are unchanged. All three local targets build, all 454
CTests pass, and the session audit is down to 11 library exits, all in serial
or OpenMP Wiener filtering. This change shares the pending science and Beammap
fruit-loop acceptance runs.

The Wiener failure-boundary tranche is locally complete. Shared runtime
contracts cover serial and OpenMP template geometry, pixel spacing,
kernel/weight identity and shape, finite kernel peaks, and FFTW resource
creation. The OpenMP allocation path captures exceptions inside each worker,
synchronizes before worksharing, and rethrows only after leaving the parallel
region; partial FFTW resources are reset before failure. Valid filtering and
denominator arithmetic are unchanged. All three local targets build, all 455
CTests pass, full config preflight passes, and the conservative session audit
now reports zero dependency-reachable library or CLI exits. Standard point and
focused full-Wiener point are accepted. Fruit-loop science and fruit-loop
Beammap validation remain required before accepting these final mature
tranches.

The exit audit now also scans every implementation source under
`src/citlali/core`, closing a blind spot in the original header-reachability
census. The wider scan found and retired three invalid APT-table exits and one
invalid Lissajous chunk exit. Manual review confines the remaining textual
exits to successful CLI help/version handling and two legacy main programs that
CMake does not build. No supported non-CLI path retains explicit process
termination.

Unity point `redu64` accepts the standard point path at `6dd0057f8`. Its merged
configuration is byte-identical to `redu63`; the strict complete-product gate
opens every RTC/PTC array and reports 21 common products, 2,041 comparison
records, zero changed records, and zero skipped records. The audit reports 56
files, 22 stable comparable products, 12 PTC chunks, no logged issues, and all
required provenance valid. Total log time is 174.880 seconds versus 169.728
seconds and PTC chunk spacing differs by 0.5%, so no performance regression is
attributed. The queued science config enables fruit loops but retains
`wiener_filter.lowpass_only: true`, so it exercises convolution rather than
Wiener denominator construction. It remains the fruit-loop science gate. A
focused point run with noise maps enabled and `lowpass_only: false` supplies the
full-Wiener denominator gate. The fruit-loop science and Beammap runs remain the
mode-specific acceptance gates for map ingestion and feedback.

The full-Wiener gate is accepted on matched OG `redu10` and refactor `redu65`.
Their 490 low-level leaves differ only in the OG/refactor output directory and
the corresponding telescope-file path; the two telescope inputs have identical
SHA-256 hashes. Both runs execute six Wiener core calls with five noise maps and
`lowpass_only: false`. The strict filtered-product comparison reads seven
products and 148 records with zero changed or skipped records under the
established `2e-8 + 1e-10 * abs(reference)` profile. The pointing-fit table is
exact across all columns. Maximum signal and kernel absolute differences are
`6.34e-9` and `7.99e-10`. Refactor non-uniform denominator work totals 38.4
seconds versus 42.9 seconds for OG; the uncontrolled pair shows no performance
regression. The refactor run has no logged issues and valid required
provenance. OG's twelve `NetCDF: Not a valid ID` records are its known legacy
limitation and are not accepted as refactor behavior.

Beammap `redu06` accepts the remaining mature Phase 3 tranches for that mode.
Its low-level config is byte-identical to accepted `redu05`; both runs complete
198 PTC chunks and expose the same valid provenance and product inventory. The
strict zero-tolerance comparison reads every comparable FITS, NetCDF, and ECSV
product, including complete detector TOD, and reports 12 common products,
16,453 records, zero changes, and zero skips. Total log time is 4,215.296
seconds versus 4,136.440 seconds, a 1.9% uncontrolled difference with no
performance attribution.

The matched science attempt at `6dd0057f8` stopped during configuration before
creating a `reduNN` directory. TolTECA emitted the historical
`timestream.output.rtcdiag.enabled` leaf, which the new complete startup schema
did not recognize. Because that diagnostic prevented installation of the raw
execution adapter, the later kernel-template check reported the misleading
secondary error `wiener filter kernel template requires kernel`. Commit
`7ef43ef93` explicitly classifies the historical switch as an ignored
compatibility spelling: RTC diagnostics remain required and are always
written. The Wiener prerequisite now reads typed raw policy instead of mutable
`rtcproc` state, reducing the checked legacy access census from 44 to 43. The
exact failed science YAML now passes local configuration and reaches the raw
data boundary; all 456 CTests and full config preflight pass. A Unity science
rerun is required before closing the science fruit-loop gate.

The first repaired science rerun was invalidated by two Citlali jobs sharing
the same output root while `fruit_loops.save_all_iters=true`. One job advanced
to `redu26` and attempted to read `redu25/coadded/raw` while the other job was
still writing observation products into `redu25`; the resulting missing-map
diagnostic correctly exposed the incomplete input. This is an output-directory
ownership failure, not evidence of a numerical or fruit-loop ingestion change.
Production session execution now holds a nonblocking filesystem lease on the
configured output root from successful runtime setup through final provenance
publication. A competing Citlali process fails immediately with a required-
output diagnostic, while reductions using distinct output roots remain
independent. Focused tests cover contention, automatic release, independent
roots, and public-header linkage. The CLI build, all 460 CTests, and full config
preflight pass locally. Clean single-job science sequence `redu28` through
`redu31` then completed normally at pre-lease commit `a7a35a00`: every
iteration consumed its immediately preceding complete map directory, the final
run logged no issues, and exact-config scientific equivalence against accepted
`redu23` passed. This closes the fruit-loop map-input repair gate. The output-
root lease then passed its first Unity/VAST exercise in point `redu66`: the
parent log records successful exclusive acquisition, the run completed without
issues, and all non-timing products are exact against `redu65`. This closes the
Phase 3 output-ownership and compiled-boundary gates.

The runtime domain is the first operational Phase 2 migration. Requested,
effective, and realized runtime state are now separate in memory, and execution
consumes the effective thread and runtime policy. Remaining direct mutable
runtime reads are confined to config construction. The required, atomically
published `runtime_provenance.yaml` sidecar uses the stable
`citlali-runtime-provenance-v1` schema. Unity `redu27` validates the sidecar,
zero serious log issues, and exact pre-existing point products. The runtime
domain is complete; the next operational domain is timestream output selection
and chunking.

The timestream-output domain routes RTC/PTC output shape, outer-buffer
allocation, NetCDF serialization mode, metadata, selection, and scan-index
construction through typed configuration. The required, atomically published
per-observation `timestream_output_provenance.yaml` carries the versioned
requested/effective/realized output record. Unity `redu28` validates all 12
selected and realized RTC/PTC chunks, both registered TOD files, zero serious
log issues, and exact existing products. The former processor output-mode and
telescope chunking mirrors are removed; parser and writer boundaries receive
typed values explicitly. The local CLI/test build, all 229 tests, and full
config preflight pass. This domain is complete.

Work has started on the `raw-timestream` domain. Downsample enablement,
requested factor/frequency, anti-alias validation, and effective sample-rate
preflight now use typed raw-time-chunk configuration. Frequency-derived factors
are synchronized into the RTC downsampler only as an execution adapter. A
divergence test proves typed policy wins over stale processor mirrors. Typed
policy also controls FIR/notch/IIR setup, kernel-dependent allocation and
products, flux-unit selection, and extinction setup; processor objects retain
the corresponding numerical state. All 231 tests pass. Remaining RTC flagging,
source-protection, line-audit, and diagnostics boundaries are being migrated in
bounded clusters.

Raw source-protection activation now flows requested typed policy to realized
typed state and then to the RTC execution adapter. Learned-mask application,
FITS event-mask provenance, and RTC diagnostic impulsive-product shape consume
typed policy directly. The shared processed source-protection activation follows
the same direction. All 232 tests pass; line-audit and remaining diagnostic
configuration are the next raw-timestream clusters.

The line-audit cluster now uses typed policy for model-protected PTC audit
activation, model-subtraction requirements, notch-family selection, iteration
counts, frequency overrides, and dynamic edge-guard decisions. RTC diagnostic
sidecars, TOD headers, and chunk summaries serialize requested raw settings from
typed config. Existing RTC notch methods still consume the processor options
object as a numerical adapter, and realized edge-context/guard sample counts
remain processor state. The CLI build, all 232 tests, and full config preflight
pass.

The processed migration now has its first explicit one-way adapter:
`TimestreamFruitLoopsConfig` synchronizes the numerical `PTCProc` fields after
loading. A focused divergence test proves typed values overwrite adapter state.
This enables direct typed parsing to replace legacy parsing incrementally. All
236 tests and full preflight pass.

Direct typed parsing now owns the core fruit-loop lifecycle and model-selection
fields before the one-way processor adapter runs. This is a staged extraction:
expert fruit-loop numerical fields still arrive through the legacy parser and
typed mirror until their cohesive reader is moved. All eight real config
profiles, all 236 tests, and full preflight pass.

The direct fruit-loop reader now covers the complete typed fruit-loop surface,
including expert local-noise, adaptive-support, feedback, interpolation, and
post-addback controls. The legacy combined PTC parser remains temporarily for
other processed domains; fruit-loop execution state is overwritten only from
typed policy through the adapter. All 236 tests and full preflight pass.

Processed cleaning now has a complete one-way typed adapter covering all four
cleaner modes and correlation grouping. The local build caught and corrected
an `int` versus `Eigen::Index` boundary conversion before Unity. All 236 tests,
the CLI build, and full preflight pass.

The cleaning reader now directly owns core activation and mode-selection
policy before the one-way cleaner adapter runs. Expert mode parameters and
eigen-count padding remain in the compatibility parser for the next slices.
All 236 tests, all eight real config profiles, and full preflight pass.

Direct cleaning parsing now includes standard-PCA eigen-count normalization
and both current and legacy key aliases. Empty and short vectors receive the
same defaulting and padding behavior before the one-way adapter runs. All 236
tests, all eight real profiles, and full preflight pass.

Direct cleaning parsing now covers correlation grouping and null-model scalar
policy. Group-name canonicalization remains deliberately mirrored because it
still depends on cleaner-specific helpers. All 236 tests, all eight real config
profiles, and full preflight pass.

Direct cleaning parsing now covers Marchenko-Pastur and adaptive-selector
numerical policy, including adaptive frequency-band validation. The remaining
cleaning-parser dependency is cleaner-specific grouping-name canonicalization.
All 236 tests, all eight real profiles, and full preflight pass.

Raw input and metadata boundaries now use typed policy for duplicate-tone
frequency separation, RTC diagnostic FIR/source-bandwidth ratios, and whether
FITS/TOD tau metadata is calculated. The atmospheric calibration object remains
processor-owned numerical state. The CLI build, all 232 tests, and full config
preflight pass.

Learning collection and learned-mask/exclusion orchestration now reads typed
second-pass source-protection activation, radius, and score thresholds. This
removes another execution-facing dependency on `PTCProc` policy mirrors while
leaving its numerical implementation unchanged. All 235 tests and preflight
pass.

RTC diagnostic and RTC TOD diagnostic schema construction now receives typed
downsample and impulsive-capture policy explicitly. External raw product-shape
decisions no longer depend on `RTCProc` mirrors. Remaining raw-timestream work
is concentrated in numerical-method adapters internal to `RTCProc`; polarimetry
is tracked as a separate authority domain.

The first processed-timestream authority slice now routes fruit-loop
enablement, effective iteration count, retained-iteration output layout,
initial/previous model-map paths, and learning source-model availability
through typed fruit-loop config. Beammap and disabled-loop normalization is
recorded in typed effective state and copied into `PTCProc` only as an execution
adapter. All 232 tests and the full config preflight pass.

Processed-timestream orchestration now also uses typed fruit-loop policy for
model subtraction/add-back, source-subtracted weight retention, final noise-map
population, and beammap adaptive-gate setup. Processor state remains the home
of runtime model buffers and numerical kernels, but no longer decides whether
these operations are enabled. All 233 tests and the full config preflight pass.
Interpolation override selection and fruit-loop runtime-policy logging now use
the same typed authority; the processor retains only the realized interpolation
mode required by map-to-TOD execution. All 234 tests pass.

TOD, PTC-diagnostic, and FITS-map fruit-loop metadata now serializes typed
effective configuration, including array flux limits and pointing source-center
policy. Pointing warnings use the same authority. Runtime detector fit vectors
remain in `PTCProc`. The CLI build, all 235 tests, and full preflight pass.

Compact PTC-diagnostic `CONFIG.*` metadata now also reads typed cleaning,
weight-penalty, busy-row, and second-pass policy. This establishes a consistent
boundary: typed configuration is serialized as policy, while processor-owned
arrays remain realized diagnostics. All 235 tests and full preflight pass.

TOD NetCDF and map FITS cleaning metadata now uses typed processed-timestream
policy throughout. The only retained cleaner value at this output boundary is
the per-array removed-eigenmode count, which is a realized result rather than
configuration. The CLI build, all 235 tests, and full preflight pass.

Weighting metadata now uses typed raw and processed policy for scheme,
cutoffs, hybrid correction, and validation settings. The PTC diagnostic
sampling-window duration remains an explicit realized processor input pending
a typed representation. The CLI build, all 235 tests, and preflight pass.

Optional PTC TOD diagnostic block selection now reads typed processed policy.
Second-pass, correlation, busy-row, and adaptive-cleaner schema decisions no
longer depend on processor mirrors. The CLI build, all 235 tests, and full
preflight pass.

Processed effective-policy resolution is now being separated from YAML
parsing. Pure result types preserve requested values while recording cleaner
group canonicalization, weighting source-mask inheritance, validated-weighting
and busy-row dependency decisions, and disabled/beammap fruit-loop iteration
normalization. Cleaner-mode precedence and fruit-loop interpolation defaults,
overrides, and JINC fallback now use the same pattern; source-protection
activation has an explicit realized-state result. Existing mutating calls
remain thin compatibility adapters with unchanged warnings and processor
values. A non-wired `ProcessedTimestreamExecutionPlan` now provides separate
requested, effective, effective-resolution, and realized storage without
claiming complete output provenance. The CLI and test builds, all 243 tests,
all eight config profiles, and the frozen 171-path PTC boundary audit pass.
The boundary audit now also routes all 171 paths to their declared typed
reader, requires each leaf key in that source, and fails preflight on uncovered
paths or stale compatibility aliases. This mechanically satisfies the path-
coverage prerequisite for removing the legacy parser; the provenance and
cross-mode validation prerequisites remain open.
Focused adapter tests now assign and verify every field copied from typed
fruit-loop, cleaning, weighting, validation, correlation-penalty, busy-row,
and second-pass configuration into the processor compatibility targets. The
full C++ suite passes all 244 tests. The concrete `PTCProc` header remains a
contextual include rather than an isolated test dependency; that existing
header-boundary defect belongs to Phase 3 and was not expanded in this phase.
The non-wired execution plan now has an atomic repeated-run reset operation.
Disabled sections retain their requested parameter values while remaining
inactive, and reset clears all prior effective-resolution and realized state.
All 245 C++ tests pass. Current legacy reader objects are not reset piecemeal;
the contract became operational only with the complete Engine wiring described
below.
Pure YAML component serializers now cover the complete requested/effective
processed snapshot surface. The boundary audit enforces serialization of all
171 frozen legacy paths as well as typed-reader coverage. There is deliberately
no final provenance schema version, output filename, or writer yet; effective-
resolution and realized-state component serialization now also use explicit
availability records. Beammap `redu14` (`4b0126e7`) completed cleanly and
exactly reproduces accepted refactor `redu11` across all 5,234 detector maps.
It also passes the versioned OG scientific-equivalence profile with the exact
artifact-local detector-row/UID set and order (not cross-observation UID
persistence), flags, and product sets. The matched beammap gate is
therefore closed. `Engine` now owns and initializes the processed execution
plan, processed runtime accessors select its effective snapshot, and cleaner,
weighting, source-protection, interpolation, iteration-policy, and completed-
iteration decisions populate explicit resolution or realized records. The
legacy parser remains only as the compatibility seed and no provenance file is
published yet. Unity point `redu34` (`86c47fa7`) passes the strict complete-
product gate against accepted `redu33`: its 489-leaf config is exact, all 13
scientific product families are present, and every RTC/PTC timestream and map
record is exact with zero skipped records. The Engine authority change is
accepted; the versioned provenance root and atomic writer are next.
The v1 processed provenance sidecar is now implemented at the CLI success
boundary. It writes the authoritative plan only after completed iterations,
uses the shared atomic YAML writer, and fails the reduction on uninitialized
state or filesystem failure. Local CLI/test builds, all 252 tests, all eight
config profiles, and the 171/171 boundary audit pass. Unity output validation
of the new required sidecar passes at `81020d46` point `redu35`. The sidecar
contains all five effective-resolution and all three realized-state records;
its schema and hash are recorded in the validation ledger. Against accepted
`redu34`, the merged 489-leaf config and all 13 scientific product families,
including complete RTC/PTC timestreams, are exact with zero skipped records.
Point, beammap, and science processed provenance are accepted. The documented
compatibility-parser removal gate is closed.
Parser-removal preparation now includes a complete default-snapshot parity
test using a real value-initialized `PTCProc`. Typed defaults and the legacy
compatibility snapshot are identical across every serialized processed field.
Together with 171/171 reader coverage and exhaustive one-way adapter tests,
this closes the deterministic omitted-default prerequisite without changing
production parsing. All 253 C++ tests pass.
The six PTC-to-typed mirror calls are now consolidated behind
`seed_processed_timestream_config_from_legacy(...)`. Production still performs
the same compatibility seeding, typed reads, resolution, and one-way adapter
steps, but the legacy parser exit is now one named boundary. Local CLI/test
builds, all 253 C++ tests, config preflight, and provenance-audit tests pass.
Unity beammap `redu15` at `50235fd6` closes the beammap processed-provenance
gate. Its 529-leaf config is exact against accepted `redu14`; all 12 comparable
FITS, NetCDF, and ECSV products are exact with no skipped records; the required
sidecar passes semantic audit; and wall time improved from 3576.607 to 3458.917
seconds. The final matched science pair is OG `ffc6b907` `redu27` and refactor
`50235fd6` `redu24`; the intermediate `reduNN` directories are retained
fruit-loop iterations, not independent runs. Their 502-leaf configs differ only
in input/output path strings. Science-equivalence profile v2 preserves the
`1e-8` raw-map bound and separately enforces the owner-approved 1.5% filtered-
map bound. All 63 raw layers remain within `2.33e-11`; the 21 Wiener-filtered
layers peak at 0.986%; product sets and integer diagnostics are exact; all
other numerical bounds pass. Refactor wall time is 2686.252 seconds versus
2754.146 seconds for OG. The science processed-provenance gate is accepted and
recorded in the validation ledger.
The processed authority migration is now operationally complete in production:
`Engine::get_ptc_config` starts from typed defaults, reads all 171 paths through
typed readers, resolves the effective plan, and populates `PTCProc` only through
one-way execution adapters. The legacy parser call, compatibility seed, and all
processed PTC-to-typed mirrors are removed. The retired-boundary audit rejects
their reintroduction while preserving 171/171 reader and serializer coverage.
Local CLI/test builds, all 252 C++ tests, all eight config profiles, and 13
focused Python tests pass.
Unity point `redu36` at `c22bc127` closes the production parser-retirement
gate. Its merged config is an exact 489-leaf match to accepted `redu35`; all 13
scientific product families, including every RTC/PTC array, are exact with zero
missing, extra, changed, or skipped records. Processed and runtime provenance
are byte-identical; timestream-output provenance differs only in the expected
`redu35`/`redu36` paths. The run completed without serious log issues in 53.277
seconds versus 60.159 seconds for the baseline. This acceptance is recorded in
the validation ledger. The frozen 171-path inventory now lives in the versioned
`processed_timestream_legacy_paths.json` manifest. Boundary-audit schema v5
validates its canonical ordering, declared count, and digest before checking
171/171 typed-reader and serializer coverage. The unreachable
`PTCProc::get_config` declaration and roughly 1,190-line body are deleted.
Local CLI/test builds, all 252 C++ tests, all eight config profiles, and eight
focused boundary-audit tests pass after deletion. The processed-timestream
authority migration and its legacy-parser cleanup are complete.
Raw-timestream characterization is the next bounded Phase 2 domain. The frozen
RTC boundary contains 169 raw paths plus two adjacent polarimetry paths,
originally 14 direct parser exits, one production parser call, and ten
legacy-to-typed mirror helpers. The authority inventory now labels raw execution as legacy-authoritative
instead of incorrectly claiming a typed-to-legacy adapter. The finite transition
contract is `doc/raw_timestream_config_transition.md`. No RTC execution behavior
has changed. The non-wired preparation checkpoint now has 169/169 direct typed-
reader and request-serializer coverage. A 40-record external RTC access census
classifies 22 executor operations, six observation-state accesses, seven
output/realized-state accesses, one raw policy read, and four separate-domain
polarimetry accesses, with zero unreviewed records. An unwired execution plan
separates requested, context-free effective, per-observation, and realized
state and resets observation state between runs. All 260 C++ tests, 21 focused
config-tool tests, and all eight config profiles pass. Production remains
legacy-authoritative. The complete unwired typed-to-RTC adapter now covers all
169 raw paths, with a real-`RTCProc` request round trip, disabled-sentinel
checks, and a separate observation-state overlay for sample rate, downsampling,
edge context, source protection, and extinction. The frozen audit enforces
169/169 adapter coverage. All 264 C++ tests, 22 focused config-tool tests, and
all eight config profiles pass. Pure observation resolution now covers native
and effective sample rate, derived downsample factor and anti-alias checks,
filter edge guard/context contributions, source-protection activation, and
extinction-model selection. Filter transient estimates and extinction-model
selection are shared by the typed resolver and legacy processors rather than
duplicated. Focused tests prove edge-guard parity for sum/max policies and
extinction parity across representative tau values. All 271 C++ tests and full
preflight pass. Constructing the typed plan as a non-authoritative production
shadow is the next gate before the authority flip. That context-free shadow is
now active: the Engine directly reads an isolated typed request, constructs the
raw execution plan, adapts into a temporary RTC policy object, and requires its
deterministic 169-path snapshot to equal the legacy parser/mirror snapshot.
Legacy `rtcproc` still drives execution. The frozen audit requires one typed
read before the parser and one comparison after all ten mirrors. The generated
default config, disabled expert semantics, and injected divergence behavior are
covered by focused tests. The per-observation shadow is now active at the
existing lifecycle boundaries: input preparation records and compares native
and effective sample rate, downsample factor, edge guard/context, and raw source
protection; observation setup records and compares extinction activation and
model. Legacy `rtcproc` remains the execution authority. A second observation
resets the first observation's state and realized counters. Frequency-derived
downsampling exposes a pre-existing ordering gap because legacy configures its
edge guard before deriving the factor; that single comparison is explicitly
marked deferred rather than changing numerical behavior. All other divergence
fails with field-level diagnostics. The external RTC census is frozen at 44
classified records with zero review-required entries. Local CLI/test builds,
all 277 C++ tests, 23 focused config-tool tests, all eight profiles, and full
preflight pass. Unity validation of this shadow checkpoint is pending; no raw
authority flip or parser/mirror retirement is permitted before that gate.
The versioned `citlali-raw-timestream-provenance-v1` schema was prepared but not
yet wired at this checkpoint. It serializes the complete requested/effective
config, context-free resolutions, explicit observation-field availability and
edge-guard deferral, an execution-completed marker, and realized counters. Its
atomic writer rejects uninitialized plans and propagates publication failures.
All 281 C++ tests and full preflight pass. Production publication remained
deferred so required-output placement and lifecycle completion could be reviewed
with the Unity shadow checkpoint rather than introduced without mode evidence.
The remaining 14 direct exits in `RTCProc::get_config` are removed. Legacy
cross-field checks now append exact invalid-key paths to the existing config
diagnostics and continue safely through malformed notch vector shapes; the CLI
validation boundary remains responsible for rejecting the reduction. Valid
configuration behavior is unchanged. The frozen raw boundary now requires zero
direct parser exits. Local builds, all 282 C++ tests, and full preflight pass.
Unity point `redu37` accepts the complete raw-shadow checkpoint at `cd8da24f`.
The run used the same 489-leaf merged config hash as accepted `redu36`, completed
all 12 PTC chunks with zero logged issues, and retained the exact 36-file/14
stable-product inventory. Strict comparison including complete RTC/PTC
timestreams found 13 common product families, zero missing or extra products,
zero changed records, and zero skipped records. Runtime and processed
provenance are byte-identical; output provenance differs only in expected
`redu36`/`redu37` paths. Logged runtime was 51.723 seconds versus 53.277 seconds
for `redu36`. This closes the Unity point gate for observation shadowing,
prepared raw provenance, propagated parser diagnostics, and yaml-cpp 0.7
compatibility. Beammap/science evidence remains required before raw authority
flip and parser/mirror retirement.
The accepted point shadow gate now permits required production raw provenance.
Each successfully completed observation atomically publishes
`raw_timestream_provenance.yaml` in its observation directory after required TOD
writers and observation products have completed. The observation lifecycle owns
the completed-scan count and expected required TOD-write count; flagged-sample
and dynamic-notch counts remain explicitly unavailable rather than being
guessed from mutable RTC state. Publication failure propagates and fails the
reduction, and the writer rejects observation, completion, or realized-count
state that is incomplete. Repeated-observation tests prove state reset and
independent sidecars, while a filesystem-failure test proves required-output
propagation. The run-audit tooling can require and semantically validate every
observation's sidecar, including science reductions. It pairs setup-time output
provenance with completion-time raw provenance, rejects missing observation
sidecars, cross-checks scan counts, and validates resolved sample-rate state.
Local CLI/test builds, all 287 C++ tests, 11 provenance-audit tests, and full
config preflight pass. Unity point `redu38` accepts the required raw provenance
at `6bbc12ce`. It has the identical merged config and stable 14-product inventory
as accepted `redu37`, zero serious log issues, and a valid observation sidecar
recording 12 completed scans and 48 required writes. Strict comparison opened
all RTC/PTC arrays across 13 common product families and found zero missing,
extra, changed, or skipped records. Logged runtime was 51.459 seconds versus
51.723 seconds for `redu37`. The point publication gate is closed and recorded
in the validation ledger. Beammap and science acceptance remain pending; raw
execution therefore remains legacy-authoritative.
A science cross-mode attempt at `5d403887` stopped before observation numerical
processing because the shadow compared typed physical downsample factor 1 with
legacy RTC's disabled value 0. Legacy initializes and reads that factor only
when downsampling is enabled, so inspecting it while disabled is outside the
legacy contract and can read inactive state. Observation parity now always
compares enablement and compares factor only when enabled; typed observation
state still records the physical identity factor 1 and unchanged sample rate.
A focused science-style test preserves enabled-factor divergence detection and
accepts the disabled legacy sentinel. Local CLI/test builds, all 288 C++ tests,
and full config preflight pass. The science and Beammap gates must be rerun.
The repaired `2d6f80a3` candidate closes both cross-mode publication gates.
Beammap `redu17` has one complete raw sidecar with 198 scans and 198 required
writes; all 12 complete product families are exact against accepted `redu15`,
with zero skipped records and runtime 3397.522 versus 3458.917 seconds. Science
final iteration `redu29` has two complete raw sidecars, each with 124 scans and
248 required writes; all 27 complete product families pass the strict gate
against accepted `redu24` with zero changed or skipped records. Its largest
absolute difference is `4.452e-10`, within established tolerance, and runtime
is 697.572 versus 705.784 seconds. Both runs have zero serious log issues and
log each published sidecar path. The validation ledger records both accepted
checkpoints. Point, Beammap, and science prerequisites are now satisfied for
the bounded raw execution-authority cutover; OOF reuses the accepted pointing
execution gate, and polarimetry remains outside this authority claim.
The bounded raw execution-authority cutover is now implemented locally. Direct
typed parsing initializes requested/effective plan state and the one-way
production `RTCProc` adapter. The legacy parser and ten mirrors remain only as
a temporary read-only oracle whose deterministic snapshot must match the
production RTC before execution. Focused tests prove stale processor state is
overwritten, disabled requested values remain intact, and divergence fails.
The CLI build, all 291 C++ tests, all eight real config profiles, the complete
169-path boundary audit, and the frozen 44-record execution-read census pass.
Unity point, Beammap, and science cutover validation is the next gate; parser
and mirror retirement is prohibited until it passes.
The first Unity point cutover attempt at `475bf8e22` reached map output but
failed because the production `RTCProc` no longer received the adjacent legacy
polarimetry initialization. For an unpolarized run, that parser side effect
creates the mandatory Stokes-I entry; without it, `stokes_params` was empty and
map indexing read invalid state. A narrow legacy-polarimetry runtime adapter now
copies only enablement, grouping, and Stokes labels from the temporary parser
object. Polarimetry remains outside the raw authority claim. A focused
regression test and the boundary audit require this transfer. The repaired
candidate builds locally, all 292 C++ tests and all eight profiles pass, and
full preflight has zero drift. Unity point cutover validation must be rerun.
The repaired point run `redu40` completes with zero serious issues, all required
provenance valid, and exact scientific products and complete timestream arrays
against accepted `redu38`. The strict gate nevertheless rejects two metadata
records: disabled `CONFIG.TODIIRHP.FREQ_HZ` changed from the established
processor-effective sentinel `0.0` to the preserved inactive request `0.1` in
the RTC and PTC NetCDF products. Raw provenance correctly retains the request
and explicit disabled resolution, so the fix is a pure FITS/NetCDF metadata
projection rather than a plan mutation or processor readback. Disabled IIR
metadata now resolves to frequency `0.0`, order `1`, and zero-phase `false`;
enabled values pass through. All 293 C++ tests and full preflight pass locally.
One final point rerun is required before starting the expensive Beammap and
science cutover gates.
The raw execution-authority cutover validation gate is closed. Point `redu42`
at `880869b3` passes the complete strict comparison against accepted `redu38`:
13 common product families, zero changed or skipped records, valid byte-stable
raw/processed/runtime provenance, zero serious issues, and runtime 54.412 versus
51.459 seconds. Beammap `redu18` at `398d5127` has exact numerical products and
all 5,234 detector results against `redu17`, zero skipped records, valid
byte-stable provenance, and zero serious issues. Its six accepted rtcdiag
metadata changes expose configured values beneath a disabled local-residual
section instead of legacy processor defaults. Science final iteration `redu33`
at `398d5127` passes against `redu29` with 27 common products, zero changed or
skipped records, maximum absolute difference `3.746e-10`, byte-stable
provenance, zero serious issues, and runtime 704.234 versus 697.572 seconds.
The validation ledger records all three accepted gates. OOF reuses the point
execution gate; polarimetry remains separate. The temporary 169-path raw parser
and ten oracle mirrors may now be retired as the next bounded change while
retaining the narrow adjacent polarimetry compatibility boundary.

The authorized raw-parser retirement is complete locally. The declaration and
roughly 1,080-line `RTCProc::get_config` implementation, all ten raw reverse
mirrors, and the context-free parity oracle are removed. The versioned
`raw_timestream_legacy_paths.json` manifest preserves the canonical 171-path
historical surface and digest. The boundary audit now rejects reintroduction of
the parser, a raw mirror, or the parity comparison while continuing to enforce
169/169 direct-reader, serializer, and typed-to-RTC adapter coverage. The two
adjacent polarimetry keys use a dedicated compatibility reader and one-way
runtime adapter; they do not repopulate raw typed state. A forward TOD output-
context helper formerly hidden in the mirror umbrella now has its own named
header. Fresh local CLI, primary-test, and safety-test builds pass all 285 C++
tests; 12 focused raw-boundary audit tests, the unchanged 44-record execution
census, all config profiles, full preflight, and the validation ledger pass.
Unity point `redu43` at `11afd6f6` closes the retirement gate against accepted
`redu42`. The merged 489-leaf config is exact, all 13 product families and
complete RTC/PTC arrays are exact with zero changed or skipped records, all
required provenance is valid, and raw, processed, and runtime sidecars are
byte-identical. Output provenance differs only in the expected reduction-number
file paths. The run has zero serious issues and completed in 54.182 seconds
versus 54.412 seconds. The validation ledger records the acceptance. The raw-
timestream authority migration, including legacy parser/oracle cleanup, is now
complete; polarimetry remains a separate compatibility domain.

The mapmaking authority migration has passed its first Unity mode gates. All
22 frozen `mapmaking.*` leaves now enter typed request state through
one boundary. `MapBuffer`, JINC, maximum-likelihood, observation-map, and
coadd-map configuration no longer parse YAML. One-way adapters construct the
legacy numerical mapmakers and WCS buffers from typed state. The immutable
execution plan preserves the requested grouping while exposing the resolved
effective grouping to downstream accessors; the transitional root request is
no longer mutated by map-count setup. Successful reductions must atomically
publish versioned `mapmaking_provenance.yaml`, and write failures propagate.
The effective plan also records the uncalibrated TOD-type unit substitution
without changing the requested `cunit`. Version-2 provenance now records one
identified observation per input in the final fruit-loop iteration, each
observation's map count, effective pixel size, required logical map-product
count, optional coadd cardinality, and completion state. Lifecycle counters
reset between fruit-loop iterations and advance only after required output
stages return successfully; CLI completion rejects incomplete or inconsistent
counts. The audit accepts historical version-1 sidecars but applies strict
cardinality semantics to version 2. The boundary preflight freezes the
22-path digest, enforces 22/22 reader
coverage, rejects retired parser symbols, and checks the production authority
sequence and provenance writer. Local CLI/test/safety builds, all 305 C++
tests, all eight config profiles, and the full preflight pass. A strict point
run is required first to validate the lifecycle wiring and new sidecar;
Beammap and science runs then validate their mode-specific output cardinality.
This Unity validation is the last mapmaking provenance sub-gate. Unity point
`redu44`, final science
iteration `redu03`, and Beammap `redu00` all embed `5c8f5eb4`; their merged
configs are exact against accepted `redu43`, `redu33`, and `redu18`
respectively. All three runs have zero serious log issues and valid mapmaking,
raw, processed, output, and runtime provenance. Point has 13 exact complete
product families including RTC/PTC TOD. Science has all 27 products with zero
skips and passes the scientific-equivalence profile; its largest map
RMS-relative difference is `5.87e-14`. Beammap has exact non-map products,
exact identity and flags for all 5,234 detectors, and zero RMS difference in
every accepted good/bad signal, weight, and kernel map. Point, science, and
Beammap runtimes are 55.341, 699.904, and 3483.362 seconds, respectively,
versus 54.182, 704.234, and 3580.078 seconds for their baselines.

Version-2 cardinality validation is accepted at `e8e42945`. Point
`redu45` is exact against `redu44`: its 489-leaf merged config is unchanged,
all 13 product families including complete RTC/PTC arrays compare exactly, the
strict audit reports zero issues, and runtime is 56.176 seconds versus 55.341
seconds. Final science iteration `redu07` is accepted against `redu03`: its
502-leaf merged config is unchanged, all 27 products are present with no
skips, the dedicated science-equivalence profile reports a maximum map RMS-
relative difference of `6.23e-14`, and runtime is 709.597 seconds versus
699.904 seconds. Both version-2 sidecars report complete, internally
consistent observation/coadd cardinality. Beammap `redu01` is exact against
`redu00`: its 529-leaf merged config is unchanged, all non-map ECSV/NetCDF
products compare exactly, the artifact-local detector-row/UID set, order, and
all 5,234 flags are exact (without claiming cross-observation UID persistence),
and every accepted good/bad signal, weight, and kernel map has zero RMS
difference. Its strict audit reports zero issues, 198 completed PTC chunks,
and one completed 5,234-map observation with no coadd; runtime is 3449.262
seconds versus 3483.362 seconds. The validation ledger records all three
accepted runs. The mapmaking authority and provenance domain is complete.

The bounded coadd authority domain is implemented locally without changing
coaddition numerics. Its frozen one-path reader owns `coadd.enabled` and
preserves the requested value. `CoaddExecutionPlan` resolves effective
activation from the mapmaking plan without mutating that request. Successful
CLI reductions require atomic `coadd_provenance.yaml` using schema
`citlali-coadd-provenance-v1`; its realized map and required-write cardinality
is a one-way snapshot of the already validated mapmaking coadd lifecycle, and
the reduction audit rejects disagreement between the two sidecars. The legacy
coadd reader and reverse mutation helper are removed. Local CLI/test builds,
all 314 C++ tests, all 38 focused config tests, 24 reduction-audit tests, all
eight config profiles and full preflight pass. Unity point `redu46` at
`c2e053b3` closes the disabled-coadd gate against accepted `redu45`: all 489
config leaves and all 13 complete scientific product families, including RTC
and PTC timestream arrays, are exact with zero skipped records or serious log
issues. The new coadd sidecar records requested/effective disabled activation,
no execution or cardinality, and agrees with the unchanged mapmaking sidecar.
All prior provenance is byte-identical except the expected reduction-number
TOD paths. Runtime is 53.804 seconds versus 56.176 seconds. Final science
iteration `redu11` at `c2e053b3` closes the enabled-coadd gate against accepted
`redu07`: all 502 config leaves match, all 27 products are present with zero
skipped records or serious log issues, and the science-equivalence profile
accepts a maximum map RMS-relative difference of `7.65e-14`. Coadd provenance
records requested/effective enabled, successful execution, three maps, six
required logical writes, and completed outputs; every value agrees with
mapmaking provenance. Runtime is 719.154 seconds versus 709.597 seconds. The
33-record validation ledger passes. The coadd authority and provenance domain
is complete.

The bounded `noise-products` implementation checkpoint is complete.
The six frozen `noise_maps.*` inputs now have one direct typed reader, a
requested/effective/realized `NoiseExecutionPlan`, and a one-way adapter into
the mature observation/coadd map buffers. The existing deterministic Boost
MT19937 identity is now explicit and versioned as fixed internal seed `5489`;
no user-facing seed knob was added. Required atomic
`noise_products_provenance.yaml` records activation/count resolution, final-
iteration observation/coadd realization cardinality, empirical-product count,
realization-image count, and completion. The reduction auditor validates those
semantics and cross-checks scientific-map cardinality against mapmaking v2
provenance. The legacy noise readers and reverse request mutations are retired.
The CLI/test build, all 328 CTest cases, all eight config profiles, the frozen
six-path audit, 48 config-boundary tests, and full preflight pass. No noise-
generation or product algorithm changed.

Unity point `redu47` at `1faec7cc` closes the disabled-noise path against
accepted `redu46`: all 489 config leaves and all 13 complete product families
are exact, with no skipped records or serious log issues. Point `redu49`
closes the bounded full-output fixture with ten realizations per scientific
map, three empirical-product maps, and 30 realization-image writes. Its
realization, empirical-variance, and empirical-weight outputs agree with the
matching OG fixture at maximum RMS-relative differences of `7.65e-14`,
`8.84e-14`, and `6.42e-14`, respectively. The final science iteration
`redu15` closes the generation-only coadd path: six observation maps produce
60 realizations and three coadd maps produce 30, for exactly 90 total with no
optional empirical products or realization files. Its 502-leaf config is
exact against accepted `redu11`; all 27 scientific products are present with
no skips, and the science-equivalence profile accepts a maximum map RMS-
relative difference of `6.93e-14`. Against the matching OG science run, the
profile accepts the previously approved filtered-map differences with maximum
map RMS-relative difference `0.00986`. All three candidate runs have valid
version-1 noise provenance and zero serious log issues. The noise-products
authority and provenance domain is complete.

The bounded pointing implementation is locally complete. Its frozen five-key
surface now has a direct typed request reader, a separate effective execution
plan, and a one-way adapter for the three mature PTC source-center fields.
Effective fit activation preserves the request and depends only on availability
of normalized observation maps from mapmaking. Optional filtering and coaddition
occur downstream and do not disable raw pointing fits. Required atomic
`pointing_provenance.yaml` records the request, resolution decisions,
per-observation map/fit cardinality, and realized completion. The reduction
auditor validates those semantics and cross-checks observation identity and
map counts against mapmaking v2 provenance. The CLI/test builds, all 336 CTest
cases, the frozen boundary audit, all eight compact profiles, and full config
preflight pass. Gaussian fitting, Ceres use, source finding, and map numerics
are unchanged. Unity point validation remains the sole exit gate before this
domain is complete.

The first Unity candidate, point `redu50` at `98d2a5d2`, correctly exposed an
effective-policy error. Its 489-leaf config, maps, timestreams, diagnostics, and
all non-fit products are exact against disabled-noise `redu47`, and it has zero
serious log issues. However, the new plan incorrectly treated disabled map
filtering as making pointing fits unavailable. The resulting three-row pointing
table zeroed all 11 fitted columns instead of preserving the accepted fits. The
gate is failed. Pointing fit availability now follows mapmaking alone; the
semantic auditor rejects the invalid `redu50` sidecar, and focused tests cover
both filter-independent fitting and mapmaking-disabled fitting. Local builds,
all 336 CTests, 43 baseline-tool tests, 54 config tests, all eight profiles, and
full preflight pass. A corrected Unity point run remains required.

Corrected Unity point `redu51` at `a9d17fa1` closes the pointing gate. Its
489-leaf merged config is exact against accepted disabled-noise `redu47`; all
13 scientific product families, including every RTC/PTC timestream record and
all pointing-fit columns, are exact with zero changed or skipped records. The
candidate has zero serious log issues and valid pointing provenance recording
one observation, three scientific maps, three fit attempts, and three valid
fits. Runtime is 59.971 seconds versus 58.627 seconds. The validation ledger
records the accepted checkpoint. The pointing authority and provenance domain
is complete; post-processing is now the active bounded domain.

Post-processing characterization freezes 35 supported leaves: 24 under
`post_processing.*` and 11 under the historical top-level `wiener_filter.*`
prefix. The latter controls filter template construction and convergence and
therefore belongs to the same authority domain. The starting boundary is
intentionally mixed: the legacy Wiener parser still reads 21 leaves and
reverse-mirrors most of them into typed state, while direct typed readers cover
13 other leaves. The initial typed-request gaps,
`post_processing.source_fitting.model` and
`wiener_filter.kernel_template_tail_mode`, now have closed-enum representation
in a complete 35-leaf direct request reader. That reader now runs during
`Engine` config loading as a fail-fast, read-only shadow. Activation and
histogram always compare; detail fields compare only when the legacy path
loads them, so disabled requested values are preserved without false mismatch
reports. The legacy parser and reverse mirrors still drive execution. Focused
shadow tests cover inactive science policy, pointing fit values, active filter
values, and mismatch diagnostics. The CLI/test builds, all 342 CTests, 60
config tests, all eight compatibility profiles, and full preflight pass. See
`doc/POST_PROCESSING_CONFIG_AUTHORITY.md`.

Unity point `redu52` at `d9db1183`, the first enabled-filtering overlay,
reached both the raw and filtered
pointing-fit stages, then failed during lifecycle recording with `pointing fit
results already recorded`. This exposed a provenance-model defect rather than
a fitting or mapmaking failure: version 1 represented only one fit event per
observation even though filtered pointing output deliberately fits the maps a
second time. The execution plan now names the raw and filtered fit stages,
enforces exactly one result per expected stage, and records their cardinalities
separately in `citlali-pointing-provenance-v2`. The reduction auditor accepts
both historical v1 and current v2 sidecars and validates stage expectations
against filtering/coadd policy. Numerical fitting and product-writing order are
unchanged. Local `citlali_cli`/test builds, all 344 CTests, 45 provenance-tool
tests, 60 config tests, all eight compact profiles, and full preflight pass. The
same enabled-filtering point overlay must pass on Unity before post-processing
authority migration proceeds.

Unity point `redu53` at `c75f079b` closes that repair and enabled-filtering
gate. It completes in 59.772 seconds with zero serious log issues. Its v2
pointing sidecar records one observation, three raw and three filtered fit
attempts, all valid, and completed output. All 13 products shared with accepted
unfiltered refactor `redu51` are exact, proving the overlay and lifecycle repair
did not alter the raw path. Against matching OG point `redu09`, all eight
filtered products are present with no skipped or changed records under the
standard numerical gate; the three-row pointing-fit table and 195-row source
table are exact. Maximum filtered signal absolute difference is `2.97e-11`.
The 490-leaf merged configs differ only in their two expected output paths.
The validation ledger records the accepted checkpoint. Post-processing may now
advance from request shadowing to a separate effective execution plan.

The first post-processing authority checkpoint is complete locally. A
`PostProcessingExecutionPlan` now owns the immutable 35-leaf request, a
separate effective snapshot, explicit resolution reasons, and reset realized
state. Effective map filtering and source finding are suppressed only when
mapmaking is unavailable; pointing and Beammap source fitting remains required
whenever mapmaking is available, independent of optional filtering. The plan
is constructed once during config loading and the legacy state is still
compared against its request. Production filtering, finding, fitting, and
output consumers have not been switched yet, so this checkpoint changes no
numerical or output behavior. Focused plan and frozen-boundary tests, all 347
CTest cases, all eight compatibility profiles, and full config preflight pass.
The next bounded cutover at that checkpoint was the one-way typed map-filter
adapter, followed by source finding and source fitting; accepted `redu53` is
the validation baseline after a consumer cutover, not for plan construction
alone.

The map-filter consumer cutover is complete and accepted. The duplicate serial and
OpenMP Wiener YAML parsers and the reverse Wiener-to-typed mirror are removed.
A single one-way adapter copies the effective typed filter snapshot into the
mature numerical target while preserving conditional Gaussian/Airy FWHM
loading and arcsecond-to-radian conversion. Filter activation, runtime noise/
kernel dependency checks, required filtered-output policy, and map-diagnostic
edge-guard metadata now consume effective typed policy. The Wiener algorithms,
map arrays, and output ordering are unchanged. The frozen audit rejects parser,
reverse-mirror, output-policy, or adapter drift. Local CLI/test builds, all 347
CTest cases, 60 config tests, all eight compatibility profiles, and full
preflight pass. Unity point `redu54` at `a89e0ee5` reruns the unchanged
enabled-filtering overlay with zero serious log issues, all required provenance
valid, and the same 21-product inventory as `redu53`. Its 490-leaf merged
low-level config is byte-identical to `redu53`; all 2,041 compared records pass
the established tolerance with no skips, and all 639 non-PTC records compared
against matching OG `redu09` pass as well. The 16 non-bitwise records are
confined to three filtered a1400 products, have no finite-mask mismatch, and
have maximum absolute difference `8.73e-11`.

The source-finding consumer cutover is complete locally. Its duplicate YAML
parser and observation-to-coadd reverse mirror are removed. One adapter writes
`source_sigma`, the arcsecond-to-radian source window, and finder mode directly
from the effective typed plan to the observation map buffer and, when enabled,
the coadd map buffer. Source-finding execution and output activation now use
the same effective authority. The legacy shadow retains activation parity but
no longer compares details that legacy state does not own. Detection, fitting,
map arrays, source tables, and output order are unchanged. Both local targets
build, all 349 CTests and 61 config-boundary tests pass, all eight compatibility
profiles pass, and full preflight is clean. Unity point `redu55` at `aa593a2b`
closes this gate with zero serious log issues, all required provenance valid,
and bit-for-bit identity across all 2,041 records in the 21 common products
against `redu54`, including full RTC/PTC timestreams, 195 source rows, and both
pointing tables. The 490-leaf config is byte-identical to `redu54`; all 639
non-PTC records also pass against matching OG `redu09`. Source fitting is now
the active bounded consumer cutover.

The source-fitting consumer cutover is complete and accepted. The mixed
YAML-to-`mapFitter` parser is removed. A standalone
one-way adapter now projects the effective typed fitting request into the
mature fitter target, preserving arcsecond-to-pixel conversion, fit-angle
policy, two-element amplitude/FWHM vectors, and the historical rule that a
nonpositive limit factor retains the fitter's established default. The
Gaussian fitting implementation and its numerical inputs are otherwise
unchanged. Source-fitting details are no longer copied into or compared
against legacy config state; the temporary legacy shadow now covers only the
remaining activation and histogram values it actually owns. Both local
targets build, all 350 CTests and 62 config-boundary tests pass, all eight
compatibility profiles pass, and full preflight is clean. Unity point `redu56`
at `9f8ad50e` closes the gate with zero serious log issues, all required
provenance valid, the same 50-file inventory, byte-identical 490-leaf merged
config, and bit-for-bit identity across all 2,041 records in the 21 common
products against `redu55`, including the 195-row source table and complete
RTC/PTC timestreams. Realized post-processing state and required provenance are
now the active bounded work.

The realized post-processing implementation is complete and accepted for the
point workflow. Per-iteration state records observation and coadd filter
contexts and map counts; source-finding contexts, detected candidates, catalog
fit attempts/valid fits, and successfully written source-table rows; raw and
filtered pointing fit contexts; and Beammap fit contexts. These fitter families
remain separate by project-owner decision rather than being collapsed into one
ambiguous total. Completion rejects missing or inconsistent cardinality and is
cross-checked against completed mapmaking. Source finding without map filtering
is now a fail-fast configuration error because the supported execution path
operates only on filtered maps.

The CLI publishes required atomic `post_processing_provenance.yaml` using
`citlali-post-processing-provenance-v1` only after successful pipeline output
and realized-state completion; write or lifecycle failures fail the reduction.
The reduction auditor validates internal cardinality and activation semantics,
cross-checks filter map counts with mapmaking v2, and cross-checks raw/filtered
pointing fit totals with pointing v2. The frozen source-boundary audit requires
the lifecycle hooks, schema, atomic writer, and single CLI completion/write
calls. Local `citlali_cli` and `citlali_test` builds pass, all 357 CTests pass,
43 reduction-auditor tests pass, all eight compact profiles pass, and full
config preflight is clean. No filter, source-detection, Gaussian-fit, or map
numerical algorithm was changed.

Unity point `redu57` at `f8a4a596` closes the point gate. It has zero serious
log issues, a valid required sidecar with one observation filter/source/table
context, 195 source rows, and separate three-map raw/filtered pointing fit
contexts. Its 490-leaf merged config is byte-identical to `redu56`, and all
2,041 records in the 21 common products, including full RTC/PTC timestreams,
are exact. Science must still exercise coadd-only filtering/source routing and
Beammap must exercise iterative detector-fit cardinality. Those expensive mode
gates are intentionally batched until after the remaining activation-only
legacy shadow is retired locally; the domain is not complete until both pass.

The activation-only compatibility shadow is now retired locally. The complete
typed post-processing request is loaded once before mapmaking setup, owns the
histogram setting that map buffers consume through the existing one-way
adapter, and initializes the effective execution plan without a second YAML
activation pass. Disabling mapmaking no longer mutates requested filtering,
finding, or fitting policy; effective suppression remains the execution plan's
responsibility. The established no-map Beammap single-iteration optimization
is preserved separately. Both local targets build, all 355 CTests and 63
config-boundary tests pass, all eight compact profiles pass, and full preflight
is clean. This cleanup still requires a point run after Unity compilation; it
is not covered by the preceding `redu57` acceptance. Unity point `redu58` now
closes that gate with the same config and post-processing provenance hashes,
zero serious log issues, and exact identity across all 2,041 records in the 21
common products, including full RTC/PTC timestreams.

The next Beammap authority domain is characterized without changing runtime
behavior. A versioned manifest freezes all 74 `beammap.*` leaves; there are no
known typed-model gaps, and config literals remain confined to the declared
loading and validation boundary. One typed-to-legacy adapter copies only the
fit support radius into the mature `map_fitter`. Dedicated requested/effective/
realized Beammap provenance is explicitly missing. The six-test static audit
is part of the full preflight and will reject surface, reader-boundary,
authority, or adapter drift.

The final post-processing mode gates are accepted. Science final iteration
`redu19` at `342a021c` has zero serious log records and valid required
provenance. Its realized record contains no observation filter contexts and
exactly one coadd filter context with three filtered maps. Against accepted
science `redu15`, the low-level config is byte-identical and the strict full-
depth comparison finds 27 common products, no missing or extra products, no
skipped records, and no changed records outside the standard tolerance.

Beammap `redu02` at the same commit has zero serious log records and valid
required provenance. Its realized record contains exactly three detector-fit
contexts with 15,407 attempts and 15,407 valid fits. Against accepted Beammap
`redu01`, the low-level config is byte-identical and the strict full-depth
comparison, including complete detector TOD and split FITS maps, finds 12
common products with no missing, extra, skipped, or changed records. The
profiling sidecar differs only in elapsed timing and is excluded from the
scientific gate. Post-processing authority and provenance are complete.

Project-owner decision (2026-07-10): every output explicitly enabled in the
configuration is required. RTC TOD, PTC TOD, `rtcdiag`, and `ptcdiag` write
failures must fail the reduction. There are no best-effort enabled products.

Immediate work order:

1. Begin the bounded Beammap effective-plan and provenance migration using the
   accepted sequence in the Beammap authority review.
2. Ask only the owner questions needed by the first Beammap implementation
   cut; do not silently change phase, prior, split, reference, or source-flux
   behavior.
3. Preserve Gaussian fitting, prior matching, detector flagging, RTC/PTC,
   mapmaking, and all other mature numerical algorithms.
4. Keep compact-config rollout, polarimetry expansion, and Phase 3 compiled-
   boundary work paused.

### Parallel Review Synthesis - 2026-07-14

Three read-only reviews were completed and adopted as advisory detail under
this living roadmap:

- [Phase 2 completion census](../handoff/PHASE2_COMPLETION_CENSUS_2026-07-14.md)
- [Beammap authority design review](../handoff/BEAMMAP_AUTHORITY_DESIGN_REVIEW_2026-07-14.md)
- [compact configuration and TolTECA usability review](../handoff/CONFIG_USABILITY_TOLTECA_REVIEW_2026-07-14.md)

They agree with the active sequence and expose no reason to reopen the nine
completed authority domains. Phase 2 remains incomplete: Beammap and the
minimal KIDs external boundary are implementation-ready; polarimetry and atomic
astrometry/photometry still require scientific-policy decisions. Domain-level
completion must not be mistaken for the global Phase 2 exit gate.

After the post-processing gates close, the adopted shortest sequence is:

1. Complete the bounded Beammap effective-plan and provenance migration,
   preserving all mature numerical algorithms.
2. Complete atomic Beammap photometry observation configuration, including
   replacement rather than merging of per-observation calibrator flux. Keep
   source identity in telescope data and leave flux estimation to TolProj.
3. Record the minimal external KIDs schema/config identity and the durable
   ordered configuration-source manifest.
4. Mechanically disposition polarimetry as either supported and validated or
   rejected as an unavailable capability.
5. Run current matched point, OOF, Beammap, and science snapshots on the final
   Phase 2 candidate before beginning Phase 3.

The frozen 74-leaf `beammap.*` manifest is the correct Beammap policy boundary,
not a claim to contain every scientific input used by a Beammap reduction.
`beammap_source.fluxes` remains an adjacent photometry input. The
review identified a concrete stale-state risk there: a later observation can
inherit a per-array source flux omitted from its own input. The Beammap work
must therefore reference an atomically constructed observation photometry value;
it must not absorb that adjacent domain or preserve merge semantics.

For Phase 2, "reviewed overlay fixtures" means retained matched low-level mode
overlays plus durable ordered-source evidence. Compact-config production
deployment and its full hermetic TolTECA numbered-overlay acceptance suite are
explicitly deferred rollout blockers, not Phase 2 exit requirements. Current
`*_standard` compact profiles remain translation prototypes and must not be
presented as approved operational defaults. Normal compact controls must also
be audited in both directions: user-facing low-level paths must be reachable,
and ordinary compact fields must not write expert-only policy.

Open scientific and operational choices listed in the reviews will be asked
only when the next implementation depends on them. They must not be inferred
silently. In particular, Beammap source-flux failure behavior, phase/prior/
split/reference fallbacks, HWPR and polarimetry capability, astrometry frame
and time rules, supported KIDs types, and ownership of ordered TolTECA source
provenance remain owner decisions.

### Phase 1 Progress

- The 12 `NetCDF: Not a valid ID` errors in `redu21`/`redu22` were traced to
  the PTC TOD stream, one error per requested output scan. The schema omitted
  four second-pass rejection/source-protection variables that the append path
  wrote unconditionally. Signal, flags, weights, and earlier diagnostics had
  already been written before each exception, which explains why pairwise
  numeric comparison passed despite incomplete diagnostics.
- The PTC TOD schema now includes all four fields. A focused NetCDF schema test
  creates the file layout and checks their presence. Local `citlali_cli` build
  and `citlali::safety::ptc_tod_schema.includes_all_second_pass_summary_fields`
  pass. Unity reduction validation is pending.
- CTest is now enabled at the project boundary and the focused safety target is
  discoverable from the normal top-level build directory.
- Parsed enum failures now enter the authoritative invalid-key diagnostics
  instead of silently retaining their typed default. Legacy authoritative
  range parsing and typed validation reject NaN and infinity for ordinary
  numeric fields. The four documented line-frequency inheritance fields retain
  their explicit NaN sentinel but reject either infinity. Focused parser and
  finite-value tests pass locally.
- Required RTC TOD, PTC TOD, `rtcdiag`, and `ptcdiag` NetCDF failures now retain
  the failing path in an error diagnostic and propagate out of the reduction.
  Ordered writers cancel as one output domain, so a failure wakes workers
  waiting on the same or another product stream instead of deadlocking. Focused
  serialization, cancellation, and cross-stream cancellation tests pass.
- A real fixed-size NetCDF failure test now writes the first row, injects an
  out-of-range second write, verifies that a waiting third writer is cancelled
  and the partial product is explicit, confirms a nonzero CLI result, then
  recreates and completes the product with a fresh writer domain in the same
  process.
- The owner-thread failure state now lets Pointing, Lali, and Beammap rethrow
  required output failures after GrPPI worker drainage, so the normal CLI error
  boundary can report them without an exception escaping a worker thread.
- Disabled IIR and extinction mirrors now preserve legacy effective provenance:
  IIR uses frequency `0`/order `1`/zero-phase `false`, and extinction uses
  `N/A`. Enabled values are unchanged. Four focused mirror tests pass.
- Reduction audit comparison now treats any error-level log record as blocking;
  `redu22` correctly fails the audit with 12 errors while the clean `redu23` to
  `redu24` comparison passes.
- Reduction product comparison now has an explicit strict mode. It fails on
  product-set differences, skipped items, or changed records. A complete TOD
  comparison of `redu23` and `redu24` passes with zero changes/skips when the
  volatile profile sidecar is explicitly excluded; retaining that sidecar or
  the default large-array cap correctly fails the gate.
- The pre-existing `citlali_test` target was found to have substantial test
  infrastructure and source decay. It has now been decoupled from the obsolete
  Google Benchmark runner, modernized for typed config and explicit alignment
  and output-path ownership, and reactivated with all 201 declared legacy tests
  passing. The seven utility tests that had remained inside a block comment now
  exercise the current Tula APIs with assertions. Together with the 18 focused
  safety tests, CTest discovers and passes 219 tests with none skipped or
  disabled. The local CLI build and complete config preflight continue to pass.
- Enabled timestream products now carry mode- and config-derived expected write
  counts. Pointing, Lali, and Beammap verify RTC TOD, PTC TOD, `rtcdiag`, and
  `ptcdiag` cardinality after worker drainage and before map finalization, so a
  silently omitted required chunk fails even when no individual write throws.
- Main timestream scan generators now own their cursors per pipeline invocation
  instead of sharing function-local static counters. Focused tests prove exact
  enumeration and a clean scan-zero start after an earlier cursor is abandoned.
- `redu25` (`c2ec8ae5`) finished with zero serious log issues and the same
  complete 33-file/14 stable-product inventory as `redu24`. Scientific arrays,
  maps, and tables are exact. The only strict-comparison differences are the
  intended disabled-IIR effective-provenance changes in RTC/PTC metadata.
- Beammap detector-specific TOD now obeys the required-output policy. Config
  preflight rejects enabled output with no slots or non-detector map grouping;
  unavailable scans, PTC samples, or pointing fail at runtime instead of
  silently skipping the declared product.
- Enabled learning diagnostics now fail on open, write, flush, or close errors.
  Required Beammap PTC TOD metadata updates likewise fail when the file or
  `FRUITLOOPS_ITER` variable is unavailable.
- ECSV table output is now published atomically through a temporary file.
  Failure removes the temporary product and propagates instead of silently
  substituting a differently named ASCII table.
- `validation/accepted_runs.json` is the checked-in machine-readable validation
  ledger. Its first record captures the accepted `redu25` point checkpoint,
  including explicit unavailable provenance and the two intended metadata
  differences. A standard-library validator enforces its core consistency
  rules.
- `redu26` validates the full current Phase 1 checkpoint at `9ef7da8a`. It has
  zero serious log records, the same complete 33-file product inventory and
  merged-config hash as `redu25`, and zero changed or skipped records in the
  strict comparison including every TOD array. Total logged runtime was 59.25
  seconds versus 61.51 seconds for `redu25`; this is recorded as run variation,
  not a performance conclusion.
- Phase 2 preparation now has a checked authority inventory covering 13 config
  domains. It enforces the one-way requested-YAML to typed-config to legacy
  adapter contract and records a concrete exit gate for each domain. Seven
  domains remain materially mixed, four are typed-authoritative without an
  adapter, Beammap is typed-authoritative with one fitting adapter, and KIDs is
  an explicit external boundary. This checkpoint changes no runtime behavior;
  operational authority migration remains gated on the remaining Phase 1
  validation decisions.
- Phase 1 science validation at refactor `redu12` (`59c35e60`) completed both
  observations with 248 PTC chunks, zero logged issues, and the expected 25
  stable products. Against same-config refactor `redu10` (`9ef7da8a`), all 24
  compared FITS/NetCDF products have zero changed or skipped records. Against
  deterministic OG science `redu15`, all nine FITS products remain within the
  current tolerance, while 30 RTC/PTC diagnostic records differ under the
  generic pointwise comparator. Scientific-owner review accepted those
  differences on 2026-07-11: all integer diagnostics are exact, map RMS drift
  is at most `2.31e-11`, PTC weight RMS drift is `2.14e-12`, and the largest
  near-zero detector-median difference is `2.85e-5` absolute and `2.42e-4`
  fractional. The versioned `science-scientific-equivalence-v1` gate enforces
  the accepted bounds and the validation ledger records the checkpoint.
- The intervening science `redu11` failed after observation 0 when observation
  1 metadata loading raised an unqualified NetCDF `No such file or directory`.
  Its merged config was identical to the successful runs. Metadata-load
  failures now report observation index, name, and telescope filepath; all 220
  local tests pass. The successful `redu12` shows this was not a persistent
  numerical or lifecycle failure.
- Beammap refactor `redu10` (`f278bd32`) and `redu11` (`9ef7da8a`) use identical
  merged configs and are numerically repeatable: all six large split FITS
  products, both APT tables, RTC/PTC diagnostics, and the complete detector-TOD
  `signal`/`flags` arrays have zero changed records. The matched OG Beammap pair
  is also deterministic. Scientific-owner review accepted the bounded OG to
  refactor differences on 2026-07-11: the artifact-local detector-row/UID set,
  order, and flags are exact (without claiming cross-observation UID
  persistence); the worst good-detector signal and weight RMS-relative
  differences are
  0.625% and 0.308%; sensitivity differs by at most 0.255%; and positional and
  FWHM differences are sub-microarcsecond. The versioned
  `beammap-scientific-equivalence-v1` gate now enforces these limits and the
  validation ledger records the accepted checkpoint. Any future threshold
  breach is numerical creep and requires investigation rather than automatic
  tolerance relaxation.

The first Beammap authority preparation checkpoint is complete locally without
changing production execution. Mechanical boundary checks expand 59 typed
reader roots and 59 serializer roots to exact 74/74 frozen-path coverage. A
pure, production-unwired `BeammapExecutionPlan` preserves requested values and
separately characterizes current phase correction, prior inheritance and
missing-path disablement, split-flag normalization, convergence availability,
and mapmaking-disabled iteration policy. Cold-boundary validation now rejects
non-finite Beammap vector and scalar values and enforces reader-established
vector cardinality. The existing typed request and one-way fitting adapter
remain production authority, and dedicated Beammap provenance remains missing;
this is preparation for a later bounded consumer cutover, not a completed
migration claim.
The local CLI and test targets build, all 363 CTests pass, and full config
preflight passes 74 boundary tests, all eight compatibility profiles, and the
complete authority audit suite. Because the plan and serializer are explicitly
unwired, this checkpoint does not require a Unity reduction.

## Beammap Effective-Plan Boundary Activated

The next bounded checkpoint constructs `BeammapExecutionPlan` in production
from one raw 74-leaf request plus explicit-key presence. Policy correction no
longer mutates values inside the family YAML readers. The immutable request is
preserved while a separate effective snapshot records phase correction, prior
inheritance and missing-path disablement, split-flag normalization, convergence
availability, and mapmaking-disabled iteration behavior.

Existing mature Beammap algorithms temporarily consume a one-way copy of the
effective snapshot through `ReductionConfig::beammap`, preserving their current
inputs without creating reverse synchronization. The existing map-fitter
radius adapter is the first bounded consumer to read effective plan policy
directly. The boundary audit enforces the ordered read/resolve/install/adapt
sequence and rejects reintroduction of the retired reader-side mutation
helpers. Dedicated Beammap realized lifecycle and provenance remain missing,
and the component serializer remains unpublished.

Local verification is clean: `citlali_cli` and `citlali_test` build, all 364
CTest cases pass, and full config preflight passes 74 tests, all eight compact
compatibility profiles, 100% compact-surface coverage, and every authority
audit. This changes production configuration construction, so the eventual
Beammap provenance checkpoint requires a Unity compile and matched Beammap
reduction before the domain can be accepted. The next local work is realized
iteration/output state and required atomic provenance; do not spend a Beammap
run on this intermediate commit alone.

## Beammap Realized Lifecycle And Provenance Prepared

The next local checkpoint adds an explicit Beammap observation and internal-
iteration lifecycle around the established execution without changing its
numerical control flow. Each enabled-mapmaking observation records identity,
detector/map/scan counts, contiguous iteration indices and phases, active map
counts, one or two completed mapmaking passes, the source-aware RTC decision,
fit completion, newly/total converged maps, and maximum-iteration or all-maps-
converged termination. Disabled mapmaking records a successful zero-product
execution instead of manufacturing observations or fit contexts.

Completion requires every internal stage and observation output to finish. It
then cross-checks Beammap observation identity/map counts against the completed
mapmaking plan and requires the post-processing Beammap fit-context count to
equal the exact number of completed internal iterations. Map write counts and
fit attempt/valid aggregates remain owned by their existing plans rather than
being copied into Beammap state.

Successful Beammap reductions now require atomically published
`beammap_provenance.yaml` with schema `citlali-beammap-provenance-v1`. The file
contains the complete requested and effective 74-leaf snapshots, effective-
resolution reasons, observation/iteration lifecycle, and terminal realized
state. Incomplete lifecycle and publication failures propagate to the CLI.
The strengthened boundary audit requires all lifecycle hooks, exact 74/74
reader and config-serializer coverage, and one ordered CLI completion/write
path.

Local verification is clean: both build targets pass, all 372 CTests pass,
and full preflight passes 75 Python tests, all eight compatibility profiles,
100% compact-surface coverage, and every authority audit. The authority
inventory deliberately remains `partial` until a matched Unity Beammap run
accepts this sidecar and scientific products. Observation-resolved prior and
reference decisions, adjacent atomic `beammap_source.fluxes` state, and any
additional Beammap-specific optional-product cardinalities required by the
design review remain bounded follow-up work; this checkpoint does not claim
the Beammap domain complete.

Enabled detector-specific Beammap PTC TOD is now an explicit required
observation product in the realized plan. The record is updated only after the
existing atomic NetCDF writer returns and captures the output iteration plus
detector, slot, and maximum-sample dimensions. Observation completion requires
exactly one such write when `beammap.detector_tod_output.enabled=true`, rejects
duplicates, and requires zero writes when disabled. This implements the
project-wide enabled-output decision without selecting new scan slots or
changing the detector-TOD numerical content.

The CLI and test targets build, all 373 CTests pass, and full preflight remains
clean with 75 Python tests and all eight compatibility profiles. This is part
of the pending Beammap Unity validation candidate, not a separately accepted
domain gate. Prior/reference and split-output fallback policies remain
unchanged and unresolved owner decisions are not inferred.

## Beammap Lifecycle Gate Accepted

Unity Beammap `redu03` was produced by `v4.0.0-3486-gb530e838` from the same
low-level configuration as accepted `redu02` (SHA-256
`aa956b28465eaef8b23763e877857b5b8929e95ca4fbdc976db6d7b2a775636d`).
The run completed 198 PTC chunks in 3,609.307 seconds with zero error-,
critical-, or fatal-level log records. The required
`citlali-beammap-provenance-v1` sidecar records one 5,234-detector/map
observation, three contiguous completed Beammap iterations, one mapmaking pass
per iteration, the expected source-aware RTC rerun on iteration one,
maximum-iteration termination, and exactly one required detector-TOD write at
iteration two with shape 5,234 detectors by 20 slots and 788 maximum samples.

Against `redu02`, the merged configuration is byte-identical. The accepted
Beammap profile reports the exact artifact-local detector-row/UID set and order
(not cross-observation UID persistence), flags, APT quantities, and all
good/bad signal, weight, and kernel maps. The strict full-depth comparison
excludes only volatile `citlali_profile.ecsv` timing, reads all 12 scientific
products including detector TOD and six split FITS files, and finds no missing,
extra, skipped, or changed records.

The standard reduction audit now recognizes and can require Beammap provenance.
It validates observation/iteration lifecycle, terminal state, convergence
accounting, detector-TOD cardinality and shape, and cross-checks observation
identity/map count against mapmaking plus iteration count against
post-processing fit contexts. This closes the pending lifecycle/provenance
validation checkpoint, but the Beammap authority domain remains partial until
observation-resolved prior/reference state and adjacent atomic
`beammap_source.*` handling are completed. No unresolved fallback policy is
inferred by this gate.

## Atomic Beammap Photometry State Accepted

The adjacent photometry safety cut removes the concrete
cross-observation source-flux hazard without changing successful numerical
behavior. `beammap_source.*` is parsed into a temporary observation value and
all required runtime-array fluxes are validated before any Engine state is
mutated. Successful installation replaces typed photometry and the legacy
mJy/beam map and clears the derived MJy/sr map; it never merges with an
earlier observation. Missing or invalid required flux retains the established
fatal reduction outcome, but now throws a typed invalid-config error instead
of calling `exit()` inside `Engine::get_photometry_config`.

Project-owner clarification (2026-07-15): source identity belongs to telescope
data and TolProj owns calibrator selection and flux estimation. Citlali must
not mirror source name or coordinates into this config domain. Beammap
provenance therefore advances to `citlali-beammap-provenance-v2` with
`telescope_data` named as the source-identity authority and only the installed
per-array flux/uncertainty recorded as Citlali photometry input. The reduction
audit accepts historical v1 sidecars and requires this ownership record for
v2.

Project-owner decision (2026-07-15): every runtime array requires a positive,
finite calibrator flux; missing or invalid required flux fails the reduction.
No fallback is permitted.

Unity Beammap `redu04` was produced by `v4.0.0-3489-g7e577c81` from the same
byte-identical low-level config as accepted `redu03` (SHA-256
`aa956b28465eaef8b23763e877857b5b8929e95ca4fbdc976db6d7b2a775636d`).
The run completed all 198 PTC chunks with zero error-level messages. Its valid
`citlali-beammap-provenance-v2` sidecar names telescope data and TolProj as the
respective source-identity and calibrator-flux authorities and records the
three required installed array fluxes. The strict full-depth comparison reads
all 12 scientific products, including detector TOD and six split FITS files,
and finds no missing, extra, skipped, or changed records. The dedicated Beammap
profile also reports the exact artifact-local detector-row/UID set and order
(not cross-observation UID persistence), flags, APT quantities, and good/bad
signal, weight, and kernel maps.

The total log interval is 3,661.793 seconds versus 3,609.307 seconds for
`redu03` (+1.45%). The dominant mapmaking interval is 0.53% faster; the
variation is concentrated in PTC chunk and diagnostics timing. This is within
the provisional 3-5% runtime budget and does not indicate a provenance-path
regression. Peak RSS remains unmeasured.

Both local targets build; all 24 focused Beammap/photometry tests, all 377
CTests, and all 49 reduction-audit tests pass. Full config preflight passes 75
tests, all eight compatibility profiles, 100% compact coverage, and every
authority audit.

## External KIDs And Config-Source Provenance Prepared

The bounded external KIDs checkpoint preserves Kidscpp as the numerical
execution authority while recording the exact bridge identity Citlali uses.
All four solved TOD representations (`xs`, `rs`, `is`, and `qs`) are supported.
The requested fitter/solver values, effective values, selected TOD type,
TolTEC data schema, and Kidscpp build version are separate fields in the
required atomic `citlali-kids-external-provenance-v1` sidecar. Historical
`solver.extra_output` behavior remains disabled and is now recorded explicitly
instead of being controlled by a header-level global.

The same successful CLI boundary now requires
`citlali-config-source-manifest-v1`. It records the ordered files actually
passed to Citlali, collision-safe copies, byte sizes, SHA-256 digests, and the
canonical merged YAML snapshot. TolTECA remains the owner of numbered
`NN*.yaml` discovery and upstream merge provenance; the record explicitly says
that TolTECA's complete ordered authoring-source list is not currently passed
to Citlali. Citlali does not guess or duplicate that merge.

Local CLI and test builds, all 382 CTests, 52 reduction-audit tests, and the
full 78-test config preflight pass. Unity point `redu59` identifies
`d016e1a64`, has zero serious log records, and passes semantic and digest
audits for both new records. Its low-level config is byte-identical to accepted
`redu58`; the strict full-depth comparison reads all 21 scientific products,
including complete RTC/PTC timestreams, with zero changed, skipped, missing, or
extra records. The external KIDs and Citlali CLI config-source checkpoint is
accepted. Complete upstream `NN*.yaml` provenance remains a future TolTECA
interface responsibility rather than a Citlali reconstruction task.

## Polarimetry Capability Disposition Accepted

The project owner intends Citlali to become the center of polarimetry
reductions, but not in the present refactor and not without an enabled
validation dataset. Phase 2 therefore preserves polarimetry as a planned
capability while mechanically rejecting `timestream.polarimetry.enabled: true`
before reduction execution. The exit condition is an approved polarimetry/HWPR
scientific contract plus an enabled end-to-end reference gate.

The frozen three-leaf request now has one direct typed reader, one immutable
request/effective capability plan, and one forward adapter into `RTCProc` and
`Calib`. The temporary legacy compatibility reader and reverse mirror are
removed. There is no separate `calibration.ignore_hwpr` YAML input; that name
was stale inventory text referring to the legacy adapter target. Disabled
reductions retain Stokes-I initialization and the established default values.

Successful reductions now require atomic
`citlali-polarimetry-provenance-v1`, recording the capability disposition,
requested/effective policy, accepted resolution, and realized non-execution.
The dedicated static audit freezes the boundary, while the reduction auditor
semantically rejects enabled or executed polarimetry in a successful run.
Local CLI and test builds, all 386 CTests, 54 reduction-audit tests, and the
full 82-test config preflight pass.

Unity point `redu60` identifies `db22bca1f`, completes all 12 PTC chunks in a
67.032-second total log interval, and has zero error-, critical-, or fatal-level
records. Its required v1 sidecar records the planned-unavailable capability,
an accepted disabled request, a disabled effective plan, completed reduction,
and no polarimetry or HWPR execution. The low-level input is byte-identical to
accepted `redu59`; the strict zero-tolerance comparison reads all 21 stable
scientific products, including complete RTC/PTC timestreams, with no changed,
skipped, missing, or extra records. The disabled capability boundary is
accepted. Enabled polarimetry remains planned but unavailable until its
scientific/HWPR contract and enabled reference gate are approved.

## Observation-Resolved Astrometry Candidate

The astrometry calibration-item loader now constructs the complete typed
pointing-offset request before touching observation runtime state. Structural
and finite-value validation runs on that temporary value, and a single forward
adapter then replaces both the typed request and the legacy Eigen vectors.
Invalid input throws the normal typed invalid-config error; the loader no
longer calls `exit()` or builds typed policy by mirroring partially mutated
runtime state. Legacy named axes, positional axes, one/two-value shapes, and
non-positive MJD sentinel normalization are preserved. The interpolation
kernel and its existing no-extrapolation behavior are unchanged. The remaining
interpolation failures now propagate as typed exceptions rather than terminating
the process from library code; successful numerical behavior is unchanged.

The project owner approved the legacy application contract. TolTECA selects
pointing support: two bracketing pointing observations produce interpolated
offsets, one pointing produces constant offsets, and no pointing observations
leave the explicitly configured offsets in force. Citlali applies the supplied
values. Positive MJD endpoints must remain strictly increasing, bracket the
whole observation, and are never extrapolated. Citlali does not receive the
upstream support-selection metadata, so it records that origin as unspecified
rather than inferring whether a constant came from one pointing or direct
configuration.

An observation-indexed execution plan now retains each immutable request,
effective application mode (`constant`, `observation-span-linear`, or
`explicit-mjd-linear`), observation number, installation/application counts,
and telescope sample count. Successful CLI completion requires atomic
`citlali-astrometry-provenance-v1`. Its authority record names TolTECA for
calibration selection and Citlali for application. A semantic reduction audit
and a static config-boundary audit reject incomplete lifecycle, malformed
offsets, inconsistent modes, authority drift, reverse mirrors, process exits,
or a missing required write.

The CLI and test targets build; all 398 CTests, 60 reduction-audit tests, and the
full 84-test config preflight pass. The combined astrometry/photometry domain is
still marked partial until Unity validates the new required sidecar and
scientific equivalence. The next gate should include a point reduction, then a
multi-observation OOF reduction because that fixture exercises observation
identity and stale-state isolation most directly. Beammap should follow before
the combined domain is marked complete.

## Astrometry Point Gate Accepted

Unity point `redu61` was produced by `v4.0.0-3496-g9ea6d7f0` from the same
byte-identical low-level and canonical merged configuration as accepted
`redu60`. It completed all 12 PTC chunks in a 63.741-second total log interval
with zero error-, critical-, or fatal-level records. Every applicable required
provenance record passes semantic audit.

The new `citlali-astrometry-provenance-v1` sidecar records TolTECA as calibration-
selection authority and Citlali as application authority without claiming
unavailable support-origin metadata. Observation 152389 has one requested and
effective zero-valued az/alt correction, constant application mode, one atomic
installation, one application, and 7,697 telescope samples. The reduction is
complete.

The strict zero-tolerance comparison against `redu60` reads all 21 scientific
products and 2,041 records, including complete RTC/PTC timestreams, with zero
changed, skipped, missing, or extra records. The point checkpoint is accepted.
The combined astrometry/photometry domain remains partial until a multi-
observation OOF run validates observation identity and stale-state isolation,
followed by a Beammap run validating the adjacent accepted photometry contract.

## Astrometry Multi-Observation OOF Gate Accepted

Unity OOF `redu02` was produced by `v4.0.0-3496-g9ea6d7f0` from the same byte-
identical low-level configuration as accepted refactor `redu01`. It completed
all 18 PTC chunks for observations 152385-152387 in a 40.667-second total log
interval with zero error-, critical-, or fatal-level records. All applicable
required provenance records pass semantic audit.

The astrometry sidecar contains three contiguous observation identities. Each
was installed and applied twice, once during initial geometry and once during
the reduction iteration, with stable per-observation telescope sample counts.
This closes the multi-observation replacement and stale-state-isolation gate.
TolTECA supplied a constant zero-offset request for each observation, so this
fixture does not provide an end-to-end positive-MJD interpolation test; that
limitation is retained explicitly rather than overstating the evidence.

The strict zero-tolerance comparison against accepted refactor `redu01` reads
all 30 configured products and 1,941 records with zero changed, skipped,
missing, or extra records. Direct comparison against OG `redu00` reproduces the
same nine previously accepted inactive RTC-despike metadata differences; all
scientific numeric differences remain within the standard OOF tolerance. The
OOF checkpoint is accepted. Beammap remains the combined astrometry/photometry
gate, and science remains required for the final Phase 2 snapshot matrix.

## Astrometry Science Interpolation Gate Accepted

Unity science `redu20` through `redu23` was produced by
`v4.0.0-3496-g9ea6d7f0` from the same byte-identical low-level configuration as
accepted `redu16` through `redu19`. Final `redu23` completed 248 PTC chunks in a
711.330-second total log interval with zero error-, critical-, or fatal-level
records. Every science-applicable required provenance record passes semantic
audit.

The astrometry sidecar records observations 152390 and 152392 with distinct,
strictly increasing positive-MJD support pairs and `explicit-mjd-linear`
effective mode. Each observation was installed and applied five times, once
during initial geometry and once in each of four fruit-loop iterations, with
stable telescope sample counts of 151,535 and 151,941. Successful completion
also proves that each support pair bracketed its complete telescope timestream;
the unchanged application kernel forbids extrapolation.

Every retained fruit-loop iteration passes the standard strict science gate:
`redu16`-`redu19` versus `redu20`-`redu23` each has 27 common products and 1,478
comparison records, with zero missing, extra, skipped, or out-of-tolerance
records at `2e-8 + 1e-10 * abs(reference)`. A zero-tolerance probe sees only the
expected tiny OMP run-to-run drift. The science and explicit-MJD interpolation
checkpoint is accepted. Beammap is the final mode gate for the combined
astrometry/photometry authority domain.

## Astrometry And Photometry Beammap Gate Accepted

Unity Beammap `redu05` was produced by `v4.0.0-3496-g9ea6d7f0` from the same
byte-identical low-level configuration as accepted `redu04`. It completed all
198 PTC chunks with zero error-, critical-, or fatal-level records. Every
Beammap-applicable required provenance record passes semantic audit.

The version-two Beammap provenance is identical to `redu04`: one 5,234-map
observation, three completed iterations, 15,407 valid detector fits, exact
telescope-data source identity and TolProj flux authority, three atomically
installed array fluxes, and one required 5,234-detector by 20-slot TOD write.
The added astrometry record captures one constant zero-offset application over
383,699 telescope samples without changing that accepted photometry contract.

The zero-tolerance full-depth comparison reads all 12 products and 16,453
records, including complete detector TOD and six split FITS cubes, with zero
changed, skipped, missing, or extra records. The dedicated Beammap scientific-
equivalence profile reports the exact artifact-local detector-row/UID set and
order (not cross-observation UID persistence), flags, APT quantities, and
signal/weight/kernel maps for all 4,980 good and 254 bad detectors.

The 4,136.440-second total interval is 13.0% slower than `redu04`, but the
dominant mapmaking interval is 1.3% faster. The increase is concentrated in PTC
and diagnostics I/O before mapmaking, outside the astrometry change. Record the
variation without attributing it or treating one uncontrolled Unity comparison
as a performance conclusion; controlled performance/RSS certification remains
Phase 4 work.

The combined astrometry/photometry authority domain is complete. All 13 domains
in the original operational migration matrix have complete migration and
provenance disposition. The global F.1 leaf census and document/ledger
reconciliation remain before changing the active phase to Phase 3.

## F.1 Leaf Census Checkpoint

The owner approved the generated low-level Citlali YAML as Citlali's immutable
configuration/provenance boundary. TolTECA owns discovery, ordering, and merge
semantics for upstream `NN*.yaml` authoring files and must eventually record
that upstream provenance; Citlali records exact source bytes and ordered paths
from the generated low-level input onward. This is an explicit boundary
decision, not an inference that Citlali received unavailable source metadata.

The checked F.1 leaf contract resolves the union of `data/config.yaml` and the
four retained point, OOF, Beammap, and science low-level fixtures. It records
573 unique leaves, including 572 executable leaves and one explicitly ignored
deprecated leaf. Every record has a machine-readable authority, typed or
external owner, unit, allowed value-domain class, mode applicability, lifecycle
classification, resolution stage, and validation source. The preflight fails
on an uncovered leaf or drift from the resolved manifest.

This census exposed two real closeout omissions hidden by the earlier broad
subsystem grouping: 28 `timestream.learning` leaves executed from a legacy
options object populated in parallel with the typed request, and 14
`interface_sync_offset` leaves executed from an untyped mutable map with
permissive duplicate handling. They are now explicit `learning` and
`interface-sync` authority domains. Both are locally migrated through immutable
typed request, one-way adapter, validation, and versioned provenance. No
scientific algorithm or reduction behavior changed in either migration.

The learning omission is now locally migrated. All 28 leaves parse directly
into immutable `TimestreamLearningConfig`; one one-way adapter constructs the
unchanged `ReductionLearningState::Options` numerical input. The processed-
timestream requested/effective snapshots and versioned provenance now include
the complete learning policy. A frozen 28-path audit rejects reverse mirrors,
reader drift, incomplete adapter coverage, or missing serialization. Local CLI
and test builds plus focused reader/adapter tests pass. Because the standard
point fixture enables learning, an exact point Unity gate is the remaining
condition before marking this closeout domain complete.

The interface-sync omission is also locally migrated. All 14 TolTEC/HWPR
offsets parse atomically into immutable typed request state. Duplicate,
unknown, malformed, and non-finite entries are fatal; omitted interfaces retain
the established zero-second default with an explicit warning. One adapter
populates the unchanged alignment map. Raw-timestream provenance version 2
records requested and effective offsets with seconds as the explicit unit. A
frozen 14-path audit rejects reader, adapter, or provenance drift.

The F.1 startup gate is now operational rather than documentary. A generated
allowlist covers every normalized node in the checked 573-leaf contract and
the retained default configuration. Unknown nodes, including unknown empty
containers, enter fatal config diagnostics before execution. The `inputs`
subtree is deliberately excluded because its schema is owned by TolTECA; all
other low-level nodes are Citlali-owned. Typed validation errors now enter the
same fatal diagnostics instead of being logged as advisory mirror warnings.
The existing observation-scoped astrometry and photometry gates remain atomic.

The detailed [Phase 2 F.1 closeout](../handoff/PHASE2_F1_CLOSEOUT_2026-07-15.md)
maps every adopted checklist item to code, audit, and reduction evidence. Local
`citlali_cli` and test builds, all 410 CTests, all 96 config tests, eight compact
compatibility fixtures, 100% compact-surface coverage, and every boundary audit
pass. Unity point `redu62` closes the final gate as recorded below.

## Phase 2 Final Point Gate Accepted

Unity point `redu62` identifies `v4.0.0-3503-g9a3901e9` and the expected commit
`9a3901e91`. Its generated low-level input is byte-identical to accepted
`redu61`. It completed all 12 PTC chunks with zero error-, critical-, or
fatal-level records. Every required provenance sidecar passes semantic audit.

Processed-timestream provenance contains the complete 28-leaf requested and
effective learning policy exercised by the standard point fixture. Raw-
timestream provenance v2 contains all 13 TolTEC interface offsets plus HWPR in
requested and effective state, with unit seconds and exact equality. The
configuration-source manifest and canonical merged input are valid.

The strict zero-tolerance full-depth comparison reads all 21 stable products
and 2,041 records, including every RTC/PTC array. It reports zero changed,
skipped, missing, or extra records. The final F.1 gate is accepted; all 15
authority domains now have complete disposition and Phase 2 is complete.

The run took 176.435 seconds versus 63.671 seconds for `redu61`. The difference
is isolated to filesystem-facing stages: observation file setup increased from
1.758 to 28.723 seconds, raw/filtered output from 6.136 to 52.767 seconds, and
the 48 chunk-write calls averaged 4.172 rather than 2.482 seconds. Map
filtering, diagnostics, fitting, and other computational stages remained near
their prior timings. Treat this as an uncontrolled Unity/VAST I/O observation,
not a Phase 2 code-performance regression. A same-SHA rerun may characterize
the storage variance but is not required for scientific acceptance.

## Roadmap With Owner-Added Bridge Stages

### Phase 1 - Safety Stabilization

Repair output and run-success contracts, config parsing and finite-value
validation, output schema/cardinality checks, and ordered-writer cancellation.
Add injected failure and repeated-run tests without rewriting mature numerical
algorithms.

Exit gates:

- An injected required write failure returns a nonzero CLI status.
- Ordered output cannot deadlock after failure, and partial products have an
  explicit diagnosed disposition.
- A subsequent reduction in the same process starts with clean state.
- Invalid enums, NaN, and infinity fail with actionable config paths.
- The current point run has zero unexpected error-level messages and passes a
  strict complete-TOD and metadata comparison.

### Phase 2 - Config Authority And Provenance

Build the one-way flow from immutable requested config to effective execution
plan to realized observation metadata, with a temporary one-way legacy adapter.
Fix disabled-option provenance, atomic observation config, stale beammap flux
state, and typed/legacy parity checks. Validate real TolTECA overlay behavior
before compact config becomes operational.

Exit gates are the complete current-config definition of done in section F.1 of
the external review, including one authority per migrated field, no fallback to
raw YAML in migrated execution paths, correct provenance, and reviewed overlay
fixtures for each supported reduction mode.

### Phase 3 - Library, Session, And First Compiled Boundary

Introduce a minimal non-CLI reduction session/result boundary, remove reachable
library exits, give run/observation/scan state explicit owners, and freeze
`Engine` as a compatibility adapter. Add header-isolation and multi-translation-
unit checks, repair ODR hazards, and move one measured, coherent declaration and
validation tranche into `.cpp` files.

Exit gates:

- CLI policy is outside the library boundary.
- Sequential reductions in one process are clean and supported.
- Lifecycle state is reset by ownership rather than scattered cleanup.
- The first compiled boundary reduces dependency exposure without a material
  build or runtime regression.
- Further extraction has a named ownership or contract benefit; textual
  subdivision alone is not sufficient.

### Phase 4 - Validation, Performance, And Reproducible Build

Make strict comparison and active tests pinned CI gates. Add hermetic fixtures,
version/dependency provenance, current matched mode baselines, and controlled
performance diagnostics when triggered. Continue collecting timing and
peak-memory evidence during naturally required Beammap validation. Establish
polarimetry support or an explicit capability policy before release claims.

Exit gates are the broader structural definition of done in section F.2 of the
external review, with the project-owner performance proportionality exception:
strict scientific equivalence, zero unexpected errors, reproducible builds,
operational performance evidence with triggered controlled diagnostics, and
documented scientific conventions.

### Phase 4.1 - Four-Mode TolTECA Config Structure

Create a consistent numbered-YAML authoring kit for point, OOF, Beammap, and
science. Separate stable mode policy, site/runtime values,
observation/calibration selection, product choices, and user overrides. Keep
TolTECA as the merge owner and Citlali's generated low-level YAML as the
execution boundary.

Exit gates are defined in
[`PHASE4_1_TOLTECA_CONFIG_STRUCTURE_PLAN_2026-07-16.md`](PHASE4_1_TOLTECA_CONFIG_STRUCTURE_PLAN_2026-07-16.md):
all four kits exist, overlay semantics are hermetically tested, accepted
low-level equivalence is explicit, and one TolTECA smoke run per mode passes.

The Citlali-owned kit and validation tranche is complete as of 2026-07-16.
`config/tolteca/` contains four hash-pinned five-file kits derived from the
accepted point, OOF, Beammap, and science snapshots. The hermetic merge tool
implements TolTECA/Tollan list semantics, reports effective authority and
override provenance, and participates in the full config preflight. That
preflight passes 107 tests and all four accepted policy hashes. It also exposed
and closed two existing science cleaner-grouping gaps in the resolved leaf
contract, which now covers 576 leaves. TolPROJ commit `a33d26a` vendors this
exact kit behind an opt-in `--refactor` setup path for pointing, automatically
selected OOF/science, and Beammap project setup. Its default commands retain
the established `70_reduce.yaml`/`72_reduce.yaml` behavior. The refactor path
hash-verifies every vendored file, rejects mixed numbered-config families,
generates `72_observation.yaml`, preserves operator-owned runtime and expert
overrides on same-kit reruns, and rejects in-place mode or kit changes. All 96
TolPROJ tests, Ruff, byte-compilation, and tracked-file audits pass. Phase 4.1
does not proceed to smoke reductions yet. Project-owner review found that the
V1 files still expose the full machine policy under generic names and do not
materially separate routine, advanced, and expert authoring. V1 remains a
mechanically exact reference and the TolPROJ path remains opt-in, but it is not
the accepted operator interface.

The V2 authoring structure, first reviewed through science, is now generalized
under `config/tolteca/v2/` for point, OOF, Beammap, and science. Every mode uses
seven mode-named files: generated internal policy, site runtime,
TolPROJ-generated observation binding, routine analysis defaults, product
choices, advanced overrides, and expert overrides. The ordinary surfaces are
bounded to 4 runtime leaves, 27-44 analysis leaves, and 5-30 product leaves.
Mode-inapplicable controls are excluded, fruit-loop controls are consolidated,
and source finding is visible but explicitly experimental and disabled.

All four unchanged V2 kits merge exactly to their accepted V1 policy hashes.
The preflight enforces classification, file-size, ownership-disjointness,
mode-scope, data-binding, and byte-for-byte regeneration gates; it passes 116
focused tests and every config-authority audit. Citlali commit `6b6be9f57` is
the canonical source. TolPROJ commit `8490f09` vendors that snapshot
byte-for-byte for all four modes and selects it only under `--refactor`; every
non-refactor command retains the legacy path. Its manifest-driven installer
generates mode-named observation files, preserves all five operator files on a
same-kit rerun, rejects mixed or in-place kit changes, and passes all 100
TolPROJ tests. A fresh Unity smoke reduction for each mode now completes Phase
4.1; no Citlali compilation is required for this YAML-only integration.

Project layout review found that TolPROJ science and OOF reductions live under
`<root>/<user>/<source>` while shared data live under `<root>/data`. Data input
and KIDs fit-report paths therefore belong to the generated observation/data
binding, not the reducer-edited runtime file. The canonical V2 generator places
those paths in the mode-specific generated observation file; TolPROJ supplies
`../../data` for nested science and OOF projects.

### Phase 4.2 - Technique And Performance Review

Review every active subsystem for scientific/numerical appropriateness and
real-workload efficiency. Produce evidence-labeled dispositions and a finite
backlog before broad remediation. Intentional science changes use successor
validation evidence rather than being forced to match OG.

Exit gates are defined in
[`PHASE4_2_TECHNIQUE_PERFORMANCE_REVIEW_PLAN_2026-07-16.md`](PHASE4_2_TECHNIQUE_PERFORMANCE_REVIEW_PLAN_2026-07-16.md):
all active components are covered, no unowned P0/P1 finding remains, dominant
runtime/memory contributors have evidence-backed dispositions, and accepted
changes receive proportionate tests and mode validation.

The comprehensive component census is complete as of 2026-07-16. The
[`technique and performance evaluation`](PHASE4_2_TECHNIQUE_PERFORMANCE_EVALUATION_2026-07-16.md)
and machine-readable
[`component review`](../validation/phase4_2_component_review.json) assign every
active component to one of 13 review units, reconcile the earlier correctness
and performance audits with current code, and record evidence-labeled
dispositions. The production RTC, PTC, naive/JINC mapmaking, fruit-loop,
point/OOF, Beammap, coadd, and Wiener techniques are retained. No wholesale
numerical rewrite is justified by the evidence.

The census found one P0 capability defect: experimental
`maximum_likelihood` mapmaking remained selectable even though it was not a
validated global noise-aware mapmaker and Beammap did not populate that method.
Typed validation now rejects it for production while preserving the research
implementation for an explicit future decision. It also found one P1 output
contract defect: required pointing and Beammap FITS metadata could silently
fall back to zero or omission. Those catches are removed so required write
failures propagate. Subsequent accepted point and Beammap reductions exercised
the supported output paths without unexpected errors, closing those
behavior-preserving production guards.

Current profiles identify three measured Beammap costs: PTC cleaning consumed
1,565.923 seconds, map population 1,250.498 seconds, and the PTC diagnostic
sidecar 344.554 seconds in accepted `redu06`. Science `redu28` spent 2,799.461
seconds in the aggregate TOD pipeline. These measurements provide bounded
targets if a future performance trigger occurs; the accepted run history does
not establish a sustained regression that justifies speculative changes to the
mature numerical or output paths.

Phase 4.2 closed on 2026-07-17. The production P0/P1 findings are owned and
repaired, later accepted point and Beammap runs exercise the supported paths,
and every active component has an evidence-backed disposition. Candidate
Beammap NetCDF lock narrowing and finer science-stage attribution remain
responses to a measured slowdown rather than mandatory optimizations. Dedicated
Beammap/noise-heavy peak-RSS and profiler-overhead campaigning is
trigger-deferred under retained-debt item D13. Source finding is explicitly
experimental and disabled in the accepted operator kits; enabling it requires
a scientifically owned injection/recovery matrix. The
[`evaluation completion addendum`](PHASE4_2_TECHNIQUE_PERFORMANCE_EVALUATION_2026-07-16.md#completion-addendum---2026-07-17)
records the final disposition.

Compilation-boundary and build-system work remains deferred pending the
TolTECA developer's current build design. Header changes still demonstrate the
cost of that debt: rebuilding the CLI translation unit and link took 60.02
seconds locally during this review.

### Phase 5 - Integration And Closeout

Consolidate canonical architecture and scientific-convention documentation,
the validation ledger, and the intended-science-change manifest. Mark or remove
legacy/stub paths, tag the forensic refactor branch, and integrate the exact
validated tree. Add install/export support only if external library consumption
is an accepted project goal.

Phase 4.2 may recommend bounded RTC/PTC or other algorithm work, but review does
not authorize a wholesale rewrite. R execution remains a follow-up until its
measured-channel prerequisites are explicitly approved.

## Stop And Defer Rules

- Stop splitting files when a split has no clear owner, contract, test seam, or
  dependency benefit.
- Do not broadly rewrite RTC/PTC, JINC, or Wiener-filter numerical kernels in
  this refactor.
- Do not make compact config authoritative before TolTECA overlay acceptance.
- Do not implement R execution before a measured-channel data contract exists.
- Do not add concurrent reductions as a requirement unless the project owner
  explicitly needs them; sequential same-process reentrancy is required.
- After the refactor, replace the flat fruit-loop `reduNN` iteration sequence
  with one atomically claimed run directory containing explicit nested
  iteration identities, for example `redu01/iterations/iter00` through
  `iterNN`. Treat `redu01` as the stable identity of one user-invoked reduction,
  not as an iteration number. Add a run manifest that records a stable execution
  ID, each child iteration ID, the selected final iteration, Citlali version and
  git revision, and the effective-config digest. Preserve TolTECA-facing final-
  product compatibility during migration. This is the preferred long-term
  replacement for coarse output-root exclusion, but it is not part of the
  bounded Phase 3 repair.
- Do not squash or rewrite the only validated branch history.

## Decisions Requiring Scientific Ownership

Ask the project owner when implementation first depends on an answer. Do not
silently choose among these:

- Which output products are required versus optional in each reduction mode.
- How disabled filters and extinction states appear in requested, effective,
  and realized provenance.
- The future scientific meaning of hardware-polarization controls and the
  contract required to make enabled polarimetry a supported capability.
- Allowed calibration or analysis fallbacks and their required diagnostics.
- Any future persistent measured-detector namespace and lifecycle. Canonical
  APT v1 already fixes its `uid` as artifact-local only and must not be read as
  a persistence claim.
- Future evolution of network/array mappings, coordinate-frame support, units,
  missing-value encodings, and table schemas outside already fixed versioned
  product contracts.
- OOF scientific intent and the acceptance tolerances for each mode.
- Whether any future caller needs concurrent reductions in one process.
- The measured-channel contract and missing-data policy for future R analysis.
- Whether Citlali must be installable and consumable as an external library.

## Durable Evidence

`validation/accepted_runs.json` is the machine-readable validation ledger. New
accepted checkpoints must record commit, binary version, mode, input/config
identity, comparator version, tolerances, error count, timing, available memory
evidence, and disposition. Run
`tools/baseline/validate_validation_ledger.py` after editing it.
`validation/intended_science_changes.json` is the separate source-to-evidence
ledger for intentional post-baseline scientific changes; validate commit
ancestry, patch identity, and evidence links with
`tools/baseline/validate_science_change_ledger.py`.
`doc/SCIENTIFIC_CONVENTIONS.md` is the canonical human reference for identity,
units, frames, indexing, validity, provenance states, and change-to-validation
routing. Product-specific executable requirements remain in
`validation/product_contracts.json`.
`doc/CANONICAL_APT_V1.md` is the normative human contract for the accepted but
unactivated canonical Beammap baseline APT schema, identities, raw relation,
field registry, ECSV encoding, and receipt-last publication.
`doc/ARCHITECTURE.md` is the canonical human reference for the active software
entry, component and dependency direction, lifecycle ownership, compatibility
boundaries, failure flow, source classification, and extension routing.
`doc/PHASE4_CLOSEOUT_CENSUS_2026-07-16.md` maps every adopted F.2 completion
criterion to evidence, an approved exception, a deliberate deferral, or a
finite remaining action.
`doc/RETAINED_DEBT.md` is the canonical owner/trigger/exit register for
deliberately retained limitations, and `doc/adr/README.md` indexes durable
architecture decisions.
`validation/validation_profiles.json` identifies the active immutable
validation epoch and one profile per supported reduction family; validate it
with `tools/baseline/validation_profiles.py --list`. Continue to update this
document and the dated handoff note at phase gates and material validation
checkpoints.

### Fixed11 evidence closure

Independent final review passed at `f3428f67f`; saved-only report reproduction
passed before and after cleanup (six figures and three text/JSON artifacts exact).
Retained compact evidence:236.8 MB/1,863 files. Guarded cleanup removed126,500
enumerated native files/8.597 GB; all31 originals and1,608 prior compact objects
verified unchanged. Remaining campaign metadata/FITS/logs are explicitly counted
in `validation/rtc_fixed11_2026-09-27/CLOSEOUT.json`. No follow-on or push.

## Retained incoming pointing history — cutoff 6969dcf81

The following dated entries preserve their original scope and base identities;
current integration authority is stated at the top of this document.

## OG pointing convention preservation verified; ingress gaps retained — 2026-10-30

The [OG compatibility audit](../validation/pointing_og_compatibility_2026-10-30/REPORT.md)
compares original fork376e002, preserved OGffc6b907, frozen V2 references and
combined successor b090da/c83375dc. Physical tangent-az/elevation axes, units,
correction signs, detector rotation and persisted FITS orientation agree. The
actual pinned TolTECA resolver reproduces saved152390/152392 correction endpoints
and MJDs exactly; five signed synthetic resolver cases and six existing native
coordinate/interpolation tests pass. No new reduction, fit or build occurred.

Configured POINT currently rejects TolTECA's one-PPT positive-MJD constant input
and legacy two-value observation-span inputs. New CAL preserves fractional seconds
where OG truncated epoch seconds; same-time differences are below0.001″ in these
saved brackets, not a universal bound or scientific acceptance threshold. Native
sampling also differs from the old common grid. Conventional successor PPT output
is still absent, so complete end-to-end correction compatibility is not claimed.

The connected plan now requires preservation of recovered OG behavior and closure
of these concrete compatibility cases, rather than redesigning the correction.
No application or scientific policy was changed. Wing/temporal studies remain paused;
originals, OG and combined checkouts remain untouched. Independent review is recorded
with this audit at closure.

## Connected pilot implementation plan prepared — 2026-10-30

The [minimal plan](POINT_SCIENCE_CONNECTED_PILOT_PLAN_2026-10-30.md) is aligned with
combined closure b090da0458271c618568802fde1cf5c39f5dd5d2 and unchanged application
merge c83375dc030095821999a0e0ff435f13bf82b914. Proposed batches: truthful POINT
publication and consumer protection; explicit celestial SCIENCE and equal-observation
coadd; selected product/calibration binding; owner-run A/B/C preparation. First
sequence is152389→152390→152391, then held-out SCIENCE152392 with POINT152393 and
coadd. Existing detector noise weighting and2″ pilot grid are retained.

Recommend an explicitly scoped raw-map/coadd pilot and optional diagnostic calibration
transfer with honestly unavailable errors to avoid unrelated noise/error research
becoming an automatic prerequisite. These are proposals requiring owner selection,
not changed product policy or calibration permission. Full requested noise/filter
products and production photometric qualification remain separate unresolved goals.
SCIENCE source/training/feedback policy must be bound explicitly; the POINT bright
source guard is not a generic SCIENCE policy. Historical coadd arithmetic is not
substituted for the accepted ordinary equal-observation rule.

Read-only prior-work recovery, exact input/source bindings and independent plan
review are stored in validation/point_science_connection_plan_2026-10-30. Only plan,
evidence and status changed; no implementation, sibling edits, other-thread messages,
source fits, calibrations, builds, reductions, Unity or pushes. Wing and temporal
studies stay paused. Combined supported-environment/mainline gates are not waived.

## Return to connected POINT–SCIENCE–POINT delivery — owner direction, 2026-10-30

Grant redirects this lane from further broad-source feedback optimization to
sound connected POINT–SCIENCE–POINT products. Pause further wing-protection
experiments and retain the completed audit as a known limitation. Temporal
research remains paused. This records a delivery priority, not acceptance of
calibration, extended-source recovery, or new scientific thresholds.

The existing local pilot is POINT 152389 → SCIENCE 152390 → POINT 152391, extended
through SCIENCE 152392 → POINT 152393 for the NGC4449 multi-observation coadd, on
all three arrays. POINT 152418 remains the independent check. Resume from the
[existing calibration audit](../validation/point_calibration_audit_2026-10-30/REPORT.md):
usable and discoverable POINT products, truthful amplitude/error and pointing
frame/sign, protected calibration consumption, and exact calibrated APT selection
for SCIENCE. Do not silently mix reference and successor POINT brackets.
All selected local input links resolve; missing inputs do not currently require
Unity access. The current configured adapter requires POINT, delta-source AltAz,
and disabled coadd; it is not yet the ordinary celestial SCIENCE/coadd route.
The local SCIENCE runtime remains deliberately unavailable. Address that concrete
connection alongside POINT publication, reusing existing science/map owners.
The established A/reference, B/successor with compatible reference calibration,
and C/successor with successor-derived calibration comparison remains the target.

Read-only comparison with the other active chat, “Review Citlali cleanup scope,”
finds its isolated combined candidate at c83375dc030095821999a0e0ff435f13bf82b914,
combining approved pointing cutoff 797d013f and engineering 5c462010. Combined
verification is ongoing; mainline remains unchanged. That lane owns engineering
consolidation. This lane prioritizes the connected scientific/product interface.
The later shoulder audit changes no application paths and need not reopen that
candidate's selected runtime. No message or change was sent to the other chat.

No reduction or new experiment is authorized by this status entry. Retain noise
weighting, the tunable 10% optical-response cut, selected-trial 2″ grid and prospective
M5 diagnostic budget. The general configured overlay has different historical
defaults; pilot settings must be explicit. Grant alone launches observations.
Revisit wing research if connected-pilot evidence shows it blocks usable pointing,
calibration or the intended SCIENCE products; do not make optimization a prerequisite
without that link. Missing scientific meaning remains a real blocker, not something
to paper over with a file-format adapter.

Tier 1 documentation-only recording. Preflight: TolTEC skill, engineering/successor/
review governance, living status, calibration audit and combined-candidate scope.
Base 50c6321bad52de9a2e2a9f131309d37b9b4f234a; initially clean existing owned branch
codex/configurable-point-20261028. Scientific/behavioral: owner priority recorded,
no algorithm or eligibility change. Architecture: unchanged. Repository/evidence:
only this status entry; existing results, original project and other worktree
preserved. Verification: exact candidate/source comparison and whitespace check;
build/config/CTest are not applicable. No Unity, native execution, push or integration.

## Saved shoulder feedback and residuals audited — 2026-10-30

The [saved-product audit](../validation/point_shoulder_feedback_audit_2026-10-30/REPORT.md)
verifies the REF/SHOULDER feedback chain at fixed inverse-noise weighting and 2″
grid. At m9, 50.05%, 39.71%, 42.16% of known shoulder brightness lies outside
feedback for a1100/a1400/a2000; 91.58%, 91.40%, 83.27% of M10 squared recovery
error lies there. These are geometric fractions, not missing flux fractions.
a2000 local response gains are 90.57% inside and 63.01% outside its mask.
All candidate domains are valid, with no boundary or unsupported contact.
Saved counts bound below-threshold omitted shoulder brightness despite absent
pixel-level ratio/scale rasters. Feedback omission is a leading hypothesis to
test, not a proven sole cause; residual detector-time arrays are unavailable.

a2000 m4→m9 feedback growth is mainly brightness evolution on common pixels,
not the five newly selected pixels. More iterations alone are not demonstrated
to repair the remaining broad-response deficit. Preserve the prospective M5 cap.
A spatially bounded source-protection comparison with a matching seed control is
recommended for a separately defined owner decision. No policy, threshold,
calibration, runtime, weighting or grid change; no reductions, fits, restoration,
Unity or push. Verification and independent review are recorded with the audit.

## Retained incoming handoff history — cutoff 1f3bf6db7

The following dated entry preserves its original scope and base identities;
current integration authority is stated at the top of this document.

## POINT correction compatibility and table handoff — 2026-10-30

Grant authorized a bounded continuation of combined candidate
`b090da0458271c618568802fde1cf5c39f5dd5d2` in
`codex/point-handoff-20261030`. The [work order](../validation/point_handoff_2026-10-30/WORK_ORDER.md)
and [report](../validation/point_handoff_2026-10-30/REPORT.md) record single-dated
constant support, OG observation-span and whole-second epoch behavior, validated
saved-CAL support, and all-array POINT ECSV publication for existing TolTECA.
The real pinned consumers pass synthetic discovery/correction checks; TolProj
rejects unavailable flux errors. No flux uncertainty or scientific eligibility
is invented. Nonzero applied POINT corrections withhold the table pending a
qualified residual adapter; old variable-offset CAL receipts cannot silently
change timing convention. Noise weighting, optical cut, FRUIT and grid remain
unchanged. Wing study paused; no reductions, Unity, pushes, activation or canonical
movement. Local verification and independent review are recorded in the linked
packet; supported Spack and owner-run connected pilot qualification remain held.
