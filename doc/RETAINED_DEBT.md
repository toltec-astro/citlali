# Citlali Retained Debt Register

## POINT 151601 NW9 convergence

Deferred by Grant on 2026-12-14. In the [Mac replay](../validation/point_baseline_2026-12-14/README.md)
NW9 contributed 1,340 source samples at M0 and M1 in 1.4 mm scan index 1,
window [1220, 2440). Its cleaning reached the iteration limit at M2 through
M9. NW8 was already excluded. NW7 alone mapped 194 of the band's 1,559
eligible source samples at M9. This is one window. The final pointing
remained eligible. The change in output does not establish a cause.

The POINT cleaning owner should reopen after the fresh survey or earlier
if the pattern recurs. Compare M1 and M2 on the same native occurrences,
times, gaps and source crossings. Inspect the subtracted model, support,
weights, residuals and ALS objective against NW7 and control 151599.
Close with an explanation or bounded reproduction, the measured effect on
source coverage and centroid, and a decision on any separate solver trial.
Keep zero weight for failed intervals and report both total and surviving
loss fractions. This investigation does not block the survey.

## POINT 123426 NW12 jumps

Deferred by Grant on 2026-12-13. The RTC event assessment owner should reopen
this if network-wide losses recur or when assessing jump localization.
On scan 3, 268 of 289 NW12 entrants had no eligible input at M0. All 163,480
detector samples carried CAL mask 1 (RTC x unavailable). The 506-channel
network logged 360 admitted jump groups across the observation, versus six
on the other networks combined. Groups need not be unique detectors. The
POINT receipts do not link them to individual lost channels.

Match affected native intervals, channels and paired exclusion spans to the
268 losses. Compare NW11, adjacent scans and correlated raw x/r changes.
Determine which losses reflect a common disturbance, individual events or
exclusion extent. Close with an attributed count and a decision on whether
the jump policy merits a separate controlled comparison. Preserve flagging
and the [successful window recovery](../validation/point_baseline_2026-12-13/README.md)
in the meantime. This investigation does not block the 72-pointing rerun.

## APT v1 historical representation

The verbose matched-APT v1 detector-by-field transformation expansion is not
retained operational debt: it is superseded and new issuance is forbidden.
The bytes remain historical comparison/migration evidence only. The compact
v2 repair deliberately retains three bounded publication limitations: no
fsync/crash-durability promise before root-receipt visibility, possible
false-negative stdout acknowledgement after a successful receipt publication
with `validate` recovery, and no owner-specified absolute stdin byte quota.
None permits a false completion marker or legacy fallback.

## Status And Use

This is the canonical register of architectural and scientific limitations
deliberately retained at the current refactor boundary. Each item has a role
owner, a trigger that justifies reopening it, and an observable exit condition.

Retained debt is not permission for opportunistic cleanup. Work starts when
the named trigger exists and proceeds as a bounded project with validation
proportionate to its scientific and operational effect. Current phase
sequencing remains authoritative in [`REFACTOR_STATUS.md`](REFACTOR_STATUS.md).

Owners are roles rather than individual people so the register remains useful
when personnel change.

## Register

| ID | Retained debt and current disposition | Owner | Reopen trigger | Exit condition |
| --- | --- | --- | --- | --- |
| D01 | `Engine` remains a broad active compatibility aggregate; existing pipeline/header code still accesses it widely. It is frozen for growth. | Citlali engineering | A concrete feature, defect, stale-state hazard, or testability problem needs a narrower owner | The affected state has one explicit lifecycle owner and narrow request/context/result; no replacement state bag is added; focused and affected-mode gates pass |
| D02 | `citlali::pipeline` combines orchestration, policy, output, provenance, and compatibility helpers. | Citlali engineering | A bounded subsystem change cannot be understood or tested behind the current namespace/interface | The extracted family has a coherent responsibility and dependency direction, independent contract tests, and no textual-only fragmentation |
| D03 | **Triggered:** the physical implementation is header-dominant; 171 contextual `engine/detail` fragments remain under the public include tree; not all historical headers have an isolation compile test. The native Spack build confirms the production CLI translation unit remains the dominant compile cost. | Citlali engineering with TolTECA build owner | **Triggered:** the accepted Spack topology now supplies the measurement boundary | Supported public/private target boundaries are defined; the intended header matrix passes; contextual fragments are private or explicitly bounded; clean/incremental measurements are recorded |
| D04 | **Triggered:** the first `.cpp` extraction reduced header size but did not demonstrate a compile-time improvement. The persistent Ninja lane now permits bounded compile-time experiments, but no additional extraction is yet justified. | Citlali engineering with TolTECA build owner | **Triggered:** the intended build topology and no-op measurement are known; a representative cold-boundary candidate still requires measurement | At least one coherent cold boundary materially reduces exposed dependency/compile cost without product or runtime regression |
| D05 | **Partially closed with operational acceptance:** Spack builds and tests the full library/CLI on LLVM 20 and Unity GCC 13, exposes truthful source/build/DAG identity, passes installed consumers, and is the demonstrated environment for the owner-accepted mixed-SHA V2 end-to-end campaign. The exact V2 lock digest and DAG are retained, but the matching lock bytes are not in Git or the downloaded campaign. ADR 0015's portable release archives/locks, final release composition, and the same-SHA promotion matrix remain open. The non-Spack build is supplemental compatibility evidence; Conan is legacy or explicit bounded compatibility only. | Citlali engineering with TolTECA build owner | **Triggered:** proceed only through bounded release/reproducibility work; material Conan work additionally requires an owner-authorized compatibility work order | The accepted source-based release bundle and profile locks reproduce the supported Spack graphs, the V2 lock-byte gap is explicitly closed or dispositioned, rollback is documented, and the required same-SHA application matrix receives its separate disposition |
| D06 | Some NetCDF products lack complete unit/fill metadata and some ECSV units live only in table metadata. Current flags and conventions remain authoritative. | Citlali engineering and scientific owner | A consumer, schema revision, or new product requires stronger machine-readable semantics | A versioned successor schema states units, missing/fill behavior, migration compatibility, and passes product-contract plus affected-mode validation |
| D07 | Enabled polarimetry is planned but mechanically rejected and has no supported reference dataset or product contract. | Scientific owner and Citlali engineering | Approved polarimetry/HWPR algorithm, dataset, calibration, and product semantics exist | Enabled preflight, execution, products, provenance, and a reference validation profile pass; until then rejection remains mandatory |
| D08 | The optional measured R channel is structure-only; its scientific and processing semantics are not approved. | Scientific owner and Citlali engineering | A measured-channel project has an approved dataset and scientific questions | ADR 0005 is superseded by an explicit shape/unit/alignment/calibration/transfer/flag/product contract with disabled/no-cost and enabled reference gates |
| D09 | **Closed 2026-07-23:** `phase4.1-v2.1` provides four human-facing numbered-YAML mode kits, vendored behind TolPROJ's opt-in `--refactor` path while preserving legacy behavior. Hermetic overlay and exact-policy gates pass, and fresh native Unity projects completed point, OOF, Beammap, and science smoke reductions with requested products and no unexpected errors. | TolTECA/config owner and Citlali engineering | Closed | Four ready-to-copy mode kits and hermetic real TolTECA overlay tests cover ordering, precedence, expert overrides, list replacement, null/deletion, aliases, unknown keys, and multiple reduction steps; accepted low-level equivalence and mode smoke gates pass |
| D10 | Saved fruit-loop iterations still use a flat reduction-directory sequence. Output-root exclusion prevents concurrent publication collisions, and ADR 0006 now provides state-complete cross-job continuation with absolute iteration identity, but one invocation still lacks a stable nested run identity and whole-science-config digest. | TolTECA and Citlali engineering | Concurrent saved-iteration work or stronger run identity is scheduled | One atomically claimed run root owns explicit nested iteration IDs and a manifest with execution ID, selected final iteration, version, and effective-config digest while preserving the ADR 0006 restart contract and final-product compatibility |
| D11 | The static library target is an internal composition/test boundary, not a supported installed external API or ABI. | Project owner | A real external client and support commitment are identified | Install/export, API/version policy, and a clean external smoke client are designed against that caller and tested on a supported environment |
| D12 | Concurrent reductions in one process are not supported; sequential recovery is supported. | Project owner and Citlali engineering | A real caller requires concurrent sessions and can state resource/isolation needs | Logger, FFTW, dependency, memory, output, signal, and mutable-state isolation are explicit and stress-tested without scientific or performance regression |
| D13 | **Memory-repair lane accepted 2026-08-30; Beammap profiler lane remains open:** exact repair commit `187df04b21e942701cf41e6d9c50883922fd65aa` completed the four-iteration NGC4449 successor gate in Unity job `63763140` with 55,654,124 KiB MaxRSS (53.08 GiB), 47.4% below the superseded design's 100.93 GiB result. All required science provenance and 26 comparable products validated. ADR 0016 removes the per-detector-sample operation narrative while retaining dense numerical state, compact masks, natural-scope identity, and bounded provenance. Beammap profiler overhead still lacks a dedicated controlled campaign. | Citlali engineering and project owner | A Beammap performance/profiling campaign is scheduled, or another mode approaches node capacity | The Beammap campaign records workload, config/runtime identity, MaxRSS, wall/stages, and profiling policy; the result passes or receives explicit owner disposition without reopening the accepted NGC4449 runtime-state repair |
| D14 | **Collection-ready 2026-07-23:** the manifest, analyzer, and protocol exist, but the auxiliary approximately 50-observation Beammap corpus has not yet been re-reduced into a future-release performance census. | Project owner and Citlali engineering | Post-refactor historical Beammap re-reduction begins | A filled checked manifest records workload, config, binary, node/storage, runtime, RSS, I/O, stages, output volume, outcome, and explicit same-observation pairings; every expected run is complete and accepted; analysis avoids treating unlike observations as repeats |
| D15 | **Complete population evidence recorded 2026-07-27:** fruit-loop execution has activation validation and a hard iteration bound, but no implemented scientific convergence statistic; a valid active feedback request therefore runs to `max_iters`. All 108 quality-stratified observations and 3,240 array maps now pass the collection audit. An offline V0 candidate uses morphology-aware 3% amplitude, separate PSF/centroid/map/weight/support/background guards, no evaluation before iteration 6, and two consecutive all-array passes. It resolves 57/108; 23 failures are measurement-limited and 28 retain measurable but unresolved trajectories. The historical pointing-table `sig2noise` dynamic-range value is excluded, planet disks are convolved with each realized kernel, and no production policy is approved. | Scientific owner and Citlali engineering | **Triggered:** the full NGC4449 run demonstrated material cost from iteration policy | Continue the 28 trajectory cases, resolve the censored-PSF measurement class, approve separate scientific tolerances and provenance fields, and demonstrate early stopping without changing accepted final science beyond the successor profile |
| D16 | **Closed 2026-07-24:** TolPROJ derives refactor Slurm CPUs from the preserved runtime config, synchronizes explicit overrides, and validates before submission. Citlali independently discovers Slurm/affinity/hardware availability, caps oversubscribed thread plans with one warning, continues, and records requested/available/effective/realized state in runtime provenance V2. At `d339053cc`, the matching Unity smoke retained six requested/effective threads, while the intentional direct submission capped 12 requested threads to six affinity-available threads with exactly one resource warning. Both completed all 12 PTC chunks with valid V2 provenance and exact non-profile products against the predecessor. | TolTECA runtime owner and Citlali engineering | Closed | Local gates, the matching Unity smoke, and the intentional direct-submit mismatch all pass |
| D17 | **Triggered 2026-07-29:** Citlali copies raw `Header.Toltec.AdcSnapData` into diagnostics but does not validate signed 12-bit rail occupancy, low headroom, or beginning-to-end change before reducing the affected network. The producer-confirmed `[2,4096]` boundary ordering and `[-2048,2047]` count domain are now explicit. NGC4449 pointings show chronic beginning-and-end clipping in nw9, sparse rail contact or low headroom in nw3/nw4, and no common ADC-saturation onset for the broader late multi-network map pathology. No automatic warning, exclusion, or failure threshold is approved. | TolTEC readout owner, scientific owner, and Citlali engineering | **Triggered:** real pointing data contain persistent ADC clipping that is scientifically relevant but not sufficient to explain every affected map | A cold-boundary validator records per observation, network, and file boundary the extrema, RMS, peak-to-peak utilization, exact rail counts/fraction, and near-rail occupancy; outputs carry explicit validity/severity; approved thresholds distinguish informational low headroom, actionable clipping, network exclusion, and whole-reduction failure; clean, marginal, and clipped fixtures plus affected-mode validation pass |
| D18 | The `SCI-MAP-001` successor keeps ordinary `weight_I` as a nonprecision gridding/normalization coefficient. Marginal precision, covariance, coadd uncertainty, GLS, and statistical-significance interpretations remain unavailable without the applicable `SCI-PTC-001` and noise-package evidence. The complete v1 F010 bundle remains unavailable for JINC and detector-grouped products. `SCI-MAP-002` now approves a separate signed JINC `N/C`, conditional formal `C^2/Q`, formal-support, coverage-seconds, kernel-response, and compact-provenance contract; its exact application repair still requires Unity evidence and independent exact-SHA re-audit before disposition. F009/F010 implementation acceptance remains pending an independent exact-repair-SHA re-audit. F012 is owner-accepted only for the bounded external claims in the 2026-08-05 amendment; its missing operational and internal-reconstruction lanes remain limitations rather than authorization for stronger claims. | Scientific map/product owner with PTC, noise, and JINC owners | An upstream audit approves the required precision/covariance evidence; the exact `SCI-MAP-002` repair is ready for Unity evidence and independent disposition; a versioned consumer requires one of the unavailable F010 products; or the exact MAP-001 repair is ready for independent disposition | Separately approved versioned successors state the applicable estimator, coefficient/covariance meaning, grouping/method availability, products, provenance, and consumer restrictions; affected local and external gates pass; and the responsible audits record their dispositions |
| D19 | The native C++23 lane emits an external GrPPI `std::aligned_union` deprecation warning and duplicate linker RPATH warnings. Both are nonfatal and measured outside Citlali's numerical code, so they do not block adaptation. | TolTECA build owner and dependency owners | A supported compiler removes the deprecated facility, warnings become errors, relocation fails, or packaging diagnostics obscure actionable failures | GrPPI uses a supported C++23 storage mechanism and exported dependency targets produce one effective RPATH per directory; full build, installed consumer, and affected runtime gates pass |
| D20 | **Observed 2026-09-30, retained at completed experiment closeout:** successor POINT descriptive Gaussian fits can terminate at the artificial ±pi angular coordinate boundary despite equivalent interior parameterizations. POINT152420 B T1/T2/T4 and some injection fits are affected; fitted-constant/centroid coupling also limits template and feedback interpretation. [Assessment](../validation/rtc_point_transfer_2026-09-28/ASSESSMENT.md) parks Q without claiming unrestricted fit-response accuracy. | Successor POINT scientific owner and Citlali engineering | Before renewed quantitative peak-response or unrestricted Gaussian-fit validation; no extra observational budget is implied | Periodic-angle treatment is repaired and tested with equivalent orientations and affected saved maps; downstream constant/centroid, measurement and feedback consequences are recorded; any invalidated observational roles receive explicit accounting within the authorized replacement budget; independent scientific disposition distinguishes old and repaired products |

## Governing Stop Rules

- D01-D04 do not justify more file splitting without a concrete owner,
  dependency, test, or measured build benefit.
- D03-D05 proceed only through the bounded Spack adaptation and measured
  public/private-boundary work. D11 remains separate from package-consumer
  testing until a supported external API commitment exists.
- D06-D08 and D10 require scientific or upstream ownership before
  implementation. D09 is closed by the bounded Phase 4.1 work.
- D12 is not inferred from the existence of a reusable sequential session.
- D13's NGC4449 memory-repair lane is accepted by exact-SHA post-repair
  evidence and does not require another characterization run. Its remaining
  Beammap profiler lane proceeds only with a scheduled controlled campaign.
  D14 continues to collect evidence only when its campaign begins.
- D17 authorizes schema and evidence collection. It does not authorize a
  detector/network exclusion or reduction-failure threshold until the readout
  and scientific owners approve the action policy against representative
  clean, marginal, and clipped observations.
- D18 does not authorize GLS, covariance regularization, a precision or
  significance claim, JINC parameter/filter/footprint changes,
  detector-group algorithm changes, or silent F010 synthesis. Each requires
  its named owner decision, versioned contract, and affected-package evidence.
- D19 remains external dependency/build metadata debt. It does not authorize
  suppressing warnings or changing Citlali numerical code to silence them.

When an item closes, retain its row with the closing commit/evidence and mark
it closed, or supersede this register through a documented phase decision. Do
not silently delete the historical limitation.
