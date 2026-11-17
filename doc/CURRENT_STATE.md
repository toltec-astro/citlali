# Citlali refactor — current state

Grant accepted the two-observation SCIENCE M0 coadd at `4daebbed3` on
2026-11-17. The integrated development baseline includes the ordered 152390
and 152392 bracket-corrected route from one YAML, rank ten in all three arrays,
and sixteen workers on one Unity node. Job `1924744` reproduced the engineering
coadd from job `1863013` exactly in signal, observation count and scientific
support. The [acceptance record](../validation/science_coadd_m0_2026-11-17/OWNER_ACCEPTANCE.json)
binds the source, prerequisites, software gates, independent review and runtime
evidence. Unity CTest retains the previously reviewed JINC roundoff failure and
one historical disabled case. Coadded feedback, larger cohorts, source response,
covariance and production qualification remain open. The Unity directory rule
in `AGENTS.md` governs new work, and this run used
`/work/toltec/wilson/citlali/ngc4449-coadd-m0`.

Grant accepted CFITSIO 4.7.0 at `5a041bcdb` on 2026-11-09 for Mac development.
The configured 152389 POINT and single-observation SCIENCE products through
M5 matched their CFITSIO 4.3.0 controls. Unity qualification and end-to-end
retained-driver replay remain open. [Mac acceptance](../validation/cfitsio_mac_2026-11-09/OWNER_ACCEPTANCE.json)

Grant accepted compact-source SCIENCE application `3b816fbee` on 2026-11-09.
Local mainline now includes the single-observation RA/Dec route for 152389
through M5. Grant ran the Mac Spack software gates, both SCIENCE reductions
and the matched POINT regression. All 14 POINT comparisons passed. The
[owner acceptance](../validation/science_single_2026-11-06/OWNER_ACCEPTANCE.json)
binds the exact executable, the a2000 offset check and the independent reviews.
Coaddition, source recovery, absolute astrometry and Unity scaling remain open.

2026-11-06 SCIENCE planning now targets one Unity node first, using Grant's
reported 32 physical cores and roughly 370 GB per node. The
[workload and scaling scope](SCIENCE_SCALING_SCOPE_2026-11-06.md) records roughly
twenty available twenty-minute observations and roughly ten one-square-degree
map cases. One hundred observations remains a capacity target; multi-node work
is deferred until the one-node baseline is understood. These are planning
constraints, not new runtime evidence or scientific acceptance. Grant retains
all execution; no direct Unity access or push.

2026-11-06 Grant accepted the [POINT assessment foundation](POINT_POLICY_FOUNDATION_HANDOFF_2026-11-06.md)
as a bounded software increment. Local `codex/refactor-mainline` fast-forwarded
from `dfe8b3ea8` to tested application `ec3a447c1`. Grant's Mac Spack software
gates and all 11 matched six-worker 152389 M0–M5 checks passed; existing detector
decisions, maps, feedback, fits and pointing-table measurements were preserved.
The [owner acceptance](../validation/point_policy_foundation_2026-11-06/OWNER_ACCEPTANCE.json)
binds the exact source, reviews and evidence. “Assess contract compliance” owns
further rule choices; the new report explicitly leaves rule evaluation pending.
The following acceptance record changes documentation only. No push is authorized.

2026-11-05 POINT policy reconciliation is prepared for scope review. Grant's
later decisions in “Assess contract compliance” are now in the
[decision table](POINT_METHOD_AND_USE_ACCEPTANCE_2026-11-04.md#agreed-decision-table)
and [team summary](POINT_TEAM_SUMMARY_2026-11-04.md). The
[proposed implementation scope](POINT_POLICY_IMPLEMENTATION_SCOPE_2026-11-05.md)
covers selected pointing, background diagnostics, partial-array reporting and
an explicitly bound TolTECA consumer follow-up. Grant's next decision is scope
approval. Application work and owner-run gates follow that decision.

2026-11-05 Grant accepted two bounded configured POINT repairs. Local
`codex/refactor-mainline` advanced from `cbe2ef643` through the CAL/APT
handoff at `c6ed37f58` to the diagnostic I/O repair at `fc9c1f293`.
On Grant's matched six-worker 152389 runs through M5, ordinary command time
fell from 115.16 to 66.31 seconds in the diagnostic I/O comparison. Detector
decisions, maps, feedback, fits and pointing-table measurements agreed.
Grant owns the GitHub push. [CAL/APT acceptance](../validation/point_cal_handoff_2026-11-05/OWNER_ACCEPTANCE.json)
and [diagnostic I/O acceptance](../validation/point_diagnostic_io_2026-11-05/OWNER_ACCEPTANCE.json).

2026-11-05 Grant accepted observation-scoped CAL reuse for configured weighted
POINT at `5b0d63bd6`. Local mainline fast-forwarded to the tested application.
On the three-worker 152389 comparison through M5, elapsed time fell from
298.65 to 236.06 seconds and all 17 scientific and provenance checks passed.
The earlier isolated M0 and M4 stalls remain under observation.
[Owner acceptance and evidence](../validation/point_cal_reuse_2026-11-05/OWNER_ACCEPTANCE.json)

2026-11-05 Grant accepted the configured POINT parallel repair at `07723269e7`
and the saved-APT loading repair at `3031ddf67`. Local mainline advanced by
fast-forward to each exact application in that order. The [parallel receipt](../validation/point_parallel_2026-11-04/OWNER_ACCEPTANCE.json)
and [loading receipt](../validation/point_saved_apt_loading_2026-11-05/OWNER_ACCEPTANCE.json)
bind their software gates and matched three-worker 152389 results. Scientific
products agreed exactly. Saved-input loading in the latter pair fell from
183.34 to 123.27 seconds. The intermittent M4 and M0 stalls remain open.
Grant approved a separate observation-scoped CAL reuse increment with final
verification timing. Grant runs all builds, tests and reductions.

2026-11-04 seed repair accepted and integrated locally: Grant accepted exact
application `972484e7e46cb9245fc6e311701c2b90e48d5e9d`; clean mainline
fast-forwarded from `cd0a3c33e`. [Acceptance](../validation/point_seed_repair_2026-11-04/OWNER_ACCEPTANCE.json)
and [evidence](../validation/point_seed_repair_2026-11-04/ACCEPTANCE_EVIDENCE.txt)
record passing local Mac Spack software gates and exact 152389 M0–M5 repeatability
despite differing timing/provenance. This is bounded software acceptance, not
broader scientific/production or cross-platform qualification. The seed worktree
and executable remain preserved. Next is a separate bounded hashing performance
candidate, with unchanged digests and verification boundaries. Grant executes
all builds/tests/benchmarks/reductions. No push or runtime replacement.

2026-11-04 POINT 152389 run reviewed: Grant completed the configured weighted
POINT case at accepted application `19b6fc462`. [Assessment](../validation/point_152389_qualification_2026-11-04/ASSESSMENT.md)
and independent static review found no actionable issue in the inspected
execution/publication evidence: all arrays fitted, ten feedback applications
completed and the pointing table published. Scientific method/use acceptance,
absolute accuracy, new selection policy and SCIENCE remain separate. No repair,
rerun or added observation is indicated/selected here. No application changes
or push; Grant retains all execution.

2026-11-04 POINT 152389 preflight reviewed: Grant's version/input preparation
passed with matching evidence identities and no warnings/errors. The [assessment](POINT_QUALIFICATION_152389_2026-11-04.md#preflight-assessment--2026-11-04)
confirms the selected settings and 39 bound external inputs for 1146+399,
11 networks and all three arrays. The separate owner-run reduction command is
ready. Scientific processing and product assessment remain pending; all execution
stays with Grant. No application changes, SCIENCE qualification or push.

2026-11-04 individual POINT preparation: Grant selected **152389 only**, with
its recorded weighted settings. The [bound packet and owner commands](POINT_QUALIFICATION_152389_2026-11-04.md)
use accepted application `19b6fc462`; the first command performs input/config
preflight and a version check, then stops before reduction. No new execution
results exist. The new selection/beam policy and 1.5 arcsec accuracy claim stay
outside this existing-code qualification. SCIENCE and the retained driver remain
deferred/on hold. Grant retains all execution; no push.

2026-11-04 POINT strategy approved: Grant reports team approval of the
[summary](POINT_TEAM_SUMMARY_2026-11-04.md) reviewed at `5dc124d1a`.
The [acceptance record](POINT_METHOD_AND_USE_ACCEPTANCE_2026-11-04.md#team-approval)
distinguishes this strategy approval from complete method/use acceptance and
achieved accuracy. Remaining decision cases precede a bounded implementation;
the provisional 8 arcsec trigger is not silently finalized. No implementation,
new branch/worktree, execution, or push follows from this documentation receipt.

2026-11-04 POINT policy preparation: the [team summary](POINT_TEAM_SUMMARY_2026-11-04.md)
and [draft method and use acceptance record](POINT_METHOD_AND_USE_ACCEPTANCE_2026-11-04.md)
preserve Grant's astrometric target, array-consistency policy, and priority for
a usable 2 mm solution when the provisional 1.1 mm beam-width trigger applies.
They propose an observer-facing report and TolTECA consumer adaptation.
Open cases and evidence limits remain explicit; no frozen contract,
implementation, runtime, or scientific qualification is changed. Preparation
uses the existing checkout, and Grant retains all execution.

2026-11-04 owner clarification supersedes the earlier route selection:
qualify individual configured successor POINT now; defer SCIENCE/RA-Dec/coadd
and known-offset qualification until successor SCIENCE is connected. The
[plan](POINT_SCIENCE_QUALIFICATION_PLAN_2026-11-03.md) records this sequence.
The retained-driver build packet is preserved on hold; its previously supplied
command should not be run for this plan. POINT input/configuration selection
remains pending. All execution remains with Grant; no push or runtime changes.

Earlier 2026-11-04 selection, now superseded: Grant chose configured POINT plus
retained-standard SCIENCE, with separate acceptance claims. The [plan and
owner-build command](POINT_SCIENCE_QUALIFICATION_PLAN_2026-11-03.md)
now include a separate retained-driver build against accepted application
`19b6fc462`. Its build/version gates and observation/reference/offset bindings
were pending at that checkpoint. Retained SCIENCE cannot establish connected successor SCIENCE
acceptance. All execution remains with Grant; no push or runtime replacement.

2026-11-03 workflow clarification: Grant runs POINT on individual observations
in delta-source Alt/Az; observations to be coadded are reduced as SCIENCE in
RA/Dec. The [qualification plan](POINT_SCIENCE_QUALIFICATION_PLAN_2026-11-03.md)
orders individual configured POINT, celestial SCIENCE/coadds and a known-offset
astrometry check. Observation/reference/offset bindings remain pending; the
November 4 update above resolves the route selection. Configured successor
POINT exists; retained-standard SCIENCE is a separate executable route and
cannot qualify the unfinished
connected successor SCIENCE path. No qualification has run under this plan.
The stage-1 invalid-coadd-fit repair remains defensive; it does not require or
endorse a POINT-coadd workflow. All execution stays with Grant; no push.

2026-11-03 stage-3 update: Grant accepted exact application
`19b6fc462930af6f0a7bf2ca5b5350dd3c72af6e` as a bounded software repair.
Local mainline fast-forwarded from `fba31ae90`; the following acceptance
receipt changes documentation only. [Acceptance and evidence](../validation/review_stage3_integration_2026-11-03/OWNER_ACCEPTANCE.json)
record passing owner-run Mac Spack gates and independent review with no
actionable findings. Native PTC configuration is resolved during setup, with
readable configuration and result reports. Stages 1–3 are now accepted and
integrated locally as bounded software repairs. Scientific qualification and
production authorization remain separate. Grant retains all execution; no push,
runtime replacement, cleanup or further repair stage is authorized here.
Earlier pending statements below describe their dated checkpoints.

2026-11-03 stage-2 update: Grant accepted exact application
`3d537e978ac0a8e067c93af7804eadf4723f86ff` as a bounded software repair.
Local mainline fast-forwarded from `6760ee210`; this acceptance receipt is
documentation only. [Acceptance and evidence](../validation/review_stage2_integration_2026-11-03/OWNER_ACCEPTANCE.json)
record passing owner-run Mac Spack gates and independent re-review with no
actionable findings. Native output destinations are claimed during setup;
symlink-parent path semantics are preserved. No scientific/production acceptance,
push, runtime replacement or cleanup follows. Stage 3 upfront configuration
checks and readable reporting are authorized for development; Grant retains
all execution. Earlier pending statements are dated checkpoints.

2026-11-03 update: Grant accepted stage 1 as a bounded software repair and
authorized local integration of exact application `11937f2e7ba0a9ad0fca64910ecab1ee633572b8`.
Mainline was fast-forwarded to it; this receipt changes documentation only.
[Acceptance and independent review](../validation/review_stage1_integration_2026-11-03/OWNER_ACCEPTANCE.json)
bind the owner-run Mac Spack evidence and limitations. No push or runtime
replacement occurred. Full coadd and configured successor POINT qualification
remain separate. Stage 2 output setup/ownership is authorized for development;
Grant retains all execution. Earlier inventory/publication counts below are
dated checkpoints; the preserved stage-1 checkout is additional retained evidence.

As of 2026-11-02. **The shared development baseline is `codex/refactor-mainline`.**
Local mainline now includes qualified metadata application
`012cc7adc5b50bd3491c47021744310735de3a8a`, followed by a documentation-only
integration receipt. [Owner acceptance](../validation/metadata_integration_2026-11-02/OWNER_ACCEPTANCE.json)
and the [integration ledger](INTEGRATION_LEDGER.md) bind the operation and evidence.
Grant's Mac Spack tests and representative pointing/Beammap runs passed independent
assessment with recorded limitations; existing runtime binaries were not replaced.
Grant published cleanup receipt `8ed25efb416af40d5f9987b41578041638527b34`;
[GitHub checks passed on Python 3.11 and 3.13](https://github.com/toltec-astro/citlali/actions/runs/41551997054).
It changes documentation only after application `012cc7adc`. Grant also completed
the approved SCI-ALIGN GitHub deletion; 28 remote branches remain.

The current inventory is **five working folders: three refactor plus two protected**,
eight local branches and three stashes. Separate owner-approved cleanup retired
the completed metadata folder and two candidate branch names after preservation.
The [cleanup acceptance](../validation/final_cleanup_2026-11-02/OWNER_ACCEPTANCE.json)
and [workspace map](WORKSPACE_MAP.md) record recovery and remote-operation boundaries.
The shared and repository instructions
reserve all builds, tests, probes, reductions and validation runners to Grant.
Older counts and publication statements below describe their named checkpoints.
The current focus is clarifying scientific acceptance from existing evidence.
Launch and deployment work are deferred at Grant's request; this is not permission
to change scientific policy or run new reductions.

The owner approved incorporating pointing assessments through `6969dcf81` and
pointing handoff through `1f3bf6db7`, following the previously integrated
application `44171fd3a` and workflow repair `8078ba456`. The
[acceptance record](../validation/pointing_handoff_integration_2026-10-31/OWNER_ACCEPTANCE.json)
binds both full cutoffs, scope, preservation and required gates. It takes effect
as an integration receipt only after the exact independently reviewed candidate
is on local mainline; the external packet's `COMPLETION.json` records that move,
full source identity, Spack executable and passing checks.

The earlier published checkpoint `f089a5d665877dde4e32f006cb81717d28f647aa` included integrated
application `f2ad2913a` and the completed documentation/scientific-file cleanup.
Its [GitHub checks passed on Python 3.11 and 3.13](https://github.com/toltec-astro/citlali/actions/runs/41311399974).
Later metadata publication is recorded above; cleanup performs no GitHub write.
No Unity or observational qualification is inferred from publication or cleanup.

For documentation navigation, use the [documentation guide](README.md).
The [older scientific workspace cleanup](SCIENTIFIC_WORKSPACE_CLEANUP_2026-11-01.md)
is complete: owner-approved batch C removed 238 historical document working
copies after archive verification. The subsequent owner-approved SCI-ALIGN
retirement preserved all 227 remaining changed/untracked files, verified existing
source/history archives, and closed that obsolete checkout and local branch.

Use the [workspace map](WORKSPACE_MAP.md) to find the correct checkout and
protected work. The [approved pointing integration scope](POINTING_HANDOFF_INTEGRATION_2026-10-31.md)
explains compatibility limits and remaining release work. The
[integration ledger](INTEGRATION_LEDGER.md) retains exact acceptance/evidence routes.

## Development direction

Start new work from `codex/refactor-mainline`. The owner discontinued the old
collaborator pilot and approved retiring its working folder and local branch.
Its five old launch/preparation entry points now exit with a retirement message.
Existing backups remain available without another active checkout. Ongoing
pointing work, including other pointing directories within the shared COM01
project, retains its existing inputs, products and runtime bindings.

## Start here

| What you need | Read |
| --- | --- |
| Find the current working folder or retained branch | [Workspace map](WORKSPACE_MAP.md) |
| Prepare the configured POINT application | [Python deployment and launcher](../requirements/README.md) |
| Build or test native Citlali | [Supported Spack workflow](../spack/README.md), then [this Mac's qualification](SPACK_QUALIFICATION_2026-10-30.md) |
| Find the code owner or execution route | [Architecture and source map](ARCHITECTURE.md) |
| Interpret scientific meaning or limitations | [Scientific conventions](SCIENTIFIC_CONVENTIONS.md), [contracts](scientific_contracts/README.md), [retained debt](RETAINED_DEBT.md) |
| Understand an integration or previous decision | [Integration ledger](INTEGRATION_LEDGER.md), [dated status](REFACTOR_STATUS.md), [application landmarks](APPLICATION_BASELINES.md) |

## One baseline, separate work in progress

| Role | Identity and purpose |
| --- | --- |
| Previous accepted application foundation | `44171fd3a6ba5924f8f4dba0324defe0922c597d`; retained pointing/engineering and Mac Spack qualification |
| New accepted input scope | Handoff `1f3bf6db744050102bc78e06917613e5dbe7fe3d` plus pointing evidence `6969dcf8168bcffbdfdbf7ebe56a22730545e086`; final combined source is bound by the integration receipt |
| Development mainline | `codex/refactor-mainline`; metadata application `012cc7adc`; published documentation receipt `8ed25efb4` has passing hosted checks |
| Previous mainline | `e32c4584dec07617d6caa857d39bf13047b6c4b0`; retained in ancestry and recovery evidence |
| Pointing evidence included here | `6969dcf8168bcffbdfdbf7ebe56a22730545e086`; includes the earlier `797d013f` cutoff and later saved assessment, compatibility audit and proposed pilot plan |
| Engineering input included here | `5c46201057d6b6d1048aac2949a64e9a34e9bad3` |
| Protected pointing source workspaces | `codex/configurable-point-20261028` and `codex/point-handoff-20261030`; only the approved cutoffs enter this integration; any subsequent work stays separate |
| Frozen weighted trial source | `331ff29ea1720b1454e671cbbab93814d8df8321`; runtime, inputs and products stay preserved |
| Legacy 4.x/5.x and historical evidence | Protected separate lineages; integration grants no cleanup or replacement permission |

The existing working folder is reused for mainline:
`/Users/gwilson/.codex/worktrees/pointing-engineering-candidate-20261030/citlali-refactor`.
Its older folder name is a locator, not a separate integration authority. The
shared Git store is `/Users/gwilson/GitHub/citlali/.git`. The folder named
`/Users/gwilson/GitHub/citlali-refactor` was the older SCI-ALIGN checkout and is
now retired. The Codex project now directs new work to mainline.

[Folder retirement A+B](WORKSPACE_RETIREMENT_2026-10-31.md), the collaborator
pilot closure and SCI-ALIGN retirement left **five working folders: three
refactor folders plus two protected legacy/performance folders**. The refactor
folders are mainline and the two pointing/handoff workspaces. That checkpoint had nine local
branches and three protected stashes; all existing backups remain. GitHub was
unchanged by these local operations.

The SCI-ALIGN checkout's 226 untracked originals, including 41 recovery bundles,
were moved to the recorded preservation folder; its modified `AGENTS.md` was
copied and verified before restoring that one tracked file. Existing archives
and an independently restored repository preserve the source and all 78 separate
commits. No bulk history merge was made. Pointing now uses its own verified
dependency-source copies, with passing isolated AppleClang/Homebrew build and
test checks; its existing executable and frozen project runtimes remain intact.
This is supplemental relocation evidence, not a new Spack or science campaign.

The [workspace map](WORKSPACE_MAP.md) gives the preservation location and chat
continuity rule. Older chats remain parked: continuing a chat bound to a retired
folder requires an explicit continuation from mainline or authenticated
restoration first. Accepted scientific authority remains in canonical packages
and owner freeze records. The recovered output-metadata proposals and the subsequently confirmed Beammap
final-header defect are now resolved by the integrated metadata application above;
no old experimental implementation was adopted.

## What existing checks establish

A software check asks whether the implementation behaves as specified. A product
comparison asks whether particular recorded outputs changed. Scientific acceptance
asks whether those outputs are adequate for a stated scientific use. Passing the
first two does not decide the third. These are separate dispositions, following
the [application-baseline axes](APPLICATION_BASELINES.md#five-independent-status-axes).

| Evidence | What is established | Boundary |
| --- | --- | --- |
| Hosted checks at `8ed25efb4` | Python 3.11/3.13 lint/types, installation, synthetic application/configuration and baseline-tool checks passed | Not a native Spack build, telescope-data campaign or scientific acceptance decision |
| Owner-run Mac Spack qualification of `012cc7adc` | Eight focused metadata tests, 1,402 enabled CTests, 207 baseline-tool tests and full configuration preflight passed | One inherited test remains disabled; bounded Mac dependency realization, not a new Unity or production qualification |
| Recorded pointing observation 152389 | Three iterations preserve the compared scientific products against saved `949d38da4` outputs; 27 common NetCDF files differ only in recorded software versions | Uses the retained-standard-pipeline driver; does not establish configured successor POINT scientific acceptance or direct comparison to the older `7a8e2cd8` baseline |
| Recorded Beammap observation 148670 | Common numerical products and three APT payloads match control `7a8e2cd8`; saved fitting iteration 2 and bounds for 198 scans are correct | Control omits full PTC output, so no direct numerical comparison of that candidate-only payload; fixture warnings and comparison limits remain recorded |
| Integrated configured-POINT saved assessments | Existing source-recovery and feedback findings remain available with their exact trial identities | These assess a separate frozen trial, not the metadata driver above; importing their reports does not accept every scientific use |
| Historical `citlali-validation/v2` | The owner accepted a completed end-to-end operational/application campaign under its recorded Unity Spack environment | Mixed source revisions: this remains valid historical evidence, not a same-revision scientific baseline for current mainline |

The original strict Beammap filename comparison returned **exit 2**. It remains a
failed original command. A separately reviewed comparison paired the three
content-addressed APT roles and established exact payload/schema equality; no
numerical tolerance was relaxed. The full qualification limitations and source,
environment and executable identities are bound by the
[metadata acceptance record](../validation/metadata_integration_2026-11-02/OWNER_ACCEPTANCE.json)
and its named `FINAL_INDEPENDENT_REVIEW.md`. Current native qualification remains
attached to application `012cc7adc`, not to later documentation commit identities.
The [V2 authority record](../validation/citlali_v2_spack_validation_authority.json)
retains its original scope; no older validation record is relabeled here.

## Earlier engineering foundation

Engineering cleanup unifies native source/strict-floating-point declarations,
builds the complete ordinary test aggregate, gives output/FITS/FFTW resources
explicit owners, extracts shared native input binding, and packages a curated
Python application. [The engineering record](ENGINEERING_CLEANUP_2026-10-29.md)
and [combined-candidate record](POINTING_ENGINEERING_CANDIDATE_2026-10-30.md)
retain exact implementation and reconciliation details.

The previous accepted application foundation `44171fd3a` passed the supported local Mac Spack developer
gate: all 44 dependencies installed, 1,388 enabled CTests, 207 baseline tests,
full configuration preflight, installed synthetic consumers, standalone headers,
and runtime dependency identity. One inherited lifecycle test remains disabled.
Independent review passed with recorded limitations. [Qualification evidence](SPACK_QUALIFICATION_2026-10-30.md)
states the exact LLVM20/SDK26.5/macOS27 realization and preserves initial failures.
Earlier AppleClang/Homebrew checks remain supplemental. Integration exposed a
Ninja dependency defect: a commit change could refresh the version header but
leave the binary stale for one build. The closure declares the header producer
and runs the existing regression with the actual build generator. This changes
build provenance, not scientific execution. Exact source and final closure
executable identities remain separately bound in their evidence packets.

## Current handoff behavior and qualification

The handoff preserves established correction signs and User/Paddle metadata,
accepts constant and bracketed pointing inputs, and publishes one discoverable
three-array pointing table only when all final fits and metadata qualify. It
reuses the final fits rather than fitting again. Missing metadata or a failed
array withholds the whole table while preserving valid maps. Publication/I/O
failures propagate to the caller.

Uncertainties remain unavailable (`NaN`), and the actual TolProj reader rejects
these tables for flux calibration. Nonzero already-applied POINT corrections
also withhold the table to prevent double application. Old constant-offset saved
CAL receipts remain compatible; old variable-offset receipts without a declared
timing convention require fresh owner preparation. This integration regenerates
no saved products and changes no frozen trial runtime.

Supported candidate qualification uses the existing isolated Mac Spack graph and
a separate `build/spack-pointing-handoff-20261031` directory. Its exact source,
executable/version, dependency identity, tests and review are bound in the external
integration packet named by the acceptance record. The old `build/spack-native`
executable remains preserved at its earlier qualified source. Native Spack and
synthetic consumer checks do not qualify a scientific observing campaign.

## Application and release boundaries

Configured POINT uses the explicit Python/TolProj launcher and uniform v1 or
weighted v2 profile. The ordinary native `citlali` development entry is a separate
explicit request interface; its omitted terminal still defaults to PTC. Neither
interface silently selects the other's scientific route.

The collaborator release target remains POINT and SCIENCE on a1100, a1400 and
a2000 through TolProj configuration, validation and guarded submission, with
TolTECA preparing and launching the selected runtime. Grant supplies beammap/APT
products. Beammap production and OOF remain outside that release target.

| Acceptance area | Current disposition |
| --- | --- |
| Local application integration | Owner-approved reviewed development baseline |
| Configured POINT engineering | Implemented and synthetically tested; scientific assessment remains in the pointing workstream |
| Pointing-table handoff | Correction compatibility and guarded astrometry publication included; flux uncertainty/eligibility and corrected-POINT table conversion remain held |
| Pointing-derived calibration consumed by SCIENCE | Flux policy, downstream connection and owner acceptance still required |
| All-array SCIENCE and genuine multi-observation coadds | Required release milestone; not established by POINT checks |
| Downstream products and consumers | Product/units/layout qualification still required |
| Build and publication | Metadata application `012cc7adc` passed bounded owner-run Mac Spack and representative gates; receipt `8ed25efb4` passed hosted Python 3.11/3.13 checks. Launch/deployment work is deferred; Unity and release/export qualification remain separate |
| Production | No new authorization from integration or passing local tests |

General v2 defaults remain 1 arcsec / coverage 0.1 / M10. The frozen trials used
2 arcsec / 0.15 / M10; prospective M5 diagnostics require their own coherent
preparation. The retained optical-response minimum is tunable 0.10. Integration
changes none of these policies and launches no reduction.

## Scientific questions still open

These are the boundaries left open by the integrated records reviewed here,
not a claim that all scientific work is unvalidated. Ongoing pointing assessment
keeps its own owner and scope; any later acceptance should be reconciled by its
exact evidence and decision rather than inferred from a green GitHub result.
The [approved handoff scope](POINTING_HANDOFF_INTEGRATION_2026-10-31.md#what-remains-after-this-integration)
remains the source for the handoff and SCIENCE holds below.

| Scientific use or question | Existing evidence or restriction | What remains to be decided or demonstrated |
| --- | --- | --- |
| Configured POINT: compact-source measurement versus broad-source recovery | The [five-case saved assessment](../validation/weighted_point_recovery_assessment_2026-10-30/REPORT.md) supports near-unity compact-source response but incomplete shoulder recovery, particularly a2000; its numbers are descriptive | Owner-scoped acceptance for the intended source class and outputs, including which recovery, shape/background and iteration-stability evidence matters; no new threshold is selected here |
| Source feedback and wings | The [shoulder audit](../validation/point_shoulder_feedback_audit_2026-10-30/REPORT.md) found incomplete wing protection a leading explanation, with loss also inside a2000's mask | A causal policy choice remains open; the evidence does not prove enlarging the mask alone fixes it, and authorizes neither lower thresholds nor more iterations |
| Pointing tables used for flux calibration | The integrated handoff leaves uncertainties unavailable (`NaN`) and flux eligibility false; the pinned downstream reader rejects those tables for flux calibration | Approved uncertainty/calibration eligibility policy and its validation; a conditional fit error is not automatically a calibration uncertainty |
| Tables from already-corrected POINT measurements | Nonzero applied POINT corrections withhold the table to avoid double application | Reviewed residual-to-measurement convention and demonstration against the established correction consumer |
| Current POINT-to-SCIENCE chain and real multi-observation coadds | Historical SCIENCE evidence exists, but the integrated handoff does not finish the current connected pipeline | Separate scientific disposition of source/training and product scope, calibration propagation, celestial mapping and genuine coadds; later bounded implementation/qualification as needed |
| Downstream interpretation and production use | Current contracts and scoped evidence do not establish every downstream consumer or new operational use | Product meaning, units/layout and consumer qualification for the proposed use, followed by the owner's explicit acceptance; no production expansion is granted here |

A concrete example helps distinguish these statements. In the frozen 152418
configured-POINT trial at `d0d3eeb7981975a2f43f1a55878668410aa6c20b`, a2000's
SHOULDER projection gain was **79.96% at M5 and 84.37% at M10**. That is a map
projection onto the known post-CAL injected raster on a fixed 40-arcsec disk,
**not integrated flux or absolute calibration accuracy**. The audit supports an
unresolved broad-source response question; it does not diagnose telescope optics,
real M1 loss or faint-SCIENCE performance. The positive compact-source result and
the broad-source limitation must both remain visible.

The next scientific-only step is to reconcile the existing pointing review into
an owner-facing acceptance scorecard: name the intended use, associate each
claim with saved evidence and its limitations, and identify the decisions still
needed. Start with compact POINT versus broad-source recovery, in coordination
with the ongoing pointing work. This is a proposed review sequence, not a new
contract, pass threshold, algorithm change or request to launch anything.
Launch/deployment remains deferred; no new observation, refit or reduction is
required merely to clarify these existing results.

## Evidence and ongoing maintenance

[Engineering](governance/ENGINEERING_GOVERNANCE.md),
[successor](governance/TIMESTREAM_SUCCESSOR_GOVERNANCE.md), and
[review](governance/REVIEW_AND_CONFORMANCE.md) governance retain their exact
accepted sources and digests in the integration ledger. This integration
incorporates the existing September 30 owner amendment without rewriting it.
Historical scientific router statuses and accepted-run ledgers retain their
original scope; a development integration does not relabel them as new science.

The [documentation guide](README.md) separates user guidance, architecture,
contracts and historical evidence. Keep concise summaries/manifests in Git and
retrievable bulk evidence in its recorded artifact location. Existing bundles,
recovery refs and sealed packets remain intact. The dated
[cleanup](REPOSITORY_CLEANUP_PROPOSAL_2026-10-29.md),
[working-folder consolidation](REPOSITORY_CONSOLIDATION_2026-10-30.md), and
[branch consolidation](BRANCH_CONSOLIDATION_2026-10-30.md) records describe their
own checkpoints, not live counts. Some dated ledger links retain temporary
report paths that are no longer present; current integration evidence is bound
to the sealed packets, and older claims require their named evidence to be
recovered before reuse. New cleanup still requires an exact approved batch with
recovery verification.
