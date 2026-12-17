# Citlali Refactor Agent Guide

## Citlali execution ownership — owner directive 2026-11-01

For Citlali/citlali-refactor work in any checkout or worktree, Grant executes
all builds, tests, executable probes, benchmarks, scientific reductions and
validation runners, on this Mac as well as Unity. Codex prepares code, tests,
exact run commands and reviews owner-produced logs; it must not launch those
commands itself, through a background process, a wrapper or a subagent.
A request to “validate”, “run the checks” or “complete qualification” means
prepare the owner-run steps and assess their results, unless Grant explicitly
changes this execution boundary for the named command in the current task.
File inspection/editing, Git inspection and authorized commits, and static
review remain permitted. Do not disguise execution as an inspection or probe.
State the execution owner in preflight and every delegated review. Report
unexecuted gates as pending; never infer a pass or integrate from preparation.
No direct Unity access or GitHub push is authorized by this rule.

## Citlali-refactor native network time — owner directive 2026-11-29

Apply [Native network time](doc/SCIENTIFIC_CONVENTIONS.md#native-network-time)
to all modes, including pinned binaries, bridges, saved timestream replays and
standalone diagnostics. Before staging new science, identify the executable,
mode and actual path from network sample to telescope pointing. Cite the
consumer-level timing check for that path. A run to qualify a changed path
must be identified as such and exercise distinct network sample phases with
moving pointing. Treat shared-tick or unverified pointing as ineligible for
new native-time science. Label historical shared-grid comparisons explicitly.

## Global UTC second reconciliation — 2026-12-12

Use the [shared clock decision](doc/GLOBAL_CLOCK_RECONCILIATION_2026-12-12.md)
once per acquisition, before overlap or scan assignment, across POINT, BEAM
and SCIENCE. Preserve its evidence through handoffs. Never use packet arrival
time as pointing time or infer a shift from network start order. Keep
fractional pointing delays separate. Identify historical unreconciled clocks
and qualify any rebuilt or ported consumer before scientific use.

## Unity working directories — owner directive 2026-11-17

Place new TolTEC work on Unity in the relevant commissioning directory, the
designated Citlali refactor build directory, or a task directory under
`/work/toltec/wilson`. The top level of `/work/toltec` is shared collaboration
storage. Name the write root before staging a packet. Route transfers, Slurm
working directories and logs, build products, temporary files, caches, science
outputs, and receipts to the approved location. Apply temporary-file settings
inside each Slurm step. Read shared inputs, tested binaries, and comparison
controls in place. Using node-local `/tmp` requires Grant's explicit approval.

## Governance Preflight

Before planning or editing governed work, read
`doc/governance/ENGINEERING_GOVERNANCE.md` and report it in the task
preflight. For Timestream Successor work, also read and report
`doc/governance/TIMESTREAM_SUCCESSOR_GOVERNANCE.md`. Read
`doc/governance/REVIEW_AND_CONFORMANCE.md` before selecting gates, requesting
review, or closing the work. These documents are normative only after their
accepted exact commit and digests are recorded on canonical integration
authority; candidate copies do not govern merely because a branch contains
them.

Do not use a checked-in `AGENTS.override.md` to weaken repository governance.
Adding or changing one requires an explicit governance amendment.

Read these documents before making architectural changes:

1. `doc/REFACTOR_STATUS.md` - current phase, gates, and next actions.
2. `doc/APPLICATION_BASELINES.md` - named application and contract landmarks
   with separate integration, conformance, build-environment, validation, and
   production axes.
3. `doc/WP7_TIMESTREAM_SUCCESSOR_PROGRAM.md` and
   `validation/wp7_timestream_successor_authority.json` - active WP-7.1
   canonical-reconciliation gates and exact scientific/implementation
   authority binding.
4. `doc/PHASE5_PREPARATION_AND_INTEGRATION_PLAN_2026-07-16.md` - active
   compilation-independent closeout lane and final-candidate discipline.
5. `doc/TOLTECA_BUILD_INTEGRATION_REQUIREMENTS_2026-07-23.md` - required
   outcomes and evidence for the build/integration review.
6. `doc/TOLTECA_SPACK_BUILD_INTEGRATION_REVIEW_2026-07-31.md` - active Spack
   evidence, Adapt decision, compatibility gaps, and bounded integration path.
7. `doc/TOLTECA_BUILD_INTEGRATION_REVIEW_2026-07-26.md` - historical Conan 2
   review superseded for package-manager selection.
8. `doc/PHASE4_1_TOLTECA_CONFIG_STRUCTURE_PLAN_2026-07-16.md` - completed
   four-mode numbered-YAML authoring work and gates.
9. `doc/PHASE4_2_TECHNIQUE_PERFORMANCE_REVIEW_PLAN_2026-07-16.md` - completed
   whole-code review rubric, evidence labels, priorities, and stop rules.
10. `doc/ARCHITECTURE.md` - active components, ownership, dependencies,
   compatibility boundaries, and extension rules.
11. `doc/SCIENTIFIC_CONVENTIONS.md` - identities, units, frames, validity, and
   validation routing.
12. `doc/RETAINED_DEBT.md` - deliberate limitations, owners, triggers, and exit
   conditions.
13. `handoff/EXTERNAL_REFACTOR_ARCHITECTURE_REVIEW_2026-07-10.md` - adopted
   independent review and completion criteria.
14. `doc/STRUCTURAL_REFACTOR_PLAN_2026-06-29.md` - original goals and history.

The living status document governs sequencing when these documents differ.
Durable architecture decisions are indexed in `doc/adr/README.md`.

## Active successor development authority

For authorized successor objectives, follow the standing owner amendment in
`doc/governance/TIMESTREAM_SUCCESSOR_GOVERNANCE.md` (2026-09-30).
It supersedes conflicting historical task-specific evidence-only/no-repair and
blanket scratch-preservation language within its stated scope. It does not
change scientific contracts or authorize production, pushes, or unrelated work.

## Scientific Contract Packages

Before beginning any new scientific-contract package, read and follow
`doc/scientific_contracts/README.md`. Every package must start with the
charter-linked **Program adherence and prior-work recovery** section and a
reviewed `PRIOR_WORK.md` record. Use
`doc/scientific_contracts/PRIOR_WORK_REGISTRY.md` as the discovery seed,
search for later package-specific material, and disposition recovered work as
adopt, cite, abstract, supersede, defer, or exclude.

Do not commission fresh scientific derivation until the recovery record and
sanitized Scope Brief identify what is already authoritative, what may enter
the implementation-blind author packet, what must remain outside it, and what
genuinely new scientific work remains. Historical implementation, audit,
repair, re-audit, and validation material may inform Stage A scope but is not
scientific authority and must not leak into Stage B authorship.

## Current Direction

Start with `doc/CURRENT_STATE.md` for the integrated development baseline,
ongoing pointing work and release boundaries. Owner-approved local integration
of application `44171fd3a6ba5924f8f4dba0324defe0922c597d` is recorded in
`validation/mainline_integration_2026-10-30/OWNER_ACCEPTANCE.json` and
`doc/INTEGRATION_LEDGER.md`. The earlier engineering record remains historical
scope/evidence; scientific assessment stays in the pointing workstream.
This completed integration grants no authority for later integrations, pushes,
reductions, frozen-runtime changes or destructive cleanup.

The refactor follows the roadmap in `doc/REFACTOR_STATUS.md`. Project-owner
additions Phase 4.1 and Phase 4.2 are complete. The accepted four-mode TolTECA
numbered-config kits remain opt-in through TolPROJ's `--refactor` path, and the
whole-code review's untriggered optimization candidates remain governed by the
retained-debt register. The successor implementation uses Spack and the
project retains the bounded **Adapt** path. `citlali-validation/v2`, the most
recent owner-accepted end-to-end operational/application validation, was built
and run under the accepted Unity `unity-gcc13` Spack realization.
Reproduction or extension of that application generation defaults to Spack.
The established non-Spack build remains compatibility and supplemental
smoke-test infrastructure, not a substitute for the Spack-backed V2 evidence.
Conan is historical or explicitly owner-authorized bounded compatibility
infrastructure only; do not add or repair Conan machinery without such a work
order. Keep build-environment work separate from scientific/application
changes and do not combine it with numerical algorithm changes. Open-ended
header subdivision remains paused.

Do not broaden mature RTC, PTC, JINC, or Wiener-filter algorithms while fixing
their contracts. Preserve numerical behavior unless a change is named,
measured, and recorded as intentional.

Historical August 31 checkpoint (later bounded work is routed above):
the WP-7.1 successor was in G4 reviewed replay after the project owner accepted
the committed G0--G3 governance package and explicitly resumed application
work on 2026-08-31. The owner subsequently accepted and integrated bounded D2
evidence-tooling unit `WP7-REPLAY-001` at exact commit `f8ba732bc...`. At that checkpoint no WP-7
application work order remained active. Preserve the divergent lane and its
uncommitted producer prototype; that prototype is not an immutable source
identity and remains unauthorized. Do not begin a producer, prefilter,
residual, factor-selection, filter-design, downsampling, or route-wiring unit
until its exact bounded proposal receives owner review. Scientific-contract
and mapspace-contract authoring may continue under the contract-library
package index, but contract work does not silently edit the application tree.

## Architectural Rules

- Follow [ADR 0025](doc/adr/0025-shared-scientific-operations.md). Every
  scientific operation used by multiple modes has one implementation owner.
  Declare mode differences in effective plans, explain the science, and
  include regression tests at each consumer. Audit all three modes when
  changing a shared operation.

- Keep Citlali reductions self-contained in C++ from resolved inputs to
  required products. Python may prepare declared inputs, launch Citlali and
  independently assess outputs. Keep scientific decisions inside the native
  stages. Existing mixed routes are migration references. See
  [ADR 0024](doc/adr/0024-native-reduction-boundary.md).

- YAML is accepted at the application boundary, not throughout core logic.
- Requested config, effective plans, and realized observation state are
  distinct objects.
- Each migrated fact has one authority and, when needed, a one-way legacy
  adapter. Do not add bidirectional typed/legacy synchronization.
- Required output failures propagate to the CLI. Library code does not call
  `exit()` and does not log-and-forget required failures.
- Reduction, observation, and scan state have explicit lifecycle owners. Do
  not add process-lifetime statics or singletons.
- Treat the current `Engine` as a compatibility boundary. Do not add new
  cross-cutting public state to it.
- New interfaces state scientific identity, units, coordinate frame, shape,
  indexing, and missing/non-finite policy where applicable.
- Public headers must compile in isolation. Context-dependent implementation
  fragments remain private or are grouped behind a coherent interface.
- Optimize hot paths only from measurements. Keep allocations and virtual
  dispatch out of established inner loops unless evidence justifies them.
- Validation must cover the behavior touched. A successful run has zero
  unexpected error-level messages.
- R integration remains structure-only until its measured-channel contract is
  explicitly approved.

## Working Protocol

- When adding or revisiting a quality cut in POINT, SCIENCE or BEAM, follow
  [Qualifying scientific checks on archive observations](doc/REDUCTION_ROBUSTNESS.md).
  Run a proposed scientific veto in reporting mode first. Track useful products
  lost as well as bad products caught, and trace each exclusion to the stage
  that made it. Integrity failures still stop the affected calculation.
- Use the [incremental builder](spack/README.md#incremental-development-builds)
  by default for all development modes, including Unity qualification retries.
- Keep verbose mode and all optional high-volume diagnostic output off by
  default in every reduction mode. Enable only the output needed for a specific
  investigation. When preparing a run or retry from a template or saved YAML,
  check the effective settings for inherited opt-ins. For [configured POINT](doc/CONFIGURED_POINT_PIPELINE.md),
  these include `runtime.verbose` and `successor.products.retain_intermediates`.
  Ordinary runs still publish required science products, warnings, errors,
  provenance receipts, and compact detector-exclusion records.
- Use `$HOME/tolteca/bin/python` for Python.
- Owner-run local build command (Codex must not execute):

  `cmake --build build --target citlali_cli -j 8`

- The build refreshes `citlali_config/gitversion.h` from the current Git
  checkout before compiling. After changing commits, verify that
  `build/bin/citlali --version` reports the same short revision as
  `git rev-parse --short HEAD`; treat a mismatch as a failed build and do not
  use that executable for validation or reduction provenance.

- Owner-run config gate (Codex must not execute):

  `$HOME/tolteca/bin/python tools/config/run_config_preflight.py --require-all`

- Prepare focused tests for the owner to run. CTest, baseline-tool tests, and
  the full config preflight are active gates; skipped required data is not a
  successful validation.
- Classify a test from the local fallback/ad hoc dependency realization as
  supplemental compilation or regression evidence. It does not reproduce the
  accepted Spack-backed V2 campaign unless an authoritative record explicitly
  binds it to that environment and evidence.
- The user performs all local and Unity builds, tests and reductions. Do not attempt to use Unity.
- Do not push. The user performs all GitHub pushes. When a push is needed,
  provide the exact non-force command with the repository supplied as a full
  absolute argument path using `git -C /absolute/repository/path push ...`, so
  the user can run it from any directory; do not execute it.
- Leave unrelated dirty files unchanged.
- Commit coherent prepared candidates after static review, clearly marking runtime
  gates pending owner execution; do not create commits only
  to satisfy a numerical cadence.
- Update `doc/REFACTOR_STATUS.md` when a phase gate, governing decision, or
  validated snapshot changes. Use dated handoff notes when needed to preserve
  detailed continuity.
