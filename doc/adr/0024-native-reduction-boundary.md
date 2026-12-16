# 0024 · Citlali owns the reduction in C++

Owner direction, 16 December 2026. Applies to all Citlali reduction modes.

## Why

Configured POINT currently uses Python to decide which measured pixels
re-enter the next native cleaning pass and whether to issue a pointing table.
SCIENCE shares that coordinator and uses Python to combine maps. Reproducing
these reductions requires matching multiple runtimes and tracking scientific
state across files and processes. A standalone executable gives the operator
one version to identify and gives each calculation one accountable owner.

## Rule

Given a resolved configuration and its declared inputs, Citlali must be able
to complete the reduction with a native C++ executable and its native library
dependencies, without a Python interpreter, embedded runtime or callback.
Native stages own input verification, timing, sample selection, flags, masks,
cleaning, weights, mapping, fits, noise estimates, feedback, convergence,
coaddition, eligibility, required products, provenance and failure status.
The session owns sequencing and lifetimes. Scientific policy belongs in the
relevant stage. Pass typed data in memory between stages of the ordinary
observation. Preserve explicit restart and diagnostic products when requested.

TolProj and TolTECA may select observations and calibrations, produce
independently identified inputs such as V3 tune fits or matched APTs, render
configuration and launch the program. Python may analyze products, run
independent checks and plot results. An undeclared preprocessor that adjusts
samples, applies a scientific cut or selects the next iteration is part of the
reduction and must move inside the boundary. Python must never be required to
turn a partial native result into a published science product.

## Migration and evidence

Keep existing mixed paths available as explicit controls. New production
science decisions belong in C++. First reproduce final POINT measurements on
fixed maps, then compare feedback models before closing the loop. Preserve
native network time, support, frames, units, decision reasons and required
output failures. A language port cannot authorize a change of method.

Before retiring a reference path, demonstrate a standalone run without Python,
then test the real external launcher and downstream reader. Compare discrete
decisions exactly and agree numerical tolerances before evaluating the new
implementation. Record runtime and memory separately from scientific parity.
Only a later explicit architecture decision can relax this boundary.
