#!/bin/bash
# Owner-run synthetic checks in the configured Mac development worktree.
set -euo pipefail
cd "$(dirname "$0")/../.."
b=build/spack-citlali-dev
envdir="${CITLALI_PCA_SPACK_ENV:-$HOME/.codex/worktrees/global-clock-20261212/citlali-refactor/spack/environments/citlali-macos-llvm20}"
export PATH="$HOME/tolteca/bin:$PATH" SPACK_PYTHON="$HOME/tolteca/bin/python"
export SDKROOT="${SDKROOT:-/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p build/logs
log=$(mktemp -d "$PWD/build/logs/beam-pca.XXXXXXXX")
echo "PCA results in $log"
git rev-parse HEAD | tee "$log/revision"
git status --short | tee "$log/worktree"
"$HOME/GitHub/spack/bin/spack" -e "$envdir" build-env citlali -- \
    cmake --build "$b" -j6 --target citlali_ptc_numerics_test citlali_ptc_inverse_noise_test \
    >"$log/build.log" 2>&1 || { tail -60 "$log/build.log"; exit 1; }
header="$b/generated/citlali_config/gitversion.h"
grep -F "#define CITLALI_GIT_REVISION \"$(git rev-parse --short HEAD)\"" "$header" | tee "$log/version"
"$b/tests/citlali_ptc_numerics_test" | tee "$log/numerics.log"
"$b/tests/citlali_ptc_inverse_noise_test" | tee "$log/inverse.log"
"$b/tests/citlali_ptc_numerics_test" --gtest_also_run_disabled_tests \
    --gtest_filter=PtcNumerics.DISABLED_DetectorPcaTiming | tee "$log/timing.log"
[[ $(grep -c '^input_modes=' "$log/timing.log") -eq 30 ]]
echo "Saved synthetic PCA comparison in $log"
