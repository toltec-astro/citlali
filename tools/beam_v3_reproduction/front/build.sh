#!/usr/bin/env bash
# Private exporter only. Never rebuild or change the archived executable.
set -euo pipefail
packet=$1
pilot="$2/pilot-137573"
parent=/work/toltec/wilson/citlali/neptune-157335-standard-v3/run-x3Co4o1j
tracking=/work/toltec/wilson/citlali/neptune-157335-array-tracking/run-mb1wpTua
(cd "$parent"; echo '101a06f29b1916212fab2fbf8f004f2c123fbd33c64497c955881320928354a8  packet.sha256' | sha256sum --quiet -c -; sha256sum --quiet -c packet.sha256)
for lib in kidscpp tula; do tar -xf "$parent/$lib.tar"; done
cp "$parent/CMakeLists.txt" "$tracking/v3_checked_binding.h" .
cp "$packet/continuous.cpp" v3_qa_pair_packets.cpp
sha256sum -c - <<'SUMS'
7cc26e0f30dab0dc5386365de1092f1eb704543a3622a455b2cf3939182230a8  v3_checked_binding.h
8f4c90f047487dc9930319abe7c0de75d655cf2b9459a2d07446ec5205832d6d  kidscpp/src/kids/reduce/joint.cpp
SUMS
/usr/bin/python3.12 -B "$packet/prepare.py"
sha256sum kidscpp/include/kids/{reduce/timestream,model/joint}.h v3_qa_pair_packets.cpp fast.h plan.h > candidate.sha256
workspace="$pilot/horizontal-point-trial/workspace"
wrapper="$pilot/window-support-trial/run-085d9c1d51496ad0/with-spack.sh"
export SPACK_PYTHON=/usr/bin/python3.12
export SPACK_USER_CACHE_PATH="$workspace/spack-cache/nuefnc6fkaul2m5x7l2x6qbblvsxezoe"
[[ -s $SPACK_USER_CACHE_PATH/origin.json ]]
(
    exec 8>"$workspace/writer.lock"
    flock 8
    bash "$wrapper" bash -c '
        set -euo pipefail
        cmake -S . -B native-build -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release
        cmake --build native-build --target v3-packets -j 6
    '
)
sha256sum native-build/v3-packets >> candidate.sha256
