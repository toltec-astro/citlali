#!/usr/bin/env bash
# Source reconstruction only. Does not build, install, fetch, or process any observations.
set -euo pipefail
if (( $# != 5 )); then
    echo 'Usage: bash prepare_sources.sh NEW_DIRECTORY TOLTECA_GIT TOLLAN_GIT KIDSCPP_GIT TULA_GIT' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd -P)
python=${PYTHON:-"$HOME/tolteca/bin/python"}
check_sums() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 -c "$@"
    else
        sha256sum -c "$@"
    fi
}
(cd "$here" && check_sums campaign.sha256 && check_sums support.sha256)
tolteca=77740e04f0892ada6d24b0d307b8f0bddf554240
tollan=eb4f1739f6dbf6572de8fd21c895a716b9552fcc
kids=1f04c1a1751e6f49f4203dc84f2a2e4e7e601d56
tula=c688da001854d95fc917f3bf5b6d0fe5e54b671d
git -C "$2" cat-file -e "$tolteca^{commit}"
git -C "$3" cat-file -e "$tollan^{commit}"
git -C "$4" cat-file -e "$kids^{commit}"
git -C "$5" cat-file -e "$tula^{commit}"
mkdir "$1"
dest=$(cd "$1" && pwd -P)
mkdir "$dest"/{release,joint,scalar}
cp "$here"/support/{revision.txt,v3_pole_cost_native.py,tune_bounds.py} "$dest/release/"
parts=(src pyproject.toml README.md LICENSE MANIFEST.in)
git -C "$2" archive --prefix=tolteca/ "$tolteca" "${parts[@]}" examples/tune_model_comparison | tar -xf - -C "$dest/release"
git -C "$3" archive --prefix=tollan/ "$tollan" "${parts[@]}" | tar -xf - -C "$dest/release"
(
    cd "$dest/release"
    check_sums - <<'HASHES'
8da67227808d772dc6027a9810aa133d9a7c9cad01a33dadbac54c18745e8cba  tolteca/examples/tune_model_comparison/handoff/run_observation.py
e618b55dfe342253faf91b0dc7371bd3b0aed5d7832a0f411c2c4f2239b3a246  tolteca/examples/tune_model_comparison/fit.yaml
HASHES
)
for lane in scalar joint; do
    git -C "$4" archive --prefix=kidscpp/ "$kids" include src/kids | tar -xf - -C "$dest/$lane"
    git -C "$5" archive --prefix=tula/ "$tula" include | tar -xf - -C "$dest/$lane"
    cp "$here"/native/{CMakeLists.txt,v3_checked_binding.h} "$dest/$lane/"
done
cp "$here/native/v3_qa_pair_packets.cpp" "$dest/scalar/"
(cd "$dest/scalar" && "$python" -B "$here/native/instrument.py")
cp "$here/front/continuous.cpp" "$dest/joint/v3_qa_pair_packets.cpp"
(
    cd "$dest/joint"
    "$python" -B "$here/front/prepare.py"
    check_sums "$here/generated.sha256"
)
echo "Prepared $dest. No binaries built or observations run."
