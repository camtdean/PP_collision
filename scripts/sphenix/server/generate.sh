#!/usr/bin/env bash
# TPCpp-10M-like events on the sPHENIX software (RELEASE; default ana.435, macros 661f781, as TPCpp-10M): Pythia8 Detroit minimum-bias pp at
# 200 GeV, full sPHENIX Geant4 simulation and reconstruction (PHSimpleVertexFinder), SpacepointDumper's ROOT file.
#   server/generate.sh <work dir> [events (1000)] [output (<work dir>/spacepoints.root)] [seed (/dev/urandom)]
# Self-contained: this folder (scripts/sphenix/server) is all the sPHENIX server needs. Prepare: the macros at the
# pinned commit in <work dir>/macros, the patched macro <work dir>/Fun4All_TPCpp.C, SpacepointDumper built into
# <work dir>/install. Run: the macro in its own <work dir>/run/<output name>.XXXXXX. ana.435 is an SL7 build (gcc-12.1.0), so its build
# and run are inside the SL7 container (SL7_IMAGE, default below). Any other RELEASE (e.g. ana.595) is an AlmaLinux 9 one,
# run as it is, with the macros at MACROS_COMMIT (default below) and the poly seeder; one work dir per release. TPCPP_STEP=prepare|run does one step only
# (condor.sh: prepare once, then many runs). PP_MODE=1 at the prepare step: patch_macro.py --pp_mode.
# Then, where uproot and mmap_ninja are installed:
#   python scripts/sphenix/spacepoints_to_dataset.py --in <output> [...] --out <data_root> --split test
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mkdir -p "$1" && cd "$1" && pwd)
EVENTS=${2:-1000}
OUTPUT=$(realpath -m "${3:-$WORK/spacepoints.root}")
SEED=${4:-}
STEP=${TPCPP_STEP:-all}
RELEASE=${RELEASE:-ana.435}
SL7_IMAGE=${SL7_IMAGE:-/cvmfs/sphenix.sdcc.bnl.gov/singularity/rhic_sl7.sif}
if [[ $RELEASE == ana.435 ]]; then
    MACROS_COMMIT=${MACROS_COMMIT:-661f781db23352a3fa72055ce7dbf1a0ee1c2167}
    ANA_SETUP=/cvmfs/sphenix.sdcc.bnl.gov/gcc-12.1.0/opt/sphenix/core/bin
else
    MACROS_COMMIT=${MACROS_COMMIT:-32d9270865f082d63d0a0648b7f164e1ef881971}   # master, 2026-12-31
    ANA_SETUP=/cvmfs/sphenix.sdcc.bnl.gov/alma9.2-gcc-14.2.0/opt/sphenix/core/bin
fi

if [[ ${TPCPP_IN_SL7:-} != 1 && $STEP != run ]]; then
    [[ -d $WORK/macros ]] || git clone -q https://github.com/sPHENIX-Collaboration/macros.git "$WORK/macros"
    git -C "$WORK/macros" checkout -q "$MACROS_COMMIT"
    python3 "$HERE/patch_macro.py" "$WORK/macros/detectors/sPHENIX/Fun4All_G4_sPHENIX.C" "$WORK/Fun4All_TPCpp.C" \
        ${PP_MODE:+--pp_mode}
fi
if [[ $RELEASE == ana.435 && ${TPCPP_IN_SL7:-} != 1 ]]; then
    [[ -f $SL7_IMAGE ]] || { echo "no SL7 image at $SL7_IMAGE (set SL7_IMAGE; see ls /cvmfs/sphenix.sdcc.bnl.gov/singularity)" >&2; exit 1; }
    binds=$(printf '%s\n' /cvmfs "$WORK" "$HERE" "$(dirname "$OUTPUT")" | sort -u | paste -sd, -)
    exec env TPCPP_IN_SL7=1 TPCPP_STEP="$STEP" singularity exec --bind "$binds" "$SL7_IMAGE" \
        bash "$HERE/generate.sh" "$WORK" "$EVENTS" "$OUTPUT" "$SEED"
fi

# the release (ana.435: now in the SL7 container), SpacepointDumper (when its source or the release changed), the run
set +u
source "$ANA_SETUP/sphenix_setup.sh" -n "$RELEASE"
set -u
[[ $OFFLINE_MAIN == *"$RELEASE" ]] || { echo "OFFLINE_MAIN=$OFFLINE_MAIN is not $RELEASE" >&2; exit 1; }
src=$HERE/SpacepointDumper
stamp="$OFFLINE_MAIN $(cat "$src"/*.cc "$src"/*.h "$src"/configure.ac "$src"/Makefile.am "$src"/autogen.sh | md5sum | cut -d' ' -f1)"
if [[ $(cat "$WORK/install/built_with" 2>/dev/null) != "$stamp" ]]; then
    [[ $STEP != run ]] || { echo "SpacepointDumper in $WORK/install is missing or stale: run TPCPP_STEP=prepare first" >&2; exit 1; }
    rm -rf "$WORK/build" "$WORK/install"
    mkdir -p "$WORK/build/source"
    cp "$src"/*.cc "$src"/*.h "$src"/configure.ac "$src"/Makefile.am "$src"/autogen.sh "$WORK/build/source"
    (cd "$WORK/build" && sh source/autogen.sh --prefix="$WORK/install" && make -j4 install)
    echo "$stamp" > "$WORK/install/built_with"
fi
[[ $STEP != prepare ]] || exit 0

set +u
source "$ANA_SETUP/setup_local.sh" "$WORK/install"
set -u
export ROOT_INCLUDE_PATH=$WORK/macros/detectors/sPHENIX:$WORK/macros/common:${ROOT_INCLUDE_PATH:-}
[[ -z $SEED ]] || export TPCPP_SEED=$SEED

# own directory per run: the macro writes its side files beside its plain-name outputFile
name=$(basename "$OUTPUT" .root)
mkdir -p "$WORK/run"
cd "$(mktemp -d "$WORK/run/$name.XXXXXX")"
root -b -q "$WORK/Fun4All_TPCpp.C($EVENTS, \"\", \"$name.root\")"   # (nEvents, inputFile (unused), outputFile)
mv "$name.root" "$OUTPUT"
echo "wrote $OUTPUT"
