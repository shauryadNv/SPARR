#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the NVIDIA License.
# See the LICENSE file in the repository root for the full license text.
#
# Build the Pilot library as <repo>/.pilot/libpilot.so, inside the SPARR image
# so it matches the container's toolchain. The Pilot source stays where it is;
# nothing from it is copied into this repository.
#
#   tools/build_pilot.sh ~/workspaces/pilot
set -euo pipefail

fail() { echo "build_pilot: $*" >&2; exit 1; }

[[ $# -eq 1 ]] || fail "usage: ${0##*/} <pilot checkout>"
PILOT=$(cd -- "$1" && pwd) || fail "no such directory: $1"
[[ -f ${PILOT}/pilot/CMakeLists.txt && -f ${PILOT}/pilot/include/pilot/pilot.h ]] ||
  fail "${PILOT} is not a Pilot checkout (pilot/CMakeLists.txt missing)"
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
IMAGE=${SPARR_PHASE2_IMAGE_TAG:-sparr-phase2:latest}
OUT=${REPO}/.pilot
mkdir -p "${OUT}"

docker run --rm --cpus "${SPARR_PILOT_BUILD_CPUS:-2}" \
  --user "$(id -u):$(id -g)" --env HOME=/tmp --entrypoint bash \
  --volume "${PILOT}/pilot:/pilot:ro" --volume "${OUT}:/out" "${IMAGE}" -c '
    set -euo pipefail
    cmake -S /pilot -B /tmp/build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF >/dev/null
    cmake --build /tmp/build --target pilot --parallel 2 >/dev/null
    g++ -shared -o /out/libpilot.so \
      -Wl,--whole-archive /tmp/build/libpilot.a -Wl,--no-whole-archive'

git -C "${PILOT}" rev-parse HEAD >"${OUT}/PILOT_COMMIT" 2>/dev/null || true
echo "built ${OUT}/libpilot.so (Pilot $(cat "${OUT}/PILOT_COMMIT" 2>/dev/null || echo unknown))"
