#!/bin/bash
# Fetch the simdjson single-header amalgamation (Apache-2.0) used as the
# reference/comparison parser. Pinned to one release so results are reproducible.
set -euo pipefail
VER="${1:-v5.0.5}"
DIR="$(cd "$(dirname "$0")/.." && pwd)/third_party"
BASE="https://raw.githubusercontent.com/simdjson/simdjson/$VER"
mkdir -p "$DIR"
curl -fsSL "$BASE/singleheader/simdjson.h"   -o "$DIR/simdjson.h"
curl -fsSL "$BASE/singleheader/simdjson.cpp" -o "$DIR/simdjson.cpp"
curl -fsSL "$BASE/LICENSE" -o "$DIR/LICENSE-simdjson"
echo "$VER" > "$DIR/VERSION"
(cd "$DIR" && sha256sum simdjson.h simdjson.cpp > SHA256SUMS)
echo "fetched simdjson $VER into $DIR"
