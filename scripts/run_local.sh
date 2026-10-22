#!/bin/bash
# End-to-end local reproduction: build, data, tests, benchmarks, report.
#   scripts/run_local.sh            # full campaign (256 MB datasets, 5 repeats)
#   scripts/run_local.sh --quick    # 16 MB datasets, 2 repeats (a few minutes)
set -euo pipefail
cd "$(dirname "$0")/.."
PRESET=full; SIZE=256; PYARGS=""
if [[ "${1:-}" == "--quick" ]]; then PRESET=quick; SIZE=16; PYARGS="--quick"; fi
echo "== build"; make -j"$(nproc)" all
echo "== data ($SIZE MB per workload)"; python3 tools/gen_ndjson.py --all --size-mb "$SIZE" --out data
echo "== C++ tests"; ./test_parser --data data
echo "== python extension"; make python
echo "== python tests"; FASTJSON_DATA=data python3 -m pytest -q tests/test_python.py
echo "== C++ benchmarks"; python3 scripts/benchmark.py "$PRESET" --skip-build
RUN=$(ls -td results/*/ | head -1)
echo "== python benchmarks -> $RUN"; python3 scripts/bench_python.py --out "$RUN" --size-mb "$SIZE" $PYARGS
echo "== analysis + plots"; python3 scripts/analyze.py --run "$RUN" --quiet && python3 scripts/build_report.py --run "$RUN"
echo "done: $RUN"
