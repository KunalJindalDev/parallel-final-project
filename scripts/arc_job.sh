#!/bin/bash -l
# SLURM job for the NCSU ARC cluster (AMD "rome" partition, one node, 16 cores).
#   sbatch scripts/arc_job.sh            # full: 2 GB datasets, threads 1..16, 7 repeats
#   sbatch --time=00:20:00 scripts/arc_job.sh quick
# Submit from the project directory (the one containing Makefile).
#SBATCH --job-name=fastjson
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --no-requeue
#SBATCH --time=02:00:00
#SBATCH --output=fastjson-%j.out
#SBATCH --error=fastjson-%j.err
set -euo pipefail
PRESET=${1:-full}
module load ${FASTJSON_GCC_MODULE:-gnu12/12.4.0}
module list 2>&1 || true
cd "${SLURM_SUBMIT_DIR:-$PWD}"
OUT=results/arc-${SLURM_JOB_ID:-local}
mkdir -p "$OUT"
{ hostname; lscpu; numactl -H 2>/dev/null || true; } > "$OUT/cpus.txt"
g++ --version > "$OUT/compiler.txt"
python3 --version >> "$OUT/compiler.txt" 2>&1 || true
make -B bench_ndjson test_parser stream 2>&1 | tee "$OUT/build.log"
./test_parser 2>&1 | tail -3 | tee "$OUT/tests.txt"
DATA=${FASTJSON_DATA:-${TMPDIR:-/tmp}/fastjson-data-$USER}
mkdir -p "$DATA"
export OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=FALSE
THREADS=1,2,4,8,16
if [[ "$PRESET" == "quick" ]]; then
  python3 scripts/benchmark.py quick --skip-build --data "$DATA" --out "$OUT" --threads "$THREADS" --omp-places cores
else
  python3 scripts/benchmark.py full --skip-build --data "$DATA" --out "$OUT" --threads "$THREADS" --omp-places cores \
      --size-mb "${FASTJSON_SIZE_MB:-2048}" --repeats 7 --gen-workers 16
fi
# Python-facing benchmark only if a modern python with numpy + pybind11 exists on the node.
if python3 -c "import sys, numpy, pybind11; assert sys.version_info >= (3, 8)" 2>/dev/null; then
  python3 setup.py build_ext --inplace >> "$OUT/build.log" 2>&1 && \
  python3 scripts/bench_python.py --out "$OUT" --data "$DATA" --size-mb "${FASTJSON_SIZE_MB:-2048}" --threads "$THREADS" || echo "python benchmark skipped/failed" >> "$OUT/build.log"
else
  echo "python benchmark skipped: no numpy/pybind11 on node" >> "$OUT/build.log"
fi
echo "COMPLETE $(date -Is)" > "$OUT/COMPLETE"
