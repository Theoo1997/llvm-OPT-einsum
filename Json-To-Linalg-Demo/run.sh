#!/usr/bin/env bash
# End-to-end JSON-to-linalg demo: JSON schedule -> linalg.generic ->
# optimized MLIR -> LLVM IR -> native binary -> GFLOPS measurement.
# All artifacts land in this folder; nothing is written to /tmp.
#
# Stages produced (visible in this directory after a run):
#   empty.mlir       module stub fed to the JSON-to-linalg pass
#   linalg.mlir      output of --generate-linalg-from-json (JsonToLinalgPass)
#   optimized.mlir   output of --einsum-transform-pipeline (custom passes)
#   lowered.mlir     output of the standard MLIR-to-LLVM lowering pipeline
#   kernel.ll        LLVM IR produced by mlir-translate
#   kernel.o         object file (clang -c kernel.ll)
#   bench            final executable

set -euo pipefail

# All paths relative to this script's directory.
cd "$(dirname "$0")"

# Toolchain (built into ../../build/).
MLIR_OPT="../../build/bin/mlir-opt"
MLIR_TRANSLATE="../../build/bin/mlir-translate"
CLANG="../../build/bin/clang++"
LIB_DIR="$(cd ../../build/lib && pwd)"

# Inputs (checked in).
SCHEDULE_JSON="schedule.json"
HARNESS_CPP="harness.cpp"

# Standard MLIR-to-LLVM lowering, taken from testFolder/run_benchmarks.py.
LOWERING=(
  -empty-tensor-to-alloc-tensor
  "-one-shot-bufferize=bufferize-function-boundaries allow-return-allocs"
  -buffer-results-to-out-params
  -canonicalize
  -convert-vector-to-scf=full-unroll=true
  -convert-linalg-to-loops
  -expand-strided-metadata
  -lower-affine
  -convert-scf-to-cf
  -arith-expand
  -convert-vector-to-llvm
  -finalize-memref-to-llvm
  -convert-cf-to-llvm
  -llvm-request-c-wrappers
  -convert-func-to-llvm
  -convert-arith-to-llvm
  -convert-index-to-llvm
  -cse
  -canonicalize
  -reconcile-unrealized-casts
)

echo "[1/6] writing empty.mlir (module stub the JsonToLinalg pass consumes)"
echo "module {}" > empty.mlir

echo "[2/6] JSON -> linalg.generic   (--generate-linalg-from-json) -> linalg.mlir"
"$MLIR_OPT" empty.mlir \
  --generate-linalg-from-json="json-path=${SCHEDULE_JSON}" \
  -o linalg.mlir

echo "[3/6] linalg -> optimized      (--einsum-transform-pipeline)  -> optimized.mlir"
"$MLIR_OPT" --einsum-transform-pipeline linalg.mlir -o optimized.mlir

echo "[4/6] optimized -> LLVM dialect (standard lowering pipeline)   -> lowered.mlir"
"$MLIR_OPT" "${LOWERING[@]}" optimized.mlir -o lowered.mlir

echo "[5/6] LLVM dialect -> LLVM IR  (mlir-translate)                -> kernel.ll"
"$MLIR_TRANSLATE" --mlir-to-llvmir lowered.mlir -o kernel.ll

echo "[6/6] compile harness + kernel, link, run"
"$CLANG" -O3 -march=native -c kernel.ll -o kernel.o
"$CLANG" -O3 -march=native "$HARNESS_CPP" kernel.o \
  -L"$LIB_DIR" -lmlir_runner_utils -lmlir_c_runner_utils \
  -Wl,-rpath,"$LIB_DIR" \
  -o bench

echo
./bench
