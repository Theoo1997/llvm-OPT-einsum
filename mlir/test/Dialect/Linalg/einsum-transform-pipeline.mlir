// RUN: mlir-opt %s \
// RUN:   --generate-linalg-from-json='json-path=%S/Inputs/mmm-schedule.json' \
// RUN:   --einsum-transform-pipeline \
// RUN:   | FileCheck %s

// Verify the pass consumes the tile_sizes attribute.
// CHECK-LABEL: func @mmm_60_4096_1024
// CHECK-NOT: tile_sizes

// Verify tiling produced scf.for loops.
// CHECK: scf.for

// Verify vectorization happened (vector ops should exist).
// CHECK: vector.transfer_read
// CHECK: vector.transfer_write

// After lowering, vector.outerproduct or arith.mulf on vectors should appear.
// CHECK: arith.mulf {{.*}} : vector<

module {
}
