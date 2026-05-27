// RUN: mlir-opt %s --generate-linalg-from-json='json-path=%S/Inputs/mmm-schedule.json' | FileCheck %s

// The pass generates a func + linalg.generic from the JSON schedule into this
// empty module.

// CHECK: #[[$A_MAP:.*]] = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
// CHECK: #[[$B_MAP:.*]] = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>
// CHECK: #[[$C_MAP:.*]] = affine_map<(d0, d1, d2, d3) -> (d1, d0 * 32 + d3)>

// CHECK-LABEL: func @mmm_60_4096_1024
// CHECK-SAME:    %[[A:.*]]: tensor<60x4096xf32>
// CHECK-SAME:    %[[B:.*]]: tensor<32x4096x32xf32>
// CHECK-SAME:    %[[C:.*]]: tensor<60x1024xf32>
// CHECK-SAME:  ) -> tensor<60x1024xf32>

// CHECK:       linalg.generic
// CHECK-SAME:    indexing_maps = [#[[$A_MAP]], #[[$B_MAP]], #[[$C_MAP]]]
// CHECK-SAME:    iterator_types = ["parallel", "parallel", "reduction", "parallel"]
// CHECK-SAME:    ins(%[[A]], %[[B]] : tensor<60x4096xf32>, tensor<32x4096x32xf32>)
// CHECK-SAME:    outs(%[[C]] : tensor<60x1024xf32>)

// CHECK:       ^{{.*}}(%[[A_ELEM:.*]]: f32, %[[B_ELEM:.*]]: f32, %[[C_ELEM:.*]]: f32):
// CHECK:         %[[MUL:.*]] = arith.mulf %[[A_ELEM]], %[[B_ELEM]] : f32
// CHECK:         %[[ADD:.*]] = arith.addf %[[C_ELEM]], %[[MUL]] : f32
// CHECK:         linalg.yield %[[ADD]] : f32

// CHECK:       return {{.*}} : tensor<60x1024xf32>

module {
}
