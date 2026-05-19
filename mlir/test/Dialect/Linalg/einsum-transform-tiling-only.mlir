// RUN: mlir-opt %s --einsum-transform-pipeline | FileCheck %s

// CHECK-LABEL: func @test_tiling
// CHECK-NOT: tile_sizes
// CHECK: scf.for
// CHECK: linalg.generic
func.func @test_tiling(%A: tensor<128x256xf32>, %B: tensor<256x128xf32>,
                        %C: tensor<128x128xf32>) -> tensor<128x128xf32>
    attributes {tile_sizes = array<i64: 32, 32, 16>} {
  %0 = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>,
                       affine_map<(d0, d1, d2) -> (d2, d1)>,
                       affine_map<(d0, d1, d2) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%A, %B : tensor<128x256xf32>, tensor<256x128xf32>)
      outs(%C : tensor<128x128xf32>) {
  ^bb0(%a: f32, %b: f32, %c: f32):
    %mul = arith.mulf %a, %b : f32
    %add = arith.addf %c, %mul : f32
    linalg.yield %add : f32
  } -> tensor<128x128xf32>
  return %0 : tensor<128x128xf32>
}
