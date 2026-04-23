module {
  func.func @matmul(%arg0: memref<60x1024xf32>, %arg1: memref<1024x1024xf32>, %arg2: memref<60x1024xf32>) {
    %c0 = arith.constant 0 : index
    %c60 = arith.constant 60 : index
    %c1 = arith.constant 1 : index
    scf.for %arg3 = %c0 to %c60 step %c1 {
      %c0_0 = arith.constant 0 : index
      %c1024 = arith.constant 1024 : index
      %c1_1 = arith.constant 1 : index
      scf.for %arg4 = %c0_0 to %c1024 step %c1_1 {
        %c0_2 = arith.constant 0 : index
        %c1024_3 = arith.constant 1024 : index
        %c1_4 = arith.constant 1 : index
        scf.for %arg5 = %c0_2 to %c1024_3 step %c1_4 {
          %0 = memref.load %arg0[%arg4, %arg5] : memref<60x1024xf32>
          %1 = memref.load %arg1[%arg5, %arg3] : memref<1024x1024xf32>
          %2 = memref.load %arg2[%arg3, %arg4] : memref<60x1024xf32>
          %3 = arith.mulf %0, %1 : f32
          %4 = arith.addf %2, %3 : f32
          memref.store %4, %arg2[%arg4, %arg3] : memref<60x1024xf32>
        }
      }
    }
    return
  }
  func.func @matmul_opt(%arg0: memref<60x1024xf32>, %arg1: memref<1024x1024xf32>, %arg2: memref<60x1024xf32>) {
    %c0 = arith.constant 0 : index
    %c60 = arith.constant 60 : index
    %c1 = arith.constant 1 : index
    scf.for %arg3 = %c0 to %c60 step %c1 {
      %c0_0 = arith.constant 0 : index
      %c1024 = arith.constant 1024 : index
      %c32 = arith.constant 32 : index
      scf.for %arg4 = %c0_0 to %c1024 step %c32 {
        %c0_1 = arith.constant 0 : index
        %c1024_2 = arith.constant 1024 : index
        %c1_3 = arith.constant 1 : index
        scf.for %arg5 = %c0_1 to %c1024_2 step %c1_3 {
          %c0_4 = arith.constant 0 : index
          %c32_5 = arith.constant 32 : index
          %c4 = arith.constant 4 : index
          scf.for %arg6 = %c0_4 to %c32_5 step %c4 {
            %0 = memref.load %arg0[%arg3, %arg5] : memref<60x1024xf32>
            %1 = arith.addi %arg4, %arg6 : index
            %2 = memref.load %arg1[%arg5, %1] : memref<1024x1024xf32>
            %3 = arith.addi %arg4, %arg6 : index
            %4 = memref.load %arg2[%arg3, %3] : memref<60x1024xf32>
            %5 = arith.mulf %0, %2 : f32
            %6 = arith.addf %4, %5 : f32
            %7 = arith.addi %arg4, %arg6 : index
            memref.store %6, %arg2[%arg3, %7] : memref<60x1024xf32>
            %c1_6 = arith.constant 1 : index
            %8 = arith.addi %arg6, %c1_6 : index
            %9 = memref.load %arg0[%arg3, %arg5] : memref<60x1024xf32>
            %10 = arith.addi %arg4, %8 : index
            %11 = memref.load %arg1[%arg5, %10] : memref<1024x1024xf32>
            %12 = arith.addi %arg4, %8 : index
            %13 = memref.load %arg2[%arg3, %12] : memref<60x1024xf32>
            %14 = arith.mulf %9, %11 : f32
            %15 = arith.addf %13, %14 : f32
            %16 = arith.addi %arg4, %8 : index
            memref.store %15, %arg2[%arg3, %16] : memref<60x1024xf32>
            %c2 = arith.constant 2 : index
            %17 = arith.addi %arg6, %c2 : index
            %18 = memref.load %arg0[%arg3, %arg5] : memref<60x1024xf32>
            %19 = arith.addi %arg4, %17 : index
            %20 = memref.load %arg1[%arg5, %19] : memref<1024x1024xf32>
            %21 = arith.addi %arg4, %17 : index
            %22 = memref.load %arg2[%arg3, %21] : memref<60x1024xf32>
            %23 = arith.mulf %18, %20 : f32
            %24 = arith.addf %22, %23 : f32
            %25 = arith.addi %arg4, %17 : index
            memref.store %24, %arg2[%arg3, %25] : memref<60x1024xf32>
            %c3 = arith.constant 3 : index
            %26 = arith.addi %arg6, %c3 : index
            %27 = memref.load %arg0[%arg3, %arg5] : memref<60x1024xf32>
            %28 = arith.addi %arg4, %26 : index
            %29 = memref.load %arg1[%arg5, %28] : memref<1024x1024xf32>
            %30 = arith.addi %arg4, %26 : index
            %31 = memref.load %arg2[%arg3, %30] : memref<60x1024xf32>
            %32 = arith.mulf %27, %29 : f32
            %33 = arith.addf %31, %32 : f32
            %34 = arith.addi %arg4, %26 : index
            memref.store %33, %arg2[%arg3, %34] : memref<60x1024xf32>
          }
        }
      }
    }
    return
  }
  func.func @main() {
    %alloc = memref.alloc() {alignment = 64 : i64} : memref<60x1024xf32>
    %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<1024x1024xf32>
    %alloc_1 = memref.alloc() {alignment = 64 : i64} : memref<60x1024xf32>
    %0 = llvm.mlir.constant(1.000000e+00 : f32) : f32
    linalg.fill ins(%0 : f32) outs(%alloc : memref<60x1024xf32>)
    linalg.fill ins(%0 : f32) outs(%alloc_0 : memref<1024x1024xf32>)
    linalg.fill ins(%0 : f32) outs(%alloc_1 : memref<60x1024xf32>)
    call @matmul_opt(%alloc, %alloc_0, %alloc_1) : (memref<60x1024xf32>, memref<1024x1024xf32>, memref<60x1024xf32>) -> ()
    memref.dealloc %alloc : memref<60x1024xf32>
    memref.dealloc %alloc_0 : memref<1024x1024xf32>
    memref.dealloc %alloc_1 : memref<60x1024xf32>
    return
  }
}
