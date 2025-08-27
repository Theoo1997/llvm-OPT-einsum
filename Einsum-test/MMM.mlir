
	// for (int i = 0; i < N; i++)
	// 	for (int j = 0; j < N; j++)
	// 		for (int k = 0; k < N; k++)
	// 			C[i][j] += A[i][k] * B[k][j];


func.func @matmul(%A: memref<60x1024xf32>, %B: memref<1024x1024xf32>, %C: memref<60x1024xf32>) {
    affine.for %i = 0 to 60 {
        affine.for %j = 0 to 1024 {
            affine.for %k = 0 to 1024 {
              //load arrays
              %a = affine.load %A[%j, %k] : memref<60x1024xf32>
              %b = affine.load %B[%k, %i] : memref<1024x1024xf32>
              %ci = affine.load %C[%i, %j] : memref<60x1024xf32>
              // computation
              %p = arith.mulf %a, %b : f32
              %co = arith.addf %ci, %p : f32
              // store output
              affine.store %co, %C[%j, %i] : memref<60x1024xf32>
            }
        }
    }
return
}



func.func @matmul_opt( %A: memref<60x1024xf32>, %B: memref<1024x1024xf32>, %C: memref<60x1024xf32>) {
  affine.for %i = 0 to 60 {
    affine.for %j = 0 to 1024 step 32 {      
      affine.for %k = 0 to 1024 {               
        affine.for %rj = 0 to 32 {              
          %a  = affine.load %A[%i, %k] : memref<60x1024xf32>
          %b  = affine.load %B[%k, %j + %rj] : memref<1024x1024xf32>
          %ci = affine.load %C[%i, %j + %rj] : memref<60x1024xf32>
          %p  = arith.mulf %a, %b : f32
          %co = arith.addf %ci, %p : f32
          affine.store %co, %C[%i, %j + %rj] : memref<60x1024xf32>
        } { loop_name = "rj"} // unroll j-loop by 4 , affine.unroll = 4 : i64 
      } { loop_name = "k" }
    } { loop_name = "j" }
  } { class = "matmul",
      loop_name = "i",
      I = 60 : i32, J = 1024 : i32, K = 1024 : i32,
      Ri = 1 : i32, Rj = 4 : i32} // unroll factors for i and j
  return
}


func.func @main() {

    // alloc
    %A = memref.alloc() {alignment = 64} : memref<60x1024xf32>
    %B = memref.alloc() {alignment = 64} : memref<1024x1024xf32> 
    %C = memref.alloc() {alignment = 64} : memref<60x1024xf32> 
    
    // fill arrays with 1
    %cf1 = llvm.mlir.constant(1.00000e+00 : f32) : f32
    linalg.fill ins(%cf1 : f32) outs(%A : memref<60x1024xf32>)
    linalg.fill ins(%cf1 : f32) outs(%B : memref<1024x1024xf32>)
    linalg.fill ins(%cf1 : f32) outs(%C : memref<60x1024xf32>)
    // unoptimised routine
    // call @matmul(%A, %B, %C) : (memref<60x1024xf32>, memref<1024x1024xf32>, memref<60x1024xf32>) -> ()

    // %t0 = call @rtclock() : () -> (f64)
    
    
    call @matmul_opt(%A, %B, %C) : (memref<60x1024xf32>, memref<1024x1024xf32>, memref<60x1024xf32>) -> ()
    
    
    // %t1 = call @rtclock() : () -> (f64)
    // %a = arith.subf %t1, %t0 : f64
    // call @printF64(%a): (f64) -> ()

    // dealloc
    memref.dealloc %A : memref<60x1024xf32>
    memref.dealloc %B : memref<1024x1024xf32>
    memref.dealloc %C : memref<60x1024xf32>

    return
}


// func.func private @print_memref_2d_F32(memref<2048x2048xf32>)
// func.func private @printMemrefF32(memref<*xf64>)
// func.func private @printF64(f64)
// func.func private @print_flops(f64,f64,i64)
// func.func private @rtclock() -> (f64)