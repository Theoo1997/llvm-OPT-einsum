
#!/usr/bin/env bash

llvm_dir="../../llvm_install"
PATH="../../llvm_install/bin:$PATH"



# use passes to transfrom MLIR to llvm IR. (IMPORTANT ---> ORDER MATTERS!!)
mlir_to_llvmIR_passes="-convert-linalg-to-loops
                        -lower-affine 
                        -convert-scf-to-cf 
                        -convert-cf-to-llvm 
                        -convert-arith-to-llvm 
                        -convert-func-to-llvm 
                        -expand-strided-metadata 
                        -finalize-memref-to-llvm 
                        -reconcile-unrealized-casts 
                        --convert-to-llvm"

# Optimization Passes 1) Scalar Replacment 2) Canonicalize operations etc. --affine-data-copy-generate="--generate-dma=false --fast-mem-space=0 --fast-mem-capacity=1024"


# MLIR optimizer: Intputs{.mlir,  passes} | output:{Optimized .mlir file (very close to llvm IR)}  
mlir-opt --optimize-einsum \
         --lower-affine \
         MMM.mlir
# gdb --args  mlir-opt --optimize-einsum \
#          --lower-affine \
#          MMM.mlir

# Runs the .mlir file into the CPU
mlir-cpu-runner out.mlir -O3 -e main -entry-point-result=void --shared-libs=$llvm_dir/lib/libmlir_runner_utils.so,$llvm_dir/lib/libmlir_c_runner_utils.so

# translate mlir to llvm IR and binary
# mlir-translate --mlir-to-llvmir out.mlir > ./clang/MMM.ll
# llc -march=aarch64 ./clang/MMM.ll -o ./clang/MMM.s
# clang ./clang/MMM.o -o ./clang/MMM
