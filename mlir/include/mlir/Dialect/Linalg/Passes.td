//===-- Passes.td - Linalg pass definition file ------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_LINALG_PASSES
#define MLIR_DIALECT_LINALG_PASSES

include "mlir/Pass/PassBase.td"

def ConvertElementwiseToLinalg : Pass<"convert-elementwise-to-linalg", ""> {
  let summary = "Convert ElementwiseMappable ops to linalg";
  let description = [{
    Convert ops with the `ElementwiseMappable` trait to linalg parallel loops.

    This pass only converts ops that operate on ranked tensors. It can be
    run on op which contains linalg ops (most commonly a
    FunctionOpInterface op).
  }];
  let constructor = "mlir::createConvertElementwiseToLinalgPass()";
  let dependentDialects = ["linalg::LinalgDialect", "memref::MemRefDialect"];
}

def LinalgFoldUnitExtentDims : Pass<"linalg-fold-unit-extent-dims", ""> {
  let summary = "Remove unit-extent dimension in Linalg ops on tensors";
  let constructor = "mlir::createLinalgFoldUnitExtentDimsPass()";
  let options = [
    Option<"useRankReducingSlices", "use-rank-reducing-slices", "bool",
           /*default=*/"false",
           "Generate rank-reducing slices instead of reassociative reshapes">
  ];
  let dependentDialects = [
    "linalg::LinalgDialect", "affine::AffineDialect", "memref::MemRefDialect"
  ];
}

def LinalgElementwiseOpFusion : Pass<"linalg-fuse-elementwise-ops"> {
  let summary = "Fuse elementwise operations on tensors";
  let constructor = "mlir::createLinalgElementwiseOpFusionPass()";
  let dependentDialects = [
    "affine::AffineDialect", "linalg::LinalgDialect", "memref::MemRefDialect"
  ];
}

def LinalgNamedOpConversion: Pass<"linalg-named-op-conversion"> {
  let summary = "Convert from one named linalg op to another.";
  let constructor = "mlir::createLinalgNamedOpConversionPass()";
  let dependentDialects = ["linalg::LinalgDialect", "tensor::TensorDialect"];
}

def LinalgInlineScalarOperands : Pass<"linalg-inline-scalar-operands"> {
  let summary = "Inline scalar operands into linalg generic ops";
  let constructor = "mlir::createLinalgInlineScalarOperandsPass()";
  let dependentDialects = [
    "linalg::LinalgDialect"
  ];
}

def LinalgLowerToAffineLoops : Pass<"convert-linalg-to-affine-loops"> {
  let summary = "Lower the operations from the linalg dialect into affine "
                "loops";
  let constructor = "mlir::createConvertLinalgToAffineLoopsPass()";
  let dependentDialects = [
    "affine::AffineDialect", "linalg::LinalgDialect", "memref::MemRefDialect"];
}

def LinalgLowerToLoops : Pass<"convert-linalg-to-loops"> {
  let summary = "Lower the operations from the linalg dialect into loops";
  let constructor = "mlir::createConvertLinalgToLoopsPass()";
  let dependentDialects = [
    "linalg::LinalgDialect",
    "scf::SCFDialect",
    "affine::AffineDialect"
  ];
}

def LinalgLowerToParallelLoops
    : Pass<"convert-linalg-to-parallel-loops"> {
  let summary = "Lower the operations from the linalg dialect into parallel "
                "loops";
  let constructor = "mlir::createConvertLinalgToParallelLoopsPass()";
  let dependentDialects = [
    "affine::AffineDialect",
    "linalg::LinalgDialect",
    "memref::MemRefDialect",
    "scf::SCFDialect"
  ];
}

def LinalgBufferize : Pass<"linalg-bufferize"> {
  let summary = "Bufferize the linalg dialect";
  let constructor = "mlir::createLinalgBufferizePass()";
  let dependentDialects = [
    "affine::AffineDialect",
    "bufferization::BufferizationDialect",
    "linalg::LinalgDialect",
    "memref::MemRefDialect",
  ];
}

def LinalgGeneralization : Pass<"linalg-generalize-named-ops"> {
  let summary = "Convert named ops into generic ops";
  let constructor = "mlir::createLinalgGeneralizationPass()";
  let dependentDialects = ["linalg::LinalgDialect"];
}

def LinalgDetensorize : InterfacePass<"linalg-detensorize", "FunctionOpInterface"> {
  let summary = "Detensorize linalg ops";
  let constructor = "mlir::createLinalgDetensorizePass()";
  let dependentDialects = [];

  let description = [{
    Detensoring is the process through which a tensor value is converted to one
    or potentially more primitive value(s). During this process, operations with
    such detensored operands are also converted to an equivalent form that works
    on primitives.

    The detensoring process is driven by linalg-on-tensor ops. In particular, a
    linalg-on-tensor op is checked to see whether *all* its operands can be
    detensored. If so, those operands are converted to their primitive
    counterparts and the linalg op is replaced by an equivalent op that takes
    those new primitive values as operands. Therefore, detensoring an op can be
    divided into 2 main logical phases:

    1. Detect/match an op that can be detensored.
    2. Detensor the operands of the op and replace it with a primitive
       equivalent.

    In addition to detensoring individual ops, this pass detensors internal
    control flow inside a function. All blocks except for the entry block are
    detensored by converting their arguments whenever possible.

    This can be run on any FunctionOpInterface op and must not be
    run on others. This is because it performs specific legalization of the
    blocks that make up the body, which it assumes has is a FunctionOpInterface.
  }];
  let options = [
    Option<"aggressiveMode", "aggressive-mode", "bool", /*default=*/"false",
           "Detensorize all ops that qualify for detensoring along with branch"
           " operands and basic-block arguments.">

  ];
}

def JsonToLinalg : Pass<"generate-linalg-from-json", "ModuleOp"> {
  let summary = "Generate linalg.generic from a JSON einsum schedule";
  let description = [{
    Reads a JSON blueprint file describing an einsum tensor contraction and
    emits a func.func containing a linalg.generic whose iterator ordering,
    indexing maps, tensor shapes, and element types are all driven by the JSON.

    The JSON schema expects:
      - "op_id": string (used as the function name)
      - "linalg_generic_blueprint.iterator_types": ["parallel"|"reduction", ...]
      - "linalg_generic_blueprint.inputs": [{shape, map, dtype}, ...]
      - "linalg_generic_blueprint.outputs": [{shape, map, dtype}, ...]
  }];
  let constructor = "mlir::createJsonToLinalgPass()";
  let options = [
    Option<"jsonFilePath", "json-path", "std::string",
           /*default=*/"\"optimal_schedule.json\"",
           "Path to the JSON blueprint file">
  ];
  let dependentDialects = [
    "linalg::LinalgDialect",
    "func::FuncDialect",
    "arith::ArithDialect",
    "tensor::TensorDialect"
  ];
}

def EinsumTransformPipeline
    : Pass<"einsum-transform-pipeline", "func::FuncOp"> {
  let summary = "Apply tiling, vectorization, and lowering to einsum generics";
  let description = [{
    Reads the `tile_sizes` attribute from a func.func (emitted by
    --generate-linalg-from-json):

    0. (Optional) Pack operands using tensor.pack for contiguous tile layout
    1. Tile the linalg.generic using scf.for loops
    2. Fold unit-extent dimensions and canonicalize
    3. Vectorize the tiled micro-kernel
    4. Lower vector.contract to outerproduct form
    5. Hoist loop-invariant vector transfers

    Usage:
      mlir-opt input.mlir \
        --generate-linalg-from-json='json-path=schedule.json' \
        --einsum-transform-pipeline
      mlir-opt input.mlir \
        --generate-linalg-from-json='json-path=schedule.json' \
        --einsum-transform-pipeline='enable-packing=true'
  }];
  let constructor = "mlir::createEinsumTransformPipelinePass()";
  let dependentDialects = [
    "linalg::LinalgDialect",
    "scf::SCFDialect",
    "func::FuncDialect",
    "arith::ArithDialect",
    "tensor::TensorDialect",
    "vector::VectorDialect"
  ];
  let options = [
    Option<"enablePacking", "enable-packing", "bool", /*default=*/"false",
           "Pack operands with tensor.pack before tiling for contiguous "
           "cache-line-aligned tile layout (BLIS-style).">,
    Option<"lastStep", "last-step", "unsigned", /*default=*/"3",
           "Last pipeline step to execute (1=tile only, 2=tile+vectorize, "
           "3=full pipeline). Steps: C1=tile, C2=vectorize, C3=hoist+outerproduct.">
  ];
}

#endif // MLIR_DIALECT_LINALG_PASSES
