//===- EinsumTransformPipelinePass.cpp - Tile+vectorize einsum generics ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Reads tile_sizes from func.func attributes (emitted by JsonToLinalgPass) and
// applies the paper's optimization pipeline:
//   C1. Tile linalg.generic with scf.for + fold unit dims + canonicalize
//   C2. Vectorize the micro-kernel + reduction-to-contract + canonicalize
//   C3. Hoist transfers + lower contraction to outerproduct
//
// Reference: "Accelerating Tensor Contractions on CPUs Through Design Space
// Exploration and Memory Impact Estimation", Section 3.9, Figures 4-5.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Hoisting.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorTransforms.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "einsum-transform-pipeline"

namespace mlir {
#define GEN_PASS_DEF_EINSUMTRANSFORMPIPELINE
#include "mlir/Dialect/Linalg/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::linalg;

namespace {

struct EinsumTransformPipelinePass
    : public impl::EinsumTransformPipelineBase<EinsumTransformPipelinePass> {

  void runOnOperation() override;

private:
  /// C0: Pack operands using tensor.pack for contiguous tile layout.
  LogicalResult packOperands(func::FuncOp funcOp,
                             ArrayRef<int64_t> tileSizes);

  /// C1: Tile the linalg.generic using the tile_sizes func attribute.
  LogicalResult tileGeneric(func::FuncOp funcOp,
                            ArrayRef<int64_t> tileSizes);

  /// C2: Vectorize the tiled micro-kernel and apply vector rewrites.
  LogicalResult vectorizeAndRewrite(func::FuncOp funcOp);

  /// C3: Hoist transfers and lower vector.contract to outerproduct.
  LogicalResult hoistAndLowerVectors(func::FuncOp funcOp);

  /// Run canonicalization patterns on the function.
  LogicalResult canonicalize(func::FuncOp funcOp);

  /// Run fold-unit-extent-dims patterns on the function.
  LogicalResult foldUnitExtentDims(func::FuncOp funcOp);

  /// Loop permutation (optional): reorder iterators of linalg.generic.
  LogicalResult applyLoopInterchange(func::FuncOp funcOp,
                                     ArrayRef<int64_t> permutation);
};

} // end anonymous namespace

// =============================================================================
// runOnOperation (Driver)
// =============================================================================

void EinsumTransformPipelinePass::runOnOperation() {
  func::FuncOp funcOp = getOperation();

  // ---- Read tile_sizes from the func attribute ----------------------------
  auto tileSizesAttr = funcOp->getAttrOfType<DenseI64ArrayAttr>("tile_sizes");
  if (!tileSizesAttr) {
    LLVM_DEBUG(llvm::dbgs() << "[einsum-pipeline] no tile_sizes attribute on "
                            << funcOp.getName() << ", skipping\n");
    return; // Nothing to do: not an einsum kernel.
  }

  ArrayRef<int64_t> tileSizes = tileSizesAttr.asArrayRef();
  LLVM_DEBUG(llvm::dbgs() << "[einsum-pipeline] tile_sizes = [";
             for (auto s : tileSizes) llvm::dbgs() << s << " ";
             llvm::dbgs() << "]\n");

  // ---- Read outer_tiles from the func attribute (optional L2 tiling) ------
  auto outerTilesAttr =
      funcOp->getAttrOfType<DenseI64ArrayAttr>("outer_tiles");
  bool hasOuterTiles = false;
  SmallVector<int64_t> outerTiles;
  if (outerTilesAttr) {
    outerTiles = llvm::to_vector(outerTilesAttr.asArrayRef());
    hasOuterTiles = llvm::any_of(outerTiles, [](int64_t s) { return s != 0; });
    LLVM_DEBUG(llvm::dbgs() << "[einsum-pipeline] outer_tiles = [";
               for (auto s : outerTiles) llvm::dbgs() << s << " ";
               llvm::dbgs() << "]\n");
  }

  // ---- Register-block schedule attributes (parsed, applied after C1) -----
  // The actual inner-tile application happens below, between C1 macro tile
  // and C2 vectorize. Here we just read the attrs; sizes are computed after
  // any loop permutation, so that inner tile sizes align with the emitted
  // iterator order.
  auto registerBlockAttr =
      funcOp->getAttrOfType<DictionaryAttr>("register_block");
  auto vectorWidthAttr = funcOp->getAttrOfType<IntegerAttr>("vector_width");
  auto iteratorRolesAttr = funcOp->getAttrOfType<ArrayAttr>("iterator_roles");

  // ---- Loop permutation (optional) ---------------------------------------
  // If `loop_permutation` is present on the func, interchange the
  // linalg.generic's iterators and permute tile_sizes/outer_tiles to match.
  // Absent => block skipped, downstream behavior byte-identical to today.
  SmallVector<int64_t> permutedTileStorage;
  auto loopPermutationAttr =
      funcOp->getAttrOfType<DenseI64ArrayAttr>("loop_permutation");
  if (loopPermutationAttr) {
    ArrayRef<int64_t> perm = loopPermutationAttr.asArrayRef();
    LLVM_DEBUG(llvm::dbgs() << "[einsum-pipeline] loop_permutation = [";
               for (auto p : perm) llvm::dbgs() << p << " ";
               llvm::dbgs() << "]\n");
    if (perm.size() != tileSizes.size()) {
      funcOp.emitError("loop_permutation size mismatch with tile_sizes");
      return signalPassFailure();
    }
    // Validate it is a permutation of [0, n).
    SmallVector<bool> seen(perm.size(), false);
    for (int64_t p : perm) {
      if (p < 0 || (size_t)p >= perm.size() || seen[p]) {
        funcOp.emitError("loop_permutation is not a valid permutation");
        return signalPassFailure();
      }
      seen[p] = true;
    }
    // Apply interchange to all linalg.generic ops in the func.
    if (failed(applyLoopInterchange(funcOp, perm)))
      return signalPassFailure();
    // Permute tile_sizes to the new iterator order.
    permutedTileStorage.resize(tileSizes.size());
    for (size_t i = 0; i < perm.size(); ++i)
      permutedTileStorage[i] = tileSizes[perm[i]];
    tileSizes = ArrayRef<int64_t>(permutedTileStorage);
    // Same for outer_tiles if present and same shape.
    if (hasOuterTiles && outerTiles.size() == perm.size()) {
      SmallVector<int64_t> permutedOuter(outerTiles.size());
      for (size_t i = 0; i < perm.size(); ++i)
        permutedOuter[i] = outerTiles[perm[i]];
      outerTiles = std::move(permutedOuter);
    }
  }

  // ---- C0 (optional): Pack operands for contiguous tile layout ------------
  if (enablePacking) {
    if (failed(packOperands(funcOp, tileSizes)))
      return signalPassFailure();

    if (failed(canonicalize(funcOp)))
      return signalPassFailure();
  }

  // ---- C0.5 (optional): Outer L2-level tiling -----------------------------
  if (hasOuterTiles) {
    if (failed(tileGeneric(funcOp, outerTiles)))
      return signalPassFailure();
    if (failed(canonicalize(funcOp)))
      return signalPassFailure();
  }

  // ---- C1: Tile + fold unit dims + canonicalize ---------------------------
  if (failed(tileGeneric(funcOp, tileSizes)))
    return signalPassFailure();

  if (failed(foldUnitExtentDims(funcOp)))
    return signalPassFailure();

  if (failed(canonicalize(funcOp)))
    return signalPassFailure();

  // ---- Register-block inner tile (optional, between C1 and C2) -----------
  // If `register_block` is set, apply a second-level inner tile sized to
  // produce Ri x Rj independent vector.fma chains on the inner micro-kernel.
  // Requires vector_width and iterator_roles on the func. Inner tile sizes
  // are derived in the ORIGINAL iterator order from iterator_roles, then
  // permuted to the emitted order if loop_permutation is set.
  if (registerBlockAttr) {
    if (!vectorWidthAttr) {
      funcOp.emitError(
          "register_block requires vector_width on transform_pipeline");
      return signalPassFailure();
    }
    if (!iteratorRolesAttr) {
      funcOp.emitError(
          "register_block requires iterator_roles on transform_pipeline");
      return signalPassFailure();
    }
    auto riAttr = registerBlockAttr.getAs<IntegerAttr>("Ri");
    auto rjAttr = registerBlockAttr.getAs<IntegerAttr>("Rj");
    auto kInnerAttr = registerBlockAttr.getAs<IntegerAttr>("K_inner");
    auto regCountAttr = registerBlockAttr.getAs<IntegerAttr>("register_count");
    if (!riAttr || !rjAttr || !kInnerAttr || !regCountAttr) {
      funcOp.emitError(
          "register_block requires Ri, Rj, K_inner, register_count");
      return signalPassFailure();
    }
    int64_t ri = riAttr.getInt();
    int64_t rj = rjAttr.getInt();
    int64_t kInner = kInnerAttr.getInt();
    int64_t regCount = regCountAttr.getInt();
    int64_t vecWidth = vectorWidthAttr.getInt();
    // Budget formula: Ri * Rj + Ri + 1 <= register_count.
    if (ri * rj + ri + 1 > regCount) {
      funcOp.emitError()
          << "register_block budget exceeded: Ri*Rj+Ri+1="
          << (ri * rj + ri + 1)
          << " > register_count=" << regCount;
      return signalPassFailure();
    }
    size_t numIters = tileSizesAttr.asArrayRef().size();
    if ((size_t)iteratorRolesAttr.size() != numIters) {
      funcOp.emitError("iterator_roles size mismatch with tile_sizes");
      return signalPassFailure();
    }
    // Build inner tile sizes in ORIGINAL iterator order from roles.
    SmallVector<int64_t> innerTilesOrig(numIters, 0);
    bool sawM = false, sawN = false, sawK = false;
    for (size_t i = 0; i < numIters; ++i) {
      auto roleAttr = dyn_cast<StringAttr>(iteratorRolesAttr[i]);
      if (!roleAttr) {
        funcOp.emitError("iterator_roles entry must be a string");
        return signalPassFailure();
      }
      StringRef role = roleAttr.getValue();
      if (role == "M") {
        innerTilesOrig[i] = ri;
        sawM = true;
      } else if (role == "N") {
        innerTilesOrig[i] = rj * vecWidth;
        sawN = true;
      } else if (role == "K") {
        innerTilesOrig[i] = kInner;
        sawK = true;
      }
      // Other roles ("B", "K0", "K1", ...): leave 0 (no inner tile).
    }
    if (!sawM || !sawN || !sawK) {
      funcOp.emitError("iterator_roles must contain exactly one 'M', one "
                       "'N', and at least one 'K' for register_block");
      return signalPassFailure();
    }
    // If loop_permutation is set, permute inner tile sizes the same way so
    // they align with the now-permuted iterator emission order.
    SmallVector<int64_t> innerTiles = innerTilesOrig;
    if (loopPermutationAttr) {
      ArrayRef<int64_t> perm = loopPermutationAttr.asArrayRef();
      SmallVector<int64_t> permuted(numIters, 0);
      for (size_t i = 0; i < perm.size(); ++i)
        permuted[i] = innerTilesOrig[perm[i]];
      innerTiles = std::move(permuted);
    }
    LLVM_DEBUG(llvm::dbgs()
                   << "[einsum-pipeline] register_block inner_tile = [";
               for (auto s : innerTiles) llvm::dbgs() << s << " ";
               llvm::dbgs() << "] (Ri=" << ri << " Rj=" << rj
                            << " K_inner=" << kInner << " vec=" << vecWidth
                            << " reg=" << regCount << ")\n");
    if (failed(tileGeneric(funcOp, innerTiles)))
      return signalPassFailure();
    if (failed(canonicalize(funcOp)))
      return signalPassFailure();
  }

  if (lastStep < 2) goto done;

  // ---- C2: Vectorize + reduction-to-contract + canonicalize ---------------
  if (failed(vectorizeAndRewrite(funcOp)))
    return signalPassFailure();

  if (failed(canonicalize(funcOp)))
    return signalPassFailure();

  if (lastStep < 3) goto done;

  // ---- C3: Hoist transfers + lower contraction to outerproduct ------------
  if (failed(hoistAndLowerVectors(funcOp)))
    return signalPassFailure();

  if (failed(canonicalize(funcOp)))
    return signalPassFailure();

done:

  // Remove schedule attributes (consumed, no longer needed).
  funcOp->removeAttr("tile_sizes");
  if (outerTilesAttr)
    funcOp->removeAttr("outer_tiles");
  if (loopPermutationAttr)
    funcOp->removeAttr("loop_permutation");
  if (registerBlockAttr)
    funcOp->removeAttr("register_block");
  if (vectorWidthAttr)
    funcOp->removeAttr("vector_width");
  if (iteratorRolesAttr)
    funcOp->removeAttr("iterator_roles");
}

// =============================================================================
// C0: Pack Operands (BLIS-style contiguous tile layout)
// =============================================================================

LogicalResult
EinsumTransformPipelinePass::packOperands(func::FuncOp funcOp,
                                          ArrayRef<int64_t> tileSizes) {
  SmallVector<linalg::GenericOp> generics;
  funcOp.walk([&](linalg::GenericOp op) { generics.push_back(op); });

  if (generics.empty()) {
    LLVM_DEBUG(llvm::dbgs() << "[einsum-pipeline] no linalg.generic for packing\n");
    return failure();
  }

  IRRewriter rewriter(&getContext());

  for (linalg::GenericOp genericOp : generics) {
    unsigned numIterators = genericOp.getNumLoops();

    // Skip packing if tile_sizes don't cover all iterators.
    if (tileSizes.size() != numIterators) {
      LLVM_DEBUG(llvm::dbgs() << "[einsum-pipeline] tile_sizes size ("
                               << tileSizes.size() << ") != iterators ("
                               << numIterators << "), skipping pack\n");
      continue;
    }

    // Build packed sizes from tile_sizes (one per iterator).
    SmallVector<OpFoldResult> packedSizes;
    for (int64_t ts : tileSizes)
      packedSizes.push_back(rewriter.getIndexAttr(ts));

    rewriter.setInsertionPoint(genericOp);
    FailureOr<linalg::PackResult> packResult =
        linalg::pack(rewriter, cast<linalg::LinalgOp>(genericOp.getOperation()),
                     packedSizes);
    if (failed(packResult)) {
      LLVM_DEBUG(llvm::dbgs() << "[einsum-pipeline] packing failed\n");
      continue;
    }

    // Decompose tensor.pack -> pad + expand_shape + transpose
    for (tensor::PackOp packOp : packResult->packOps) {
      if (failed(linalg::lowerPack(rewriter, packOp))) {
        LLVM_DEBUG(llvm::dbgs() << "[einsum-pipeline] lowerPack failed\n");
        return failure();
      }
    }

    // Decompose tensor.unpack -> transpose + collapse_shape + extract_slice
    for (tensor::UnPackOp unPackOp : packResult->unPackOps) {
      if (failed(linalg::lowerUnPack(rewriter, unPackOp))) {
        LLVM_DEBUG(llvm::dbgs() << "[einsum-pipeline] lowerUnPack failed\n");
        return failure();
      }
    }

    LLVM_DEBUG(llvm::dbgs() << "[einsum-pipeline] packing + decompose succeeded\n");
  }

  return success();
}

// =============================================================================
// C1: Tiling
// =============================================================================

LogicalResult
EinsumTransformPipelinePass::tileGeneric(func::FuncOp funcOp,
                                         ArrayRef<int64_t> tileSizes) {
  SmallVector<linalg::GenericOp> generics;
  funcOp.walk([&](linalg::GenericOp op) { generics.push_back(op); });

  if (generics.empty()) {
    LLVM_DEBUG(llvm::dbgs() << "[einsum-pipeline] no linalg.generic found\n");
    return failure();
  }

  IRRewriter rewriter(&getContext());

  for (linalg::GenericOp genericOp : generics) {
    scf::SCFTilingOptions tilingOptions;
    tilingOptions.setTileSizes(tileSizes);

    rewriter.setInsertionPoint(genericOp);
    FailureOr<scf::SCFTilingResult> tilingResult =
        scf::tileUsingSCFForOp(rewriter,
                               cast<TilingInterface>(genericOp.getOperation()),
                               tilingOptions);
    if (failed(tilingResult)) {
      LLVM_DEBUG(llvm::dbgs() << "[einsum-pipeline] tiling failed\n");
      return failure();
    }

    rewriter.replaceOp(genericOp, tilingResult->replacements);
  }

  return success();
}

// =============================================================================
// Fold Unit-Extent Dims
// =============================================================================

LogicalResult
EinsumTransformPipelinePass::foldUnitExtentDims(func::FuncOp funcOp) {
  MLIRContext *ctx = &getContext();
  RewritePatternSet patterns(ctx);
  linalg::ControlDropUnitDims options;
  linalg::populateFoldUnitExtentDimsPatterns(patterns, options);
  return applyPatternsAndFoldGreedily(funcOp, std::move(patterns));
}

// =============================================================================
// Canonicalize
// =============================================================================

LogicalResult
EinsumTransformPipelinePass::canonicalize(func::FuncOp funcOp) {
  MLIRContext *ctx = &getContext();
  RewritePatternSet patterns(ctx);

  for (Dialect *dialect : ctx->getLoadedDialects())
    dialect->getCanonicalizationPatterns(patterns);

  for (RegisteredOperationName op : ctx->getRegisteredOperations())
    op.getCanonicalizationPatterns(patterns, ctx);

  return applyPatternsAndFoldGreedily(funcOp, std::move(patterns));
}

// =============================================================================
// C2: Vectorize + Vector Rewrites
// =============================================================================

LogicalResult
EinsumTransformPipelinePass::vectorizeAndRewrite(func::FuncOp funcOp) {
  MLIRContext *ctx = &getContext();
  IRRewriter rewriter(ctx);

  // --- Step 1: Vectorize all linalg.generic ops ----------------------------
  SmallVector<linalg::GenericOp> targets;
  funcOp.walk([&](linalg::GenericOp op) { targets.push_back(op); });

  for (linalg::GenericOp target : targets) {
    rewriter.setInsertionPoint(target);
    if (failed(linalg::vectorize(rewriter, target))) {
      LLVM_DEBUG(llvm::dbgs()
                 << "[einsum-pipeline] vectorization failed for op\n");
      // Non-fatal: some ops may not be vectorizable (e.g., dynamic shapes).
      continue;
    }
  }

  // --- Step 2: Reduction to contract + transfer permutation patterns -------
  {
    RewritePatternSet patterns(ctx);
    vector::populateVectorReductionToContractPatterns(patterns);
    vector::populateVectorTransferPermutationMapLoweringPatterns(patterns);
    if (failed(applyPatternsAndFoldGreedily(funcOp, std::move(patterns))))
      return failure();
  }

  return success();
}

// =============================================================================
// C3: Hoist Transfers + Lower Contraction to Outerproduct
// =============================================================================

LogicalResult
EinsumTransformPipelinePass::hoistAndLowerVectors(func::FuncOp funcOp) {
  MLIRContext *ctx = &getContext();

  // --- Step 1: Hoist redundant vector transfers ----------------------------
  linalg::hoistRedundantVectorTransfersOnTensor(funcOp);

  // --- Step 2: Lower vector.contract to outerproduct -----------------------
  {
    RewritePatternSet patterns(ctx);
    vector::VectorTransformsOptions vectorOpts;
    vectorOpts.setVectorTransformsOptions(
        vector::VectorContractLowering::OuterProduct);
    vector::populateVectorContractLoweringPatterns(patterns, vectorOpts);
    if (failed(applyPatternsAndFoldGreedily(funcOp, std::move(patterns))))
      return failure();
  }

  // --- Step 3: Lower vector.outerproduct to finer-grained ops --------------
  {
    RewritePatternSet patterns(ctx);
    vector::populateVectorOuterProductLoweringPatterns(patterns);
    if (failed(applyPatternsAndFoldGreedily(funcOp, std::move(patterns))))
      return failure();
  }

  return success();
}

// =============================================================================
// Loop Interchange (optional)
// =============================================================================

LogicalResult EinsumTransformPipelinePass::applyLoopInterchange(
    func::FuncOp funcOp, ArrayRef<int64_t> permutation) {
  SmallVector<linalg::GenericOp> generics;
  funcOp.walk([&](linalg::GenericOp op) { generics.push_back(op); });
  if (generics.empty()) return failure();

  IRRewriter rewriter(&getContext());
  SmallVector<unsigned> interchangeVector;
  interchangeVector.reserve(permutation.size());
  for (int64_t p : permutation)
    interchangeVector.push_back(static_cast<unsigned>(p));

  for (linalg::GenericOp genericOp : generics) {
    if (interchangeVector.size() != genericOp.getNumLoops())
      return failure();
    rewriter.setInsertionPoint(genericOp);
    FailureOr<linalg::GenericOp> result =
        linalg::interchangeGenericOp(rewriter, genericOp, interchangeVector);
    if (failed(result)) return failure();
  }
  return success();
}

// =============================================================================
// Factory
// =============================================================================

std::unique_ptr<Pass> mlir::createEinsumTransformPipelinePass() {
  return std::make_unique<EinsumTransformPipelinePass>();
}
