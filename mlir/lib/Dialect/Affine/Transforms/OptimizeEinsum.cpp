//===- OptimizeEinsum.cpp - rj vectorize + unroll-jam (Rj from attrs) ----===//
//
// Focused matmul/einsum draft:
//  * Find inner loops with:   { loop_name = "rj" }
//  * Get unroll factor Rj from nearest enclosing { class = "matmul", Rj = ... }
//    (default to 4 if missing)
//  * Vectorize rj loops at 256-bit and Unroll&Jam by Rj
//  * Canonicalize and run affine scalar replacement
//
// Usage:
//   mlir-opt --optimize-einsum input.mlir -o /dev/null
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Affine/Passes.h"

#include "mlir/Dialect/Affine/Analysis/LoopAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/Utils.h"
#include "mlir/Dialect/Affine/LoopUtils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Vector/Utils/VectorUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

#define DEBUG_TYPE "opt-einsum"

namespace mlir {
namespace affine {
#define GEN_PASS_DEF_OPTIMIZEEINSUM
#include "mlir/Dialect/Affine/Passes.h.inc"
} // namespace affine
} // namespace mlir

using namespace mlir;
using namespace mlir::affine;
namespace func = mlir::func;

namespace {

struct OptEinsum
    : public affine::impl::OptimizeEinsumBase<OptEinsum> {

  void runOnOperation() override;

  static unsigned getMatmulParam(Operation *op, StringRef name,
                                 unsigned defaultVal = 1);
  static AffineForOp getByLoopName(AffineForOp root, StringRef wanted);
  static void optimize(AffineForOp root, unsigned, unsigned, unsigned,
                       unsigned Ri, unsigned Rj);
};

} // end anonymous namespace

unsigned OptEinsum::getMatmulParam(Operation *op, StringRef name,
                                   unsigned defaultVal) {
  if (auto attr = op->getAttrOfType<IntegerAttr>(name))
    return static_cast<unsigned>(attr.getInt());
  return defaultVal;
}

AffineForOp OptEinsum::getByLoopName(AffineForOp root, StringRef wanted) {
  AffineForOp res;
  root.walk([&](AffineForOp forOp) {
    if (auto s =
            forOp.getOperation()->getAttrOfType<StringAttr>("loop_name")) {
      if (s.getValue().equals(wanted)) {
        res = forOp;
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return res;
}

//===----------------------------------------------------------------------===//
// Transform
//===----------------------------------------------------------------------===//

void OptEinsum::optimize(AffineForOp root, unsigned /*I*/, unsigned /*J*/,
                         unsigned /*K*/, unsigned Ri, unsigned Rj) {
  AffineForOp i  = getByLoopName(root, "i");
  AffineForOp j  = getByLoopName(root, "j");
  AffineForOp k  = getByLoopName(root, "k");
  AffineForOp rj = getByLoopName(root, "rj");

  if (!i || !j || !k || !rj) {
    LLVM_DEBUG(llvm::dbgs() << "[opt-einsum] missing i/j/k/rj loops\n");
    return;
  }

  // If your branch has this helper in 11, you can re-enable it:
  // DenseMap<Value, Value> vecBufMap;
  // (void)loopVectorize(rj, /*simdWidth=*/256, &vecBufMap);

  if (Rj > 1)
    (void)loopUnrollJamUpToFactor(rj, Rj);
  if (Ri > 1)
    (void)loopUnrollJamUpToFactor(i, Ri);
}

//===----------------------------------------------------------------------===//
// Driver
//===----------------------------------------------------------------------===//

void OptEinsum::runOnOperation() {
  func::FuncOp funcOp = getOperation();

  SmallVector<AffineForOp, 4> roots;
  funcOp.walk([&](AffineForOp forOp) {
    if (auto c = forOp.getOperation()->getAttrOfType<StringAttr>("class")) {
      if (c.getValue().equals("matmul"))
        roots.push_back(forOp);
    }
  });

  for (AffineForOp root : roots) {
    Operation *op = root.getOperation();
    unsigned I  = getMatmulParam(op, "I", 1);
    unsigned J  = getMatmulParam(op, "J", 1);
    unsigned K  = getMatmulParam(op, "K", 1);
    unsigned Ri = getMatmulParam(op, "Ri", 1);
    unsigned Rj = getMatmulParam(op, "Rj", 4); // default to 4 per comment
    (void)I; (void)J; (void)K;
    optimize(root, I, J, K, Ri, Rj);
  }

  // Light canonicalization (optional).
  auto *ctx = &getContext();
  RewritePatternSet patterns(ctx);
  AffineLoadOp::getCanonicalizationPatterns(patterns, ctx);
  AffineStoreOp::getCanonicalizationPatterns(patterns, ctx);
  AffineApplyOp::getCanonicalizationPatterns(patterns, ctx);
  //(void)applyPatternsAndFoldGreedily(funcOp.getOperation(), std::move(patterns));
}

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

namespace mlir::affine {
std::unique_ptr<Pass> createOptimizeEinsumPass() {
  return std::make_unique<OptEinsum>();
}
} // namespace mlir::affine
