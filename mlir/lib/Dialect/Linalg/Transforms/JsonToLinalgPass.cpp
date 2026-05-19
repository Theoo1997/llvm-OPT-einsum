//===- JsonToLinalgPass.cpp - Generate linalg.generic from JSON schedule ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Reads a JSON blueprint file describing an einsum tensor contraction and emits
// a func.func containing a linalg.generic whose iterator ordering, indexing
// maps, tensor shapes, and element types are all driven by the JSON.
//
// Features:
//   - Input and output packing via packed_shape / reassociation
//     (tensor.expand_shape / tensor.collapse_shape)
//   - Mixed-precision support: inputs are promoted to the output element type
//     via arith.extf (float) or arith.extsi (integer) before arithmetic
//   - tile_sizes from transform_pipeline are emitted as a func attribute
//     for consumption by the Transform dialect
//
// Usage:
//   mlir-opt input.mlir --generate-linalg-from-json='json-path=schedule.json'
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir {
#define GEN_PASS_DEF_JSONTOLINALG
#include "mlir/Dialect/Linalg/Passes.h.inc"
} // namespace mlir

using namespace mlir;

namespace {

struct JsonToLinalgPass : public impl::JsonToLinalgBase<JsonToLinalgPass> {

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = &getContext();
    OpBuilder builder(module.getBodyRegion());

    // ---- 1. Read and parse the JSON file --------------------------------
    auto fileOrErr = llvm::MemoryBuffer::getFile(jsonFilePath);
    if (!fileOrErr) {
      llvm::errs() << "error: could not open JSON file: " << jsonFilePath
                   << "\n";
      return signalPassFailure();
    }

    auto jsonValue = llvm::json::parse(fileOrErr.get()->getBuffer());
    if (!jsonValue) {
      llvm::errs() << "error: invalid JSON: "
                   << llvm::toString(jsonValue.takeError()) << "\n";
      return signalPassFailure();
    }

    llvm::json::Object *jsonObj = jsonValue->getAsObject();
    if (!jsonObj) {
      llvm::errs() << "error: top-level JSON is not an object\n";
      return signalPassFailure();
    }

    llvm::json::Object *blueprint =
        jsonObj->getObject("linalg_generic_blueprint");
    if (!blueprint) {
      llvm::errs() << "error: missing 'linalg_generic_blueprint' key\n";
      return signalPassFailure();
    }

    // ---- Helpers --------------------------------------------------------
    auto parseShape = [](llvm::json::Array *arr) -> SmallVector<int64_t> {
      SmallVector<int64_t> shape;
      for (auto &v : *arr)
        shape.push_back(v.getAsInteger().value());
      return shape;
    };

    auto parseMap = [&](llvm::StringRef mapStr) -> AffineMap {
      std::string full = "affine_map<" + mapStr.str() + ">";
      Attribute attr = mlir::parseAttribute(full, ctx);
      if (!attr) {
        llvm::errs() << "error: failed to parse affine map: " << full << "\n";
        return AffineMap();
      }
      auto mapAttr = attr.dyn_cast<AffineMapAttr>();
      if (!mapAttr) {
        llvm::errs() << "error: parsed attribute is not an AffineMapAttr\n";
        return AffineMap();
      }
      return mapAttr.getValue();
    };

    auto parseType = [&](llvm::StringRef typeStr) -> Type {
      if (typeStr == "f64") return builder.getF64Type();
      if (typeStr == "f32") return builder.getF32Type();
      if (typeStr == "f16") return builder.getF16Type();
      if (typeStr == "i64") return builder.getI64Type();
      if (typeStr == "i32") return builder.getI32Type();
      if (typeStr == "i16") return builder.getI16Type();
      if (typeStr == "i8")  return builder.getI8Type();
      llvm::errs() << "warning: unknown dtype '" << typeStr
                   << "', falling back to f32\n";
      return builder.getF32Type();
    };

    auto parseReassoc =
        [](llvm::json::Array *arr) -> SmallVector<SmallVector<int64_t>> {
      SmallVector<SmallVector<int64_t>> reassoc;
      for (auto &group : *arr) {
        SmallVector<int64_t> indices;
        for (auto &idx : *group.getAsArray())
          indices.push_back(idx.getAsInteger().value());
        reassoc.push_back(indices);
      }
      return reassoc;
    };

    // ---- 2. Parse inputs ------------------------------------------------
    SmallVector<Type> inputTensorTypes, outputTensorTypes;
    SmallVector<Type> packedInputTypes, packedOutputTypes;
    SmallVector<SmallVector<SmallVector<int64_t>>> inputReassocs, outputReassocs;
    SmallVector<AffineMap> indexingMaps;
    SmallVector<Type> blockArgElemTypes;

    auto *inputsArray = blueprint->getArray("inputs");
    if (!inputsArray) {
      llvm::errs() << "error: missing 'inputs' array\n";
      return signalPassFailure();
    }

    for (auto &inVal : *inputsArray) {
      auto *obj = inVal.getAsObject();
      if (!obj) {
        llvm::errs() << "error: input entry is not a JSON object\n";
        return signalPassFailure();
      }
      Type elem = parseType(obj->getString("dtype").value_or("f32"));
      auto *shapeArr = obj->getArray("shape");
      if (!shapeArr) {
        llvm::errs() << "error: input missing 'shape' array\n";
        return signalPassFailure();
      }
      auto shape = parseShape(shapeArr);
      inputTensorTypes.push_back(RankedTensorType::get(shape, elem));

      auto mapStr = obj->getString("map");
      if (!mapStr) {
        llvm::errs() << "error: input missing 'map' string\n";
        return signalPassFailure();
      }
      indexingMaps.push_back(parseMap(*mapStr));
      blockArgElemTypes.push_back(elem);

      if (auto *packedArr = obj->getArray("packed_shape")) {
        auto packedShape = parseShape(packedArr);
        packedInputTypes.push_back(RankedTensorType::get(packedShape, elem));
        auto *reassocArr = obj->getArray("reassociation");
        if (!reassocArr) {
          llvm::errs()
              << "error: input 'packed_shape' requires 'reassociation'\n";
          return signalPassFailure();
        }
        inputReassocs.push_back(parseReassoc(reassocArr));
      } else {
        packedInputTypes.push_back(RankedTensorType::get(shape, elem));
        inputReassocs.push_back({});
      }
    }

    // ---- 3. Parse outputs -----------------------------------------------
    auto *outputsArray = blueprint->getArray("outputs");
    if (!outputsArray) {
      llvm::errs() << "error: missing 'outputs' array\n";
      return signalPassFailure();
    }

    for (auto &outVal : *outputsArray) {
      auto *obj = outVal.getAsObject();
      if (!obj) {
        llvm::errs() << "error: output entry is not a JSON object\n";
        return signalPassFailure();
      }
      Type elem = parseType(obj->getString("dtype").value_or("f32"));
      auto *shapeArr = obj->getArray("shape");
      if (!shapeArr) {
        llvm::errs() << "error: output missing 'shape' array\n";
        return signalPassFailure();
      }
      auto shape = parseShape(shapeArr);
      outputTensorTypes.push_back(RankedTensorType::get(shape, elem));

      auto mapStr = obj->getString("map");
      if (!mapStr) {
        llvm::errs() << "error: output missing 'map' string\n";
        return signalPassFailure();
      }
      indexingMaps.push_back(parseMap(*mapStr));
      blockArgElemTypes.push_back(elem);

      if (auto *packedArr = obj->getArray("packed_shape")) {
        auto packedShape = parseShape(packedArr);
        packedOutputTypes.push_back(RankedTensorType::get(packedShape, elem));
        auto *reassocArr = obj->getArray("reassociation");
        if (!reassocArr) {
          llvm::errs()
              << "error: output 'packed_shape' requires 'reassociation'\n";
          return signalPassFailure();
        }
        outputReassocs.push_back(parseReassoc(reassocArr));
      } else {
        packedOutputTypes.push_back(RankedTensorType::get(shape, elem));
        outputReassocs.push_back({});
      }
    }

    // ---- 4. Parse iterator types ----------------------------------------
    SmallVector<utils::IteratorType> iteratorTypes;
    auto *itArray = blueprint->getArray("iterator_types");
    if (!itArray) {
      llvm::errs() << "error: missing 'iterator_types' array\n";
      return signalPassFailure();
    }

    for (const auto &it : *itArray) {
      auto s = it.getAsString();
      if (!s) {
        llvm::errs() << "error: iterator_types entry is not a string\n";
        return signalPassFailure();
      }
      if (*s == "parallel")
        iteratorTypes.push_back(utils::IteratorType::parallel);
      else if (*s == "reduction")
        iteratorTypes.push_back(utils::IteratorType::reduction);
      else {
        llvm::errs() << "error: unknown iterator type: " << *s << "\n";
        return signalPassFailure();
      }
    }

    // ---- 5. Validate consistency ----------------------------------------
    unsigned numDims = iteratorTypes.size();

    for (size_t i = 0; i < indexingMaps.size(); ++i) {
      if (!indexingMaps[i]) {
        llvm::errs() << "error: failed to parse affine map for operand " << i
                     << "\n";
        return signalPassFailure();
      }

      if (indexingMaps[i].getNumDims() != numDims) {
        llvm::errs() << "error: operand " << i << " map has "
                     << indexingMaps[i].getNumDims()
                     << " dims but iterator_types has " << numDims << "\n";
        return signalPassFailure();
      }

      // Determine expected tensor rank: use packed rank if packed, else
      // original.
      unsigned expectedRank = indexingMaps[i].getNumResults();
      unsigned actualRank;
      if (i < inputTensorTypes.size())
        actualRank =
            packedInputTypes[i].cast<RankedTensorType>().getRank();
      else {
        size_t outIdx = i - inputTensorTypes.size();
        actualRank =
            packedOutputTypes[outIdx].cast<RankedTensorType>().getRank();
      }

      if (expectedRank != actualRank) {
        llvm::errs() << "error: operand " << i << " has rank " << actualRank
                     << " but its affine map produces " << expectedRank
                     << " results\n";
        return signalPassFailure();
      }
    }

    // ---- 6. Create the function -----------------------------------------
    SmallVector<Type> allArgTypes;
    allArgTypes.append(inputTensorTypes.begin(), inputTensorTypes.end());
    allArgTypes.append(outputTensorTypes.begin(), outputTensorTypes.end());

    Location loc = builder.getUnknownLoc();
    StringRef opId = jsonObj->getString("op_id").value_or("einsum_kernel");
    auto funcType = builder.getFunctionType(allArgTypes, outputTensorTypes);
    auto funcOp = builder.create<func::FuncOp>(loc, opId, funcType);
    Block *entryBlock = funcOp.addEntryBlock();
    builder.setInsertionPointToEnd(entryBlock);

    SmallVector<Value> inputArgs, outputArgs;
    unsigned argIdx = 0;
    for (size_t i = 0; i < inputTensorTypes.size(); ++i)
      inputArgs.push_back(entryBlock->getArgument(argIdx++));
    for (size_t i = 0; i < outputTensorTypes.size(); ++i)
      outputArgs.push_back(entryBlock->getArgument(argIdx++));

    // ---- 7. Expand packed inputs and outputs ----------------------------
    SmallVector<Value> genericInputArgs, genericOutputArgs;

    for (size_t i = 0; i < inputArgs.size(); ++i) {
      if (!inputReassocs[i].empty()) {
        SmallVector<ReassociationIndices> reassoc;
        for (auto &group : inputReassocs[i])
          reassoc.push_back(
              ReassociationIndices(group.begin(), group.end()));
        genericInputArgs.push_back(builder.create<tensor::ExpandShapeOp>(
            loc, packedInputTypes[i], inputArgs[i], reassoc));
      } else {
        genericInputArgs.push_back(inputArgs[i]);
      }
    }

    for (size_t i = 0; i < outputArgs.size(); ++i) {
      if (!outputReassocs[i].empty()) {
        SmallVector<ReassociationIndices> reassoc;
        for (auto &group : outputReassocs[i])
          reassoc.push_back(
              ReassociationIndices(group.begin(), group.end()));
        genericOutputArgs.push_back(builder.create<tensor::ExpandShapeOp>(
            loc, packedOutputTypes[i], outputArgs[i], reassoc));
      } else {
        genericOutputArgs.push_back(outputArgs[i]);
      }
    }

    // ---- 8. Create linalg.generic ---------------------------------------
    auto genericOp = builder.create<linalg::GenericOp>(
        loc, /*resultTensorTypes=*/TypeRange(packedOutputTypes),
        genericInputArgs, genericOutputArgs, indexingMaps, iteratorTypes);

    // ---- 9. Build the body block (with mixed-precision promotion) -------
    Region &region = genericOp.getRegion();
    SmallVector<Location> blockArgLocs(blockArgElemTypes.size(), loc);
    Block *body =
        builder.createBlock(&region, {}, blockArgElemTypes, blockArgLocs);
    OpBuilder bodyBuilder = OpBuilder::atBlockEnd(body);

    // The accumulator type is the first output's element type. All
    // arithmetic is performed in this type; narrower inputs are promoted.
    Type accType = blockArgElemTypes[inputTensorTypes.size()];
    bool isFloat = llvm::isa<FloatType>(accType);

    auto promoteToAccType = [&](Value val) -> Value {
      if (val.getType() == accType)
        return val;
      if (isFloat)
        return bodyBuilder.create<arith::ExtFOp>(loc, accType, val);
      return bodyBuilder.create<arith::ExtSIOp>(loc, accType, val);
    };

    // Multiply all input scalars (promoted to accType).
    Value product = promoteToAccType(body->getArgument(0));
    for (size_t i = 1; i < inputTensorTypes.size(); ++i) {
      Value rhs = promoteToAccType(body->getArgument(i));
      if (isFloat)
        product = bodyBuilder.create<arith::MulFOp>(loc, product, rhs);
      else
        product = bodyBuilder.create<arith::MulIOp>(loc, product, rhs);
    }

    // Accumulate: out_elem + product.
    Value outAccum = body->getArgument(inputTensorTypes.size());
    Value result;
    if (isFloat)
      result = bodyBuilder.create<arith::AddFOp>(loc, outAccum, product);
    else
      result = bodyBuilder.create<arith::AddIOp>(loc, outAccum, product);

    bodyBuilder.create<linalg::YieldOp>(loc, result);

    // ---- 10. Collapse results and return --------------------------------
    builder.setInsertionPointAfter(genericOp);

    SmallVector<Value> returnValues;
    for (size_t i = 0; i < genericOp.getNumResults(); ++i) {
      if (!outputReassocs[i].empty()) {
        SmallVector<ReassociationIndices> reassoc;
        for (auto &group : outputReassocs[i])
          reassoc.push_back(
              ReassociationIndices(group.begin(), group.end()));
        returnValues.push_back(builder.create<tensor::CollapseShapeOp>(
            loc, outputTensorTypes[i], genericOp.getResult(i), reassoc));
      } else {
        returnValues.push_back(genericOp.getResult(i));
      }
    }

    builder.create<func::ReturnOp>(loc, returnValues);

    // ---- 11. Emit transform_pipeline metadata as func attributes --------
    if (auto *pipeline = jsonObj->getObject("transform_pipeline")) {
      if (auto *tileSizes = pipeline->getArray("tile_sizes")) {
        SmallVector<int64_t> sizes;
        for (auto &v : *tileSizes)
          sizes.push_back(v.getAsInteger().value());
        funcOp->setAttr("tile_sizes",
                        builder.getDenseI64ArrayAttr(sizes));
      }
      if (auto *outerTiles = pipeline->getArray("outer_tiles")) {
        SmallVector<int64_t> sizes;
        for (auto &v : *outerTiles)
          sizes.push_back(v.getAsInteger().value());
        funcOp->setAttr("outer_tiles",
                        builder.getDenseI64ArrayAttr(sizes));
      }
      // Optional loop_permutation: array of iterator indices in the desired
      // emission order. If absent, behavior is byte-identical to today.
      if (auto *loopPerm = pipeline->getArray("loop_permutation")) {
        SmallVector<int64_t> perm;
        for (auto &v : *loopPerm)
          perm.push_back(v.getAsInteger().value());
        funcOp->setAttr("loop_permutation",
                        builder.getDenseI64ArrayAttr(perm));
      }
      // Optional vector_width: SIMD vector width in elements, used by the
      // register-block second-level inner tile (N_inner = Rj * vector_width).
      // Absent => register-block path stays dormant.
      if (auto vw = pipeline->getInteger("vector_width")) {
        funcOp->setAttr("vector_width",
                        builder.getI64IntegerAttr(*vw));
      }
      // Optional iterator_roles: per-iterator role label aligned with
      // iterator_types. Recognized labels for register blocking: "M", "N",
      // "K". Other labels ("B", "K0", "K1", ...) are accepted and ignored
      // by the register-block path. Absent => register-block path skipped.
      if (auto *roles = pipeline->getArray("iterator_roles")) {
        SmallVector<Attribute> roleAttrs;
        for (auto &v : *roles)
          roleAttrs.push_back(builder.getStringAttr(v.getAsString().value()));
        funcOp->setAttr("iterator_roles",
                        builder.getArrayAttr(roleAttrs));
      }
      // Optional register_block: {Ri, Rj, K_inner, register_count}.
      // Triggers a second-level inner tile after C1 macro tile, sized to
      // produce Ri x Rj independent FMA accumulator chains. Budget
      // formula `Ri * Rj + Ri + 1 <= register_count` is validated in the
      // pass. Requires `vector_width` and `iterator_roles` to be set.
      if (auto *rb = pipeline->getObject("register_block")) {
        SmallVector<NamedAttribute> rbAttrs;
        if (auto ri = rb->getInteger("Ri"))
          rbAttrs.push_back(builder.getNamedAttr(
              "Ri", builder.getI64IntegerAttr(*ri)));
        if (auto rj = rb->getInteger("Rj"))
          rbAttrs.push_back(builder.getNamedAttr(
              "Rj", builder.getI64IntegerAttr(*rj)));
        if (auto ki = rb->getInteger("K_inner"))
          rbAttrs.push_back(builder.getNamedAttr(
              "K_inner", builder.getI64IntegerAttr(*ki)));
        if (auto rc = rb->getInteger("register_count"))
          rbAttrs.push_back(builder.getNamedAttr(
              "register_count", builder.getI64IntegerAttr(*rc)));
        funcOp->setAttr("register_block",
                        builder.getDictionaryAttr(rbAttrs));
      }
    }
  }
};

} // end anonymous namespace

std::unique_ptr<Pass> mlir::createJsonToLinalgPass() {
  return std::make_unique<JsonToLinalgPass>();
}
 