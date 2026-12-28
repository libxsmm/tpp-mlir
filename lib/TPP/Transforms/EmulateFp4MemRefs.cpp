//===- EmulateFp4MemRefs.cpp ---------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/NarrowTypeEmulationConverter.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/ControlFlow/Transforms/StructuralTypeConversions.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir {
namespace tpp {
#define GEN_PASS_DEF_EMULATEFP4MEMREFS
#include "TPP/Passes.h.inc"
} // namespace tpp
} // namespace mlir

using namespace mlir;

namespace {

static bool isFp4MemRef(Type type) {
  auto memrefTy = dyn_cast<MemRefType>(type);
  return memrefTy && isa<Float4E2M1FNType>(memrefTy.getElementType());
}

// Packs a dense f4 initializer into `newTy` bytes, element 2i in the low
// nibble.
static DenseElementsAttr packDenseFp4(DenseElementsAttr dense,
                                      MemRefType newTy) {
  auto bytesTy =
      RankedTensorType::get(newTy.getShape(), newTy.getElementType());
  auto nibbleOf = [](const APFloat &value) {
    return static_cast<uint8_t>(value.bitcastToAPInt().getZExtValue() & 0xF);
  };
  if (dense.isSplat()) {
    uint8_t nibble = nibbleOf(dense.getSplatValue<APFloat>());
    return DenseElementsAttr::get(
        bytesTy, APInt(8, static_cast<uint8_t>(nibble | (nibble << 4))));
  }

  SmallVector<APInt> bytes(bytesTy.getNumElements(), APInt(8, 0));
  for (auto [idx, value] : llvm::enumerate(dense.getValues<APFloat>()))
    bytes[idx / 2] |= APInt(8, nibbleOf(value) << (4 * (idx % 2)));
  return DenseElementsAttr::get(bytesTy, bytes);
}

struct ConvertFp4Global final : OpConversionPattern<memref::GlobalOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(memref::GlobalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newTy = getTypeConverter()->convertType<MemRefType>(op.getType());
    if (!newTy)
      return rewriter.notifyMatchFailure(op, "unsupported memref type");

    Attribute initialValue = op.getInitialValueAttr();
    if (auto dense = dyn_cast_if_present<DenseElementsAttr>(initialValue))
      initialValue = packDenseFp4(dense, newTy);
    else if (initialValue && !isa<UnitAttr>(initialValue))
      return rewriter.notifyMatchFailure(op, "unsupported initial value");

    rewriter.replaceOpWithNewOp<memref::GlobalOp>(
        op, op.getSymName(), op.getSymVisibilityAttr(), newTy, initialValue,
        op.getConstant(), op.getAlignmentAttr());
    return success();
  }
};

struct ConvertFp4GetGlobal final : OpConversionPattern<memref::GetGlobalOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(memref::GetGlobalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newTy = getTypeConverter()->convertType<MemRefType>(op.getType());
    if (!newTy)
      return rewriter.notifyMatchFailure(op, "unsupported memref type");

    rewriter.replaceOpWithNewOp<memref::GetGlobalOp>(op, newTy, op.getName());
    return success();
  }
};

// The upstream load/store emulation reads the static strides of the original
// memref through memref.extract_strided_metadata. For memrefs without an
// allocating producer (e.g. function arguments) that op is left unused.
struct EraseUnusedExtractStridedMetadata final
    : OpConversionPattern<memref::ExtractStridedMetadataOp> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(memref::ExtractStridedMetadataOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op->use_empty())
      return rewriter.notifyMatchFailure(op, "metadata is used");
    rewriter.eraseOp(op);
    return success();
  }
};

struct EmulateFp4MemRefs
    : public tpp::impl::EmulateFp4MemRefsBase<EmulateFp4MemRefs> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = &getContext();

    bool hasFp4MemRef = false;
    module.walk([&](Operation *op) {
      auto hasFp4 = [](Type type) { return isFp4MemRef(type); };
      if (llvm::any_of(op->getOperandTypes(), hasFp4) ||
          llvm::any_of(op->getResultTypes(), hasFp4))
        hasFp4MemRef = true;
      if (auto global = dyn_cast<memref::GlobalOp>(op))
        hasFp4MemRef |= isFp4MemRef(global.getType());
      if (auto func = dyn_cast<func::FuncOp>(op))
        hasFp4MemRef |= llvm::any_of(func.getArgumentTypes(), hasFp4);
      return hasFp4MemRef ? WalkResult::interrupt() : WalkResult::advance();
    });
    if (!hasFp4MemRef)
      return;

    // Subviews are only emulated in limited cases; fold them into their users.
    {
      RewritePatternSet patterns(ctx);
      memref::populateFoldMemRefAliasOpPatterns(patterns);
      if (failed(applyPatternsGreedily(module, std::move(patterns))))
        return signalPassFailure();
    }

    arith::NarrowTypeEmulationConverter typeConverter(/*targetBitwidth=*/8);
    memref::populateMemRefNarrowTypeEmulationConversions(typeConverter);
    // Only f4E2M1FN memrefs are repacked; other sub-byte memrefs (e.g. i1) keep
    // their layout.
    typeConverter.addConversion([](MemRefType ty) -> std::optional<Type> {
      if (isFp4MemRef(ty))
        return std::nullopt;
      return ty;
    });

    ConversionTarget target(*ctx);
    auto isLegal = [&](Operation *op) { return typeConverter.isLegal(op); };
    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
      return typeConverter.isSignatureLegal(op.getFunctionType()) &&
             typeConverter.isLegal(&op.getBody());
    });
    target.addDynamicallyLegalOp<func::CallOp, func::ReturnOp>(isLegal);
    target.addDynamicallyLegalDialect<
        arith::ArithDialect, vector::VectorDialect, memref::MemRefDialect,
        affine::AffineDialect>(isLegal);
    target.addDynamicallyLegalOp<memref::GlobalOp>(
        [&](memref::GlobalOp op) { return !isFp4MemRef(op.getType()); });

    RewritePatternSet patterns(ctx);
    arith::populateArithNarrowTypeEmulationPatterns(typeConverter, patterns);
    memref::populateMemRefNarrowTypeEmulationPatterns(
        typeConverter, patterns, /*disableAtomicRMW=*/false,
        /*assumeAligned=*/true);
    vector::populateVectorNarrowTypeEmulationPatterns(
        typeConverter, patterns, /*disableAtomicRMW=*/false,
        /*assumeAligned=*/true);
    scf::populateSCFStructuralTypeConversionsAndLegality(typeConverter,
                                                         patterns, target);
    cf::populateCFStructuralTypeConversionsAndLegality(typeConverter, patterns,
                                                       target);
    patterns.add<ConvertFp4Global, ConvertFp4GetGlobal,
                 EraseUnusedExtractStridedMetadata>(typeConverter, ctx);

    if (failed(applyPartialConversion(module, target, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
