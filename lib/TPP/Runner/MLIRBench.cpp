//===- MLIRBench.cpp - MLIR Benchmark Producer -----------------*----C++-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Producer for benchmark wrapper methods. Upon selecting a Kernel to run, maps
// the arguments, random initialize them and call the Kernel as many times as
// requested, taking measurements and printing the result in the end.
//
//===----------------------------------------------------------------------===//

#include "TPP/Runner/MLIRBench.h"

#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/ErrorHandling.h"

#include "TPP/Dialect/Perf/PerfDialect.h"
#include "TPP/Dialect/Perf/PerfOps.h"
#include "TPP/Passes.h"
#include "TPP/Transforms/Utils/BuilderUtils.h"
#include "TPP/Transforms/Utils/TensorInit.h"
#include "TPP/Transforms/Utils/TensorInitFloat.h"
#include "TPP/Transforms/Utils/TensorInitInt.h"
#include "mlir/Transforms/Passes.h"

#include <algorithm>
#include <cmath>
#include <string>

using namespace mlir;

MLIRBench::MLIRBench(mlir::Operation *op, const MLIRBenchConfig &config)
    : builder(op->getContext()), unkLoc(builder.getUnknownLoc()) {
  seed = config.seed;
  identity = config.identity;
  backend = config.backend;
  initType = config.initType;
  offloadToDevice = config.offloadToDevice;
  replicationTargetGiB = config.replicationTargetGiB;
  replicationRandomInit = config.replicationRandomInit;

  module = dyn_cast<ModuleOp>(op);
  assert(module && "expected a 'builtin.Module' op");
}

LogicalResult MLIRBench::findKernel(StringRef name) {
  auto &moduleOps = getModuleBlock().getOperations();
  if (!name.empty()) {
    // If the user passed the entry point, use it
    for (auto &op : moduleOps) {
      func::FuncOp func = dyn_cast_or_null<func::FuncOp>(op);
      if (func && (func.getName() == name)) {
        kernel = func;
        break;
      }
    };
    // Needs to be in the func dialect, not LLVM
    if (!kernel)
      return module.emitError("Entry point " + name +
                              " not found as a func.func");

  } else if (moduleOps.size() == 1) {
    // Else, and there is only one function, use it
    kernel = dyn_cast_or_null<func::FuncOp>(moduleOps.front());
    if (!kernel)
      return module.emitError("Single function not in Func Dialect");

  } else {
    // If there is no entry function, and multiple functions, bail
    return module.emitError("No valid entry point, use mlir-runner");
  }

  // Ignore functions that return more than one result
  auto funcType = kernel.getFunctionType();
  if (funcType.getNumResults() > 1)
    return module.emitError("Multiple return values, use mlir-runner");

  return success();
}

LogicalResult MLIRBench::checkKernelSignature() {
  // If the function has no args or return values, just run it as is
  auto funcType = kernel.getFunctionType();
  if (funcType.getNumInputs() == 0 && funcType.getNumResults() == 0)
    return failure();

  return success();
}

LogicalResult MLIRBench::replaceSplatWithRandom() {
  if (!seed)
    return module.emitError("No seed for random init");

  // Only replace attribute if it's a dense splat
  auto replaceSplat = [&](ShapedType shape, Attribute attr) -> FailureOr<Attribute> {
    // We only change dense attributes that are splat
    auto value = dyn_cast<DenseElementsAttr>(attr);
    if (!value || !value.isSplat())
      return attr;
    // Validate element data type
    // Only positive data type (zero may be for ReLU, -1 for fill)
    auto elmTy = shape.getElementType();
    bool isTypeValid = false;
    if (TensorInitFloat::isTypeSupported(elmTy)) {
      auto elm = value.getSplatValue<FloatAttr>().getValueAsDouble();
      if (elm > 0.0)
        isTypeValid = true;
    }
    if (TensorInitInt::isTypeSupported(elmTy)) {
      auto elm = value.getSplatValue<IntegerAttr>().getValue();
      if (elm.sgt(0))
        isTypeValid = true;
    }
    if (!isTypeValid)
      return attr;
    // Generate a new random dense and return
    auto init = getTensorInit(initType, elmTy, nullptr, seed);
    return init->get(shape);
  };

  // Memrefs are memref.global values
  for (auto &op : module->getRegion(0).getOps()) {
    auto global = dyn_cast<memref::GlobalOp>(op);
    if (!global)
      continue;
    auto newAttr = replaceSplat(global.getType(), global.getInitialValueAttr());
    if (failed(newAttr))
      return failure();
    global.setInitialValueAttr(newAttr.value());
  }

  // Tensors are arith.constant values
  for (auto &op : kernel->getRegion(0).getOps()) {
    auto constant = dyn_cast<arith::ConstantOp>(op);
    if (!constant)
      continue;
    auto cstType = dyn_cast<ShapedType>(constant.getType());
    if (!cstType)
      continue;
    auto newAttr = replaceSplat(cstType, constant.getValueAttr());
    if (failed(newAttr))
      return failure();
    constant.setValueAttr(cast<TypedAttr>(newAttr.value()));
  }

  return success();
}

LogicalResult MLIRBench::renameKernel() {
  // Rename the entry point to something else and make the main the entry point
  // This is required because we can't change the original Name
  mainName = kernel.getName();
  auto newName = builder.getStringAttr("_" + mainName);
  kernel.setName(newName);

  return success();
}

LogicalResult MLIRBench::createKernelArgs() {
  // Clear current args and rebuild them from scratch
  kernelArgs.clear();

  // Create global dense memrefs (Module insertion point)
  auto &mainBody = getMainBlock();
  builder.setInsertionPointToStart(&mainBody);

  int argNum = 0;
  // We want to look at the next argument type for paired scale
  // arguments.Extract the argument types from the kernel function and create an
  // initializer for each of them based on the provided init type.
  auto funcType = kernel.getFunctionType();
  std::vector<Type> argTypes(funcType.getInputs().begin(),
                             funcType.getInputs().end());

  // When replication is requested, compute how many copies of the kernel
  // arguments are needed so that their combined footprint reaches the target
  // size. The actual replication (extra outer dimension + inner loop over the
  // replicas) is performed later, after bufferization, by the
  // `replicate-bench-args` pass operating on memrefs (so the replicas become
  // plain subviews without per-iteration allocations or copies). Here we only
  // compute the factor, record it for that pass, and keep it for the timing
  // normalization in getTimerStats(). This mirrors the "n_layers" replication
  // used by libxsmm's sfc_ca_gemm benchmark to defeat large L3 caches and
  // measure cold-cache GEMM performance.
  replicationFactor = 1;
  if (replicationTargetGiB > 0.0) {
    double footprintBytes = 0.0;
    for (auto argTy : argTypes) {
      auto shaped = dyn_cast<ShapedType>(argTy);
      if (!shaped)
        continue;
      if (!isa<TensorType>(argTy) || !shaped.hasStaticShape())
        return module.emitError(
            "Replication benchmarking requires statically shaped arguments");
      int64_t numElements = 1;
      for (auto d : shaped.getShape())
        numElements *= d;
      int64_t eltBytes =
          (shaped.getElementType().getIntOrFloatBitWidth() + 7) / 8;
      footprintBytes += static_cast<double>(numElements) *
                        static_cast<double>(eltBytes);
    }
    if (footprintBytes > 0.0) {
      double targetBytes = replicationTargetGiB * 1024.0 * 1024.0 * 1024.0;
      replicationFactor = std::max<int64_t>(
          1, static_cast<int64_t>(std::ceil(targetBytes / footprintBytes)));
    }
    // Record the factor for the post-bufferization replication pass.
    if (replicationFactor > 1) {
      module->setAttr("tpp.bench_replication_factor",
                      builder.getI64IntegerAttr(replicationFactor));
      // Request runtime random initialization of the replicated buffers so the
      // FMA units operate on non-trivial data (all-zero inputs run at an
      // unrealistically high frequency).
      if (replicationRandomInit)
        module->setAttr("tpp.bench_replication_random_init",
                        builder.getUnitAttr());
    }
  }

  for (unsigned i = 0; i < argTypes.size(); i++) {
    auto argTy = argTypes[i];
    auto nextArgTy = (i + 1 < argTypes.size()) ? argTypes[i + 1] : nullptr;
    auto argInitType = initType;
    // Requested an argument to be identity, must be 2D square
    if (argNum == identity) {
      ShapedType shape = dyn_cast<ShapedType>(argTy);
      if (shape && shape.getRank() == 2 &&
          shape.getDimSize(0) == shape.getDimSize(1)) {
        argInitType = TensorInitType::Identity;
      } else {
        return module.emitError("Invalid shape for identity init");
      }
    }

    // For quantized kernels output arguments, make the init type normal.
    auto funcType = kernel.getFunctionType();
    auto numOutputs = funcType.getNumResults();
    if (kernel.getArgumentTypes().size() - numOutputs ==
            static_cast<size_t>(argNum) &&
        argInitType == TensorInitType::Quant) {
      argInitType = TensorInitType::Normal;
    }

    // Scale arguments are paired with the input/weight matrices (positions 1
    // and 3) and, for requantization, the output scale (position 4). The output
    // matrix itself is forced to a Normal init above, so position 4 is only
    // treated as a scale in the requant case.
    bool isScaleArgument =
        argInitType == TensorInitType::Quant &&
        (argNum == 1 || argNum == 3 || argNum == 4);
    auto arg =
        TypeSwitch<Type, std::optional<Value>>(argTy)
            .Case<MemRefType>([&](auto memRefTy) {
              auto nextShapedType =
                  nextArgTy ? dyn_cast<ShapedType>(nextArgTy) : nullptr;
              auto nextMemrefType =
                  nextShapedType
                      ? MemRefType::get(nextShapedType.getShape(),
                                        nextShapedType.getElementType())
                      : nullptr;
              // Create a memref global
                Value data =
                    createDenseMemref(builder, module, argInitType, memRefTy,
                                      seed, nextMemrefType, isScaleArgument);
                return data;
            })
            .Case<TensorType>([&](auto tensorTy) {
              // Create a memref global and cast it to a tensor
              // to ensure that the buffer is writable and
              // bufferization does not insert extra
              // allocations + copies.
              auto memrefType = MemRefType::get(tensorTy.getShape(),
                                                tensorTy.getElementType());
              auto nextShapedType =
                  nextArgTy ? dyn_cast<ShapedType>(nextArgTy) : nullptr;
              auto nextMemrefType =
                  nextShapedType
                      ? MemRefType::get(nextShapedType.getShape(),
                                        nextShapedType.getElementType())
                      : nullptr;
              auto data =
                  createDenseMemref(builder, module, argInitType, memrefType,
                                    seed, nextMemrefType, isScaleArgument);
              return bufferization::ToTensorOp::create(builder,
                  unkLoc, tensorTy, data, /*restrict=*/true, /*writable=*/true);
            })
            .Default([&](auto t) { return std::nullopt; });

    if (!arg)
      return module.emitError("Cannot create kernel argument");
    kernelArgs.push_back({*arg, isScaleArgument ? KernelArg::Kind::SCALE
                                                : KernelArg::Kind::DATA});
    argNum++;
  }

  return success();
}

LogicalResult MLIRBench::createMainWrapper() {
  // Add a `main` function (with no args/rets) to handle init/tear down
  auto funcType = builder.getFunctionType({}, {});
  main = func::FuncOp::create(unkLoc, mainName, funcType);
  main.setVisibility(SymbolTable::Visibility::Public);
  auto *entryBlock = main.addEntryBlock();
  builder.setInsertionPointToEnd(entryBlock);
  module.push_back(main);

  return success();
}

Operation *MLIRBench::callKernel() {
  // Call the kernel
  SmallVector<Value> args;
  for (auto &arg : kernelArgs)
    args.push_back(arg.value);
  return func::CallOp::create(builder, unkLoc, kernel, args);
}

Value MLIRBench::createTimerLoop(unsigned iters) {
  // Allocates buffer for results
  auto count = getConstInt(builder, iters, 64);

  // Create perf benchmarking region, set insertion to inside the body
  auto bench = perf::BenchOp::create(builder, unkLoc, count, ValueRange{});
  builder.setInsertionPointToStart(bench.getBody());

  // Call the kernel, ignore output. When replication benchmarking is active
  // (replicationFactor > 1), the post-bufferization `replicate-bench-args` pass
  // wraps this call in a loop over the replicated argument buffers; here we just
  // emit the single call.
  [[maybe_unused]] auto *call = callKernel();
  assert(call && "Failed to generate a kernel call");

  // Revert insertion point and return the accumulation ID
  builder.setInsertionPointAfter(bench);

  // The first result is the timer deltas
  return bench.getResults()[0];
}

Value MLIRBench::getTimerStats(Value deltas) {
  // Num iterations is in the perf.bench op
  auto *bench = deltas.getDefiningOp();
  assert(isa<perf::BenchOp>(bench) && "Invalid delta definition");
  auto iters = cast<perf::BenchOp>(bench)->getOperand(0);

  // Mean is deltas / iters
  Value fIters =
      arith::UIToFPOp::create(builder, unkLoc, builder.getF64Type(), iters);

  // Each timed iteration runs `replicationFactor` kernel calls (one per
  // replica), so normalize by that factor to report the per-call time. This
  // keeps the reported throughput correct for the per-call BENCH_TOTAL_FLOPS,
  // matching the C benchmark where the flop count is scaled by the number of
  // replicas.
  if (replicationFactor > 1) {
    auto factor = arith::ConstantOp::create(
        builder, unkLoc,
        builder.getF64FloatAttr(static_cast<double>(replicationFactor)));
    fIters = arith::MulFOp::create(builder, unkLoc, fIters, factor);
  }

  auto div = arith::DivFOp::create(builder, unkLoc, deltas, fIters);
  return div.getResult();
}

void MLIRBench::printMean(Value mean) {
  assert(isa<mlir::Float64Type>(mean.getType()) && "Invalid mean type");
  vector::PrintOp::create(builder, unkLoc, mean);
}

void MLIRBench::printVector(Value vector) {
  auto op = vector;
  auto vectorValue = dyn_cast<VectorType>(vector.getType());
  auto elemType = vectorValue.getElementType();
  // vector.print does not support low-precision types; up-cast to f32.
  if (llvm::isa<Float8E5M2Type, Float8E4M3FNType>(elemType)) {
    // FP8 (E5M2/E4M3) has no native arithmetic on the target, so we cannot use
    // arith.extf here. Convert each lane to f32 using the libxsmm converters
    // exposed by the runtime (E5M2 = BF8, E4M3 = HF8).
    StringRef fnName = llvm::isa<Float8E5M2Type>(elemType)
                           ? "xsmm_convert_bf8_to_f32"
                           : "xsmm_convert_hf8_to_f32";
    Type i8Type = builder.getI8Type();
    Type f32Type = builder.getF32Type();
    // Declare the runtime converter once at module scope.
    auto fnDecl = dyn_cast_or_null<func::FuncOp>(module.lookupSymbol(fnName));
    if (!fnDecl) {
      OpBuilder::InsertionGuard g(builder);
      builder.setInsertionPointToStart(&getModuleBlock());
      auto fnType = builder.getFunctionType({i8Type}, {f32Type});
      fnDecl = func::FuncOp::create(builder, unkLoc, fnName, fnType);
      fnDecl.setPrivate();
    }
    auto shape = vectorValue.getShape();
    int64_t numElems = vectorValue.getNumElements();
    auto i8VecType = VectorType::get(shape, i8Type);
    Value i8Vec = arith::BitcastOp::create(builder, unkLoc, i8VecType, vector);
    auto f32VecType = VectorType::get(shape, f32Type);

    // Convert one FP8 lane at position `idx` of `i8Vec` to f32 and insert it
    // into `f32Vec`, returning the updated accumulator vector.
    auto convertLane = [&](Value f32Vec, OpFoldResult idx) -> Value {
      Value lane = vector::ExtractOp::create(builder, unkLoc, i8Vec,
                                             ArrayRef<OpFoldResult>{idx});
      Value converted =
          func::CallOp::create(builder, unkLoc, fnDecl, ValueRange{lane})
              .getResult(0);
      return vector::InsertOp::create(builder, unkLoc, converted, f32Vec,
                                      ArrayRef<OpFoldResult>{idx});
    };

    // Emitting one extract/call/insert per lane fully unrolled at compile time
    // would explode the IR for large vectors. Instead emit an scf.for loop
    // blocked by `unrollFactor`: the outer loop iterates over blocks of
    // `unrollFactor` lanes (unrolled here in the loop body), and a
    // compile-time-unrolled tail handles the leftover lanes. This keeps the
    // generated IR size bounded regardless of the vector length.
    constexpr int64_t unrollFactor = 128;
    Value f32Vec = arith::ConstantOp::create(
        builder, unkLoc, builder.getZeroAttr(f32VecType));
    int64_t numBlocks = numElems / unrollFactor;
    if (numBlocks > 0) {
      auto lb = getConstIndex(builder, 0);
      auto ub = getConstIndex(builder, numBlocks * unrollFactor);
      auto step = getConstIndex(builder, unrollFactor);
      auto loop = scf::ForOp::create(builder, unkLoc, lb, ub, step,
                                     ValueRange{f32Vec});
      {
        OpBuilder::InsertionGuard g(builder);
        builder.setInsertionPointToStart(loop.getBody());
        Value iv = loop.getInductionVar();
        Value acc = loop.getRegionIterArg(0);
        for (int64_t k = 0; k < unrollFactor; k++) {
          Value idx = k == 0 ? iv
                             : arith::AddIOp::create(builder, unkLoc, iv,
                                                     getConstIndex(builder, k));
          acc = convertLane(acc, idx);
        }
        scf::YieldOp::create(builder, unkLoc, ValueRange{acc});
      }
      f32Vec = loop.getResult(0);
    }
    // Compile-time-unrolled tail for the remaining (< unrollFactor) lanes.
    for (int64_t i = numBlocks * unrollFactor; i < numElems; i++)
      f32Vec = convertLane(f32Vec, builder.getIndexAttr(i));
    op = f32Vec;
  } else if (elemType.isBF16() || isa<Float4E2M1FNType>(elemType)) {
    // F4E2M1FN extf is expanded to integer ops by arith-expand-ops.
    VectorType vecType =
        VectorType::get(vectorValue.getShape(), builder.getF32Type());
    op = arith::ExtFOp::create(builder, unkLoc, vecType, vector, arith::FastMathFlagsAttr{});
  }
  vector::PrintOp::create(builder, unkLoc, op);
}

LogicalResult MLIRBench::printShapedType(mlir::Value val) {
  OpBuilder::InsertionGuard guard(builder);

  auto outputType = cast<ShapedType>(val.getType());
  assert(outputType && "expected a shaped type");

  Type outElmType = outputType.getElementType();

  // Can only print up to 2D sizes. If it's higher, flatten it to 2D
  auto rank = outputType.getRank();
  if (rank > 2) {
    // Higher dims into dim 1, last dim remains flat
    SmallVector<ReassociationIndices> assocIdx;
    assocIdx.push_back(llvm::to_vector(llvm::seq<int64_t>(0, rank - 1)));
    assocIdx.push_back(ReassociationIndices{rank - 1});

    // Reshape output
    if (auto tensor = dyn_cast<RankedTensorType>(outputType))
      val = tensor::CollapseShapeOp::create(builder, unkLoc, val, assocIdx);
    else if (auto memref = dyn_cast<MemRefType>(outputType))
      val = memref::CollapseShapeOp::create(builder, unkLoc, val, assocIdx);
    else
      llvm_unreachable("Unsupported output shaped type");

    // Update types
    outputType = cast<ShapedType>(val.getType());
  }

  // Read into a vector and print output
  // We don't want to alloc the whole tensor as a vector,
  // so we pick the inner dimension and iterate through the outer ones.
  VectorType vecType;
  auto lastDim = outputType.getRank() - 1;
  int64_t innerDims = outputType.getShape()[lastDim];
  vecType = VectorType::get(innerDims, outElmType);

  int64_t outerDim = 1;
  if (outputType.getRank() > 1)
    outerDim = outputType.getShape()[0];

  // Vector undefined value
  Value undefLengthCst = arith::ConstantOp::create(builder,
      unkLoc, getTypedAttr(builder, outElmType, 0.0));

  // Loop through the shaped type, transfer each dim to vector
  auto count = getConstIndex(builder, outerDim);
  auto zero = getConstIndex(builder, 0);
  auto one = getConstIndex(builder, 1);
  auto loop = scf::ForOp::create(builder, unkLoc, zero, count, one);
  builder.setInsertionPointToStart(loop.getBody());

  // Loop body
  auto beginIdx = loop.getInductionVar();
  auto vector = vector::TransferReadOp::create(builder,
      unkLoc, vecType, val,
      rank == 1 ? ValueRange{beginIdx} : ValueRange{beginIdx, zero},
      undefLengthCst);
  printVector(vector);

  // Finally lower to LLVM Dialect
  return success();
}

LogicalResult MLIRBench::printResult(Operation *kernelCall) {
  OpBuilder::InsertionGuard guard(builder);

  // Build print logic directly after the kernel call.
  builder.setInsertionPointAfter(kernelCall);

  // Kernels must return a single result
  Value result = kernelCall->getResult(0);
  return printShapedType(result);
}

LogicalResult MLIRBench::terminate() {
  // If we created a main at all...
  // return void and add func to Module
  if (main) {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToEnd(&getMainBlock());
    func::ReturnOp::create(builder, unkLoc);
  }

  return success();
}

//----------------------- Helpers & private methods

Block &MLIRBench::getModuleBlock() {
  return module->getRegions().front().front();
}

Block &MLIRBench::getMainBlock() { return main.getBody().front(); }

LogicalResult MLIRBench::emitError(llvm::Twine desc) {
  return module.emitError(desc);
}
