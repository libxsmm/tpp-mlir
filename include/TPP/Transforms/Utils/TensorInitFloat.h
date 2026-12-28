//===- TensorInitFloat.h - MLIR Tensor Initialization ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Initializes tensors for kernel input/output handling with some reasonable
// distribution to allow for layout testing (reorder, pad) without vanishing
// or exploding values at the end of a large model (0.0 ~ 1.0).
//
//===----------------------------------------------------------------------===//

#ifndef TPP_TRANSFORMS_UTILS_TENSORINITFLOAT_H
#define TPP_TRANSFORMS_UTILS_TENSORINITFLOAT_H

#include "TPP/Transforms/Utils/TensorInit.h"
#include "TPP/Transforms/Utils/TensorInitRNG.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Types.h"

#include <algorithm>

// Base class for float values.
struct TensorInitFloat : public TensorInit<llvm::APFloat> {
  // Supported data types.
  // FP8 pure types: F8E5M2 (libxsmm BF8) and F8E4M3FN (libxsmm HF8).
  enum class DataType {
    AUTO,
    FP16,
    FP32,
    FP64,
    BF16,
    F8E8M0FNU,
    F8E5M2,
    F8E4M3FN,
    F4E2M1FN
  };

  static bool isTypeSupported(const mlir::Type &type) {
    return type.isF16() || type.isF32() || type.isF64() || type.isBF16() ||
           type.isFloat(8) || mlir::isa<mlir::Float4E2M1FNType>(type);
  }

  // Get data type from element type.
  static DataType getTensorInitDataType(mlir::Type type);

  TensorInitFloat(DataType type) : type(type) {}
  virtual ~TensorInitFloat() = default;

protected:
  // F8E8M0FNU conversion (by reference).
  static void toF8E8M0FNU(llvm::APFloat &value) {
    bool ignored;
    value.convert(llvm::APFloat::Float8E8M0FNU(),
                  llvm::APFloat::rmNearestTiesToEven, &ignored);
  }

  // F8E5M2 (libxsmm BF8) conversion (by reference).
  static void toF8E5M2(llvm::APFloat &value) {
    bool ignored;
    value.convert(llvm::APFloat::Float8E5M2(),
                  llvm::APFloat::rmNearestTiesToEven, &ignored);
  }

  // F8E4M3FN (libxsmm HF8) conversion (by reference).
  static void toF8E4M3FN(llvm::APFloat &value) {
    bool ignored;
    value.convert(llvm::APFloat::Float8E4M3FN(),
                  llvm::APFloat::rmNearestTiesToEven, &ignored);
  }

  // F4E2M1FN (OCP MXFP4 element) conversion (by reference).
  static void toF4E2M1FN(llvm::APFloat &value) {
    bool ignored;
    value.convert(llvm::APFloat::Float4E2M1FN(),
                  llvm::APFloat::rmNearestTiesToEven, &ignored);
  }

  // FP16 conversion (by reference).
  static void toFP16(llvm::APFloat &value) {
    bool ignored;
    value.convert(llvm::APFloat::IEEEhalf(), llvm::APFloat::rmNearestTiesToEven,
                  &ignored);
  }

  // FP32 conversion (by reference).
  static void toFP32(llvm::APFloat &value) {
    bool ignored;
    value.convert(llvm::APFloat::IEEEsingle(),
                  llvm::APFloat::rmNearestTiesToEven, &ignored);
  }

  // FP64 conversion (by reference).
  static void toFP64(llvm::APFloat &value) {
    bool ignored;
    value.convert(llvm::APFloat::IEEEdouble(),
                  llvm::APFloat::rmNearestTiesToEven, &ignored);
  }

  // BF16 conversion (by reference).
  static void toBF16(llvm::APFloat &value) {
    bool ignored;
    value.convert(llvm::APFloat::BFloat(), llvm::APFloat::rmNearestTiesToEven,
                  &ignored);
  }

  // Tensor element data type.
  DataType type;

  // Insert element indexed on the buffer.
  using TensorInit::insert;
  virtual void insert(size_t index, float value);

  // Insert element at the end of the buffer.
  using TensorInit::push;
  virtual void push(float value);

  // Convert value to the tensor's data type (by reference).
  void convertType(llvm::APFloat &value) override final;

  // Actual implementation that fills the buffer
  // To be implemented by derived classes.
  virtual void fillData() override = 0;
};

// Constant init (all-ones).
struct ConstantTensorInitFloat : TensorInitFloat {
  ConstantTensorInitFloat(DataType type) : TensorInitFloat(type) {}

  // Return a dense<1.0> repeated throughout the shape.
  mlir::FailureOr<mlir::DenseElementsAttr> get(mlir::ShapedType shape) override;

  void fillData() override { assert(false && "Should not be called"); }
};

// Random init (uniform).
struct RandomTensorInitFloat : TensorInitFloat {
  RandomTensorInitFloat(DataType type, int seed)
      : TensorInitFloat(type), generator(seed) {}

  // Next random uniform number.
  float next() { return generator.uniformFloat(); }

  // Return a dense<uniform(0.0, 1.0)> throughout the shape.
  void fillData() override;

private:
  // Random generator.
  TensorInitRNG generator;
};

// Random init (normal).
struct NormalTensorInitFloat : TensorInitFloat {
  NormalTensorInitFloat(DataType type, int seed)
      : TensorInitFloat(type), generator(seed) {}

  // Next random number.
  float next() {
    auto value = generator.normalFloat(0.0f, 0.2f);
    value = std::clamp(value, 0.0f, 1.0f);
    return value;
  }

  // Return a dense<normal(0.0, 1.0)> throughout the shape.
  void fillData() override;

private:
  // Random generator.
  TensorInitRNG generator;
};

// Identity init.
struct IdentityTensorInitFloat : TensorInitFloat {
  IdentityTensorInitFloat(DataType type)
      : TensorInitFloat(type) {}

  // Makes sure the shape is "square"
  bool checkShape(mlir::ShapedType shape) override {
    if (!TensorInit::checkShape(shape))
      return false;
    // Now the fields are set, compare all dims to be equal, 2D only for now
    return dims.size() == 2 && dims[0] == dims[1];
  }

  // Should not be called.
  float next() { assert(false && "Should not be called"); }

  // Return a diagonal of <1.0>s throughout the shape.
  void fillData() override;
};

// Random init (Quant).
struct QuantScaleTensorInitFloat : TensorInitFloat {
  QuantScaleTensorInitFloat(DataType type, int seed)
      : TensorInitFloat(type), generator(seed) {}

  // Method to set scale buffer.
  // A scale tensor is initialized in one of two modes:
  //
  //   1. Paired mode: The scale corresponds to a quantized data matrix; the
  //      integer initializer picks per-channel quantization scales while
  //      quantizing the data and hands them over via `setScaleBuffer` so that
  //      `data_int * scale == original_float`.
  //
  //   2. Standalone mode: The scale has no paired data matrix.
  void setScaleBuffer(const std::vector<llvm::APFloat> &newBuffer) {
    // Paired mode
    if (!newBuffer.empty()) {
      scaleBuffer = newBuffer;
      return;
    }

    // Standalone mode
    for (size_t i = 0; i < size; i++) {
      float value = generator.normalFloat(0.0f, 0.2f);
      if (value < 0.0f)
        value = -value;
      scaleBuffer.push_back(llvm::APFloat(value));
    }
  }

  // Should not be called.
  float next() { assert(false && "Should not be called"); }

  // Update internal buffer with rescale.
  void fillData() override;

private:
  // Scale buffer corresponding to quantized arguments.
  std::vector<llvm::APFloat> scaleBuffer;
  // Random generator.
  TensorInitRNG generator;
};

#endif // TPP_TRANSFORMS_UTILS_TENSORINITFLOAT_H
