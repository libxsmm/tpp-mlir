// RUN: tpp-opt %s -emulate-fp4-memrefs -split-input-file | FileCheck %s

// CHECK: memref.global "private" @fp4_splat : memref<4xi8> = dense<34>
// CHECK: memref.global "private" @fp4_dense : memref<2xi8> = dense<[33, 24]>
memref.global "private" @fp4_splat : memref<2x4xf4E2M1FN> = dense<1.0>
memref.global "private" @fp4_dense : memref<4xf4E2M1FN> = dense<[0.5, 1.0, -0.0, 0.5]>

// CHECK-LABEL: func.func @get_global
// CHECK: memref.get_global @fp4_splat : memref<4xi8>
func.func @get_global() -> memref<2x4xf4E2M1FN> {
  %0 = memref.get_global @fp4_splat : memref<2x4xf4E2M1FN>
  return %0 : memref<2x4xf4E2M1FN>
}

// -----

// CHECK-LABEL: func.func @arg_subview_load(
// CHECK-SAME:    %[[ARG:.+]]: memref<1048576xi8>, %[[I:.+]]: index, %[[J:.+]]: index
// CHECK:         %[[IDX:.+]] = affine.apply #{{.+}}()[%[[I]], %[[J]]]
// CHECK:         %[[LOAD:.+]] = vector.load %[[ARG]][%[[IDX]]] : memref<1048576xi8>, vector<64xi8>
// CHECK:         vector.bitcast %[[LOAD]] : vector<64xi8> to vector<128xf4E2M1FN>
func.func @arg_subview_load(%m: memref<32x64x128x8xf4E2M1FN>, %i: index,
                            %j: index) -> vector<128xf4E2M1FN> {
  %c0 = arith.constant 0 : index
  %s = memref.subview %m[%i, %j, 0, 0] [1, 1, 32, 8] [1, 1, 1, 1]
      : memref<32x64x128x8xf4E2M1FN>
        to memref<1x1x32x8xf4E2M1FN, strided<[65536, 1024, 8, 1], offset: ?>>
  %v = vector.load %s[%c0, %c0, %c0, %c0]
      : memref<1x1x32x8xf4E2M1FN, strided<[65536, 1024, 8, 1], offset: ?>>,
        vector<128xf4E2M1FN>
  return %v : vector<128xf4E2M1FN>
}

// Other sub-byte memrefs keep their layout.
// CHECK-LABEL: func.func @non_fp4(
// CHECK-SAME:    memref<8xi4>
// CHECK:         vector.load {{.*}} : memref<8xi4>, vector<8xi4>
func.func @non_fp4(%m: memref<8xi4>) -> vector<8xi4> {
  %c0 = arith.constant 0 : index
  %v = vector.load %m[%c0] : memref<8xi4>, vector<8xi4>
  return %v : vector<8xi4>
}
