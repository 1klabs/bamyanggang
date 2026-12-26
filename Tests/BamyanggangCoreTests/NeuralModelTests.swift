import CoreML
import CoreVideo
import Foundation
import MLX
import Testing
@testable import BamyanggangCore

/// The desire windows are made on the CPU: against MLX's max, with an odd value in each place of a window.
@Test(arguments: [Float.nan, .infinity, -.infinity, -0.0, 7e4, 1e-8, 1]) func planDesireWindows(odd: Float) throws {
  for place in 0..<4 {
    var q = (0..<132 * 8).map { _ in Float.random(in: -3...3) }
    q[(12 * 4 + place) * 8 + 2] = odd
    var c = [Float16](repeating: 0, count: 9 * 204)
    c.withUnsafeMutableBufferPointer { NeuralModel.writeCondition($0.baseAddress!, stride: 204, q, [1, 0], [0.25, 0.4]) }
    let want = MLXArray(q, [33, 4, 8]).max(axis: 1).asType(.float16).asArray(Float16.self)
    for f in 0..<9 {
      #expect((0..<200).allSatisfy { let (x, y) = (c[f * 204 + $0], want[f * 8 + $0]); return x == y || (x.isNaN && y.isNaN) })
      #expect(c[(f * 204 + 200)..<(f * 204 + 204)].elementsEqual([1, 0, 0.25, 0.4]))
    }
  }
}

/// A folder's mode comes from what is in it.
@Test func modesOfFolders() throws {
  let dir = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: dir) }
  #expect(!ModelMode.isModel(dir))
  try Data(#"{"format":"t","metadata":{"model_checkpoint":"t","output_slices":{}},"inputs":[],"outputs":[],"nodes":[]}"#.utf8).write(to: dir.appending(path: "graph.json"))
  #expect(!ModelMode.isModel(dir))
  let weights = dir.appending(path: "weights.safetensors")
  try save(arrays: ["w": MLXArray([1, 2, 3])], url: weights)
  #expect(ModelMode.isModel(dir) && ModelMode.of(dir) == .fp16)
  try FileManager.default.removeItem(at: weights)
  try save(arrays: ["w.int8": MLXArray([1, 2, 3])], url: weights)
  #expect(ModelMode.of(dir) == .int8)
  try FileManager.default.removeItem(at: weights)
  try FileManager.default.createDirectory(at: dir.appending(path: "neural.mlmodelc"), withIntermediateDirectories: true)
  #expect(ModelMode.isModel(dir) && ModelMode.of(dir) == .neuralEngine)
}

/// Core ML's silent fallback to the CPU is refused.
@Test func refusesModelsOnTheCPU() throws {
  try NeuralModel.check(fastest: 23)
  #expect(throws: NeuralError.self) { try NeuralModel.check(fastest: 244) }
}

/// Core ML is called with the class the Neural Engine goes by, though the frames come from a real-time thread, which has none.
@Test func callsFromAThreadWithAClass() throws {
  let caller = Caller()
  BigStack.setRealtime(true)
  defer { BigStack.setRealtime(false) }
  let (own, inside) = try BigStack.run { Result { (qos_class_self(), try caller.run { qos_class_self() }) } }.get()
  #expect(own == QOS_CLASS_UNSPECIFIED && inside == QOS_CLASS_USER_INTERACTIVE)
  for i in 0..<1000 { #expect(try caller.run { i } == i) }
  #expect(throws: NeuralError.self) { try caller.run { throw NeuralError.tooSlow(1) } }
  #expect(try caller.run { 1 } == 1)
}

@Test func float16FinitenessAndSimdConversionsMatchScalar() {
  // Exhaustively verify all 65,536 IEEE-754 binary16 bit patterns.
  let allBits = (0..<65536).map { UInt16($0) }
  for bits in allBits {
    var single = bits
    let fast = NeuralModel.allFiniteFloat16(&single, count: 1)
    let exact = Float(Float16(bitPattern: bits)).isFinite
    #expect(fast == exact, "mismatch for Float16 bit pattern 0x\(String(bits, radix: 16))")
  }
  // Verify SIMD batch scan finds non-finite at any lane offset and passes on finite buffers.
  let finite = (0..<1031).map { Float16(Float($0) * 0.25 - 100.0).bitPattern }
  #expect(finite.withUnsafeBufferPointer { NeuralModel.allFiniteFloat16($0.baseAddress!, count: $0.count) })
  for badIdx in [0, 1, 7, 8, 511, 1024, 1030] {
    var copy = finite
    copy[badIdx] = Float16.nan.bitPattern
    #expect(!copy.withUnsafeBufferPointer { NeuralModel.allFiniteFloat16($0.baseAddress!, count: $0.count) })
    copy[badIdx] = Float16.infinity.bitPattern
    #expect(!copy.withUnsafeBufferPointer { NeuralModel.allFiniteFloat16($0.baseAddress!, count: $0.count) })
  }
  // Verify SIMD UInt8 -> Float16 dual conversion matches scalar Float16(u8) bit-for-bit across all 256 byte values + tail.
  let bytes = (0..<263).map { UInt8($0 % 256) }
  var dstA = [Float16](repeating: 0, count: bytes.count)
  var dstB = [Float16](repeating: 0, count: bytes.count)
  bytes.withUnsafeBufferPointer { s in
    dstA.withUnsafeMutableBufferPointer { a in
      dstB.withUnsafeMutableBufferPointer { b in
        NeuralModel.convertUInt8ToFloat16Dual(src: s.baseAddress!, dstA: a.baseAddress!, dstB: b.baseAddress!, count: bytes.count)
      }
    }
  }
  for i in 0..<bytes.count {
    let want = Float16(bytes[i]).bitPattern
    #expect(dstA[i].bitPattern == want && dstB[i].bitPattern == want)
  }
  // Verify SIMD Float16 -> Float32 conversion matches scalar Float(h) bit-for-bit.
  var f32 = [Float](repeating: 0, count: finite.count)
  let halfs = finite.map { Float16(bitPattern: $0) }
  halfs.withUnsafeBufferPointer { h in
    f32.withUnsafeMutableBufferPointer { f in
      NeuralModel.convertFloat16ToFloat32(src: h.baseAddress!, dst: f.baseAddress!, count: halfs.count)
    }
  }
  for i in 0..<halfs.count {
    #expect(f32[i].bitPattern == Float(halfs[i]).bitPattern)
  }
}

@Test func desireRingBufferMatchesLinearShift() {
  var linear = [Float](repeating: 0, count: 132 * 8)
  var ring = [Float](repeating: 0, count: 132 * 8)
  var head = 0
  var groups = [Float16](repeating: 0, count: 33 * 8)
  var cLinear = [Float16](repeating: 0, count: 9 * 204)
  var cRing = [Float16](repeating: 0, count: 9 * 204)
  for step in 0..<200 {
    let d = (0..<8).map { j in Float((step * 7 + j) % 13) * 0.25 }
    linear.removeFirst(8)
    linear += d
    for j in 0..<8 { ring[head + j] = d[j] }
    head = head + 8 == 132 * 8 ? 0 : head + 8
    cLinear.withUnsafeMutableBufferPointer { NeuralModel.writeCondition($0.baseAddress!, stride: 204, linear, [1, 0], [0.25, 0.75]) }
    cRing.withUnsafeMutableBufferPointer {
      NeuralModel.writeConditionRing($0.baseAddress!, stride: 204, queue: ring, head: head, groups: &groups,
                                     traffic0: 1, traffic1: 0, action0: 0.25, action1: 0.75)
    }
    #expect(cLinear == cRing)
  }
}

@Test func float32FinitenessAndInputNormLUT() {
  let vals = (0..<263).map { Float($0) * 0.5 - 50.0 }
  #expect(vals.withUnsafeBufferPointer { NeuralModel.allFiniteFloat32($0.baseAddress!, count: $0.count) })
  for idx in [0, 7, 8, 255, 262] {
    var copy = vals
    copy[idx] = .nan
    #expect(!copy.withUnsafeBufferPointer { NeuralModel.allFiniteFloat32($0.baseAddress!, count: $0.count) })
    copy[idx] = -.infinity
    #expect(!copy.withUnsafeBufferPointer { NeuralModel.allFiniteFloat32($0.baseAddress!, count: $0.count) })
  }
  let mean = Float16(127.5), std = Float16(63.75)
  let lut = (0..<256).map { (Float16($0) - mean) / std }
  let bytes = (0..<263).map { UInt8($0 % 256) }
  var a = [Float16](repeating: 0, count: bytes.count)
  var b = [Float16](repeating: 0, count: bytes.count)
  bytes.withUnsafeBufferPointer { sp in
    lut.withUnsafeBufferPointer { lp in
      a.withUnsafeMutableBufferPointer { ap in
        b.withUnsafeMutableBufferPointer { bp in
          NeuralModel.convertUInt8ToFloat16DualLUT(src: sp.baseAddress!, dstA: ap.baseAddress!, dstB: bp.baseAddress!, lut: lp.baseAddress!, count: bytes.count)
        }
      }
    }
  }
  for i in 0..<bytes.count {
    let want = ((Float16(bytes[i]) - mean) / std).bitPattern
    #expect(a[i].bitPattern == want && b[i].bitPattern == want)
  }
}

/// The arrays shared with the Neural Engine: zeroed IOSurfaces, laid out the way they are filled and read.
@Test(arguments: [
  ([1, 24, 128, 256], [786432, 32768, 256, 1]),
  ([1, 8, 32, 512], [131072, 16384, 512, 1]),
  ([1, 9, 204], [2016, 224, 1]),
  ([1, 16384], [16384, 1]),
  ([1, 18452], [18464, 1]),
]) func pixelBackedArrays(shape: [Int], strides: [Int]) throws {
  let (array, buffer) = try #require(NeuralModel.makePixelBackedMultiArray(shape: shape))
  #expect(CVPixelBufferGetIOSurface(buffer) != nil && array.pixelBuffer === buffer)
  #expect(array.dataType == .float16 && array.count == shape.reduce(1, *))
  #expect(array.shape.map(\.intValue) == shape && array.strides.map(\.intValue) == strides)
  let bytes = CVPixelBufferGetBytesPerRow(buffer) * CVPixelBufferGetHeight(buffer)
  #expect(bytes == shape[0] * strides[0] * 2)
  // zeros, the padding too
  array.withUnsafeBytes { raw in #expect(raw.count == bytes && raw.allSatisfy { $0 == 0 }) }
}

@Test func pixelBackedArraysOfNoUsableShape() {
  for shape in [[], [204], [1, 0], [0, 204]] { #expect(NeuralModel.makePixelBackedMultiArray(shape: shape) == nil) }
}

/// Padding between the rows changes nothing in them, isn't written to, and doesn't count for the limit.
@Test(arguments: [Float16.nan, .infinity, 65504, 0]) func conditionRowsWithPadding(padding: Float16) {
  var q = (0..<132 * 8).map { _ in Float.random(in: -3...3) }
  func write(stride: Int) -> [Float16] {
    var c = [Float16](repeating: padding, count: 9 * stride), groups = [Float16](repeating: 0, count: 33 * 8)
    c.withUnsafeMutableBufferPointer {
      NeuralModel.writeConditionRing($0.baseAddress!, stride: stride, queue: q, head: 40, groups: &groups,
                                     traffic0: 1, traffic1: 0, action0: 0.25, action1: 0.4)
    }
    return c
  }
  func usable(_ c: [Float16], stride: Int, limit: Float) -> Bool {
    c.withUnsafeBufferPointer { NeuralModel.conditionIsUsable($0.baseAddress!, stride: stride, limit: limit) }
  }
  let plain = write(stride: 204), padded = write(stride: 224)
  for f in 0..<9 {
    #expect((0..<204).allSatisfy { padded[f * 224 + $0].bitPattern == plain[f * 204 + $0].bitPattern })
    #expect((204..<224).allSatisfy { padded[f * 224 + $0].bitPattern == padding.bitPattern })
  }
  // the largest row is the exact place where the answer changes
  let largest = (0..<9).map { f in (0..<204).reduce(Float(0)) { $0 + abs(Float(plain[f * 204 + $1])) } }.max()!
  for (c, stride) in [(plain, 204), (padded, 224)] {
    #expect(!usable(c, stride: stride, limit: largest) && usable(c, stride: stride, limit: largest.nextUp))
    // values that aren't usable are found at both ends of the first and the last row
    for at in [0, 203, 8 * stride, 8 * stride + 203] {
      for bad in [Float16.nan, .infinity, -.infinity] {
        var copy = c
        copy[at] = bad
        #expect(!usable(copy, stride: stride, limit: largest.nextUp))
      }
    }
  }
  // a desire too large for half precision
  q[500] = 1e9
  #expect(!usable(write(stride: 204), stride: 204, limit: 1e6) && !usable(write(stride: 224), stride: 224, limit: 1e6))
}

/// Every byte value in every lane, every length of the tail, and nothing written past the end.
@Test func inputNormLUTMatchesScalar() {
  let mean = Float16(127.5), std = Float16(63.75), guardValue = Float16(-999)
  let lut = (0..<256).map { (Float16($0) - mean) / std }
  func check(_ bytes: [UInt8]) {
    var a = [Float16](repeating: guardValue, count: bytes.count + 16), b = a
    bytes.withUnsafeBufferPointer { s in
      a.withUnsafeMutableBufferPointer { a in
        b.withUnsafeMutableBufferPointer { b in
          NeuralModel.convertUInt8ToFloat16DualLUT(src: s.baseAddress!, dstA: a.baseAddress!, dstB: b.baseAddress!, lut: lut, count: bytes.count)
        }
      }
    }
    let want = (bytes.map { lut[Int($0)] } + [Float16](repeating: guardValue, count: 16)).map(\.bitPattern)
    #expect(a.map(\.bitPattern) == want && b.map(\.bitPattern) == want)
  }
  for lane in 0..<16 { check((0..<256).map { UInt8(($0 + lane) % 256) }) }
  for count in 1...49 { check((0..<count).map { UInt8(($0 * 37 + 11) % 256) }) }
  check((0..<263).map { UInt8($0 % 256) })
}
