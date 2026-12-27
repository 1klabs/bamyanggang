import CoreML
import CoreVideo
import CryptoKit
import Foundation
import os
import Synchronization

/// A big model on the Neural Engine, through a Core ML model made by tools/coreml/convert.py: a folder with `graph.json` and
/// `neural.mlmodelc`. Everything but the queues is in that model. It leaves the GPU alone and draws far less power than it, and
/// rounds in its own way: outputs are as close to exact arithmetic as the GPU's, but not the same bits.
public final class NeuralModel {
  public static func file(in directory: URL) -> URL { directory.appending(path: "neural.mlmodelc") }
  public static func exists(in directory: URL) -> Bool { FileManager.default.fileExists(atPath: file(in: directory).path) }

  /// The graphs whose queues `step` keeps, read the way it reads them.
  static let supported: Set<String> = [
    "4f9c7c4b6c9bf5eefe2f52baec4b0d93582a90127d6e48f9392c2de99cfca24b",  // Impala v1.2
    "e2b783ecc4c2b693de0a55b14b10c9d4805e9626c5901348cd965a36a8e248f8",  // Impala, Impala v1.1, Springbock, Warthog, Fairy Tale, Fairy Tale v1.1
    "3afc6489ba52c5e30d20310c4a3d707c0752c5f1738a46a9d35e79b57f397ecb",  // Behavior Conditioning
    "1a08415f3a4787da99ed59e490bf8f8e25094eccf2f96bdae65f023d5b2c6a71",  // Light Speed 2, Flip Flop
    "57cae038ba742bae3115c40bd2b4341a6f1f3bd1c1c52ee210d3c2acac9d08e0",  // Light Speed, Train Track
    "bac6b30b5f575f97f535eb10261e86528f5144806e478cbebb00f92fb12cf857",  // Mountain Dew: the same but for the name of one weight
  ]

  /// What a session carries between frames, kept as the model takes it.
  final class State {
    var images: [Float16]                                                        // 5 slots of [2, 6, 128, 256]
    var features = [Float16](repeating: 0, count: 128 * NeuralModel.featureCount) // 128 slots of [32, 512]
    var desire = [Float](repeating: 0, count: 132 * 8)
    var desireHead = 0
    var conditionGroups = [Float16](repeating: 0, count: 33 * 8)
    var frame = 0

    init(initialImageValue: Float16 = 0) {
      images = [Float16](repeating: initialImageValue, count: 5 * NeuralModel.imageCount)
    }
  }

  static let imageCount = 2 * 6 * 128 * 256, featureCount = 16384, outputCount = 18452, sentCount = 2068
  private let model: MLModel
  private let images, history, condition: MLMultiArray
  /// Elements from one row of `condition` to the next: 204, or more where an IOSurface pads its rows.
  private let conditionRowStride: Int
  /// The memory of the arrays Core ML shares with the Neural Engine, kept for as long as they are used.
  private let pixelBuffers: [CVPixelBuffer]
  private let input: MLDictionaryFeatureProvider
  private let predictOptions: MLPredictionOptions
  /// True when the compiled model returns split `(sent_outputs [1, 2068] fp32, hidden_state [1, 16384] fp16)` directly.
  private let hasSplitOutputs: Bool
  /// Optional 256-entry exact Float16 lookup table when `input_norm` (`mean,std`) is offloaded from the ANE graph.
  private let inputNormLUT: [Float16]?
  let initialImageValue: Float16
  /// From here on the conditioning values overflow half precision in the graph, and MLX's outputs aren't numbers. The Neural Engine
  /// hides that, and NaN as well, and answers with something that looks fine. So the inputs are checked instead.
  private let conditionLimit: Float
  private let companion = Companion()
  private let caller = Caller()
  /// Off only to measure what it does (`neural-bench --no-companion`).
  public var usesCompanion = true
  /// Of the last step, in ms: preparing the inputs, Core ML, reading the outputs.
  private(set) var lastTimes = (prepare: 0.0, predict: 0.0, read: 0.0)

  init(directory: URL) throws {
    let configuration = MLModelConfiguration()
    configuration.computeUnits = .cpuAndNeuralEngine
    // One shape, loaded once and run 20 times a second: a slower load is worth a faster prediction.
    if #available(macOS 15.0, *) {
      configuration.optimizationHints.reshapeFrequency = .infrequent
      configuration.optimizationHints.specializationStrategy = .fastPrediction
    }
    model = try MLModel(contentsOf: Self.file(in: directory), configuration: configuration)
    let meta = model.modelDescription.metadata[.creatorDefinedKey] as? [String: String]
    guard let limit = meta?["condition_limit"].flatMap(Float.init) else {
      throw NeuralError.unsupported("neural.mlmodelc is from an older tools/coreml/convert.py")
    }
    conditionLimit = limit
    if let norm = meta?["input_norm"] {
      let parts = norm.split(separator: ",").compactMap { Float($0) }
      guard parts.count == 2, parts[1] != 0 else { throw NeuralError.unsupported("bad input_norm metadata") }
      let mean = Float16(parts[0]), std = Float16(parts[1])
      let lut = (0..<256).map { (Float16($0) - mean) / std }
      inputNormLUT = lut
      initialImageValue = lut[0]
    } else {
      inputNormLUT = nil
      initialImageValue = 0
    }
    let outDesc = model.modelDescription.outputDescriptionsByName
    hasSplitOutputs = outDesc["sent_outputs"] != nil && outDesc["hidden_state"] != nil

    func array(_ shape: [Int], _ dataType: MLMultiArrayDataType = .float16) throws -> MLMultiArray {
      let a = try MLMultiArray(shape: shape as [NSNumber], dataType: dataType)
      // filled below as plain memory
      guard a.strides.map(\.intValue) == Self.contiguousStrides(shape) else { throw NeuralError.unsupported("Core ML array layout") }
      return a
    }
    var buffers: [CVPixelBuffer] = []
    /// A half-precision array the Neural Engine reads or writes in place, or a plain one where that can't be had. `paddedRows`: its user
    /// goes by the strides; the others are filled and read as plain memory.
    func shared(_ shape: [Int], paddedRows: Bool = false) throws -> MLMultiArray {
      guard let (a, buffer) = Self.makePixelBackedMultiArray(shape: shape),
        paddedRows || a.strides.map(\.intValue) == Self.contiguousStrides(shape) else { return try array(shape) }
      buffers.append(buffer)
      return a
    }
    (images, history, condition) = (
      try shared([1, 24, 128, 256]),
      try shared([1, 8, 32, 512]),
      try shared([1, 9, 204], paddedRows: true)
    )
    conditionRowStride = condition.strides[1].intValue
    input = try MLDictionaryFeatureProvider(dictionary: ["images": images, "history": history, "condition": condition])
    let opts = MLPredictionOptions()
    if hasSplitOutputs {
      opts.outputBackings = [
        "sent_outputs": try array([1, Self.sentCount], .float32),  // made on the CPU, and there is no such pixel format for it
        "hidden_state": try shared([1, Self.featureCount]),
      ]
    } else {
      opts.outputBackings = ["outputs": try shared([1, Self.outputCount], paddedRows: true)]  // one row: the padding is after it
    }
    pixelBuffers = buffers
    predictOptions = opts
  }

  static func contiguousStrides(_ shape: [Int]) -> [Int] { shape.indices.map { shape[($0 + 1)...].reduce(1, *) } }

  /// A zeroed half-precision array in an IOSurface, which Core ML hands to the Neural Engine as it is instead of copying it. Rows (the last
  /// dimension) are contiguous, and start at multiples of 64 bytes: between them there may be padding. nil if it can't be had that way.
  static func makePixelBackedMultiArray(shape: [Int]) -> (MLMultiArray, CVPixelBuffer)? {
    guard shape.count >= 2, shape.allSatisfy({ $0 > 0 }), let width = shape.last else { return nil }
    let attributes: [CFString: Any] = [
      kCVPixelBufferIOSurfacePropertiesKey: [String: Any](),
      kCVPixelBufferBytesPerRowAlignmentKey: 64,
    ]
    var created: CVPixelBuffer?
    guard CVPixelBufferCreate(kCFAllocatorDefault, width, shape.dropLast().reduce(1, *), kCVPixelFormatType_OneComponent16Half,
                              attributes as CFDictionary, &created) == kCVReturnSuccess,
      let buffer = created, CVPixelBufferGetIOSurface(buffer) != nil else { return nil }
    let array = MLMultiArray(pixelBuffer: buffer, shape: shape as [NSNumber])
    let strides = array.strides.map(\.intValue), rowStride = strides[shape.count - 2]
    guard array.dataType == .float16, array.count == shape.reduce(1, *), rowStride >= width,
      strides == Self.contiguousStrides(shape.dropLast() + [rowStride]) else { return nil }
    // the padding too: this is all of the surface's rows
    array.withUnsafeMutableBytes { raw, _ in _ = memset(raw.baseAddress!, 0, raw.count) }
    return (array, buffer)
  }

  func makeState() -> State { State(initialImageValue: initialImageValue) }

  /// Slower than this, the Neural Engine isn't what runs the model: Core ML falls back to the CPU without saying so when the engine's
  /// compiler refuses a model, and a frame takes 240 ms then (M4), not 20.
  public static let slowestMs = 100.0

  /// Throws unless the model in `directory` runs on this Mac's Neural Engine. The first time, macOS compiles it for the chip, which takes a while.
  public static func check(_ directory: URL) throws {
    guard supported.contains(try GraphSpec.load(from: directory).digest) else { throw NeuralError.unsupported("not a graph the Neural Engine is set up for") }
    let model = try NeuralModel(directory: directory), state = model.makeState()
    let frame = ["new_img": Data(count: imageCount), "desire": Data(count: 32), "traffic_convention": Data(count: 8), "action_t": Data(count: 8)]
    try check(fastest: (0..<5).map { _ in
      let start = now()
      _ = try model.step(frame, state: state)
      return (now() - start) * 1e3
    }.min()!)
  }

  static func check(fastest ms: Double) throws {
    guard ms < slowestMs else { throw NeuralError.tooSlow(ms) }
  }

  func step(_ frame: [String: Data], state: State) throws -> [Float] {
    let r = try stepRanges(frame, state: state, ranges: nil)
    return r.nonFinite ? [Float](repeating: .nan, count: Self.outputCount) : r.outputs
  }

  /// Runs one step and converts only `ranges` (when non-nil) from Float16 to Float32, while still verifying
  /// finiteness across the entire 18,452-element output vector in Float16 bit-space.
  func stepRanges(_ frame: [String: Data], state: State, ranges: [Range<Int>]?) throws -> (outputs: [Float], nonFinite: Bool) {
    usesCompanion ? try companion.during { try run(frame, state, ranges: ranges) } : try run(frame, state, ranges: ranges)
  }

  private func run(_ frame: [String: Data], _ state: State, ranges: [Range<Int>]?) throws -> (outputs: [Float], nonFinite: Bool) {
    guard let image = frame["new_img"], image.count == Self.imageCount else { throw NeuralError.unsupported("no input new_img") }
    guard let desireData = frame["desire"], desireData.count == 32 else { throw NeuralError.unsupported("no input desire") }
    guard let trafficData = frame["traffic_convention"], trafficData.count == 8 else { throw NeuralError.unsupported("no input traffic_convention") }
    guard let actionData = frame["action_t"], actionData.count == 8 else { throw NeuralError.unsupported("no input action_t") }
    let t0 = Self.now()
    let n = state.frame, now = n % 5, old = (n + 1) % 5, camera = Self.imageCount / 2
    state.images.withUnsafeMutableBufferPointer { slots in
      let slotsBase = slots.baseAddress!
      let nowBase = slotsBase + now * Self.imageCount
      let oldBase = slotsBase + old * Self.imageCount
      images.withUnsafeMutableBytes { imgRaw, _ in
        let dst = imgRaw.bindMemory(to: Float16.self).baseAddress!
        // Copy the two old-camera halves (`old` cam 0 -> slot 0, `old` cam 1 -> slot 2).
        memcpy(dst, oldBase, camera * 2)
        memcpy(dst + 2 * camera, oldBase + camera, camera * 2)
        // Vectorized UInt8 -> Float16 directly into both `state.images[now]` and `images` slots 1 & 3,
        // eliminating 786 KB of redundant memcpy.
        image.withUnsafeBytes { raw in
          let src = raw.bindMemory(to: UInt8.self).baseAddress!
          if let lut = inputNormLUT {
            lut.withUnsafeBufferPointer { lutBuf in
              let lp = lutBuf.baseAddress!
              Self.convertUInt8ToFloat16DualLUT(src: src, dstA: nowBase, dstB: dst + camera, lut: lp, count: camera)
              Self.convertUInt8ToFloat16DualLUT(src: src + camera, dstA: nowBase + camera, dstB: dst + 3 * camera, lut: lp, count: camera)
            }
          } else {
            Self.convertUInt8ToFloat16Dual(src: src, dstA: nowBase, dstB: dst + camera, count: camera)
            Self.convertUInt8ToFloat16Dual(src: src + camera, dstA: nowBase + camera, dstB: dst + 3 * camera, count: camera)
          }
        }
      }
    }
    // O(1) ring buffer update for the 132 x 8 desire queue.
    let head = state.desireHead
    state.desire.withUnsafeMutableBufferPointer { q in
      desireData.withUnsafeBytes { raw in
        for j in 0..<8 {
          q[head + j] = raw.loadUnaligned(fromByteOffset: 4 * j, as: Float.self)
        }
      }
    }
    let nextHead = head + 8 == 132 * 8 ? 0 : head + 8
    state.desireHead = nextHead
    let (t0v, t1v): (Float, Float) = trafficData.withUnsafeBytes {
      ($0.loadUnaligned(fromByteOffset: 0, as: Float.self), $0.loadUnaligned(fromByteOffset: 4, as: Float.self))
    }
    let (a0v, a1v): (Float, Float) = actionData.withUnsafeBytes {
      ($0.loadUnaligned(fromByteOffset: 0, as: Float.self), $0.loadUnaligned(fromByteOffset: 4, as: Float.self))
    }
    let usable = condition.withUnsafeMutableBytes { raw, _ in
      let c = raw.bindMemory(to: Float16.self).baseAddress!
      Self.writeConditionRing(c, stride: conditionRowStride, queue: state.desire, head: nextHead, groups: &state.conditionGroups,
                              traffic0: t0v, traffic1: t1v, action0: a0v, action1: a1v)
      return Self.conditionIsUsable(c, stride: conditionRowStride, limit: conditionLimit)
    }
    guard usable else { return ([], true) }
    state.features.withUnsafeBytes { slots in
      history.withUnsafeMutableBytes { raw, _ in
        let dstBase = raw.baseAddress!, srcBase = slots.baseAddress!
        for k in 0..<8 {
          memcpy(dstBase + k * Self.featureCount * 2, srcBase + ((n + 96 + 4 * k) % 128) * Self.featureCount * 2, Self.featureCount * 2)
        }
      }
    }

    let t1 = Self.now()
    let prediction = try caller.run { [model, input, predictOptions] in try model.prediction(from: input, options: predictOptions) }
    let t2 = Self.now()
    defer { lastTimes = ((t1 - t0) * 1e3, (t2 - t1) * 1e3, (Self.now() - t2) * 1e3) }

    if hasSplitOutputs {
      guard let sentArr = prediction.featureValue(for: "sent_outputs")?.multiArrayValue,
            let hiddenArr = prediction.featureValue(for: "hidden_state")?.multiArrayValue,
            sentArr.count == Self.sentCount, sentArr.dataType == .float32, sentArr.strides.last == 1,
            hiddenArr.count == Self.featureCount, hiddenArr.dataType == .float16, hiddenArr.strides.last == 1 else {
        throw NeuralError.unsupported("Core ML split outputs")
      }
      return sentArr.withUnsafeBytes { sentRaw in
        let sentPtr = sentRaw.bindMemory(to: Float.self).baseAddress!
        guard Self.allFiniteFloat32(sentPtr, count: Self.sentCount) else { return ([], true) }
        return hiddenArr.withUnsafeBytes { hidRaw in
          let hidBits = hidRaw.bindMemory(to: UInt16.self).baseAddress!
          guard Self.allFiniteFloat16(hidBits, count: Self.featureCount) else { return ([], true) }
          state.features.withUnsafeMutableBytes {
            _ = memcpy($0.baseAddress! + (n % 128) * Self.featureCount * 2, hidRaw.baseAddress!, Self.featureCount * 2)
          }
          state.frame = n + 1
          if let ranges, ranges == [0..<2066, 18450..<18452] {
            let result = [Float](unsafeUninitializedCapacity: Self.sentCount) { buf, initializedCount in
              memcpy(buf.baseAddress!, sentPtr, Self.sentCount * 4)
              initializedCount = Self.sentCount
            }
            return (result, false)
          }
          // Reconstruct full 18,452 outputs (or custom range) for legacy callers / neural-bench.
          let hidHalf = hidRaw.bindMemory(to: Float16.self).baseAddress!
          let full = [Float](unsafeUninitializedCapacity: Self.outputCount) { buf, initializedCount in
            memcpy(buf.baseAddress!, sentPtr, 2066 * 4)
            Self.convertFloat16ToFloat32(src: hidHalf, dst: buf.baseAddress! + 2066, count: Self.featureCount)
            buf[18450] = sentPtr[2066]
            buf[18451] = sentPtr[2067]
            initializedCount = Self.outputCount
          }
          if let ranges {
            let total = ranges.reduce(0) { $0 + $1.count }
            var sliced = [Float]()
            sliced.reserveCapacity(total)
            for r in ranges { sliced.append(contentsOf: full[r]) }
            return (sliced, false)
          }
          return (full, false)
        }
      }
    }

    guard let out = prediction.featureValue(for: "outputs")?.multiArrayValue,
      out.count == Self.outputCount, out.dataType == .float16, out.strides.last == 1 else {
      throw NeuralError.unsupported("Core ML outputs")
    }
    return out.withUnsafeBytes { raw in
      let bitsPtr = raw.bindMemory(to: UInt16.self).baseAddress!
      guard Self.allFiniteFloat16(bitsPtr, count: Self.outputCount) else {
        return ([], true)
      }
      state.features.withUnsafeMutableBytes {
        _ = memcpy($0.baseAddress! + (n % 128) * Self.featureCount * 2, raw.baseAddress! + 2066 * 2, Self.featureCount * 2)
      }
      state.frame = n + 1
      let y = raw.bindMemory(to: Float16.self).baseAddress!
      if let ranges {
        let total = ranges.reduce(0) { $0 + $1.count }
        let result = [Float](unsafeUninitializedCapacity: total) { buf, initializedCount in
          var outIdx = 0
          for r in ranges {
            Self.convertFloat16ToFloat32(src: y + r.lowerBound, dst: buf.baseAddress! + outIdx, count: r.count)
            outIdx += r.count
          }
          initializedCount = total
        }
        return (result, false)
      } else {
        let result = [Float](unsafeUninitializedCapacity: Self.outputCount) { buf, initializedCount in
          Self.convertFloat16ToFloat32(src: y, dst: buf.baseAddress!, count: Self.outputCount)
          initializedCount = Self.outputCount
        }
        return (result, false)
      }
    }
  }

  private static func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }

  /// SIMD vectorized UInt8 -> Float16 written to two destinations in a single pass.
  @inline(__always)
  static func convertUInt8ToFloat16Dual(
    src: UnsafePointer<UInt8>,
    dstA: UnsafeMutablePointer<Float16>,
    dstB: UnsafeMutablePointer<Float16>,
    count: Int
  ) {
    var i = 0
    let simdEnd = count & ~15
    while i < simdEnd {
      let lo8 = SIMD8<UInt8>(
        src[i], src[i + 1], src[i + 2], src[i + 3],
        src[i + 4], src[i + 5], src[i + 6], src[i + 7]
      )
      let hi8 = SIMD8<UInt8>(
        src[i + 8], src[i + 9], src[i + 10], src[i + 11],
        src[i + 12], src[i + 13], src[i + 14], src[i + 15]
      )
      let fLo = SIMD8<Float16>(lo8)
      let fHi = SIMD8<Float16>(hi8)
      UnsafeMutableRawPointer(dstA + i).storeBytes(of: fLo, as: SIMD8<Float16>.self)
      UnsafeMutableRawPointer(dstA + i + 8).storeBytes(of: fHi, as: SIMD8<Float16>.self)
      UnsafeMutableRawPointer(dstB + i).storeBytes(of: fLo, as: SIMD8<Float16>.self)
      UnsafeMutableRawPointer(dstB + i + 8).storeBytes(of: fHi, as: SIMD8<Float16>.self)
      i += 16
    }
    while i < count {
      let v = Float16(src[i])
      dstA[i] = v
      dstB[i] = v
      i += 1
    }
  }

  /// SIMD vectorized Float16 -> Float32 conversion.
  @inline(__always)
  static func convertFloat16ToFloat32(
    src: UnsafePointer<Float16>,
    dst: UnsafeMutablePointer<Float>,
    count: Int
  ) {
    var i = 0
    let simdEnd = count & ~7
    while i < simdEnd {
      let h = UnsafeRawPointer(src + i).loadUnaligned(as: SIMD8<Float16>.self)
      let f = SIMD8<Float>(h)
      UnsafeMutableRawPointer(dst + i).storeBytes(of: f, as: SIMD8<Float>.self)
      i += 8
    }
    while i < count {
      dst[i] = Float(src[i])
      i += 1
    }
  }

  /// Exact LUT-based UInt8 -> normalized Float16 written to two destinations in a single pass.
  @inline(__always)
  static func convertUInt8ToFloat16DualLUT(
    src: UnsafePointer<UInt8>,
    dstA: UnsafeMutablePointer<Float16>,
    dstB: UnsafeMutablePointer<Float16>,
    lut: UnsafePointer<Float16>,
    count: Int
  ) {
    var i = 0
    let simdEnd = count & ~15
    while i < simdEnd {
      let lo = SIMD8<Float16>(
        lut[Int(src[i])], lut[Int(src[i + 1])], lut[Int(src[i + 2])], lut[Int(src[i + 3])],
        lut[Int(src[i + 4])], lut[Int(src[i + 5])], lut[Int(src[i + 6])], lut[Int(src[i + 7])]
      )
      let hi = SIMD8<Float16>(
        lut[Int(src[i + 8])], lut[Int(src[i + 9])], lut[Int(src[i + 10])], lut[Int(src[i + 11])],
        lut[Int(src[i + 12])], lut[Int(src[i + 13])], lut[Int(src[i + 14])], lut[Int(src[i + 15])]
      )
      UnsafeMutableRawPointer(dstA + i).storeBytes(of: lo, as: SIMD8<Float16>.self)
      UnsafeMutableRawPointer(dstA + i + 8).storeBytes(of: hi, as: SIMD8<Float16>.self)
      UnsafeMutableRawPointer(dstB + i).storeBytes(of: lo, as: SIMD8<Float16>.self)
      UnsafeMutableRawPointer(dstB + i + 8).storeBytes(of: hi, as: SIMD8<Float16>.self)
      i += 16
    }
    while i < count {
      let v = lut[Int(src[i])]
      dstA[i] = v
      dstB[i] = v
      i += 1
    }
  }

  /// IEEE-754 binary32 finiteness scan: a Float32 is NaN or +/-Inf iff `(bits & 0x7F800000) == 0x7F800000`.
  @inline(__always)
  static func allFiniteFloat32(_ ptr: UnsafePointer<Float>, count: Int) -> Bool {
    let bitsPtr = UnsafeRawPointer(ptr).assumingMemoryBound(to: UInt32.self)
    let expMask = SIMD8<UInt32>(repeating: 0x7F80_0000)
    var i = 0
    let simdEnd = count & ~7
    while i < simdEnd {
      let v = UnsafeRawPointer(bitsPtr + i).loadUnaligned(as: SIMD8<UInt32>.self)
      if any((v & expMask) .== expMask) { return false }
      i += 8
    }
    while i < count {
      if (bitsPtr[i] & 0x7F80_0000) == 0x7F80_0000 { return false }
      i += 1
    }
    return true
  }

  /// IEEE-754 binary16 finiteness scan: a Float16 is NaN or +/-Inf iff `(bits & 0x7C00) == 0x7C00`.
  @inline(__always)
  static func allFiniteFloat16(_ ptr: UnsafePointer<UInt16>, count: Int) -> Bool {
    let expMask = SIMD8<UInt16>(repeating: 0x7C00)
    var i = 0
    let simdEnd = count & ~7
    while i < simdEnd {
      let v = UnsafeRawPointer(ptr + i).loadUnaligned(as: SIMD8<UInt16>.self)
      if any((v & expMask) .== expMask) { return false }
      i += 8
    }
    while i < count {
      if (ptr[i] & 0x7C00) == 0x7C00 { return false }
      i += 1
    }
    return true
  }

  /// The graph's conditioning, [9, 204]: per history frame the largest desire of every 4 frames, 25 of them; then the traffic convention
  /// and the action delays.
  static func writeCondition(_ c: UnsafeMutablePointer<Float16>, stride: Int, _ q: [Float], _ traffic: [Float], _ actionT: [Float]) {
    var groups = [Float16](repeating: 0, count: 33 * 8)
    writeConditionRing(c, stride: stride, queue: q, head: 0, groups: &groups,
                       traffic0: traffic[0], traffic1: traffic[1], action0: actionT[0], action1: actionT[1])
  }

  /// Whether the magnitudes of each of the 9 rows add up to less than `limit`. Only the 204 values of a row count, not the padding after them.
  static func conditionIsUsable(_ c: UnsafePointer<Float16>, stride: Int, limit: Float) -> Bool {
    for f in 0..<9 {
      var acc: Float = 0
      let row = c + f * stride
      for j in 0..<204 { acc += abs(Float(row[j])) }
      if !(acc < limit) { return false }  // for NaN too
    }
    return true
  }

  static func writeConditionRing(
    _ c: UnsafeMutablePointer<Float16>,
    stride: Int,
    queue q: [Float],
    head: Int,
    groups: inout [Float16],
    traffic0: Float,
    traffic1: Float,
    action0: Float,
    action1: Float
  ) {
    let cap = 132 * 8
    // the largest of four frames, and NaN if any of them is, as MLX's reduction has it
    q.withUnsafeBufferPointer { qBuf in
      let qp = qBuf.baseAddress!
      groups.withUnsafeMutableBufferPointer { gBuf in
        let gp = gBuf.baseAddress!
        for g in 0..<33 {
          let b0 = (head + g * 32) % cap
          let b1 = b0 + 8 == cap ? 0 : b0 + 8
          let b2 = b1 + 8 == cap ? 0 : b1 + 8
          let b3 = b2 + 8 == cap ? 0 : b2 + 8
          let gOff = g * 8
          for j in 0..<8 {
            let v0 = qp[b0 + j], v1 = qp[b1 + j], v2 = qp[b2 + j], v3 = qp[b3 + j]
            let m01 = (v0.isNaN || v1.isNaN) ? Float.nan : max(v0, v1)
            let m23 = (v2.isNaN || v3.isNaN) ? Float.nan : max(v2, v3)
            gp[gOff + j] = Float16((m01.isNaN || m23.isNaN) ? Float.nan : max(m01, m23))
          }
        }
        let t0 = Float16(traffic0), t1 = Float16(traffic1), a0 = Float16(action0), a1 = Float16(action1)
        for f in 0..<9 {
          let row = c + f * stride
          memcpy(row, gp + f * 8, 200 * 2)
          row[200] = t0; row[201] = t1
          row[202] = a0; row[203] = a1
        }
      }
    }
  }
}

public enum NeuralError: LocalizedError, CustomStringConvertible {
  case unsupported(String)
  case tooSlow(Double)
  public var description: String {
    switch self {
    case .unsupported(let s): s
    case .tooSlow(let ms): "This Mac's Neural Engine doesn't take the model: Core ML runs it on the CPU, at \(Int(ms)) ms a frame, too slow to drive with."
    }
  }
  public var errorDescription: String? { description }
}

/// Keeps one performance core busy while a step runs. The thread that runs the step only waits for the Neural Engine, and with no
/// performance core working the clocks of the chip's shared logic and of its memory spend most of the step below their top state: at 20 Hz
/// a step takes 29 ms then, and 19 ms with a core awake, as it does back to back. Any other program that keeps such a core busy has
/// the same effect, one on an efficiency core has none (tools/power/clocks.c). About 1 W more while frames come in, nothing otherwise. Same bits.
private final class Companion {
  private final class Signal: @unchecked Sendable {
    let wake = DispatchSemaphore(value: 0)
    /// 0 = idle, 1 = working, 2 = shutting down. Relaxed load in the spin loop avoids cache-line lock bouncing.
    let mode = Atomic<UInt8>(0)
  }
  private let signal = Signal()

  init() {
    let signal = signal
    let thread = Thread {
      while true {
        signal.wake.wait()
        while signal.mode.load(ordering: .relaxed) == 1 {}
        if signal.mode.load(ordering: .acquiring) == 2 { return }
      }
    }
    thread.name = "neural engine companion"
    thread.qualityOfService = .userInteractive
    thread.start()
  }

  deinit {
    signal.mode.store(2, ordering: .releasing)
    signal.wake.signal()
  }

  func during<T>(_ body: () throws -> T) rethrows -> T {
    signal.mode.store(1, ordering: .releasing)
    signal.wake.signal()
    defer { signal.mode.store(0, ordering: .releasing) }
    return try body()
  }
}

/// Calls Core ML on a thread of its own, to have two things that one thread can't. The Neural Engine serves requests by the quality of service class of
/// the thread that makes them; a real-time thread has none, and its frames wait behind everything other programs ask of the engine. But only a
/// real-time thread (`BigStack.setRealtime`) gets a core at once on a busy Mac. So this thread has the highest class, and the real-time one waits for its
/// result by asking for a lock this one holds: macOS lends the holder of a lock the priority of whoever waits for it.
final class Caller {
  private final class Shared: @unchecked Sendable {
    let go = DispatchSemaphore(value: 0)
    /// Used in turn. The thread holds the one the next result comes with.
    let done = [OSAllocatedUnfairLock(), OSAllocatedUnfairLock()]
    /// nil ends the thread
    var job: (() -> Void)?
  }
  private let shared = Shared()
  private var turn = 0

  init() {
    let shared = shared, ready = DispatchSemaphore(value: 0)
    let thread = Thread {
      var turn = 0
      shared.done[turn].lock()
      ready.signal()
      while true {
        shared.go.wait()
        guard let job = shared.job else { break }
        autoreleasepool { job() }
        shared.done[1 - turn].lock()
        shared.done[turn].unlock()
        turn = 1 - turn
      }
      shared.done[turn].unlock()
    }
    thread.name = "neural engine calls"
    thread.qualityOfService = .userInteractive
    thread.start()
    ready.wait()
  }

  deinit {
    shared.job = nil
    shared.go.signal()
  }

  /// One call at a time.
  func run<T>(_ body: @escaping () throws -> T) throws -> T {
    var result: Result<T, Error>?
    shared.job = { result = Result { try body() } }
    shared.go.signal()
    shared.done[turn].lock()
    shared.done[turn].unlock()
    turn = 1 - turn
    return try result!.get()
  }
}

extension GraphSpec {
  /// SHA-256 of the graph itself: ops, wiring, attributes, input and output shapes, not the weights.
  var digest: String {
    var h = SHA256()
    func add(_ s: String) { h.update(data: Data((s + "\n").utf8)) }
    for t in inputs + outputs { add("\(t.name) \(t.dtype) \(t.shape)") }
    for n in nodes {
      add("\(n.domain):\(n.op) \(n.inputs) \(n.outputs)")
      for (k, v) in n.attrs.sorted(by: { $0.key < $1.key }) { add("\(k)=\(v.canonical)") }
    }
    return h.finalize().map { String(format: "%02x", $0) }.joined()
  }
}

private extension AttrValue {
  /// Stable text for hashing.
  var canonical: String {
    switch self {
    case .int(let v): "\(v)"
    case .float(let v): "\(Float(v))"
    case .string(let v): v
    case .ints(let v): "\(v)"
    case .floats(let v): "\(v.map { Float($0) })"
    case .other: "-"
    }
  }
}
