import Foundation
import MLX

/// How a model folder holds its big matmul weights: as published (fp16), or in 8 bits, which changes the outputs
/// by about 1%. There is no 4-bit: it changes them by 11-17% and is hardly faster.
public enum Quantization: String, CaseIterable, Codable, Sendable {
  case none, int8

  public static func of(_ directory: URL) throws -> Quantization {
    try loadArrays(url: weights(directory)).keys.contains { $0.hasSuffix(Int8Weight.suffix) } ? .int8 : .none
  }

  /// Writes an 8-bit copy of an fp16 model folder into `target`, which must exist.
  public static func quantize(_ source: URL, to target: URL) throws {
    let spec = try GraphSpec.load(from: source)
    var arrays = try loadArrays(url: weights(source))
    // only weights that are nothing but the right side of a matmul with something computed
    let matmuls = spec.nodes.filter { $0.op == "MatMul" && arrays[$0.inputs[0]] == nil }
    let names = Set(matmuls.map { $0.inputs[1] })
    let others = Set(spec.nodes.flatMap { $0.op == "MatMul" ? [$0.inputs[0]] : $0.inputs }).union(spec.outputs.map(\.name))
    for name in names.subtracting(others) {
      guard let w = arrays[name], w.ndim == 2, w.dtype == .float16 || w.dtype == .float32, w.dim(0) % Int8Weight.group == 0 else { continue }
      arrays[name] = nil
      for (key, value) in Int8Weight(w).arrays { arrays[name + key] = value }
    }
    try save(arrays: arrays, url: weights(target))
    try FileManager.default.copyItem(at: source.appending(path: "graph.json"), to: target.appending(path: "graph.json"))
  }

  private static func weights(_ directory: URL) -> URL { directory.appending(path: "weights.safetensors") }
}

/// A 2D matmul weight in 8 bits: transposed, as MLX wants it, with a scale and a bias per 64 values.
struct Int8Weight {
  static let suffix = ".int8", group = 64
  private static let scalesSuffix = suffix + ".scales", biasesSuffix = suffix + ".biases"
  private let w, scales, biases: MLXArray

  init(_ weight: MLXArray) {
    let q = quantized(contiguous(weight.T), groupSize: Self.group, bits: 8)
    (w, scales, biases) = (q.wq, q.scales, q.biases!)  // affine quantization always has biases
    eval(w, scales, biases)
  }

  private init(w: MLXArray, scales: MLXArray, biases: MLXArray) { (self.w, self.scales, self.biases) = (w, scales, biases) }

  var arrays: [String: MLXArray] { [Self.suffix: w, Self.scalesSuffix: scales, Self.biasesSuffix: biases] }

  /// Moves the 8-bit weights out of a model's arrays.
  static func take(from arrays: inout [String: MLXArray]) -> [String: Int8Weight] {
    var found: [String: Int8Weight] = [:]
    for key in arrays.keys where key.hasSuffix(suffix) {
      let name = String(key.dropLast(suffix.count))
      guard let scales = arrays[name + scalesSuffix], let biases = arrays[name + biasesSuffix] else { continue }
      found[name] = Int8Weight(w: arrays[key]!, scales: scales, biases: biases)
    }
    for name in found.keys { for s in [suffix, scalesSuffix, biasesSuffix] { arrays[name + s] = nil } }
    eval(found.values.flatMap { [$0.w, $0.scales, $0.biases] })
    return found
  }

  func multiply(_ x: MLXArray) -> MLXArray {
    quantizedMM(x, w, scales: scales, biases: biases, transpose: true, groupSize: Self.group, bits: 8)
  }
}
