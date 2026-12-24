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
