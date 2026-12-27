import Foundation
import MLX
import Testing
@testable import BamyanggangCore

@Test func preservesNonTurnHistory() {
  let state = NeuralModel.State()
  state.frame = 211
  state.desire = (0..<132 * 8).map { Float($0 + 1) }
  state.images[15] = 3
  state.features[123] = 7
  let before = state.desire
  Session.clearTurns(in: &state.desire)
  Session.clearTurns(in: &state.desire)
  #expect(state.desire.indices.allSatisfy { i in
    state.desire[i] == ((1...2).contains(i % 8) ? 0 : before[i])
  })
  #expect(state.frame == 211 && state.images[15] == 3 && state.features[123] == 7)
}

/// A small stateful MLX model that exposes its queue directly. Broadcasting a
/// fresh row onto every slot makes old turns and new pulses distinguishable.
@Test func clearsOnlyTheRequestedSequenceBeforeItsInput() throws {
  let dir = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: dir) }
  let json = #"""
    {"format":"bamyanggang-graph/1","metadata":{"model_checkpoint":"test","output_slices":{}},
     "inputs":[{"name":"desire","dtype":"float32","shape":[8]},
               {"name":"state_desire_q","dtype":"float32","shape":[132,1,8]}],
     "outputs":[{"name":"outputs","dtype":"float32","shape":[132,1,8]},
                {"name":"next_state_desire_q","dtype":"float32","shape":[132,1,8]}],
     "nodes":[{"op":"Add","domain":"","name":"update","inputs":["state_desire_q","desire"],"outputs":["next_state_desire_q"],"attrs":{}},
              {"op":"Identity","domain":"","name":"read","inputs":["next_state_desire_q"],"outputs":["outputs"],"attrs":{}}]}
    """#
  try Data(json.utf8).write(to: dir.appending(path: "graph.json"))
  try save(arrays: ["unused": MLXArray(Float(0))], url: dir.appending(path: "weights.safetensors"))
  let model = try DrivingModel(directory: dir)
  #expect(model.supportsClearTurnDesire)
  let a = Session(model: model), b = Session(model: model)
  func input(_ values: [Float]) -> [String: Data] {
    ["desire": values.withUnsafeBytes { Data($0) }]
  }
  let first = input([1, 2, 3, 4, 5, 6, 7, 8])
  let next = input([0, 0, 1, 0, 0, 0, 0, 0])
  for session in [a, b] { _ = try session.step(first, seq: 0, start: true) }
  let cleared = try a.step(next, seq: 1, start: false, clearTurnDesire: true)
  let untouched = try b.step(next, seq: 1, start: false)
  #expect(cleared.historyFrames == 2 && untouched.historyFrames == 2)
  #expect(cleared.outputs == Array(Array(repeating: [Float(1), 0, 1, 4, 5, 6, 7, 8], count: 132).joined()))
  #expect(untouched.outputs == Array(Array(repeating: [Float(1), 2, 4, 4, 5, 6, 7, 8], count: 132).joined()))
  let again = try a.step(input(Array(repeating: 0, count: 8)), seq: 2, start: false)
  #expect(again.outputs == cleared.outputs && again.historyFrames == 3)
}
