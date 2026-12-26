import Foundation
import MLX
import Testing
@testable import BamyanggangCore

private func close(_ a: MLXArray, _ b: MLXArray) -> Bool {
  a.shape == b.shape && abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self) < 1e-4
}

/// Runs `nodes` on random weights; the rewrites in GraphExecutor must not change the result.
private func run(_ nodes: String, inputs: [String: MLXArray], weights: [String: MLXArray]) throws -> MLXArray {
  let dir = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: dir) }
  let specs = inputs.map { #"{"name":"\#($0.key)","dtype":"float32","shape":\#($0.value.shape)}"# }.joined(separator: ",")
  let graph = #"""
    {"format":"bamyanggang-graph/1","metadata":{"model_checkpoint":"t","output_slices":{}},
     "inputs":[\#(specs)],"outputs":[{"name":"y","dtype":"float32","shape":[1]}],"nodes":[\#(nodes)]}
    """#
  try Data(graph.utf8).write(to: dir.appending(path: "graph.json"))
  try save(arrays: weights, url: dir.appending(path: "weights.safetensors"))
  return try GraphExecutor(directory: dir).run(inputs)["y"]!
}

@Test func depthwiseConvOnShortImage() throws {
  let x = MLXRandom.normal([1, 16, 4, 8]), w = MLXRandom.normal([16, 1, 7, 7]), g = MLXRandom.normal([1, 16, 1, 1])
  let y = try run(#"""
    {"op":"Conv","domain":"","name":"c","inputs":["x","w"],"outputs":["c"],"attrs":{"group":16,"pads":[3,3,3,3],"strides":[1,1],"dilations":[1,1]}},
    {"op":"Mul","domain":"","name":"m","inputs":["c","g"],"outputs":["m"],"attrs":{}},
    {"op":"Add","domain":"","name":"a","inputs":["x","m"],"outputs":["y"],"attrs":{}}
    """#, inputs: ["x": x], weights: ["w": w, "g": g])
  let c = conv2d(x.transposed(0, 2, 3, 1), w.transposed(0, 2, 3, 1), padding: 3, groups: 16)
  #expect(close(y, x + c.transposed(0, 3, 1, 2) * g))
}

@Test(arguments: [false, true]) func fusedAttention(masked: Bool) throws {
  let q = MLXRandom.normal([1, 2, 12, 64]), k = MLXRandom.normal([1, 2, 12, 64]), v = MLXRandom.normal([1, 2, 12, 64])
  let mask = tril(MLXArray.ones([12, 12])).asType(.bool)
  let y = try run(#"""
    {"op":"Transpose","domain":"","name":"t","inputs":["k"],"outputs":["kt"],"attrs":{"perm":[0,1,3,2]}},
    {"op":"MatMul","domain":"","name":"qk","inputs":["q","kt"],"outputs":["qk"],"attrs":{}},
    {"op":"Mul","domain":"","name":"s","inputs":["qk","scale"],"outputs":["s"],"attrs":{}},
    {"op":"Not","domain":"","name":"n","inputs":["mask"],"outputs":["n"],"attrs":{}},
    {"op":"Where","domain":"","name":"w","inputs":["n","inf","s"],"outputs":["w"],"attrs":{}},
    {"op":"Softmax","domain":"","name":"p","inputs":["\#(masked ? "w" : "s")"],"outputs":["p"],"attrs":{"axis":-1}},
    {"op":"MatMul","domain":"","name":"o","inputs":["p","v"],"outputs":["y"],"attrs":{}}
    """#, inputs: ["q": q, "k": k, "v": v],
    weights: ["mask": mask, "inf": MLXArray(-Float.infinity), "scale": MLXArray(Float(0.125))])
  var score = matmul(q, k.transposed(0, 1, 3, 2)) * 0.125
  if masked { score = which(mask, score, MLXArray(-Float.infinity)) }
  #expect(close(y, matmul(softmax(score, axis: -1), v)))
}

@Test(arguments: [(128, 512, 256), (3, 32, 16)]) func transposedMatMul(m: Int, k: Int, n: Int) {
  let a = MLXRandom.normal([1, m, k]), w = MLXRandom.normal([k, n]) * 0.1
  #expect(close(GraphExecutor.matmulTransposed(a, contiguous(w.T)), matmul(a, w)))
}

@Test func biasedMatMulFusionAndSplitK() throws {
  // 128 x 4096 @ 4096 x 1024 hits split-K on NAX and transposed addMM on non-NAX.
  let x = MLXRandom.normal([1, 8, 16, 256]).asType(.float16) * 0.2
  let w1 = MLXRandom.normal([256, 1024]).asType(.float16) * 0.05
  let b1 = MLXRandom.normal([1024]).asType(.float16) * 0.1
  let w2 = MLXRandom.normal([1024, 256]).asType(.float16) * 0.05
  let b2 = MLXRandom.normal([256]).asType(.float16) * 0.1
  let divC = MLXArray(Float16(4.0))
  let y = try run(#"""
    {"op":"Div","domain":"","name":"d","inputs":["x","c"],"outputs":["xd"],"attrs":{}},
    {"op":"MatMul","domain":"","name":"m1","inputs":["xd","w1"],"outputs":["p1"],"attrs":{}},
    {"op":"Add","domain":"","name":"a1","inputs":["p1","b1"],"outputs":["h1"],"attrs":{}},
    {"op":"MatMul","domain":"","name":"m2","inputs":["h1","w2"],"outputs":["p2"],"attrs":{}},
    {"op":"Add","domain":"","name":"a2","inputs":["p2","b2"],"outputs":["y"],"attrs":{}}
    """#, inputs: ["x": x], weights: ["c": divC, "w1": w1, "b1": b1, "w2": w2, "b2": b2])
  let ref = matmul(matmul(x / divC, w1) + b1, w2) + b2
  let err = abs(y.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
  #expect(y.shape == ref.shape && err < 5e-3)
}

@Test func matmulSplitPackedMatchesMatMul() {
  let a = MLXRandom.normal([1, 8, 16, 1024]).asType(.float16) * 0.1
  let w = MLXRandom.normal([1024, 256]).asType(.float16) * 0.05
  let b = MLXRandom.normal([256]).asType(.float16) * 0.1
  let packed = contiguous(w.reshaped([4, 256, 256]))
  let y = GraphExecutor.matmulSplitPacked(a, packed, splits: 4, bias: b)
  let ref = matmul(a, w) + b
  let err = abs(y.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
  #expect(y.shape == ref.shape && err < 5e-3)
}

@Test func stepSentDetectsNonFiniteInHiddenState() throws {
  let dir = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: dir) }
  let graph = #"""
    {"format":"bamyanggang-graph/1",
     "metadata":{"model_checkpoint":"t","output_slices":{"plan":[0,2],"hidden_state":[2,6],"action":[6,8]}},
     "inputs":[{"name":"x","dtype":"float32","shape":[1,8]}],
     "outputs":[{"name":"outputs","dtype":"float32","shape":[1,8]}],
     "nodes":[{"op":"Identity","domain":"","name":"id","inputs":["x"],"outputs":["outputs"],"attrs":{}}]}
    """#
  try Data(graph.utf8).write(to: dir.appending(path: "graph.json"))
  try save(arrays: ["dummy": MLXArray([Float(1)])], url: dir.appending(path: "weights.safetensors"))
  let model = try DrivingModel(directory: dir, compile: false)
  let session = Session(model: model)

  let okVals: [Float] = [1, 2, 10, 20, 30, 40, 7, 8]
  let okData = okVals.withUnsafeBytes { Data($0) }
  let r1 = try session.step(["x": okData], seq: 0, start: true, outputRanges: model.defaultSentRanges)
  #expect(!r1.nonFinite && r1.outputs == [1, 2, 7, 8])

  let badHidden: [Float] = [1, 2, 10, .nan, 30, 40, 7, 8]
  let badData = badHidden.withUnsafeBytes { Data($0) }
  let r2 = try session.step(["x": badData], seq: 1, start: false, outputRanges: model.defaultSentRanges)
  #expect(r2.nonFinite && r2.outputs.isEmpty && r2.historyFrames == 0)
}
