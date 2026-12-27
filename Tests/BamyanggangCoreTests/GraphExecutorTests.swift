import Foundation
import Metal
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

@Test func naxCapabilityMatchesRuntimeAndOverride() {
  if ProcessInfo.processInfo.environment["BAMYANGGANG_NO_NAX"] == "1" {
    #expect(!GraphExecutor.hasNAX)
    return
  }
  var expected = false
  if #available(macOS 26.2, *),
     let device = MTLCreateSystemDefaultDevice(),
     let apple10 = MTLGPUFamily(rawValue: 1010),
     let metal4 = MTLGPUFamily(rawValue: 5002) {
    expected = device.supportsFamily(apple10) && device.supportsFamily(metal4)
  }
  #expect(GraphExecutor.hasNAX == expected)
}

@Test(arguments: [(128, 512, 256), (3, 32, 16)]) func naxMatMul(m: Int, k: Int, n: Int) {
  let a = MLXRandom.normal([1, m, k]), w = MLXRandom.normal([k, n]) * 0.1
  #expect(close(GraphExecutor.matmulNAX(a, w), matmul(a, w)))
}

@Test func graphMatMulMatchesReference() throws {
  let a = MLXRandom.normal([1, 128, 512]), w = MLXRandom.normal([512, 256]) * 0.1
  let dir = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: dir) }
  let graph = #"""
    {"format":"bamyanggang-graph/1","metadata":{"model_checkpoint":"t","output_slices":{}},
     "inputs":[{"name":"a","dtype":"float32","shape":[1,128,512]}],
     "outputs":[{"name":"y","dtype":"float32","shape":[1,128,256]}],
     "nodes":[{"op":"MatMul","domain":"","name":"mm","inputs":["a","w"],"outputs":["y"],"attrs":{}}]}
    """#
  try Data(graph.utf8).write(to: dir.appending(path: "graph.json"))
  try save(arrays: ["w": w], url: dir.appending(path: "weights.safetensors"))
  let executor = try GraphExecutor(directory: dir)
  // M1-M4 (!hasNAX, or BAMYANGGANG_NO_NAX=1) pre-transposes 2D MatMul weights; M5+ (hasNAX) keeps them as-is.
  #expect(executor.transposed.contains("w") == !GraphExecutor.hasNAX)
  let y = try executor.run(["a": a])["y"]!
  #expect(close(y, matmul(a, w)))
}

@Test func sessionResetsOnNonFiniteOutput() throws {
  let dir = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: dir) }
  let graph = #"""
    {"format":"bamyanggang-graph/1","metadata":{"model_checkpoint":"t","output_slices":{}},
     "inputs":[
       {"name":"x","dtype":"float32","shape":[1,4]},
       {"name":"state_h","dtype":"float32","shape":[1,4]}
     ],
     "outputs":[
       {"name":"outputs","dtype":"float32","shape":[1,4]},
       {"name":"next_state_h","dtype":"float32","shape":[1,4]}
     ],
     "nodes":[
       {"op":"Add","domain":"","name":"add","inputs":["x","state_h"],"outputs":["outputs"],"attrs":{}},
       {"op":"Identity","domain":"","name":"id","inputs":["outputs"],"outputs":["next_state_h"],"attrs":{}}
     ]}
    """#
  try Data(graph.utf8).write(to: dir.appending(path: "graph.json"))
  try save(arrays: ["dummy": MLXArray([Float(1)])], url: dir.appending(path: "weights.safetensors"))
  let model = try DrivingModel(directory: dir, compile: false)
  let session = Session(model: model)

  func bytes(_ vals: [Float]) -> [String: Data] {
    ["x": vals.withUnsafeBufferPointer { Data(buffer: $0) }]
  }

  let r1 = try session.step(bytes([1, 2, 3, 4]), seq: 1, start: true)
  #expect(!r1.nonFinite && r1.historyFrames == 1 && r1.outputs == [1, 2, 3, 4])

  let r2 = try session.step(bytes([.infinity, 0, 0, 0]), seq: 2, start: false)
  #expect(r2.nonFinite && r2.outputs.isEmpty && r2.historyFrames == 0 && session.framesSinceReset == 0)

  // State must have reset to zeros, not carried forward Inf or [1, 2, 3, 4].
  let r3 = try session.step(bytes([0.5, 1.5, 2.5, 3.5]), seq: 3, start: false)
  #expect(!r3.nonFinite && r3.historyFrames == 1 && r3.outputs == [0.5, 1.5, 2.5, 3.5])
}
