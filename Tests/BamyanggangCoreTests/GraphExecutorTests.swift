import Foundation
import Metal
import MLX
import Testing
@testable import BamyanggangCore

private func close(_ a: MLXArray, _ b: MLXArray) -> Bool {
  a.shape == b.shape && abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self) < 1e-4
}

private func maxError(_ a: MLXArray, _ b: MLXArray) -> Float {
  abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
}

/// Runs `nodes` on random weights; the rewrites in GraphExecutor must not change the result.
private func run(_ nodes: String, inputs: [String: MLXArray], weights: [String: MLXArray]) throws -> MLXArray {
  try runFused(nodes, inputs: inputs, weights: weights).y
}

/// `run`, also returning which groups of nodes were emitted as one op.
private func runFused(_ nodes: String, inputs: [String: MLXArray], weights: [String: MLXArray],
                      fusions: GraphExecutor.Fusions = .all
) throws -> (y: MLXArray, fused: [GraphExecutor.Fusion: Int]) {
  let dir = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: dir) }
  let specs = inputs.map { #"{"name":"\#($0.key)","dtype":"float32","shape":\#($0.value.shape)}"# }.joined(separator: ",")
  let json = #"""
    {"format":"bamyanggang-graph/1","metadata":{"model_checkpoint":"t","output_slices":{}},
     "inputs":[\#(specs)],"outputs":[{"name":"y","dtype":"float32","shape":[1]}],"nodes":[\#(nodes)]}
    """#
  try Data(json.utf8).write(to: dir.appending(path: "graph.json"))
  try save(arrays: weights, url: dir.appending(path: "weights.safetensors"))
  let graph = try GraphExecutor(directory: dir, fusions: fusions)
  return (try graph.run(inputs)["y"]!, graph.fusedCounts)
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

// MARK: - fused groups

/// `layerNorm(conv(x) + bias)` with every step in fp32, NHWC.
private func depthwiseNormReference(_ x: MLXArray, _ w: MLXArray, _ b: MLXArray, _ nw: MLXArray, _ nb: MLXArray, eps: Float) -> MLXArray {
  let conv = conv2d(x.asType(.float32), w.asType(.float32).transposed(0, 2, 3, 1), padding: 3, groups: w.dim(0)) + b.asType(.float32)
  return MLXFast.layerNorm(conv, weight: nw.asType(.float32), bias: nb.asType(.float32), eps: eps)
}

/// Each way of splitting the channels over the threads (1, 2 and 4 at a time), images of 4 rows
/// (which MLX's own depthwise kernel can't take), and one smaller than the window.
@Test(arguments: [[8, 16, 256], [4, 8, 256], [4, 8, 512], [4, 8, 768], [8, 16, 1024], [4, 8, 2048], [5, 3, 1024]])
func fusedDepthwiseNorm(shape: [Int]) throws {
  let (h, w, c) = (shape[0], shape[1], shape[2])
  let x = MLXRandom.normal([1, c, h, w]).asType(.float16)
  let weight = (MLXRandom.normal([c, 1, 7, 7]) * 0.2).asType(.float16), bias = (MLXRandom.normal([c]) * 0.5).asType(.float16)
  let nw = MLXRandom.uniform(low: 0.1, high: 0.6, [c]).asType(.float16), nb = (MLXRandom.normal([c]) * 0.1).asType(.float16)
  let nodes = #"""
    {"op":"Conv","domain":"","name":"c","inputs":["x","w","b"],"outputs":["c"],"attrs":{"group":\#(c),"pads":[3,3,3,3],"strides":[1,1],"dilations":[1,1],"auto_pad":"NOTSET"}},
    {"op":"Transpose","domain":"","name":"t","inputs":["c"],"outputs":["t"],"attrs":{"perm":[0,2,3,1]}},
    {"op":"LayerNormalization","domain":"","name":"n","inputs":["t","nw","nb"],"outputs":["y"],"attrs":{"axis":-1,"epsilon":6.25e-07}}
    """#
  let weights = ["w": weight, "b": bias, "nw": nw, "nb": nb]
  let ref = depthwiseNormReference(x.transposed(0, 2, 3, 1), weight, bias, nw, nb, eps: 6.25e-7)
  let fused = try runFused(nodes, inputs: ["x": x], weights: weights)
  #expect(fused.fused == [.depthwiseNorm: 1])
  #expect(fused.y.dtype == .float16 && fused.y.shape == [1, h, w, c] && maxError(fused.y, ref) < 2e-3)

  // fp32 images don't fit the kernel: same nodes, one by one
  let separate = try runFused(nodes, inputs: ["x": x.asType(.float32)], weights: weights)
  #expect(separate.fused.isEmpty && maxError(separate.y, ref) < 2e-3)
}

/// The Conv's result is used twice, so it has to be there on its own.
@Test func depthwiseNormKeepsSharedConv() throws {
  let x = MLXRandom.normal([1, 256, 8, 8]).asType(.float16), w = (MLXRandom.normal([256, 1, 7, 7]) * 0.1).asType(.float16)
  let zero = MLXArray.zeros([256], dtype: .float16), one = MLXArray.ones([256], dtype: .float16)
  let out = try runFused(#"""
    {"op":"Conv","domain":"","name":"c","inputs":["x","w","b"],"outputs":["c"],"attrs":{"group":256,"pads":[3,3,3,3]}},
    {"op":"Transpose","domain":"","name":"t","inputs":["c"],"outputs":["t"],"attrs":{"perm":[0,2,3,1]}},
    {"op":"LayerNormalization","domain":"","name":"n","inputs":["t","nw","b"],"outputs":["n"],"attrs":{"axis":-1}},
    {"op":"Transpose","domain":"","name":"t2","inputs":["n"],"outputs":["n2"],"attrs":{"perm":[0,3,1,2]}},
    {"op":"Add","domain":"","name":"a","inputs":["n2","c"],"outputs":["y"],"attrs":{}}
    """#, inputs: ["x": x], weights: ["w": w, "b": zero, "nw": one])
  let conv = conv2d(x.asType(.float32).transposed(0, 2, 3, 1), w.asType(.float32).transposed(0, 2, 3, 1), padding: 3, groups: 256)
  #expect(out.fused.isEmpty)
  #expect(maxError(out.y, (MLXFast.layerNorm(conv, eps: 1e-5) + conv).transposed(0, 3, 1, 2)) < 1e-2)
}

/// With gammas this small every product is subnormal in fp16 (below 6.1e-5), and so is the result: rounding anywhere
/// but at the end would show. fp16 is 6e-8 apart there, so a result rounded once is within 3e-8.
@Test(arguments: [2, 4]) func splitResidualKeepsTinyGamma(splits: Int) {
  let (h, w, c) = (8, 16, 1024)
  let parts = MLXRandom.uniform(low: -1.0, high: 1.0, [splits, h * w, c]).asType(.float16)
  let bias = MLXRandom.uniform(low: -1.0, high: 1.0, [c]).asType(.float16)
  let gamma = MLXArray.full([c], values: MLXArray(Float(1e-5)))
  let sum = parts.asType(.float32).sum(axis: 0) + bias.asType(.float32)

  let zero = MLXArray.zeros([1, h, w, c], dtype: .float16)
  let tiny = GraphExecutor.splitResidual(parts, bias: bias, gamma: gamma, residual: zero)
  #expect(tiny.dtype == .float16 && tiny.shape == [1, h, w, c])
  #expect(maxError(tiny.asType(.float32, stream: .cpu), (sum * gamma).reshaped([1, h, w, c])) < 3.1e-8)

  let residual = MLXRandom.uniform(low: -1.0, high: 1.0, [1, h, w, c]).asType(.float16)
  let half = MLXArray.full([c], values: MLXArray(Float(0.5)))
  let y = GraphExecutor.splitResidual(parts, bias: bias, gamma: half, residual: residual)
  #expect(maxError(y, residual.asType(.float32) + sum.reshaped([1, h, w, c]) * 0.5) < 2e-3)
}

/// A whole ConvNeXt block, wired as in the driving models. Its fc2 (128 x 4096 @ 4096 x 1024) is split on NAX GPUs only.
@Test func fusedConvNeXtBlock() throws {
  let (h, w, c) = (8, 16, 1024)
  func random(_ shape: [Int], _ scale: Float) -> MLXArray { (MLXRandom.normal(shape) * scale).asType(.float16) }
  let x = random([1, c, h, w], 1)
  let gamma = which(MLXArray(0..<c) % 2 .== 0, MLXArray(Float(1e-5)), MLXArray(Float(0.5))).asType(.float16)
  let weights = [
    "w": random([c, 1, 7, 7], 0.2), "b": random([c], 0.5), "nw": MLXArray.ones([c], dtype: .float16), "nb": random([c], 0.1),
    "w1": random([c, 4 * c], 0.03), "b1": random([4 * c], 0.1), "w2": random([4 * c, c], 0.015), "b2": random([c], 0.1),
    "one": MLXArray.ones([1, c, 1, 1], dtype: .float16), "gamma": gamma.reshaped([1, c, 1, 1]),
  ]
  let nodes = #"""
    {"op":"Transpose","domain":"","name":"i1","inputs":["x"],"outputs":["i1"],"attrs":{"perm":[0,2,3,1]}},
    {"op":"Transpose","domain":"","name":"i2","inputs":["i1"],"outputs":["r"],"attrs":{"perm":[0,3,1,2]}},
    {"op":"Conv","domain":"","name":"c","inputs":["r","w","b"],"outputs":["c"],"attrs":{"group":1024,"pads":[3,3,3,3],"strides":[1,1],"dilations":[1,1]}},
    {"op":"Transpose","domain":"","name":"t","inputs":["c"],"outputs":["t"],"attrs":{"perm":[0,2,3,1]}},
    {"op":"LayerNormalization","domain":"","name":"n","inputs":["t","nw","nb"],"outputs":["n"],"attrs":{"axis":-1,"epsilon":1e-05}},
    {"op":"MatMul","domain":"","name":"m1","inputs":["n","w1"],"outputs":["m1"],"attrs":{}},
    {"op":"Add","domain":"","name":"a1","inputs":["m1","b1"],"outputs":["a1"],"attrs":{}},
    {"op":"Gelu","domain":"","name":"g","inputs":["a1"],"outputs":["g"],"attrs":{"approximate":"none"}},
    {"op":"MatMul","domain":"","name":"m2","inputs":["g","w2"],"outputs":["m2"],"attrs":{}},
    {"op":"Add","domain":"","name":"a2","inputs":["m2","b2"],"outputs":["a2"],"attrs":{}},
    {"op":"Transpose","domain":"","name":"t2","inputs":["a2"],"outputs":["t2"],"attrs":{"perm":[0,3,1,2]}},
    {"op":"Mul","domain":"","name":"s","inputs":["t2","gamma"],"outputs":["s"],"attrs":{}},
    {"op":"Add","domain":"","name":"a","inputs":["s","r"],"outputs":["y"],"attrs":{}}
    """#
  let f = weights.mapValues { $0.asType(.float32) }, x32 = x.asType(.float32).transposed(0, 2, 3, 1)
  let n = depthwiseNormReference(x32, f["w"]!, f["b"]!, f["nw"]!, f["nb"]!, eps: 1e-5)
  let a1 = matmul(n, f["w1"]!) + f["b1"]!
  let g = 0.5 * a1 * (1 + erf(a1 * Float(0.5.squareRoot())))
  let ref = (x32 + (matmul(g, f["w2"]!) + f["b2"]!) * gamma.asType(.float32)).transposed(0, 3, 1, 2)

  let fused = try runFused(nodes, inputs: ["x": x], weights: weights)
  let splits = GraphExecutor.hasNAX && GraphExecutor.naxSplitCount(h * w, c, 4 * c) > 1
  #expect(fused.fused == (splits ? [.depthwiseNorm: 1, .splitResidual: 1] : [.depthwiseNorm: 1]))
  #expect(fused.y.shape == ref.shape && maxError(fused.y, ref) < 1e-2)
  let separate = try runFused(nodes, inputs: ["x": x], weights: weights, fusions: [])
  #expect(separate.fused.isEmpty && maxError(separate.y, ref) < 1e-2)
}

@Test func qkvWithoutFiveDimensions() throws {
  let x = MLXRandom.normal([1, 12, 3 * 2 * 16])
  let r = x.reshaped([1, 12, 3, 2, 16]).transposed(2, 0, 3, 1, 4)
  // told apart by position, so a swapped q, k or v shows
  let ref = r[0] + 10 * r[1] + 100 * r[2]
  let nodes = #"""
    {"op":"Reshape","domain":"","name":"r","inputs":["x","shape"],"outputs":["r"],"attrs":{"allowzero":1}},
    {"op":"Transpose","domain":"","name":"t","inputs":["r"],"outputs":["t"],"attrs":{"perm":[2,0,3,1,4]}},
    {"op":"Split","domain":"","name":"s","inputs":["t"],"outputs":["s0","s1","s2"],"attrs":{"axis":0,"num_outputs":3}},
    {"op":"Squeeze","domain":"","name":"q","inputs":["s0","zero"],"outputs":["q"],"attrs":{}},
    {"op":"Squeeze","domain":"","name":"k","inputs":["s1","zero"],"outputs":["k"],"attrs":{}},
    {"op":"Squeeze","domain":"","name":"v","inputs":["s2","zero"],"outputs":["v"],"attrs":{}},
    {"op":"Mul","domain":"","name":"k10","inputs":["k","ten"],"outputs":["k10"],"attrs":{}},
    {"op":"Mul","domain":"","name":"v100","inputs":["v","hundred"],"outputs":["v100"],"attrs":{}},
    {"op":"Add","domain":"","name":"qk","inputs":["q","k10"],"outputs":["qk"],"attrs":{}},
    {"op":"Add","domain":"","name":"qkv","inputs":["qk","v100"],"outputs":["y"],"attrs":{}}
    """#
  let weights = [
    "shape": MLXArray([Int64(1), 12, 3, 2, 16]), "zero": MLXArray([Int64(0)]),
    "ten": MLXArray(Float(10)), "hundred": MLXArray(Float(100)),
  ]
  let fused = try runFused(nodes, inputs: ["x": x], weights: weights)
  #expect(fused.fused == [.qkv: 1] && close(fused.y, ref))
  let separate = try runFused(nodes, inputs: ["x": x], weights: weights, fusions: [])
  #expect(separate.fused.isEmpty && close(separate.y, ref))
}

@Test func fusedGemmHeads() throws {
  let x = MLXRandom.normal([1, 64]).asType(.float16), sizes = [24, 3, 9]
  var weights = ["scale": MLXArray.full([24], values: MLXArray(Float(1e-6))).asType(.float16)]
  for (i, n) in sizes.enumerated() {
    weights["w\(i)"] = (MLXRandom.normal([n, 64]) * 0.1).asType(.float16)
    weights["b\(i)"] = MLXRandom.normal([n]).asType(.float16)
  }
  // The last head is scaled by alpha, so it isn't one of the group.
  let nodes = #"""
    {"op":"Gemm","domain":"","name":"g0","inputs":["x","w0","b0"],"outputs":["g0"],"attrs":{"alpha":1.0,"beta":1.0,"transA":0,"transB":1}},
    {"op":"Gemm","domain":"","name":"g1","inputs":["x","w1","b1"],"outputs":["g1"],"attrs":{"alpha":1.0,"beta":1.0,"transA":0,"transB":1}},
    {"op":"Mul","domain":"","name":"m","inputs":["g0","scale"],"outputs":["m0"],"attrs":{}},
    {"op":"Gemm","domain":"","name":"g2","inputs":["x","w2","b2"],"outputs":["g2"],"attrs":{"alpha":1.0,"beta":1.0,"transA":0,"transB":1}},
    {"op":"Gemm","domain":"","name":"g3","inputs":["x","w2","b2"],"outputs":["g3"],"attrs":{"alpha":2.0,"beta":1.0,"transA":0,"transB":1}},
    {"op":"Concat","domain":"","name":"c","inputs":["g2","m0","g0","g1","g3"],"outputs":["y"],"attrs":{"axis":1}}
    """#
  func head(_ i: Int, _ alpha: Float = 1) -> MLXArray {
    matmul(x.asType(.float32), weights["w\(i)"]!.asType(.float32).T) * alpha + weights["b\(i)"]!.asType(.float32)
  }
  let ref = concatenated([head(2), head(0) * weights["scale"]!.asType(.float32), head(0), head(1), head(2, 2)], axis: 1)
  let fused = try runFused(nodes, inputs: ["x": x], weights: weights)
  #expect(fused.fused == [.gemms: 1] && fused.y.shape == ref.shape && maxError(fused.y, ref) < 5e-3)
  let separate = try runFused(nodes, inputs: ["x": x], weights: weights, fusions: [])
  #expect(separate.fused.isEmpty && maxError(separate.y, ref) < 5e-3)
}

@Test func fusedPolicySplitBiasResidual() throws {
  // 3D policy block shape [1, 288, 1024] x [1024, 512] + bias + residual -> hits 4-way split on NAX.
  let a = (MLXRandom.normal([1, 288, 1024]) * 0.05).asType(.float16)
  let r = (MLXRandom.normal([1, 288, 512]) * 0.1).asType(.float16)
  let w = (MLXRandom.normal([1024, 512]) * 0.05).asType(.float16)
  let b = (MLXRandom.normal([512]) * 0.1).asType(.float16)
  let nodes = #"""
    {"op":"MatMul","domain":"","name":"m","inputs":["a","w"],"outputs":["p"],"attrs":{}},
    {"op":"Add","domain":"","name":"ab","inputs":["p","b"],"outputs":["pb"],"attrs":{}},
    {"op":"Add","domain":"","name":"ar","inputs":["r","pb"],"outputs":["y"],"attrs":{}}
    """#
  let ref = r.asType(.float32) + matmul(a.asType(.float32), w.asType(.float32)) + b.asType(.float32)
  let fused = try runFused(nodes, inputs: ["a": a, "r": r], weights: ["w": w, "b": b])
  let expectedCount = GraphExecutor.hasNAX && GraphExecutor.naxSplitCount(288, 512, 1024) > 1 ? 1 : 0
  #expect((fused.fused[.splitResidual] ?? 0) == expectedCount)
  #expect(fused.y.shape == ref.shape && maxError(fused.y, ref) < 5e-3)
}

// MARK: - policy graph cuts

/// JSON for a node whose first output is also its name.
private func policyNode(_ op: String, _ name: String, _ inputs: [String], _ attrs: String = "{}",
                        outputs: [String]? = nil) -> String {
  #"{"op":"\#(op)","domain":"","name":"\#(name)","inputs":\#(inputs),"outputs":\#(outputs ?? [name]),"attrs":\#(attrs)}"#
}

private func checkPolicy(_ nodes: [String], _ inputs: [String: MLXArray], _ weights: [String: MLXArray],
                         _ enabled: GraphExecutor.Fusions, expected: [GraphExecutor.Fusion: Int]) throws {
  let json = nodes.joined(separator: ",")
  let actual = try runFused(json, inputs: inputs, weights: weights, fusions: enabled)
  let reference = try runFused(json, inputs: inputs, weights: weights, fusions: [])
  #expect(actual.fused == expected)
  #expect(reference.fused.isEmpty)
  #expect(actual.y.dtype == reference.y.dtype)
  try #require(actual.y.shape == reference.y.shape)
  #expect(maxError(actual.y, reference.y) < (reference.y.dtype == .float16 ? 5e-3 : 1e-4))
}

/// No mask, a partially visible interior row and a fully visible final row.
@Test(arguments: [false, true], ["none", "partial", "full"])
func singleQueryPolicy(half: Bool, mask: String) throws {
  let dtype: DType = half ? .float16 : .float32
  // At 64 tokens the full output projection and fc2 use packed split-K on NAX.
  let s = mask == "full" ? 64 : 12, d = 128, h = 2, head = 64
  var seed: UInt64 = 0
  func random(_ shape: [Int], _ scale: Float = 0.04) -> MLXArray {
    seed += 1
    return MLXRandom.normal(shape, scale: scale, key: MLXRandom.key(seed)).asType(dtype)
  }
  let inputs = ["x": random([1, s, d], 0.5)]
  var weights = [
    "shape": MLXArray([1, s, 3, h, head].map(Int32.init)), "merged": MLXArray([1, s, d].map(Int32.init)),
    "index": MLXArray(Int32(mask == "partial" ? 3 : -1)), "scale": MLXArray(Float(0.125)).asType(dtype),
    "nw": MLXArray.ones([d], dtype: dtype), "nb": random([d]),
    "hw": MLXArray.ones([head], dtype: dtype), "hb": random([head]),
  ]
  var nodes = [policyNode("LayerNormalization", "ln1", ["x", "nw", "nb"])]
  func dense(_ input: String, _ name: String, _ k: Int, _ n: Int) {
    weights[name + "W"] = random([k, n])
    weights[name + "B"] = random([n])
    nodes.append(policyNode("MatMul", name + "M", [input, name + "W"]))
    nodes.append(policyNode("Add", name, [name + "B", name + "M"]))
  }
  dense("ln1", "qkv", d, 3 * d)
  nodes += [
    policyNode("Reshape", "r", ["qkv", "shape"]),
    policyNode("Transpose", "t", ["r"], #"{"perm":[2,0,3,1,4]}"#),
    policyNode("Split", "split", ["t"], #"{"axis":0,"num_outputs":3}"#, outputs: ["sq", "sk", "sv"]),
  ]
  for part in ["q", "k", "v"] {
    nodes.append(policyNode("Squeeze", part, ["s" + part], #"{"axes":[0]}"#))
  }
  let masked = mask != "none"
  if masked {
    weights["visible"] = tril(MLXArray.ones([s, s])).asType(.bool)
    weights["low"] = MLXArray(mask == "full" ? Float(-65504) : -Float.infinity).asType(dtype)
    nodes += [
      policyNode("LayerNormalization", "qn", ["q", "hw", "hb"]),
      policyNode("LayerNormalization", "kn", ["k", "hw", "hb"]),
      policyNode("Not", "blocked", ["visible"]),
    ]
  }
  nodes += [
    policyNode("Transpose", "kt", [masked ? "kn" : "k"], #"{"perm":[0,1,3,2]}"#),
    policyNode("MatMul", "scores", [masked ? "qn" : "q", "kt"]),
    policyNode("Mul", "scaled", ["scores", "scale"]),
  ]
  if masked { nodes.append(policyNode("Where", "masked", ["blocked", "low", "scaled"])) }
  nodes += [
    policyNode("Softmax", "p", [masked ? "masked" : "scaled"]),
    policyNode("MatMul", "av", ["p", "v"]),
    policyNode("Transpose", "at", ["av"], #"{"perm":[0,2,1,3]}"#),
    policyNode("Reshape", "a", ["at", "merged"]),
  ]
  dense("a", "proj", d, d)
  nodes.append(policyNode("Add", "mid", ["x", "proj"]))
  nodes.append(policyNode("LayerNormalization", "ln2", ["mid", "nw", "nb"]))
  dense("ln2", "up", d, 2 * d)
  nodes.append(policyNode("Gelu", "gelu", ["up"], #"{"approximate":"tanh"}"#))
  dense("gelu", "down", 2 * d, d)
  nodes.append(policyNode("Add", "end", ["down", "mid"]))
  nodes.append(policyNode("Gather", "y", ["end", "index"], #"{"axis":1}"#))
  try checkPolicy(nodes, inputs, weights, mask == "full" ? .singleQuery : .all, expected: [.singleQuery: 1])

  if mask == "partial" {
    // Another reader needs the complete intermediate residual.
    nodes.append(policyNode("Identity", "alsoMid", ["mid"]))
    try checkPolicy(nodes, inputs, weights, .all, expected: [.qkv: 1])
  } else if mask == "full" {
    // A finite fill must be preserved when the selected row actually uses it.
    weights["index"] = MLXArray(Int32(0))
    weights["low"] = MLXArray(Float(-1)).asType(dtype)
    try checkPolicy(nodes, inputs, weights, .singleQuery, expected: [:])
  } else if mask == "none" {
    // A vector index preserves the sequence dimension.
    weights["index"] = MLXArray([Int32(1)])
    try checkPolicy(nodes, inputs, weights, .singleQuery, expected: [:])
  }
}

@Test(arguments: [false, true], [false, true])
func factoredPolicyCondition(half: Bool, flatten: Bool) throws {
  let dtype: DType = half ? .float16 : .float32
  func random(_ shape: [Int], _ seed: UInt64) -> MLXArray {
    MLXRandom.normal(shape, scale: 0.2, key: MLXRandom.key(seed)).asType(dtype)
  }
  let inputs = ["x": random([1, 3, 8, 32], 1), "cond": random([1, 3, 1, 12], 2)]
  let weights = [
    "shape": MLXArray([Int32(1), 1, 8, 1]), "flat": MLXArray([Int32(1), 24, 44]),
    "w": random([44, 32], 3), "b": random([32], 4), "w2": random([44, 32], 5), "b2": random([32], 6),
  ]
  var nodes = [
    policyNode("Expand", "wide", ["cond", "shape"]),
    policyNode("Concat", "cat", ["x", "wide"], #"{"axis":-1}"#),
  ]
  if flatten { nodes.append(policyNode("Reshape", "r", ["cat", "flat"])) }
  let joined = flatten ? "r" : "cat"
  nodes += [policyNode("MatMul", "mm", [joined, "w"]), policyNode("Add", "a", ["mm", "b"])]
  let finish = policyNode("Identity", "y", ["a"])
  try checkPolicy(nodes + [finish], inputs, weights, .factorCond, expected: [.factorCond: 1])

  if !flatten {
    // The actual graph shares the 4D Concat between two policy stacks.
    nodes += [
      policyNode("MatMul", "mm2", [joined, "w2"]), policyNode("Add", "a2", ["b2", "mm2"]),
      policyNode("Add", "y", ["a", "a2"]),
    ]
    try checkPolicy(nodes, inputs, weights, .all, expected: [.factorCond: 2])
    nodes.append(policyNode("Identity", "other", ["cat"]))
    try checkPolicy(nodes, inputs, weights, .all, expected: [:])
  } else {
    var untiled = inputs
    untiled["cond"] = random([1, 3, 8, 12], 7)
    try checkPolicy(nodes + [finish], untiled, weights, .all, expected: [:])
  }
}

@Test func splitBiasResidualKernelMatchesFloat32Reference() {
  let parts = MLXRandom.normal([4, 64, 512], scale: 0.1, key: MLXRandom.key(11)).asType(.float16)
  let bias = MLXRandom.normal([512], scale: 0.1, key: MLXRandom.key(12)).asType(.float16)
  let residual = MLXRandom.normal([1, 64, 512], scale: 0.2, key: MLXRandom.key(13)).asType(.float16)
  let y = GraphExecutor.splitBiasResidual(parts, bias: bias, residual: residual)
  let ref = (residual.asType(.float32) + parts.asType(.float32).sum(axis: 0).reshaped([1, 64, 512]) + bias.asType(.float32)).asType(.float16)
  #expect(maxError(y, ref) < 1e-3)
}

@Test func dualSplitKMatMulsIntoSameAddDoNotCollide() throws {
  let x1 = MLXRandom.normal([1, 64, 512], scale: 0.1, key: MLXRandom.key(21)).asType(.float16)
  let x2 = MLXRandom.normal([1, 64, 512], scale: 0.1, key: MLXRandom.key(22)).asType(.float16)
  let w1 = MLXRandom.normal([512, 512], scale: 0.05, key: MLXRandom.key(23)).asType(.float16)
  let b1 = MLXRandom.normal([512], scale: 0.1, key: MLXRandom.key(24)).asType(.float16)
  let w2 = MLXRandom.normal([512, 512], scale: 0.05, key: MLXRandom.key(25)).asType(.float16)
  let b2 = MLXRandom.normal([512], scale: 0.1, key: MLXRandom.key(26)).asType(.float16)
  let nodes = [
    policyNode("MatMul", "m1", ["x1", "w1"]),
    policyNode("Add", "a1", ["m1", "b1"]),
    policyNode("MatMul", "m2", ["x2", "w2"]),
    policyNode("Add", "a2", ["m2", "b2"]),
    policyNode("Add", "y", ["a1", "a2"]),
  ]
  let actual = try runFused(nodes.joined(separator: ","), inputs: ["x1": x1, "x2": x2],
                            weights: ["w1": w1, "b1": b1, "w2": w2, "b2": b2], fusions: .all)
  let ref = try runFused(nodes.joined(separator: ","), inputs: ["x1": x1, "x2": x2],
                         weights: ["w1": w1, "b1": b1, "w2": w2, "b2": b2], fusions: [])
  #expect(actual.fused[.splitResidual, default: 0] <= 1)
  #expect(maxError(actual.y, ref.y) < 5e-3)
}

@Test func narrowSplitKSkipsDeviceAddressSpaceKernel() throws {
  let x = MLXRandom.normal([1, 64, 512], scale: 0.1, key: MLXRandom.key(31)).asType(.float16)
  let r = MLXRandom.normal([1, 64, 4], scale: 0.1, key: MLXRandom.key(32)).asType(.float16)
  let w = MLXRandom.normal([512, 4], scale: 0.05, key: MLXRandom.key(33)).asType(.float16)
  let b = MLXRandom.normal([4], scale: 0.1, key: MLXRandom.key(34)).asType(.float16)
  let nodes = [
    policyNode("MatMul", "m", ["x", "w"]),
    policyNode("Add", "a", ["m", "b"]),
    policyNode("Add", "y", ["a", "r"]),
  ]
  let actual = try runFused(nodes.joined(separator: ","), inputs: ["x": x, "r": r],
                            weights: ["w": w, "b": b], fusions: .all)
  let ref = try runFused(nodes.joined(separator: ","), inputs: ["x": x, "r": r],
                         weights: ["w": w, "b": b], fusions: [])
  #expect(actual.fused[.splitResidual, default: 0] == 0)
  #expect(maxError(actual.y, ref.y) < 5e-3)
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
