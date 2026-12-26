import Foundation
import MLX

public enum GraphError: Error, CustomStringConvertible {
  case unsupportedOp(String)
  case missingValue(node: String, name: String)
  case badAttribute(node: String, String)

  public var description: String {
    switch self {
    case .unsupportedOp(let op): "unsupported op \(op)"
    case .missingValue(let node, let name): "\(node): missing value '\(name)'"
    case .badAttribute(let node, let msg): "\(node): \(msg)"
    }
  }
}

/// Interprets an ONNX graph (as exported by tools/onnx2mlx.py) with MLX ops.
/// Shapes are static, so the whole run is traced once by `mlx.compile` in `DrivingModel`.
public final class GraphExecutor {
  public let spec: GraphSpec
  private var weights: [String: MLXArray]
  /// Host copies of small integer constants (shapes, axes, slice bounds).
  private var constInts: [String: [Int]] = [:]
  /// Nodes computed only from constants, evaluated once at load (their outputs are in `weights`).
  private var folded: Set<String> = []
  /// 2D MatMul weights stored transposed `[N, K]` (NT layout for `addMM` / non-split-K).
  private var transposed: Set<String> = []
  /// 2D MatMul weights pre-packed as `[splits, K/splits, N]` (contiguous NN layout) for batched NAX split-K.
  private var splitPacked: [String: Int] = [:]
  /// MatMul node name -> (biasWeightName, consumedAddNodeName, addOutputName) fused into `addMM`.
  private var biasedMatMuls: [String: (bias: String, addNode: String, addOut: String)] = [:]
  /// Add node names consumed by `biasedMatMuls`.
  private var consumedAdds: Set<String> = []
  /// 2D MatMul weights stored in 8 bits (see `Quantization`).
  private var int8: [String: Int8Weight] = [:]
  /// Final MatMul of each written-out attention -> its fused form.
  private var attention: [String: Attention] = [:]

  public init(directory: URL) throws {
    spec = try GraphSpec.load(from: directory)
    weights = try loadArrays(url: directory.appending(path: "weights.safetensors"))
    for (name, w) in weights where (w.dtype == .int64 || w.dtype == .int32) && w.size <= 64 {
      constInts[name] = w.asType(.int64).asArray(Int64.self).map(Int.init)
    }
    int8 = Int8Weight.take(from: &weights)
    try validateOps()
    prepareConvWeights()
    try foldConstants()
    attention = findAttention()
    findBiasedMatMuls()
    prepareMatMulWeights()
  }

  /// Nodes whose inputs are all constants (masks, position embeddings, ...) give the same result
  /// every step; compute them once.
  private func foldConstants() throws {
    for node in spec.nodes {
      let inputs = node.inputs.filter { !$0.isEmpty }
      guard !inputs.isEmpty, inputs.allSatisfy({ weights[$0] != nil }) else { continue }
      let outs = try execute(node, weights)
      eval(outs)
      for (name, value) in zip(node.outputs, outs) where !name.isEmpty {
        weights[name] = value
        if (value.dtype == .int64 || value.dtype == .int32) && value.size <= 64 {
          constInts[name] = value.asType(.int64).asArray(Int64.self).map(Int.init)
        }
      }
      folded.insert(node.name)
    }
  }

  public static let supportedOps: Set<String> = [
    "Add", "Sub", "Mul", "Div", "Cast", "Concat", "Conv", "Expand", "Gather", "GatherND", "Gelu", "Gemm",
    "LayerNormalization", "MatMul", "Not", "ReduceMax", "ReduceMean", "Reshape", "Sigmoid", "Slice",
    "Softmax", "Split", "Squeeze", "Tanh", "Transpose", "Unsqueeze", "Where", "Contiguous", "Identity",
  ]

  private func validateOps() throws {
    if let bad = spec.nodes.first(where: { !Self.supportedOps.contains($0.op) }) {
      throw GraphError.unsupportedOp("\(bad.domain.isEmpty ? "" : bad.domain + ":")\(bad.op)")
    }
  }

  /// ONNX conv weights are (O, I/g, kH, kW); MLX wants (O, kH, kW, I/g). Do it once.
  private func prepareConvWeights() {
    for node in spec.nodes where node.op == "Conv" {
      let w = node.inputs[1]
      if let weight = weights[w], weight.ndim == 4 {
        weights[w] = weight.transposed(0, 2, 3, 1)
      }
    }
    eval(Array(weights.values))
  }

  /// Finds `MatMul(x, W) + bias` where `W` is a 2D constant weight (not int8 or attention) and `bias` is a 1D
  /// constant of matching output width, so `addMM` can fuse the bias add into the GEMM epilogue.
  private func findBiasedMatMuls() {
    var consumers: [String: [NodeSpec]] = [:]
    for node in spec.nodes where !folded.contains(node.name) {
      for inp in node.inputs where !inp.isEmpty { consumers[inp, default: []].append(node) }
    }
    let graphOutputs = Set(spec.outputs.map(\.name))
    for node in spec.nodes where node.op == "MatMul" && !folded.contains(node.name) {
      guard attention[node.name] == nil, int8[node.inputs[1]] == nil else { continue }
      guard let w = weights[node.inputs[1]], w.ndim == 2 else { continue }
      let outName = node.outputs[0]
      guard !graphOutputs.contains(outName), let uses = consumers[outName], uses.count == 1 else { continue }
      let addNode = uses[0]
      guard addNode.op == "Add", !folded.contains(addNode.name) else { continue }
      let other = addNode.inputs[0] == outName ? addNode.inputs[1] : addNode.inputs[0]
      guard let bias = weights[other], bias.ndim == 1, bias.dim(0) == w.dim(1), bias.dtype == w.dtype else { continue }
      biasedMatMuls[node.name] = (bias: other, addNode: addNode.name, addOut: addNode.outputs[0])
      consumedAdds.insert(addNode.name)
    }
  }

  /// Pre-transposes 2D MatMul weights to `[N, K]` for `addMM` / non-split-K NT GEMMs, or pre-packs
  /// small-M large-K weights into contiguous `[splits, K/splits, N]` for batched NAX split-K (where NN
  /// beats NT by up to 57% on M5 Max).
  private func prepareMatMulWeights() {
    let others = Set(spec.nodes.flatMap { $0.op == "MatMul" ? Array($0.inputs.prefix(1)) : $0.inputs })
      .union(spec.outputs.map(\.name))

    // Infer static M for each MatMul node via lazy shape propagation (zero GPU eval).
    var matMulM: [String: Int] = [:]
    if Self.hasNAX {
      var shapeEnv = weights
      for inp in spec.inputs {
        shapeEnv[inp.name] = MLXArray.zeros(inp.shape, dtype: DrivingModel.dtype(inp.dtype))
      }
      for node in spec.nodes where !folded.contains(node.name) {
        if node.op == "MatMul", let a = shapeEnv[node.inputs[0]], let w = weights[node.inputs[1]], w.ndim == 2, a.ndim >= 2 {
          let k = w.dim(0)
          if k > 0 && a.dim(-1) == k { matMulM[node.name] = a.size / k }
        }
        if let outs = try? execute(node, shapeEnv) {
          for (name, value) in zip(node.outputs, outs) where !name.isEmpty { shapeEnv[name] = value }
        }
      }
    }

    // Count how many MatMuls use each weight with what split count.
    var weightSplits: [String: Set<Int>] = [:]
    for node in spec.nodes where node.op == "MatMul" && !folded.contains(node.name) {
      let name = node.inputs[1]
      guard let w = weights[name], w.ndim == 2, !others.contains(name) else { continue }
      let splits: Int
      if Self.hasNAX, let m = matMulM[node.name] {
        splits = Self.naxSplitCount(m, w.dim(1), w.dim(0))
      } else {
        splits = 1
      }
      weightSplits[name, default: []].insert(splits)
    }

    var evalList: [MLXArray] = []
    for (name, splitsSet) in weightSplits {
      guard let w = weights[name], w.ndim == 2 else { continue }
      if Self.hasNAX, splitsSet.count == 1, let sp = splitsSet.first, sp > 1 {
        let k = w.dim(0), n = w.dim(1)
        let packed = contiguous(w.reshaped([sp, k / sp, n]))
        weights[name] = packed
        splitPacked[name] = sp
        evalList.append(packed)
      } else if transposed.insert(name).inserted {
        let t = contiguous(w.T)
        weights[name] = t
        evalList.append(t)
      }
    }
    if !evalList.isEmpty { eval(evalList) }
  }

  private struct Attention {
    let queries, keys, values: String
    let mask: String?
    let scale: Float
  }

  /// Finds `softmax(where(!mask, -inf, q @ k.T * scale)) @ v` (the mask is optional), which MLX runs as
  /// one kernel. The replaced nodes are still traced, but nothing uses them, so they never run.
  private func findAttention() -> [String: Attention] {
    var producer: [String: NodeSpec] = [:]
    for n in spec.nodes { for o in n.outputs { producer[o] = n } }
    var found: [String: Attention] = [:]
    for n in spec.nodes where n.op == "MatMul" {
      guard let soft = producer[n.inputs[0]], soft.op == "Softmax", [-1, 3].contains(soft.int("axis") ?? -1),
            var score = producer[soft.inputs[0]] else { continue }
      var mask: String?
      if score.op == "Where" {
        guard let not = producer[score.inputs[0]], not.op == "Not", let fill = weights[score.inputs[1]], fill.size == 1,
              fill.item(Float.self) == -.infinity, let scaled = producer[score.inputs[2]] else { continue }
        mask = not.inputs[0]
        score = scaled
      }
      guard score.op == "Mul", let scale = weights[score.inputs[1]], scale.size == 1,
            let qk = producer[score.inputs[0]], qk.op == "MatMul",
            let kT = producer[qk.inputs[1]], kT.op == "Transpose", kT.ints("perm") == [0, 1, 3, 2] else { continue }
      found[n.name] = Attention(queries: qk.inputs[0], keys: kT.inputs[0], values: n.inputs[1], mask: mask,
                                scale: scale.item(Float.self))
    }
    return found
  }

  /// Output dtype of every node (lazy, nothing is evaluated). Diagnostics only.
  public func dtypes(_ feeds: [String: MLXArray]) throws -> [(name: String, op: String, dtype: DType, shapes: [[Int]])] {
    var env = weights
    for (k, v) in feeds { env[k] = v }
    var rows: [(String, String, DType, [[Int]])] = []
    for node in spec.nodes where !folded.contains(node.name) {
      let shapes = node.inputs.compactMap { env[$0]?.shape }
      let outs = try execute(node, env)
      for (name, value) in zip(node.outputs, outs) where !name.isEmpty { env[name] = value }
      if let first = outs.first { rows.append((node.name, node.op, first.dtype, shapes + [first.shape])) }
    }
    return rows
  }

  public func run(_ feeds: [String: MLXArray]) throws -> [String: MLXArray] {
    var env = weights
    for (k, v) in feeds { env[k] = v }
    var nhwc: [String: MLXArray] = [:]
    for node in spec.nodes where !folded.contains(node.name) && !consumedAdds.contains(node.name) {
      if let y = try channelsLast(node, env, nhwc) {
        nhwc[node.outputs[0]] = y
        env[node.outputs[0]] = y.transposed(0, 3, 1, 2)
        continue
      }
      if let fused = biasedMatMuls[node.name] {
        let y = try executeBiasedMatMul(node, biasName: fused.bias, env: env)
        env[fused.addOut] = y
        continue
      }
      let outs = try execute(node, env)
      for (name, value) in zip(node.outputs, outs) where !name.isEmpty {
        env[name] = value
      }
    }
    return Dictionary(uniqueKeysWithValues: try spec.outputs.map { o in
      guard let v = env[o.name] else { throw GraphError.missingValue(node: "graph", name: o.name) }
      return (o.name, v)
    })
  }

  /// Executes a `MatMul(a, w) + bias` pair using `addMM` epilogue fusion or pre-packed split-K NAX dispatch.
  private func executeBiasedMatMul(_ n: NodeSpec, biasName: String, env: [String: MLXArray]) throws -> MLXArray {
    guard let a = env[n.inputs[0]], let w = env[n.inputs[1]], let bias = env[biasName] else {
      throw GraphError.missingValue(node: n.name, name: n.inputs[0])
    }
    if let splits = splitPacked[n.inputs[1]] {
      return Self.matmulSplitPacked(a, w, splits: splits, bias: bias)
    }
    if transposed.contains(n.inputs[1]) {
      return Self.matmulTransposed(a, w, bias: bias)
    }
    return Self.matmulNAX(a, w, bias: bias)
  }

  /// ONNX images are NCHW but MLX's convs (and the blocks' MLPs) are NHWC. Results that come out of an
  /// NHWC op stay NHWC through Add/Mul, so the residual path isn't copied between layouts in every block.
  /// Returns the NHWC result, or nil if the node isn't on such a path.
  private func channelsLast(_ n: NodeSpec, _ env: [String: MLXArray], _ nhwc: [String: MLXArray]) throws -> MLXArray? {
    switch n.op {
    case "Transpose" where n.ints("perm") == [0, 3, 1, 2]:
      return env[n.inputs[0]]
    case "Conv":
      return try execute(n, env)[0].transposed(0, 2, 3, 1)
    case "Add", "Mul":
      guard n.inputs.contains(where: { nhwc[$0] != nil }) else { return nil }
      let xs = n.inputs.compactMap { name in
        nhwc[name] ?? env[name].flatMap { $0.ndim == 4 ? $0.transposed(0, 2, 3, 1) : nil }
      }
      guard xs.count == 2 else { return nil }
      return n.op == "Add" ? xs[0] + xs[1] : xs[0] * xs[1]
    default:
      return nil
    }
  }

  /// Evaluates node by node and returns (node, op, ms) sorted by cost. Diagnostics only.
  public func profile(_ feeds: [String: MLXArray], runs: Int = 5) throws -> [(name: String, op: String, ms: Double)] {
    var totals: [String: (op: String, ms: Double)] = [:]
    for _ in 0..<runs {
      var env = weights
      for (k, v) in feeds { env[k] = v }
      eval(Array(feeds.values))
      for node in spec.nodes where !folded.contains(node.name) {
        let t0 = DispatchTime.now().uptimeNanoseconds
        let outs = try execute(node, env)
        eval(outs)
        let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
        totals[node.name, default: (node.op, 0)].ms += ms / Double(runs)
        for (name, value) in zip(node.outputs, outs) where !name.isEmpty { env[name] = value }
      }
    }
    return totals.map { ($0.key, $0.value.op, $0.value.ms) }.sorted { $0.ms > $1.ms }
  }

  // MARK: - ops

  private func execute(_ n: NodeSpec, _ env: [String: MLXArray]) throws -> [MLXArray] {
    func input(_ i: Int) throws -> MLXArray {
      guard i < n.inputs.count, let v = env[n.inputs[i]] else {
        throw GraphError.missingValue(node: n.name, name: i < n.inputs.count ? n.inputs[i] : "#\(i)")
      }
      return v
    }
    func optionalInput(_ i: Int) -> MLXArray? {
      i < n.inputs.count && !n.inputs[i].isEmpty ? env[n.inputs[i]] : nil
    }
    func ints(_ i: Int) throws -> [Int]? {
      guard i < n.inputs.count, !n.inputs[i].isEmpty else { return nil }
      if let c = constInts[n.inputs[i]] { return c }
      return try input(i).asType(.int64).asArray(Int64.self).map(Int.init)
    }
    func axis(_ a: Int, _ rank: Int) -> Int { a < 0 ? a + rank : a }

    switch n.op {
    case "Add": return [try input(0) + input(1)]
    case "Sub": return [try input(0) - input(1)]
    case "Mul": return [try input(0) * input(1)]
    case "Div":
      let a = try input(0), b = try input(1)
      if weights[n.inputs[1]] != nil, b.dtype == .float16 || b.dtype == .float32 {
        return [a * (1 / b)]
      }
      return [a / b]
    case "Contiguous", "Identity": return [try input(0)]
    case "Not": return [logicalNot(try input(0))]
    case "Sigmoid": return [sigmoid(try input(0))]
    case "Tanh": return [tanh(try input(0))]
    case "Where": return [which(try input(0), try input(1), try input(2))]
    case "MatMul":
      if let a = attention[n.name], let q = env[a.queries], let k = env[a.keys], let v = env[a.values] {
        let mask = a.mask.flatMap { env[$0] }.map { MLXFast.ScaledDotProductAttentionMaskMode.array($0) }
        return [MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: a.scale, mask: mask ?? .none)]
      }
      if let w = int8[n.inputs[1]] { return [w.multiply(try input(0))] }
      if let splits = splitPacked[n.inputs[1]] { return [Self.matmulSplitPacked(try input(0), try input(1), splits: splits)] }
      if transposed.contains(n.inputs[1]) { return [Self.matmulTransposed(try input(0), try input(1))] }
      return [Self.matmulNAX(try input(0), try input(1))]

    case "Cast":
      guard let to = n.int("to"), let dtype = Self.onnxDType(to) else {
        throw GraphError.badAttribute(node: n.name, "Cast to \(n.int("to") ?? -1)")
      }
      return [try input(0).asType(dtype)]

    case "Concat":
      let xs = try (0..<n.inputs.count).map(input)
      return [concatenated(xs, axis: n.int("axis") ?? 0)]

    case "Transpose":
      let x = try input(0)
      return [x.transposed(axes: n.ints("perm") ?? Array((0..<x.ndim).reversed()))]

    case "Reshape":
      let x = try input(0)
      guard var shape = try ints(1) else { throw GraphError.badAttribute(node: n.name, "Reshape without shape") }
      if (n.int("allowzero") ?? 0) == 0 {
        for (i, d) in shape.enumerated() where d == 0 { shape[i] = x.shape[i] }
      }
      return [x.reshaped(shape)]

    case "Squeeze":
      let x = try input(0)
      let axes = try ints(1) ?? n.ints("axes") ?? x.shape.indices.filter { x.shape[$0] == 1 }
      return [x.squeezed(axes: axes.map { axis($0, x.ndim) })]

    case "Unsqueeze":
      var x = try input(0)
      let axes = try ints(1) ?? n.ints("axes") ?? []
      let rank = x.ndim + axes.count
      for a in axes.map({ axis($0, rank) }).sorted() { x = x.expandedDimensions(axis: a) }
      return [x]

    case "Expand":
      let x = try input(0)
      guard let shape = try ints(1) else { throw GraphError.badAttribute(node: n.name, "Expand without shape") }
      return [broadcast(x, to: Self.broadcastShape(x.shape, shape))]

    case "Gather":
      let x = try input(0)
      let ax = axis(n.int("axis") ?? 0, x.ndim)
      if let i = weights[n.inputs[1]], i.ndim == 0, let c = constInts[n.inputs[1]]?.first {
        // a constant scalar index (e.g. one frame of a history queue) is a slice, not a gather
        let leading: [any MLXArrayIndex] = Array(repeating: MLXSlice.stride(), count: ax)
        return [x[leading + [(c < 0 ? c + x.shape[ax] : c) as any MLXArrayIndex]]]
      }
      var idx = try input(1).asType(.int32)
      idx = which(idx .< 0, idx + Int32(x.shape[ax]), idx)
      return [take(x, idx, axis: ax)]

    case "GatherND":
      guard (n.int("batch_dims") ?? 0) == 0 else { throw GraphError.badAttribute(node: n.name, "GatherND batch_dims") }
      let x = try input(0)
      let idx = try input(1).asType(.int32)
      let k = idx.shape.last!
      let strides = (0..<k).map { i in x.shape[(i + 1)..<k].reduce(1, *) }
      let dims = x.shape.prefix(k).map { Int32($0) }
      var lin = MLXArray.zeros(Array(idx.shape.dropLast()), type: Int32.self)
      for i in 0..<k {
        var c = idx[.ellipsis, i]
        c = which(c .< 0, c + dims[i], c)
        lin = lin + c * Int32(strides[i])
      }
      let flat = x.reshaped([-1] + Array(x.shape.dropFirst(k)))
      return [take(flat, lin, axis: 0)]

    case "Slice":
      var x = try input(0)
      guard let starts = try ints(1), let ends = try ints(2) else {
        throw GraphError.badAttribute(node: n.name, "Slice bounds")
      }
      let axes = try ints(3) ?? Array(0..<starts.count)
      let steps = try ints(4) ?? Array(repeating: 1, count: starts.count)
      for (i, a) in axes.enumerated() {
        let ax = axis(a, x.ndim)
        let dim = x.shape[ax]
        let step = steps[i]
        func clamp(_ v: Int, _ lo: Int, _ hi: Int) -> Int { min(max(v < 0 ? v + dim : v, lo), hi) }
        let s = step > 0 ? clamp(starts[i], 0, dim) : clamp(starts[i], -1, dim - 1)
        let e = step > 0 ? clamp(ends[i], 0, dim) : clamp(ends[i], -1, dim - 1)
        if step > 0 {
          if s == 0 && e == dim && step == 1 { continue }
          let leading: [any MLXArrayIndex] = Array(repeating: MLXSlice.stride(), count: ax)
          x = x[leading + [MLXSlice.stride(from: s, to: max(s, e), by: step) as any MLXArrayIndex]]
          continue
        }
        let idx = Array(stride(from: s, to: e, by: step)).map(Int32.init)
        if idx.count == dim && step == 1 { continue }
        x = take(x, MLXArray(idx), axis: ax)
      }
      return [x]

    case "Split":
      let x = try input(0)
      let ax = axis(n.int("axis") ?? 0, x.ndim)
      if let sizes = try ints(1) {
        let cuts = sizes.dropLast().reduce(into: [Int]()) { $0.append(($0.last ?? 0) + $1) }
        return x.split(indices: cuts, axis: ax)
      }
      return x.split(parts: n.int("num_outputs") ?? n.outputs.count, axis: ax)

    case "Softmax":
      return [softmax(try input(0), axis: n.int("axis") ?? -1, precise: true)]

    case "ReduceMax", "ReduceMean":
      let x = try input(0)
      let keep = (n.int("keepdims") ?? 1) == 1
      let axes = (try ints(1) ?? n.ints("axes") ?? []).map { axis($0, x.ndim) }
      if axes.isEmpty && (n.int("noop_with_empty_axes") ?? 0) == 1 { return [x] }
      let all = axes.isEmpty ? Array(0..<x.ndim) : axes
      return [n.op == "ReduceMax" ? x.max(axes: all, keepDims: keep) : x.mean(axes: all, keepDims: keep)]

    case "Gelu":
      let x = try input(0)
      if n.string("approximate") == "tanh" {
        let c = Float((2 / Double.pi).squareRoot())
        return [0.5 * x * (1 + tanh(c * (x + 0.044715 * x * x * x)))]
      }
      return [0.5 * x * (1 + erf(x * Float(1 / 2.0.squareRoot())))]

    case "Gemm":
      var a = try input(0), b = try input(1)
      if (n.int("transA") ?? 0) == 1 { a = a.T }
      if (n.int("transB") ?? 0) == 1 { b = b.T }
      let alpha = n.float("alpha") ?? 1, beta = n.float("beta") ?? 1
      if let c = optionalInput(2) {
        return [addMM(c, a, b, alpha: alpha, beta: beta)]
      }
      var y = matmul(a, b)
      if alpha != 1 { y = y * alpha }
      return [y]

    case "LayerNormalization":
      let x = try input(0)
      guard (n.int("axis") ?? -1) == -1 || n.int("axis") == x.ndim - 1 else {
        throw GraphError.badAttribute(node: n.name, "LayerNorm axis \(n.int("axis") ?? 0)")
      }
      // stash_type=1 (statistics in fp32) is what MLX's kernel does for fp16 inputs too.
      return [MLXFast.layerNorm(x, weight: optionalInput(1)?.asType(x.dtype), bias: optionalInput(2)?.asType(x.dtype),
                                eps: n.float("epsilon") ?? 1e-5)]

    case "Conv":
      let x = try input(0), w = try input(1)
      guard x.ndim == 4 else { throw GraphError.badAttribute(node: n.name, "only 2D Conv") }
      let pads = n.ints("pads") ?? [0, 0, 0, 0]
      guard pads.count == 4, pads[0] == pads[2], pads[1] == pads[3] else {
        throw GraphError.badAttribute(node: n.name, "asymmetric pads \(pads)")
      }
      if let ap = n.string("auto_pad"), !ap.isEmpty, ap != "NOTSET", ap != "()" {
        throw GraphError.badAttribute(node: n.name, "auto_pad \(ap)")
      }
      let s = n.ints("strides") ?? [1, 1], d = n.ints("dilations") ?? [1, 1]
      var image = x.transposed(0, 2, 3, 1)
      let groups = n.int("group") ?? 1, height = image.dim(1)
      // MLX's depthwise kernel only takes heights that are a multiple of 8, and is 4x faster than the
      // fallback: zero-pad the bottom (as the conv itself does) and drop the extra rows.
      let extend = groups > 1 && groups == image.dim(3) && height % 8 != 0 && image.dim(2) % 8 == 0
        && s == [1, 1] && d == [1, 1] && w.dim(1) <= 7 && w.dim(1) == 2 * pads[0] + 1 && w.dim(2) == 2 * pads[1] + 1
      if extend { image = padded(image, widths: [0, .init((0, 8 - height % 8)), 0, 0]) }
      var y = conv2d(image, w, stride: .init((s[0], s[1])), padding: .init((pads[0], pads[1])),
                     dilation: .init((d[0], d[1])), groups: groups)
      if extend { y = y[0..., ..<height] }
      if let b = optionalInput(2) { y = y + b }
      return [y.transposed(0, 3, 1, 2)]

    default:
      throw GraphError.unsupportedOp(n.op)
    }
  }

  /// Whether MLX runs matmuls on the GPU's matrix units (NAX: Apple GPU family 17+, e.g. M5, on
  /// macOS 26.2+), mirroring mlx's `is_nax_available`.
  static let hasNAX: Bool = {
    guard #available(macOS 26.2, *) else { return false }
    let arch = GPU.deviceInfo().architecture  // e.g. "applegpu_g17g"
    guard let gen = Int(arch.drop { !$0.isNumber }.prefix { $0.isNumber }), let kind = arch.last else { return false }
    return gen >= (kind == "p" ? 18 : 17)
  }()

  /// Max ('s') and Ultra ('d') Apple Silicon GPUs use a 2048 tile threshold in MLX's Case-1 SIMD split-K
  /// router (`matmul.cpp`), and have 32-80 cores that benefit from 4-way K-splits on small-M large-K NAX GEMMs.
  private static let isLargeGPU: Bool = {
    let arch = GPU.deviceInfo().architecture
    guard let kind = arch.last else { return false }
    return kind == "s" || kind == "d"
  }()

  /// Batched NAX split-K matmul using pre-packed `[splits, K/splits, N]` contiguous NN weights.
  static func matmulSplitPacked(_ a: MLXArray, _ bPacked: MLXArray, splits: Int, bias: MLXArray? = nil) -> MLXArray {
    let kPart = bPacked.dim(1), n = bPacked.dim(2), k = kPart * splits, m = a.size / k
    let parts = matmul(a.reshaped([m, splits, kPart]).transposed(1, 0, 2), bPacked)
    let sum = parts.sum(axis: 0).reshaped(Array(a.shape.dropLast()) + [n])
    return bias.map { sum + $0 } ?? sum
  }

  /// `a @ b` (+ optional `bias`) for a 2D weight `b`. Routes small-M×N large-K matmuls past MLX's non-NAX
  /// SIMD split-K fallback onto batched NAX GEMM, and uses `addMM` epilogue fusion when not split.
  static func matmulNAX(_ a: MLXArray, _ b: MLXArray, bias: MLXArray? = nil) -> MLXArray {
    guard hasNAX, b.ndim == 2, a.ndim >= 2, a.dim(-1) == b.dim(0) else {
      if let bias { return addMM2D(bias, a, b) }
      return matmul(a, b)
    }
    let k = b.dim(0), n = b.dim(1), m = a.size / k
    let splits = naxSplitCount(m, n, k)
    guard splits > 1 else {
      if let bias { return addMM2D(bias, a, b) }
      return matmul(a, b)
    }
    let parts = matmul(a.reshaped([m, splits, k / splits]).transposed(1, 0, 2), b.reshaped([splits, k / splits, n]))
    let sum = parts.sum(axis: 0).reshaped(Array(a.shape.dropLast()) + [n])
    return bias.map { sum + $0 } ?? sum
  }

  /// `a @ bT.T` (+ optional `bias`) for a 2D weight stored transposed `[N, K]`.
  static func matmulTransposed(_ a: MLXArray, _ bT: MLXArray, bias: MLXArray? = nil) -> MLXArray {
    let k = bT.dim(1), n = bT.dim(0), m = a.size / k
    guard a.ndim >= 2 else {
      if let bias { return addMM2D(bias, a, bT.T) }
      return matmul(a, bT.T)
    }
    // On NAX GPUs, split-K shapes are pre-packed NN via `splitPacked`; non-split weights (including M=32
    // where NAX bm=64 wastes half a tile) run directly through fused `addMM(bias, a, bT.T)`.
    guard !hasNAX, usesSimdSplitK(m, n, k) else {
      if let bias { return addMM2D(bias, a, bT.T) }
      return matmul(a, bT.T)
    }
    let halves = matmul(a.reshaped([m, 2, k / 2]).transposed(1, 0, 2), bT.reshaped([n, 2, k / 2]).transposed(1, 2, 0))
    let sum = halves.sum(axis: 0).reshaped(Array(a.shape.dropLast()) + [n])
    return bias.map { sum + $0 } ?? sum
  }

  /// Flattens leading batch/spatial dims of `a` to `[m, k]` so `addMM(bias, a2d, b)` hits the 2D NAX/STEEL
  /// fused epilogue kernel cleanly, then restores `a`'s leading shape.
  private static func addMM2D(_ bias: MLXArray, _ a: MLXArray, _ b: MLXArray) -> MLXArray {
    if a.ndim == 2 { return addMM(bias, a, b) }
    let k = a.dim(-1), n = b.dim(-1), m = a.size / k
    return addMM(bias, a.reshaped([m, k]), b).reshaped(Array(a.shape.dropLast()) + [n])
  }

  /// Non-NAX (M1-M4) split-K condition.
  private static func usesSimdSplitK(_ m: Int, _ n: Int, _ k: Int) -> Bool {
    ((m + 15) / 16) * ((n + 15) / 16) <= 1024 && k / 16 >= 8 && k >= max(m, n) && m >= 64 && k % 32 == 0
  }

  /// On NAX GPUs, batched NN split-K beats Case-1 SIMD split-K when M >= 64 (full NAX bm=64 tile)
  /// and K is large relative to M,N (e.g. stage2 fc2 [128,4096]x[4096,1024] -> 4-way split on Max/Ultra).
  private static func naxSplitCount(_ m: Int, _ n: Int, _ k: Int) -> Int {
    let tmnLimit = isLargeGPU ? 2048 : 1024
    let hitsSplitK = ((m + 15) / 16) * ((n + 15) / 16) <= tmnLimit && k / 16 >= 8 && k >= max(m, n) && m >= 64 && k % 32 == 0
    guard hitsSplitK else { return 1 }
    if isLargeGPU {
      let baseTiles = ((m + 63) / 64) * ((n + 127) / 128)
      if baseTiles <= 20 && k % 1024 == 0 && k / 4 >= 256 { return 4 }
    }
    return 2
  }

  static func onnxDType(_ t: Int) -> DType? {
    switch t {
    case 1: .float32
    case 2: .uint8
    case 3: .int8
    case 6: .int32
    case 7: .int64
    case 9: .bool
    case 10: .float16
    case 16: .bfloat16
    default: nil
    }
  }

  static func broadcastShape(_ a: [Int], _ b: [Int]) -> [Int] {
    let n = max(a.count, b.count)
    let pa = Array(repeating: 1, count: n - a.count) + a
    let pb = Array(repeating: 1, count: n - b.count) + b
    return zip(pa, pb).map { $0 == 1 ? $1 : ($1 == 1 ? $0 : max($0, $1)) }
  }
}
