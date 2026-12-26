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

  /// Rewrites that emit several nodes as one op (see `FusedNodes`).
  public enum Fusion: String, CaseIterable, Sendable {
    case depthwiseNorm, splitResidual, qkv, gemms
  }
  /// The node each fused group runs in place of (its anchor) -> the group.
  private var fused: [String: FusedNodes] = [:]
  /// The other nodes of the groups in `fused`.
  private var fusedAway: Set<String> = []
  /// How many groups of each kind the last `run` emitted fused, rather than node by node.
  public private(set) var fusedCounts: [Fusion: Int] = [:]

  public init(directory: URL, fusions: Set<Fusion> = Set(Fusion.allCases)) throws {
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
    findFusions(fusions)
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

  /// Value name -> the one node input it feeds. Values used more than once, or that are graph outputs, are left out.
  private func soleConsumers() -> [String: NodeSpec] {
    var consumers: [String: [NodeSpec]] = [:]
    for node in spec.nodes where !folded.contains(node.name) {
      for inp in node.inputs where !inp.isEmpty { consumers[inp, default: []].append(node) }
    }
    for output in spec.outputs { consumers[output.name] = nil }
    return consumers.compactMapValues { $0.count == 1 ? $0[0] : nil }
  }

  /// Finds `MatMul(x, W) + bias` where `W` is a 2D constant weight (not int8 or attention) and `bias` is a 1D
  /// constant of matching output width, so `addMM` can fuse the bias add into the GEMM epilogue.
  private func findBiasedMatMuls() {
    let soleConsumer = soleConsumers()
    for node in spec.nodes where node.op == "MatMul" && !folded.contains(node.name) {
      guard attention[node.name] == nil, int8[node.inputs[1]] == nil else { continue }
      guard let w = weights[node.inputs[1]], w.ndim == 2 else { continue }
      let outName = node.outputs[0]
      guard let addNode = soleConsumer[outName], addNode.op == "Add" else { continue }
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

  /// Nodes that run as one op. Matched on the wiring and the weights at load; `emitFused` checks the shapes and
  /// dtypes that are only known in `run`, and if they don't fit, the nodes run one by one as usual.
  private struct FusedNodes {
    enum Op {
      /// 7x7 depthwise Conv -> Transpose to NHWC -> LayerNormalization. `weight` is `[49, C]`.
      case depthwiseNorm(weight: MLXArray, eps: Float)
      /// split-K MatMul -> Add(bias) -> Transpose to NCHW -> Mul(gamma) -> Add(residual). `gamma` is `[C]`, fp32.
      case splitResidual(bias: String, gamma: MLXArray, residual: String)
      /// Reshape `[B, S, 3, H, D]` -> Transpose -> Split -> 3 Squeezes. `shape` is the Reshape's.
      case qkv(shape: [Int], outputs: [String])
      /// Gemms on the same input, weights and biases concatenated along the output; `cuts` separate them.
      case gemms(weight: MLXArray, bias: MLXArray, cuts: [Int])
    }
    let op: Op
    let nodes: [NodeSpec]  // in graph order

    var kind: Fusion {
      switch op {
      case .depthwiseNorm: .depthwiseNorm
      case .splitResidual: .splitResidual
      case .qkv: .qkv
      case .gemms: .gemms
      }
    }
  }

  private func findFusions(_ enabled: Set<Fusion>) {
    let next = soleConsumers()
    var prepared: [MLXArray] = []
    func add(_ op: FusedNodes.Op, _ nodes: [NodeSpec], anchor: NodeSpec) {
      fused[anchor.name] = FusedNodes(op: op, nodes: nodes)
      fusedAway.formUnion(nodes.map(\.name).filter { $0 != anchor.name })
    }

    var gemms: [String: [NodeSpec]] = [:]
    for node in spec.nodes where !folded.contains(node.name) {
      switch node.op {
      case "Conv" where enabled.contains(.depthwiseNorm):
        guard let (nodes, weight, eps) = matchDepthwiseNorm(node, next) else { continue }
        prepared.append(weight)
        add(.depthwiseNorm(weight: weight, eps: eps), nodes, anchor: node)
      case "MatMul" where enabled.contains(.splitResidual):
        guard let (nodes, op) = matchSplitResidual(node, next) else { continue }
        // the residual may be computed after the MatMul, so all of it waits for the last node
        add(op, nodes, anchor: nodes.last!)
      case "Reshape" where enabled.contains(.qkv):
        guard let (nodes, shape) = matchQKV(node, next) else { continue }
        add(.qkv(shape: shape, outputs: nodes.suffix(3).map { $0.outputs[0] }), nodes, anchor: node)
      case "Gemm" where enabled.contains(.gemms):
        if isPlainGemm(node) { gemms[node.inputs[0], default: []].append(node) }
      default:
        continue
      }
    }

    for group in gemms.values where group.count > 1 {
      let w = group.map { weights[$0.inputs[1]]! }, b = group.map { weights[$0.inputs[2]]! }
      guard w.allSatisfy({ $0.dtype == w[0].dtype && $0.dim(1) == w[0].dim(1) }) else { continue }
      let weight = concatenated(w, axis: 0), bias = concatenated(b, axis: 0)
      prepared += [weight, bias]
      let cuts = b.dropLast().reduce(into: [Int]()) { $0.append(($0.last ?? 0) + $1.dim(0)) }
      add(.gemms(weight: weight, bias: bias, cuts: cuts), group, anchor: group[0])
    }
    if !prepared.isEmpty { eval(prepared) }
  }

  private func matchDepthwiseNorm(_ conv: NodeSpec, _ next: [String: NodeSpec]) -> ([NodeSpec], MLXArray, Float)? {
    guard conv.inputs.count == 3, let w = weights[conv.inputs[1]], w.dtype == .float16, w.ndim == 4 else { return nil }
    let c = w.dim(0)  // already (O, kH, kW, I/g), see `prepareConvWeights`
    guard w.shape == [c, 7, 7, 1], conv.int("group") == c, Self.fitsDepthwiseNorm(channels: c),
          conv.ints("pads") == [3, 3, 3, 3], (conv.ints("strides") ?? [1, 1]) == [1, 1],
          (conv.ints("dilations") ?? [1, 1]) == [1, 1], ["", "()", "NOTSET"].contains(conv.string("auto_pad") ?? ""),
          let toNHWC = next[conv.outputs[0]], toNHWC.op == "Transpose", toNHWC.ints("perm") == [0, 2, 3, 1],
          let norm = next[toNHWC.outputs[0]], norm.op == "LayerNormalization", norm.inputs.count == 3,
          norm.inputs[0] == toNHWC.outputs[0], norm.outputs.count == 1, [-1, 3].contains(norm.int("axis") ?? -1),
          [conv.inputs[2], norm.inputs[1], norm.inputs[2]].allSatisfy({
            weights[$0].map { $0.shape == [c] && $0.dtype == .float16 } ?? false
          }) else { return nil }
    return ([conv, toNHWC, norm], contiguous(w.reshaped([c, 49]).transposed(1, 0)), norm.float("epsilon") ?? 1e-5)
  }

  private func matchSplitResidual(_ matMul: NodeSpec, _ next: [String: NodeSpec]) -> ([NodeSpec], FusedNodes.Op)? {
    guard let packed = weights[matMul.inputs[1]], splitPacked[matMul.inputs[1]] != nil, packed.dtype == .float16,
          let biased = biasedMatMuls[matMul.name], let addBias = next[matMul.outputs[0]],
          let toNCHW = next[biased.addOut], toNCHW.op == "Transpose", toNCHW.ints("perm") == [0, 3, 1, 2],
          let scale = next[toNCHW.outputs[0]], scale.op == "Mul",
          let add = next[scale.outputs[0]], add.op == "Add" else { return nil }
    let n = packed.dim(2)
    let gammaName = scale.inputs[scale.inputs[0] == toNCHW.outputs[0] ? 1 : 0]
    let residual = add.inputs[add.inputs[0] == scale.outputs[0] ? 1 : 0]
    guard n % 4 == 0, let gamma = weights[gammaName], gamma.dtype == .float16, [[1, n, 1, 1], [n, 1, 1]].contains(gamma.shape)
    else { return nil }
    // Some gammas are subnormal in fp16. Widened on the CPU, which keeps them exactly; the kernel only sees fp32.
    let wide = gamma.asType(.float32, stream: .cpu).reshaped([n])
    eval(wide)
    return ([matMul, addBias, toNCHW, scale, add], .splitResidual(bias: biased.bias, gamma: wide, residual: residual))
  }

  private func matchQKV(_ reshape: NodeSpec, _ next: [String: NodeSpec]) -> ([NodeSpec], [Int])? {
    guard reshape.inputs.count == 2, let shape = constInts[reshape.inputs[1]], shape.count == 5, shape[2] == 3,
          shape.allSatisfy({ $0 > 0 }),
          let permute = next[reshape.outputs[0]], permute.op == "Transpose", permute.ints("perm") == [2, 0, 3, 1, 4],
          let split = next[permute.outputs[0]], split.op == "Split", split.outputs.count == 3,
          [0, -5].contains(split.int("axis") ?? 0) else { return nil }
    if split.inputs.count > 1, !split.inputs[1].isEmpty, constInts[split.inputs[1]] != [1, 1, 1] { return nil }
    let squeezes = split.outputs.compactMap { next[$0] }
    guard squeezes.count == 3, squeezes.allSatisfy({ node in
      let axes = node.inputs.count > 1 ? constInts[node.inputs[1]] : node.ints("axes")
      return node.op == "Squeeze" && (axes == [0] || axes == [-5])
    }) else { return nil }
    return ([reshape, permute, split] + squeezes, shape)
  }

  /// `x @ W.T + b` with a constant `[N, K]` weight and `[N]` bias of the same dtype.
  private func isPlainGemm(_ n: NodeSpec) -> Bool {
    guard n.inputs.count == 3, weights[n.inputs[0]] == nil, let w = weights[n.inputs[1]], let b = weights[n.inputs[2]] else { return false }
    return (n.int("transA") ?? 0) == 0 && n.int("transB") == 1 && (n.float("alpha") ?? 1) == 1 && (n.float("beta") ?? 1) == 1
      && w.ndim == 2 && b.shape == [w.dim(0)] && b.dtype == w.dtype
  }

  /// Emits the group as one op. False, with nothing changed, if its inputs aren't what that op takes.
  private func emitFused(_ f: FusedNodes, _ env: inout [String: MLXArray], _ nhwc: inout [String: MLXArray]) -> Bool {
    let first = f.nodes[0], last = f.nodes[f.nodes.count - 1]
    switch f.op {
    case .depthwiseNorm(let weight, let eps):
      guard Self.canRunMetalKernels,
            let x = nhwc[first.inputs[0]] ?? env[first.inputs[0]].flatMap({ $0.ndim == 4 ? $0.transposed(0, 2, 3, 1) : nil }),
            x.dtype == .float16, x.dim(0) == 1, x.dim(3) == weight.dim(1),
            let bias = env[first.inputs[2]], let normWeight = env[last.inputs[1]], let normBias = env[last.inputs[2]]
      else { return false }
      env[last.outputs[0]] = Self.depthwiseNorm(x, weight: weight, bias: bias, normWeight: normWeight, normBias: normBias, eps: eps)

    case .splitResidual(let biasName, let gamma, let residualName):
      guard Self.canRunMetalKernels, let splits = splitPacked[first.inputs[1]], let packed = env[first.inputs[1]],
            let a = env[first.inputs[0]], let bias = env[biasName], let residual = nhwc[residualName],
            a.ndim == 4, a.dim(0) == 1, a.dtype == .float16, residual.dtype == .float16,
            residual.shape == Array(a.shape.dropLast()) + [packed.dim(2)] else { return false }
      let y = Self.splitResidual(Self.splitParts(a, packed, splits: splits), bias: bias, gamma: gamma, residual: residual)
      nhwc[last.outputs[0]] = y
      env[last.outputs[0]] = y.transposed(0, 3, 1, 2)

    case .qkv(let s, let outputs):
      guard let x = env[first.inputs[0]], x.shape == [s[0], s[1], 3 * s[3] * s[4]] else { return false }
      for (name, part) in zip(outputs, x.split(parts: 3, axis: 2)) {
        env[name] = part.reshaped([s[0], s[1], s[3], s[4]]).transposed(0, 2, 1, 3)
      }

    case .gemms(let weight, let bias, let cuts):
      guard let x = env[first.inputs[0]], x.ndim == 2 else { return false }
      for (node, part) in zip(f.nodes, addMM(bias, x, weight.T).split(indices: cuts, axis: 1)) {
        env[node.outputs[0]] = part
      }
    }
    fusedCounts[f.kind, default: 0] += 1
    return true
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
    fusedCounts = [:]
    for node in spec.nodes where !folded.contains(node.name) && !fusedAway.contains(node.name) {
      guard let group = fused[node.name] else {
        try step(node, &env, &nhwc)
        continue
      }
      if !emitFused(group, &env, &nhwc) {
        for n in group.nodes { try step(n, &env, &nhwc) }
      }
    }
    return Dictionary(uniqueKeysWithValues: try spec.outputs.map { o in
      guard let v = env[o.name] else { throw GraphError.missingValue(node: "graph", name: o.name) }
      return (o.name, v)
    })
  }

  /// Runs one node (with its bias Add, for the MatMuls in `biasedMatMuls`).
  private func step(_ node: NodeSpec, _ env: inout [String: MLXArray], _ nhwc: inout [String: MLXArray]) throws {
    if consumedAdds.contains(node.name) { return }
    if let y = try channelsLast(node, env, nhwc) {
      nhwc[node.outputs[0]] = y
      env[node.outputs[0]] = y.transposed(0, 3, 1, 2)
      return
    }
    if let biased = biasedMatMuls[node.name] {
      env[biased.addOut] = try executeBiasedMatMul(node, biasName: biased.bias, env: env)
      return
    }
    let outs = try execute(node, env)
    for (name, value) in zip(node.outputs, outs) where !name.isEmpty { env[name] = value }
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

  // MARK: - fused Metal kernels

  /// MLX's custom kernels only run on the GPU.
  private static var canRunMetalKernels: Bool { Device.defaultDevice().deviceType == .gpu }

  static func fitsDepthwiseNorm(channels c: Int) -> Bool { c >= 256 && c <= 2048 && c % 256 == 0 }

  /// `layerNorm(conv2d(x, w, padding: 3, groups: C) + bias)` for a 7x7 kernel, fp16 in and out and fp32 in between.
  /// `x` is `[1, H, W, C]`, `weight` is `[49, C]`. One threadgroup of 256 threads computes one pixel, so its channels
  /// never leave the threads between the conv and the norm. Neighbouring threads read neighbouring channels.
  static func depthwiseNorm(_ x: MLXArray, weight: MLXArray, bias: MLXArray, normWeight: MLXArray, normBias: MLXArray,
                            eps: Float) -> MLXArray {
    let h = x.dim(1), w = x.dim(2), c = x.dim(3)
    precondition(fitsDepthwiseNorm(channels: c))
    let lanes = c % 1024 == 0 ? 4 : c % 512 == 0 ? 2 : 1
    return depthwiseNormKernel(
      [x, weight, bias, normWeight, normBias, MLXArray(eps)],
      template: [("H", h), ("W", w), ("C", c), ("LANES", lanes)],
      grid: (256, h * w, 1), threadGroup: (256, 1, 1),
      outputShapes: [[1, h, w, c]], outputDTypes: [.float16])[0]
  }

  static let depthwiseNormHeader = """
    template <int N> struct lane_types;
    template <> struct lane_types<1> { typedef half h; typedef float f; };
    template <> struct lane_types<2> { typedef half2 h; typedef float2 f; };
    template <> struct lane_types<4> { typedef half4 h; typedef float4 f; };
    inline float lane_sum(float v) { return v; }
    inline float lane_sum(float2 v) { return v.x + v.y; }
    inline float lane_sum(float4 v) { return (v.x + v.y) + (v.z + v.w); }

    """

  static let depthwiseNormSource = """
      typedef typename lane_types<LANES>::h half_n;
      typedef typename lane_types<LANES>::f float_n;
      constexpr int STRIDE = 256 * LANES;
      constexpr int REPS = C / STRIDE;
      const int pixel = threadgroup_position_in_grid.y;
      const int first = thread_position_in_threadgroup.x * LANES;
      const int row = pixel / W, col = pixel % W;

      // Outside the image is zero, so only the part of the window inside it is summed.
      const int k0 = max(0, 3 - row), k1 = min(7, H + 3 - row);
      const int l0 = max(0, 3 - col), l1 = min(7, W + 3 - col);
      float_n v[REPS];
      for (int r = 0; r < REPS; r++) v[r] = float_n(0);
      for (int k = k0; k < k1; k++) {
        for (int l = l0; l < l1; l++) {
          const device half* xs = x + ((row + k - 3) * W + (col + l - 3)) * C + first;
          const device half* ws = weight + (k * 7 + l) * C + first;
          for (int r = 0; r < REPS; r++) {
            v[r] = fma(float_n(*(const device half_n*)(xs + r * STRIDE)),
                       float_n(*(const device half_n*)(ws + r * STRIDE)), v[r]);
          }
        }
      }

      threadgroup float sums[32];
      threadgroup float squares[32];
      float mean = 0;
      for (int r = 0; r < REPS; r++) {
        v[r] += float_n(*(const device half_n*)(bias + first + r * STRIDE));
        mean += lane_sum(v[r]);
      }
      mean = simd_sum(mean);
      if (simd_is_first()) sums[simdgroup_index_in_threadgroup] = mean;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mean = 0;
      for (uint g = 0; g < simdgroups_per_threadgroup; g++) mean += sums[g];
      mean /= C;

      float var = 0;
      for (int r = 0; r < REPS; r++) {
        v[r] -= mean;
        var += lane_sum(v[r] * v[r]);
      }
      var = simd_sum(var);
      if (simd_is_first()) squares[simdgroup_index_in_threadgroup] = var;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      var = 0;
      for (uint g = 0; g < simdgroups_per_threadgroup; g++) var += squares[g];
      const float scale = metal::precise::rsqrt(var / C + eps);

      device half* out = y + pixel * C + first;
      for (int r = 0; r < REPS; r++) {
        const float_n nw = float_n(*(const device half_n*)(norm_weight + first + r * STRIDE));
        const float_n nb = float_n(*(const device half_n*)(norm_bias + first + r * STRIDE));
        *(device half_n*)(out + r * STRIDE) = half_n(fma(v[r] * scale, nw, nb));
      }
    """

  private static let depthwiseNormKernel = MLXFast.metalKernel(
    name: "dw7x7_ln_fp16", inputNames: ["x", "weight", "bias", "norm_weight", "norm_bias", "eps"], outputNames: ["y"],
    source: depthwiseNormSource, header: depthwiseNormHeader)

  /// `residual + gamma * (parts.sum(axis: 0) + bias)`, fp16 in and out and fp32 in between. `parts` is `[S, M, C]`,
  /// `residual` holds `M * C` values, and `gamma` is fp32: it may be too small for fp16 to hold precisely.
  static func splitResidual(_ parts: MLXArray, bias: MLXArray, gamma: MLXArray, residual: MLXArray) -> MLXArray {
    let s = parts.dim(0), m = parts.dim(1), c = parts.dim(2)
    precondition(c % 4 == 0 && gamma.dtype == .float32)
    return splitResidualKernel(
      [parts, bias, gamma, residual],
      template: [("S", s), ("M", m), ("C", c)],
      grid: (c / 4, m, 1), threadGroup: (min(c / 4, 256), 1, 1),
      outputShapes: [residual.shape], outputDTypes: [.float16])[0]
  }

  static let splitResidualSource = """
      const int col = thread_position_in_grid.x * 4;
      const int at = thread_position_in_grid.y * C + col;
      float4 v = float4(*(const device half4*)(bias + col));
      for (int s = 0; s < S; s++) v += float4(*(const device half4*)(parts + s * M * C + at));
      v = fma(v, *(const device float4*)(gamma + col), float4(*(const device half4*)(residual + at)));
      *(device half4*)(y + at) = half4(v);
    """

  private static let splitResidualKernel = MLXFast.metalKernel(
    name: "split_sum_residual_fp16", inputNames: ["parts", "bias", "gamma", "residual"], outputNames: ["y"],
    source: splitResidualSource)

  /// The `[splits, M, N]` partial products of a split-K matmul; their sum over axis 0 is `a @ b`.
  static func splitParts(_ a: MLXArray, _ bPacked: MLXArray, splits: Int) -> MLXArray {
    let kPart = bPacked.dim(1)
    return matmul(a.reshaped([a.size / (kPart * splits), splits, kPart]).transposed(1, 0, 2), bPacked)
  }

  /// Batched NAX split-K matmul using pre-packed `[splits, K/splits, N]` contiguous NN weights.
  static func matmulSplitPacked(_ a: MLXArray, _ bPacked: MLXArray, splits: Int, bias: MLXArray? = nil) -> MLXArray {
    let sum = splitParts(a, bPacked, splits: splits).sum(axis: 0).reshaped(Array(a.shape.dropLast()) + [bPacked.dim(2)])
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
  static func naxSplitCount(_ m: Int, _ n: Int, _ k: Int) -> Int {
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
