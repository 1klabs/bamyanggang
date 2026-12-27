import Foundation
import Metal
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
  private(set) var transposed: Set<String> = []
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
    case depthwiseNorm, splitResidual, qkv, gemms, singleQuery, factorCond
  }

  public struct Fusions: OptionSet, Sendable {
    public let rawValue: Int
    public init(rawValue: Int) { self.rawValue = rawValue }
    fileprivate init(_ kind: Fusion) { rawValue = 1 << Fusion.allCases.firstIndex(of: kind)! }
    public static let depthwiseNorm = Self(.depthwiseNorm), splitResidual = Self(.splitResidual)
    public static let qkv = Self(.qkv), gemms = Self(.gemms)
    public static let singleQuery = Self(.singleQuery), factorCond = Self(.factorCond)
    public static let all = Self(Fusion.allCases.map(Self.init))
  }
  /// The node each fused group runs in place of (its anchor) -> the group.
  private var fused: [String: FusedNodes] = [:]
  /// The other nodes of the groups in `fused`.
  private var fusedAway: Set<String> = []
  /// How many groups of each kind the last `run` emitted fused, rather than node by node.
  public private(set) var fusedCounts: [Fusion: Int] = [:]

  public init(directory: URL, fusions: Fusions = .all) throws {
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
    let users = consumers()
    let next = users.compactMapValues { $0.count == 1 ? $0[0] : nil }
    findBiasedMatMuls(next)
    let widths = prepareMatMulWeights()
    findFusions(fusions, next: next, users: users, featureWidths: widths)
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

  /// Value name -> node inputs it feeds. Exclude graph outputs from all consumer-based rewrites.
  private func consumers() -> [String: [NodeSpec]] {
    var consumers: [String: [NodeSpec]] = [:]
    for node in spec.nodes where !folded.contains(node.name) {
      for inp in node.inputs where !inp.isEmpty { consumers[inp, default: []].append(node) }
    }
    for output in spec.outputs { consumers[output.name] = nil }
    return consumers
  }

  /// Finds `MatMul(x, W) + bias` where `W` is a 2D constant weight (not int8 or attention) and `bias` is a 1D
  /// constant of matching output width, so `addMM` can fuse the bias add into the GEMM epilogue.
  private func findBiasedMatMuls(_ soleConsumer: [String: NodeSpec]) {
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
  private func prepareMatMulWeights() -> [String: Int] {
    let others = Set(spec.nodes.flatMap { $0.op == "MatMul" ? Array($0.inputs.prefix(1)) : $0.inputs })
      .union(spec.outputs.map(\.name))

    // Infer static feature widths and MatMul M via lazy shape propagation (zero GPU eval).
    var matMulM: [String: Int] = [:]
    var featureWidths: [String: Int] = [:]
    for input in spec.inputs { featureWidths[input.name] = input.shape.last }
    do {
      var shapeEnv = weights
      for inp in spec.inputs {
        shapeEnv[inp.name] = MLXArray.zeros(inp.shape, dtype: DrivingModel.dtype(inp.dtype))
      }
      for node in spec.nodes where !folded.contains(node.name) {
        if node.op == "Concat", let feature = node.inputs.first {
          featureWidths[feature] = shapeEnv[feature]?.shape.last
        }
        if Self.hasNAX, node.op == "MatMul", let a = shapeEnv[node.inputs[0]], let w = weights[node.inputs[1]],
           w.ndim == 2, a.ndim >= 2, w.dtype == .float16 || w.dtype == .bfloat16 {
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
      if Self.hasNAX, w.dtype == .float16 || w.dtype == .bfloat16, let m = matMulM[node.name] {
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
    return featureWidths
  }

  /// Nodes that run as one op. Matched on the wiring and the weights at load; `emitFused` checks the shapes and
  /// dtypes that are only known in `run`, and if they don't fit, the nodes run one by one as usual.
  private struct FusedNodes {
    enum Op {
      /// 7x7 depthwise Conv -> Transpose to NHWC -> LayerNormalization. `weight` is `[49, C]`.
      case depthwiseNorm(weight: MLXArray, eps: Float)
      /// split-K MatMul -> Add(bias) [-> Transpose to NCHW -> Mul(gamma)] -> Add(residual). `gamma` is `[C]` fp32 for ConvNeXt, nil for 3D policy blocks.
      case splitResidual(bias: String, gamma: MLXArray?, residual: String)
      /// Reshape `[B, S, 3, H, D]` -> Transpose -> Split -> 3 Squeezes. `shape` is the Reshape's.
      case qkv(shape: [Int], outputs: [String])
      /// Gemms on the same input, weights and biases concatenated along the output; `cuts` separate them.
      case gemms(weight: MLXArray, bias: MLXArray, cuts: [Int])
      case singleQuery(SingleQuery)
      case factorCond([ConditionProjection])
    }
    let op: Op
    let nodes: [NodeSpec]  // in graph order

    var kind: Fusion {
      switch op {
      case .depthwiseNorm: .depthwiseNorm
      case .splitResidual: .splitResidual
      case .qkv: .qkv
      case .gemms: .gemms
      case .singleQuery: .singleQuery
      case .factorCond: .factorCond
      }
    }
  }

  private func findFusions(_ enabled: Fusions, next: [String: NodeSpec], users: [String: [NodeSpec]],
                           featureWidths: [String: Int]) {
    var prepared: [MLXArray] = []
    @discardableResult
    func add(_ op: FusedNodes.Op, _ nodes: [NodeSpec], anchor: NodeSpec) -> Bool {
      guard !nodes.contains(where: { fused[$0.name] != nil || fusedAway.contains($0.name) }) else { return false }
      fused[anchor.name] = FusedNodes(op: op, nodes: nodes)
      fusedAway.formUnion(nodes.map(\.name).filter { $0 != anchor.name })
      return true
    }

    // Reserve whole blocks before matching smaller groups such as the QKV split.
    if int8.isEmpty && !enabled.isDisjoint(with: [.singleQuery, .factorCond]) {
      for node in spec.nodes where !folded.contains(node.name) && !fusedAway.contains(node.name) {
        if enabled.contains(.singleQuery), node.op == "LayerNormalization",
           let (nodes, block) = matchSingleQuery(node, next, users),
           add(.singleQuery(block), nodes, anchor: node) {
          prepared += [block.q.w, block.q.b, block.kv.w, block.kv.b, block.proj.w, block.fc1.w, block.fc2.w]
        } else if enabled.contains(.factorCond), node.op == "Expand",
                  let (nodes, projections) = matchCondition(node, next, users, featureWidths),
                  add(.factorCond(projections), nodes, anchor: nodes[1]) {
          // The feature branch need only be available at the Concat.
          prepared += projections.flatMap { [$0.feature.w, $0.condition] }
        }
      }
    }
    var gemms: [String: [NodeSpec]] = [:]
    for node in spec.nodes where !folded.contains(node.name) && !fusedAway.contains(node.name) && fused[node.name] == nil {
      switch node.op {
      case "Conv" where enabled.contains(.depthwiseNorm):
        guard let (nodes, weight, eps) = matchDepthwiseNorm(node, next),
              add(.depthwiseNorm(weight: weight, eps: eps), nodes, anchor: node) else { continue }
        prepared.append(weight)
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
      let cuts = b.dropLast().reduce(into: [Int]()) { $0.append(($0.last ?? 0) + $1.dim(0)) }
      if add(.gemms(weight: weight, bias: bias, cuts: cuts), group, anchor: group[0]) {
        prepared += [weight, bias]
      }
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
          let biased = biasedMatMuls[matMul.name], let addBias = next[matMul.outputs[0]] else { return nil }
    let n = packed.dim(2)
    // MLX binds kernel inputs with < 8 elements into `constant` address space rather than `device`.
    guard n >= 8, n % 4 == 0, let afterBias = next[biased.addOut] else { return nil }
    // ConvNeXt block: MatMul -> Add(bias) -> Transpose(0,3,1,2) -> Mul(gamma) -> Add(residual)
    if afterBias.op == "Transpose", afterBias.ints("perm") == [0, 3, 1, 2],
       let scale = next[afterBias.outputs[0]], scale.op == "Mul",
       let add = next[scale.outputs[0]], add.op == "Add",
       fused[add.name] == nil, !fusedAway.contains(add.name) {
      let gammaName = scale.inputs[scale.inputs[0] == afterBias.outputs[0] ? 1 : 0]
      let residual = add.inputs[add.inputs[0] == scale.outputs[0] ? 1 : 0]
      guard let gamma = weights[gammaName], gamma.dtype == .float16, [[1, n, 1, 1], [n, 1, 1]].contains(gamma.shape)
      else { return nil }
      // Some gammas are subnormal in fp16. Widened on the CPU, which keeps them exactly; the kernel only sees fp32.
      let wide = gamma.asType(.float32, stream: .cpu).reshaped([n])
      eval(wide)
      return ([matMul, addBias, afterBias, scale, add], .splitResidual(bias: biased.bias, gamma: wide, residual: residual))
    }
    // Policy Transformer block: MatMul -> Add(bias) -> Add(residual)
    if afterBias.op == "Add", fused[afterBias.name] == nil, !fusedAway.contains(afterBias.name) {
      let residual = afterBias.inputs[afterBias.inputs[0] == biased.addOut ? 1 : 0]
      guard weights[residual] == nil else { return nil }
      return ([matMul, addBias, afterBias], .splitResidual(bias: biased.bias, gamma: nil, residual: residual))
    }
    return nil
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

  private static func gelu(_ x: MLXArray, approximate: Bool) -> MLXArray {
    if approximate {
      let c = Float((2 / Double.pi).squareRoot())
      return 0.5 * x * (1 + tanh(c * (x + 0.044715 * x * x * x)))
    }
    return 0.5 * x * (1 + erf(x * Float(1 / 2.0.squareRoot())))
  }

  /// The full-sequence projection or MLP may have a split-K weight. Restore its
  /// original matrix before preparing a contiguous [N, K] weight for one row.
  private struct Dense {
    let w, b: MLXArray
    func callAsFunction(_ x: MLXArray) -> MLXArray { GraphExecutor.addMM2D(b, x, w.T) }
  }

  private func dense(_ mat: NodeSpec, _ next: [String: NodeSpec]) -> (add: NodeSpec, layer: Dense)? {
    guard mat.op == "MatMul", let pair = biasedMatMuls[mat.name], let add = next[mat.outputs[0]],
          let bias = weights[pair.bias], bias.size > 0, let w = weights[mat.inputs[1]], w.dtype == .float16 || w.dtype == .float32
    else { return nil }
    let wt = transposed.contains(mat.inputs[1]) ? w : contiguous(w.reshaped([-1, bias.size]).T)
    return (add, Dense(w: wt, b: bias))
  }

  private struct Norm {
    let weight: MLXArray
    let bias: MLXArray?
    let eps: Float
    func callAsFunction(_ x: MLXArray) -> MLXArray {
      MLXFast.layerNorm(x, weight: weight.asType(x.dtype), bias: bias?.asType(x.dtype), eps: eps)
    }
  }

  private func norm(_ node: NodeSpec, width: Int, rank: Int) -> Norm? {
    guard node.op == "LayerNormalization", node.outputs.count == 1, (2...3).contains(node.inputs.count),
          [-1, rank - 1].contains(node.int("axis") ?? -1), let weight = weights[node.inputs[1]], weight.shape == [width]
    else { return nil }
    var bias: MLXArray?
    if node.inputs.count == 3 && !node.inputs[2].isEmpty {
      guard let b = weights[node.inputs[2]], b.shape == [width] else { return nil }
      bias = b
    }
    return Norm(weight: weight, bias: bias, eps: node.float("epsilon") ?? 1e-5)
  }

  private struct SingleQuery {
    let length, heads, dim, index: Int
    let ln1, ln2: Norm
    let qNorm, kNorm: Norm?
    let q, kv, proj, fc1, fc2: Dense
    let scale: Float
    let mask: MLXArray?
    let approximate: Bool

    func callAsFunction(_ x: MLXArray) -> MLXArray? {
      let d = heads * dim
      guard x.shape == [1, length, d], x.dtype == q.w.dtype else { return nil }
      let full = ln1(x), row = index..<(index + 1)
      let query = q(full[0..., row, 0...]).reshaped([1, heads, 1, dim])
      let parts = kv(full).split(parts: 2, axis: -1).map {
        $0.reshaped([1, length, heads, dim]).transposed(0, 2, 1, 3)
      }
      let attended = MLXFast.scaledDotProductAttention(
        queries: qNorm?(query) ?? query, keys: kNorm?(parts[0]) ?? parts[0], values: parts[1],
        scale: scale, mask: mask.map { .array($0) } ?? .none)
      let residual = x[0..., row, 0...] + proj(attended.reshaped([1, 1, d]))
      let hidden = GraphExecutor.gelu(fc1(ln2(residual)), approximate: approximate)
      return (residual + fc2(hidden)).squeezed(axis: 1)
    }
  }

  /// Follow the sole consumers through the attention and MLP. The first residual
  /// alone forks, and both uses must rejoin before the scalar Gather.
  private func matchSingleQuery(_ ln: NodeSpec, _ next: [String: NodeSpec], _ users: [String: [NodeSpec]])
    -> ([NodeSpec], SingleQuery)? {
    func after(_ n: NodeSpec, _ op: String) -> NodeSpec? {
      guard let node = next[n.outputs[0]], node.op == op, node.inputs.first == n.outputs[0] else { return nil }
      return node
    }
    func residual(_ n: NodeSpec, _ skip: String) -> NodeSpec? {
      guard let add = next[n.outputs[0]], add.op == "Add", add.inputs.contains(skip) else { return nil }
      return add
    }
    guard let mat = after(ln, "MatMul"), let (bias, qkv) = dense(mat, next),
          let reshape = after(bias, "Reshape"), let (split, s) = matchQKV(reshape, next), s[0] == 1,
          qkv.w.dim(1) % s[3] == 0, qkv.w.dim(1) / s[3] == s[4], qkv.w.dim(0) == 3 * qkv.w.dim(1),
          let ln1 = norm(ln, width: qkv.w.dim(1), rank: 3) else { return nil }
    let length = s[1], d = qkv.w.dim(1)
    let qNode = after(split[3], "LayerNormalization"), kNode = after(split[4], "LayerNormalization")
    let qNorm = qNode.flatMap { norm($0, width: s[4], rank: 4) }
    let kNorm = kNode.flatMap { norm($0, width: s[4], rank: 4) }
    guard qNode == nil || qNorm != nil, kNode == nil || kNorm != nil,
          let av = next[split[5].outputs[0]], let att = attention[av.name],
          att.queries == (qNode ?? split[3]).outputs[0], att.keys == (kNode ?? split[4]).outputs[0],
          att.values == split[5].outputs[0],
          let transpose = after(av, "Transpose"), transpose.ints("perm") == [0, 2, 1, 3],
          let merge = after(transpose, "Reshape"), merge.inputs.count == 2, constInts[merge.inputs[1]] == [1, length, d],
          let out = after(merge, "MatMul"), let (outBias, proj) = dense(out, next), proj.w.shape == [d, d],
          let mid = residual(outBias, ln.inputs[0]), let uses = users[mid.outputs[0]], uses.count == 2,
          let mlp = uses.first(where: { $0.op == "LayerNormalization" }), mlp.inputs.first == mid.outputs[0],
          let ln2 = norm(mlp, width: d, rank: 3),
          let up = after(mlp, "MatMul"), let (upBias, fc1) = dense(up, next), fc1.w.dim(1) == d,
          let gelu = after(upBias, "Gelu"), let down = after(gelu, "MatMul"), let (downBias, fc2) = dense(down, next),
          fc2.w.shape == [d, fc1.w.dim(0)], [proj, fc1, fc2].allSatisfy({ $0.w.dtype == qkv.w.dtype }),
          let end = residual(downBias, mid.outputs[0]), let pick = after(end, "Gather"),
          pick.inputs.count == 2, pick.int("axis") == 1, weights[pick.inputs[1]]?.ndim == 0,
          let raw = constInts[pick.inputs[1]]?.first,
          (-length..<length).contains(raw) else { return nil }
    var nodes = [ln, mat, bias] + split + [qNode, kNode].compactMap { $0 }
    nodes += att.nodes + [transpose, merge, out, outBias, mid, mlp, up, upBias, gelu, down, downBias, end, pick]
    // In particular none of Q, K, the scores or probabilities can be an output or used elsewhere.
    for node in nodes where node.name != mid.name && node.name != pick.name {
      guard node.outputs.allSatisfy({ next[$0] != nil }) else { return nil }
    }
    let index = raw < 0 ? raw + length : raw
    var mask: MLXArray?
    if let name = att.mask {
      guard let m = weights[name], m.dtype == .bool, (2...4).contains(m.ndim),
            m.shape.suffix(2) == [length, length], m.shape.dropLast(2).allSatisfy({ $0 == 1 }) else { return nil }
      let row = m.reshaped([length, length])[index..<(index + 1), 0...]
      if !row.all().item(Bool.self) {
        guard !att.requiresVisibleRow, row.any().item(Bool.self) else { return nil }
        mask = row
      }
    }
    let q = Dense(w: qkv.w[..<d], b: qkv.b[..<d])
    let kv = Dense(w: qkv.w[d...], b: qkv.b[d...])
    return (nodes, SingleQuery(length: length, heads: s[3], dim: s[4], index: index, ln1: ln1, ln2: ln2,
                               qNorm: qNorm, kNorm: kNorm, q: q, kv: kv, proj: proj, fc1: fc1, fc2: fc2,
                               scale: att.scale, mask: mask, approximate: gelu.string("approximate") == "tanh"))
  }

  private struct ConditionProjection {
    let feature: Dense
    let condition: MLXArray
    let output: String
  }

  /// Both temporal policies consume the same Concat in Impala. Replace all
  /// projections together so neither the expanded nor joined tensor is needed.
  private func matchCondition(_ expand: NodeSpec, _ next: [String: NodeSpec], _ users: [String: [NodeSpec]],
                              _ widths: [String: Int]) -> ([NodeSpec], [ConditionProjection])? {
    guard expand.inputs.count == 2, let shape = constInts[expand.inputs[1]], shape.count == 4, shape[2] > 1,
          let cat = next[expand.outputs[0]], cat.op == "Concat", [-1, 3].contains(cat.int("axis") ?? 0),
          cat.inputs.count == 2, cat.inputs[1] == expand.outputs[0] else { return nil }
    var nodes = [expand, cat]
    if let reshape = next[cat.outputs[0]], reshape.op == "Reshape", reshape.inputs.first == cat.outputs[0] {
      guard reshape.inputs.count == 2, constInts[reshape.inputs[1]]?.count == 3 else { return nil }
      nodes.append(reshape)
    }
    let joined = nodes.last!.outputs[0]
    guard let mats = users[joined], !mats.isEmpty else { return nil }
    var projections: [ConditionProjection] = []
    for mat in mats {
      guard mat.inputs.first == joined, let (add, layer) = dense(mat, next) else { return nil }
      // Without NAX shape propagation, try Impala's residual width and check it at emission.
      let width = widths[cat.inputs[0]] ?? layer.w.dim(0)
      guard width > 0, width < layer.w.dim(1) else { return nil }
      let feature = Dense(w: contiguous(layer.w[0..., ..<width]), b: layer.b)
      projections.append(ConditionProjection(feature: feature, condition: contiguous(layer.w[0..., width...]),
                                             output: add.outputs[0]))
      nodes += [mat, add]
    }
    return (nodes, projections)
  }

  private func emitCondition(_ nodes: [NodeSpec], _ projections: [ConditionProjection],
                             _ env: inout [String: MLXArray]) -> Bool {
    guard let x = env[nodes[1].inputs[0]], let c = env[nodes[0].inputs[0]], x.ndim == 4, c.ndim == 4,
          x.dim(0) == 1, c.shape == [1, x.dim(1), 1, c.dim(3)], x.dtype == c.dtype,
          let shape = constInts[nodes[0].inputs[1]], shape[2] == x.dim(2),
          [0, 1, 3].allSatisfy({ shape[$0] == 1 || shape[$0] == c.dim($0) }),
          projections.allSatisfy({ $0.feature.w.dtype == x.dtype && $0.feature.w.dim(1) == x.dim(3)
                                    && $0.condition.dim(1) == c.dim(3) }) else { return false }
    let flattened = nodes[2].op == "Reshape", rows = x.dim(1) * x.dim(2)
    if flattened && constInts[nodes[2].inputs[1]] != [1, rows, x.dim(3) + c.dim(3)] { return false }
    let condition = c.reshaped([x.dim(1), c.dim(3)])
    for p in projections {
      let offset = matmul(condition, p.condition.T).reshaped([1, x.dim(1), 1, p.condition.dim(0)])
      let y = p.feature(x) + offset
      env[p.output] = flattened ? y.reshaped([1, rows, y.dim(3)]) : y
    }
    return true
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
            let a = env[first.inputs[0]], let bias = env[biasName], a.dtype == .float16 else { return false }
      if let gamma {
        guard let residual = nhwc[residualName], a.ndim == 4, a.dim(0) == 1, residual.dtype == .float16,
              residual.shape == Array(a.shape.dropLast()) + [packed.dim(2)] else { return false }
        let y = Self.splitResidual(Self.splitParts(a, packed, splits: splits), bias: bias, gamma: gamma, residual: residual)
        nhwc[last.outputs[0]] = y
        env[last.outputs[0]] = y.transposed(0, 3, 1, 2)
      } else {
        guard let residual = env[residualName], a.ndim >= 2, residual.dtype == .float16,
              residual.shape == Array(a.shape.dropLast()) + [packed.dim(2)] else { return false }
        let y = Self.splitBiasResidual(Self.splitParts(a, packed, splits: splits), bias: bias, residual: residual)
        env[last.outputs[0]] = y
      }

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
    case .singleQuery(let block):
      guard let x = env[first.inputs[0]], let y = block(x) else { return false }
      env[last.outputs[0]] = y
    case .factorCond(let projections):
      guard emitCondition(f.nodes, projections, &env) else { return false }
      fusedCounts[.factorCond, default: 0] += projections.count
      return true
    }
    fusedCounts[f.kind, default: 0] += 1
    return true
  }

  private struct Attention {
    let queries, keys, values: String
    let mask: String?
    /// A finite Where fill is equivalent to unmasked SDPA only on a fully visible row.
    let requiresVisibleRow: Bool
    let scale: Float
    let nodes: [NodeSpec]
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
      var mask: String?, masking: [NodeSpec] = [], requiresVisibleRow = false
      if score.op == "Where" {
        guard let not = producer[score.inputs[0]], not.op == "Not", let fill = weights[score.inputs[1]], fill.size == 1,
              let scaled = producer[score.inputs[2]] else { continue }
        requiresVisibleRow = fill.item(Float.self) != -.infinity
        mask = not.inputs[0]
        masking = [score]
        score = scaled
      }
      guard score.op == "Mul", let scale = weights[score.inputs[1]], scale.size == 1,
            let qk = producer[score.inputs[0]], qk.op == "MatMul",
            let kT = producer[qk.inputs[1]], kT.op == "Transpose", kT.ints("perm") == [0, 1, 3, 2] else { continue }
      found[n.name] = Attention(queries: qk.inputs[0], keys: kT.inputs[0], values: n.inputs[1], mask: mask,
                                requiresVisibleRow: requiresVisibleRow, scale: scale.item(Float.self),
                                nodes: [kT, qk, score] + masking + [soft, n])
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
      if let a = attention[n.name], !a.requiresVisibleRow, let q = env[a.queries], let k = env[a.keys], let v = env[a.values] {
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
      return [Self.gelu(try input(0), approximate: n.string("approximate") == "tanh")]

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

  /// Whether the host GPU supports Apple GPU Family 10 (NAX matrix units) and Metal 4 at runtime
  /// (macOS 26.2+), without hardcoding chip or architecture strings.
  /// Set `BAMYANGGANG_NO_NAX=1` to force the portable M1-M4 non-NAX path for compatibility testing.
  static let hasNAX: Bool = {
    if ProcessInfo.processInfo.environment["BAMYANGGANG_NO_NAX"] == "1" { return false }
    guard #available(macOS 26.2, *),
          let device = MTLCreateSystemDefaultDevice(),
          let apple10 = MTLGPUFamily(rawValue: 1010),
          let metal4 = MTLGPUFamily(rawValue: 5002) else { return false }
    return device.supportsFamily(apple10) && device.supportsFamily(metal4)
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
      outputShapes: [[1, h, w, c]], outputDTypes: [.float16], stream: .gpu)[0]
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
    precondition(c >= 8 && c % 4 == 0 && gamma.dtype == .float32)
    return splitResidualKernel(
      [parts, bias, gamma, residual],
      template: [("S", s), ("M", m), ("C", c)],
      grid: (c / 4, m, 1), threadGroup: (min(c / 4, 256), 1, 1),
      outputShapes: [residual.shape], outputDTypes: [.float16], stream: .gpu)[0]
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

  /// `residual + parts.sum(axis: 0) + bias`, fp16 in and out with fp32 accumulation (for 3D policy split-K blocks).
  static func splitBiasResidual(_ parts: MLXArray, bias: MLXArray, residual: MLXArray) -> MLXArray {
    let s = parts.dim(0), m = parts.dim(1), c = parts.dim(2)
    precondition(c >= 8 && c % 4 == 0)
    return splitBiasResidualKernel(
      [parts, bias, residual],
      template: [("S", s), ("M", m), ("C", c)],
      grid: (c / 4, m, 1), threadGroup: (min(c / 4, 256), 1, 1),
      outputShapes: [residual.shape], outputDTypes: [.float16], stream: .gpu)[0]
  }

  static let splitBiasResidualSource = """
      const int col = thread_position_in_grid.x * 4;
      const int at = thread_position_in_grid.y * C + col;
      float4 v = float4(*(const device half4*)(bias + col)) + float4(*(const device half4*)(residual + at));
      for (int s = 0; s < S; s++) v += float4(*(const device half4*)(parts + s * M * C + at));
      *(device half4*)(y + at) = half4(v);
    """

  private static let splitBiasResidualKernel = MLXFast.metalKernel(
    name: "split_sum_bias_residual_fp16", inputNames: ["parts", "bias", "residual"], outputNames: ["y"],
    source: splitBiasResidualSource)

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
    guard hasNAX, b.ndim == 2, a.ndim >= 2, a.dim(-1) == b.dim(0),
          b.dtype == .float16 || b.dtype == .bfloat16 else {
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
