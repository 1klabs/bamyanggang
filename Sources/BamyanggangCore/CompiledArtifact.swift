import Foundation
import MLX

/// A big model sunnypilot publishes only compiled: the plain tinygrad artifact ("SPTGPLN1") in sunnypilot_models_v1.
/// It has no names or layouts, only the weights as GPU buffers and the kernels that read them, and one step's inputs
/// and outputs from when it was compiled.
public struct CompiledArtifact {
  public struct Failure: LocalizedError {
    public let errorDescription: String?
    init(_ message: String) { errorDescription = "Can't take the model out of this file: \(message)" }
  }

  struct Kernel {
    /// program and launch size: the same in two artifacts of one architecture
    let key: String
    /// (input position, weight buffer) for every weight it reads
    let reads: [(position: Int, span: Range<Int>)]
    var signature: [Int] { reads.map(\.span.count) }
  }

  struct Stored {
    let span: Range<Int>, dtype: String, shape: [Int]
  }

  let file: Data
  /// where the buffers' offsets start
  let blob: Int
  let kernels: [Kernel]
  /// distinct weight buffers, by size
  let spans: [Int: [Range<Int>]]
  /// the compile-time step: inputs by name, outputs in order
  let checkInputs: [(name: String, value: Stored)]
  let checkOutputs: [(name: String, value: Stored)]
  /// openpilot's model_checkpoint, if the artifact carries it
  public let checkpoint: String?

  public init(_ url: URL) throws {
    file = try Data(contentsOf: url, options: .alwaysMapped)
    guard file.count > 16, file.prefix(8) == Data("SPTGPLN1".utf8) else { throw Failure("not a compiled sunnypilot model") }
    let n = Int(file.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 8, as: UInt64.self).littleEndian })
    guard 16 + n <= file.count, let header = try JSONSerialization.jsonObject(with: file.subdata(in: 16..<16 + n)) as? [String: Any],
          let part = (header["parts"] as? [[String: Any]])?.first, let inner = part["header"] as? [String: Any],
          let blobRange = part["blob"] as? [Int], let extras = header["extras"] as? [Int],
          let buffers = inner["buffers"] as? [[String: Any]], let calls = inner["calls"] as? [[String: Any]],
          let check = inner["check"] as? [String: Any] else { throw Failure("unknown layout") }
    let start = 16 + n + (256 - (16 + n) % 256) % 256
    blob = start + blobRange[0]
    guard start + blobRange[1] <= file.count else { throw Failure("cut short") }

    var initialized: [Int: Range<Int>] = [:]
    for (i, b) in buffers.enumerated() {
      if let r = b["init"] as? [Int], r.count == 2, r[0] <= r[1] { initialized[i] = r[0]..<r[1] }
    }
    kernels = try calls.map { call in
      guard let args = call["args"] as? [[String: Any]], let ins = call["ins"] as? [Int] else { throw Failure("a kernel without arguments") }
      let reads = ins.enumerated().compactMap { position, i -> (Int, Range<Int>)? in
        guard i < args.count, let b = args[i]["buffer"] as? Int, let span = initialized[b] else { return nil }
        return (position, span)
      }
      let key = "\(call["name"] ?? "") \(call["global_size"] ?? "") \(call["local_size"] ?? "")"
      return Kernel(key: key, reads: reads)
    }
    var bySize: [Int: [Range<Int>]] = [:]
    for span in Set(initialized.values).sorted(by: { $0.lowerBound < $1.lowerBound }) { bySize[span.count, default: []].append(span) }
    spans = bySize

    func stored(_ any: Any?) throws -> Stored {
      guard let s = any as? [String: Any], let d = s["data"] as? [Int], let dtype = s["dtype"] as? String, let shape = s["shape"] as? [Int]
      else { throw Failure("unknown check") }
      return Stored(span: d[0]..<d[1], dtype: dtype, shape: shape)
    }
    guard let inputs = check["inputs"] as? [[Any]], let outputs = check["outputs"] as? [Any],
          let container = check["output_container"] as? String else { throw Failure("no check") }
    var ins: [(String, Stored)] = [], outNames: [String] = []
    for entry in inputs {
      guard let path = entry.first as? [String], let name = path.last else { throw Failure("unknown check") }
      if path.first == container { outNames.append(name) } else { ins.append((name, try stored(entry.count > 1 ? entry[1] : nil))) }
    }
    guard outNames.count == outputs.count else { throw Failure("unknown check") }
    checkInputs = ins
    checkOutputs = try zip(outNames, outputs).map { ($0, try stored($1)) }
    checkpoint = Self.checkpoint(in: file.subdata(in: min(start + extras[0], file.count)..<min(start + extras[1], file.count)))
  }

  func bytes(_ span: Range<Int>) -> Data { file.subdata(in: blob + span.lowerBound..<blob + span.upperBound) }

  /// whether the buffer holds exactly these bytes, without copying it
  func holds(_ span: Range<Int>, _ raw: Data) -> Bool {
    guard span.count == raw.count else { return false }
    return file.withUnsafeBytes { f in raw.withUnsafeBytes { r in memcmp(f.baseAddress! + blob + span.lowerBound, r.baseAddress!, raw.count) == 0 } }
  }

  /// model_checkpoint's value in the pickled metadata: the string right after the key.
  static func checkpoint(in pickle: Data) -> String? {
    let bytes = [UInt8](pickle), key = Array("model_checkpoint".utf8)
    guard let at = (0...max(0, bytes.count - key.count)).first(where: { bytes[$0..<$0 + key.count].elementsEqual(key) }) else { return nil }
    var i = at + key.count
    while i < min(bytes.count, at + key.count + 8) {
      switch bytes[i] {
      case 0x8c where i + 1 < bytes.count:  // SHORT_BINUNICODE
        let n = Int(bytes[i + 1])
        guard i + 2 + n <= bytes.count else { return nil }
        return String(decoding: bytes[i + 2..<i + 2 + n], as: UTF8.self)
      case 0x58 where i + 4 < bytes.count:  // BINUNICODE
        let n = Int(bytes[i + 1]) | Int(bytes[i + 2]) << 8 | Int(bytes[i + 3]) << 16 | Int(bytes[i + 4]) << 24
        guard i + 5 + n <= bytes.count else { return nil }
        return String(decoding: bytes[i + 5..<i + 5 + n], as: UTF8.self)
      default: i += 1
      }
    }
    return nil
  }
}

/// tools/pkl2weights.py --reference-artifact for the app. A compiled model whose architecture is that of a model comma
/// published as ONNX, with that model converted (`reference`) and compiled (`referenceArtifact`): each reference weight
/// is found byte for byte in the reference artifact, and the kernel that reads it there reads, at the same argument,
/// the new model's weight. Exact, whatever the values; it stops rather than guess.
public enum ArtifactConverter {
  public typealias Failure = CompiledArtifact.Failure

  /// Writes graph.json and weights.safetensors into `directory`, which must exist. `bypass` takes parts out of the
  /// reference's graph first (tools/graph_edit.py): everything that used tensor `old` uses `new`.
  public static func convert(_ artifact: URL, reference: URL, referenceArtifact: URL, bypass: [String: String] = [:],
                             to directory: URL, name: String) throws {
    var spec = try GraphSpec.load(from: reference)
    try edit(&spec, bypass: bypass)
    let used = Set(spec.nodes.flatMap(\.inputs))
    let weights = try Safetensors(reference.appending(path: "weights.safetensors"))
    let target = try CompiledArtifact(artifact), source = try CompiledArtifact(referenceArtifact)
    let pairs = align(source.kernels, target.kernels)

    var readers: [Range<Int>: [(kernel: Int, position: Int)]] = [:]
    for (k, kernel) in source.kernels.enumerated() {
      for read in kernel.reads { readers[read.span, default: []].append((k, read.position)) }
    }
    var out: [(name: String, dtype: String, shape: [Int], data: Data)] = [], problems: [String] = []
    for t in weights.tensors where used.contains(t.name) {
      let raw = weights.bytes(t)
      var places = Set<Range<Int>>()
      for span in source.spans[raw.count] ?? [] where source.holds(span, raw) {
        for (k, position) in readers[span] ?? [] {
          guard let j = pairs[k], let read = target.kernels[j].reads.first(where: { $0.position == position }),
                read.span.count == span.count else { continue }
          places.insert(read.span)
        }
      }
      let contents = Set(places.map { target.bytes($0) })
      if contents.count == 1, let data = contents.first {
        out.append((t.name, t.dtype, t.shape, data))
      } else if !t.isTrained(raw) {
        out.append((t.name, t.dtype, t.shape, raw))  // a constant of the architecture
      } else {
        problems.append(places.isEmpty ? "\(t.name): read by no kernel of this model" : "\(t.name): \(contents.count) different buffers")
      }
    }
    guard problems.isEmpty else { throw Failure("not the architecture of the model it is made from (\(problems.prefix(3).joined(separator: "; ")))") }
    spec.metadata.modelName = name
    if let checkpoint = target.checkpoint { spec.metadata.modelCheckpoint = checkpoint }
    try JSONEncoder().encode(spec).write(to: directory.appending(path: "graph.json"))
    try Safetensors.write(out, to: directory.appending(path: "weights.safetensors"))
  }

  /// Runs one step of the converted model in `directory` on the artifact's compile-time inputs. Returns the output
  /// slices that don't follow the artifact's outputs (correlation under `minimum`); empty if all do.
  public static func check(_ directory: URL, against artifact: URL, minimum: Double = 0.99) throws -> [String] {
    let target = try CompiledArtifact(artifact)
    let model = try DrivingModel(directory: directory, compile: false)
    func array(_ s: CompiledArtifact.Stored) -> MLXArray {
      let numpy = ["|u1": "uint8", "<f4": "float32", "<f2": "float16", "<i8": "int64", "<i4": "int32"][s.dtype] ?? "float32"
      return MLXArray(target.bytes(s.span), s.shape, dtype: DrivingModel.dtype(numpy))
    }
    let given = Dictionary(target.checkInputs.map { ($0.name, $0.value) }, uniquingKeysWith: { a, _ in a })
    guard model.inputs.allSatisfy({ given[$0.name] != nil }), model.states.allSatisfy({ given[$0.name] != nil }),
          let want = target.checkOutputs.first(where: { $0.name == "outputs" })?.value else { throw Failure("its check doesn't fit the model") }
    let (outputs, _) = model.step(Dictionary(uniqueKeysWithValues: model.inputs.map { ($0.name, array(given[$0.name]!)) }),
                                  state: model.states.map { array(given[$0.name]!) })
    let got = outputs.asType(.float32).asArray(Float.self), expected = array(want).asType(.float32).reshaped([-1]).asArray(Float.self)
    return try mismatchedSlices(got, expected: expected, slices: model.metadata.outputSlices, minimum: minimum)
  }

  static func mismatchedSlices(_ got: [Float], expected: [Float], slices: [String: [Int?]], minimum: Double) throws -> [String] {
    guard !got.isEmpty, got.count == expected.count else { throw Failure("its outputs have another size") }
    // Check the full vector, including hidden state and any values outside the slices.
    // A NaN correlation would otherwise pass a comparison with the minimum.
    guard got.allSatisfy(\.isFinite), expected.allSatisfy(\.isFinite), minimum.isFinite else {
      throw Failure("the output check contains a non-finite value")
    }
    var off: [String] = []
    for (name, bounds) in slices.sorted(by: { $0.key < $1.key }) {
      guard bounds.count >= 2, let lo = bounds[0], let hi = bounds[1], 0 <= lo, lo < hi, hi <= got.count, hi - lo > 1 else { continue }
      let score = correlation(got[lo..<hi], expected[lo..<hi])
      if !score.isFinite || score < minimum { off.append(name) }
    }
    return off
  }

  static func correlation(_ a: ArraySlice<Float>, _ b: ArraySlice<Float>) -> Double {
    let n = Double(a.count)
    let ma = a.reduce(0.0) { $0 + Double($1) } / n, mb = b.reduce(0.0) { $0 + Double($1) } / n
    var cov = 0.0, va = 0.0, vb = 0.0
    for (x, y) in zip(a, b) {
      let dx = Double(x) - ma, dy = Double(y) - mb
      cov += dx * dy; va += dx * dx; vb += dy * dy
    }
    if va == 0 || vb == 0 { return va == vb && a.elementsEqual(b) ? 1 : 0 }
    return cov / (va * vb).squareRoot()
  }

  /// Everything that used `old` uses `new`, then nodes the outputs don't need go.
  static func edit(_ spec: inout GraphSpec, bypass: [String: String]) throws {
    guard !bypass.isEmpty else { return }
    let produced = Set(spec.nodes.flatMap(\.outputs) + spec.inputs.map(\.name))
    for (old, new) in bypass where !produced.contains(old) || !produced.contains(new) { throw Failure("no tensor \(old) or \(new)") }
    for i in spec.nodes.indices { spec.nodes[i].inputs = spec.nodes[i].inputs.map { bypass[$0] ?? $0 } }
    var producer: [String: Int] = [:]
    for (i, n) in spec.nodes.enumerated() { for o in n.outputs { producer[o] = i } }
    var need = Set<Int>(), stack = spec.outputs.map(\.name)
    while let t = stack.popLast() {
      if let i = producer[t], need.insert(i).inserted { stack += spec.nodes[i].inputs }
    }
    spec.nodes = spec.nodes.enumerated().filter { need.contains($0.offset) }.map(\.element)
  }

  /// reference kernel -> target kernel: the longest run of the same programs in order, then, between those, kernels
  /// that read weights of the same sizes (a kernel shaped differently, for all tokens instead of the last).
  static func align(_ a: [CompiledArtifact.Kernel], _ b: [CompiledArtifact.Kernel]) -> [Int: Int] {
    let n = a.count, m = b.count
    var lcs = [[Int32]](repeating: [Int32](repeating: 0, count: m + 1), count: n + 1)
    for i in stride(from: n - 1, through: 0, by: -1) {
      for j in stride(from: m - 1, through: 0, by: -1) {
        lcs[i][j] = a[i].key == b[j].key ? lcs[i + 1][j + 1] + 1 : max(lcs[i + 1][j], lcs[i][j + 1])
      }
    }
    var pairs: [Int: Int] = [:], i = 0, j = 0, gapA = 0, gapB = 0
    func fillGap(_ i2: Int, _ j2: Int) {
      var rest = (gapB..<j2).filter { !b[$0].reads.isEmpty }
      for k in gapA..<i2 where !a[k].reads.isEmpty {
        if let first = rest.first, a[k].signature == b[first].signature { pairs[k] = first; rest.removeFirst() }
      }
    }
    while i < n && j < m {
      if a[i].key == b[j].key {
        fillGap(i, j)
        pairs[i] = j
        i += 1; j += 1
        gapA = i; gapB = j
      } else if lcs[i + 1][j] >= lcs[i][j + 1] { i += 1 } else { j += 1 }
    }
    fillGap(n, m)
    return pairs
  }
}

/// Just enough of safetensors to read a converted model's weights as bytes and write new ones.
struct Safetensors {
  struct Tensor {
    let name: String, dtype: String, shape: [Int], range: Range<Int>

    /// a weight training sets, not a constant of the architecture (shapes, indices, masks)
    func isTrained(_ raw: Data) -> Bool {
      guard ["F16", "F32", "BF16"].contains(dtype), shape.reduce(1, *) >= 2 else { return false }
      let size = dtype == "F32" ? 4 : 2
      return Set(stride(from: 0, to: min(raw.count, 64 * size), by: size).map { raw.subdata(in: $0..<$0 + size) }).count > 1
    }
  }

  let file: Data
  let tensors: [Tensor]

  init(_ url: URL) throws {
    file = try Data(contentsOf: url, options: .alwaysMapped)
    guard file.count >= 8 else { throw CompiledArtifact.Failure("weights.safetensors is cut short") }
    let n = Int(file.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self).littleEndian })
    guard 8 + n <= file.count, let header = try JSONSerialization.jsonObject(with: file.subdata(in: 8..<8 + n)) as? [String: Any]
    else { throw CompiledArtifact.Failure("weights.safetensors has no header") }
    tensors = header.compactMap { name, value -> Tensor? in
      guard let v = value as? [String: Any], let dtype = v["dtype"] as? String, let shape = v["shape"] as? [Int],
            let offsets = v["data_offsets"] as? [Int] else { return nil }
      return Tensor(name: name, dtype: dtype, shape: shape, range: 8 + n + offsets[0]..<8 + n + offsets[1])
    }.sorted { $0.range.lowerBound < $1.range.lowerBound }
  }

  func bytes(_ t: Tensor) -> Data { file.subdata(in: t.range) }

  static func write(_ tensors: [(name: String, dtype: String, shape: [Int], data: Data)], to url: URL) throws {
    var header: [String: Any] = [:], offset = 0
    for t in tensors {
      header[t.name] = ["dtype": t.dtype, "shape": t.shape, "data_offsets": [offset, offset + t.data.count]]
      offset += t.data.count
    }
    var json = try JSONSerialization.data(withJSONObject: header)
    json.append(Data(repeating: 0x20, count: (8 - json.count % 8) % 8))
    guard FileManager.default.createFile(atPath: url.path, contents: nil) else { throw CocoaError(.fileWriteUnknown) }
    let out = try FileHandle(forWritingTo: url)
    defer { try? out.close() }
    try out.write(contentsOf: withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json)
    for t in tensors { try out.write(contentsOf: t.data) }
  }
}
