import Foundation

/// tools/onnx2mlx.py for the app, which has no Python: comma's driving ONNX -> graph.json + weights.safetensors.
/// Reads just the parts of the protobuf those need, and only raw tensor data, which is what openpilot exports.
public enum ONNXConverter {
  public struct Failure: LocalizedError {
    public let errorDescription: String?
    init(_ message: String) { errorDescription = "Not a driving model this can convert: \(message)" }
  }

  /// Inputs openpilot always gives the same value (modeld.py) and the device doesn't send. They become weights.
  static let constants: [String: Float] = ["behavior_cond": 1]

  /// Writes the converted model into `directory`, which must exist. The weights are copied from the mapped file.
  public static func convert(_ onnx: URL, to directory: URL, name: String) throws {
    let file = try Data(contentsOf: onnx, options: .alwaysMapped)
    var graph: Message?
    var props: [String: String] = [:]
    try Message(file).forEach { field, value in
      switch field {
      case 7: graph = try value.message()
      case 14:
        let entry = try value.message()
        props[try entry.string(1)] = try entry.string(2)
      default: break
      }
    }
    guard let graph else { throw Failure("no graph") }
    // python's base64 breaks its lines
    guard let slices = props["output_slices"].flatMap({ Data(base64Encoded: $0, options: .ignoreUnknownCharacters) }) else { throw Failure("no output_slices") }

    var nodes: [NodeSpec] = [], tensors: [Tensor] = [], inputs: [TensorSpec] = [], outputs: [TensorSpec] = []
    try graph.forEach { field, value in
      switch field {
      case 1: nodes.append(try node(value.message(), index: nodes.count))
      case 5: tensors.append(try Tensor(value.message()))
      case 11: inputs.append(try valueInfo(value.message()))
      case 12: outputs.append(try valueInfo(value.message()))
      default: break
      }
    }
    if let bad = nodes.first(where: { !GraphExecutor.supportedOps.contains($0.op) }) { throw GraphError.unsupportedOp(bad.op) }
    for input in inputs { if let value = constants[input.name] { tensors.append(try Tensor(input, filledWith: value)) } }
    let weights = Set(tensors.map(\.name))
    let spec = GraphSpec(
      format: "bamyanggang-graph/1", inputs: inputs.filter { !weights.contains($0.name) }, outputs: outputs, nodes: nodes,
      metadata: GraphMetadata(modelCheckpoint: props["model_checkpoint"] ?? "", modelName: name,
                              outputSlices: try SlicePickle.read(slices)))
    try JSONEncoder().encode(spec).write(to: directory.appending(path: "graph.json"))
    try write(tensors, to: directory.appending(path: "weights.safetensors"))
  }

  private static func write(_ tensors: [Tensor], to url: URL) throws {
    var header: [String: Any] = [:], offset = 0
    for t in tensors {
      header[t.name] = ["dtype": t.type.safetensors, "shape": t.shape, "data_offsets": [offset, offset + t.data.count]]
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

  // MARK: - ONNX messages (field numbers from onnx.proto)

  private struct Tensor {
    let name: String, shape: [Int], type: ElementType, data: Data

    init(_ m: Message) throws {
      var name = "", shape: [Int] = [], type = 0, raw: Data?
      try m.forEach { field, value in
        switch field {
        case 1: shape += try value.ints()
        case 2: type = try value.int()
        case 8: name = try value.string()
        case 9: raw = try value.bytes()
        default: break
        }
      }
      let element = try ElementType(type)
      guard let raw, shape.allSatisfy({ $0 >= 0 }), raw.count == shape.reduce(element.size, *) else {
        throw Failure("tensor \(name) has no raw data of its size")
      }
      (self.name, self.shape, self.type, data) = (name, shape, element, raw)
    }

    init(_ input: TensorSpec, filledWith value: Float) throws {
      guard input.dtype == "float32" else { throw Failure("input \(input.name) is \(input.dtype)") }
      let one = withUnsafeBytes(of: value.bitPattern.littleEndian) { Data($0) }
      (name, shape, type, data) = (input.name, input.shape, try ElementType(1), Data((0..<input.shape.reduce(1, *)).map { _ in one }.joined()))
    }
  }

  private struct ElementType {
    let numpy: String, safetensors: String, size: Int

    init(_ onnx: Int) throws {
      switch onnx {
      case 1: (numpy, safetensors, size) = ("float32", "F32", 4)
      case 2: (numpy, safetensors, size) = ("uint8", "U8", 1)
      case 6: (numpy, safetensors, size) = ("int32", "I32", 4)
      case 7: (numpy, safetensors, size) = ("int64", "I64", 8)
      case 9: (numpy, safetensors, size) = ("bool", "BOOL", 1)
      case 10: (numpy, safetensors, size) = ("float16", "F16", 2)
      default: throw Failure("tensor type \(onnx)")
      }
    }
  }

  private static func node(_ m: Message, index: Int) throws -> NodeSpec {
    var n = NodeSpec(op: "", domain: "", name: "", inputs: [], outputs: [], attrs: [:])
    try m.forEach { field, value in
      switch field {
      case 1: n.inputs.append(try value.string())
      case 2: n.outputs.append(try value.string())
      case 3: n.name = try value.string()
      case 4: n.op = try value.string()
      case 5:
        let (name, attr) = try attribute(value.message())
        n.attrs[name] = attr
      case 7: n.domain = try value.string()
      default: break
      }
    }
    if n.name.isEmpty { n.name = "node_\(index)" }
    return n
  }

  private static func attribute(_ m: Message) throws -> (String, AttrValue) {
    var name = "", type = 0, f = Float(0), i = 0, s = "", ints: [Int] = []
    try m.forEach { field, value in
      switch field {
      case 1: name = try value.string()
      case 2: f = try value.float()
      case 3: i = try value.int()
      case 4: s = try value.string()
      case 8: ints += try value.ints()
      case 20: type = try value.int()
      default: break
      }
    }
    switch type {
    case 1: return (name, .float(Double(f)))
    case 2: return (name, .int(i))
    case 3: return (name, .string(s))
    case 7: return (name, .ints(ints))
    default: throw Failure("attribute \(name) of type \(type)")
    }
  }

  private static func valueInfo(_ m: Message) throws -> TensorSpec {
    var type = 0, shape: [Int] = []
    try m.first(2)?.message().first(1)?.message().forEach { field, value in
      switch field {
      case 1: type = try value.int()
      case 2: try value.message().forEach { field, dim in
        if field == 1 { shape.append(try dim.message().first(1)?.int() ?? 0) }
      }
      default: break
      }
    }
    return TensorSpec(name: try m.string(1), dtype: try ElementType(type).numpy, shape: shape)
  }
}

// MARK: - Protobuf wire format

private struct Message {
  enum Value {
    case varint(UInt64), fixed32(UInt32), fixed64, length(Data)

    func bytes() throws -> Data {
      guard case .length(let d) = self else { throw ONNXConverter.Failure("unexpected field type") }
      return d
    }
    func message() throws -> Message { Message(try bytes()) }
    func string() throws -> String { String(decoding: try bytes(), as: UTF8.self) }
    func int() throws -> Int {
      guard case .varint(let v) = self else { throw ONNXConverter.Failure("unexpected field type") }
      return Int(truncatingIfNeeded: v)
    }
    func float() throws -> Float {
      guard case .fixed32(let v) = self else { throw ONNXConverter.Failure("unexpected field type") }
      return Float(bitPattern: v)
    }
    /// a repeated integer field: one element, or all of them packed
    func ints() throws -> [Int] {
      guard case .length(let d) = self else { return [try int()] }
      var bytes = Bytes(d), out: [Int] = []
      while !bytes.isAtEnd { out.append(Int(truncatingIfNeeded: try bytes.varint())) }
      return out
    }
  }

  let data: Data
  init(_ data: Data) { self.data = data }

  func forEach(_ body: (Int, Value) throws -> Void) throws {
    var bytes = Bytes(data)
    while !bytes.isAtEnd {
      let key = try bytes.varint()
      let value: Value
      switch key & 7 {
      case 0: value = .varint(try bytes.varint())
      case 1: _ = try bytes.take(8); value = .fixed64
      case 2: value = .length(try bytes.take(try bytes.varint()))
      case 5: value = .fixed32(UInt32(try bytes.littleEndian(4)))
      default: throw ONNXConverter.Failure("not a protobuf")
      }
      try body(Int(truncatingIfNeeded: key >> 3), value)
    }
  }

  func first(_ field: Int) throws -> Value? {
    var found: Value?
    try forEach { if $0 == field, found == nil { found = $1 } }
    return found
  }
  func string(_ field: Int) throws -> String { try first(field)?.string() ?? "" }
}

/// A bounds-checked cursor: the file is a download.
private struct Bytes {
  private let data: Data
  private var at: Int
  init(_ data: Data) { self.data = data; at = data.startIndex }
  var isAtEnd: Bool { at >= data.endIndex }

  mutating func take(_ count: some BinaryInteger) throws -> Data {
    guard count >= 0, count <= data.endIndex - at else { throw ONNXConverter.Failure("it is cut short") }
    defer { at += Int(count) }
    return data[at..<(at + Int(count))]
  }
  mutating func byte() throws -> UInt8 { try take(1).first! }
  mutating func littleEndian(_ count: Int) throws -> UInt64 {
    try take(count).reversed().reduce(0) { $0 << 8 | UInt64($1) }
  }
  mutating func varint() throws -> UInt64 {
    var v: UInt64 = 0
    for shift in stride(from: UInt64(0), to: 64, by: 7) {
      let b = try byte()
      v |= UInt64(b & 0x7f) << shift
      if b < 0x80 { return v }
    }
    throw ONNXConverter.Failure("not a protobuf")
  }
}

// MARK: - output_slices

/// Reads openpilot's `output_slices`, a pickled dict of name -> slice(start, stop), without a pickle machine: it knows
/// the opcodes such a dict is made of and `builtins.slice`, and refuses anything else.
private enum SlicePickle {
  private indirect enum Item {
    case none, mark, dict, slice, int(Int), string(String), tuple([Item]), range([Int?])
    var int: Int? { if case .int(let v) = self { v } else { nil } }
  }

  static func read(_ data: Data) throws -> [String: [Int?]] {
    let bad = ONNXConverter.Failure("unexpected output_slices")
    var bytes = Bytes(data), stack: [Item] = [], memo: [Item] = [], out: [String: [Int?]] = [:]
    func pop() throws -> Item {
      guard let last = stack.popLast() else { throw bad }
      return last
    }
    while true {
      switch try bytes.byte() {
      case 0x80: _ = try bytes.byte()                                            // PROTO
      case 0x95: _ = try bytes.take(8)                                           // FRAME
      case UInt8(ascii: "}"): stack.append(.dict)
      case UInt8(ascii: "("): stack.append(.mark)
      case UInt8(ascii: "N"): stack.append(.none)
      case 0x94: memo.append(try stack.last ?? { throw bad }())                  // MEMOIZE
      case UInt8(ascii: "h"):                                                    // BINGET
        let i = Int(try bytes.byte())
        guard i < memo.count else { throw bad }
        stack.append(memo[i])
      case UInt8(ascii: "K"): stack.append(.int(Int(try bytes.byte())))
      case UInt8(ascii: "M"): stack.append(.int(Int(try bytes.littleEndian(2))))
      case UInt8(ascii: "J"): stack.append(.int(Int(Int32(truncatingIfNeeded: try bytes.littleEndian(4)))))
      case 0x8c: stack.append(.string(String(decoding: try bytes.take(try bytes.byte()), as: UTF8.self)))
      case 0x93:                                                                 // STACK_GLOBAL
        guard case .string("slice") = try pop(), case .string("builtins") = try pop() else { throw bad }
        stack.append(.slice)
      case 0x87:                                                                 // TUPLE3
        let c = try pop(), b = try pop(), a = try pop()
        stack.append(.tuple([a, b, c]))
      case UInt8(ascii: "R"):                                                    // REDUCE
        guard case .tuple(let args) = try pop(), case .slice = try pop() else { throw bad }
        stack.append(.range([args[0].int, args[1].int]))
      case UInt8(ascii: "u"):                                                    // SETITEMS
        while true {
          let value = try pop()
          if case .mark = value { break }
          guard case .range(let range) = value, case .string(let key) = try pop() else { throw bad }
          out[key] = range
        }
      case UInt8(ascii: "."): return out
      default: throw bad
      }
    }
  }
}
