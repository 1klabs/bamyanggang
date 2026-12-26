import Foundation

/// KServe v2 / Open Inference Protocol (REST) types, plus the two extensions we rely on:
/// - binary tensor data: JSON header followed by raw tensor bytes, split by
///   the `Inference-Header-Content-Length` HTTP header.
/// - sequence: `sequence_id` / `sequence_start` / `sequence_end` request parameters
///   (Triton's stateful-model extension), which maps to one driving session.
///
/// https://kserve.github.io/website/latest/modelserving/data_plane/v2_protocol/
public enum OpenInference {
  public static let headerLengthField = "Inference-Header-Content-Length"
  public static let extensions = ["binary_tensor_data", "sequence"]
}

public enum Datatype: String, Codable, Sendable {
  case bool = "BOOL"
  case uint8 = "UINT8"
  case int32 = "INT32"
  case int64 = "INT64"
  case fp16 = "FP16"
  case fp32 = "FP32"

  public init?(numpy: String) {
    switch numpy {
    case "bool": self = .bool
    case "uint8": self = .uint8
    case "int32": self = .int32
    case "int64": self = .int64
    case "float16": self = .fp16
    case "float32": self = .fp32
    default: return nil
    }
  }

  public var byteSize: Int {
    switch self {
    case .bool, .uint8: 1
    case .fp16: 2
    case .int32, .fp32: 4
    case .int64: 8
    }
  }
}

/// Parameter values are bool | number | string in the spec.
public enum Parameter: Codable, Equatable, Sendable {
  case bool(Bool)
  case int(Int)
  case double(Double)
  case string(String)

  public init(from decoder: Decoder) throws {
    let c = try decoder.singleValueContainer()
    if let v = try? c.decode(Bool.self) { self = .bool(v) }
    else if let v = try? c.decode(Int.self) { self = .int(v) }
    else if let v = try? c.decode(Double.self) { self = .double(v) }
    else { self = .string(try c.decode(String.self)) }
  }

  public func encode(to encoder: Encoder) throws {
    var c = encoder.singleValueContainer()
    switch self {
    case .bool(let v): try c.encode(v)
    case .int(let v): try c.encode(v)
    case .double(let v): try c.encode(v)
    case .string(let v): try c.encode(v)
    }
  }

  public var bool: Bool? { if case .bool(let v) = self { v } else { nil } }
  public var int: Int? {
    switch self {
    case .int(let v): v
    case .string(let v): Int(v)  // Triton allows string sequence ids
    default: nil
    }
  }
  public var string: String? {
    switch self {
    case .string(let v): v
    case .int(let v): String(v)
    default: nil
    }
  }
}

public typealias Parameters = [String: Parameter]

public struct TensorMetadata: Codable, Equatable, Sendable {
  public var name: String
  public var datatype: Datatype
  public var shape: [Int]

  public init(name: String, datatype: Datatype, shape: [Int]) {
    self.name = name
    self.datatype = datatype
    self.shape = shape
  }

  public var byteCount: Int { shape.reduce(1, *) * datatype.byteSize }
}

public struct ServerMetadataResponse: Codable, Sendable {
  public var name: String
  public var version: String
  public var extensions: [String]

  public init(name: String, version: String, extensions: [String]) {
    self.name = name
    self.version = version
    self.extensions = extensions
  }
}

public struct ModelMetadataResponse: Codable, Sendable {
  public var name: String
  public var versions: [String]
  public var platform: String
  public var inputs: [TensorMetadata]
  public var outputs: [TensorMetadata]
  /// Not in the base spec; carries openpilot's `output_slices` (JSON string) and the checkpoint id.
  public var parameters: Parameters?

  public init(name: String, versions: [String], platform: String, inputs: [TensorMetadata],
              outputs: [TensorMetadata], parameters: Parameters? = nil) {
    self.name = name
    self.versions = versions
    self.platform = platform
    self.inputs = inputs
    self.outputs = outputs
    self.parameters = parameters
  }
}

public struct InferInputTensor: Codable, Sendable {
  public var name: String
  public var shape: [Int]
  public var datatype: Datatype
  public var parameters: Parameters?
  /// JSON tensor data (flattened, row-major). Absent when `binary_data_size` is used.
  public var data: [Double]?

  public init(name: String, shape: [Int], datatype: Datatype, parameters: Parameters? = nil, data: [Double]? = nil) {
    self.name = name
    self.shape = shape
    self.datatype = datatype
    self.parameters = parameters
    self.data = data
  }
}

public struct RequestedOutput: Codable, Sendable {
  public var name: String
  public var parameters: Parameters?

  public init(name: String, parameters: Parameters? = nil) {
    self.name = name
    self.parameters = parameters
  }
}

public struct InferRequest: Codable, Sendable {
  public var id: String?
  public var parameters: Parameters?
  public var inputs: [InferInputTensor]
  public var outputs: [RequestedOutput]?

  public init(id: String? = nil, parameters: Parameters? = nil, inputs: [InferInputTensor], outputs: [RequestedOutput]? = nil) {
    self.id = id
    self.parameters = parameters
    self.inputs = inputs
    self.outputs = outputs
  }
}

public struct InferOutputTensor: Codable, Sendable {
  public var name: String
  public var shape: [Int]
  public var datatype: Datatype
  public var parameters: Parameters?
  public var data: [Float]?

  public init(name: String, shape: [Int], datatype: Datatype, parameters: Parameters? = nil, data: [Float]? = nil) {
    self.name = name
    self.shape = shape
    self.datatype = datatype
    self.parameters = parameters
    self.data = data
  }
}

public struct InferResponse: Codable, Sendable {
  public var modelName: String
  public var id: String?
  public var parameters: Parameters?
  public var outputs: [InferOutputTensor]

  enum CodingKeys: String, CodingKey {
    case modelName = "model_name"
    case id, parameters, outputs
  }

  public init(modelName: String, id: String?, parameters: Parameters?, outputs: [InferOutputTensor]) {
    self.modelName = modelName
    self.id = id
    self.parameters = parameters
    self.outputs = outputs
  }
}

public struct ErrorResponse: Codable, Sendable {
  public var error: String
  public init(_ error: String) { self.error = error }
}

public enum InferError: Error, Equatable, CustomStringConvertible {
  case badHeaderLength(Int, bodySize: Int)
  case missingInput(String)
  case shapeMismatch(name: String, expected: [Int], got: [Int])
  case datatypeMismatch(name: String, expected: Datatype, got: Datatype)
  case binarySizeMismatch(name: String, expected: Int, got: Int)
  case missingData(String)
  case trailingBytes(Int)
  case badShape(name: String, shape: [Int])
  case duplicateInput(String)
  case badValue(name: String, value: Double)
  case staleFrame(seq: Int, last: Int)

  public var description: String {
    switch self {
    case .badHeaderLength(let n, let size): "Inference-Header-Content-Length \(n) out of range for body of \(size) bytes"
    case .missingInput(let n): "missing input '\(n)'"
    case .shapeMismatch(let n, let e, let g): "input '\(n)' shape \(g), expected \(e)"
    case .datatypeMismatch(let n, let e, let g): "input '\(n)' datatype \(g.rawValue), expected \(e.rawValue)"
    case .binarySizeMismatch(let n, let e, let g): "input '\(n)' has \(g) bytes, expected \(e)"
    case .missingData(let n): "input '\(n)' has neither binary_data_size nor data"
    case .trailingBytes(let n): "\(n) unconsumed bytes after binary tensors"
    case .badShape(let n, let s): "input '\(n)' has invalid shape \(s)"
    case .duplicateInput(let n): "input '\(n)' given more than once"
    case .badValue(let n, let v): "input '\(n)' value \(v) out of range for its datatype"
    case .staleFrame(let seq, let last): "frame \(seq) arrived after frame \(last) already ran"
    }
  }
}

/// Decoded request: JSON header plus raw little-endian bytes for each input, by name.
public struct DecodedInferRequest: Sendable {
  public var request: InferRequest
  public var tensors: [String: Data]

  /// - headerLength: value of `Inference-Header-Content-Length`, nil for a JSON-only body.
  public static func decode(body: Data, headerLength: Int?) throws -> DecodedInferRequest {
    let split = headerLength ?? body.count
    guard split >= 0, split <= body.count else { throw InferError.badHeaderLength(split, bodySize: body.count) }
    let headerSlice = body[body.startIndex..<(body.startIndex + split)]
    let request = try Self.decodeHeader(headerSlice)

    var offset = body.startIndex + split
    var tensors: [String: Data] = Dictionary(minimumCapacity: request.inputs.count)
    for input in request.inputs {
      guard tensors[input.name] == nil else { throw InferError.duplicateInput(input.name) }
      var expected = input.datatype.byteSize
      for dim in input.shape {
        let (product, overflow) = expected.multipliedReportingOverflow(by: dim)
        guard dim >= 0, !overflow else { throw InferError.badShape(name: input.name, shape: input.shape) }
        expected = product
      }
      if let size = input.parameters?["binary_data_size"]?.int {
        guard size == expected, size <= body.endIndex - offset else {
          throw InferError.binarySizeMismatch(name: input.name, expected: expected, got: min(size, body.endIndex - offset))
        }
        // Zero-copy CoW slice into `body` (all consumers read via withUnsafeBytes / relative indices).
        tensors[input.name] = body[offset..<(offset + size)]
        offset += size
      } else if let values = input.data {
        tensors[input.name] = try Self.pack(values, as: input.datatype, name: input.name, expected: expected)
      } else {
        throw InferError.missingData(input.name)
      }
    }
    guard offset == body.endIndex else { throw InferError.trailingBytes(body.endIndex - offset) }
    return DecodedInferRequest(request: request, tensors: tensors)
  }

  /// Fast-path JSON header decoder avoiding Codable's per-parameter throw/catch cascade in `Parameter.init(from:)`.
  /// Falls back to `JSONDecoder` on unexpected shapes so error types (`DecodingError`) remain identical.
  private static func decodeHeader(_ data: Data) throws -> InferRequest {
    guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
          let rawInputs = obj["inputs"] as? [[String: Any]] else {
      return try Self.threadDecoder().decode(InferRequest.self, from: data)
    }
    func parseParams(_ raw: Any?) -> Parameters? {
      guard let dict = raw as? [String: Any] else { return nil }
      var out: Parameters = Dictionary(minimumCapacity: dict.count)
      for (k, v) in dict {
        if let s = v as? String {
          out[k] = .string(s)
        } else if let n = v as? NSNumber {
          if CFGetTypeID(n) == CFBooleanGetTypeID() {
            out[k] = .bool(n.boolValue)
          } else if !CFNumberIsFloatType(n) {
            if n.doubleValue >= 0 && n.int64Value < 0 {
              out[k] = .double(n.doubleValue)
            } else {
              out[k] = .int(n.intValue)
            }
          } else {
            let d = n.doubleValue
            if Int(exactly: d) != nil {
              // Float-formatted integer (e.g. 1e16, 1.0, -2^63.0): defer to JSONDecoder for exact parity.
              return nil
            }
            out[k] = .double(d)
          }
        } else {
          return nil
        }
      }
      return out
    }
    let id: String?
    if let rawId = obj["id"] {
      if rawId is NSNull { id = nil }
      else if let s = rawId as? String { id = s }
      else { return try Self.threadDecoder().decode(InferRequest.self, from: data) }
    } else {
      id = nil
    }
    let params: Parameters?
    if let rawP = obj["parameters"], !(rawP is NSNull) {
      guard let parsed = parseParams(rawP) else { return try Self.threadDecoder().decode(InferRequest.self, from: data) }
      params = parsed
    } else {
      params = nil
    }
    var inputs: [InferInputTensor] = []
    inputs.reserveCapacity(rawInputs.count)
    for item in rawInputs {
      guard let name = item["name"] as? String,
            let dtStr = item["datatype"] as? String,
            let dt = Datatype(rawValue: dtStr),
            let rawShape = item["shape"] as? [NSNumber] else {
        return try Self.threadDecoder().decode(InferRequest.self, from: data)
      }
      var shape: [Int] = []
      shape.reserveCapacity(rawShape.count)
      for s in rawShape {
        if CFGetTypeID(s) == CFBooleanGetTypeID() || CFNumberIsFloatType(s) || (s.doubleValue >= 0 && s.int64Value < 0) {
          return try Self.threadDecoder().decode(InferRequest.self, from: data)
        }
        shape.append(s.intValue)
      }
      let p: Parameters?
      if let rawP = item["parameters"], !(rawP is NSNull) {
        guard let parsed = parseParams(rawP) else { return try Self.threadDecoder().decode(InferRequest.self, from: data) }
        p = parsed
      } else {
        p = nil
      }
      let vals: [Double]?
      if let rawD = item["data"], !(rawD is NSNull) {
        guard let arr = rawD as? [NSNumber] else { return try Self.threadDecoder().decode(InferRequest.self, from: data) }
        var doubles: [Double] = []
        doubles.reserveCapacity(arr.count)
        for v in arr {
          if CFGetTypeID(v) == CFBooleanGetTypeID() { return try Self.threadDecoder().decode(InferRequest.self, from: data) }
          doubles.append(v.doubleValue)
        }
        vals = doubles
      } else {
        vals = nil
      }
      inputs.append(InferInputTensor(name: name, shape: shape, datatype: dt, parameters: p, data: vals))
    }
    let outputs: [RequestedOutput]?
    if let rawOuts = obj["outputs"], !(rawOuts is NSNull) {
      guard let arr = rawOuts as? [[String: Any]] else { return try Self.threadDecoder().decode(InferRequest.self, from: data) }
      var list: [RequestedOutput] = []
      list.reserveCapacity(arr.count)
      for item in arr {
        guard let name = item["name"] as? String else { return try Self.threadDecoder().decode(InferRequest.self, from: data) }
        let p: Parameters?
        if let rawP = item["parameters"], !(rawP is NSNull) {
          guard let parsed = parseParams(rawP) else { return try Self.threadDecoder().decode(InferRequest.self, from: data) }
          p = parsed
        } else {
          p = nil
        }
        list.append(RequestedOutput(name: name, parameters: p))
      }
      outputs = list
    } else {
      outputs = nil
    }
    return InferRequest(id: id, parameters: params, inputs: inputs, outputs: outputs)
  }

  private static func threadDecoder() -> JSONDecoder {
    let key = "bamyanggang.oip.jsonDecoder"
    if let existing = Thread.current.threadDictionary[key] as? JSONDecoder { return existing }
    let created = JSONDecoder()
    Thread.current.threadDictionary[key] = created
    return created
  }

  private static func pack(_ values: [Double], as type: Datatype, name: String, expected: Int) throws -> Data {
    guard values.count * type.byteSize == expected else {
      throw InferError.binarySizeMismatch(name: name, expected: expected, got: values.count * type.byteSize)
    }
    var out = Data(capacity: expected)
    for v in values {
      // Int(v) traps on NaN, infinities and values past the type's range; reject those instead.
      func integer<T: FixedWidthInteger>(_: T.Type) throws -> T {
        guard let i = T(exactly: v.rounded(.towardZero)) else { throw InferError.badValue(name: name, value: v) }
        return i
      }
      switch type {
      case .bool, .uint8: out.append(UInt8(clamping: try integer(Int64.self)))
      case .int32: withUnsafeBytes(of: try integer(Int32.self).littleEndian) { out.append(contentsOf: $0) }
      case .int64: withUnsafeBytes(of: try integer(Int64.self).littleEndian) { out.append(contentsOf: $0) }
      case .fp16: withUnsafeBytes(of: Float16(v).bitPattern.littleEndian) { out.append(contentsOf: $0) }
      case .fp32: withUnsafeBytes(of: Float(v).bitPattern.littleEndian) { out.append(contentsOf: $0) }
      }
    }
    return out
  }

  /// Validates and returns the bytes for a declared model input.
  public func tensor(_ meta: TensorMetadata) throws -> Data {
    guard let input = request.inputs.first(where: { $0.name == meta.name }), let data = tensors[meta.name] else {
      throw InferError.missingInput(meta.name)
    }
    guard input.datatype == meta.datatype else {
      throw InferError.datatypeMismatch(name: meta.name, expected: meta.datatype, got: input.datatype)
    }
    guard input.shape == meta.shape else {
      throw InferError.shapeMismatch(name: meta.name, expected: meta.shape, got: input.shape)
    }
    return data
  }

  public func floats(_ meta: TensorMetadata) throws -> [Float] {
    let data = try tensor(meta)
    return data.withUnsafeBytes { raw in
      (0..<data.count / 4).map { Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self))) }
    }
  }

  /// Whether the client asked for `name` as binary (per-output parameter, or request-wide `binary_data_output`).
  public func wantsBinary(_ name: String) -> Bool {
    if let p = request.outputs?.first(where: { $0.name == name })?.parameters?["binary_data"]?.bool { return p }
    return request.parameters?["binary_data_output"]?.bool ?? false
  }
}

public enum InferResponseEncoder {
  /// Returns (body, headerLength). headerLength is nil when everything is inline JSON.
  public static func encode(_ response: InferResponse, binary: [String: [Float]]) throws -> (Data, Int?) {
    var response = response
    var binaryBytes = 0
    var binarySlices: [[Float]] = []
    for (i, out) in response.outputs.enumerated() {
      guard let values = binary[out.name] else { continue }
      var params = out.parameters ?? [:]
      params["binary_data_size"] = .int(values.count * 4)
      response.outputs[i].parameters = params
      response.outputs[i].data = nil
      binaryBytes += values.count * 4
      binarySlices.append(values)
    }
    let header = try Self.threadEncoder().encode(response)
    guard binaryBytes > 0 else { return (header, nil) }
    var out = Data(capacity: header.count + binaryBytes)
    out.append(header)
    for values in binarySlices {
      values.withUnsafeBytes { raw in
        if let base = raw.baseAddress {
          out.append(base.assumingMemoryBound(to: UInt8.self), count: raw.count)
        }
      }
    }
    return (out, header.count)
  }

  /// Fast-path encoder for the single binary FP32 driving output response: constructs the compact KServe v2 JSON
  /// header directly without `JSONEncoder` reflection overhead.
  public static func encodeDrivingBinaryHeader(
    modelName: String,
    id: String?,
    historyFrames: Int,
    nonFinite: Bool,
    inferUs: Int,
    arriveUs: Int,
    outputCount: Int
  ) -> String {
    var s = String()
    s.reserveCapacity(256)
    s += "{\"model_name\":"
    appendJSONString(modelName, to: &s)
    if let id {
      s += ",\"id\":"
      appendJSONString(id, to: &s)
    }
    s += ",\"parameters\":{\"history_frames\":"
    s += String(historyFrames)
    s += ",\"non_finite\":"
    s += nonFinite ? "true" : "false"
    s += ",\"infer_us\":"
    s += String(inferUs)
    s += ",\"arrive_us\":"
    s += String(arriveUs)
    s += "},\"outputs\":[{\"name\":\"outputs\",\"shape\":[1,"
    s += String(outputCount)
    s += "],\"datatype\":\"FP32\""
    if outputCount > 0 {
      s += ",\"parameters\":{\"binary_data_size\":"
      s += String(outputCount * 4)
      s += "}"
    } else {
      s += ",\"parameters\":{\"binary_data_size\":0}"
    }
    s += "}]}"
    return s
  }

  private static func appendJSONString(_ value: String, to out: inout String) {
    out.append("\"")
    for scalar in value.unicodeScalars {
      switch scalar.value {
      case 0x22: out += "\\\""
      case 0x5C: out += "\\\\"
      case 0x08: out += "\\b"
      case 0x0C: out += "\\f"
      case 0x0A: out += "\\n"
      case 0x0D: out += "\\r"
      case 0x09: out += "\\t"
      case 0x00..<0x20:
        let hex = String(scalar.value, radix: 16, uppercase: false)
        out += "\\u"
        for _ in 0..<(4 - hex.count) { out.append("0") }
        out += hex
      default:
        out.unicodeScalars.append(scalar)
      }
    }
    out.append("\"")
  }

  private static func threadEncoder() -> JSONEncoder {
    let key = "bamyanggang.oip.jsonEncoder"
    if let existing = Thread.current.threadDictionary[key] as? JSONEncoder { return existing }
    let created = JSONEncoder()
    Thread.current.threadDictionary[key] = created
    return created
  }
}
