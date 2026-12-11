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
    let request = try JSONDecoder().decode(InferRequest.self, from: body.prefix(split))

    var offset = body.startIndex + split
    var tensors: [String: Data] = [:]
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
        tensors[input.name] = Data(body[offset..<offset + size])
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
    var payload = Data()
    for (i, out) in response.outputs.enumerated() {
      guard let values = binary[out.name] else { continue }
      var params = out.parameters ?? [:]
      params["binary_data_size"] = .int(values.count * 4)
      response.outputs[i].parameters = params
      response.outputs[i].data = nil
      values.withUnsafeBufferPointer { payload.append(Data(buffer: $0)) }  // host is little-endian (arm64)
    }
    let header = try JSONEncoder().encode(response)
    return payload.isEmpty ? (header, nil) : (header + payload, header.count)
  }
}
