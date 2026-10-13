import Foundation

/// `graph.json` written by tools/onnx2mlx.py: an ONNX graph with weights split out into
/// `weights.safetensors`.
public struct GraphSpec: Codable, Sendable {
  public var format: String
  public var inputs: [TensorSpec]
  public var outputs: [TensorSpec]
  public var nodes: [NodeSpec]
  public var metadata: GraphMetadata

  public static func load(from directory: URL) throws -> GraphSpec {
    try JSONDecoder().decode(GraphSpec.self, from: Data(contentsOf: directory.appending(path: "graph.json")))
  }
}

public struct TensorSpec: Codable, Sendable, Equatable {
  public var name: String
  public var dtype: String   // numpy dtype name: uint8, float32, ...
  public var shape: [Int]
}

public struct GraphMetadata: Codable, Sendable {
  public var modelCheckpoint: String
  /// display name, e.g. "Cinque Terre Model v2"; the ONNX doesn't carry one
  public var modelName: String?
  /// openpilot `output_slices`: name -> [start, stop)
  public var outputSlices: [String: [Int?]]

  enum CodingKeys: String, CodingKey {
    case modelCheckpoint = "model_checkpoint"
    case modelName = "model_name"
    case outputSlices = "output_slices"
  }
}

public struct NodeSpec: Codable, Sendable {
  public var op: String
  public var domain: String
  public var name: String
  public var inputs: [String]
  public var outputs: [String]
  public var attrs: [String: AttrValue]

  public func int(_ key: String) -> Int? { attrs[key]?.int }
  public func ints(_ key: String) -> [Int]? { attrs[key]?.ints }
  public func float(_ key: String) -> Float? { attrs[key]?.float }
  public func string(_ key: String) -> String? { attrs[key]?.string }
}

public enum AttrValue: Codable, Sendable {
  case int(Int)
  case float(Double)
  case string(String)
  case ints([Int])
  case floats([Double])
  case other

  public init(from decoder: Decoder) throws {
    let c = try decoder.singleValueContainer()
    if let v = try? c.decode(Int.self) { self = .int(v) }
    else if let v = try? c.decode(Double.self) { self = .float(v) }
    else if let v = try? c.decode(String.self) { self = .string(v) }
    else if let v = try? c.decode([Int].self) { self = .ints(v) }
    else if let v = try? c.decode([Double].self) { self = .floats(v) }
    else { self = .other }
  }

  public func encode(to encoder: Encoder) throws {
    var c = encoder.singleValueContainer()
    switch self {
    case .int(let v): try c.encode(v)
    case .float(let v): try c.encode(v)
    case .string(let v): try c.encode(v)
    case .ints(let v): try c.encode(v)
    case .floats(let v): try c.encode(v)
    case .other: try c.encodeNil()
    }
  }

  var int: Int? { if case .int(let v) = self { v } else { nil } }
  var float: Float? {
    switch self {
    case .float(let v): Float(v)
    case .int(let v): Float(v)
    default: nil
    }
  }
  var string: String? { if case .string(let v) = self { v } else { nil } }
  var ints: [Int]? {
    switch self {
    case .ints(let v): v
    case .string(let s) where s.isEmpty || s == "()": []  // python tuple() round-tripped
    default: nil
    }
  }
}
