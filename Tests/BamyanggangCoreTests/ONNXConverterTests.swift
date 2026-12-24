import Foundation
import Testing
@testable import BamyanggangCore

private func varint(_ v: Int) -> Data {
  var v = UInt64(bitPattern: Int64(v)), out = Data()
  repeat { out.append(UInt8(v & 0x7f) | (v > 0x7f ? 0x80 : 0)); v >>= 7 } while v > 0
  return out
}
private func field(_ n: Int, _ v: Int) -> Data { varint(n << 3) + varint(v) }
private func field(_ n: Int, _ d: Data) -> Data { varint(n << 3 | 2) + varint(d.count) + d }
private func field(_ n: Int, _ s: String) -> Data { field(n, Data(s.utf8)) }

/// {"plan": slice(0, 4, None), "pad": slice(-2, None, None)}, from pickle.dumps, with base64's line break
private let slices = "gASVPQAAAAAAAAB9lCiMBHBsYW6UjAhidWlsdGluc5SMBXNsaWNllJOUSwBLBE6HlFKUjANwYWSUaARK/v///05Oh5RSlHUu\n"

private func model(op: String = "Add", raw: Data = Data([0, 0x3c, 0, 0x40]), slices: String = slices, extraInput: String? = nil) -> Data {
  let shape = field(2, field(1, field(1, 1)) + field(1, field(1, 2)))
  let info = { (name: String, type: Int) in field(1, name) + field(2, field(1, field(1, type) + shape)) }
  let attrs = field(5, field(1, "axis") + field(3, -1) + field(20, 2)) + field(5, field(1, "pads") + field(8, 1) + field(8, 300) + field(20, 7))
    + field(5, field(1, "epsilon") + varint(2 << 3 | 5) + withUnsafeBytes(of: Float(0.5).bitPattern.littleEndian) { Data($0) } + field(20, 1))
  let node = field(1, "x") + field(1, "w") + field(2, "outputs") + field(4, op) + attrs
  let tensor = field(1, 1) + field(1, 2) + field(2, 10) + field(8, "w") + field(9, raw)
  let graph = field(1, node) + field(5, tensor) + field(11, info("x", 10)) + (extraInput.map { field(11, info($0, 1)) } ?? Data()) + field(12, info("outputs", 10))
  return field(7, graph) + field(14, field(1, "output_slices") + field(2, slices)) + field(14, field(1, "model_checkpoint") + field(2, "a/1"))
}

private func convert(_ onnx: Data) throws -> URL {
  let dir = FileManager.default.temporaryDirectory.appending(path: "onnx-\(UUID().uuidString)")
  try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  try onnx.write(to: dir.appending(path: "m.onnx"))
  try ONNXConverter.convert(dir.appending(path: "m.onnx"), to: dir, name: "Test")
  return dir
}

@Test func convertsONNX() throws {
  let dir = try convert(model())
  defer { try? FileManager.default.removeItem(at: dir) }
  let spec = try GraphSpec.load(from: dir)
  #expect(spec.inputs == [TensorSpec(name: "x", dtype: "float16", shape: [1, 2])])
  #expect(spec.metadata.modelName == "Test" && spec.metadata.modelCheckpoint == "a/1")
  #expect(spec.metadata.outputSlices == ["plan": [0, 4], "pad": [-2, nil]])
  let node = try #require(spec.nodes.first)
  #expect(node.name == "node_0" && node.inputs == ["x", "w"])
  #expect(node.int("axis") == -1 && node.ints("pads") == [1, 300] && node.float("epsilon") == 0.5)
  let weights = try Data(contentsOf: dir.appending(path: "weights.safetensors"))
  #expect(weights.suffix(4) == Data([0, 0x3c, 0, 0x40]))
}

/// openpilot always sets behavior_cond to 1 and the device doesn't send it: it is no input of the converted model.
@Test func foldsConstantInputs() throws {
  let dir = try convert(model(extraInput: "behavior_cond"))
  defer { try? FileManager.default.removeItem(at: dir) }
  #expect(try GraphSpec.load(from: dir).inputs.map(\.name) == ["x"])
  let weights = try Data(contentsOf: dir.appending(path: "weights.safetensors"))
  #expect(weights.suffix(8) == Data([0, 0, 0x80, 0x3f, 0, 0, 0x80, 0x3f]))
  #expect(String(decoding: weights, as: UTF8.self).contains("behavior_cond"))
}

@Test func refusesBadONNX() {
  #expect(throws: GraphError.self) { try convert(model(op: "Loop")) }
  #expect(throws: ONNXConverter.Failure.self) { try convert(model(raw: Data([0, 0x3c]))) }  // too little data for its shape
  #expect(throws: ONNXConverter.Failure.self) { try convert(model().dropLast(3)) }
  // pickle.dumps(os.system): anything but slices is refused, not run
  #expect(throws: ONNXConverter.Failure.self) { try convert(model(slices: "gASVEQAAAAAAAACMAm9zlIwGc3lzdGVtlJOULg==")) }
}

private let env = ProcessInfo.processInfo.environment

/// A real model: BAMYANGGANG_ONNX converts to what tools/onnx2mlx.py made of it in BAMYANGGANG_MODEL_DIR.
@Test(.enabled(if: env["BAMYANGGANG_ONNX"] != nil && env["BAMYANGGANG_MODEL_DIR"] != nil)) func matchesPythonConverter() throws {
  let theirs = URL(fileURLWithPath: env["BAMYANGGANG_MODEL_DIR"]!)
  let dir = FileManager.default.temporaryDirectory.appending(path: "onnx-\(UUID().uuidString)")
  try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: dir) }
  let expected = try GraphSpec.load(from: theirs)
  try ONNXConverter.convert(URL(fileURLWithPath: env["BAMYANGGANG_ONNX"]!), to: dir, name: expected.metadata.modelName ?? "")
  let encoder = JSONEncoder()
  encoder.outputFormatting = .sortedKeys
  #expect(try encoder.encode(GraphSpec.load(from: dir)) == encoder.encode(expected))
  func tensors(_ url: URL) throws -> [String: Data] {
    let file = try Data(contentsOf: url.appending(path: "weights.safetensors"), options: .alwaysMapped)
    let start = 8 + Int(file.prefix(8).reversed().reduce(UInt64(0)) { $0 << 8 | UInt64($1) })
    let header = try #require(JSONSerialization.jsonObject(with: file[8..<start]) as? [String: [String: Any]])
    return try header.mapValues {
      let range = try #require($0["data_offsets"] as? [Int])
      return Data("\($0["dtype"]!) \($0["shape"]!)".utf8) + file[(start + range[0])..<(start + range[1])]
    }
  }
  #expect(try tensors(dir) == tensors(theirs))
}
