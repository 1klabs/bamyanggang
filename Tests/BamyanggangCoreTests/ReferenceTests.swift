import Foundation
import MLX
import Testing
@testable import BamyanggangCore

/// Models/big_driving from tools/onnx2mlx.py, with reference.safetensors from tools/make_reference.py
/// (tinygrad, i.e. what openpilot itself runs). Skipped when the model hasn't been converted.
private let modelDir: URL = {
  if let env = ProcessInfo.processInfo.environment["BAMYANGGANG_MODEL_DIR"] { return URL(fileURLWithPath: env) }
  return URL(fileURLWithPath: #filePath).deletingLastPathComponent().appending(path: "../../Models/big_driving").standardized
}()
private let hasReference = FileManager.default.fileExists(atPath: modelDir.appending(path: "reference.safetensors").path)

private func stats(_ a: MLXArray, _ b: MLXArray) -> (maxAbs: Float, meanAbs: Float, refScale: Float) {
  let a = a.asType(.float32), b = b.asType(.float32)
  let d = abs(a - b)
  return (d.max().item(Float.self), d.mean().item(Float.self), abs(b).mean().item(Float.self))
}

@Test(.enabled(if: hasReference)) func matchesTinygradReference() throws {
  let ref = try loadArrays(url: modelDir.appending(path: "reference.safetensors"))
  let steps = Set(ref.keys.compactMap { Int($0.split(separator: ".")[0]) }).count
  for compiled in [false, true] {
    let model = try DrivingModel(directory: modelDir, compile: compiled)
    var state = model.initialState()
    for step in 0..<steps {
      let frame = Dictionary(uniqueKeysWithValues: model.inputs.map { ($0.name, ref["\(step).in.\($0.name)"]!) })
      let (out, next) = model.step(frame, state: state)
      eval([out] + next)

      let o = stats(out, ref["\(step).out.outputs"]!.reshaped([-1]))
      print("compiled=\(compiled) step \(step) outputs: maxAbs=\(o.maxAbs) meanAbs=\(o.meanAbs) refScale=\(o.refScale)")
      #expect(o.meanAbs < 0.02 * o.refScale, "step \(step) outputs drift")
      for (spec, value) in zip(model.states, next) {
        let s = stats(value, ref["\(step).out.next_\(spec.name)"]!)
        print("  next_\(spec.name): maxAbs=\(s.maxAbs) meanAbs=\(s.meanAbs) refScale=\(s.refScale)")
        if spec.dtype == "uint8" || spec.name.contains("desire") {
          #expect(s.maxAbs == 0, "\(spec.name) must be an exact shift")
        } else {
          #expect(s.meanAbs < 0.02 * max(s.refScale, 1e-3), "\(spec.name) drift")
        }
      }
      // Feed the reference state forward so each step is checked independently.
      state = model.states.map { ref["\(step).out.next_\($0.name)"]! }
    }
  }
}

@Test(.enabled(if: hasReference), .serialized, arguments: [false, true]) func stepLatency(compiled: Bool) throws {
  let model = try DrivingModel(directory: modelDir, compile: compiled)
  var state = model.initialState()
  let frame = Dictionary(uniqueKeysWithValues: model.inputs.map {
    ($0.name, MLXArray.zeros($0.shape, dtype: DrivingModel.dtype($0.dtype)))
  })
  var ms: [Double] = []
  for i in 0..<80 {
    let t0 = DispatchTime.now().uptimeNanoseconds
    let (out, next) = model.step(frame, state: state)
    eval([out] + next)
    state = next
    if i >= 5 { ms.append(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6) }
  }
  ms.sort()
  print(String(format: "STEP compiled=\(compiled) latency ms p50=%.2f p90=%.2f max=%.2f", ms[ms.count / 2], ms[ms.count * 9 / 10], ms.last!))
}

/// How far 8-bit weights move the outputs.
@Test(.enabled(if: hasReference)) func int8MatchesReference() throws {
  let dir = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: dir) }
  #expect(try Quantization.of(modelDir) == .none)
  try Quantization.quantize(modelDir, to: dir)
  #expect(try Quantization.of(dir) == .int8)
  let ref = try loadArrays(url: modelDir.appending(path: "reference.safetensors"))
  let model = try DrivingModel(directory: dir)
  var state = model.initialState()
  for step in 0..<Set(ref.keys.compactMap { Int($0.split(separator: ".")[0]) }).count {
    let frame = Dictionary(uniqueKeysWithValues: model.inputs.map { ($0.name, ref["\(step).in.\($0.name)"]!) })
    let (out, _) = model.step(frame, state: state)
    let want = ref["\(step).out.outputs"]!.reshaped([-1])
    let error = { (r: Range<Int>) in
      let s = stats(out[r], want[r])
      return String(format: "%.2f%%", 100 * s.meanAbs / max(s.refScale, 1e-6))
    }
    let slices = ["plan", "lane_lines", "lead", "desired_curvature", "action"].compactMap { name -> String? in
      guard let b = model.metadata.outputSlices[name], let lo = b[0], let hi = b[1] else { return nil }
      return "\(name) \(error(lo..<hi))"
    }
    print("INT8 step \(step): all \(error(0..<out.size))", slices.joined(separator: ", "))
    let s = stats(out, want)
    #expect(s.meanAbs < 0.02 * s.refScale, "step \(step) outputs drift")
    state = model.states.map { ref["\(step).out.next_\($0.name)"]! }
  }
}
